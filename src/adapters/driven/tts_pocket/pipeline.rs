use std::borrow::Cow;
use std::f32::consts::PI;

use ndarray::{Array1, Array2, Array3, ArrayD, ArrayView1, ArrayView2, ArrayView3, Ix3};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Outlet, Tensor, TensorRef};
use rand::Rng;

use super::bundle::StateManifestEntry;
use super::onnx_state::{
    StateSlot, allocate_initial_states, build_state_slots, detect_mimi_decoder_layout,
};
use crate::domain::error::DomainError;

pub(super) const FLOW_MATCHING_STEPS: usize = 8;

const DEFAULT_LATENT_DIM: usize = 32;
const DEFAULT_EMBED_DIM: usize = 1024;
const FLOW_TEMPERATURE: f32 = 0.7;
const EOS_LOGIT_THRESHOLD: f32 = -4.0;
const MIN_GENERATION_FRAMES: usize = 2;
const MAX_GENERATION_FRAMES: usize = 1_500;
const MIMI_DECODE_CHUNK_FRAMES: usize = 15;

pub(super) struct FlowLmMainPlan {
    pub sequence_input: String,
    pub text_embeddings_input: String,
    pub conditioning_output: String,
    pub eos_output: String,
    pub latent_dim: usize,
    pub embed_dim: usize,
    pub state_slots: Vec<StateSlot>,
}

pub(super) struct FlowLmFlowPlan {
    pub cond_input: String,
    pub cond_rank: usize,
    pub start_time_input: Option<(String, usize)>,
    pub end_time_input: (String, usize),
    pub latent_input: String,
    pub latent_rank: usize,
    pub output_name: String,
}

pub(super) struct MimiDecoderPlan {
    pub latent_input_name: String,
    pub audio_output_name: String,
    pub channel_first: bool,
    pub fixed_chunk_frames: Option<usize>,
    pub state_slots: Vec<StateSlot>,
}

pub(super) struct FlowTimeStep {
    pub start_t: DynValue,
    pub end_t: DynValue,
}

pub(super) fn inspect_flow_lm_main(
    session: &Session,
    manifest: &[StateManifestEntry],
) -> Result<FlowLmMainPlan, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 2 || outputs.len() < 2 {
        return Err(DomainError::RuntimeUnavailable(
            "flow_lm_main.onnx must declare at least 2 inputs and 2 outputs".into(),
        ));
    }

    let sequence_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("sequence") || n.contains("latent") || n.contains("audio")
        })
        .unwrap_or(&inputs[0]);

    let text_outlet = inputs
        .iter()
        .find(|o| {
            o.name() != sequence_outlet.name() && {
                let n = o.name().to_ascii_lowercase();
                n.contains("text") || n.contains("embed") || n.contains("cond")
            }
        })
        .or_else(|| inputs.iter().find(|o| o.name() != sequence_outlet.name()))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable(
                "flow_lm_main.onnx missing text_embeddings input".into(),
            )
        })?;

    let conditioning_output = outputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("conditioning") || n.contains("cond")
        })
        .unwrap_or(&outputs[0])
        .name()
        .to_string();

    let eos_output = outputs
        .iter()
        .find(|o| o.name() != conditioning_output && o.name().to_ascii_lowercase().contains("eos"))
        .or_else(|| outputs.iter().find(|o| o.name() != conditioning_output))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("flow_lm_main.onnx missing eos_logit output".into())
        })?
        .name()
        .to_string();

    let latent_dim = static_last_dim(sequence_outlet).unwrap_or(DEFAULT_LATENT_DIM);
    let embed_dim = static_last_dim(text_outlet).unwrap_or(DEFAULT_EMBED_DIM);

    let state_slots = build_state_slots(
        inputs,
        outputs,
        &[sequence_outlet.name(), text_outlet.name()],
        &[&conditioning_output, &eos_output],
        manifest,
    )?;

    Ok(FlowLmMainPlan {
        sequence_input: sequence_outlet.name().to_string(),
        text_embeddings_input: text_outlet.name().to_string(),
        conditioning_output,
        eos_output,
        latent_dim,
        embed_dim,
        state_slots,
    })
}

pub(super) fn inspect_flow_lm_flow(session: &Session) -> Result<FlowLmFlowPlan, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 3 || outputs.is_empty() {
        return Err(DomainError::RuntimeUnavailable(
            "flow_lm_flow.onnx must declare at least 3 inputs and 1 output".into(),
        ));
    }

    let cond_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n == "c" || n.contains("cond")
        })
        .unwrap_or(&inputs[0]);

    let start_outlet = inputs.iter().find(|o| {
        let n = o.name().to_ascii_lowercase();
        n == "s" || n == "start_t" || n == "t_start"
    });

    let end_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            (n == "t" || n.contains("time") || n == "end_t")
                && start_outlet.is_none_or(|s| s.name() != o.name())
        })
        .or_else(|| {
            inputs.iter().find(|o| {
                o.name() != cond_outlet.name() && start_outlet.is_none_or(|s| s.name() != o.name())
            })
        })
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("flow_lm_flow.onnx missing time input 't'".into())
        })?;

    let latent_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            (n == "x" || n.contains("latent") || n.contains("noise"))
                && o.name() != cond_outlet.name()
                && o.name() != end_outlet.name()
                && start_outlet.is_none_or(|s| s.name() != o.name())
        })
        .or_else(|| {
            inputs.iter().find(|o| {
                o.name() != cond_outlet.name()
                    && o.name() != end_outlet.name()
                    && start_outlet.is_none_or(|s| s.name() != o.name())
            })
        })
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("flow_lm_flow.onnx missing latent input 'x'".into())
        })?;

    Ok(FlowLmFlowPlan {
        cond_input: cond_outlet.name().to_string(),
        cond_rank: outlet_rank(cond_outlet).unwrap_or(2),
        start_time_input: start_outlet.map(|o| (o.name().to_string(), outlet_rank(o).unwrap_or(2))),
        end_time_input: (
            end_outlet.name().to_string(),
            outlet_rank(end_outlet).unwrap_or(2),
        ),
        latent_input: latent_outlet.name().to_string(),
        latent_rank: outlet_rank(latent_outlet).unwrap_or(2),
        output_name: outputs[0].name().to_string(),
    })
}

pub(super) fn inspect_mimi_decoder(
    session: &Session,
    latent_dim: usize,
    manifest: &[StateManifestEntry],
) -> Result<MimiDecoderPlan, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.is_empty() || outputs.is_empty() {
        return Err(DomainError::RuntimeUnavailable(
            "mimi_decoder.onnx must declare at least 1 input and 1 output".into(),
        ));
    }

    let latent_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("latent") || n == "x" || n == "z"
        })
        .unwrap_or(&inputs[0]);

    let audio_outlet = outputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("audio") || n.contains("wav") || n.contains("pcm")
        })
        .unwrap_or(&outputs[0]);

    let (channel_first, fixed_chunk_frames) = detect_mimi_decoder_layout(latent_outlet, latent_dim);
    let state_slots = build_state_slots(
        inputs,
        outputs,
        &[latent_outlet.name()],
        &[audio_outlet.name()],
        manifest,
    )?;

    Ok(MimiDecoderPlan {
        latent_input_name: latent_outlet.name().to_string(),
        audio_output_name: audio_outlet.name().to_string(),
        channel_first,
        fixed_chunk_frames,
        state_slots,
    })
}

/// Precomputes the 8 `(start_t, end_t)` scalar time `DynValue` tensors once when loading sessions.
pub(super) fn precompute_flow_time_steps(
    plan: &FlowLmFlowPlan,
) -> Result<[FlowTimeStep; FLOW_MATCHING_STEPS], DomainError> {
    let dt = 1.0_f32 / FLOW_MATCHING_STEPS as f32;
    let start_rank = plan
        .start_time_input
        .as_ref()
        .map_or(plan.end_time_input.1, |(_, rank)| *rank);
    let end_rank = plan.end_time_input.1;

    let mut steps = Vec::with_capacity(FLOW_MATCHING_STEPS);
    for step in 0..FLOW_MATCHING_STEPS {
        let start_t = make_scalar_time_tensor(step as f32 * dt, start_rank)?;
        let end_t = make_scalar_time_tensor((step + 1) as f32 * dt, end_rank)?;
        steps.push(FlowTimeStep { start_t, end_t });
    }

    steps
        .try_into()
        .map_err(|_| DomainError::Internal("flow time step array length mismatch".into()))
}

pub(super) fn decode_precomputed_latents(
    bytes: &[u8],
    expected_embed_dim: usize,
) -> Result<Array3<f32>, DomainError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(DomainError::Integrity(
            "precomputed voice embedding binary has invalid byte length".into(),
        ));
    }
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();
    if expected_embed_dim == 0 || !floats.len().is_multiple_of(expected_embed_dim) {
        return Err(DomainError::Integrity(format!(
            "precomputed voice embedding float count ({}) is not divisible by embed dim ({expected_embed_dim})",
            floats.len()
        )));
    }
    let frames = floats.len() / expected_embed_dim;
    Array3::from_shape_vec((1, frames, expected_embed_dim), floats)
        .map_err(|err| DomainError::Internal(format!("precomputed voice reshape failed: {err}")))
}

pub(super) fn run_mimi_encoder(
    session: &mut Session,
    pcm_24k: &[f32],
    expected_embed_dim: usize,
) -> Result<Array3<f32>, DomainError> {
    let (input_name, input_rank, output_name) = {
        let first_in = session.inputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("mimi_encoder.onnx exposes no inputs".into())
        })?;
        let first_out = session.outputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("mimi_encoder.onnx exposes no outputs".into())
        })?;
        let rank = first_in
            .dtype()
            .tensor_shape()
            .map_or(3, |shape| shape.len());
        (
            first_in.name().to_string(),
            rank,
            first_out.name().to_string(),
        )
    };

    let input_tensor: DynValue = match input_rank {
        1 => Tensor::from_array(Array1::from_vec(pcm_24k.to_vec()))
            .map_err(|err| DomainError::Internal(format!("mimi_encoder input tensor: {err}")))?
            .into_dyn(),
        2 => Tensor::from_array(
            Array2::from_shape_vec((1, pcm_24k.len()), pcm_24k.to_vec())
                .map_err(|err| DomainError::Internal(format!("mimi_encoder 2D reshape: {err}")))?,
        )
        .map_err(|err| DomainError::Internal(format!("mimi_encoder input tensor: {err}")))?
        .into_dyn(),
        _ => Tensor::from_array(
            Array3::from_shape_vec((1, 1, pcm_24k.len()), pcm_24k.to_vec())
                .map_err(|err| DomainError::Internal(format!("mimi_encoder 3D reshape: {err}")))?,
        )
        .map_err(|err| DomainError::Internal(format!("mimi_encoder input tensor: {err}")))?
        .into_dyn(),
    };

    let inputs = vec![(
        Cow::Owned(input_name),
        SessionInputValue::from(input_tensor),
    )];
    let outputs = session.run(inputs).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("mimi_encoder run failed: {err}"))
    })?;

    let first_out = outputs.get(&output_name).ok_or_else(|| {
        DomainError::RuntimeUnavailable("mimi_encoder.onnx returned no outputs".into())
    })?;
    let view = first_out
        .try_extract_array::<f32>()
        .map_err(|err| DomainError::Internal(format!("mimi_encoder output extract: {err}")))?;

    normalize_to_3d_embeddings(view.to_owned(), expected_embed_dim, "mimi_encoder")
}

pub(super) fn run_text_conditioner(
    session: &mut Session,
    token_ids: &[i64],
) -> Result<Array3<f32>, DomainError> {
    let (input_name, input_rank, output_name) = {
        let first_in = session.inputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("text_conditioner.onnx exposes no inputs".into())
        })?;
        let first_out = session.outputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("text_conditioner.onnx exposes no outputs".into())
        })?;
        let rank = first_in
            .dtype()
            .tensor_shape()
            .map_or(2, |shape| shape.len());
        (
            first_in.name().to_string(),
            rank,
            first_out.name().to_string(),
        )
    };

    let input_tensor: DynValue = if input_rank == 1 {
        Tensor::from_array(Array1::from_vec(token_ids.to_vec()))
            .map_err(|err| DomainError::Internal(format!("text_conditioner input tensor: {err}")))?
            .into_dyn()
    } else {
        Tensor::from_array(
            Array2::from_shape_vec((1, token_ids.len()), token_ids.to_vec()).map_err(|err| {
                DomainError::Internal(format!("text_conditioner 2D reshape: {err}"))
            })?,
        )
        .map_err(|err| DomainError::Internal(format!("text_conditioner input tensor: {err}")))?
        .into_dyn()
    };

    let inputs = vec![(
        Cow::Owned(input_name),
        SessionInputValue::from(input_tensor),
    )];
    let outputs = session.run(inputs).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("text_conditioner run failed: {err}"))
    })?;

    let first_out = outputs.get(&output_name).ok_or_else(|| {
        DomainError::RuntimeUnavailable("text_conditioner.onnx returned no outputs".into())
    })?;
    let view = first_out
        .try_extract_array::<f32>()
        .map_err(|err| DomainError::Internal(format!("text_conditioner output extract: {err}")))?;

    let owned = view.to_owned();
    let dims = owned.shape().to_vec();
    match dims.as_slice() {
        [b, t, d] => owned.into_dimensionality::<Ix3>().map_err(|err| {
            DomainError::Internal(format!(
                "text_conditioner 3D view failed ({b}x{t}x{d}): {err}"
            ))
        }),
        [t, d] => {
            let flat = owned.into_raw_vec_and_offset().0;
            Array3::from_shape_vec((1, *t, *d), flat).map_err(|err| {
                DomainError::Internal(format!("text_conditioner 2D->3D reshape failed: {err}"))
            })
        }
        other => Err(DomainError::RuntimeUnavailable(format!(
            "unexpected text_conditioner output shape {other:?}"
        ))),
    }
}

fn normalize_to_3d_embeddings(
    arr: ArrayD<f32>,
    expected_embed_dim: usize,
    stage: &str,
) -> Result<Array3<f32>, DomainError> {
    let dims = arr.shape().to_vec();
    match dims.as_slice() {
        [b, d1, d2] => {
            if *b != 1 {
                return Err(DomainError::RuntimeUnavailable(format!(
                    "unexpected {stage} batch size {b}, expected 1"
                )));
            }
            let arr3 = arr.into_dimensionality::<Ix3>().map_err(|err| {
                DomainError::Internal(format!("{stage} 3D conversion failed: {err}"))
            })?;
            if *d2 == expected_embed_dim {
                Ok(arr3.as_standard_layout().into_owned())
            } else if *d1 == expected_embed_dim {
                // Transpose [1, D, T] -> [1, T, D] so channel dimension is always last.
                Ok(arr3
                    .permuted_axes([0, 2, 1])
                    .as_standard_layout()
                    .into_owned())
            } else {
                Err(DomainError::RuntimeUnavailable(format!(
                    "unexpected {stage} embedding dimensions [{b}, {d1}, {d2}], expected channel dim {expected_embed_dim}"
                )))
            }
        }
        [d1, d2] => {
            let flat = arr.into_raw_vec_and_offset().0;
            let raw = Array3::from_shape_vec((1, *d1, *d2), flat)
                .map_err(|err| DomainError::Internal(format!("{stage} 2D->3D reshape: {err}")))?;
            if *d2 == expected_embed_dim {
                Ok(raw)
            } else if *d1 == expected_embed_dim {
                Ok(raw
                    .permuted_axes([0, 2, 1])
                    .as_standard_layout()
                    .into_owned())
            } else {
                Err(DomainError::RuntimeUnavailable(format!(
                    "unexpected {stage} embedding dimensions [{d1}, {d2}], expected channel dim {expected_embed_dim}"
                )))
            }
        }
        other => Err(DomainError::RuntimeUnavailable(format!(
            "unexpected {stage} output shape {other:?}"
        ))),
    }
}

/// Runs `FlowLM` prefill + autoregressive latent generation, returning a flat `[frames * latent_dim]` buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn generate_latent_frames(
    flow_lm_main: &mut Session,
    flow_lm_flow: &mut Session,
    main_plan: &FlowLmMainPlan,
    flow_plan: &FlowLmFlowPlan,
    flow_time_steps: &[FlowTimeStep; FLOW_MATCHING_STEPS],
    flow_state_manifest: &[StateManifestEntry],
    speaker_prompt: &Array3<f32>,
    text_embeddings: &Array3<f32>,
    frames_after_eos: usize,
    rng: &mut impl Rng,
) -> Result<Vec<f32>, DomainError> {
    let mut states =
        allocate_initial_states(flow_lm_main, &main_plan.state_slots, flow_state_manifest)?;

    let empty_seq = Array3::<f32>::zeros((1, 0, main_plan.latent_dim));
    let empty_text = Array3::<f32>::zeros((1, 0, main_plan.embed_dim));

    // Step 1: Prefill FlowLM KV-cache with Mimi speaker conditioning latents
    // (including prepended bos_before_voice when configured by bundle.json).
    if speaker_prompt.shape()[1] > 0 {
        run_flow_lm_prefill(
            flow_lm_main,
            main_plan,
            &mut states,
            &empty_seq,
            speaker_prompt,
        )?;
    }

    // Step 2: Prefill FlowLM KV-cache with text token embeddings.
    if text_embeddings.shape()[1] > 0 {
        run_flow_lm_prefill(
            flow_lm_main,
            main_plan,
            &mut states,
            &empty_seq,
            text_embeddings,
        )?;
    }

    let text_tokens = text_embeddings.shape()[1];
    let min_frames = MIN_GENERATION_FRAMES
        .saturating_add(frames_after_eos)
        .min(MAX_GENERATION_FRAMES);
    let max_frames = (text_tokens.saturating_mul(8) + 48).clamp(min_frames, MAX_GENERATION_FRAMES);

    // Kyutai Pocket TTS uses NaN as the BOS sentinel frame on the first generation step.
    let mut current_seq = Array3::<f32>::from_elem((1, 1, main_plan.latent_dim), f32::NAN);
    let mut generated_latents =
        Vec::with_capacity(max_frames.min(256).saturating_mul(main_plan.latent_dim));
    let mut latent_scratch = vec![0.0_f32; main_plan.latent_dim];
    let mut eos_step: Option<usize> = None;

    for step in 0..max_frames {
        let (conditioning, eos_logit) = run_flow_lm_step(
            flow_lm_main,
            main_plan,
            &mut states,
            &current_seq,
            &empty_text,
        )?;

        if eos_step.is_none()
            && step >= MIN_GENERATION_FRAMES
            && eos_logit.is_finite()
            && eos_logit > EOS_LOGIT_THRESHOLD
        {
            eos_step = Some(step);
        }

        if let Some(detected_at) = eos_step
            && step >= detected_at.saturating_add(frames_after_eos)
            && !generated_latents.is_empty()
        {
            break;
        }

        run_flow_matching_euler(
            flow_lm_flow,
            flow_plan,
            flow_time_steps,
            &conditioning,
            &mut latent_scratch,
            rng,
        )?;

        for (k, &val) in latent_scratch.iter().enumerate() {
            current_seq[[0, 0, k]] = val;
        }
        generated_latents.extend_from_slice(&latent_scratch);
    }

    Ok(generated_latents)
}

fn run_flow_lm_prefill(
    session: &mut Session,
    plan: &FlowLmMainPlan,
    states: &mut Vec<DynValue>,
    sequence: &Array3<f32>,
    text_embeddings: &Array3<f32>,
) -> Result<(), DomainError> {
    let _ = run_flow_lm_step_impl(session, plan, states, sequence, text_embeddings, false)?;
    Ok(())
}

fn run_flow_lm_step(
    session: &mut Session,
    plan: &FlowLmMainPlan,
    states: &mut Vec<DynValue>,
    sequence: &Array3<f32>,
    text_embeddings: &Array3<f32>,
) -> Result<(Vec<f32>, f32), DomainError> {
    run_flow_lm_step_impl(session, plan, states, sequence, text_embeddings, true)?
        .ok_or_else(|| DomainError::Internal("flow_lm_main step returned no conditioning".into()))
}

fn run_flow_lm_step_impl(
    session: &mut Session,
    plan: &FlowLmMainPlan,
    states: &mut Vec<DynValue>,
    sequence: &Array3<f32>,
    text_embeddings: &Array3<f32>,
    extract_outputs: bool,
) -> Result<Option<(Vec<f32>, f32)>, DomainError> {
    if states.len() != plan.state_slots.len() {
        return Err(DomainError::Internal(format!(
            "flow_lm_main state count mismatch: got {}, expected {}",
            states.len(),
            plan.state_slots.len()
        )));
    }

    let seq_ref = TensorRef::from_array_view(sequence.view())
        .map_err(|err| DomainError::Internal(format!("flow_lm_main sequence view: {err}")))?;
    let text_ref = TensorRef::from_array_view(text_embeddings.view())
        .map_err(|err| DomainError::Internal(format!("flow_lm_main text view: {err}")))?;

    let mut next_states: Vec<DynValue> = Vec::with_capacity(plan.state_slots.len());
    let extracted = {
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + plan.state_slots.len());
        inputs.push((Cow::Borrowed(&plan.sequence_input), seq_ref.into()));
        inputs.push((Cow::Borrowed(&plan.text_embeddings_input), text_ref.into()));
        for (slot, val) in plan.state_slots.iter().zip(states.iter()) {
            inputs.push((
                Cow::Borrowed(&slot.input_name),
                SessionInputValue::from(val),
            ));
        }

        let mut outputs = session.run(inputs).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("flow_lm_main run failed: {err}"))
        })?;

        let result = if extract_outputs {
            let cond_vec = {
                let cond_val = outputs.get(&plan.conditioning_output).ok_or_else(|| {
                    DomainError::RuntimeUnavailable(format!(
                        "flow_lm_main missing output '{}'",
                        plan.conditioning_output
                    ))
                })?;
                let (_, data) = cond_val.try_extract_tensor::<f32>().map_err(|err| {
                    DomainError::Internal(format!("flow_lm_main conditioning extract: {err}"))
                })?;
                if data.len() < plan.embed_dim {
                    return Err(DomainError::RuntimeUnavailable(format!(
                        "flow_lm_main returned {} conditioning values, expected at least {}",
                        data.len(),
                        plan.embed_dim
                    )));
                }
                // Take the last time step's conditioning vector if shape is [1, T, D].
                data[data.len() - plan.embed_dim..].to_vec()
            };

            let eos_val = outputs.get(&plan.eos_output).ok_or_else(|| {
                DomainError::RuntimeUnavailable(format!(
                    "flow_lm_main missing output '{}'",
                    plan.eos_output
                ))
            })?;
            let (_, eos_data) = eos_val.try_extract_tensor::<f32>().map_err(|err| {
                DomainError::Internal(format!("flow_lm_main eos_logit extract: {err}"))
            })?;
            let eos_scalar = eos_data.last().copied().unwrap_or(f32::NEG_INFINITY);
            Some((cond_vec, eos_scalar))
        } else {
            None
        };

        for slot in &plan.state_slots {
            let updated = outputs.remove(&slot.output_name).ok_or_else(|| {
                DomainError::RuntimeUnavailable(format!(
                    "flow_lm_main missing state output '{}'",
                    slot.output_name
                ))
            })?;
            next_states.push(updated);
        }

        result
    };

    *states = next_states;
    Ok(extracted)
}

fn run_flow_matching_euler(
    session: &mut Session,
    plan: &FlowLmFlowPlan,
    time_steps: &[FlowTimeStep; FLOW_MATCHING_STEPS],
    conditioning: &[f32],
    x: &mut [f32],
    rng: &mut impl Rng,
) -> Result<(), DomainError> {
    let std_dev = FLOW_TEMPERATURE.sqrt();
    sample_gaussian_into(x, std_dev, rng);
    let dt = 1.0_f32 / FLOW_MATCHING_STEPS as f32;
    let latent_dim = x.len();

    for time_step in time_steps {
        let cond_ref = make_ranked_f32_view(conditioning, plan.cond_rank)?;
        let latent_ref = make_ranked_f32_view(x, plan.latent_rank)?;

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(4);
        inputs.push((Cow::Borrowed(&plan.cond_input), cond_ref.into()));
        if let Some((start_name, _)) = &plan.start_time_input {
            inputs.push((
                Cow::Borrowed(start_name),
                SessionInputValue::from(&time_step.start_t),
            ));
            inputs.push((
                Cow::Borrowed(&plan.end_time_input.0),
                SessionInputValue::from(&time_step.end_t),
            ));
        } else {
            // 3-input RF models expect the current Euler step start time `t = step * dt`.
            inputs.push((
                Cow::Borrowed(&plan.end_time_input.0),
                SessionInputValue::from(&time_step.start_t),
            ));
        }
        inputs.push((Cow::Borrowed(&plan.latent_input), latent_ref.into()));

        let outputs = session.run(inputs).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("flow_lm_flow run failed: {err}"))
        })?;
        let out_val = outputs.get(&plan.output_name).ok_or_else(|| {
            DomainError::RuntimeUnavailable(format!(
                "flow_lm_flow missing output '{}'",
                plan.output_name
            ))
        })?;
        let (_, velocity) = out_val.try_extract_tensor::<f32>().map_err(|err| {
            DomainError::Internal(format!("flow_lm_flow velocity extract: {err}"))
        })?;

        if velocity.len() < latent_dim {
            return Err(DomainError::RuntimeUnavailable(format!(
                "flow_lm_flow returned {} values, expected at least {latent_dim}",
                velocity.len()
            )));
        }

        for (xi, &vi) in x.iter_mut().zip(velocity.iter().take(latent_dim)) {
            *xi += vi * dt;
        }
    }

    Ok(())
}

fn make_ranked_f32_view(data: &[f32], rank: usize) -> Result<TensorRef<'_, f32>, DomainError> {
    match rank {
        1 => TensorRef::from_array_view(ArrayView1::from(data)),
        3 => {
            TensorRef::from_array_view(ArrayView3::from_shape((1, 1, data.len()), data).map_err(
                |err| DomainError::Internal(format!("build 3D flow view failed: {err}")),
            )?)
        }
        _ => {
            TensorRef::from_array_view(ArrayView2::from_shape((1, data.len()), data).map_err(
                |err| DomainError::Internal(format!("build 2D flow view failed: {err}")),
            )?)
        }
    }
    .map_err(|err| DomainError::Internal(format!("build flow tensor ref failed: {err}")))
}

fn make_scalar_time_tensor(value: f32, rank: usize) -> Result<DynValue, DomainError> {
    let shape: Vec<usize> = match rank {
        0 => Vec::new(),
        1 => vec![1],
        3 => vec![1, 1, 1],
        _ => vec![1, 1],
    };
    Tensor::from_array((shape, vec![value]))
        .map(Tensor::into_dyn)
        .map_err(|err| DomainError::Internal(format!("build scalar time tensor failed: {err}")))
}

fn sample_gaussian_into(out: &mut [f32], std_dev: f32, rng: &mut impl Rng) {
    let mut i = 0;
    while i < out.len() {
        // Box-Muller transform for standard normal samples without extra crate dependencies.
        let u1 = rng.random::<f32>().clamp(f32::EPSILON, 1.0);
        let u2 = rng.random::<f32>();
        let radius = (-2.0_f32 * u1.ln()).sqrt() * std_dev;
        let theta = 2.0_f32 * PI * u2;
        out[i] = radius * theta.cos();
        i += 1;
        if i < out.len() {
            out[i] = radius * theta.sin();
            i += 1;
        }
    }
}

fn build_mimi_chunk_tensor(
    chunk: &[f32],
    actual_frames: usize,
    target_frames: usize,
    latent_dim: usize,
    channel_first: bool,
) -> Result<DynValue, DomainError> {
    if channel_first {
        // [1, latent_dim, T]
        let mut buf = vec![0.0_f32; latent_dim * target_frames];
        for t in 0..actual_frames {
            let frame = &chunk[t * latent_dim..(t + 1) * latent_dim];
            for (c, &val) in frame.iter().enumerate() {
                buf[c * target_frames + t] = val;
            }
        }
        Tensor::from_array((vec![1usize, latent_dim, target_frames], buf))
            .map(Tensor::into_dyn)
            .map_err(|err| DomainError::Internal(format!("mimi_decoder input tensor: {err}")))
    } else {
        // [1, T, latent_dim]
        let mut buf = vec![0.0_f32; target_frames * latent_dim];
        let copy_len = actual_frames * latent_dim;
        buf[..copy_len].copy_from_slice(&chunk[..copy_len]);
        Tensor::from_array((vec![1usize, target_frames, latent_dim], buf))
            .map(Tensor::into_dyn)
            .map_err(|err| DomainError::Internal(format!("mimi_decoder input tensor: {err}")))
    }
}

pub(super) fn run_mimi_decoder(
    session: &mut Session,
    plan: &MimiDecoderPlan,
    latents: &[f32],
    latent_dim: usize,
    mimi_state_manifest: &[StateManifestEntry],
) -> Result<Vec<f32>, DomainError> {
    if latent_dim == 0 || latents.is_empty() {
        return Ok(Vec::new());
    }
    if !latents.len().is_multiple_of(latent_dim) {
        return Err(DomainError::Internal(format!(
            "mimi_decoder flat latent length {} is not divisible by latent_dim {latent_dim}",
            latents.len()
        )));
    }

    let total_frames = latents.len() / latent_dim;
    let mut states = allocate_initial_states(session, &plan.state_slots, mimi_state_manifest)?;

    let chunk_frames = if let Some(fixed) = plan.fixed_chunk_frames {
        fixed.max(1)
    } else if plan.state_slots.is_empty() {
        total_frames.max(1)
    } else {
        MIMI_DECODE_CHUNK_FRAMES
    };
    let mut pcm = Vec::with_capacity(total_frames.saturating_mul(1_920));

    for chunk in latents.chunks(chunk_frames * latent_dim) {
        let actual_frames = chunk.len() / latent_dim;
        let target_frames = plan.fixed_chunk_frames.unwrap_or(actual_frames);
        let latent_tensor = build_mimi_chunk_tensor(
            chunk,
            actual_frames,
            target_frames,
            latent_dim,
            plan.channel_first,
        )?;

        let mut next_states: Vec<DynValue> = Vec::with_capacity(plan.state_slots.len());
        {
            let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(1 + plan.state_slots.len());
            inputs.push((
                Cow::Borrowed(&plan.latent_input_name),
                SessionInputValue::from(latent_tensor),
            ));
            for (slot, val) in plan.state_slots.iter().zip(states.iter()) {
                inputs.push((
                    Cow::Borrowed(&slot.input_name),
                    SessionInputValue::from(val),
                ));
            }

            let mut outputs = session.run(inputs).map_err(|err| {
                DomainError::RuntimeUnavailable(format!("mimi_decoder run failed: {err}"))
            })?;

            let audio_val = outputs.get(&plan.audio_output_name).ok_or_else(|| {
                DomainError::RuntimeUnavailable(format!(
                    "mimi_decoder missing output '{}'",
                    plan.audio_output_name
                ))
            })?;
            let (_, samples) = audio_val.try_extract_tensor::<f32>().map_err(|err| {
                DomainError::Internal(format!("mimi_decoder audio extract: {err}"))
            })?;

            let keep_len = if actual_frames < target_frames {
                (samples.len() * actual_frames) / target_frames
            } else {
                samples.len()
            };
            pcm.extend(samples[..keep_len].iter().map(|&s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }));

            for slot in &plan.state_slots {
                let updated = outputs.remove(&slot.output_name).ok_or_else(|| {
                    DomainError::RuntimeUnavailable(format!(
                        "mimi_decoder missing state output '{}'",
                        slot.output_name
                    ))
                })?;
                next_states.push(updated);
            }
        }

        states = next_states;
    }

    // Apply 5 ms half-cosine fade-in and fade-out (120 samples at 24 kHz) to eliminate boundary clicks.
    let fade = (pcm.len() / 2).min(120);
    if fade > 0 {
        for (i, sample) in pcm[..fade].iter_mut().enumerate() {
            let ramp = 0.5 * (1.0 - (PI * i as f32 / fade as f32).cos());
            *sample *= ramp;
        }
        let tail_start = pcm.len() - fade;
        for (i, sample) in pcm[tail_start..].iter_mut().enumerate() {
            let ramp = f32::midpoint(1.0, (PI * (i + 1) as f32 / fade as f32).cos());
            *sample *= ramp;
        }
    }

    Ok(pcm)
}

fn static_last_dim(outlet: &Outlet) -> Option<usize> {
    let shape = outlet.dtype().tensor_shape()?;
    let last = *shape.last()?;
    usize::try_from(last).ok().filter(|&v| v > 0)
}

fn outlet_rank(outlet: &Outlet) -> Option<usize> {
    outlet.dtype().tensor_shape().map(|shape| shape.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::audio::{TTS_SAMPLE_RATE, time_scale_wsola};

    #[test]
    fn normalize_to_3d_embeddings_validates_batch_and_channel_dim() {
        // [1, T, D] kept as-is.
        let ok_btd = ArrayD::from_shape_vec(vec![1, 2, 4], vec![1.0; 8]).unwrap();
        let norm = normalize_to_3d_embeddings(ok_btd, 4, "test").unwrap();
        assert_eq!(norm.shape(), &[1, 2, 4]);

        // [1, D, T] transposed to [1, T, D].
        let ok_bdt = ArrayD::from_shape_vec(vec![1, 4, 2], vec![1.0; 8]).unwrap();
        let norm = normalize_to_3d_embeddings(ok_bdt, 4, "test").unwrap();
        assert_eq!(norm.shape(), &[1, 2, 4]);

        // Batch != 1 rejected.
        let bad_batch = ArrayD::from_shape_vec(vec![2, 3, 4], vec![1.0; 24]).unwrap();
        assert!(matches!(
            normalize_to_3d_embeddings(bad_batch, 4, "test"),
            Err(DomainError::RuntimeUnavailable(_))
        ));

        // Channel dim mismatch rejected.
        let bad_dim = ArrayD::from_shape_vec(vec![1, 3, 5], vec![1.0; 15]).unwrap();
        assert!(matches!(
            normalize_to_3d_embeddings(bad_dim, 4, "test"),
            Err(DomainError::RuntimeUnavailable(_))
        ));
    }

    #[test]
    fn wsola_time_scaling_adjusts_duration_proportionally() {
        let samples: Vec<f32> = (0..12_000)
            .map(|i| (2.0 * PI * 300.0 * i as f32 / TTS_SAMPLE_RATE as f32).sin() * 0.5)
            .collect();
        let faster = time_scale_wsola(&samples, 1.5, TTS_SAMPLE_RATE);
        let slower = time_scale_wsola(&samples, 0.75, TTS_SAMPLE_RATE);
        assert!(faster.len() < samples.len());
        assert!(slower.len() > samples.len());
        assert!(faster.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(slower.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }
}
