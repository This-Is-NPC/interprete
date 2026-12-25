use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ndarray::{Array3, ArrayD};
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::{Outlet, TensorElementType, TensorRef};

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::adapters::driven::parakeet_mel::{
    EmittedToken, N_MELS, SAMPLE_RATE, TdtStepDecision, Vocab, advance_tdt_cursor, decode_tdt_step,
    extract_nemo_mel_128,
};
use crate::application::ports::{SttEngine, TranscriptResult, TranscriptSegment};
use crate::domain::error::DomainError;

pub const PARAKEET_MODEL_ID: &str = "parakeet-tdt-0.6b-v3-int8";

const DEFAULT_LSTM_LAYERS: usize = 2;
const DEFAULT_LSTM_HIDDEN: usize = 640;
const MAX_STT_AUDIO_SECS: usize = 600;
const MAX_STT_AUDIO_SAMPLES: usize = MAX_STT_AUDIO_SECS * SAMPLE_RATE;
const STT_WINDOW_SAMPLES: usize = 30 * SAMPLE_RATE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntDtype {
    I32,
    I64,
}

impl IntDtype {
    fn from_outlet(outlet: Option<&Outlet>, default: Self) -> Self {
        match outlet.and_then(|o| o.dtype().tensor_type()) {
            Some(TensorElementType::Int32) => Self::I32,
            Some(TensorElementType::Int64) => Self::I64,
            _ => default,
        }
    }
}

struct PreprocessorSpec {
    waveforms_name: String,
    lengths_name: String,
    lengths_dtype: IntDtype,
    features_out: String,
    lengths_out: Option<String>,
}

struct EncoderSpec {
    audio_signal_name: String,
    length_name: String,
    length_dtype: IntDtype,
    outputs_name: String,
    encoded_lengths_name: Option<String>,
}

struct DecoderJointSpec {
    encoder_outputs_name: String,
    targets_name: String,
    targets_dtype: IntDtype,
    target_length_name: String,
    target_length_dtype: IntDtype,
    state_1_in: String,
    state_2_in: String,
    outputs_name: String,
    state_1_out: String,
    state_2_out: String,
    lstm_layers: usize,
    lstm_hidden: usize,
    expected_encoder_dim: Option<usize>,
    use_positional_inputs: bool,
}

struct ParakeetSessions {
    preprocessor: Option<(Session, PreprocessorSpec)>,
    encoder: Session,
    encoder_spec: EncoderSpec,
    decoder_joint: Session,
    decoder_spec: DecoderJointSpec,
    vocab: Vocab,
}

pub struct ParakeetSttEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    sessions: Arc<Mutex<Option<ParakeetSessions>>>,
    loaded: Arc<AtomicBool>,
}

impl ParakeetSttEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            sessions: Arc::new(Mutex::new(None)),
            loaded: Arc::new(AtomicBool::new(false)),
        }
    }

    fn load_sessions(
        model_dir: &std::path::Path,
        runtime: &OrtRuntime,
    ) -> Result<ParakeetSessions, DomainError> {
        let vocab = Vocab::from_file(&model_dir.join("vocab.txt"))?;
        let encoder = runtime.load_session(&model_dir.join("encoder-model.int8.onnx"))?;
        let decoder_joint =
            runtime.load_session(&model_dir.join("decoder_joint-model.int8.onnx"))?;

        let encoder_spec = inspect_encoder(&encoder)?;
        let decoder_spec = inspect_decoder_joint(&decoder_joint)?;

        let nemo_path = model_dir.join("nemo128.onnx");
        let preprocessor = if nemo_path.exists() {
            let session = runtime.load_session(&nemo_path)?;
            let spec = inspect_preprocessor(&session)?;
            Some((session, spec))
        } else {
            None
        };

        Ok(ParakeetSessions {
            preprocessor,
            encoder,
            encoder_spec,
            decoder_joint,
            decoder_spec,
            vocab,
        })
    }
}

#[async_trait]
impl SttEngine for ParakeetSttEngine {
    fn model_id(&self) -> &'static str {
        PARAKEET_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.sessions.lock() {
            *guard = None;
            self.loaded.store(false, Ordering::Release);
        }
    }

    async fn transcribe(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError> {
        if pcm_16k.len() > MAX_STT_AUDIO_SAMPLES {
            return Err(DomainError::Validation(format!(
                "audio exceeds maximum supported duration of {MAX_STT_AUDIO_SECS}s"
            )));
        }

        let sessions = Arc::clone(&self.sessions);
        let loaded_flag = Arc::clone(&self.loaded);
        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();
        let pcm = pcm_16k.to_vec();
        let language_label = language
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("auto")
            .to_string();

        tokio::task::spawn_blocking(move || {
            let mut guard = sessions
                .lock()
                .map_err(|_| DomainError::Internal("parakeet session lock poisoned".into()))?;
            if guard.is_none() {
                let loaded = Self::load_sessions(&model_dir, &runtime)?;
                *guard = Some(loaded);
                loaded_flag.store(true, Ordering::Release);
            }
            let loaded = guard
                .as_mut()
                .ok_or_else(|| DomainError::Internal("parakeet sessions missing".into()))?;
            run_parakeet_inference(loaded, &pcm, language_label)
        })
        .await
        .map_err(|err| DomainError::Internal(format!("parakeet worker join error: {err}")))?
    }
}

fn samples_to_ms(samples: usize) -> u64 {
    (samples as u64).saturating_mul(1_000) / (SAMPLE_RATE as u64)
}

fn merge_window_output(
    texts: &mut Vec<String>,
    all_segments: &mut Vec<TranscriptSegment>,
    window_text: String,
    window_segments: Vec<TranscriptSegment>,
    offset_ms: u64,
) {
    if !window_text.is_empty() {
        texts.push(window_text);
    }
    for mut seg in window_segments {
        seg.start_ms = seg.start_ms.saturating_add(offset_ms);
        seg.end_ms = seg.end_ms.saturating_add(offset_ms);
        all_segments.push(seg);
    }
}

fn run_parakeet_inference(
    loaded: &mut ParakeetSessions,
    pcm_16k: &[f32],
    language: String,
) -> Result<TranscriptResult, DomainError> {
    let duration_ms = samples_to_ms(pcm_16k.len());
    if pcm_16k.is_empty() {
        return Ok(TranscriptResult {
            text: String::new(),
            language,
            duration_ms: 0,
            segments: Vec::new(),
        });
    }

    if pcm_16k.len() <= STT_WINDOW_SAMPLES {
        let (text, segments) = run_parakeet_window(loaded, pcm_16k)?;
        return Ok(TranscriptResult {
            text,
            language,
            duration_ms,
            segments,
        });
    }

    let mut texts: Vec<String> = Vec::new();
    let mut all_segments: Vec<TranscriptSegment> = Vec::new();
    for (window_idx, chunk) in pcm_16k.chunks(STT_WINDOW_SAMPLES).enumerate() {
        let (window_text, window_segments) = run_parakeet_window(loaded, chunk)?;
        let offset_ms = samples_to_ms(window_idx * STT_WINDOW_SAMPLES);
        merge_window_output(
            &mut texts,
            &mut all_segments,
            window_text,
            window_segments,
            offset_ms,
        );
    }

    Ok(TranscriptResult {
        text: texts.join(" "),
        language,
        duration_ms,
        segments: all_segments,
    })
}

fn run_parakeet_window(
    loaded: &mut ParakeetSessions,
    pcm_16k: &[f32],
) -> Result<(String, Vec<TranscriptSegment>), DomainError> {
    let (mel, mel_len) = extract_features(loaded, pcm_16k)?;
    if mel_len == 0 {
        return Ok((String::new(), Vec::new()));
    }

    let (enc_outputs, enc_dim, t_enc_stride, t_enc) = run_encoder(loaded, &mel, mel_len)?;
    if t_enc == 0 {
        return Ok((String::new(), Vec::new()));
    }

    let emitted = run_tdt_greedy_decode(loaded, &enc_outputs, enc_dim, t_enc_stride, t_enc)?;
    Ok(loaded.vocab.detokenize_with_timestamps(&emitted))
}

fn extract_features(
    loaded: &mut ParakeetSessions,
    pcm_16k: &[f32],
) -> Result<(Array3<f32>, i64), DomainError> {
    let Some((session, spec)) = loaded.preprocessor.as_mut() else {
        let mel = extract_nemo_mel_128(pcm_16k);
        let len = mel.shape()[2] as i64;
        return Ok((mel, len));
    };

    let clean_pcm: Cow<'_, [f32]> = if pcm_16k.iter().all(|s| s.is_finite()) {
        Cow::Borrowed(pcm_16k)
    } else {
        Cow::Owned(
            pcm_16k
                .iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 })
                .collect(),
        )
    };

    let n_samples = clean_pcm.len();
    let len_i32 = [n_samples as i32];
    let len_i64 = [n_samples as i64];

    let wav_val: SessionInputValue<'_> =
        TensorRef::from_array_view(([1usize, n_samples], clean_pcm.as_ref()))
            .map_err(|err| ort_err("nemo128 waveforms tensor", &err))?
            .into();
    let len_val = make_1d_int_input(spec.lengths_dtype, &len_i32, &len_i64)?;

    let inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
        (Cow::Borrowed(spec.waveforms_name.as_str()), wav_val),
        (Cow::Borrowed(spec.lengths_name.as_str()), len_val),
    ];

    let outputs = session
        .run(inputs)
        .map_err(|err| ort_err("nemo128 inference", &err))?;

    let feat_val = output_by_name_or_index(&outputs, &spec.features_out, 0)?;
    let feat_view = feat_val
        .try_extract_array::<f32>()
        .map_err(|err| ort_err("nemo128 features extract", &err))?;
    let mel = to_mel_array3(&feat_view)?;

    let mel_len = if let Some(len_name) = &spec.lengths_out {
        let len_out = output_by_name_or_index(&outputs, len_name, 1)?;
        extract_first_i64(len_out)?.clamp(0, mel.shape()[2] as i64)
    } else {
        mel.shape()[2] as i64
    };

    Ok((mel, mel_len))
}

fn to_mel_array3(view: &ndarray::ArrayViewD<'_, f32>) -> Result<Array3<f32>, DomainError> {
    let shape = view.shape();
    if shape.len() != 3 || shape[0] != 1 {
        return Err(DomainError::RuntimeUnavailable(format!(
            "unexpected nemo128 features shape: {shape:?}"
        )));
    }
    if shape[1] == N_MELS {
        view.to_owned()
            .into_dimensionality::<ndarray::Ix3>()
            .map_err(|err| DomainError::RuntimeUnavailable(format!("mel shape conversion: {err}")))
    } else if shape[2] == N_MELS {
        let owned: ArrayD<f32> = view.to_owned();
        let arr3 = owned.into_dimensionality::<ndarray::Ix3>().map_err(|err| {
            DomainError::RuntimeUnavailable(format!("mel shape conversion: {err}"))
        })?;
        Ok(arr3
            .permuted_axes([0, 2, 1])
            .as_standard_layout()
            .into_owned())
    } else {
        Err(DomainError::RuntimeUnavailable(format!(
            "nemo128 features missing {N_MELS}-bin mel axis: {shape:?}"
        )))
    }
}

fn run_encoder(
    loaded: &mut ParakeetSessions,
    mel: &Array3<f32>,
    mel_len: i64,
) -> Result<(Vec<f32>, usize, usize, usize), DomainError> {
    let spec = &loaded.encoder_spec;
    let len_i32 = [mel_len as i32];
    let len_i64 = [mel_len];

    let mel_std = mel.as_standard_layout();
    let audio_val: SessionInputValue<'_> = TensorRef::from_array_view(mel_std.view())
        .map_err(|err| ort_err("encoder audio_signal tensor", &err))?
        .into();
    let len_val = make_1d_int_input(spec.length_dtype, &len_i32, &len_i64)?;

    let inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
        (Cow::Borrowed(spec.audio_signal_name.as_str()), audio_val),
        (Cow::Borrowed(spec.length_name.as_str()), len_val),
    ];

    let outputs = loaded
        .encoder
        .run(inputs)
        .map_err(|err| ort_err("parakeet encoder inference", &err))?;

    let enc_val = output_by_name_or_index(&outputs, &spec.outputs_name, 0)?;
    let (enc_shape, enc_slice) = enc_val
        .try_extract_tensor::<f32>()
        .map_err(|err| ort_err("parakeet encoder outputs extract", &err))?;

    if enc_shape.len() != 3 || enc_shape[0] != 1 {
        return Err(DomainError::RuntimeUnavailable(format!(
            "unexpected encoder outputs shape: {enc_shape:?}"
        )));
    }

    let dim1 = enc_shape[1] as usize;
    let dim2 = enc_shape[2] as usize;

    // FastConformer ONNX exports [1, D, T_enc]. Handle transposed [1, T_enc, D] defensively.
    let (enc_data, enc_dim, t_enc_total) = if loaded
        .decoder_spec
        .expected_encoder_dim
        .is_some_and(|expected| expected == dim2 && expected != dim1)
    {
        let mut transposed = vec![0.0_f32; dim1 * dim2];
        for t in 0..dim1 {
            for d in 0..dim2 {
                transposed[d * dim1 + t] = enc_slice[t * dim2 + d];
            }
        }
        (transposed, dim2, dim1)
    } else {
        (enc_slice.to_vec(), dim1, dim2)
    };

    let t_enc = if let Some(len_name) = &spec.encoded_lengths_name {
        let len_val = output_by_name_or_index(&outputs, len_name, 1)?;
        extract_first_i64(len_val)?.clamp(0, t_enc_total as i64) as usize
    } else {
        t_enc_total
    };

    Ok((enc_data, enc_dim, t_enc_total, t_enc))
}

fn run_tdt_greedy_decode(
    loaded: &mut ParakeetSessions,
    enc_data: &[f32],
    enc_dim: usize,
    t_enc_stride: usize,
    t_enc: usize,
) -> Result<Vec<EmittedToken>, DomainError> {
    let vocab_size = loaded.vocab.len();
    let blank_id = loaded.vocab.blank_id();
    let state_shape = [
        loaded.decoder_spec.lstm_layers,
        1,
        loaded.decoder_spec.lstm_hidden,
    ];
    let state_elems = loaded.decoder_spec.lstm_layers * loaded.decoder_spec.lstm_hidden;

    let mut hidden_state = vec![0.0_f32; state_elems];
    let mut cell_state = vec![0.0_f32; state_elems];
    let mut enc_frame = vec![0.0_f32; enc_dim];

    let mut last_token = blank_id;
    let mut emitted: Vec<EmittedToken> = Vec::new();
    let mut frame_idx: usize = 0;
    let mut emitted_on_frame: usize = 0;

    while frame_idx < t_enc {
        for (d, slot) in enc_frame.iter_mut().enumerate() {
            *slot = enc_data[d * t_enc_stride + frame_idx];
        }

        let decision = run_decoder_joint_step(
            &mut loaded.decoder_joint,
            &loaded.decoder_spec,
            &enc_frame,
            last_token,
            state_shape,
            &mut hidden_state,
            &mut cell_state,
            vocab_size,
            blank_id,
        )?;

        if !decision.is_blank {
            let token_end_frame = frame_idx
                .saturating_add(decision.duration.max(1))
                .min(t_enc);
            emitted.push(EmittedToken {
                token_id: decision.token as usize,
                start_frame: frame_idx,
                end_frame: token_end_frame,
            });
            last_token = decision.token;
        }

        (frame_idx, emitted_on_frame) = advance_tdt_cursor(frame_idx, emitted_on_frame, decision);
    }

    Ok(emitted)
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_joint_step(
    decoder_joint: &mut Session,
    spec: &DecoderJointSpec,
    enc_frame: &[f32],
    last_token: u32,
    state_shape: [usize; 3],
    hidden_state: &mut [f32],
    cell_state: &mut [f32],
    vocab_size: usize,
    blank_id: u32,
) -> Result<TdtStepDecision, DomainError> {
    let target_i32 = [last_token as i32];
    let target_i64 = [i64::from(last_token)];
    let target_len_i32 = [1_i32];
    let target_len_i64 = [1_i64];

    let enc_val: SessionInputValue<'_> =
        TensorRef::from_array_view(([1usize, enc_frame.len(), 1], enc_frame))
            .map_err(|err| ort_err("decoder encoder_outputs tensor", &err))?
            .into();
    let target_val = make_2d_int_input(spec.targets_dtype, &target_i32, &target_i64)?;
    let target_len_val =
        make_1d_int_input(spec.target_length_dtype, &target_len_i32, &target_len_i64)?;
    let hidden_in: SessionInputValue<'_> =
        TensorRef::from_array_view((state_shape, &*hidden_state))
            .map_err(|err| ort_err("decoder input_states_1 tensor", &err))?
            .into();
    let cell_in: SessionInputValue<'_> = TensorRef::from_array_view((state_shape, &*cell_state))
        .map_err(|err| ort_err("decoder input_states_2 tensor", &err))?
        .into();

    let outputs = if spec.use_positional_inputs {
        let inputs: [SessionInputValue<'_>; 5] =
            [enc_val, target_val, target_len_val, hidden_in, cell_in];
        decoder_joint.run(inputs)
    } else {
        let inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
            (Cow::Borrowed(spec.encoder_outputs_name.as_str()), enc_val),
            (Cow::Borrowed(spec.targets_name.as_str()), target_val),
            (
                Cow::Borrowed(spec.target_length_name.as_str()),
                target_len_val,
            ),
            (Cow::Borrowed(spec.state_1_in.as_str()), hidden_in),
            (Cow::Borrowed(spec.state_2_in.as_str()), cell_in),
        ];
        decoder_joint.run(inputs)
    }
    .map_err(|err| ort_err("parakeet decoder_joint inference", &err))?;

    let logits_val = output_by_name_or_index(&outputs, &spec.outputs_name, 0)?;
    let (_, logits) = logits_val
        .try_extract_tensor::<f32>()
        .map_err(|err| ort_err("parakeet logits extract", &err))?;

    let decision = decode_tdt_step(logits, vocab_size, blank_id)?;

    if !decision.is_blank {
        let out_len = outputs.len();
        let hidden_out =
            output_by_name_or_index(&outputs, &spec.state_1_out, out_len.saturating_sub(2))?;
        let cell_out =
            output_by_name_or_index(&outputs, &spec.state_2_out, out_len.saturating_sub(1))?;

        let (_, next_hidden) = hidden_out
            .try_extract_tensor::<f32>()
            .map_err(|err| ort_err("parakeet output_states_1 extract", &err))?;
        let (_, next_cell) = cell_out
            .try_extract_tensor::<f32>()
            .map_err(|err| ort_err("parakeet output_states_2 extract", &err))?;

        if next_hidden.len() != hidden_state.len() || next_cell.len() != cell_state.len() {
            return Err(DomainError::RuntimeUnavailable(format!(
                "parakeet LSTM state size mismatch: expected {}, got ({}, {})",
                hidden_state.len(),
                next_hidden.len(),
                next_cell.len()
            )));
        }
        hidden_state.copy_from_slice(next_hidden);
        cell_state.copy_from_slice(next_cell);
    }

    Ok(decision)
}

fn inspect_preprocessor(session: &Session) -> Result<PreprocessorSpec, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 2 || outputs.is_empty() {
        return Err(DomainError::RuntimeUnavailable(format!(
            "invalid nemo128.onnx signature: {} inputs, {} outputs",
            inputs.len(),
            outputs.len()
        )));
    }

    let wav_in =
        find_outlet(inputs, &["waveforms", "audio_signal", "input_signal"]).unwrap_or(&inputs[0]);
    let len_in = find_outlet(inputs, &["waveforms_lens", "length", "input_signal_length"])
        .unwrap_or(&inputs[1]);
    let feat_out = find_outlet(outputs, &["features", "processed_signal"]).unwrap_or(&outputs[0]);
    let len_out = find_outlet(outputs, &["features_lens", "processed_signal_length"])
        .or_else(|| outputs.get(1));

    Ok(PreprocessorSpec {
        waveforms_name: wav_in.name().to_string(),
        lengths_name: len_in.name().to_string(),
        lengths_dtype: IntDtype::from_outlet(Some(len_in), IntDtype::I64),
        features_out: feat_out.name().to_string(),
        lengths_out: len_out.map(|o| o.name().to_string()),
    })
}

fn inspect_encoder(session: &Session) -> Result<EncoderSpec, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 2 || outputs.is_empty() {
        return Err(DomainError::RuntimeUnavailable(format!(
            "invalid encoder-model.int8.onnx signature: {} inputs, {} outputs",
            inputs.len(),
            outputs.len()
        )));
    }

    let audio_in = find_outlet(inputs, &["audio_signal", "features"]).unwrap_or(&inputs[0]);
    let length_in = find_outlet(inputs, &["length", "features_lens"]).unwrap_or(&inputs[1]);
    let enc_out = find_outlet(outputs, &["outputs", "encoder_outputs"]).unwrap_or(&outputs[0]);
    let enc_len_out =
        find_outlet(outputs, &["encoded_lengths", "output_lengths"]).or_else(|| outputs.get(1));

    Ok(EncoderSpec {
        audio_signal_name: audio_in.name().to_string(),
        length_name: length_in.name().to_string(),
        length_dtype: IntDtype::from_outlet(Some(length_in), IntDtype::I64),
        outputs_name: enc_out.name().to_string(),
        encoded_lengths_name: enc_len_out.map(|o| o.name().to_string()),
    })
}

fn inspect_decoder_joint(session: &Session) -> Result<DecoderJointSpec, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 5 || outputs.len() < 3 {
        return Err(DomainError::RuntimeUnavailable(format!(
            "invalid decoder_joint-model.int8.onnx signature: {} inputs, {} outputs",
            inputs.len(),
            outputs.len()
        )));
    }

    let enc_in = find_outlet(inputs, &["encoder_outputs"]).unwrap_or(&inputs[0]);
    let targets_in = find_outlet(inputs, &["targets"]).unwrap_or(&inputs[1]);
    let target_len_in = find_outlet(inputs, &["target_length"]).unwrap_or(&inputs[2]);
    let state_1_in = find_outlet(inputs, &["input_states_1", "states_1"]).unwrap_or(&inputs[3]);
    let state_2_in = find_outlet(inputs, &["input_states_2", "states_2"]).unwrap_or(&inputs[4]);

    let logits_out = find_outlet(outputs, &["outputs", "logits"]).unwrap_or(&outputs[0]);
    let state_1_out = find_outlet(outputs, &["output_states_1", "states_1"])
        .unwrap_or(&outputs[outputs.len() - 2]);
    let state_2_out = find_outlet(outputs, &["output_states_2", "states_2"])
        .unwrap_or(&outputs[outputs.len() - 1]);

    let (lstm_layers, lstm_hidden) = parse_lstm_state_dims(state_1_in);
    let expected_encoder_dim = enc_in
        .dtype()
        .tensor_shape()
        .and_then(|shape| shape.get(1).copied())
        .and_then(|dim| usize::try_from(dim).ok())
        .filter(|&dim| dim > 0);

    let use_positional_inputs = inputs.len() == 5
        && inputs[0].name() == enc_in.name()
        && inputs[1].name() == targets_in.name()
        && inputs[2].name() == target_len_in.name()
        && inputs[3].name() == state_1_in.name()
        && inputs[4].name() == state_2_in.name();

    Ok(DecoderJointSpec {
        encoder_outputs_name: enc_in.name().to_string(),
        targets_name: targets_in.name().to_string(),
        targets_dtype: IntDtype::from_outlet(Some(targets_in), IntDtype::I32),
        target_length_name: target_len_in.name().to_string(),
        target_length_dtype: IntDtype::from_outlet(Some(target_len_in), IntDtype::I32),
        state_1_in: state_1_in.name().to_string(),
        state_2_in: state_2_in.name().to_string(),
        outputs_name: logits_out.name().to_string(),
        state_1_out: state_1_out.name().to_string(),
        state_2_out: state_2_out.name().to_string(),
        lstm_layers,
        lstm_hidden,
        expected_encoder_dim,
        use_positional_inputs,
    })
}

fn parse_lstm_state_dims(outlet: &Outlet) -> (usize, usize) {
    let Some(shape) = outlet.dtype().tensor_shape() else {
        return (DEFAULT_LSTM_LAYERS, DEFAULT_LSTM_HIDDEN);
    };
    if shape.len() != 3 {
        return (DEFAULT_LSTM_LAYERS, DEFAULT_LSTM_HIDDEN);
    }
    let layers = usize::try_from(shape[0])
        .ok()
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_LSTM_LAYERS);
    let hidden = usize::try_from(shape[2])
        .ok()
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_LSTM_HIDDEN);
    (layers, hidden)
}

fn find_outlet<'a>(outlets: &'a [Outlet], candidates: &[&str]) -> Option<&'a Outlet> {
    for &name in candidates {
        if let Some(found) = outlets.iter().find(|o| o.name() == name) {
            return Some(found);
        }
    }
    None
}

fn output_by_name_or_index<'a>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
    fallback_idx: usize,
) -> Result<&'a ort::value::DynValue, DomainError> {
    if !name.is_empty()
        && let Some(val) = outputs.get(name)
    {
        return Ok(val);
    }
    if fallback_idx < outputs.len() {
        return Ok(&outputs[fallback_idx]);
    }
    Err(DomainError::RuntimeUnavailable(format!(
        "missing ONNX output '{name}' (index {fallback_idx})"
    )))
}

fn make_1d_int_input<'a>(
    dtype: IntDtype,
    val_i32: &'a [i32; 1],
    val_i64: &'a [i64; 1],
) -> Result<SessionInputValue<'a>, DomainError> {
    match dtype {
        IntDtype::I32 => TensorRef::from_array_view(([1usize], val_i32.as_slice()))
            .map(Into::into)
            .map_err(|err| ort_err("i32 length tensor", &err)),
        IntDtype::I64 => TensorRef::from_array_view(([1usize], val_i64.as_slice()))
            .map(Into::into)
            .map_err(|err| ort_err("i64 length tensor", &err)),
    }
}

fn make_2d_int_input<'a>(
    dtype: IntDtype,
    val_i32: &'a [i32; 1],
    val_i64: &'a [i64; 1],
) -> Result<SessionInputValue<'a>, DomainError> {
    match dtype {
        IntDtype::I32 => TensorRef::from_array_view(([1usize, 1], val_i32.as_slice()))
            .map(Into::into)
            .map_err(|err| ort_err("i32 target tensor", &err)),
        IntDtype::I64 => TensorRef::from_array_view(([1usize, 1], val_i64.as_slice()))
            .map(Into::into)
            .map_err(|err| ort_err("i64 target tensor", &err)),
    }
}

fn extract_first_i64(val: &ort::value::DynValue) -> Result<i64, DomainError> {
    if let Some(TensorElementType::Int32) = val.dtype().tensor_type() {
        let (_, data) = val
            .try_extract_tensor::<i32>()
            .map_err(|err| ort_err("extract i32 length", &err))?;
        data.first()
            .copied()
            .map(i64::from)
            .ok_or_else(|| DomainError::RuntimeUnavailable("empty i32 length tensor".into()))
    } else {
        let (_, data) = val
            .try_extract_tensor::<i64>()
            .map_err(|err| ort_err("extract i64 length", &err))?;
        data.first()
            .copied()
            .ok_or_else(|| DomainError::RuntimeUnavailable("empty i64 length tensor".into()))
    }
}

fn ort_err(context: &str, err: &ort::Error) -> DomainError {
    DomainError::RuntimeUnavailable(format!("{context}: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn missing_model_dir_returns_model_not_installed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = ParakeetSttEngine::new(dir.path().to_path_buf(), runtime);

        assert_eq!(engine.model_id(), PARAKEET_MODEL_ID);
        assert!(!engine.is_loaded());

        let err = engine
            .transcribe(&[0.0_f32; 1_600], Some("en"))
            .await
            .expect_err("missing model files must fail");
        assert!(
            matches!(err, DomainError::ModelNotInstalled(_)),
            "expected ModelNotInstalled, got {err:?}"
        );
        assert!(!engine.is_loaded());
    }

    #[tokio::test]
    async fn vocab_present_but_missing_encoder_returns_model_not_installed() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("vocab.txt"), "<unk> 0\n<blk> 1\n").expect("write vocab");
        let runtime = OrtRuntime::new(1, None);
        let engine = ParakeetSttEngine::new(dir.path().to_path_buf(), runtime);

        let err = engine
            .transcribe(&[0.0_f32; 1_600], None)
            .await
            .expect_err("missing encoder-model.int8.onnx must fail");
        assert!(
            matches!(err, DomainError::ModelNotInstalled(_)),
            "expected ModelNotInstalled, got {err:?}"
        );
        engine.unload();
        assert!(!engine.is_loaded());
    }

    #[tokio::test]
    async fn audio_exceeding_max_duration_fails_validation_before_loading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = ParakeetSttEngine::new(dir.path().to_path_buf(), runtime);

        let oversized = vec![0.0_f32; MAX_STT_AUDIO_SAMPLES + 1];
        let err = engine
            .transcribe(&oversized, Some("en"))
            .await
            .expect_err("audio > 600s must be rejected before loading sessions");
        assert!(
            matches!(
                err,
                DomainError::Validation(ref msg)
                    if msg == "audio exceeds maximum supported duration of 600s"
            ),
            "expected Validation error for >600s audio, got {err:?}"
        );
        assert!(!engine.is_loaded());
    }

    #[test]
    fn is_loaded_is_lock_free_while_sessions_mutex_is_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = ParakeetSttEngine::new(dir.path().to_path_buf(), runtime);

        let guard = engine.sessions.lock().expect("lock sessions");
        assert!(!engine.is_loaded());
        engine.loaded.store(true, Ordering::Release);
        assert!(engine.is_loaded());
        drop(guard);

        engine.unload();
        assert!(!engine.is_loaded());
    }

    #[test]
    fn windowed_merge_offsets_timestamps_and_skips_empty_windows() {
        let mut texts = Vec::new();
        let mut segments = Vec::new();

        merge_window_output(
            &mut texts,
            &mut segments,
            "first chunk".to_string(),
            vec![TranscriptSegment {
                start_ms: 80,
                end_ms: 480,
                text: "first".to_string(),
            }],
            samples_to_ms(0),
        );
        merge_window_output(
            &mut texts,
            &mut segments,
            String::new(),
            Vec::new(),
            samples_to_ms(STT_WINDOW_SAMPLES),
        );
        merge_window_output(
            &mut texts,
            &mut segments,
            "third chunk".to_string(),
            vec![TranscriptSegment {
                start_ms: 160,
                end_ms: 560,
                text: "third".to_string(),
            }],
            samples_to_ms(2 * STT_WINDOW_SAMPLES),
        );

        assert_eq!(texts.join(" "), "first chunk third chunk");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].start_ms, 80);
        assert_eq!(segments[0].end_ms, 480);
        assert_eq!(segments[1].start_ms, 60_160);
        assert_eq!(segments[1].end_ms, 60_560);
    }
}
