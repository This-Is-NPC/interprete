use std::path::PathBuf;
use std::sync::Mutex;

use ndarray::Array3;
use ort::session::Session;
use ort::value::TensorRef;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::VadEngine;
use crate::domain::error::DomainError;

pub const SILERO_VAD_MODEL_ID: &str = "silero-vad";

const SILERO_VAD_ONNX_FILENAME: &str = "silero_vad.onnx";
const SAMPLE_RATE_HZ: i64 = 16_000;
const CHUNK_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const WINDOW_SAMPLES: usize = CONTEXT_SAMPLES + CHUNK_SAMPLES;
const STATE_SHAPE: [usize; 3] = [2, 1, 128];
const STATE_SHAPE_I64: [i64; 3] = [2, 1, 128];
const STATE_ELEMENTS: usize = STATE_SHAPE[0] * STATE_SHAPE[1] * STATE_SHAPE[2];

struct LoadedSession {
    session: Session,
    sr_is_1d: bool,
}

impl LoadedSession {
    fn new(session: Session) -> Self {
        let sr_is_1d = session
            .inputs()
            .iter()
            .find(|input| input.name() == "sr")
            .and_then(|input| input.dtype().tensor_shape())
            .is_some_and(|shape| !shape.is_empty());
        Self { session, sr_is_1d }
    }
}

#[derive(Debug)]
struct StreamingState {
    context: [f32; CONTEXT_SAMPLES],
    lstm_state: Array3<f32>,
}

impl StreamingState {
    fn new() -> Self {
        Self {
            context: [0.0; CONTEXT_SAMPLES],
            lstm_state: Array3::zeros(STATE_SHAPE),
        }
    }

    fn reset(&mut self) {
        self.context.fill(0.0);
        self.lstm_state.fill(0.0);
    }

    /// Builds the `[1, 576]` Silero v5 input window by prepending the 64-sample
    /// rolling context to a 512-sample chunk (zero-padding trailing samples when
    /// `chunk.len() < 512`). Returns `(window, padded_chunk)`.
    fn frame_chunk(&self, chunk: &[f32]) -> ([f32; WINDOW_SAMPLES], [f32; CHUNK_SAMPLES]) {
        let mut padded_chunk = [0.0_f32; CHUNK_SAMPLES];
        let copy_len = chunk.len().min(CHUNK_SAMPLES);
        padded_chunk[..copy_len].copy_from_slice(&chunk[..copy_len]);

        let mut window = [0.0_f32; WINDOW_SAMPLES];
        window[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        window[CONTEXT_SAMPLES..].copy_from_slice(&padded_chunk);
        (window, padded_chunk)
    }

    fn update_context(&mut self, padded_chunk: &[f32; CHUNK_SAMPLES]) {
        self.context
            .copy_from_slice(&padded_chunk[CHUNK_SAMPLES - CONTEXT_SAMPLES..]);
    }

    fn update_lstm_state(&mut self, state_data: &[f32]) -> Result<(), DomainError> {
        if state_data.len() != STATE_ELEMENTS {
            return Err(DomainError::Internal(format!(
                "silero vad stateN element count mismatch: expected {STATE_ELEMENTS}, got {}",
                state_data.len()
            )));
        }
        let slice = self.lstm_state.as_slice_mut().ok_or_else(|| {
            DomainError::Internal("silero vad state tensor not contiguous".into())
        })?;
        slice.copy_from_slice(state_data);
        Ok(())
    }
}

struct VadState {
    loaded: Option<LoadedSession>,
    streaming: StreamingState,
}

impl VadState {
    fn new() -> Self {
        Self {
            loaded: None,
            streaming: StreamingState::new(),
        }
    }
}

pub struct SileroVadEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    state: Mutex<VadState>,
}

impl SileroVadEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            state: Mutex::new(VadState::new()),
        }
    }

    fn ensure_loaded_locked<'a>(
        &self,
        guard: &'a mut VadState,
    ) -> Result<(&'a mut LoadedSession, &'a mut StreamingState), DomainError> {
        if guard.loaded.is_none() {
            let onnx_path = self.model_dir.join(SILERO_VAD_ONNX_FILENAME);
            let session = self.runtime.load_session(&onnx_path)?;
            guard.streaming.reset();
            guard.loaded = Some(LoadedSession::new(session));
        }
        let VadState { loaded, streaming } = guard;
        let loaded = loaded
            .as_mut()
            .ok_or_else(|| DomainError::Internal("vad session unexpectedly unloaded".into()))?;
        Ok((loaded, streaming))
    }
}

fn infer_chunk(
    loaded: &mut LoadedSession,
    streaming: &mut StreamingState,
    window: &[f32; WINDOW_SAMPLES],
    padded_chunk: &[f32; CHUNK_SAMPLES],
) -> Result<f32, DomainError> {
    let sr_data = [SAMPLE_RATE_HZ];
    let outputs = {
        let input_tensor =
            TensorRef::from_array_view(([1_usize, WINDOW_SAMPLES], window.as_slice())).map_err(
                |err| DomainError::Internal(format!("silero vad input tensor failed: {err}")),
            )?;
        let state_tensor =
            TensorRef::from_array_view(streaming.lstm_state.view()).map_err(|err| {
                DomainError::Internal(format!("silero vad state tensor failed: {err}"))
            })?;
        let sr_tensor = if loaded.sr_is_1d {
            TensorRef::from_array_view(([1_usize], sr_data.as_slice()))
        } else {
            TensorRef::from_array_view(((), sr_data.as_slice()))
        }
        .map_err(|err| DomainError::Internal(format!("silero vad sr tensor failed: {err}")))?;

        loaded
            .session
            .run(ort::inputs! {
                "input" => input_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor,
            })
            .map_err(|err| DomainError::Internal(format!("silero vad inference failed: {err}")))?
    };

    if outputs.len() < 2 {
        return Err(DomainError::Internal(format!(
            "silero vad expected at least 2 outputs, got {}",
            outputs.len()
        )));
    }

    let prob_value = outputs.get("output").unwrap_or(&outputs[0]);
    let (_, prob_data) = prob_value.try_extract_tensor::<f32>().map_err(|err| {
        DomainError::Internal(format!("silero vad probability extract failed: {err}"))
    })?;
    let raw_prob = prob_data
        .first()
        .copied()
        .ok_or_else(|| DomainError::Internal("silero vad probability output is empty".into()))?;
    if !raw_prob.is_finite() {
        return Err(DomainError::Internal(format!(
            "silero vad returned non-finite probability: {raw_prob}"
        )));
    }

    let state_value = outputs.get("stateN").unwrap_or(&outputs[1]);
    let (state_shape, state_data) = state_value
        .try_extract_tensor::<f32>()
        .map_err(|err| DomainError::Internal(format!("silero vad stateN extract failed: {err}")))?;
    if **state_shape != STATE_SHAPE_I64 {
        return Err(DomainError::Internal(format!(
            "silero vad stateN shape mismatch: expected {STATE_SHAPE_I64:?}, got {state_shape:?}"
        )));
    }

    streaming.update_lstm_state(state_data)?;
    streaming.update_context(padded_chunk);
    Ok(raw_prob.clamp(0.0, 1.0))
}

impl VadEngine for SileroVadEngine {
    fn model_id(&self) -> &'static str {
        SILERO_VAD_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.state.lock().is_ok_and(|guard| guard.loaded.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.loaded = None;
            guard.streaming.reset();
        }
    }

    fn speech_probability(&self, pcm_16k_frame: &[f32]) -> Result<f32, DomainError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| DomainError::Internal("vad session lock poisoned".into()))?;
        let (loaded, streaming) = self.ensure_loaded_locked(&mut guard)?;
        if pcm_16k_frame.is_empty() {
            return Ok(0.0);
        }

        let mut max_prob = 0.0_f32;
        for raw_chunk in pcm_16k_frame.chunks(CHUNK_SAMPLES) {
            let (window, padded_chunk) = streaming.frame_chunk(raw_chunk);
            let prob = infer_chunk(loaded, streaming, &window, &padded_chunk)?;
            max_prob = max_prob.max(prob);
        }
        Ok(max_prob)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_chunk_prepends_context_and_pads_short_tail() {
        let mut streaming = StreamingState::new();
        let initial_chunk = vec![0.25_f32; 200];
        let (window, padded) = streaming.frame_chunk(&initial_chunk);

        assert_eq!(window.len(), WINDOW_SAMPLES);
        assert!(window[..CONTEXT_SAMPLES].iter().all(|v| v.to_bits() == 0));
        assert!(
            window[CONTEXT_SAMPLES..CONTEXT_SAMPLES + 200]
                .iter()
                .all(|v| (*v - 0.25_f32).abs() < f32::EPSILON)
        );
        assert!(
            window[CONTEXT_SAMPLES + 200..]
                .iter()
                .all(|v| v.to_bits() == 0)
        );
        assert!(
            padded[..200]
                .iter()
                .all(|v| (*v - 0.25_f32).abs() < f32::EPSILON)
        );
        assert!(padded[200..].iter().all(|v| v.to_bits() == 0));

        streaming.update_context(&padded);
        assert!(streaming.context.iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn frame_chunk_rolls_last_64_samples_across_chunks() {
        let mut streaming = StreamingState::new();
        let pcm: Vec<f32> = (0..(CHUNK_SAMPLES + 128))
            .map(|idx| idx as f32 * 0.001_f32)
            .collect();
        let chunks: Vec<&[f32]> = pcm.chunks(CHUNK_SAMPLES).collect();
        assert_eq!(chunks.len(), 2);

        let (window0, padded0) = streaming.frame_chunk(chunks[0]);
        assert!(window0[..CONTEXT_SAMPLES].iter().all(|v| v.to_bits() == 0));
        assert!((window0[CONTEXT_SAMPLES] - pcm[0]).abs() < f32::EPSILON);
        assert!((window0[WINDOW_SAMPLES - 1] - pcm[CHUNK_SAMPLES - 1]).abs() < f32::EPSILON);

        streaming.update_context(&padded0);
        for (offset, expected) in pcm[CHUNK_SAMPLES - CONTEXT_SAMPLES..CHUNK_SAMPLES]
            .iter()
            .enumerate()
        {
            assert!((streaming.context[offset] - *expected).abs() < f32::EPSILON);
        }

        let (window1, padded1) = streaming.frame_chunk(chunks[1]);
        for (offset, expected) in pcm[CHUNK_SAMPLES - CONTEXT_SAMPLES..CHUNK_SAMPLES]
            .iter()
            .enumerate()
        {
            assert!((window1[offset] - *expected).abs() < f32::EPSILON);
        }
        for (offset, expected) in pcm[CHUNK_SAMPLES..].iter().enumerate() {
            assert!((window1[CONTEXT_SAMPLES + offset] - *expected).abs() < f32::EPSILON);
            assert!((padded1[offset] - *expected).abs() < f32::EPSILON);
        }
        assert!(
            window1[CONTEXT_SAMPLES + 128..]
                .iter()
                .all(|v| v.to_bits() == 0)
        );
    }

    #[test]
    fn update_lstm_state_validates_length_and_copies_in_place() {
        let mut streaming = StreamingState::new();
        let err = streaming
            .update_lstm_state(&[1.0_f32; STATE_ELEMENTS - 1])
            .expect_err("short state vector must fail");
        assert!(matches!(err, DomainError::Internal(_)));

        let next_state: Vec<f32> = (0..STATE_ELEMENTS).map(|i| i as f32 * 0.5_f32).collect();
        streaming
            .update_lstm_state(&next_state)
            .expect("matching state length should succeed");
        assert_eq!(streaming.lstm_state.shape(), &STATE_SHAPE);
        for (actual, expected) in streaming.lstm_state.iter().zip(&next_state) {
            assert!((*actual - *expected).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn unload_resets_context_and_lstm_state() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let engine = SileroVadEngine::new(tmp.path().to_path_buf(), OrtRuntime::new(1, None));
        {
            let mut guard = engine.state.lock().expect("lock");
            guard.streaming.context.fill(0.75_f32);
            guard.streaming.lstm_state.fill(-0.5_f32);
        }

        engine.unload();

        assert!(!engine.is_loaded());
        let guard = engine.state.lock().expect("lock");
        assert!(guard.streaming.context.iter().all(|v| v.to_bits() == 0));
        assert!(guard.streaming.lstm_state.iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn missing_model_returns_model_not_installed() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let engine = SileroVadEngine::new(tmp.path().to_path_buf(), OrtRuntime::new(1, None));

        let frame = vec![0.0_f32; CHUNK_SAMPLES];
        let err = engine
            .speech_probability(&frame)
            .expect_err("missing silero_vad.onnx must fail");
        assert!(matches!(err, DomainError::ModelNotInstalled(_)));
        assert!(!engine.is_loaded());
    }
}
