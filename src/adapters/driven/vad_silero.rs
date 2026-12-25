use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ndarray::Array3;
use ort::session::Session;
use ort::value::TensorRef;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::{VadEngine, VadStream};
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

#[derive(Debug)]
struct SileroSessionState {
    context: [f32; CONTEXT_SAMPLES],
    lstm_state: Array3<f32>,
    pending: Vec<f32>,
    last_prob: f32,
}

impl SileroSessionState {
    fn new() -> Self {
        Self {
            context: [0.0; CONTEXT_SAMPLES],
            lstm_state: Array3::zeros(STATE_SHAPE),
            pending: Vec::new(),
            last_prob: 0.0,
        }
    }

    /// Builds the `[1, 576]` Silero v5 input window by prepending the 64-sample
    /// rolling context to an exact 512-sample chunk without zero-padding.
    fn frame_chunk(&self, chunk: &[f32; CHUNK_SAMPLES]) -> [f32; WINDOW_SAMPLES] {
        let mut window = [0.0_f32; WINDOW_SAMPLES];
        window[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        window[CONTEXT_SAMPLES..].copy_from_slice(chunk);
        window
    }

    fn update_context(&mut self, chunk: &[f32; CHUNK_SAMPLES]) {
        self.context
            .copy_from_slice(&chunk[CHUNK_SAMPLES - CONTEXT_SAMPLES..]);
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

    /// Drains all complete 512-sample chunks from `pending`, invoking `infer` on each
    /// chunk and returning the peak speech probability across processed chunks.
    /// When fewer than 512 samples are buffered, returns `last_prob` without mutating
    /// rolling context.
    fn drain_ready_chunks<F>(&mut self, mut infer: F) -> Result<f32, DomainError>
    where
        F: FnMut(
            &mut Self,
            &[f32; WINDOW_SAMPLES],
            &[f32; CHUNK_SAMPLES],
        ) -> Result<f32, DomainError>,
    {
        if self.pending.len() < CHUNK_SAMPLES {
            return Ok(self.last_prob);
        }

        let mut chunk = [0.0_f32; CHUNK_SAMPLES];
        let mut consumed = 0;
        let mut max_prob = 0.0_f32;

        while self.pending.len() - consumed >= CHUNK_SAMPLES {
            chunk.copy_from_slice(&self.pending[consumed..consumed + CHUNK_SAMPLES]);
            let window = self.frame_chunk(&chunk);
            match infer(self, &window, &chunk) {
                Ok(prob) => {
                    consumed += CHUNK_SAMPLES;
                    max_prob = max_prob.max(prob);
                    self.last_prob = prob;
                }
                Err(err) => {
                    if consumed > 0 {
                        self.pending.drain(..consumed);
                    }
                    return Err(err);
                }
            }
        }

        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        Ok(max_prob)
    }
}

pub struct SileroVadEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    session: Arc<Mutex<Option<Session>>>,
    loaded: Arc<AtomicBool>,
}

impl SileroVadEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            session: Arc::new(Mutex::new(None)),
            loaded: Arc::new(AtomicBool::new(false)),
        }
    }

    fn create_stream(&self) -> SileroVadStream {
        SileroVadStream {
            model_dir: self.model_dir.clone(),
            runtime: self.runtime.clone(),
            session: Arc::clone(&self.session),
            loaded: Arc::clone(&self.loaded),
            state: Arc::new(Mutex::new(SileroSessionState::new())),
        }
    }
}

pub struct SileroVadStream {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    session: Arc<Mutex<Option<Session>>>,
    loaded: Arc<AtomicBool>,
    state: Arc<Mutex<SileroSessionState>>,
}

fn session_sr_is_1d(session: &Session) -> bool {
    session
        .inputs()
        .iter()
        .find(|input| input.name() == "sr")
        .and_then(|input| input.dtype().tensor_shape())
        .is_some_and(|shape| !shape.is_empty())
}

fn ensure_session_loaded<'a>(
    model_dir: &Path,
    runtime: &OrtRuntime,
    guard: &'a mut Option<Session>,
    loaded: &AtomicBool,
) -> Result<&'a mut Session, DomainError> {
    if guard.is_none() {
        let onnx_path = model_dir.join(SILERO_VAD_ONNX_FILENAME);
        let session = runtime.load_session(&onnx_path)?;
        *guard = Some(session);
        loaded.store(true, Ordering::Release);
    }
    guard
        .as_mut()
        .ok_or_else(|| DomainError::Internal("vad session unexpectedly unloaded".into()))
}

fn infer_chunk(
    session: &mut Session,
    state: &mut SileroSessionState,
    window: &[f32; WINDOW_SAMPLES],
    chunk: &[f32; CHUNK_SAMPLES],
) -> Result<f32, DomainError> {
    let sr_is_1d = session_sr_is_1d(session);
    let sr_data = [SAMPLE_RATE_HZ];
    let outputs = {
        let input_tensor =
            TensorRef::from_array_view(([1_usize, WINDOW_SAMPLES], window.as_slice())).map_err(
                |err| DomainError::Internal(format!("silero vad input tensor failed: {err}")),
            )?;
        let state_tensor = TensorRef::from_array_view(state.lstm_state.view()).map_err(|err| {
            DomainError::Internal(format!("silero vad state tensor failed: {err}"))
        })?;
        let sr_tensor = if sr_is_1d {
            TensorRef::from_array_view(([1_usize], sr_data.as_slice()))
        } else {
            TensorRef::from_array_view(((), sr_data.as_slice()))
        }
        .map_err(|err| DomainError::Internal(format!("silero vad sr tensor failed: {err}")))?;

        session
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

    state.update_lstm_state(state_data)?;
    state.update_context(chunk);
    Ok(raw_prob.clamp(0.0, 1.0))
}

#[async_trait]
impl VadStream for SileroVadStream {
    async fn speech_probability(&mut self, pcm_16k: &[f32]) -> Result<f32, DomainError> {
        if pcm_16k.is_empty() {
            return Ok(0.0);
        }

        let pcm = pcm_16k.to_vec();
        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();
        let session_arc = Arc::clone(&self.session);
        let loaded_flag = Arc::clone(&self.loaded);
        let state_arc = Arc::clone(&self.state);

        tokio::task::spawn_blocking(move || {
            let mut session_state = state_arc
                .lock()
                .map_err(|_| DomainError::Internal("vad stream state lock poisoned".into()))?;
            session_state.pending.extend_from_slice(&pcm);
            if session_state.pending.len() < CHUNK_SAMPLES {
                return Ok(session_state.last_prob);
            }

            let mut session_guard = session_arc
                .lock()
                .map_err(|_| DomainError::Internal("vad session lock poisoned".into()))?;
            let session =
                ensure_session_loaded(&model_dir, &runtime, &mut session_guard, &loaded_flag)?;
            session_state.drain_ready_chunks(|state, window, chunk| {
                infer_chunk(session, state, window, chunk)
            })
        })
        .await
        .map_err(|err| DomainError::Internal(format!("silero vad worker task failed: {err}")))?
    }
}

impl VadEngine for SileroVadEngine {
    fn model_id(&self) -> &'static str {
        SILERO_VAD_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.session.lock() {
            *guard = None;
            self.loaded.store(false, Ordering::Release);
        } else {
            self.loaded.store(false, Ordering::Release);
        }
    }

    fn new_stream(&self) -> Result<Box<dyn VadStream>, DomainError> {
        Ok(Box::new(self.create_stream()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_chunk_rolls_last_64_samples_without_zero_padding() {
        let mut state = SileroSessionState::new();
        let pcm: Vec<f32> = (0..(CHUNK_SAMPLES * 2))
            .map(|idx| (idx + 1) as f32 * 0.001_f32)
            .collect();

        let chunk0: [f32; CHUNK_SAMPLES] = pcm[..CHUNK_SAMPLES].try_into().expect("chunk0");
        let window0 = state.frame_chunk(&chunk0);
        assert_eq!(window0.len(), WINDOW_SAMPLES);
        assert!(window0[..CONTEXT_SAMPLES].iter().all(|v| v.to_bits() == 0));
        assert!((window0[CONTEXT_SAMPLES] - pcm[0]).abs() < f32::EPSILON);
        assert!((window0[WINDOW_SAMPLES - 1] - pcm[CHUNK_SAMPLES - 1]).abs() < f32::EPSILON);

        state.update_context(&chunk0);
        for (offset, expected) in pcm[CHUNK_SAMPLES - CONTEXT_SAMPLES..CHUNK_SAMPLES]
            .iter()
            .enumerate()
        {
            assert!((state.context[offset] - *expected).abs() < f32::EPSILON);
        }

        let chunk1: [f32; CHUNK_SAMPLES] = pcm[CHUNK_SAMPLES..].try_into().expect("chunk1");
        let window1 = state.frame_chunk(&chunk1);
        for (offset, expected) in pcm[CHUNK_SAMPLES - CONTEXT_SAMPLES..CHUNK_SAMPLES]
            .iter()
            .enumerate()
        {
            assert!((window1[offset] - *expected).abs() < f32::EPSILON);
        }
        for (offset, expected) in pcm[CHUNK_SAMPLES..].iter().enumerate() {
            assert!((window1[CONTEXT_SAMPLES + offset] - *expected).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn frames_20ms_buffer_fifo_without_corrupting_context() {
        let mut state = SileroSessionState::new();
        let mut infer_calls = 0_usize;
        let mut observed_windows: Vec<[f32; WINDOW_SAMPLES]> = Vec::new();

        // Feed 4 x 20ms (320-sample) frames = 1280 samples total (2 full 512 chunks + 256 pending).
        let stream: Vec<f32> = (1..=1280).map(|i| i as f32 * 0.0005_f32).collect();

        // Frame 1: 320 samples -> buffered, no inference, context remains untouched.
        state.pending.extend_from_slice(&stream[0..320]);
        let p1 = state
            .drain_ready_chunks(|s, w, c| {
                infer_calls += 1;
                observed_windows.push(*w);
                s.update_context(c);
                Ok(0.42)
            })
            .expect("frame 1");
        assert_eq!(infer_calls, 0);
        assert_eq!(p1.to_bits(), 0);
        assert_eq!(state.pending.len(), 320);
        assert!(state.context.iter().all(|v| v.to_bits() == 0));

        // Frame 2: +320 = 640 -> processes exact 512 samples, leaves 128 pending.
        state.pending.extend_from_slice(&stream[320..640]);
        let p2 = state
            .drain_ready_chunks(|s, w, c| {
                infer_calls += 1;
                observed_windows.push(*w);
                s.update_context(c);
                Ok(0.73)
            })
            .expect("frame 2");
        assert_eq!(infer_calls, 1);
        assert!((p2 - 0.73).abs() < f32::EPSILON);
        assert_eq!(state.pending.len(), 128);
        // Context must hold real samples 448..512 (never zeros).
        for (i, &expected) in stream[CHUNK_SAMPLES - CONTEXT_SAMPLES..CHUNK_SAMPLES]
            .iter()
            .enumerate()
        {
            assert!((state.context[i] - expected).abs() < f32::EPSILON);
        }

        // Frame 3: 128 + 320 = 448 < 512 -> returns last_prob (0.73) without inference.
        state.pending.extend_from_slice(&stream[640..960]);
        let p3 = state
            .drain_ready_chunks(|s, w, c| {
                infer_calls += 1;
                observed_windows.push(*w);
                s.update_context(c);
                Ok(0.11)
            })
            .expect("frame 3");
        assert_eq!(infer_calls, 1);
        assert!((p3 - 0.73).abs() < f32::EPSILON);
        assert_eq!(state.pending.len(), 448);

        // Frame 4: 448 + 320 = 768 -> processes samples 512..1024, leaves 256 pending.
        state.pending.extend_from_slice(&stream[960..1280]);
        let p4 = state
            .drain_ready_chunks(|s, w, c| {
                infer_calls += 1;
                observed_windows.push(*w);
                s.update_context(c);
                Ok(0.88)
            })
            .expect("frame 4");
        assert_eq!(infer_calls, 2);
        assert!((p4 - 0.88).abs() < f32::EPSILON);
        assert_eq!(state.pending.len(), 256);

        // Second inference window must start with the real 64-sample context from chunk 0
        // followed by exact samples 512..1024.
        let expected_window1 = &stream[CHUNK_SAMPLES - CONTEXT_SAMPLES..CHUNK_SAMPLES * 2];
        assert_eq!(observed_windows[1].len(), expected_window1.len());
        for (&actual, &expected) in observed_windows[1].iter().zip(expected_window1) {
            assert!((actual - expected).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn update_lstm_state_validates_length_and_copies_in_place() {
        let mut state = SileroSessionState::new();
        let err = state
            .update_lstm_state(&[1.0_f32; STATE_ELEMENTS - 1])
            .expect_err("short state vector must fail");
        assert!(matches!(err, DomainError::Internal(_)));

        let next_state: Vec<f32> = (0..STATE_ELEMENTS).map(|i| i as f32 * 0.5_f32).collect();
        state
            .update_lstm_state(&next_state)
            .expect("matching state length should succeed");
        assert_eq!(state.lstm_state.shape(), &STATE_SHAPE);
        for (actual, expected) in state.lstm_state.iter().zip(&next_state) {
            assert!((*actual - *expected).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn lock_free_is_loaded_and_unload() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let engine = SileroVadEngine::new(tmp.path().to_path_buf(), OrtRuntime::new(1, None));
        assert!(!engine.is_loaded());

        engine.loaded.store(true, Ordering::Release);
        {
            // Holding the session mutex must never block lock-free `is_loaded()`.
            let _held = engine.session.lock().expect("lock session");
            assert!(engine.is_loaded());
        }

        engine.unload();
        assert!(!engine.is_loaded());
        assert!(engine.session.lock().expect("lock session").is_none());
    }

    #[tokio::test]
    async fn two_streams_keep_independent_session_state() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let engine = SileroVadEngine::new(tmp.path().to_path_buf(), OrtRuntime::new(1, None));

        let mut stream_a = engine.create_stream();
        let mut stream_b = engine.create_stream();

        {
            let mut state_a = stream_a.state.lock().expect("lock a");
            state_a.context.fill(0.5_f32);
            state_a.lstm_state.fill(0.25_f32);
            state_a.last_prob = 0.65_f32;
        }

        // Sub-chunk call on stream_a buffers into stream_a only and returns stream_a's last_prob.
        let prob_a = stream_a
            .speech_probability(&vec![0.1_f32; 320])
            .await
            .expect("stream_a sub-chunk");
        assert!((prob_a - 0.65_f32).abs() < f32::EPSILON);

        // Stream B remains completely untouched with its own zeroed state and empty FIFO.
        let prob_b = stream_b
            .speech_probability(&vec![0.2_f32; 160])
            .await
            .expect("stream_b sub-chunk");
        assert_eq!(prob_b.to_bits(), 0);

        let state_a = stream_a.state.lock().expect("lock a");
        let state_b = stream_b.state.lock().expect("lock b");
        assert_eq!(state_a.pending.len(), 320);
        assert_eq!(state_b.pending.len(), 160);
        assert!(
            state_a
                .context
                .iter()
                .all(|v| (*v - 0.5_f32).abs() < f32::EPSILON)
        );
        assert!(state_b.context.iter().all(|v| v.to_bits() == 0));
        assert!(
            state_a
                .lstm_state
                .iter()
                .all(|v| (*v - 0.25_f32).abs() < f32::EPSILON)
        );
        assert!(state_b.lstm_state.iter().all(|v| v.to_bits() == 0));
    }

    #[tokio::test]
    async fn missing_model_returns_model_not_installed() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let engine = SileroVadEngine::new(tmp.path().to_path_buf(), OrtRuntime::new(1, None));
        let mut stream = engine.new_stream().expect("new_stream");

        assert_eq!(
            stream
                .speech_probability(&[])
                .await
                .expect("empty input")
                .to_bits(),
            0
        );

        let frame = vec![0.0_f32; CHUNK_SAMPLES];
        let err = stream
            .speech_probability(&frame)
            .await
            .expect_err("missing silero_vad.onnx must fail");
        assert!(matches!(err, DomainError::ModelNotInstalled(_)));
        assert!(!engine.is_loaded());
    }
}
