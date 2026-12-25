use std::path::PathBuf;
use std::sync::Mutex;

use ort::session::Session;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::VadEngine;
use crate::domain::error::DomainError;

pub const SILERO_VAD_MODEL_ID: &str = "silero-vad";

pub struct SileroVadEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    session: Mutex<Option<Session>>,
}

impl SileroVadEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            session: Mutex::new(None),
        }
    }

    fn ensure_loaded(&self) -> Result<(), DomainError> {
        let mut guard = self
            .session
            .lock()
            .map_err(|_| DomainError::Internal("vad session lock poisoned".into()))?;
        if guard.is_none() {
            let onnx_path = self.model_dir.join("silero_vad.onnx");
            let session = self.runtime.load_session(&onnx_path)?;
            *guard = Some(session);
        }
        Ok(())
    }
}

impl VadEngine for SileroVadEngine {
    fn model_id(&self) -> &'static str {
        SILERO_VAD_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.session.lock().is_ok_and(|g| g.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.session.lock() {
            *guard = None;
        }
    }

    fn speech_probability(&self, pcm_16k_frame: &[f32]) -> Result<f32, DomainError> {
        self.ensure_loaded()?;
        if pcm_16k_frame.is_empty() {
            return Ok(0.0);
        }
        // Full Silero v5 LSTM state tensor execution is tracked in docs/gaps.md (G-01).
        Err(DomainError::RuntimeUnavailable(
            "Silero VAD ONNX tensor execution kernel pending completion (see docs/gaps.md G-01)"
                .into(),
        ))
    }
}
