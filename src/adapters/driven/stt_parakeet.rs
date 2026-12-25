use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;
use ort::session::Session;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::{SttEngine, TranscriptResult};
use crate::domain::error::DomainError;

pub const PARAKEET_MODEL_ID: &str = "parakeet-tdt-0.6b-v3-int8";

struct ParakeetSessions {
    _encoder: Session,
    _decoder_joint: Session,
}

pub struct ParakeetSttEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    sessions: Mutex<Option<ParakeetSessions>>,
}

impl ParakeetSttEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            sessions: Mutex::new(None),
        }
    }

    fn ensure_loaded(&self) -> Result<(), DomainError> {
        let mut guard = self
            .sessions
            .lock()
            .map_err(|_| DomainError::Internal("parakeet session lock poisoned".into()))?;
        if guard.is_none() {
            let loaded = ParakeetSessions {
                _encoder: self
                    .runtime
                    .load_session(&self.model_dir.join("encoder-model.int8.onnx"))?,
                _decoder_joint: self
                    .runtime
                    .load_session(&self.model_dir.join("decoder_joint-model.int8.onnx"))?,
            };
            *guard = Some(loaded);
        }
        Ok(())
    }
}

#[async_trait]
impl SttEngine for ParakeetSttEngine {
    fn model_id(&self) -> &'static str {
        PARAKEET_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.sessions.lock().is_ok_and(|g| g.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.sessions.lock() {
            *guard = None;
        }
    }

    async fn transcribe(
        &self,
        _pcm_16k: &[f32],
        _language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError> {
        self.ensure_loaded()?;
        // Full Parakeet TDT log-mel + greedy/beam decode kernel tracked in docs/gaps.md (G-01).
        Err(DomainError::RuntimeUnavailable(
            "Parakeet TDT ONNX inference kernel pending completion (see docs/gaps.md G-01)".into(),
        ))
    }
}
