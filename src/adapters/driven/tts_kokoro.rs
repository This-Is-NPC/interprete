use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;
use ort::session::Session;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::error::DomainError;
use crate::domain::voice::{TtsEngineKind, VoicePreset};

pub const KOKORO_MODEL_ID: &str = "kokoro-82m-onnx";

pub struct KokoroTtsEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    session: Mutex<Option<Session>>,
}

impl KokoroTtsEngine {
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
            .map_err(|_| DomainError::Internal("kokoro session lock poisoned".into()))?;
        if guard.is_none() {
            let onnx_path = self.model_dir.join("kokoro-v1.0.onnx");
            let session = self.runtime.load_session(&onnx_path)?;
            *guard = Some(session);
        }
        Ok(())
    }
}

#[async_trait]
impl TtsEngine for KokoroTtsEngine {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::Kokoro
    }

    fn model_id(&self) -> &'static str {
        KOKORO_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.session.lock().is_ok_and(|g| g.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.session.lock() {
            *guard = None;
        }
    }

    async fn synthesize(
        &self,
        _preset: &VoicePreset,
        _text: &str,
        _speed_override: Option<f32>,
        _language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError> {
        self.ensure_loaded()?;
        // Full Kokoro G2P + style tensor SLERP inference kernel tracked in docs/gaps.md (G-01).
        Err(DomainError::RuntimeUnavailable(
            "Kokoro-82M ONNX inference kernel pending completion (see docs/gaps.md G-01)".into(),
        ))
    }
}
