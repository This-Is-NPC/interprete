use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;
use ort::session::Session;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::error::DomainError;
use crate::domain::voice::{TtsEngineKind, VoicePreset};

pub const POCKET_TTS_MODEL_ID: &str = "pocket-tts-onnx";

struct PocketSessions {
    _mimi_encoder: Session,
    _text_conditioner: Session,
    _flow_lm: Session,
    _mimi_decoder: Session,
}

pub struct PocketTtsEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    sessions: Mutex<Option<PocketSessions>>,
}

impl PocketTtsEngine {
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
            .map_err(|_| DomainError::Internal("pocket_tts session lock poisoned".into()))?;
        if guard.is_none() {
            let loaded = PocketSessions {
                _mimi_encoder: self
                    .runtime
                    .load_session(&self.model_dir.join("mimi_encoder.onnx"))?,
                _text_conditioner: self
                    .runtime
                    .load_session(&self.model_dir.join("text_conditioner.onnx"))?,
                _flow_lm: self
                    .runtime
                    .load_session(&self.model_dir.join("flow_lm_main.onnx"))?,
                _mimi_decoder: self
                    .runtime
                    .load_session(&self.model_dir.join("mimi_decoder.onnx"))?,
            };
            *guard = Some(loaded);
        }
        Ok(())
    }
}

#[async_trait]
impl TtsEngine for PocketTtsEngine {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::PocketTts
    }

    fn model_id(&self) -> &'static str {
        POCKET_TTS_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.sessions.lock().is_ok_and(|g| g.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.sessions.lock() {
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
        // Full Pocket TTS Mimi/FlowLM conditioning & decoding loop tracked in docs/gaps.md (G-01).
        Err(DomainError::RuntimeUnavailable(
            "Pocket TTS ONNX inference kernel pending completion (see docs/gaps.md G-01)".into(),
        ))
    }
}
