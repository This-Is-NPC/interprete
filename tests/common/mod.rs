#![allow(dead_code)]

use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use interprete::adapters::driven::model_cache::FsModelCache;
use interprete::adapters::driven::opus_codec::LibOpusCodec;
use interprete::adapters::driven::tts_pocket::{
    MAX_REFERENCE_AUDIO_BYTES, MAX_REFERENCE_AUDIO_SECS, MIN_REFERENCE_AUDIO_SECS,
};
use interprete::application::ports::{
    AudioCodec, ModelRepository, SttEngine, SynthesisOutput, TranscriptResult, TranscriptSegment,
    TtsEngine, VadEngine, VadStream,
};
use interprete::composition::app::AppContainer;
use interprete::composition::config::AppConfig;
use interprete::domain::audio::validate_reference_wav;
use interprete::domain::error::DomainError;
use interprete::domain::voice::{
    BaseVoiceInfo, MAX_SPEED, MIN_SPEED, TtsEngineKind, VoiceSpec, builtin_base_voices,
};
use tempfile::TempDir;

pub struct SyntheticStt {
    loaded: AtomicBool,
}

impl SyntheticStt {
    pub fn new() -> Self {
        Self {
            loaded: AtomicBool::new(false),
        }
    }
}

#[async_trait]
impl SttEngine for SyntheticStt {
    fn model_id(&self) -> &'static str {
        "parakeet-tdt-0.6b-v3-int8"
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }

    fn unload(&self) {
        self.loaded.store(false, Ordering::Relaxed);
    }

    async fn transcribe(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError> {
        self.loaded.store(true, Ordering::Relaxed);
        let duration_ms = (pcm_16k.len() as u64 * 1000) / 16_000;
        let lang = language.unwrap_or("pt-BR").to_string();
        Ok(TranscriptResult {
            text: format!("transcribed {duration_ms}ms"),
            language: lang,
            duration_ms,
            segments: vec![TranscriptSegment {
                start_ms: 0,
                end_ms: duration_ms,
                text: format!("transcribed {duration_ms}ms"),
            }],
        })
    }
}

pub struct SyntheticTts {
    kind: TtsEngineKind,
    model_id: &'static str,
    loaded: AtomicBool,
    delay_ms: u64,
}

impl SyntheticTts {
    pub fn new(kind: TtsEngineKind, model_id: &'static str, delay_ms: u64) -> Self {
        Self {
            kind,
            model_id,
            loaded: AtomicBool::new(false),
            delay_ms,
        }
    }
}

fn is_safe_voice_id(voice_id: &str) -> bool {
    !voice_id.is_empty()
        && voice_id.len() <= 64
        && voice_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[async_trait]
impl TtsEngine for SyntheticTts {
    fn kind(&self) -> TtsEngineKind {
        self.kind
    }

    fn model_id(&self) -> &'static str {
        self.model_id
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }

    fn unload(&self) {
        self.loaded.store(false, Ordering::Relaxed);
    }

    fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
        builtin_base_voices()
            .into_iter()
            .filter(|v| v.engine == self.kind)
            .collect()
    }

    async fn synthesize(
        &self,
        voice: &VoiceSpec,
        text: &str,
        speed_override: Option<f32>,
        _language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError> {
        voice.validate()?;
        if text.trim().is_empty() {
            return Err(DomainError::Validation("text cannot be empty".into()));
        }

        let speed = speed_override.unwrap_or(voice.prosody.speed);
        if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
            return Err(DomainError::Validation(format!(
                "speed must be within {MIN_SPEED}..={MAX_SPEED}"
            )));
        }

        if let Some(id) = &voice.voice
            && !is_safe_voice_id(id)
        {
            return Err(DomainError::Validation(format!(
                "invalid voice identifier: '{id}'"
            )));
        }

        if matches!(self.kind, TtsEngineKind::Supertonic | TtsEngineKind::Kokoro) {
            let blend = voice.resolved_blend()?;
            for comp in &blend.components {
                if !is_safe_voice_id(&comp.voice) {
                    return Err(DomainError::Validation(format!(
                        "invalid blend voice identifier: '{}'",
                        comp.voice
                    )));
                }
            }
        }

        if self.kind == TtsEngineKind::PocketTts
            && let Some(ref_b64) = &voice.reference_audio_b64
        {
            let trimmed = ref_b64.trim();
            if trimmed.is_empty() {
                return Err(DomainError::Validation(
                    "reference_audio_b64 cannot be empty".into(),
                ));
            }
            let decoded = BASE64
                .decode(trimmed)
                .map_err(|err| DomainError::Validation(format!("invalid base64 ref: {err}")))?;
            let _ = validate_reference_wav(
                &decoded,
                MAX_REFERENCE_AUDIO_BYTES,
                MIN_REFERENCE_AUDIO_SECS,
                MAX_REFERENCE_AUDIO_SECS,
            )?;
        }

        self.loaded.store(true, Ordering::Relaxed);
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }
        let sample_rate = self.kind.native_sample_rate();
        // Generate a clean ~120 ms 440 Hz tone scaled by text length at each engine's native rate.
        let min_samples = (sample_rate as usize) / 10;
        let max_samples = (sample_rate as usize) / 5;
        let len =
            (text.len().max(1) * (sample_rate as usize / 100)).clamp(min_samples, max_samples);
        let samples: Vec<f32> = (0..len)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / sample_rate as f32).sin() * 0.35)
            .collect();
        Ok(SynthesisOutput {
            samples,
            sample_rate,
        })
    }
}

pub struct EnergyVad {
    loaded: Arc<AtomicBool>,
}

impl EnergyVad {
    pub fn new() -> Self {
        Self {
            loaded: Arc::new(AtomicBool::new(false)),
        }
    }
}

struct EnergyVadStream {
    loaded: Arc<AtomicBool>,
    consecutive_loud_frames: usize,
}

#[async_trait]
impl VadStream for EnergyVadStream {
    async fn speech_probability(&mut self, pcm_16k: &[f32]) -> Result<f32, DomainError> {
        self.loaded.store(true, Ordering::Relaxed);
        if pcm_16k.is_empty() {
            self.consecutive_loud_frames = 0;
            return Ok(0.0);
        }
        let rms = (pcm_16k.iter().map(|s| s * s).sum::<f32>() / pcm_16k.len() as f32).sqrt();
        if rms > 0.05 {
            self.consecutive_loud_frames = self.consecutive_loud_frames.saturating_add(1);
            Ok(0.92)
        } else if self.consecutive_loud_frames >= 3 {
            // Simulate recurrent hidden-state hangover on sustained speech so shared VAD state
            // across concurrent sessions would bleed speech into a silent sibling client.
            self.consecutive_loud_frames = 0;
            Ok(0.65)
        } else {
            self.consecutive_loud_frames = 0;
            Ok(0.05)
        }
    }
}

impl VadEngine for EnergyVad {
    fn model_id(&self) -> &'static str {
        "silero-vad"
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }

    fn unload(&self) {
        self.loaded.store(false, Ordering::Relaxed);
    }

    fn new_stream(&self) -> Result<Box<dyn VadStream>, DomainError> {
        Ok(Box::new(EnergyVadStream {
            loaded: Arc::clone(&self.loaded),
            consecutive_loud_frames: 0,
        }))
    }
}

pub fn build_test_app(auth_token: Option<&str>, tts_delay_ms: u64) -> (AppContainer, TempDir) {
    let dir = TempDir::new().expect("create temp dir");
    let mut cfg = AppConfig::default();
    cfg.storage.data_dir = Some(dir.path().to_path_buf());
    cfg.server.auth_token = auth_token.map(str::to_string);

    let repo: Arc<dyn ModelRepository> = Arc::new(FsModelCache::new(dir.path()));
    let codec: Arc<dyn AudioCodec> = Arc::new(LibOpusCodec::new());

    let mut stt_engines: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
    stt_engines.insert(
        "parakeet-tdt-0.6b-v3-int8".into(),
        Arc::new(SyntheticStt::new()),
    );

    let mut tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
    tts_engines.insert(
        TtsEngineKind::Supertonic,
        Arc::new(SyntheticTts::new(
            TtsEngineKind::Supertonic,
            "supertonic-2-onnx",
            tts_delay_ms,
        )),
    );
    tts_engines.insert(
        TtsEngineKind::Kokoro,
        Arc::new(SyntheticTts::new(
            TtsEngineKind::Kokoro,
            "kokoro-82m-onnx",
            tts_delay_ms,
        )),
    );
    tts_engines.insert(
        TtsEngineKind::PocketTts,
        Arc::new(SyntheticTts::new(
            TtsEngineKind::PocketTts,
            "pocket-tts-onnx",
            tts_delay_ms,
        )),
    );
    tts_engines.insert(
        TtsEngineKind::Piper,
        Arc::new(SyntheticTts::new(
            TtsEngineKind::Piper,
            "piper-pt-br-faber",
            tts_delay_ms,
        )),
    );

    let vad: Arc<dyn VadEngine> = Arc::new(EnergyVad::new());
    let app = AppContainer::with_dependencies(cfg, repo, codec, stt_engines, tts_engines, vad);
    (app, dir)
}

pub fn sine_wave(sr: u32, secs: f32, amp: f32) -> Vec<f32> {
    let len = (sr as f32 * secs) as usize;
    (0..len)
        .map(|i| (2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * amp)
        .collect()
}
