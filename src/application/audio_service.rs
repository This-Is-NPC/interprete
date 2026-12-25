use std::sync::Arc;
use std::time::Instant;

use tokio::sync::Semaphore;
use tracing::info;

use crate::application::model_service::ModelService;
use crate::application::ports::{AudioCodec, TranscriptResult};
use crate::application::voice_service::VoiceService;
use crate::domain::audio::{
    AudioFormat, STT_SAMPLE_RATE, apply_fx, apply_gain_db, chunk_text, decode_wav_mono_f32,
    encode_wav_pcm16, f32_to_pcm16_le, pcm16_le_to_f32, resample_mono,
};
use crate::domain::error::DomainError;
use crate::domain::voice::{FxProfile, VoicePreset};

pub struct SpeechRequest {
    pub voice_id: String,
    pub input: String,
    pub response_format: AudioFormat,
    pub speed: Option<f32>,
    pub language: Option<String>,
    pub fx: Option<FxProfile>,
}

pub struct AudioService {
    models: Arc<ModelService>,
    voices: Arc<VoiceService>,
    codec: Arc<dyn AudioCodec>,
    default_stt_model: String,
    stt_semaphore: Arc<Semaphore>,
    tts_semaphore: Arc<Semaphore>,
}

impl AudioService {
    pub fn new(
        models: Arc<ModelService>,
        voices: Arc<VoiceService>,
        codec: Arc<dyn AudioCodec>,
        default_stt_model: String,
        max_stt_concurrency: usize,
        max_tts_concurrency: usize,
    ) -> Self {
        Self {
            models,
            voices,
            codec,
            default_stt_model,
            stt_semaphore: Arc::new(Semaphore::new(max_stt_concurrency.max(1))),
            tts_semaphore: Arc::new(Semaphore::new(max_tts_concurrency.max(1))),
        }
    }

    pub fn codec(&self) -> Arc<dyn AudioCodec> {
        Arc::clone(&self.codec)
    }

    pub fn default_stt_model(&self) -> &str {
        &self.default_stt_model
    }

    pub async fn transcribe_bytes(
        &self,
        audio_bytes: &[u8],
        format: AudioFormat,
        model_id: Option<&str>,
        language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError> {
        if audio_bytes.is_empty() {
            return Err(DomainError::Validation(
                "audio payload cannot be empty".into(),
            ));
        }

        let _permit = self
            .stt_semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|_| DomainError::CapacityExhausted("STT concurrency limit reached".into()))?;

        let started = Instant::now();
        let (samples, sr) = match format {
            AudioFormat::Wav => decode_wav_mono_f32(audio_bytes)?,
            AudioFormat::Pcm => (pcm16_le_to_f32(audio_bytes)?, STT_SAMPLE_RATE),
            AudioFormat::Opus => self.codec.decode_ogg_opus(audio_bytes)?,
        };
        let pcm_16k = resample_mono(&samples, sr, STT_SAMPLE_RATE)?;
        let model = model_id.unwrap_or(&self.default_stt_model);
        let engine = self.models.resolve_stt(model).await?;
        let result = engine.transcribe(&pcm_16k, language).await?;

        // Never log user transcript content at info level (NFR-07).
        info!(
            target: "interprete::stt",
            model = model,
            audio_duration_ms = result.duration_ms,
            latency_ms = started.elapsed().as_millis() as u64,
            "transcription completed"
        );
        Ok(result)
    }

    pub async fn transcribe_pcm16k(
        &self,
        pcm_16k: &[f32],
        model_id: Option<&str>,
        language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError> {
        let _permit = self
            .stt_semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|_| DomainError::CapacityExhausted("STT concurrency limit reached".into()))?;

        let model = model_id.unwrap_or(&self.default_stt_model);
        let engine = self.models.resolve_stt(model).await?;
        engine.transcribe(pcm_16k, language).await
    }

    pub async fn synthesize_speech(&self, req: SpeechRequest) -> Result<Vec<u8>, DomainError> {
        let preset = self.voices.get(&req.voice_id).await?;
        self.synthesize_with_preset(
            &preset,
            &req.input,
            req.response_format,
            req.speed,
            req.language.as_deref(),
            req.fx,
        )
        .await
    }

    pub async fn synthesize_with_preset(
        &self,
        preset: &VoicePreset,
        input: &str,
        format: AudioFormat,
        speed: Option<f32>,
        language: Option<&str>,
        fx_override: Option<FxProfile>,
    ) -> Result<Vec<u8>, DomainError> {
        if input.trim().is_empty() {
            return Err(DomainError::Validation(
                "speech input text cannot be empty".into(),
            ));
        }
        preset.validate()?;

        let _permit = self
            .tts_semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|_| DomainError::CapacityExhausted("TTS concurrency limit reached".into()))?;

        let started = Instant::now();
        let engine = self.models.resolve_tts(preset.engine).await?;
        let chunks = chunk_text(input);

        let mut full_samples = Vec::new();
        let mut sample_rate = crate::domain::audio::TTS_SAMPLE_RATE;

        for sentence in chunks {
            let mut out = engine
                .synthesize(preset, &sentence, speed, language)
                .await?;
            sample_rate = out.sample_rate;
            apply_gain_db(&mut out.samples, preset.prosody.gain_db);
            let fx = fx_override.unwrap_or(preset.fx.profile);
            apply_fx(&mut out.samples, sample_rate, fx);
            full_samples.extend_from_slice(&out.samples);
        }

        let audio_secs = full_samples.len() as f32 / sample_rate as f32;
        let elapsed_secs = started.elapsed().as_secs_f32();
        let rtf = if audio_secs > 0.0 {
            elapsed_secs / audio_secs
        } else {
            0.0
        };

        info!(
            target: "interprete::tts",
            engine = preset.engine.as_str(),
            voice_id = %preset.id,
            audio_ms = (audio_secs * 1000.0) as u64,
            latency_ms = started.elapsed().as_millis() as u64,
            rtf = rtf,
            "speech synthesis completed"
        );

        self.encode_samples(&full_samples, sample_rate, format)
    }

    pub async fn synthesize_sentence_pcm(
        &self,
        preset: &VoicePreset,
        sentence: &str,
        speed: Option<f32>,
        language: Option<&str>,
    ) -> Result<(Vec<f32>, u32), DomainError> {
        let _permit = self
            .tts_semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|_| DomainError::CapacityExhausted("TTS concurrency limit reached".into()))?;

        let engine = self.models.resolve_tts(preset.engine).await?;
        let mut out = engine.synthesize(preset, sentence, speed, language).await?;
        apply_gain_db(&mut out.samples, preset.prosody.gain_db);
        apply_fx(&mut out.samples, out.sample_rate, preset.fx.profile);
        Ok((out.samples, out.sample_rate))
    }

    fn encode_samples(
        &self,
        samples: &[f32],
        sample_rate: u32,
        format: AudioFormat,
    ) -> Result<Vec<u8>, DomainError> {
        match format {
            AudioFormat::Pcm => Ok(f32_to_pcm16_le(samples)),
            AudioFormat::Wav => encode_wav_pcm16(samples, sample_rate),
            AudioFormat::Opus => self.codec.encode_ogg_opus(samples, sample_rate),
        }
    }
}
