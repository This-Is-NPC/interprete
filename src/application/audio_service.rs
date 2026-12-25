use std::sync::Arc;
use std::time::Instant;

use tokio::sync::Semaphore;
use tracing::info;

use crate::application::model_service::ModelService;
use crate::application::ports::{AudioCodec, TranscriptResult};
use crate::domain::audio::{
    AudioFormat, STT_SAMPLE_RATE, apply_fx, apply_gain_db, decode_wav_mono_f32, encode_wav_pcm16,
    ensure_silence_margins, f32_to_pcm16_le, pcm16_le_to_f32, resample_mono,
};
use crate::domain::error::DomainError;
use crate::domain::voice::{
    BaseVoiceInfo, FxProfile, MAX_SPEED, MIN_SPEED, VoiceFilter, VoiceSpec,
};

pub const MAX_SPEECH_INPUT_CHARS: usize = 16_384;

pub struct SpeechRequest {
    pub voice: VoiceSpec,
    pub input: String,
    pub response_format: AudioFormat,
    pub speed: Option<f32>,
    pub language: Option<String>,
    pub fx: Option<FxProfile>,
}

pub struct AudioService {
    models: Arc<ModelService>,
    codec: Arc<dyn AudioCodec>,
    default_stt_model: String,
    stt_semaphore: Arc<Semaphore>,
    tts_semaphore: Arc<Semaphore>,
}

impl AudioService {
    pub fn new(
        models: Arc<ModelService>,
        codec: Arc<dyn AudioCodec>,
        default_stt_model: String,
        max_stt_concurrency: usize,
        max_tts_concurrency: usize,
    ) -> Self {
        Self {
            models,
            codec,
            default_stt_model,
            stt_semaphore: Arc::new(Semaphore::new(max_stt_concurrency.max(1))),
            tts_semaphore: Arc::new(Semaphore::new(max_tts_concurrency.max(1))),
        }
    }

    pub fn default_stt_model(&self) -> &str {
        &self.default_stt_model
    }

    pub fn list_base_voices(&self, filter: &VoiceFilter) -> Vec<BaseVoiceInfo> {
        self.models.list_base_voices(filter)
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

        let started = Instant::now();
        let raw = audio_bytes.to_vec();
        let codec = Arc::clone(&self.codec);
        let pcm_16k = tokio::task::spawn_blocking(move || -> Result<Vec<f32>, DomainError> {
            let (samples, sr) = match format {
                AudioFormat::Wav => decode_wav_mono_f32(&raw)?,
                AudioFormat::Pcm => (pcm16_le_to_f32(&raw)?, STT_SAMPLE_RATE),
                AudioFormat::Opus => codec.decode_ogg_opus(&raw)?,
            };
            resample_mono(&samples, sr, STT_SAMPLE_RATE)
        })
        .await
        .map_err(|err| DomainError::Internal(format!("audio decode task failed: {err}")))??;

        let _permit = self
            .stt_semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|_| DomainError::CapacityExhausted("STT concurrency limit reached".into()))?;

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
        let trimmed = req.input.trim();
        if trimmed.is_empty() {
            return Err(DomainError::Validation(
                "speech input text cannot be empty".into(),
            ));
        }
        if req.input.chars().count() > MAX_SPEECH_INPUT_CHARS {
            return Err(DomainError::Validation(format!(
                "speech input exceeds maximum length of {MAX_SPEECH_INPUT_CHARS} characters"
            )));
        }
        req.voice.validate()?;
        validate_speed_override(req.speed)?;

        let started = Instant::now();
        let output = {
            let _permit = self
                .tts_semaphore
                .clone()
                .try_acquire_owned()
                .map_err(|_| {
                    DomainError::CapacityExhausted("TTS concurrency limit reached".into())
                })?;

            let engine = self.models.resolve_tts(req.voice.engine).await?;
            engine
                .synthesize(&req.voice, trimmed, req.speed, req.language.as_deref())
                .await?
        };

        let gain_db = req.voice.prosody.gain_db;
        let fx = req.fx.unwrap_or(req.voice.fx.profile);
        let format = req.response_format;
        let codec = Arc::clone(&self.codec);
        let sample_rate = output.sample_rate;
        let mut samples = output.samples;

        let (encoded, total_samples) =
            tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, usize), DomainError> {
                apply_gain_db(&mut samples, gain_db);
                apply_fx(&mut samples, sample_rate, fx);
                ensure_silence_margins(&mut samples, sample_rate, 250, 120);
                let total_samples = samples.len();
                let encoded = encode_samples(codec.as_ref(), &samples, sample_rate, format)?;
                Ok((encoded, total_samples))
            })
            .await
            .map_err(|err| DomainError::Internal(format!("audio encode task failed: {err}")))??;

        let audio_secs = if sample_rate > 0 {
            total_samples as f32 / sample_rate as f32
        } else {
            0.0
        };
        let elapsed_secs = started.elapsed().as_secs_f32();
        let rtf = if audio_secs > 0.0 {
            elapsed_secs / audio_secs
        } else {
            0.0
        };

        info!(
            target: "interprete::tts",
            engine = req.voice.engine.as_str(),
            audio_ms = (audio_secs * 1000.0) as u64,
            latency_ms = started.elapsed().as_millis() as u64,
            rtf = rtf,
            "speech synthesis completed"
        );

        Ok(encoded)
    }

    pub async fn synthesize_sentence_pcm(
        &self,
        voice: &VoiceSpec,
        sentence: &str,
        speed: Option<f32>,
        language: Option<&str>,
    ) -> Result<(Vec<f32>, u32), DomainError> {
        voice.validate()?;
        validate_speed_override(speed)?;

        let out = {
            let _permit = self
                .tts_semaphore
                .clone()
                .try_acquire_owned()
                .map_err(|_| {
                    DomainError::CapacityExhausted("TTS concurrency limit reached".into())
                })?;

            let engine = self.models.resolve_tts(voice.engine).await?;
            engine.synthesize(voice, sentence, speed, language).await?
        };

        let gain_db = voice.prosody.gain_db;
        let fx = voice.fx.profile;
        let sample_rate = out.sample_rate;
        let mut samples = out.samples;

        tokio::task::spawn_blocking(move || {
            apply_gain_db(&mut samples, gain_db);
            apply_fx(&mut samples, sample_rate, fx);
            (samples, sample_rate)
        })
        .await
        .map_err(|err| DomainError::Internal(format!("audio DSP task failed: {err}")))
    }
}

fn validate_speed_override(speed: Option<f32>) -> Result<(), DomainError> {
    if let Some(speed) = speed
        && (!speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed))
    {
        return Err(DomainError::Validation(format!(
            "speed must be within {MIN_SPEED}..={MAX_SPEED}"
        )));
    }
    Ok(())
}

fn encode_samples(
    codec: &dyn AudioCodec,
    samples: &[f32],
    sample_rate: u32,
    format: AudioFormat,
) -> Result<Vec<u8>, DomainError> {
    match format {
        AudioFormat::Pcm => Ok(f32_to_pcm16_le(samples)),
        AudioFormat::Wav => encode_wav_pcm16(samples, sample_rate),
        AudioFormat::Opus => codec.encode_ogg_opus(samples, sample_rate),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use async_trait::async_trait;
    use tokio::sync::Notify;

    use super::*;
    use crate::application::ports::{
        ModelRepository, OpusStreamDecoder, OpusStreamEncoder, SttEngine, SynthesisOutput,
        TtsEngine, VadEngine, VadStream,
    };
    use crate::domain::model::ModelManifest;
    use crate::domain::voice::TtsEngineKind;

    struct DummyRepo;
    #[async_trait]
    impl ModelRepository for DummyRepo {
        fn is_installed(&self, _m: &ModelManifest) -> bool {
            true
        }
        fn model_dir(&self, id: &str) -> PathBuf {
            PathBuf::from(id)
        }
        async fn pull(&self, m: &ModelManifest) -> Result<PathBuf, DomainError> {
            Ok(PathBuf::from(&m.id))
        }
        async fn remove(&self, _id: &str) -> Result<bool, DomainError> {
            Ok(true)
        }
    }

    struct DummyCodec;
    impl AudioCodec for DummyCodec {
        fn decode_opus_packet(&self, _: &[u8], _: u32) -> Result<Vec<f32>, DomainError> {
            Ok(vec![0.0; 160])
        }
        fn encode_opus_packets(&self, _: &[f32], _: u32) -> Result<Vec<Vec<u8>>, DomainError> {
            Ok(vec![vec![0_u8; 8]])
        }
        fn encode_ogg_opus(&self, _: &[f32], _: u32) -> Result<Vec<u8>, DomainError> {
            Ok(vec![0_u8; 8])
        }
        fn decode_ogg_opus(&self, _: &[u8]) -> Result<(Vec<f32>, u32), DomainError> {
            Ok((vec![0.0; 160], STT_SAMPLE_RATE))
        }
        fn new_stream_decoder(&self, _: u32) -> Result<Box<dyn OpusStreamDecoder>, DomainError> {
            Err(DomainError::Internal("unused in test".into()))
        }
        fn new_stream_encoder(&self) -> Result<Box<dyn OpusStreamEncoder>, DomainError> {
            Err(DomainError::Internal("unused in test".into()))
        }
    }

    struct DummyVadStream;
    #[async_trait]
    impl VadStream for DummyVadStream {
        async fn speech_probability(&mut self, _: &[f32]) -> Result<f32, DomainError> {
            Ok(0.5)
        }
    }

    struct DummyVad;
    impl VadEngine for DummyVad {
        fn model_id(&self) -> &'static str {
            "silero-vad"
        }
        fn is_loaded(&self) -> bool {
            false
        }
        fn unload(&self) {}
        fn new_stream(&self) -> Result<Box<dyn VadStream>, DomainError> {
            Ok(Box::new(DummyVadStream))
        }
    }

    struct GateStt {
        entered: Option<Arc<Notify>>,
        release: Option<Arc<Notify>>,
    }

    #[async_trait]
    impl SttEngine for GateStt {
        fn model_id(&self) -> &'static str {
            "parakeet-tdt-0.6b-v3-int8"
        }
        fn is_loaded(&self) -> bool {
            true
        }
        fn unload(&self) {}
        async fn transcribe(
            &self,
            _: &[f32],
            _: Option<&str>,
        ) -> Result<TranscriptResult, DomainError> {
            if let Some(entered) = &self.entered {
                entered.notify_one();
            }
            if let Some(release) = &self.release {
                release.notified().await;
            }
            Ok(TranscriptResult {
                text: "ok".into(),
                language: "pt-BR".into(),
                duration_ms: 100,
                segments: vec![],
            })
        }
    }

    struct GateTts {
        entered: Option<Arc<Notify>>,
        release: Option<Arc<Notify>>,
    }

    #[async_trait]
    impl TtsEngine for GateTts {
        fn kind(&self) -> TtsEngineKind {
            TtsEngineKind::Kokoro
        }
        fn model_id(&self) -> &'static str {
            "kokoro-82m-onnx"
        }
        fn is_loaded(&self) -> bool {
            true
        }
        fn unload(&self) {}
        fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
            vec![]
        }
        async fn synthesize(
            &self,
            _: &VoiceSpec,
            _: &str,
            _: Option<f32>,
            _: Option<&str>,
        ) -> Result<SynthesisOutput, DomainError> {
            if let Some(entered) = &self.entered {
                entered.notify_one();
            }
            if let Some(release) = &self.release {
                release.notified().await;
            }
            Ok(SynthesisOutput {
                samples: vec![0.1; 240],
                sample_rate: 24_000,
            })
        }
    }

    fn build_audio_service(
        stt: Arc<dyn SttEngine>,
        tts: Arc<dyn TtsEngine>,
        max_stt: usize,
        max_tts: usize,
    ) -> Arc<AudioService> {
        let mut stt_map: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
        stt_map.insert(stt.model_id().to_string(), stt);
        let mut tts_map: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
        tts_map.insert(tts.kind(), tts);
        let models = Arc::new(ModelService::new(
            Arc::new(DummyRepo),
            stt_map,
            tts_map,
            Arc::new(DummyVad),
            60,
        ));
        Arc::new(AudioService::new(
            models,
            Arc::new(DummyCodec),
            "parakeet-tdt-0.6b-v3-int8".to_string(),
            max_stt,
            max_tts,
        ))
    }

    #[tokio::test]
    async fn rejects_excess_concurrent_tts_and_stt_requests() {
        let stt_entered = Arc::new(Notify::new());
        let stt_release = Arc::new(Notify::new());
        let tts_entered = Arc::new(Notify::new());
        let tts_release = Arc::new(Notify::new());

        let service = build_audio_service(
            Arc::new(GateStt {
                entered: Some(Arc::clone(&stt_entered)),
                release: Some(Arc::clone(&stt_release)),
            }),
            Arc::new(GateTts {
                entered: Some(Arc::clone(&tts_entered)),
                release: Some(Arc::clone(&tts_release)),
            }),
            1,
            1,
        );

        let svc_tts = Arc::clone(&service);
        let tts_task = tokio::spawn(async move {
            svc_tts
                .synthesize_speech(SpeechRequest {
                    voice: VoiceSpec::from_base_voice("pm_alex"),
                    input: "hello".into(),
                    response_format: AudioFormat::Pcm,
                    speed: None,
                    language: None,
                    fx: None,
                })
                .await
        });
        tts_entered.notified().await;

        let tts_err = service
            .synthesize_speech(SpeechRequest {
                voice: VoiceSpec::from_base_voice("pm_alex"),
                input: "second".into(),
                response_format: AudioFormat::Pcm,
                speed: None,
                language: None,
                fx: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(tts_err, DomainError::CapacityExhausted(_)));

        tts_release.notify_one();
        assert!(tts_task.await.unwrap().is_ok());

        let svc_stt = Arc::clone(&service);
        let stt_task = tokio::spawn(async move {
            svc_stt
                .transcribe_bytes(&[0_u8; 320], AudioFormat::Pcm, None, None)
                .await
        });
        stt_entered.notified().await;

        let stt_err = service
            .transcribe_bytes(&[0_u8; 320], AudioFormat::Pcm, None, None)
            .await
            .unwrap_err();
        assert!(matches!(stt_err, DomainError::CapacityExhausted(_)));

        stt_release.notify_one();
        assert!(stt_task.await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn rejects_oversized_input_and_invalid_speed() {
        let service = build_audio_service(
            Arc::new(GateStt {
                entered: None,
                release: None,
            }),
            Arc::new(GateTts {
                entered: None,
                release: None,
            }),
            2,
            2,
        );

        let too_long = "a".repeat(MAX_SPEECH_INPUT_CHARS + 1);
        let err = service
            .synthesize_speech(SpeechRequest {
                voice: VoiceSpec::from_base_voice("pm_alex"),
                input: too_long,
                response_format: AudioFormat::Pcm,
                speed: None,
                language: None,
                fx: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));

        for bad_speed in [0.49_f32, 2.01, f32::NAN, f32::INFINITY] {
            let err = service
                .synthesize_speech(SpeechRequest {
                    voice: VoiceSpec::from_base_voice("pm_alex"),
                    input: "hello".into(),
                    response_format: AudioFormat::Pcm,
                    speed: Some(bad_speed),
                    language: None,
                    fx: None,
                })
                .await
                .unwrap_err();
            assert!(matches!(err, DomainError::Validation(_)));

            let sentence_err = service
                .synthesize_sentence_pcm(
                    &VoiceSpec::from_base_voice("pm_alex"),
                    "hello",
                    Some(bad_speed),
                    None,
                )
                .await
                .unwrap_err();
            assert!(matches!(sentence_err, DomainError::Validation(_)));
        }
    }
}
