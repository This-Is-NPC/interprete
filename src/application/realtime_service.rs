use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::application::audio_service::AudioService;
use crate::application::model_service::ModelService;
use crate::domain::audio::{
    OPUS_SAMPLE_RATE, RealtimeAudioFormat, STT_SAMPLE_RATE, SentenceChunker, f32_to_pcm16_le,
    pcm16_le_to_f32, resample_mono,
};
use crate::domain::error::DomainError;
use crate::domain::realtime::{ClientEvent, ServerEvent, VadConfig};
use crate::domain::voice::{VoiceInput, VoiceSpec};

#[derive(Debug)]
pub enum OutboundFrame {
    Json(ServerEvent),
    Binary(Vec<u8>),
}

pub struct RealtimeService {
    models: Arc<ModelService>,
    audio: Arc<AudioService>,
    default_voice: VoiceSpec,
    active_sessions: Arc<AtomicUsize>,
}

impl RealtimeService {
    pub fn new(
        models: Arc<ModelService>,
        audio: Arc<AudioService>,
        default_voice: VoiceSpec,
        active_sessions: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            models,
            audio,
            default_voice,
            active_sessions,
        }
    }

    pub fn open_session(&self, out_tx: mpsc::Sender<OutboundFrame>) -> RealtimeSession {
        self.active_sessions.fetch_add(1, Ordering::Relaxed);
        RealtimeSession {
            models: Arc::clone(&self.models),
            audio: Arc::clone(&self.audio),
            active_sessions: Arc::clone(&self.active_sessions),
            out_tx,
            started_at: Instant::now(),
            stt_model: self.audio.default_stt_model().to_string(),
            language: Some("pt-BR".to_string()),
            voice: self.default_voice.clone(),
            vad: VadConfig::default(),
            input_format: RealtimeAudioFormat::Pcm16,
            output_format: RealtimeAudioFormat::Pcm16,
            speech_buffer: Vec::new(),
            in_speech: false,
            silence_started: None,
            tts_chunker: SentenceChunker::new(160),
            active_utterance: None,
        }
    }
}

struct ActiveUtterance {
    id: String,
    cancel: CancellationToken,
    started_at: Instant,
    ttfa_ms: Option<u64>,
    audio_samples: usize,
    sample_rate: u32,
}

pub struct RealtimeSession {
    models: Arc<ModelService>,
    audio: Arc<AudioService>,
    active_sessions: Arc<AtomicUsize>,
    out_tx: mpsc::Sender<OutboundFrame>,
    started_at: Instant,
    stt_model: String,
    language: Option<String>,
    voice: VoiceSpec,
    vad: VadConfig,
    input_format: RealtimeAudioFormat,
    output_format: RealtimeAudioFormat,
    speech_buffer: Vec<f32>,
    in_speech: bool,
    silence_started: Option<Instant>,
    tts_chunker: SentenceChunker,
    active_utterance: Option<ActiveUtterance>,
}

impl Drop for RealtimeSession {
    fn drop(&mut self) {
        if let Some(active) = self.active_utterance.take() {
            active.cancel.cancel();
        }
        self.active_sessions.fetch_sub(1, Ordering::Relaxed);
    }
}

impl RealtimeSession {
    pub async fn handle_event(&mut self, event: ClientEvent) {
        match event {
            ClientEvent::SessionConfigure {
                stt_model,
                language,
                voice,
                vad,
                input_format,
                output_format,
            } => {
                if let Some(m) = stt_model {
                    self.stt_model = m;
                }
                if language.is_some() {
                    self.language = language;
                }
                if let Some(v) = voice {
                    let spec = v.into_spec();
                    if let Err(err) = spec.validate() {
                        self.send_error(err.code(), err.to_string(), err.recoverable())
                            .await;
                        return;
                    }
                    self.voice = spec;
                }
                self.vad = vad;
                self.input_format = input_format;
                self.output_format = output_format;

                let _ = self
                    .out_tx
                    .send(OutboundFrame::Json(ServerEvent::SessionReady {
                        input_format: self.input_format,
                        output_format: self.output_format,
                        voice_engine: self.voice.engine.as_str().to_string(),
                        stt_model: self.stt_model.clone(),
                        vad_enabled: self.vad.enabled,
                    }))
                    .await;
            }
            ClientEvent::SttCommit => {
                self.finalize_stt_buffer().await;
            }
            ClientEvent::TtsSpeak {
                utterance_id,
                text,
                voice,
                speed,
                flush,
            } => {
                self.handle_tts_speak(utterance_id, text, voice, speed, flush)
                    .await;
            }
            ClientEvent::TtsCancel { utterance_id } => {
                self.handle_tts_cancel(utterance_id.as_deref()).await;
            }
        }
    }

    pub async fn handle_audio_frame(&mut self, payload: &[u8]) {
        let pcm_16k = match self.input_format {
            RealtimeAudioFormat::Pcm16 => match pcm16_le_to_f32(payload) {
                Ok(samples) => samples,
                Err(err) => {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return;
                }
            },
            RealtimeAudioFormat::Opus => {
                match self
                    .audio
                    .codec()
                    .decode_opus_packet(payload, OPUS_SAMPLE_RATE)
                {
                    Ok(pcm_48k) => match resample_mono(&pcm_48k, OPUS_SAMPLE_RATE, STT_SAMPLE_RATE)
                    {
                        Ok(s) => s,
                        Err(err) => {
                            self.send_error(err.code(), err.to_string(), err.recoverable())
                                .await;
                            return;
                        }
                    },
                    Err(err) => {
                        self.send_error(err.code(), err.to_string(), err.recoverable())
                            .await;
                        return;
                    }
                }
            }
        };

        if !self.vad.enabled {
            self.speech_buffer.extend_from_slice(&pcm_16k);
            return;
        }

        let vad_engine = self.models.resolve_vad().await;
        let prob = match vad_engine.speech_probability(&pcm_16k) {
            Ok(p) => p,
            Err(err) => {
                self.send_error(err.code(), err.to_string(), err.recoverable())
                    .await;
                return;
            }
        };

        let now_ms = self.started_at.elapsed().as_millis() as u64;
        if prob >= self.vad.threshold {
            self.silence_started = None;
            if !self.in_speech {
                self.in_speech = true;
                if self.active_utterance.is_some() {
                    self.handle_tts_cancel(None).await;
                }
                let _ = self
                    .out_tx
                    .send(OutboundFrame::Json(ServerEvent::VadSpeechStart {
                        timestamp_ms: now_ms,
                    }))
                    .await;
            }
            self.speech_buffer.extend_from_slice(&pcm_16k);
        } else if self.in_speech {
            self.speech_buffer.extend_from_slice(&pcm_16k);
            let silence_start = *self.silence_started.get_or_insert_with(Instant::now);
            if silence_start.elapsed() >= Duration::from_millis(self.vad.silence_ms) {
                self.in_speech = false;
                self.silence_started = None;
                let _ = self
                    .out_tx
                    .send(OutboundFrame::Json(ServerEvent::VadSpeechEnd {
                        timestamp_ms: now_ms,
                    }))
                    .await;
                self.finalize_stt_buffer().await;
            }
        }
    }

    async fn finalize_stt_buffer(&mut self) {
        if self.speech_buffer.is_empty() {
            return;
        }
        let pcm = std::mem::take(&mut self.speech_buffer);
        let started = Instant::now();
        match self
            .audio
            .transcribe_pcm16k(&pcm, Some(&self.stt_model), self.language.as_deref())
            .await
        {
            Ok(result) => {
                let _ = self
                    .out_tx
                    .send(OutboundFrame::Json(ServerEvent::SttFinal {
                        text: result.text,
                        language: result.language,
                        latency_ms: started.elapsed().as_millis() as u64,
                    }))
                    .await;
            }
            Err(err) => {
                self.send_error(err.code(), err.to_string(), err.recoverable())
                    .await;
            }
        }
    }

    async fn handle_tts_speak(
        &mut self,
        utterance_id: String,
        text: String,
        voice_override: Option<VoiceInput>,
        speed_override: Option<f32>,
        flush: bool,
    ) {
        let voice = match voice_override {
            Some(v) => {
                let spec = v.into_spec();
                if let Err(err) = spec.validate() {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return;
                }
                spec
            }
            None => self.voice.clone(),
        };

        self.begin_utterance_if_needed(&utterance_id, &voice).await;

        let mut sentences = self.tts_chunker.push(&text);
        if flush && let Some(rem) = self.tts_chunker.flush() {
            sentences.push(rem);
        }

        for sentence in sentences {
            let cancel = match &self.active_utterance {
                Some(a) => a.cancel.clone(),
                None => return,
            };
            if cancel.is_cancelled() {
                return;
            }

            let synth_res = tokio::select! {
                () = cancel.cancelled() => return,
                res = self.audio.synthesize_sentence_pcm(
                    &voice,
                    &sentence,
                    speed_override,
                    self.language.as_deref(),
                ) => res,
            };

            let (samples, sr) = match synth_res {
                Ok(pair) => pair,
                Err(err) => {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return;
                }
            };

            if cancel.is_cancelled() {
                return;
            }

            let target_sr = self
                .active_utterance
                .as_ref()
                .map_or(sr, |active| active.sample_rate);
            let frames = match self.encode_realtime_frames(&samples, sr, target_sr) {
                Ok(f) => f,
                Err(err) => {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return;
                }
            };

            if let Some(active) = self.active_utterance.as_mut() {
                if active.ttfa_ms.is_none() {
                    active.ttfa_ms = Some(active.started_at.elapsed().as_millis() as u64);
                }
                let scaled_samples = if sr == active.sample_rate || sr == 0 {
                    samples.len()
                } else {
                    ((samples.len() as u64) * u64::from(active.sample_rate) / u64::from(sr))
                        as usize
                };
                active.audio_samples += scaled_samples;
            }

            for frame in frames {
                if cancel.is_cancelled() {
                    return;
                }
                if self
                    .out_tx
                    .send(OutboundFrame::Binary(frame))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }

        if flush {
            self.finish_utterance().await;
        }
    }

    async fn finish_utterance(&mut self) {
        if let Some(active) = self.active_utterance.take() {
            let elapsed = active.started_at.elapsed().as_secs_f32();
            let audio_secs = active.audio_samples as f32 / active.sample_rate.max(1) as f32;
            let rtf = if audio_secs > 0.0 {
                elapsed / audio_secs
            } else {
                0.0
            };
            let _ = self
                .out_tx
                .send(OutboundFrame::Json(ServerEvent::TtsAudioEnd {
                    utterance_id: active.id,
                    ttfa_ms: active.ttfa_ms.unwrap_or(0),
                    rtf,
                }))
                .await;
        }
    }

    async fn begin_utterance_if_needed(&mut self, utterance_id: &str, voice: &VoiceSpec) {
        let is_new = self
            .active_utterance
            .as_ref()
            .is_none_or(|a| a.id != utterance_id);
        if !is_new {
            return;
        }
        self.tts_chunker = SentenceChunker::new(160);
        let sample_rate = match self.output_format {
            RealtimeAudioFormat::Pcm16 => voice.engine.native_sample_rate(),
            RealtimeAudioFormat::Opus => OPUS_SAMPLE_RATE,
        };
        self.active_utterance = Some(ActiveUtterance {
            id: utterance_id.to_string(),
            cancel: CancellationToken::new(),
            started_at: Instant::now(),
            ttfa_ms: None,
            audio_samples: 0,
            sample_rate,
        });
        let _ = self
            .out_tx
            .send(OutboundFrame::Json(ServerEvent::TtsAudioStart {
                utterance_id: utterance_id.to_string(),
                sample_rate,
                channels: 1,
                format: self.output_format,
            }))
            .await;
    }

    fn encode_realtime_frames(
        &self,
        samples: &[f32],
        sr: u32,
        target_sr: u32,
    ) -> Result<Vec<Vec<u8>>, DomainError> {
        match self.output_format {
            RealtimeAudioFormat::Pcm16 => {
                let pcm = if sr == target_sr {
                    samples.to_vec()
                } else {
                    resample_mono(samples, sr, target_sr)?
                };
                let bytes = f32_to_pcm16_le(&pcm);
                let chunk_bytes = (((target_sr as usize) * 40) / 1000).max(1) * 2;
                Ok(bytes.chunks(chunk_bytes).map(<[u8]>::to_vec).collect())
            }
            RealtimeAudioFormat::Opus => {
                let pcm_48k = resample_mono(samples, sr, OPUS_SAMPLE_RATE)?;
                self.audio
                    .codec()
                    .encode_opus_packets(&pcm_48k, OPUS_SAMPLE_RATE)
            }
        }
    }

    async fn handle_tts_cancel(&mut self, utterance_id: Option<&str>) {
        let should_cancel = match (&self.active_utterance, utterance_id) {
            (Some(active), Some(id)) => active.id == id,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if !should_cancel {
            return;
        }
        if let Some(active) = self.active_utterance.take() {
            active.cancel.cancel();
            self.tts_chunker = SentenceChunker::new(160);
            let elapsed = active.started_at.elapsed().as_secs_f32();
            let audio_secs = active.audio_samples as f32 / active.sample_rate.max(1) as f32;
            let rtf = if audio_secs > 0.0 {
                elapsed / audio_secs
            } else {
                0.0
            };
            let _ = self
                .out_tx
                .send(OutboundFrame::Json(ServerEvent::TtsCancelled {
                    utterance_id: active.id,
                    ttfa_ms: active.ttfa_ms.unwrap_or(0),
                    rtf,
                }))
                .await;
        }
    }

    async fn send_error(&self, code: &str, message: String, recoverable: bool) {
        let _ = self
            .out_tx
            .send(OutboundFrame::Json(ServerEvent::Error {
                code: code.to_string(),
                message,
                recoverable,
            }))
            .await;
    }
}
