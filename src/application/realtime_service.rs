use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::application::audio_service::AudioService;
use crate::application::model_service::{EngineLease, ModelService};
use crate::application::ports::{
    AudioCodec, OpusStreamDecoder, OpusStreamEncoder, VadEngine, VadStream,
};
use crate::domain::audio::{
    OPUS_SAMPLE_RATE, RealtimeAudioFormat, STT_SAMPLE_RATE, SentenceChunker, f32_to_pcm16_le,
    pcm16_le_to_f32, resample_mono,
};
use crate::domain::error::DomainError;
use crate::domain::realtime::{ClientEvent, ServerEvent, VadConfig};
use crate::domain::voice::{VoiceInput, VoiceSpec};

const MAX_SPEECH_BUFFER_SAMPLES: usize = 16_000 * 60;
const MAX_TTS_BUFFER_CHARS: usize = 8_192;
const TTFA_UNSET: u64 = u64::MAX;

#[derive(Debug)]
pub enum OutboundFrame {
    Json(ServerEvent),
    Binary(Vec<u8>),
    Close,
}

pub struct RealtimeService {
    models: Arc<ModelService>,
    audio: Arc<AudioService>,
    codec: Arc<dyn AudioCodec>,
    default_voice: VoiceSpec,
    active_sessions: Arc<AtomicUsize>,
}

impl RealtimeService {
    pub fn new(
        models: Arc<ModelService>,
        audio: Arc<AudioService>,
        codec: Arc<dyn AudioCodec>,
        default_voice: VoiceSpec,
        active_sessions: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            models,
            audio,
            codec,
            default_voice,
            active_sessions,
        }
    }

    pub fn open_session(&self, out_tx: mpsc::Sender<OutboundFrame>) -> RealtimeSession {
        self.active_sessions.fetch_add(1, Ordering::Relaxed);
        RealtimeSession {
            models: Arc::clone(&self.models),
            audio: Arc::clone(&self.audio),
            codec: Arc::clone(&self.codec),
            active_sessions: Arc::clone(&self.active_sessions),
            out_tx,
            started_at: Instant::now(),
            stt_model: self.audio.default_stt_model().to_string(),
            language: Some("pt-BR".to_string()),
            voice: self.default_voice.clone(),
            vad: VadConfig::default(),
            input_format: RealtimeAudioFormat::Pcm16,
            output_format: RealtimeAudioFormat::Pcm16,
            opus_decoder: None,
            vad_stream: None,
            vad_lease: None,
            speech_buffer: Vec::new(),
            in_speech: false,
            silence_started: None,
            tts_chunker: SentenceChunker::new(160),
            tts_buffered_non_ws: 0,
            active_utterance: None,
        }
    }
}

enum UtteranceMsg {
    Sentence { text: String, speed: Option<f32> },
    End,
}

struct UtteranceMetrics {
    started_at: Instant,
    ttfa_ms: AtomicU64,
    audio_samples: AtomicUsize,
    sample_rate: u32,
}

impl UtteranceMetrics {
    fn new(sample_rate: u32) -> Self {
        Self {
            started_at: Instant::now(),
            ttfa_ms: AtomicU64::new(TTFA_UNSET),
            audio_samples: AtomicUsize::new(0),
            sample_rate,
        }
    }

    fn record_audio(&self, samples: usize, src_sr: u32) {
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        let _ = self.ttfa_ms.compare_exchange(
            TTFA_UNSET,
            elapsed_ms,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        let scaled = if src_sr == self.sample_rate || src_sr == 0 {
            samples
        } else {
            ((samples as u64) * u64::from(self.sample_rate) / u64::from(src_sr)) as usize
        };
        self.audio_samples.fetch_add(scaled, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (u64, f32) {
        let raw_ttfa = self.ttfa_ms.load(Ordering::Relaxed);
        let ttfa_ms = if raw_ttfa == TTFA_UNSET { 0 } else { raw_ttfa };
        let elapsed = self.started_at.elapsed().as_secs_f32();
        let samples = self.audio_samples.load(Ordering::Relaxed);
        let audio_secs = samples as f32 / self.sample_rate.max(1) as f32;
        let rtf = if audio_secs > 0.0 {
            elapsed / audio_secs
        } else {
            0.0
        };
        (ttfa_ms, rtf)
    }
}

struct ActiveUtterance {
    utterance_id: String,
    cancel: CancellationToken,
    sentence_tx: mpsc::UnboundedSender<UtteranceMsg>,
    handle: JoinHandle<()>,
    finished: Arc<AtomicBool>,
    metrics: Arc<UtteranceMetrics>,
    default_speed: Option<f32>,
}

struct UtteranceWorkerConfig {
    utterance_id: String,
    audio: Arc<AudioService>,
    voice: VoiceSpec,
    language: Option<String>,
    output_format: RealtimeAudioFormat,
    target_sample_rate: u32,
    opus_encoder: Option<Box<dyn OpusStreamEncoder>>,
    out_tx: mpsc::Sender<OutboundFrame>,
    cancel: CancellationToken,
    finished: Arc<AtomicBool>,
    metrics: Arc<UtteranceMetrics>,
}

pub struct RealtimeSession {
    models: Arc<ModelService>,
    audio: Arc<AudioService>,
    codec: Arc<dyn AudioCodec>,
    active_sessions: Arc<AtomicUsize>,
    out_tx: mpsc::Sender<OutboundFrame>,
    started_at: Instant,
    stt_model: String,
    language: Option<String>,
    voice: VoiceSpec,
    vad: VadConfig,
    input_format: RealtimeAudioFormat,
    output_format: RealtimeAudioFormat,
    opus_decoder: Option<Box<dyn OpusStreamDecoder>>,
    // Declared before `vad_lease` so the stream drops while the engine lease is still held.
    vad_stream: Option<Box<dyn VadStream>>,
    vad_lease: Option<EngineLease<dyn VadEngine>>,
    speech_buffer: Vec<f32>,
    in_speech: bool,
    silence_started: Option<Instant>,
    tts_chunker: SentenceChunker,
    tts_buffered_non_ws: usize,
    active_utterance: Option<ActiveUtterance>,
}

impl Drop for RealtimeSession {
    fn drop(&mut self) {
        if let Some(active) = self.active_utterance.take() {
            active.cancel.cancel();
            active.handle.abort();
        }
        drop(self.vad_stream.take());
        drop(self.vad_lease.take());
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
                self.handle_session_configure(
                    stt_model,
                    language,
                    voice,
                    vad,
                    input_format,
                    output_format,
                )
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
                self.cancel_active_utterance(utterance_id.as_deref()).await;
            }
        }
    }

    async fn handle_session_configure(
        &mut self,
        stt_model: Option<String>,
        language: Option<String>,
        voice: Option<VoiceInput>,
        vad: VadConfig,
        input_format: RealtimeAudioFormat,
        output_format: RealtimeAudioFormat,
    ) {
        if let Some(ref model_id) = stt_model
            && !self.models.has_stt_model(model_id)
        {
            self.send_error(
                "VALIDATION_ERROR",
                format!("unknown STT model '{model_id}'"),
                true,
            )
            .await;
            return;
        }

        if !vad.threshold.is_finite() || vad.threshold <= 0.0 || vad.threshold > 1.0 {
            self.send_error(
                "VALIDATION_ERROR",
                format!(
                    "vad.threshold ({}) must be finite and within (0.0, 1.0]",
                    vad.threshold
                ),
                true,
            )
            .await;
            return;
        }
        if !(10..=10_000).contains(&vad.silence_ms) {
            self.send_error(
                "VALIDATION_ERROR",
                format!(
                    "vad.silence_ms ({}) must be within 10..=10000",
                    vad.silence_ms
                ),
                true,
            )
            .await;
            return;
        }

        let validated_voice = match voice {
            Some(v) => {
                let spec = v.into_spec();
                if let Err(err) = spec.validate() {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return;
                }
                Some(spec)
            }
            None => None,
        };

        let next_opus_decoder = match input_format {
            RealtimeAudioFormat::Opus => match self.codec.new_stream_decoder(STT_SAMPLE_RATE) {
                Ok(decoder) => Some(decoder),
                Err(err) => {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return;
                }
            },
            RealtimeAudioFormat::Pcm16 => None,
        };

        if let Some(m) = stt_model {
            self.stt_model = m;
        }
        if language.is_some() {
            self.language = language;
        }
        if let Some(spec) = validated_voice {
            self.voice = spec;
        }

        self.vad = vad;
        self.input_format = input_format;
        self.output_format = output_format;
        self.opus_decoder = next_opus_decoder;

        // Drop per-session VAD state & lease on reconfigure so the next audio frame opens a clean stream.
        drop(self.vad_stream.take());
        drop(self.vad_lease.take());
        self.speech_buffer.clear();
        self.in_speech = false;
        self.silence_started = None;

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

    pub async fn handle_audio_frame(&mut self, payload: &[u8]) {
        let Some(pcm_16k) = self.decode_inbound_audio(payload).await else {
            return;
        };

        if !self.vad.enabled {
            let _ = self.append_speech_samples(&pcm_16k).await;
            return;
        }

        if !self.ensure_vad_stream().await {
            return;
        }

        let Some(vad_stream) = self.vad_stream.as_mut() else {
            return;
        };
        let prob = match vad_stream.speech_probability(&pcm_16k).await {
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
                self.cancel_active_utterance(None).await;
                let _ = self
                    .out_tx
                    .send(OutboundFrame::Json(ServerEvent::VadSpeechStart {
                        timestamp_ms: now_ms,
                    }))
                    .await;
            }
            let _ = self.append_speech_samples(&pcm_16k).await;
        } else if self.in_speech {
            if !self.append_speech_samples(&pcm_16k).await {
                return;
            }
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

    async fn decode_inbound_audio(&mut self, payload: &[u8]) -> Option<Vec<f32>> {
        match self.input_format {
            RealtimeAudioFormat::Pcm16 => match pcm16_le_to_f32(payload) {
                Ok(samples) => Some(samples),
                Err(err) => {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    None
                }
            },
            RealtimeAudioFormat::Opus => {
                if self.opus_decoder.is_none() {
                    match self.codec.new_stream_decoder(STT_SAMPLE_RATE) {
                        Ok(decoder) => self.opus_decoder = Some(decoder),
                        Err(err) => {
                            self.send_error(err.code(), err.to_string(), err.recoverable())
                                .await;
                            return None;
                        }
                    }
                }
                let decoder = self.opus_decoder.as_mut()?;
                match decoder.decode_packet(payload) {
                    Ok(samples) => Some(samples),
                    Err(err) => {
                        self.send_error(err.code(), err.to_string(), err.recoverable())
                            .await;
                        None
                    }
                }
            }
        }
    }

    async fn ensure_vad_stream(&mut self) -> bool {
        if self.vad_stream.is_some() {
            return true;
        }
        let lease = self.models.resolve_vad().await;
        match lease.new_stream() {
            Ok(stream) => {
                self.vad_lease = Some(lease);
                self.vad_stream = Some(stream);
                true
            }
            Err(err) => {
                self.send_error(err.code(), err.to_string(), err.recoverable())
                    .await;
                false
            }
        }
    }

    async fn append_speech_samples(&mut self, pcm_16k: &[f32]) -> bool {
        if self.speech_buffer.len().saturating_add(pcm_16k.len()) > MAX_SPEECH_BUFFER_SAMPLES {
            self.speech_buffer.clear();
            self.in_speech = false;
            self.silence_started = None;
            self.send_error(
                "VALIDATION_ERROR",
                "speech buffer exceeded 60s limit".to_string(),
                true,
            )
            .await;
            return false;
        }
        self.speech_buffer.extend_from_slice(pcm_16k);
        true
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

        // Reap an already-finished utterance before checking ID match or buffer limits.
        if self
            .active_utterance
            .as_ref()
            .is_some_and(|active| active.finished.load(Ordering::Acquire))
        {
            self.active_utterance = None;
            self.tts_chunker = SentenceChunker::new(160);
            self.tts_buffered_non_ws = 0;
        }

        let is_same_utterance = self
            .active_utterance
            .as_ref()
            .is_some_and(|active| active.utterance_id == utterance_id);

        let incoming_chars = text.chars().count();
        let projected_chars = if is_same_utterance {
            self.tts_buffered_non_ws.saturating_add(incoming_chars)
        } else {
            incoming_chars
        };
        if projected_chars > MAX_TTS_BUFFER_CHARS {
            self.send_error(
                "VALIDATION_ERROR",
                format!("TTS text buffer exceeded {MAX_TTS_BUFFER_CHARS} character limit"),
                true,
            )
            .await;
            return;
        }

        if !is_same_utterance {
            if self.active_utterance.is_some() {
                self.cancel_active_utterance(None).await;
            }
            if !self
                .start_utterance(utterance_id, voice, speed_override)
                .await
            {
                return;
            }
        }

        let incoming_non_ws = count_non_whitespace(&text);
        let mut sentences = self.tts_chunker.push(&text);
        if flush && let Some(rem) = self.tts_chunker.flush() {
            sentences.push(rem);
        }
        if flush {
            self.tts_buffered_non_ws = 0;
        } else {
            let emitted_non_ws: usize = sentences.iter().map(|s| count_non_whitespace(s)).sum();
            self.tts_buffered_non_ws = self
                .tts_buffered_non_ws
                .saturating_add(incoming_non_ws)
                .saturating_sub(emitted_non_ws);
        }

        let Some(active) = self.active_utterance.as_ref() else {
            return;
        };
        let effective_speed = speed_override.or(active.default_speed);
        for sentence in sentences {
            if active
                .sentence_tx
                .send(UtteranceMsg::Sentence {
                    text: sentence,
                    speed: effective_speed,
                })
                .is_err()
            {
                self.active_utterance = None;
                return;
            }
        }
        if flush && active.sentence_tx.send(UtteranceMsg::End).is_err() {
            self.active_utterance = None;
        }
    }

    async fn start_utterance(
        &mut self,
        utterance_id: String,
        voice: VoiceSpec,
        default_speed: Option<f32>,
    ) -> bool {
        let opus_encoder = match self.output_format {
            RealtimeAudioFormat::Opus => match self.codec.new_stream_encoder() {
                Ok(enc) => Some(enc),
                Err(err) => {
                    self.send_error(err.code(), err.to_string(), err.recoverable())
                        .await;
                    return false;
                }
            },
            RealtimeAudioFormat::Pcm16 => None,
        };

        self.tts_chunker = SentenceChunker::new(160);
        self.tts_buffered_non_ws = 0;

        let sample_rate = match self.output_format {
            RealtimeAudioFormat::Pcm16 => voice.engine.native_sample_rate(),
            RealtimeAudioFormat::Opus => OPUS_SAMPLE_RATE,
        };

        let _ = self
            .out_tx
            .send(OutboundFrame::Json(ServerEvent::TtsAudioStart {
                utterance_id: utterance_id.clone(),
                sample_rate,
                channels: 1,
                format: self.output_format,
            }))
            .await;

        let cancel = CancellationToken::new();
        let finished = Arc::new(AtomicBool::new(false));
        let metrics = Arc::new(UtteranceMetrics::new(sample_rate));
        let (sentence_tx, sentence_rx) = mpsc::unbounded_channel();

        let worker_cfg = UtteranceWorkerConfig {
            utterance_id: utterance_id.clone(),
            audio: Arc::clone(&self.audio),
            voice,
            language: self.language.clone(),
            output_format: self.output_format,
            target_sample_rate: sample_rate,
            opus_encoder,
            out_tx: self.out_tx.clone(),
            cancel: cancel.clone(),
            finished: Arc::clone(&finished),
            metrics: Arc::clone(&metrics),
        };
        let handle = tokio::spawn(run_utterance_worker(worker_cfg, sentence_rx));

        self.active_utterance = Some(ActiveUtterance {
            utterance_id,
            cancel,
            sentence_tx,
            handle,
            finished,
            metrics,
            default_speed,
        });
        true
    }

    async fn cancel_active_utterance(&mut self, expected_id: Option<&str>) {
        let should_cancel = match (&self.active_utterance, expected_id) {
            (Some(active), Some(id)) => {
                active.utterance_id == id && !active.finished.load(Ordering::Acquire)
            }
            (Some(active), None) => !active.finished.load(Ordering::Acquire),
            (None, _) => false,
        };

        if !should_cancel {
            if self
                .active_utterance
                .as_ref()
                .is_some_and(|active| active.finished.load(Ordering::Acquire))
            {
                self.active_utterance = None;
                self.tts_chunker = SentenceChunker::new(160);
                self.tts_buffered_non_ws = 0;
            }
            return;
        }

        if let Some(active) = self.active_utterance.take() {
            active.cancel.cancel();
            self.tts_chunker = SentenceChunker::new(160);
            self.tts_buffered_non_ws = 0;

            if active
                .finished
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                active.handle.abort();
                let (ttfa_ms, rtf) = active.metrics.snapshot();
                let _ = self
                    .out_tx
                    .send(OutboundFrame::Json(ServerEvent::TtsCancelled {
                        utterance_id: active.utterance_id,
                        ttfa_ms,
                        rtf,
                    }))
                    .await;
            }
        }
    }

    async fn send_error(&mut self, code: &str, message: String, recoverable: bool) {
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

async fn run_utterance_worker(
    mut cfg: UtteranceWorkerConfig,
    mut sentence_rx: mpsc::UnboundedReceiver<UtteranceMsg>,
) {
    loop {
        let next = tokio::select! {
            biased;
            () = cfg.cancel.cancelled() => return,
            msg = sentence_rx.recv() => msg,
        };
        let Some(msg) = next else {
            return;
        };

        match msg {
            UtteranceMsg::Sentence { text, speed } => {
                let synth_res = tokio::select! {
                    biased;
                    () = cfg.cancel.cancelled() => return,
                    res = cfg.audio.synthesize_sentence_pcm(
                        &cfg.voice,
                        &text,
                        speed,
                        cfg.language.as_deref(),
                    ) => res,
                };

                let (samples, sr) = match synth_res {
                    Ok(pair) => pair,
                    Err(err) => {
                        emit_worker_error(&cfg.out_tx, &cfg.cancel, &cfg.finished, &err).await;
                        return;
                    }
                };

                if cfg.cancel.is_cancelled() {
                    return;
                }

                let sample_count = samples.len();
                let frames_res = encode_utterance_frames(
                    cfg.output_format,
                    cfg.opus_encoder.as_mut(),
                    samples,
                    sr,
                    cfg.target_sample_rate,
                );
                let frames = match frames_res {
                    Ok(f) => f,
                    Err(err) => {
                        emit_worker_error(&cfg.out_tx, &cfg.cancel, &cfg.finished, &err).await;
                        return;
                    }
                };

                cfg.metrics.record_audio(sample_count, sr);

                if !send_audio_frames(&cfg.out_tx, &cfg.cancel, frames).await {
                    return;
                }
            }
            UtteranceMsg::End => {
                if let Some(encoder) = cfg.opus_encoder.as_mut() {
                    match encoder.flush() {
                        Ok(frames) => {
                            if !send_audio_frames(&cfg.out_tx, &cfg.cancel, frames).await {
                                return;
                            }
                        }
                        Err(err) => {
                            emit_worker_error(&cfg.out_tx, &cfg.cancel, &cfg.finished, &err).await;
                            return;
                        }
                    }
                }

                if cfg.cancel.is_cancelled() {
                    return;
                }

                if cfg
                    .finished
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let (ttfa_ms, rtf) = cfg.metrics.snapshot();
                    let _ = cfg
                        .out_tx
                        .send(OutboundFrame::Json(ServerEvent::TtsAudioEnd {
                            utterance_id: cfg.utterance_id,
                            ttfa_ms,
                            rtf,
                        }))
                        .await;
                }
                return;
            }
        }
    }
}

fn encode_utterance_frames(
    output_format: RealtimeAudioFormat,
    opus_encoder: Option<&mut Box<dyn OpusStreamEncoder>>,
    samples: Vec<f32>,
    sr: u32,
    target_sr: u32,
) -> Result<Vec<Vec<u8>>, DomainError> {
    match output_format {
        RealtimeAudioFormat::Pcm16 => {
            let pcm = if sr == target_sr {
                samples
            } else {
                resample_mono(&samples, sr, target_sr)?
            };
            let bytes = f32_to_pcm16_le(&pcm);
            let chunk_bytes = (((target_sr as usize) * 40) / 1000).max(1) * 2;
            Ok(bytes.chunks(chunk_bytes).map(<[u8]>::to_vec).collect())
        }
        RealtimeAudioFormat::Opus => {
            let encoder = opus_encoder.ok_or_else(|| {
                DomainError::Internal("missing Opus stream encoder for Opus session".into())
            })?;
            encoder.encode_pcm(&samples, sr)
        }
    }
}

async fn send_audio_frames(
    out_tx: &mpsc::Sender<OutboundFrame>,
    cancel: &CancellationToken,
    frames: Vec<Vec<u8>>,
) -> bool {
    for frame in frames {
        let sent = tokio::select! {
            biased;
            () = cancel.cancelled() => return false,
            res = out_tx.send(OutboundFrame::Binary(frame)) => res,
        };
        if sent.is_err() {
            return false;
        }
    }
    true
}

async fn emit_worker_error(
    out_tx: &mpsc::Sender<OutboundFrame>,
    cancel: &CancellationToken,
    finished: &AtomicBool,
    err: &DomainError,
) {
    if cancel.is_cancelled() {
        return;
    }
    if finished
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let _ = out_tx
            .send(OutboundFrame::Json(ServerEvent::Error {
                code: err.code().to_string(),
                message: err.to_string(),
                recoverable: err.recoverable(),
            }))
            .await;
    }
}

fn count_non_whitespace(s: &str) -> usize {
    s.chars().filter(|c| !c.is_whitespace()).count()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    use async_trait::async_trait;
    use tokio::sync::Notify;

    use super::*;
    use crate::application::ports::{
        ModelRepository, SttEngine, SynthesisOutput, TranscriptResult, TtsEngine,
    };
    use crate::domain::model::ModelManifest;
    use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind};

    struct TestRepo;
    #[async_trait]
    impl ModelRepository for TestRepo {
        fn is_installed(&self, _: &ModelManifest) -> bool {
            true
        }
        fn model_dir(&self, id: &str) -> PathBuf {
            PathBuf::from(id)
        }
        async fn pull(&self, m: &ModelManifest) -> Result<PathBuf, DomainError> {
            Ok(PathBuf::from(&m.id))
        }
        async fn remove(&self, _: &str) -> Result<bool, DomainError> {
            Ok(true)
        }
    }

    struct TestStt;
    #[async_trait]
    impl SttEngine for TestStt {
        fn model_id(&self) -> &'static str {
            "parakeet-tdt-0.6b-v3-int8"
        }
        fn is_loaded(&self) -> bool {
            true
        }
        fn unload(&self) {}
        async fn transcribe(
            &self,
            pcm_16k: &[f32],
            language: Option<&str>,
        ) -> Result<TranscriptResult, DomainError> {
            Ok(TranscriptResult {
                text: format!("samples:{}", pcm_16k.len()),
                language: language.unwrap_or("pt-BR").to_string(),
                duration_ms: (pcm_16k.len() as u64 * 1000) / 16_000,
                segments: vec![],
            })
        }
    }

    struct ControlledTts {
        delay_ms: u64,
        started: Option<Arc<Notify>>,
    }

    #[async_trait]
    impl TtsEngine for ControlledTts {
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
            if let Some(started) = &self.started {
                started.notify_waiters();
            }
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            Ok(SynthesisOutput {
                samples: vec![0.25_f32; 2400],
                sample_rate: 24_000,
            })
        }
    }

    struct CountingVadStream {
        calls: usize,
    }

    #[async_trait]
    impl VadStream for CountingVadStream {
        async fn speech_probability(&mut self, pcm_16k: &[f32]) -> Result<f32, DomainError> {
            self.calls += 1;
            let peak = pcm_16k.iter().fold(0.0_f32, |acc, s| acc.max(s.abs()));
            Ok(if peak > 0.1 { 0.95 } else { 0.05 })
        }
    }

    struct CountingVadEngine {
        streams_created: AtomicUsize,
    }

    impl VadEngine for CountingVadEngine {
        fn model_id(&self) -> &'static str {
            "silero-vad"
        }
        fn is_loaded(&self) -> bool {
            true
        }
        fn unload(&self) {}
        fn new_stream(&self) -> Result<Box<dyn VadStream>, DomainError> {
            self.streams_created.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(CountingVadStream { calls: 0 }))
        }
    }

    struct TestOpusDecoder {
        sample_rate: u32,
    }

    impl OpusStreamDecoder for TestOpusDecoder {
        fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, DomainError> {
            assert_eq!(self.sample_rate, STT_SAMPLE_RATE);
            Ok(vec![0.2_f32; packet.len().max(1) * 160])
        }
    }

    struct TestOpusEncoder {
        buffered: usize,
    }

    impl OpusStreamEncoder for TestOpusEncoder {
        fn encode_pcm(
            &mut self,
            pcm: &[f32],
            _sample_rate: u32,
        ) -> Result<Vec<Vec<u8>>, DomainError> {
            self.buffered += pcm.len();
            Ok(vec![vec![1, 2, 3, 4]])
        }
        fn flush(&mut self) -> Result<Vec<Vec<u8>>, DomainError> {
            if self.buffered > 0 {
                self.buffered = 0;
                Ok(vec![vec![9, 9]])
            } else {
                Ok(vec![])
            }
        }
    }

    struct TestCodec;
    impl AudioCodec for TestCodec {
        fn decode_opus_packet(&self, _: &[u8], _: u32) -> Result<Vec<f32>, DomainError> {
            Ok(vec![0.0; 160])
        }
        fn encode_opus_packets(&self, _: &[f32], _: u32) -> Result<Vec<Vec<u8>>, DomainError> {
            Ok(vec![vec![1, 2]])
        }
        fn encode_ogg_opus(&self, _: &[f32], _: u32) -> Result<Vec<u8>, DomainError> {
            Ok(vec![1, 2])
        }
        fn decode_ogg_opus(&self, _: &[u8]) -> Result<(Vec<f32>, u32), DomainError> {
            Ok((vec![0.0; 160], STT_SAMPLE_RATE))
        }
        fn new_stream_decoder(
            &self,
            sample_rate: u32,
        ) -> Result<Box<dyn OpusStreamDecoder>, DomainError> {
            Ok(Box::new(TestOpusDecoder { sample_rate }))
        }
        fn new_stream_encoder(&self) -> Result<Box<dyn OpusStreamEncoder>, DomainError> {
            Ok(Box::new(TestOpusEncoder { buffered: 0 }))
        }
    }

    fn build_realtime(
        tts_delay_ms: u64,
        tts_started: Option<Arc<Notify>>,
    ) -> (RealtimeService, Arc<CountingVadEngine>, Arc<AtomicUsize>) {
        let mut stt_map: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
        stt_map.insert("parakeet-tdt-0.6b-v3-int8".into(), Arc::new(TestStt));
        let mut tts_map: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
        tts_map.insert(
            TtsEngineKind::Kokoro,
            Arc::new(ControlledTts {
                delay_ms: tts_delay_ms,
                started: tts_started,
            }),
        );
        let vad = Arc::new(CountingVadEngine {
            streams_created: AtomicUsize::new(0),
        });
        let codec: Arc<dyn AudioCodec> = Arc::new(TestCodec);
        let models = Arc::new(ModelService::new(
            Arc::new(TestRepo),
            stt_map,
            tts_map,
            Arc::clone(&vad) as Arc<dyn VadEngine>,
            60,
        ));
        let audio = Arc::new(AudioService::new(
            Arc::clone(&models),
            Arc::clone(&codec),
            "parakeet-tdt-0.6b-v3-int8".into(),
            2,
            2,
        ));
        let active_sessions = Arc::new(AtomicUsize::new(0));
        let svc = RealtimeService::new(
            models,
            audio,
            codec,
            VoiceSpec::from_base_voice("pm_alex"),
            Arc::clone(&active_sessions),
        );
        (svc, vad, active_sessions)
    }

    #[tokio::test]
    async fn configure_validates_stt_model_and_vad_bounds() {
        let (svc, _, _) = build_realtime(0, None);
        let (tx, mut rx) = mpsc::channel(16);
        let mut session = svc.open_session(tx);

        // Unknown STT model
        session
            .handle_event(ClientEvent::SessionConfigure {
                stt_model: Some("nonexistent-stt".into()),
                language: None,
                voice: None,
                vad: VadConfig::default(),
                input_format: RealtimeAudioFormat::Pcm16,
                output_format: RealtimeAudioFormat::Pcm16,
            })
            .await;
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::Error {
                ref code,
                recoverable: true,
                ..
            }) if code == "VALIDATION_ERROR"
        ));

        // Invalid VAD threshold
        for threshold in [0.0_f32, -0.2, 1.1, f32::NAN] {
            session
                .handle_event(ClientEvent::SessionConfigure {
                    stt_model: None,
                    language: None,
                    voice: None,
                    vad: VadConfig {
                        enabled: true,
                        threshold,
                        silence_ms: 500,
                    },
                    input_format: RealtimeAudioFormat::Pcm16,
                    output_format: RealtimeAudioFormat::Pcm16,
                })
                .await;
            assert!(matches!(
                rx.recv().await.unwrap(),
                OutboundFrame::Json(ServerEvent::Error {
                    ref code,
                    recoverable: true,
                    ..
                }) if code == "VALIDATION_ERROR"
            ));
        }

        // Invalid VAD silence_ms
        for silence_ms in [0_u64, 9, 10_001] {
            session
                .handle_event(ClientEvent::SessionConfigure {
                    stt_model: None,
                    language: None,
                    voice: None,
                    vad: VadConfig {
                        enabled: true,
                        threshold: 0.5,
                        silence_ms,
                    },
                    input_format: RealtimeAudioFormat::Pcm16,
                    output_format: RealtimeAudioFormat::Pcm16,
                })
                .await;
            assert!(matches!(
                rx.recv().await.unwrap(),
                OutboundFrame::Json(ServerEvent::Error {
                    ref code,
                    recoverable: true,
                    ..
                }) if code == "VALIDATION_ERROR"
            ));
        }
    }

    #[tokio::test]
    async fn speech_buffer_and_tts_buffer_enforce_hard_caps() {
        let (svc, _, _) = build_realtime(0, None);
        let (tx, mut rx) = mpsc::channel(16);
        let mut session = svc.open_session(tx);

        session
            .handle_event(ClientEvent::SessionConfigure {
                stt_model: None,
                language: None,
                voice: None,
                vad: VadConfig {
                    enabled: false,
                    threshold: 0.5,
                    silence_ms: 500,
                },
                input_format: RealtimeAudioFormat::Pcm16,
                output_format: RealtimeAudioFormat::Pcm16,
            })
            .await;
        let _ = rx.recv().await.unwrap();

        // Send 61 seconds of PCM16 samples in chunks -> must trigger recoverable VALIDATION_ERROR.
        let chunk = f32_to_pcm16_le(&vec![0.0_f32; 16_000 * 10]);
        for _ in 0..6 {
            session.handle_audio_frame(&chunk).await;
        }
        assert_eq!(session.speech_buffer.len(), MAX_SPEECH_BUFFER_SAMPLES);
        session.handle_audio_frame(&chunk).await;
        assert_eq!(session.speech_buffer, [] as [f32; 0]);
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::Error {
                ref code,
                recoverable: true,
                ..
            }) if code == "VALIDATION_ERROR"
        ));

        // Oversized TTS input -> must trigger recoverable VALIDATION_ERROR.
        session
            .handle_event(ClientEvent::TtsSpeak {
                utterance_id: "too-big".into(),
                text: "a".repeat(MAX_TTS_BUFFER_CHARS + 1),
                voice: None,
                speed: None,
                flush: false,
            })
            .await;
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::Error {
                ref code,
                recoverable: true,
                ..
            }) if code == "VALIDATION_ERROR"
        ));
    }

    #[tokio::test]
    async fn concurrent_barge_in_cancels_in_flight_synthesis_under_50ms() {
        let started = Arc::new(Notify::new());
        let (svc, vad, _) = build_realtime(500, Some(Arc::clone(&started)));
        let (tx, mut rx) = mpsc::channel(32);
        let mut session = svc.open_session(tx);

        // Start a slow (500ms) TTS utterance with a complete sentence so worker enters synthesize().
        session
            .handle_event(ClientEvent::TtsSpeak {
                utterance_id: "utt-inflight".into(),
                text: "Frase demorada em síntese.".into(),
                voice: None,
                speed: None,
                flush: true,
            })
            .await;

        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::TtsAudioStart { ref utterance_id, .. })
            if utterance_id == "utt-inflight"
        ));
        started.notified().await;

        // Trigger VAD barge-in while synthesis is mid-flight!
        let speech_pcm = f32_to_pcm16_le(&vec![0.4_f32; 512]);
        let cancel_clock = Instant::now();
        session.handle_audio_frame(&speech_pcm).await;
        let elapsed = cancel_clock.elapsed();

        assert_eq!(vad.streams_created.load(Ordering::Relaxed), 1);
        assert!(
            elapsed < Duration::from_millis(50),
            "VAD barge-in took {elapsed:?} (must be < 50ms)"
        );
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::TtsCancelled { ref utterance_id, .. })
            if utterance_id == "utt-inflight"
        ));
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::VadSpeechStart { .. })
        ));
    }

    #[tokio::test]
    async fn opus_stream_encoder_flushes_on_end_and_supersedes_active_utterance() {
        let started = Arc::new(Notify::new());
        let (svc, _, active_sessions) = build_realtime(300, Some(Arc::clone(&started)));
        let (tx, mut rx) = mpsc::channel(32);
        let mut session = svc.open_session(tx);
        assert_eq!(active_sessions.load(Ordering::Relaxed), 1);

        session
            .handle_event(ClientEvent::SessionConfigure {
                stt_model: None,
                language: None,
                voice: None,
                vad: VadConfig {
                    enabled: false,
                    threshold: 0.5,
                    silence_ms: 500,
                },
                input_format: RealtimeAudioFormat::Opus,
                output_format: RealtimeAudioFormat::Opus,
            })
            .await;
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::SessionReady { .. })
        ));

        // Start utterance 1 (takes 300ms)
        session
            .handle_event(ClientEvent::TtsSpeak {
                utterance_id: "u1".into(),
                text: "Primeira fala.".into(),
                voice: None,
                speed: None,
                flush: true,
            })
            .await;
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::TtsAudioStart { ref utterance_id, .. }) if utterance_id == "u1"
        ));
        started.notified().await;

        // Immediately supersede with utterance 2 -> u1 must cancel cleanly before u2 starts.
        session
            .handle_event(ClientEvent::TtsSpeak {
                utterance_id: "u2".into(),
                text: "Segunda fala.".into(),
                voice: None,
                speed: None,
                flush: true,
            })
            .await;

        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::TtsCancelled { ref utterance_id, .. }) if utterance_id == "u1"
        ));
        assert!(matches!(
            rx.recv().await.unwrap(),
            OutboundFrame::Json(ServerEvent::TtsAudioStart { ref utterance_id, .. }) if utterance_id == "u2"
        ));

        let mut binary_frames = Vec::new();
        while let Some(frame) = rx.recv().await {
            match frame {
                OutboundFrame::Binary(bytes) => binary_frames.push(bytes),
                OutboundFrame::Json(ServerEvent::TtsAudioEnd {
                    ref utterance_id, ..
                }) if utterance_id == "u2" => {
                    break;
                }
                _ => {}
            }
        }
        // Encoded packet [1,2,3,4] + flushed packet [9,9].
        assert_eq!(binary_frames, vec![vec![1, 2, 3, 4], vec![9, 9]]);

        drop(session);
        assert_eq!(active_sessions.load(Ordering::Relaxed), 0);
    }
}
