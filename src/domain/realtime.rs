use serde::{Deserialize, Serialize};

use crate::domain::audio::RealtimeAudioFormat;
use crate::domain::voice::VoiceInput;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VadConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_vad_threshold")]
    pub threshold: f32,
    #[serde(default = "default_silence_ms")]
    pub silence_ms: u64,
}

const fn default_true() -> bool {
    true
}
const fn default_vad_threshold() -> f32 {
    0.5
}
const fn default_silence_ms() -> u64 {
    600
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            threshold: default_vad_threshold(),
            silence_ms: default_silence_ms(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    #[serde(rename = "session.configure")]
    SessionConfigure {
        #[serde(default)]
        stt_model: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        voice: Option<VoiceInput>,
        #[serde(default)]
        vad: VadConfig,
        #[serde(default)]
        input_format: RealtimeAudioFormat,
        #[serde(default)]
        output_format: RealtimeAudioFormat,
    },
    #[serde(rename = "stt.commit")]
    SttCommit,
    #[serde(rename = "tts.speak")]
    TtsSpeak {
        utterance_id: String,
        text: String,
        #[serde(default)]
        voice: Option<VoiceInput>,
        #[serde(default)]
        speed: Option<f32>,
        #[serde(default)]
        flush: bool,
    },
    #[serde(rename = "tts.cancel")]
    TtsCancel {
        #[serde(default)]
        utterance_id: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    #[serde(rename = "session.ready")]
    SessionReady {
        input_format: RealtimeAudioFormat,
        output_format: RealtimeAudioFormat,
        voice_engine: String,
        stt_model: String,
        vad_enabled: bool,
    },
    #[serde(rename = "vad.speech_start")]
    VadSpeechStart { timestamp_ms: u64 },
    #[serde(rename = "vad.speech_end")]
    VadSpeechEnd { timestamp_ms: u64 },
    #[serde(rename = "stt.partial")]
    SttPartial {
        text: String,
        language: String,
        latency_ms: u64,
    },
    #[serde(rename = "stt.final")]
    SttFinal {
        text: String,
        language: String,
        latency_ms: u64,
    },
    #[serde(rename = "tts.audio_start")]
    TtsAudioStart {
        utterance_id: String,
        sample_rate: u32,
        channels: u16,
        format: RealtimeAudioFormat,
    },
    #[serde(rename = "tts.audio_end")]
    TtsAudioEnd {
        utterance_id: String,
        ttfa_ms: u64,
        rtf: f32,
    },
    #[serde(rename = "tts.cancelled")]
    TtsCancelled {
        utterance_id: String,
        ttfa_ms: u64,
        rtf: f32,
    },
    #[serde(rename = "error")]
    Error {
        code: String,
        message: String,
        recoverable: bool,
    },
}
