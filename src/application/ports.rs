use std::path::PathBuf;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::domain::error::DomainError;
use crate::domain::model::ModelManifest;
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind, VoiceSpec};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptResult {
    pub text: String,
    pub language: String,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<TranscriptSegment>,
}

#[derive(Debug, Clone)]
pub struct SynthesisOutput {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

#[async_trait]
pub trait SttEngine: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_loaded(&self) -> bool;
    fn unload(&self);
    async fn transcribe(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError>;
}

#[async_trait]
pub trait TtsEngine: Send + Sync {
    fn kind(&self) -> TtsEngineKind;
    fn model_id(&self) -> &str;
    fn is_loaded(&self) -> bool;
    fn unload(&self);
    fn list_base_voices(&self) -> Vec<BaseVoiceInfo>;
    async fn synthesize(
        &self,
        voice: &VoiceSpec,
        text: &str,
        speed_override: Option<f32>,
        language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError>;
}

#[async_trait]
pub trait VadStream: Send {
    async fn speech_probability(&mut self, pcm_16k: &[f32]) -> Result<f32, DomainError>;
}

pub trait VadEngine: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_loaded(&self) -> bool;
    fn unload(&self);
    fn new_stream(&self) -> Result<Box<dyn VadStream>, DomainError>;
}

#[async_trait]
pub trait ModelRepository: Send + Sync {
    fn is_installed(&self, manifest: &ModelManifest) -> bool;
    fn model_dir(&self, model_id: &str) -> PathBuf;
    async fn pull(&self, manifest: &ModelManifest) -> Result<PathBuf, DomainError>;
    async fn remove(&self, model_id: &str) -> Result<bool, DomainError>;
}

pub trait OpusStreamDecoder: Send {
    fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, DomainError>;
}

pub trait OpusStreamEncoder: Send {
    fn encode_pcm(&mut self, pcm: &[f32], sample_rate: u32) -> Result<Vec<Vec<u8>>, DomainError>;
    fn flush(&mut self) -> Result<Vec<Vec<u8>>, DomainError>;
}

pub trait AudioCodec: Send + Sync {
    fn decode_opus_packet(&self, packet: &[u8], sample_rate: u32) -> Result<Vec<f32>, DomainError>;
    fn encode_opus_packets(
        &self,
        pcm: &[f32],
        sample_rate: u32,
    ) -> Result<Vec<Vec<u8>>, DomainError>;
    fn encode_ogg_opus(&self, pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>, DomainError>;
    fn decode_ogg_opus(&self, bytes: &[u8]) -> Result<(Vec<f32>, u32), DomainError>;
    fn new_stream_decoder(
        &self,
        sample_rate: u32,
    ) -> Result<Box<dyn OpusStreamDecoder>, DomainError>;
    fn new_stream_encoder(&self) -> Result<Box<dyn OpusStreamEncoder>, DomainError>;
}

#[derive(Debug, Clone)]
pub struct SystemDiagnosticsSnapshot {
    pub ort_dylib_path: Option<String>,
    pub memory_rss_mb: u64,
}

pub trait SystemDiagnostics: Send + Sync {
    fn probe(&self) -> SystemDiagnosticsSnapshot;
}
