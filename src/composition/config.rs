use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::application::voice_service::ReferenceLimits;
use crate::domain::error::DomainError;

#[derive(Debug, Clone, Deserialize, Default)]
pub struct AppConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub defaults: DefaultsConfig,
    #[serde(default)]
    pub limits: LimitsConfig,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ServerConfig {
    pub socket: Option<PathBuf>,
    pub listen: Option<String>,
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StorageConfig {
    pub data_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RuntimeConfig {
    pub ort_dylib_path: Option<String>,
    #[serde(default = "default_intra_threads")]
    pub intra_threads: usize,
    #[serde(default = "default_idle_unload_secs")]
    pub idle_unload_secs: u64,
    #[serde(default)]
    pub preload: Vec<String>,
    #[serde(default = "default_concurrency")]
    pub max_stt_concurrency: usize,
    #[serde(default = "default_concurrency")]
    pub max_tts_concurrency: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            ort_dylib_path: std::env::var("ORT_DYLIB_PATH").ok(),
            intra_threads: default_intra_threads(),
            idle_unload_secs: default_idle_unload_secs(),
            preload: Vec::new(),
            max_stt_concurrency: default_concurrency(),
            max_tts_concurrency: default_concurrency(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DefaultsConfig {
    #[serde(default = "default_stt_model")]
    pub stt_model: String,
    #[serde(default = "default_tts_voice")]
    pub tts_voice: String,
    #[serde(default = "default_vad_model")]
    pub vad_model: String,
}

impl Default for DefaultsConfig {
    fn default() -> Self {
        Self {
            stt_model: default_stt_model(),
            tts_voice: default_tts_voice(),
            vad_model: default_vad_model(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LimitsConfig {
    #[serde(default = "default_max_ref_bytes")]
    pub max_ref_audio_bytes: usize,
    #[serde(default = "default_min_ref_secs")]
    pub min_ref_audio_secs: f32,
    #[serde(default = "default_max_ref_secs")]
    pub max_ref_audio_secs: f32,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_ref_audio_bytes: default_max_ref_bytes(),
            min_ref_audio_secs: default_min_ref_secs(),
            max_ref_audio_secs: default_max_ref_secs(),
        }
    }
}

impl LimitsConfig {
    pub fn as_reference_limits(&self) -> ReferenceLimits {
        ReferenceLimits {
            max_bytes: self.max_ref_audio_bytes,
            min_secs: self.min_ref_audio_secs,
            max_secs: self.max_ref_audio_secs,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindTarget {
    Unix(PathBuf),
    Tcp(SocketAddr),
}

impl AppConfig {
    pub fn load(path: Option<&Path>) -> Result<Self, DomainError> {
        let mut cfg = if let Some(p) = path {
            let raw = std::fs::read_to_string(p).map_err(|err| {
                DomainError::Validation(format!("cannot read config {}: {err}", p.display()))
            })?;
            toml::from_str::<Self>(&raw).map_err(|err| {
                DomainError::Validation(format!("invalid config {}: {err}", p.display()))
            })?
        } else {
            Self::default()
        };

        if let Ok(val) = std::env::var("INTERPRETE_DATA_DIR") {
            cfg.storage.data_dir = Some(PathBuf::from(val));
        }
        if let Ok(val) = std::env::var("ORT_DYLIB_PATH") {
            cfg.runtime.ort_dylib_path = Some(val);
        }
        if let Ok(val) = std::env::var("INTERPRETE_IDLE_UNLOAD_SECS")
            && let Ok(secs) = val.parse::<u64>()
        {
            cfg.runtime.idle_unload_secs = secs;
        }
        Ok(cfg)
    }

    pub fn resolved_data_dir(&self) -> PathBuf {
        if let Some(dir) = &self.storage.data_dir {
            return dir.clone();
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            return PathBuf::from(xdg).join("interprete");
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(".local/share/interprete");
        }
        PathBuf::from(".interprete-data")
    }

    pub fn resolved_socket_path(&self) -> PathBuf {
        if let Some(sock) = &self.server.socket {
            return sock.clone();
        }
        if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
            return PathBuf::from(runtime).join("interprete.sock");
        }
        PathBuf::from("/tmp/interprete.sock")
    }

    /// Resolves Unix or TCP bind target and enforces NFR-05 (mandatory Bearer token on non-loopback TCP).
    pub fn resolve_and_validate_bind(&self) -> Result<BindTarget, DomainError> {
        if let Some(listen) = &self.server.listen {
            let addr: SocketAddr = listen.parse().map_err(|err| {
                DomainError::Validation(format!("invalid --listen address '{listen}': {err}"))
            })?;
            let has_token = self
                .server
                .auth_token
                .as_deref()
                .is_some_and(|t| !t.trim().is_empty());
            if !addr.ip().is_loopback() && !has_token {
                return Err(DomainError::Unauthorized(format!(
                    "refusing to bind non-loopback address {addr} without auth_token (NFR-05)"
                )));
            }
            return Ok(BindTarget::Tcp(addr));
        }
        Ok(BindTarget::Unix(self.resolved_socket_path()))
    }
}

fn default_intra_threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(2, usize::from);
    (cores / 2).max(1)
}
const fn default_idle_unload_secs() -> u64 {
    300
}
const fn default_concurrency() -> usize {
    2
}
fn default_stt_model() -> String {
    "parakeet-tdt-0.6b-v3-int8".into()
}
fn default_tts_voice() -> String {
    "tactical_mentor_br".into()
}
fn default_vad_model() -> String {
    "silero-vad".into()
}
const fn default_max_ref_bytes() -> usize {
    5 * 1024 * 1024
}
const fn default_min_ref_secs() -> f32 {
    1.0
}
const fn default_max_ref_secs() -> f32 {
    30.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_loopback_bind_requires_auth_token() {
        let mut cfg = AppConfig::default();
        cfg.server.listen = Some("0.0.0.0:7740".into());
        assert!(cfg.resolve_and_validate_bind().is_err());

        cfg.server.auth_token = Some("secret-token".into());
        assert!(cfg.resolve_and_validate_bind().is_ok());
    }

    #[test]
    fn loopback_bind_works_without_auth_token() {
        let mut cfg = AppConfig::default();
        cfg.server.listen = Some("127.0.0.1:7740".into());
        assert_eq!(
            cfg.resolve_and_validate_bind().unwrap(),
            BindTarget::Tcp("127.0.0.1:7740".parse().unwrap())
        );
    }
}
