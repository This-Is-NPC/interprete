use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use serde::Deserialize;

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
}

#[derive(Clone, Deserialize, Default)]
pub struct ServerConfig {
    pub socket: Option<PathBuf>,
    pub listen: Option<String>,
    pub auth_token: Option<String>,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("socket", &self.socket)
            .field("listen", &self.listen)
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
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
            ort_dylib_path: non_empty_env_with("ORT_DYLIB_PATH", &|k| std::env::var(k).ok()),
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindTarget {
    Unix(PathBuf),
    Tcp(SocketAddr),
}

fn non_empty_env_with<F: Fn(&str) -> Option<String>>(name: &str, env: &F) -> Option<String> {
    env(name)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn absolute_env_path_with<F: Fn(&str) -> Option<String>>(name: &str, env: &F) -> Option<PathBuf> {
    non_empty_env_with(name, env)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
}

impl AppConfig {
    pub fn load(path: Option<&Path>) -> Result<Self, DomainError> {
        Self::load_with_env(path, |k| std::env::var(k).ok())
    }

    fn load_with_env<F: Fn(&str) -> Option<String>>(
        path: Option<&Path>,
        env: F,
    ) -> Result<Self, DomainError> {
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

        if let Some(raw_token) = cfg.server.auth_token.take() {
            let trimmed = raw_token.trim();
            if trimmed.is_empty() {
                return Err(DomainError::Validation(
                    "auth_token cannot be empty or whitespace".into(),
                ));
            }
            cfg.server.auth_token = Some(trimmed.to_string());
        }

        if let Some(val) = non_empty_env_with("INTERPRETE_DATA_DIR", &env) {
            cfg.storage.data_dir = Some(PathBuf::from(val));
        }
        if let Some(val) = non_empty_env_with("INTERPRETE_AUTH_TOKEN", &env) {
            cfg.server.auth_token = Some(val);
        }
        if let Some(val) = non_empty_env_with("ORT_DYLIB_PATH", &env) {
            cfg.runtime.ort_dylib_path = Some(val);
        }
        if let Some(val) = non_empty_env_with("INTERPRETE_IDLE_UNLOAD_SECS", &env) {
            let secs = val.parse::<u64>().map_err(|err| {
                DomainError::Validation(format!(
                    "invalid INTERPRETE_IDLE_UNLOAD_SECS '{val}': {err}"
                ))
            })?;
            cfg.runtime.idle_unload_secs = secs;
        }
        Ok(cfg)
    }

    pub fn resolved_data_dir(&self) -> PathBuf {
        self.resolved_data_dir_with_env(|k| std::env::var(k).ok())
    }

    fn resolved_data_dir_with_env<F: Fn(&str) -> Option<String>>(&self, env: F) -> PathBuf {
        if let Some(dir) = &self.storage.data_dir
            && !dir.as_os_str().is_empty()
        {
            return dir.clone();
        }
        if let Some(xdg) = absolute_env_path_with("XDG_DATA_HOME", &env) {
            return xdg.join("interprete");
        }
        if let Some(home) = absolute_env_path_with("HOME", &env) {
            return home.join(".local/share/interprete");
        }
        PathBuf::from(".interprete-data")
    }

    pub fn resolved_socket_path(&self) -> PathBuf {
        self.resolved_socket_path_with_env(|k| std::env::var(k).ok())
    }

    fn resolved_socket_path_with_env<F: Fn(&str) -> Option<String>>(&self, env: F) -> PathBuf {
        if let Some(sock) = &self.server.socket
            && !sock.as_os_str().is_empty()
        {
            return sock.clone();
        }
        if let Some(runtime) = absolute_env_path_with("XDG_RUNTIME_DIR", &env) {
            return runtime.join("interprete.sock");
        }
        if let Some(state_home) = absolute_env_path_with("XDG_STATE_HOME", &env) {
            return state_home.join("interprete").join("interprete.sock");
        }
        if let Some(home) = absolute_env_path_with("HOME", &env) {
            return home.join(".local/state/interprete/interprete.sock");
        }
        self.resolved_data_dir_with_env(env).join("interprete.sock")
    }

    /// Resolves Unix or TCP bind target and enforces NFR-05 (mandatory Bearer token on non-loopback TCP).
    pub fn resolve_and_validate_bind(&self) -> Result<BindTarget, DomainError> {
        if let Some(token) = &self.server.auth_token
            && token.trim().is_empty()
        {
            return Err(DomainError::Validation(
                "auth_token cannot be empty or whitespace".into(),
            ));
        }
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
    "M1".into()
}
fn default_vad_model() -> String {
    "silero-vad".into()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use tempfile::TempDir;

    use super::*;

    fn env_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key| map.get(key).cloned()
    }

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

    #[test]
    fn server_config_debug_redacts_auth_token() {
        let cfg = ServerConfig {
            socket: Some(PathBuf::from("/run/user/1000/interprete.sock")),
            listen: Some("127.0.0.1:7740".into()),
            auth_token: Some("super-secret-value".into()),
        };
        let rendered = format!("{cfg:?}");
        assert!(rendered.contains("[REDACTED]"));
        assert!(!rendered.contains("super-secret-value"));
    }

    #[test]
    fn empty_and_relative_env_vars_are_ignored() {
        let env = env_from(&[
            ("INTERPRETE_DATA_DIR", "   "),
            ("INTERPRETE_AUTH_TOKEN", ""),
            ("XDG_DATA_HOME", "relative/path"),
            ("XDG_RUNTIME_DIR", ""),
            ("XDG_STATE_HOME", "relative/state"),
            ("HOME", "/home/tester"),
        ]);

        let cfg = AppConfig::load_with_env(None, &env).unwrap();
        assert!(cfg.storage.data_dir.is_none());
        assert!(cfg.server.auth_token.is_none());
        assert_eq!(
            cfg.resolved_data_dir_with_env(&env),
            PathBuf::from("/home/tester/.local/share/interprete")
        );
        assert_eq!(
            cfg.resolved_socket_path_with_env(&env),
            PathBuf::from("/home/tester/.local/state/interprete/interprete.sock")
        );

        let runtime_env = env_from(&[
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
            ("XDG_STATE_HOME", "/home/tester/.state"),
        ]);
        assert_eq!(
            cfg.resolved_socket_path_with_env(&runtime_env),
            PathBuf::from("/run/user/1000/interprete.sock")
        );

        let state_env = env_from(&[("XDG_STATE_HOME", "/var/lib/custom-state")]);
        assert_eq!(
            cfg.resolved_socket_path_with_env(&state_env),
            PathBuf::from("/var/lib/custom-state/interprete/interprete.sock")
        );
    }

    #[test]
    fn invalid_idle_unload_secs_returns_validation_error() {
        let env = env_from(&[("INTERPRETE_IDLE_UNLOAD_SECS", "not-a-number")]);
        let err = AppConfig::load_with_env(None, &env).unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn blank_auth_token_in_toml_returns_validation_error_and_trims_valid() {
        let dir = TempDir::new().unwrap();
        let blank_cfg = dir.path().join("blank.toml");
        std::fs::write(&blank_cfg, "[server]\nauth_token = \"   \"\n").unwrap();
        let err = AppConfig::load_with_env(Some(&blank_cfg), env_from(&[])).unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));

        let valid_cfg = dir.path().join("valid.toml");
        std::fs::write(&valid_cfg, "[server]\nauth_token = \"  my-token  \"\n").unwrap();
        let loaded = AppConfig::load_with_env(Some(&valid_cfg), env_from(&[])).unwrap();
        assert_eq!(loaded.server.auth_token.as_deref(), Some("my-token"));
    }
}
