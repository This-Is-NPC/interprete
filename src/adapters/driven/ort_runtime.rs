use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::domain::error::DomainError;

static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

#[derive(Debug, Clone)]
pub struct OrtRuntime {
    intra_threads: usize,
    dylib_path: Option<String>,
}

impl OrtRuntime {
    pub fn new(intra_threads: usize, dylib_path: Option<String>) -> Self {
        Self {
            intra_threads: intra_threads.max(1),
            dylib_path,
        }
    }

    pub fn environment(&self) -> Result<Environment, DomainError> {
        let mut guard = ORT_ENV
            .lock()
            .map_err(|_| DomainError::Internal("ORT environment lock poisoned".into()))?;
        if let Some(env) = guard.as_ref() {
            return Ok(env.clone());
        }

        let dylib = self
            .dylib_path
            .clone()
            .or_else(discover_onnxruntime_dylib)
            .unwrap_or_else(default_ort_dylib_name);

        // Always use `init_from` under `load-dynamic` so a missing shared library
        // returns a recoverable `DomainError::RuntimeUnavailable` instead of panicking.
        let env = ort::init_from(&dylib)
            .map_err(|err| {
                DomainError::RuntimeUnavailable(format!(
                    "ONNX Runtime dynamic library unavailable at '{dylib}' (set ORT_DYLIB_PATH): {err}"
                ))
            })?
            .with_name("interprete")
            .with_telemetry(false)
            .build()
            .map_err(|err| {
                DomainError::RuntimeUnavailable(format!(
                    "failed to initialize ONNX Runtime environment: {err}"
                ))
            })?;

        *guard = Some(env.clone());
        Ok(env)
    }

    pub fn load_session(&self, model_path: &Path) -> Result<Session, DomainError> {
        if !model_path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing ONNX model file: {}",
                model_path.display()
            )));
        }
        let env = self.environment()?;
        Session::builder(&env)
            .map_err(|err| DomainError::RuntimeUnavailable(format!("ort session builder: {err}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|err| DomainError::RuntimeUnavailable(format!("ort opt level: {err}")))?
            .with_intra_threads(self.intra_threads)
            .map_err(|err| DomainError::RuntimeUnavailable(format!("ort threads: {err}")))?
            .commit_from_file(model_path)
            .map_err(|err| {
                DomainError::RuntimeUnavailable(format!(
                    "failed to load ONNX session {}: {err}",
                    model_path.display()
                ))
            })
    }
}

fn default_ort_dylib_name() -> String {
    format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// Searches standard library locations and `ORT_DYLIB_PATH` for `libonnxruntime.so`.
pub fn discover_onnxruntime_dylib() -> Option<String> {
    if let Ok(path) = std::env::var("ORT_DYLIB_PATH")
        && Path::new(&path).exists()
    {
        return Some(path);
    }

    for candidate in [
        "/usr/lib/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib64/libonnxruntime.so",
    ] {
        if Path::new(candidate).exists() {
            return Some(candidate.to_string());
        }
    }

    if let Ok(home) = std::env::var("HOME") {
        let uv_cache = PathBuf::from(home).join(".cache/uv/archive-v0");
        if let Some(found) = find_ort_in_dir(&uv_cache, 5) {
            return Some(found.to_string_lossy().into_owned());
        }
    }
    None
}

fn find_ort_in_dir(dir: &Path, depth: usize) -> Option<PathBuf> {
    if depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.starts_with("libonnxruntime.so")
        {
            return Some(path);
        }
        if path.is_dir()
            && let Some(found) = find_ort_in_dir(&path, depth - 1)
        {
            return Some(found);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_dylib_returns_runtime_unavailable_without_panicking() {
        let runtime = OrtRuntime::new(1, Some("/nonexistent/interprete/libonnxruntime.so".into()));
        assert!(matches!(
            runtime.environment(),
            Err(DomainError::RuntimeUnavailable(_))
        ));
    }
}
