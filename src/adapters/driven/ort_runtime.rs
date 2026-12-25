use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::application::ports::{SystemDiagnostics, SystemDiagnosticsSnapshot};
use crate::domain::error::DomainError;

static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);
const MAX_ORT_SCAN_DIRS: usize = 256;

#[derive(Debug, Clone)]
pub struct OrtRuntime {
    intra_threads: usize,
    dylib_path: Option<String>,
}

impl OrtRuntime {
    pub fn new(intra_threads: usize, dylib_path: Option<String>) -> Self {
        let dylib_path = dylib_path
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            intra_threads: intra_threads.max(1),
            dylib_path,
        }
    }

    #[must_use]
    pub fn with_max_intra_threads(&self, max_threads: usize) -> Self {
        Self {
            intra_threads: self.intra_threads.min(max_threads.max(1)),
            dylib_path: self.dylib_path.clone(),
        }
    }

    pub fn environment(&self) -> Result<Environment, DomainError> {
        if let Some(explicit) = &self.dylib_path {
            let path = Path::new(explicit);
            if (path.is_absolute() || explicit.contains(std::path::MAIN_SEPARATOR))
                && !path.is_file()
            {
                return Err(DomainError::RuntimeUnavailable(format!(
                    "ONNX Runtime dynamic library not found at '{explicit}' (set ORT_DYLIB_PATH)"
                )));
            }
        }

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
        if !model_path.is_file() {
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
            .map_err(|err| DomainError::RuntimeUnavailable(format!("ort intra threads: {err}")))?
            .with_inter_threads(1)
            .map_err(|err| DomainError::RuntimeUnavailable(format!("ort inter threads: {err}")))?
            .commit_from_file(model_path)
            .map_err(|err| {
                DomainError::RuntimeUnavailable(format!(
                    "failed to load ONNX session {}: {err}",
                    model_path.display()
                ))
            })
    }
}

#[derive(Debug, Clone)]
pub struct LocalSystemDiagnostics {
    configured_ort_dylib: Option<String>,
}

impl LocalSystemDiagnostics {
    pub fn new(configured_ort_dylib: Option<String>) -> Self {
        let configured_ort_dylib = configured_ort_dylib
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            configured_ort_dylib,
        }
    }

    fn resolve_ort_dylib(&self) -> Option<String> {
        if let Some(configured) = &self.configured_ort_dylib
            && Path::new(configured).is_file()
        {
            return Some(configured.clone());
        }
        discover_onnxruntime_dylib()
    }
}

impl SystemDiagnostics for LocalSystemDiagnostics {
    fn probe(&self) -> SystemDiagnosticsSnapshot {
        SystemDiagnosticsSnapshot {
            ort_dylib_path: self.resolve_ort_dylib(),
            memory_rss_mb: read_process_rss_mb(),
        }
    }
}

fn read_process_rss_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/self/statm")
            && let Some(rss_pages) = content.split_whitespace().nth(1)
            && let Ok(pages) = rss_pages.parse::<u64>()
        {
            // Standard 4 KiB page size on Linux x86_64/ARM64.
            return pages.saturating_mul(4096) / (1024 * 1024);
        }
    }
    0
}

fn default_ort_dylib_name() -> String {
    format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// Searches standard library locations and `ORT_DYLIB_PATH` for the ONNX Runtime shared library.
pub fn discover_onnxruntime_dylib() -> Option<String> {
    if let Ok(path) = std::env::var("ORT_DYLIB_PATH") {
        let trimmed = path.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_file() {
            return Some(trimmed.to_string());
        }
    }

    for candidate in [
        "/usr/lib/libonnxruntime.so",
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
        "/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib64/libonnxruntime.so",
        "/opt/homebrew/lib/libonnxruntime.dylib",
        "/usr/local/lib/libonnxruntime.dylib",
    ] {
        if Path::new(candidate).is_file() {
            return Some(candidate.to_string());
        }
    }

    if let Ok(home) = std::env::var("HOME") {
        let uv_cache = PathBuf::from(home).join(".cache/uv/archive-v0");
        if let Some(found) = find_ort_in_uv_archive(&uv_cache) {
            return Some(found.to_string_lossy().into_owned());
        }
        let mut remaining_dirs = MAX_ORT_SCAN_DIRS;
        if let Some(found) = find_ort_in_dir(&uv_cache, 5, &mut remaining_dirs) {
            return Some(found.to_string_lossy().into_owned());
        }
    }
    None
}

/// Fast targeted scan of `uv` wheel archive cache (`<hash>/onnxruntime/capi/libonnxruntime.*`)
/// so large caches (1000+ unrelated wheels) never miss ONNX Runtime or waste budget recursing.
fn find_ort_in_uv_archive(uv_cache: &Path) -> Option<PathBuf> {
    if !uv_cache.is_dir() {
        return None;
    }
    let mut best: Option<(String, PathBuf)> = None;
    for entry in std::fs::read_dir(uv_cache).ok()?.flatten() {
        let capi_dir = entry.path().join("onnxruntime/capi");
        if !capi_dir.is_dir() {
            continue;
        }
        let Ok(capi_entries) = std::fs::read_dir(&capi_dir) else {
            continue;
        };
        for file in capi_entries.flatten() {
            let path = file.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with("libonnxruntime.so") || name.starts_with("libonnxruntime.dylib") {
                let candidate_key = name.to_string();
                if best.as_ref().is_none_or(|(k, _)| candidate_key > *k) {
                    best = Some((candidate_key, path));
                }
            }
        }
    }
    best.map(|(_, path)| path)
}

fn find_ort_in_dir(dir: &Path, depth: usize, remaining_dirs: &mut usize) -> Option<PathBuf> {
    if depth == 0 || *remaining_dirs == 0 || !dir.is_dir() {
        return None;
    }
    *remaining_dirs -= 1;

    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .collect();
    // Sort descending so newer versioned directories and libraries win deterministically.
    entries.sort_by(|a, b| b.cmp(a));

    let mut subdirs = Vec::new();
    for path in entries {
        if path.is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
            && (name.starts_with("libonnxruntime.so") || name.starts_with("libonnxruntime.dylib"))
        {
            return Some(path);
        }
        if path.is_dir() {
            subdirs.push(path);
        }
    }

    for subdir in subdirs {
        if *remaining_dirs == 0 {
            break;
        }
        if let Some(found) = find_ort_in_dir(&subdir, depth - 1, remaining_dirs) {
            return Some(found);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn missing_dylib_returns_runtime_unavailable_without_panicking() {
        let runtime = OrtRuntime::new(1, Some("/nonexistent/interprete/libonnxruntime.so".into()));
        assert!(matches!(
            runtime.environment(),
            Err(DomainError::RuntimeUnavailable(_))
        ));
    }

    #[test]
    fn empty_or_whitespace_dylib_path_falls_back_to_none() {
        assert!(OrtRuntime::new(2, Some(String::new())).dylib_path.is_none());
        assert!(
            OrtRuntime::new(2, Some("   \t ".into()))
                .dylib_path
                .is_none()
        );
        assert_eq!(
            OrtRuntime::new(2, Some("  /tmp/libonnxruntime.so  ".into()))
                .dylib_path
                .as_deref(),
            Some("/tmp/libonnxruntime.so")
        );
    }

    #[test]
    fn with_max_intra_threads_caps_without_increasing() {
        let rt = OrtRuntime::new(8, None);
        assert_eq!(rt.with_max_intra_threads(4).intra_threads, 4);
        assert_eq!(rt.with_max_intra_threads(16).intra_threads, 8);
        assert_eq!(rt.with_max_intra_threads(0).intra_threads, 1);
    }

    #[test]
    fn find_ort_in_dir_prefers_newest_version_and_respects_budget() {
        let dir = TempDir::new().unwrap();
        let older = dir.path().join("v1.18");
        let newer = dir.path().join("v1.22");
        std::fs::create_dir_all(&older).unwrap();
        std::fs::create_dir_all(&newer).unwrap();
        std::fs::write(older.join("libonnxruntime.so.1.18"), b"old").unwrap();
        let expected = newer.join("libonnxruntime.so.1.22");
        std::fs::write(&expected, b"new").unwrap();

        let mut budget = MAX_ORT_SCAN_DIRS;
        let found = find_ort_in_dir(dir.path(), 3, &mut budget);
        assert_eq!(found, Some(expected));

        let mut zero_budget = 0;
        assert!(find_ort_in_dir(dir.path(), 3, &mut zero_budget).is_none());
    }
}
