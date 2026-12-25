use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Serialize;

use crate::application::model_service::ModelService;
use crate::domain::model::ModelRecord;

#[derive(Debug, Clone, Serialize)]
pub struct HealthReport {
    pub status: &'static str,
    pub version: &'static str,
    pub loaded_engines: Vec<String>,
    pub active_sessions: usize,
    pub rss_mb: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CapabilitiesReport {
    pub engines: Vec<&'static str>,
    pub audio_formats: Vec<&'static str>,
    pub realtime_formats: Vec<&'static str>,
    pub languages: Vec<&'static str>,
    pub models: Vec<ModelRecord>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub arch: &'static str,
    pub cpu_threads: usize,
    pub cpu_features: Vec<&'static str>,
    pub ort_dylib_available: bool,
    pub ort_dylib_hint: Option<String>,
    pub rss_mb: f64,
    pub models: Vec<ModelRecord>,
}

pub struct HealthService {
    models: Arc<ModelService>,
    active_sessions: Arc<AtomicUsize>,
    ort_dylib_hint: Option<String>,
}

impl HealthService {
    pub fn new(
        models: Arc<ModelService>,
        active_sessions: Arc<AtomicUsize>,
        ort_dylib_hint: Option<String>,
    ) -> Self {
        Self {
            models,
            active_sessions,
            ort_dylib_hint,
        }
    }

    pub fn health(&self) -> HealthReport {
        HealthReport {
            status: "ok",
            version: env!("CARGO_PKG_VERSION"),
            loaded_engines: self.models.loaded_engines(),
            active_sessions: self.active_sessions.load(Ordering::Relaxed),
            rss_mb: read_process_rss_mb(),
        }
    }

    pub fn capabilities(&self) -> CapabilitiesReport {
        CapabilitiesReport {
            engines: vec![
                "parakeet_tdt",
                "whisper",
                "supertonic",
                "kokoro",
                "pocket_tts",
                "piper",
                "silero_vad",
            ],
            audio_formats: vec!["pcm", "wav", "opus"],
            realtime_formats: vec!["pcm16", "opus"],
            languages: vec!["pt-BR", "en-US"],
            models: self.models.list(),
        }
    }

    pub fn models(&self) -> Vec<ModelRecord> {
        self.models.list()
    }

    pub fn doctor(&self) -> DoctorReport {
        let resolved_hint = self.resolve_ort_dylib_hint();
        let ort_available = resolved_hint.is_some();

        DoctorReport {
            arch: std::env::consts::ARCH,
            cpu_threads: std::thread::available_parallelism().map_or(1, usize::from),
            cpu_features: detect_cpu_features(),
            ort_dylib_available: ort_available,
            ort_dylib_hint: resolved_hint.or_else(|| self.ort_dylib_hint.clone()),
            rss_mb: read_process_rss_mb(),
            models: self.models.list(),
        }
    }

    fn resolve_ort_dylib_hint(&self) -> Option<String> {
        if let Some(hint) = &self.ort_dylib_hint
            && std::path::Path::new(hint).exists()
        {
            return Some(hint.clone());
        }
        if let Ok(path) = std::env::var("ORT_DYLIB_PATH")
            && std::path::Path::new(&path).exists()
        {
            return Some(path);
        }
        for candidate in [
            "/usr/lib/libonnxruntime.so",
            "/usr/local/lib/libonnxruntime.so",
            "/usr/lib64/libonnxruntime.so",
        ] {
            if std::path::Path::new(candidate).exists() {
                return Some(candidate.to_string());
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let uv_cache = std::path::PathBuf::from(home).join(".cache/uv/archive-v0");
            if let Some(found) = find_ort_in_dir(&uv_cache, 5) {
                return Some(found.to_string_lossy().into_owned());
            }
        }
        None
    }
}

fn find_ort_in_dir(dir: &std::path::Path, depth: usize) -> Option<std::path::PathBuf> {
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

fn read_process_rss_mb() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/self/statm")
            && let Some(rss_pages) = content.split_whitespace().nth(1)
            && let Ok(pages) = rss_pages.parse::<u64>()
        {
            // Standard 4 KiB page size on Linux x86_64/ARM64.
            return (pages * 4096) as f64 / (1024.0 * 1024.0);
        }
    }
    0.0
}

fn detect_cpu_features() -> Vec<&'static str> {
    let mut features = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("avx512f");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("fma");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("neon");
        }
    }
    features
}
