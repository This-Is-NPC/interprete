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
        let ort_available = self
            .ort_dylib_hint
            .as_deref()
            .is_some_and(|p| std::path::Path::new(p).exists())
            || std::env::var("ORT_DYLIB_PATH").is_ok_and(|p| std::path::Path::new(&p).exists())
            || [
                "/usr/lib/libonnxruntime.so",
                "/usr/local/lib/libonnxruntime.so",
                "/usr/lib64/libonnxruntime.so",
            ]
            .iter()
            .any(|p| std::path::Path::new(p).exists());

        DoctorReport {
            arch: std::env::consts::ARCH,
            cpu_threads: std::thread::available_parallelism().map_or(1, usize::from),
            cpu_features: detect_cpu_features(),
            ort_dylib_available: ort_available,
            ort_dylib_hint: self.ort_dylib_hint.clone(),
            rss_mb: read_process_rss_mb(),
            models: self.models.list(),
        }
    }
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
