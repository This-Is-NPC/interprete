use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Serialize;

use crate::application::model_service::ModelService;
use crate::application::ports::SystemDiagnostics;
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
    pub engines: Vec<String>,
    pub audio_formats: Vec<&'static str>,
    pub realtime_formats: Vec<&'static str>,
    pub languages: Vec<String>,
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
    diagnostics: Arc<dyn SystemDiagnostics>,
}

impl HealthService {
    pub fn new(
        models: Arc<ModelService>,
        active_sessions: Arc<AtomicUsize>,
        diagnostics: Arc<dyn SystemDiagnostics>,
    ) -> Self {
        Self {
            models,
            active_sessions,
            diagnostics,
        }
    }

    pub fn health(&self) -> HealthReport {
        let snapshot = self.diagnostics.probe();
        HealthReport {
            status: "ok",
            version: env!("CARGO_PKG_VERSION"),
            loaded_engines: self.models.loaded_engines(),
            active_sessions: self.active_sessions.load(Ordering::Relaxed),
            rss_mb: snapshot.memory_rss_mb as f64,
        }
    }

    pub fn capabilities(&self) -> CapabilitiesReport {
        CapabilitiesReport {
            engines: self.models.registered_engine_names(),
            audio_formats: vec!["pcm", "wav", "opus"],
            realtime_formats: vec!["pcm16", "opus"],
            languages: self.models.supported_languages(),
            models: self.models.list(),
        }
    }

    pub fn models(&self) -> Vec<ModelRecord> {
        self.models.list()
    }

    pub fn doctor(&self) -> DoctorReport {
        let snapshot = self.diagnostics.probe();
        DoctorReport {
            arch: std::env::consts::ARCH,
            cpu_threads: std::thread::available_parallelism().map_or(1, usize::from),
            cpu_features: detect_cpu_features(),
            ort_dylib_available: snapshot.ort_dylib_path.is_some(),
            ort_dylib_hint: snapshot.ort_dylib_path,
            rss_mb: snapshot.memory_rss_mb as f64,
            models: self.models.list(),
        }
    }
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
