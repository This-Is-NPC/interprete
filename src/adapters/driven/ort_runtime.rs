use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::domain::error::DomainError;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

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
        let init_res = ORT_ENV.get_or_init(|| {
            let builder = if let Some(path) = &self.dylib_path {
                ort::init_from(path).map_err(|err| err.to_string())?
            } else {
                ort::init()
            };
            builder
                .with_name("interprete")
                .with_telemetry(false)
                .build()
                .map_err(|err| err.to_string())
        });

        match init_res {
            Ok(env) => Ok(env.clone()),
            Err(msg) => Err(DomainError::RuntimeUnavailable(format!(
                "ONNX Runtime dynamic library unavailable (set ORT_DYLIB_PATH): {msg}"
            ))),
        }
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
