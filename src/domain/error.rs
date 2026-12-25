use thiserror::Error;

#[derive(Debug, Error)]
pub enum DomainError {
    #[error("validation error: {0}")]
    Validation(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("factory preset is immutable: {0}")]
    FactoryPresetImmutable(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("capacity exhausted: {0}")]
    CapacityExhausted(String),

    #[error("model not installed: {0}")]
    ModelNotInstalled(String),

    #[error("runtime unavailable: {0}")]
    RuntimeUnavailable(String),

    #[error("integrity error: {0}")]
    Integrity(String),

    #[error("unauthorized: {0}")]
    Unauthorized(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl DomainError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Validation(_) => "VALIDATION_ERROR",
            Self::NotFound(_) => "NOT_FOUND",
            Self::FactoryPresetImmutable(_) => "FACTORY_PRESET_IMMUTABLE",
            Self::Conflict(_) => "CONFLICT",
            Self::CapacityExhausted(_) => "CAPACITY_EXHAUSTED",
            Self::ModelNotInstalled(_) => "MODEL_NOT_INSTALLED",
            Self::RuntimeUnavailable(_) => "RUNTIME_UNAVAILABLE",
            Self::Integrity(_) => "INTEGRITY_ERROR",
            Self::Unauthorized(_) => "UNAUTHORIZED",
            Self::Internal(_) => "INTERNAL_ERROR",
        }
    }

    pub fn http_status(&self) -> u16 {
        match self {
            Self::Validation(_) => 400,
            Self::Unauthorized(_) => 401,
            Self::FactoryPresetImmutable(_) => 403,
            Self::NotFound(_) => 404,
            Self::Conflict(_) => 409,
            Self::CapacityExhausted(_) => 429,
            Self::ModelNotInstalled(_) | Self::RuntimeUnavailable(_) => 503,
            Self::Integrity(_) | Self::Internal(_) => 500,
        }
    }

    pub fn recoverable(&self) -> bool {
        !matches!(self, Self::Unauthorized(_) | Self::Internal(_))
    }
}
