use axum::Json;
use axum::http::StatusCode;
use axum::http::header::{HeaderValue, WWW_AUTHENTICATE};
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::domain::error::DomainError;

#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorDetail,
}

#[derive(Debug, Serialize)]
struct ErrorDetail {
    code: String,
    message: String,
    recoverable: bool,
}

pub struct ApiError(pub DomainError);

impl From<DomainError> for ApiError {
    fn from(value: DomainError) -> Self {
        Self(value)
    }
}

pub const fn status_code_for_error(err: &DomainError) -> StatusCode {
    match err {
        DomainError::Validation(_) => StatusCode::BAD_REQUEST,
        DomainError::Unauthorized(_) => StatusCode::UNAUTHORIZED,
        DomainError::NotFound(_) => StatusCode::NOT_FOUND,
        DomainError::CapacityExhausted(_) => StatusCode::TOO_MANY_REQUESTS,
        DomainError::ModelNotInstalled(_) | DomainError::RuntimeUnavailable(_) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        DomainError::Integrity(_) | DomainError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

pub fn json_error(
    status: StatusCode,
    code: &str,
    message: impl Into<String>,
    recoverable: bool,
) -> Response {
    let body = ErrorEnvelope {
        error: ErrorDetail {
            code: code.to_string(),
            message: message.into(),
            recoverable,
        },
    };
    (status, Json(body)).into_response()
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = status_code_for_error(&self.0);
        let message = match &self.0 {
            DomainError::Internal(msg) => {
                tracing::error!(
                    target: "interprete::http",
                    error = %msg,
                    "internal server error"
                );
                "internal server error".to_string()
            }
            other => other.to_string(),
        };

        let mut resp = json_error(status, self.0.code(), message, self.0.recoverable());
        if matches!(self.0, DomainError::Unauthorized(_)) {
            resp.headers_mut()
                .insert(WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        resp
    }
}

#[cfg(test)]
mod tests {
    use http_body_util::BodyExt;
    use serde_json::Value;

    use super::*;

    #[tokio::test]
    async fn unauthorized_includes_www_authenticate_bearer() {
        let resp = ApiError(DomainError::Unauthorized("bad token".into())).into_response();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            resp.headers()
                .get(WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );
    }

    #[tokio::test]
    async fn internal_error_redacts_server_details() {
        let resp = ApiError(DomainError::Internal(
            "failed reading /home/alice/secret/model.onnx".into(),
        ))
        .into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["code"], "INTERNAL_ERROR");
        assert_eq!(json["error"]["message"], "internal server error");
        assert_eq!(json["error"]["recoverable"], false);
    }
}
