use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use subtle::ConstantTimeEq;

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::ApiError;
use crate::domain::error::DomainError;

pub async fn bearer_auth(State(state): State<HttpState>, request: Request, next: Next) -> Response {
    let Some(expected) = state.auth_token.as_deref() else {
        return next.run(request).await;
    };

    let provided = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    let authorized = provided.is_some_and(|token| {
        token.len() == expected.len() && bool::from(token.as_bytes().ct_eq(expected.as_bytes()))
    });

    if !authorized {
        return ApiError(DomainError::Unauthorized(
            "missing or invalid Bearer token".into(),
        ))
        .into_response();
    }

    next.run(request).await
}
