use axum::extract::{Request, State};
use axum::http::header::{AUTHORIZATION, HOST, ORIGIN, UPGRADE};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::{ApiError, json_error};
use crate::domain::error::DomainError;

pub async fn security_middleware(
    State(state): State<HttpState>,
    request: Request,
    next: Next,
) -> Response {
    if let Some(expected) = state.auth_token.as_deref() {
        if !is_valid_bearer(&request, expected) {
            return ApiError(DomainError::Unauthorized(
                "missing or invalid Bearer token".into(),
            ))
            .into_response();
        }
        return next.run(request).await;
    }

    if let Some(rejection) = validate_loopback_host_and_origin(&request) {
        return rejection;
    }

    next.run(request).await
}

fn is_valid_bearer(request: &Request, expected: &str) -> bool {
    let Some(token) = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(extract_bearer_token)
    else {
        return false;
    };

    constant_time_token_eq(token, expected)
}

fn extract_bearer_token(header: &str) -> Option<&str> {
    let (scheme, rest) = header.split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") && !rest.is_empty() {
        Some(rest)
    } else {
        None
    }
}

fn constant_time_token_eq(candidate: &str, expected: &str) -> bool {
    let candidate_digest = Sha256::digest(candidate.as_bytes());
    let expected_digest = Sha256::digest(expected.as_bytes());
    bool::from(
        candidate_digest
            .as_slice()
            .ct_eq(expected_digest.as_slice()),
    )
}

fn validate_loopback_host_and_origin(request: &Request) -> Option<Response> {
    let headers = request.headers();

    let mut host_iter = headers.get_all(HOST).iter();
    let host_header = if let Some(first) = host_iter.next() {
        if host_iter.next().is_some() {
            return Some(json_error(
                StatusCode::FORBIDDEN,
                "FORBIDDEN",
                "multiple Host headers are not allowed",
                false,
            ));
        }
        let Ok(host_val) = first.to_str() else {
            return Some(json_error(
                StatusCode::FORBIDDEN,
                "FORBIDDEN",
                "invalid Host header",
                false,
            ));
        };
        let Some(host_only) = extract_host_only(host_val) else {
            return Some(json_error(
                StatusCode::FORBIDDEN,
                "FORBIDDEN",
                "malformed Host header",
                false,
            ));
        };
        if !is_loopback_host(host_only) {
            return Some(json_error(
                StatusCode::FORBIDDEN,
                "FORBIDDEN",
                "Host header must target a loopback address",
                false,
            ));
        }
        Some(host_val)
    } else {
        None
    };

    let requires_origin_check = matches!(
        *request.method(),
        Method::POST | Method::PUT | Method::DELETE | Method::PATCH
    ) || request.uri().path() == "/v1/realtime"
        || headers.contains_key(UPGRADE);

    if requires_origin_check {
        let mut origin_iter = headers.get_all(ORIGIN).iter();
        if let Some(first_origin) = origin_iter.next() {
            if origin_iter.next().is_some() {
                return Some(json_error(
                    StatusCode::FORBIDDEN,
                    "FORBIDDEN",
                    "multiple Origin headers are not allowed",
                    false,
                ));
            }
            let Ok(origin_str) = first_origin.to_str() else {
                return Some(json_error(
                    StatusCode::FORBIDDEN,
                    "FORBIDDEN",
                    "invalid Origin header",
                    false,
                ));
            };
            let Some(origin_authority) = parse_origin_authority(origin_str) else {
                return Some(json_error(
                    StatusCode::FORBIDDEN,
                    "FORBIDDEN",
                    "Origin header is not allowed",
                    false,
                ));
            };
            let Some(origin_host) = extract_host_only(origin_authority) else {
                return Some(json_error(
                    StatusCode::FORBIDDEN,
                    "FORBIDDEN",
                    "Origin header is not allowed",
                    false,
                ));
            };
            let matches_host =
                host_header.is_some_and(|h| origin_authority.eq_ignore_ascii_case(h));
            if !matches_host && !is_loopback_host(origin_host) {
                return Some(json_error(
                    StatusCode::FORBIDDEN,
                    "FORBIDDEN",
                    "cross-origin request rejected",
                    false,
                ));
            }
        }
    }

    None
}

fn parse_origin_authority(origin: &str) -> Option<&str> {
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))?;
    if rest.is_empty()
        || rest.contains('/')
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('@')
    {
        return None;
    }
    extract_host_only(rest)?;
    Some(rest)
}

fn extract_host_only(authority: &str) -> Option<&str> {
    if authority.is_empty() || authority.bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    if authority.starts_with('[') {
        let close = authority.find(']')?;
        let host = &authority[..=close];
        let rest = &authority[close + 1..];
        if rest.is_empty() {
            return Some(host);
        }
        let port = rest.strip_prefix(':')?;
        if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
            return Some(host);
        }
        return None;
    }
    if authority == "::1" {
        return Some("::1");
    }
    if let Some((host, port)) = authority.rsplit_once(':') {
        if host.is_empty()
            || host.contains(':')
            || port.is_empty()
            || !port.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        return Some(host);
    }
    Some(authority)
}

fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host == "127.0.0.1"
        || host == "[::1]"
        || host == "::1"
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::header;

    use super::*;

    #[test]
    fn bearer_extraction_is_ascii_case_insensitive() {
        assert_eq!(extract_bearer_token("Bearer abc"), Some("abc"));
        assert_eq!(extract_bearer_token("bearer abc"), Some("abc"));
        assert_eq!(extract_bearer_token("BEARER abc"), Some("abc"));
        assert_eq!(extract_bearer_token("BeArEr abc"), Some("abc"));
        assert_eq!(extract_bearer_token("Basic abc"), None);
        assert_eq!(extract_bearer_token("Bearer "), None);
        assert_eq!(extract_bearer_token("Bearer"), None);
    }

    #[test]
    fn sha256_constant_time_token_comparison() {
        assert!(constant_time_token_eq("secret-token", "secret-token"));
        assert!(!constant_time_token_eq("secret-token", "secret-toke"));
        assert!(!constant_time_token_eq("short", "much-longer-token"));
    }

    #[test]
    fn host_guard_allows_loopback_and_rejects_rebinding() {
        for valid in [
            "localhost",
            "localhost:7740",
            "LOCALHOST:7740",
            "127.0.0.1",
            "127.0.0.1:7740",
            "[::1]",
            "[::1]:7740",
            "::1",
        ] {
            let req = Request::builder()
                .uri("/health")
                .header(header::HOST, valid)
                .body(Body::empty())
                .unwrap();
            assert!(
                validate_loopback_host_and_origin(&req).is_none(),
                "expected {valid} to be accepted"
            );
        }

        for invalid in [
            "evil.com",
            "evil.com:7740",
            "localhost.evil.com:7740",
            "127.0.0.2:7740",
            "127.0.0.1:abc",
        ] {
            let req = Request::builder()
                .uri("/health")
                .header(header::HOST, invalid)
                .body(Body::empty())
                .unwrap();
            let resp = validate_loopback_host_and_origin(&req).expect("expected 403");
            assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        }
    }

    #[test]
    fn origin_guard_rejects_cross_origin_ws_and_post_and_allows_loopback() {
        let bad_post = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::HOST, "127.0.0.1:7740")
            .header(header::ORIGIN, "https://evil.example")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            validate_loopback_host_and_origin(&bad_post)
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );

        let bad_ws = Request::builder()
            .method(Method::GET)
            .uri("/v1/realtime")
            .header(header::HOST, "127.0.0.1:7740")
            .header(header::ORIGIN, "https://evil.example")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            validate_loopback_host_and_origin(&bad_ws).unwrap().status(),
            StatusCode::FORBIDDEN
        );

        let null_origin = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::HOST, "localhost:7740")
            .header(header::ORIGIN, "null")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            validate_loopback_host_and_origin(&null_origin)
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );

        let spoofed_origin = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::HOST, "localhost:7740")
            .header(header::ORIGIN, "http://localhost@evil.example")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            validate_loopback_host_and_origin(&spoofed_origin)
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );

        let ok_loopback = Request::builder()
            .method(Method::POST)
            .uri("/v1/audio/speech")
            .header(header::HOST, "127.0.0.1:7740")
            .header(header::ORIGIN, "http://localhost:3000")
            .body(Body::empty())
            .unwrap();
        assert!(validate_loopback_host_and_origin(&ok_loopback).is_none());

        let ok_ipv6 = Request::builder()
            .method(Method::GET)
            .uri("/v1/realtime")
            .header(header::HOST, "[::1]:7740")
            .header(header::ORIGIN, "http://[::1]:7740")
            .body(Body::empty())
            .unwrap();
        assert!(validate_loopback_host_and_origin(&ok_ipv6).is_none());
    }
}
