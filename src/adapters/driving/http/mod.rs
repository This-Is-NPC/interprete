pub mod audio;
pub mod auth;
pub mod error;
pub mod playground;
pub mod realtime;
pub mod system;
pub mod voices;

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::extract::{DefaultBodyLimit, Request};
use axum::http::StatusCode;
use axum::http::header::CONTENT_TYPE;
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

use crate::application::audio_service::AudioService;
use crate::application::health_service::HealthService;
use crate::application::model_service::ModelService;
use crate::application::realtime_service::RealtimeService;
use crate::domain::error::DomainError;

const TRANSCRIPTIONS_BODY_LIMIT: usize = 32 * 1024 * 1024;
const SPEECH_BODY_LIMIT: usize = 10 * 1024 * 1024;
const DEFAULT_BODY_LIMIT: usize = 256 * 1024;

#[derive(Clone)]
pub struct HttpState {
    pub health: Arc<HealthService>,
    pub models: Arc<ModelService>,
    pub audio: Arc<AudioService>,
    pub realtime: Arc<RealtimeService>,
    pub auth_token: Option<String>,
    pub shutdown: CancellationToken,
    pub ws_semaphore: Arc<Semaphore>,
}

pub fn build_router(state: HttpState) -> Router {
    let transcriptions_route = Router::new()
        .route("/v1/audio/transcriptions", post(audio::transcriptions))
        .route_layer(DefaultBodyLimit::max(TRANSCRIPTIONS_BODY_LIMIT))
        .route_layer(RequestBodyLimitLayer::new(TRANSCRIPTIONS_BODY_LIMIT));

    let speech_route = Router::new()
        .route("/v1/audio/speech", post(audio::speech))
        .route_layer(DefaultBodyLimit::max(SPEECH_BODY_LIMIT))
        .route_layer(RequestBodyLimitLayer::new(SPEECH_BODY_LIMIT));

    Router::new()
        .route("/", get(playground::index))
        .route("/health", get(system::health))
        .route("/v1/capabilities", get(system::capabilities))
        .route("/v1/models", get(system::models))
        .route("/v1/models/{id}/pull", post(system::pull_model))
        .route("/v1/voices", get(voices::list))
        .route("/v1/realtime", get(realtime::upgrade))
        .route_layer(DefaultBodyLimit::max(DEFAULT_BODY_LIMIT))
        .route_layer(RequestBodyLimitLayer::new(DEFAULT_BODY_LIMIT))
        .merge(transcriptions_route)
        .merge(speech_route)
        .layer(middleware::from_fn(json_payload_too_large_middleware))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::security_middleware,
        ))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn json_payload_too_large_middleware(request: Request, next: Next) -> Response {
    let response = next.run(request).await;
    if response.status() == StatusCode::PAYLOAD_TOO_LARGE
        && response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_none_or(|ct| !ct.starts_with("application/json"))
    {
        return error::json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            "request body exceeds maximum allowed size",
            true,
        );
    }
    response
}

pub async fn serve_tcp(addr: SocketAddr, state: HttpState) -> Result<(), DomainError> {
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|err| DomainError::Internal(format!("TCP bind {addr} failed: {err}")))?;
    let shutdown_token = state.shutdown.clone();
    let router = build_router(state);
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            tokio::select! {
                () = shutdown_signal() => {
                    shutdown_token.cancel();
                }
                () = shutdown_token.cancelled() => {}
            }
        })
        .await
        .map_err(|err| DomainError::Internal(format!("HTTP server error: {err}")))
}

#[cfg(unix)]
pub async fn serve_unix(socket_path: &Path, state: HttpState) -> Result<(), DomainError> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};

    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|err| DomainError::Internal(format!("create socket dir failed: {err}")))?;
        tokio::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
            .await
            .map_err(|err| {
                DomainError::Internal(format!(
                    "chmod socket dir {} failed: {err}",
                    parent.display()
                ))
            })?;
    }

    match tokio::fs::symlink_metadata(socket_path).await {
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(DomainError::Validation(format!(
                    "refusing to overwrite non-socket path {}",
                    socket_path.display()
                )));
            }
            if tokio::net::UnixStream::connect(socket_path).await.is_ok() {
                return Err(DomainError::Validation(format!(
                    "another instance is already listening on socket {}",
                    socket_path.display()
                )));
            }
            tokio::fs::remove_file(socket_path).await.map_err(|err| {
                DomainError::Internal(format!(
                    "remove stale socket {} failed: {err}",
                    socket_path.display()
                ))
            })?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(DomainError::Internal(format!(
                "inspect socket {} failed: {err}",
                socket_path.display()
            )));
        }
    }

    let listener = UnixListener::bind(socket_path).map_err(|err| {
        DomainError::Internal(format!("Unix bind {} failed: {err}", socket_path.display()))
    })?;
    let perms = std::fs::Permissions::from_mode(0o600);
    std::fs::set_permissions(socket_path, perms)
        .map_err(|err| DomainError::Internal(format!("chmod socket failed: {err}")))?;

    let shutdown_token = state.shutdown.clone();
    let router = build_router(state);
    let result = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            tokio::select! {
                () = shutdown_signal() => {
                    shutdown_token.cancel();
                }
                () = shutdown_token.cancelled() => {}
            }
        })
        .await
        .map_err(|err| DomainError::Internal(format!("Unix HTTP server error: {err}")));
    let _ = tokio::fs::remove_file(socket_path).await;
    result
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Method, header};
    use http_body_util::BodyExt;
    use serde_json::Value;
    use tempfile::TempDir;
    use tower::ServiceExt;

    use super::*;
    use crate::composition::app::AppContainer;
    use crate::composition::config::{AppConfig, StorageConfig};

    fn test_app(auth_token: Option<&str>) -> (AppContainer, TempDir) {
        let dir = TempDir::new().unwrap();
        let mut cfg = AppConfig {
            storage: StorageConfig {
                data_dir: Some(dir.path().to_path_buf()),
            },
            ..AppConfig::default()
        };
        cfg.server.auth_token = auth_token.map(str::to_string);
        (AppContainer::build(cfg), dir)
    }

    async fn json_body(resp: Response) -> Value {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn per_route_body_limits_return_413_json() {
        let (app, _dir) = test_app(None);
        let router = build_router(app.http_state());

        // Speech route allows >2 MiB payloads (up to 10 MiB) — 3 MiB payload must NOT get 413.
        let large_padding = "a".repeat(3 * 1024 * 1024);
        let body_3mb = format!(r#"{{"voice":"M1","input":"{large_padding}"}}"#);
        let speech_3mb_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body_3mb))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(speech_3mb_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // Speech route rejects >10 MiB with 413 JSON envelope.
        let speech_11mb_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(vec![b'x'; 11 * 1024 * 1024]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(speech_11mb_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let speech_413 = json_body(speech_11mb_resp).await;
        assert_eq!(speech_413["error"]["code"], "PAYLOAD_TOO_LARGE");

        // Non-audio routes enforce 256 KiB limit with 413 JSON envelope.
        let oversized_default = vec![b'x'; 300 * 1024];
        let pull_300kb_resp = router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/models/unknown/pull")
                    .header(header::CONTENT_LENGTH, oversized_default.len())
                    .body(Body::from(oversized_default))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pull_300kb_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let pull_413 = json_body(pull_300kb_resp).await;
        assert_eq!(pull_413["error"]["code"], "PAYLOAD_TOO_LARGE");
    }

    #[tokio::test]
    async fn audio_extractors_return_structured_json_errors() {
        let (app, _dir) = test_app(None);
        let router = build_router(app.http_state());

        // Malformed JSON to /v1/audio/speech returns structured 400 JSON error (not plain text).
        let bad_json_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{invalid-json"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_json_resp.status(), StatusCode::BAD_REQUEST);
        let bad_json = json_body(bad_json_resp).await;
        assert_eq!(bad_json["error"]["code"], "VALIDATION_ERROR");

        // Malformed multipart to /v1/audio/transcriptions returns structured 400 JSON error.
        let bad_mp_resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/transcriptions")
                    .header(header::CONTENT_TYPE, "text/plain")
                    .body(Body::from("not multipart"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_mp_resp.status(), StatusCode::BAD_REQUEST);
        let bad_mp = json_body(bad_mp_resp).await;
        assert_eq!(bad_mp["error"]["code"], "VALIDATION_ERROR");

        // Duplicate file/audio parts in multipart are rejected with 400 JSON error.
        let boundary = "----DupBoundary";
        let dup_body = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n1234\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"b.wav\"\r\n\r\n5678\r\n\
             --{boundary}--\r\n"
        );
        let dup_resp = router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/transcriptions")
                    .header(
                        header::CONTENT_TYPE,
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(dup_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dup_resp.status(), StatusCode::BAD_REQUEST);
        let dup_json = json_body(dup_resp).await;
        assert_eq!(dup_json["error"]["code"], "VALIDATION_ERROR");
        assert!(
            dup_json["error"]["message"]
                .as_str()
                .unwrap()
                .contains("duplicate")
        );
    }

    #[tokio::test]
    async fn bearer_auth_accepts_case_insensitive_scheme_and_sets_www_authenticate() {
        let (app, _dir) = test_app(Some("my-secret"));
        let router = build_router(app.http_state());

        let unauth = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            unauth
                .headers()
                .get(header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );

        let ok = router
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header(header::AUTHORIZATION, "bearer my-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serve_unix_hardens_permissions_and_guards_existing_paths() {
        use std::os::unix::fs::PermissionsExt;

        let (app, dir) = test_app(None);
        let sock_dir = dir.path().join("sockdir");
        std::fs::create_dir_all(&sock_dir).unwrap();

        // 1. Refuse to overwrite a regular file.
        let regular_file = sock_dir.join("regular.sock");
        std::fs::write(&regular_file, b"keep me").unwrap();
        let err = serve_unix(&regular_file, app.http_state())
            .await
            .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));
        assert!(regular_file.exists());

        // 2. Refuse to overwrite a symlink.
        let symlink_path = sock_dir.join("link.sock");
        std::os::unix::fs::symlink(&regular_file, &symlink_path).unwrap();
        let err = serve_unix(&symlink_path, app.http_state())
            .await
            .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));

        // 3. Refuse to bind when another listener is actively listening.
        let active_sock = sock_dir.join("active.sock");
        let _active_listener = UnixListener::bind(&active_sock).unwrap();
        let err = serve_unix(&active_sock, app.http_state())
            .await
            .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));

        // 4. Remove stale dead socket, enforce 0o700 on parent dir and 0o600 on socket.
        let stale_sock = sock_dir.join("stale.sock");
        {
            let _dead_listener = UnixListener::bind(&stale_sock).unwrap();
        }
        let state = app.http_state();
        let shutdown = state.shutdown.clone();
        let sock_path_clone = stale_sock.clone();
        let handle = tokio::spawn(async move { serve_unix(&sock_path_clone, state).await });

        // Wait until the server is accepting connections on the bound Unix socket.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            if tokio::net::UnixStream::connect(&stale_sock).await.is_ok() {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for Unix socket server"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let dir_mode = std::fs::metadata(&sock_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        let sock_mode = std::fs::metadata(&stale_sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(sock_mode, 0o600);

        shutdown.cancel();
        handle.await.unwrap().unwrap();
        assert!(!stale_sock.exists());
    }
}
