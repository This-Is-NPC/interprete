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
use axum::middleware;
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
    Router::new()
        .route("/", get(playground::index))
        .route("/health", get(system::health))
        .route("/v1/capabilities", get(system::capabilities))
        .route("/v1/models", get(system::models))
        .route("/v1/models/{id}/pull", post(system::pull_model))
        .route("/v1/voices", get(voices::list))
        .route("/v1/audio/transcriptions", post(audio::transcriptions))
        .route("/v1/audio/speech", post(audio::speech))
        .route("/v1/realtime", get(realtime::upgrade))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::bearer_auth,
        ))
        .layer(RequestBodyLimitLayer::new(32 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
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
    use std::os::unix::fs::PermissionsExt;

    if let Some(parent) = socket_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|err| DomainError::Internal(format!("create socket dir failed: {err}")))?;
    }
    if socket_path.exists() {
        let _ = tokio::fs::remove_file(socket_path).await;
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
