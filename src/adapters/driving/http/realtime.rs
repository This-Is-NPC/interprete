use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::{IntoResponse, Response};
use futures_util::{SinkExt, StreamExt};
use tokio::sync::{OwnedSemaphorePermit, mpsc};

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::ApiError;
use crate::application::realtime_service::OutboundFrame;
use crate::domain::error::DomainError;
use crate::domain::realtime::{ClientEvent, ServerEvent};

const MAX_WS_MESSAGE_BYTES: usize = 512 * 1024;
const MAX_WS_FRAME_BYTES: usize = 256 * 1024;
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

pub async fn upgrade(ws: WebSocketUpgrade, State(state): State<HttpState>) -> Response {
    let Ok(permit) = Arc::clone(&state.ws_semaphore).try_acquire_owned() else {
        return ApiError(DomainError::CapacityExhausted(
            "WebSocket connection limit reached".into(),
        ))
        .into_response();
    };

    ws.max_message_size(MAX_WS_MESSAGE_BYTES)
        .max_frame_size(MAX_WS_FRAME_BYTES)
        .on_upgrade(move |socket| handle_socket(socket, state, permit))
}

async fn handle_socket(socket: WebSocket, state: HttpState, permit: OwnedSemaphorePermit) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<OutboundFrame>(64);

    let writer = tokio::spawn(async move {
        while let Some(frame) = out_rx.recv().await {
            let (msg, is_close) = match frame {
                OutboundFrame::Json(ev) => match serde_json::to_string(&ev) {
                    Ok(json) => (Message::Text(json.into()), false),
                    Err(_) => continue,
                },
                OutboundFrame::Binary(bytes) => (Message::Binary(bytes.into()), false),
                OutboundFrame::Close => (Message::Close(None), true),
            };
            match tokio::time::timeout(WS_WRITE_TIMEOUT, ws_tx.send(msg)).await {
                Ok(Ok(())) => {
                    if is_close {
                        break;
                    }
                }
                Ok(Err(_)) | Err(_) => break,
            }
        }
    });

    let mut session = state.realtime.open_session(out_tx.clone());

    loop {
        let next_msg = tokio::select! {
            biased;
            () = state.shutdown.cancelled() => {
                let _ = out_tx.try_send(OutboundFrame::Close);
                break;
            }
            msg = ws_rx.next() => msg,
        };

        let Some(Ok(msg)) = next_msg else {
            break;
        };

        match msg {
            Message::Text(text) => match serde_json::from_str::<ClientEvent>(&text) {
                Ok(event) => session.handle_event(event).await,
                Err(err) => {
                    let _ = out_tx
                        .send(OutboundFrame::Json(ServerEvent::Error {
                            code: "VALIDATION_ERROR".into(),
                            message: format!("invalid client event JSON: {err}"),
                            recoverable: true,
                        }))
                        .await;
                }
            },
            Message::Binary(bytes) => {
                session.handle_audio_frame(&bytes).await;
            }
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => {}
        }
    }

    drop(session);
    drop(out_tx);
    let _ = writer.await;
    drop(permit);
}
