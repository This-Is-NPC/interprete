use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use futures_util::{SinkExt, StreamExt};
use tokio::sync::mpsc;

use crate::adapters::driving::http::HttpState;
use crate::application::realtime_service::OutboundFrame;
use crate::domain::realtime::{ClientEvent, ServerEvent};

pub async fn upgrade(ws: WebSocketUpgrade, State(state): State<HttpState>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: HttpState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<OutboundFrame>(64);

    let writer = tokio::spawn(async move {
        while let Some(frame) = out_rx.recv().await {
            let msg = match frame {
                OutboundFrame::Json(ev) => match serde_json::to_string(&ev) {
                    Ok(json) => Message::Text(json.into()),
                    Err(_) => continue,
                },
                OutboundFrame::Binary(bytes) => Message::Binary(bytes.into()),
            };
            if ws_tx.send(msg).await.is_err() {
                break;
            }
        }
    });

    let mut session = state.realtime.open_session(out_tx.clone());

    while let Some(Ok(msg)) = ws_rx.next().await {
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
}
