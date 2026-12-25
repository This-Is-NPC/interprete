use axum::Json;
use axum::extract::{Query, State};
use serde::Serialize;

use crate::adapters::driving::http::HttpState;
use crate::domain::voice::{BaseVoiceInfo, VoiceFilter};

#[derive(Serialize)]
pub struct VoicesListResponse {
    pub object: &'static str,
    pub data: Vec<BaseVoiceInfo>,
}

/// Read-only list of built-in base voices exposed by installed/supported TTS models.
pub async fn list(
    State(state): State<HttpState>,
    Query(filter): Query<VoiceFilter>,
) -> Json<VoicesListResponse> {
    let data = state.audio.list_base_voices(&filter);
    Json(VoicesListResponse {
        object: "list",
        data,
    })
}
