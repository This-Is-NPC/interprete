use axum::Json;
use axum::extract::State;
use serde::Serialize;

use crate::adapters::driving::http::HttpState;
use crate::application::health_service::{CapabilitiesReport, HealthReport};
use crate::domain::model::ModelRecord;

#[derive(Serialize)]
pub struct ModelsListResponse {
    pub object: &'static str,
    pub data: Vec<ModelRecord>,
}

pub async fn health(State(state): State<HttpState>) -> Json<HealthReport> {
    Json(state.health.health())
}

pub async fn capabilities(State(state): State<HttpState>) -> Json<CapabilitiesReport> {
    Json(state.health.capabilities())
}

pub async fn models(State(state): State<HttpState>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: state.health.models(),
    })
}
