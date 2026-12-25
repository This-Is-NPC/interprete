use axum::Json;
use axum::extract::{Path, State};
use serde::Serialize;

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::ApiError;
use crate::application::health_service::{CapabilitiesReport, HealthReport};
use crate::domain::model::ModelRecord;

#[derive(Serialize)]
pub struct ModelsListResponse {
    pub object: &'static str,
    pub data: Vec<ModelRecord>,
}

#[derive(Serialize)]
pub struct ModelPullResponse {
    pub id: String,
    pub installed: bool,
    pub path: String,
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

pub async fn pull_model(
    State(state): State<HttpState>,
    Path(id): Path<String>,
) -> Result<Json<ModelPullResponse>, ApiError> {
    let dir = state.models.pull(&id).await?;
    Ok(Json(ModelPullResponse {
        id,
        installed: true,
        path: dir.to_string_lossy().into_owned(),
    }))
}
