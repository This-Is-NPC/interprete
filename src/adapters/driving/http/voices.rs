use axum::Json;
use axum::body::Body;
use axum::extract::{FromRequest, Multipart, Path, Query, Request, State};
use axum::http::StatusCode;
use axum::http::header::{CONTENT_TYPE, HeaderValue};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::ApiError;
use crate::domain::audio::AudioFormat;
use crate::domain::error::DomainError;
use crate::domain::voice::{FxProfile, VoiceFilter, VoicePreset, VoicePresetPatch};

#[derive(Serialize)]
pub struct VoicesListResponse {
    pub object: &'static str,
    pub data: Vec<VoicePreset>,
}

#[derive(Debug, Deserialize)]
pub struct PreviewRequest {
    pub voice_id: Option<String>,
    pub preset: Option<VoicePreset>,
    pub text: String,
    #[serde(default)]
    pub response_format: AudioFormat,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub fx: Option<FxProfile>,
}

pub async fn list(
    State(state): State<HttpState>,
    Query(filter): Query<VoiceFilter>,
) -> Result<Json<VoicesListResponse>, ApiError> {
    let data = state.voices.list(&filter).await?;
    Ok(Json(VoicesListResponse {
        object: "list",
        data,
    }))
}

pub async fn get(
    State(state): State<HttpState>,
    Path(id): Path<String>,
) -> Result<Json<VoicePreset>, ApiError> {
    let preset = state.voices.get(&id).await?;
    Ok(Json(preset))
}

pub async fn create(
    State(state): State<HttpState>,
    request: Request,
) -> Result<(StatusCode, Json<VoicePreset>), ApiError> {
    let content_type = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_ascii_lowercase();

    if content_type.starts_with("multipart/form-data") {
        let mut multipart = Multipart::from_request(request, &state)
            .await
            .map_err(|err| DomainError::Validation(format!("invalid multipart body: {err}")))?;
        let mut manifest_json: Option<String> = None;
        let mut ref_audio: Option<Vec<u8>> = None;

        while let Some(field) = multipart
            .next_field()
            .await
            .map_err(|err| DomainError::Validation(format!("multipart read error: {err}")))?
        {
            match field.name().unwrap_or("") {
                "manifest" | "preset" => {
                    manifest_json = Some(field.text().await.map_err(|err| {
                        DomainError::Validation(format!("read manifest field failed: {err}"))
                    })?);
                }
                "reference_audio" | "audio" | "file" => {
                    ref_audio = Some(
                        field
                            .bytes()
                            .await
                            .map_err(|err| {
                                DomainError::Validation(format!("read audio field failed: {err}"))
                            })?
                            .to_vec(),
                    );
                }
                _ => {}
            }
        }

        let raw_manifest = manifest_json.ok_or_else(|| {
            DomainError::Validation("multipart voice upload requires 'manifest' JSON field".into())
        })?;
        let preset: VoicePreset = serde_json::from_str(&raw_manifest).map_err(|err| {
            DomainError::Validation(format!("invalid preset manifest JSON: {err}"))
        })?;
        let created = state.voices.create(preset, ref_audio.as_deref()).await?;
        Ok((StatusCode::CREATED, Json(created)))
    } else {
        let Json(preset) = Json::<VoicePreset>::from_request(request, &state)
            .await
            .map_err(|err| DomainError::Validation(format!("invalid JSON body: {err}")))?;
        let created = state.voices.create(preset, None).await?;
        Ok((StatusCode::CREATED, Json(created)))
    }
}

pub async fn update(
    State(state): State<HttpState>,
    Path(id): Path<String>,
    Json(patch): Json<VoicePresetPatch>,
) -> Result<Json<VoicePreset>, ApiError> {
    let updated = state.voices.update(&id, patch).await?;
    Ok(Json(updated))
}

pub async fn delete(
    State(state): State<HttpState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    state.voices.delete(&id).await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn preview(
    State(state): State<HttpState>,
    Json(req): Json<PreviewRequest>,
) -> Result<Response, ApiError> {
    let preset = match (req.preset, req.voice_id) {
        (Some(inline), _) => inline,
        (None, Some(id)) => state.voices.get(&id).await?,
        (None, None) => {
            return Err(ApiError(DomainError::Validation(
                "preview requires either 'preset' or 'voice_id'".into(),
            )));
        }
    };

    let bytes = state
        .audio
        .synthesize_with_preset(
            &preset,
            &req.text,
            req.response_format,
            req.speed,
            req.language.as_deref(),
            req.fx,
        )
        .await?;

    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static(req.response_format.content_type()),
    );
    Ok(resp.into_response())
}
