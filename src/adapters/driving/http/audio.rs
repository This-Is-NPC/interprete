use axum::Json;
use axum::body::Body;
use axum::extract::{Multipart, State};
use axum::http::header::{CONTENT_TYPE, HeaderValue};
use axum::response::Response;
use bytes::Bytes;
use serde::Deserialize;
use tokio_stream::iter;

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::ApiError;
use crate::application::audio_service::SpeechRequest;
use crate::application::ports::TranscriptResult;
use crate::domain::audio::AudioFormat;
use crate::domain::error::DomainError;
use crate::domain::voice::FxProfile;

#[derive(Debug, Deserialize)]
pub struct SpeechJsonRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub voice: String,
    pub input: String,
    #[serde(default)]
    pub response_format: AudioFormat,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub fx: Option<FxProfile>,
}

pub async fn transcriptions(
    State(state): State<HttpState>,
    mut multipart: Multipart,
) -> Result<Json<TranscriptResult>, ApiError> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut format_hint: Option<String> = None;
    let mut model: Option<String> = None;
    let mut language: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| DomainError::Validation(format!("multipart error: {err}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" | "audio" => {
                if format_hint.is_none()
                    && let Some(fname) = field.file_name()
                    && let Some(ext) = std::path::Path::new(fname)
                        .extension()
                        .and_then(|e| e.to_str())
                {
                    format_hint = Some(ext.to_string());
                }
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|err| DomainError::Validation(format!("read audio field: {err}")))?;
                audio_bytes = Some(bytes.to_vec());
            }
            "model" => {
                model = Some(
                    field
                        .text()
                        .await
                        .map_err(|err| DomainError::Validation(format!("read model: {err}")))?,
                );
            }
            "language" => {
                language = Some(
                    field
                        .text()
                        .await
                        .map_err(|err| DomainError::Validation(format!("read language: {err}")))?,
                );
            }
            "format" => {
                format_hint = Some(
                    field
                        .text()
                        .await
                        .map_err(|err| DomainError::Validation(format!("read format: {err}")))?,
                );
            }
            _ => {}
        }
    }

    let bytes = audio_bytes.ok_or_else(|| {
        DomainError::Validation("multipart upload requires a 'file' audio field".into())
    })?;
    let format = match format_hint.as_deref() {
        Some(raw) => AudioFormat::parse_loose(raw)?,
        None => AudioFormat::Wav,
    };

    let result = state
        .audio
        .transcribe_bytes(&bytes, format, model.as_deref(), language.as_deref())
        .await?;
    Ok(Json(result))
}

pub async fn speech(
    State(state): State<HttpState>,
    Json(req): Json<SpeechJsonRequest>,
) -> Result<Response, ApiError> {
    let _ = req.model;
    let format = req.response_format;
    let bytes = state
        .audio
        .synthesize_speech(SpeechRequest {
            voice_id: req.voice,
            input: req.input,
            response_format: format,
            speed: req.speed,
            language: req.language,
            fx: req.fx,
        })
        .await?;

    // Stream response in 16 KiB chunks so consumers can begin playback immediately.
    let chunks: Vec<Result<Bytes, std::io::Error>> = bytes
        .chunks(16 * 1024)
        .map(|c| Ok(Bytes::copy_from_slice(c)))
        .collect();
    let body = Body::from_stream(iter(chunks));

    let mut resp = Response::new(body);
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static(format.content_type()),
    );
    Ok(resp)
}
