use axum::Json;
use axum::body::Body;
use axum::extract::multipart::{MultipartError, MultipartRejection};
use axum::extract::rejection::JsonRejection;
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE, HeaderValue};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;

use crate::adapters::driving::http::HttpState;
use crate::adapters::driving::http::error::{ApiError, json_error};
use crate::application::audio_service::SpeechRequest;
use crate::domain::audio::AudioFormat;
use crate::domain::error::DomainError;
use crate::domain::voice::{FxProfile, VoiceInput};

#[derive(Debug, Deserialize)]
pub struct SpeechJsonRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub voice: VoiceInput,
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

pub const fn audio_format_content_type(format: AudioFormat) -> &'static str {
    match format {
        AudioFormat::Pcm => "audio/pcm",
        AudioFormat::Wav => "audio/wav",
        AudioFormat::Opus => "audio/ogg; codecs=opus",
    }
}

fn map_multipart_rejection(rejection: &MultipartRejection) -> Response {
    if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            rejection.body_text(),
            true,
        );
    }
    ApiError(DomainError::Validation(format!(
        "invalid multipart request: {}",
        rejection.body_text()
    )))
    .into_response()
}

fn map_multipart_error(context: &str, err: &MultipartError) -> Response {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            format!("{context}: {}", err.body_text()),
            true,
        );
    }
    ApiError(DomainError::Validation(format!(
        "{context}: {}",
        err.body_text()
    )))
    .into_response()
}

fn map_json_rejection(rejection: &JsonRejection) -> Response {
    if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            rejection.body_text(),
            true,
        );
    }
    ApiError(DomainError::Validation(format!(
        "invalid JSON payload: {}",
        rejection.body_text()
    )))
    .into_response()
}

fn parse_content_type_format(content_type: &str) -> Option<AudioFormat> {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or(content_type)
        .trim();
    if base.is_empty() {
        return None;
    }
    AudioFormat::parse_loose(base).ok()
}

struct ParsedTranscriptionUpload {
    audio_bytes: Vec<u8>,
    format: AudioFormat,
    model: Option<String>,
    language: Option<String>,
}

fn detect_part_format(
    file_name: Option<&str>,
    content_type: Option<&str>,
) -> (Option<AudioFormat>, Option<String>) {
    let ext = file_name
        .and_then(|fname| std::path::Path::new(fname).extension())
        .and_then(|e| e.to_str())
        .map(str::to_string);

    if let Some(ext_str) = ext.as_deref()
        && let Ok(fmt) = AudioFormat::parse_loose(ext_str)
    {
        return (Some(fmt), None);
    }
    if let Some(ct) = content_type
        && let Some(fmt) = parse_content_type_format(ct)
    {
        return (Some(fmt), None);
    }
    (None, ext)
}

fn resolve_upload_format(
    explicit_format: Option<&str>,
    detected_format: Option<AudioFormat>,
    unrecognized_ext: Option<&str>,
) -> Result<AudioFormat, DomainError> {
    if let Some(raw) = explicit_format {
        AudioFormat::parse_loose(raw)
    } else if let Some(fmt) = detected_format {
        Ok(fmt)
    } else if let Some(ext) = unrecognized_ext {
        AudioFormat::parse_loose(ext)
    } else {
        Ok(AudioFormat::Wav)
    }
}

async fn read_non_empty_field(
    field: axum::extract::multipart::Field<'_>,
    context: &str,
) -> Result<Option<String>, Response> {
    let text = field
        .text()
        .await
        .map_err(|err| map_multipart_error(context, &err))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

async fn parse_transcription_multipart(
    mut multipart: Multipart,
) -> Result<ParsedTranscriptionUpload, Response> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut explicit_format: Option<String> = None;
    let mut detected_format: Option<AudioFormat> = None;
    let mut unrecognized_ext: Option<String> = None;
    let mut model: Option<String> = None;
    let mut language: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| map_multipart_error("multipart error", &err))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" | "audio" => {
                if audio_bytes.is_some() {
                    return Err(ApiError(DomainError::Validation(
                        "duplicate audio file part in multipart upload".into(),
                    ))
                    .into_response());
                }
                let (detected, unknown_ext) =
                    detect_part_format(field.file_name(), field.content_type());
                detected_format = detected;
                unrecognized_ext = unknown_ext;

                let bytes = field
                    .bytes()
                    .await
                    .map_err(|err| map_multipart_error("read audio field", &err))?;
                audio_bytes = Some(bytes.to_vec());
            }
            "model" => {
                if let Some(val) = read_non_empty_field(field, "read model").await? {
                    model = Some(val);
                }
            }
            "language" => {
                if let Some(val) = read_non_empty_field(field, "read language").await? {
                    language = Some(val);
                }
            }
            "format" => {
                if let Some(val) = read_non_empty_field(field, "read format").await? {
                    explicit_format = Some(val);
                }
            }
            _ => {}
        }
    }

    let bytes = audio_bytes.ok_or_else(|| {
        ApiError(DomainError::Validation(
            "multipart upload requires a 'file' audio field".into(),
        ))
        .into_response()
    })?;

    let format = resolve_upload_format(
        explicit_format.as_deref(),
        detected_format,
        unrecognized_ext.as_deref(),
    )
    .map_err(|err| ApiError(err).into_response())?;

    Ok(ParsedTranscriptionUpload {
        audio_bytes: bytes,
        format,
        model,
        language,
    })
}

pub async fn transcriptions(
    State(state): State<HttpState>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart {
        Ok(m) => m,
        Err(rejection) => return map_multipart_rejection(&rejection),
    };

    let upload = match parse_transcription_multipart(multipart).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };

    match state
        .audio
        .transcribe_bytes(
            &upload.audio_bytes,
            upload.format,
            upload.model.as_deref(),
            upload.language.as_deref(),
        )
        .await
    {
        Ok(result) => Json(result).into_response(),
        Err(err) => ApiError(err).into_response(),
    }
}

pub async fn speech(
    State(state): State<HttpState>,
    req: Result<Json<SpeechJsonRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req {
        Ok(r) => r,
        Err(rejection) => return map_json_rejection(&rejection),
    };

    let _ = req.model;
    let format = req.response_format;
    let bytes = match state
        .audio
        .synthesize_speech(SpeechRequest {
            voice: req.voice.into_spec(),
            input: req.input,
            response_format: format,
            speed: req.speed,
            language: req.language,
            fx: req.fx,
        })
        .await
    {
        Ok(b) => b,
        Err(err) => return ApiError(err).into_response(),
    };

    let len = bytes.len();
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static(audio_format_content_type(format)),
    );
    resp.headers_mut()
        .insert(CONTENT_LENGTH, HeaderValue::from(len));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_format_content_types_match_wire_spec() {
        assert_eq!(audio_format_content_type(AudioFormat::Pcm), "audio/pcm");
        assert_eq!(audio_format_content_type(AudioFormat::Wav), "audio/wav");
        assert_eq!(
            audio_format_content_type(AudioFormat::Opus),
            "audio/ogg; codecs=opus"
        );
    }

    #[test]
    fn content_type_fallback_strips_mime_parameters() {
        assert_eq!(
            parse_content_type_format("audio/ogg; codecs=opus"),
            Some(AudioFormat::Opus)
        );
        assert_eq!(
            parse_content_type_format("audio/pcm"),
            Some(AudioFormat::Pcm)
        );
        assert_eq!(
            parse_content_type_format("audio/wav"),
            Some(AudioFormat::Wav)
        );
        assert_eq!(parse_content_type_format("application/octet-stream"), None);
    }
}
