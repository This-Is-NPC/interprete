mod common;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use interprete::adapters::driven::opus_codec::LibOpusCodec;
use interprete::adapters::driving::http::build_router;
use interprete::application::ports::AudioCodec;
use interprete::domain::audio::{OPUS_SAMPLE_RATE, encode_wav_pcm16};
use serde_json::{Value, json};
use tower::ServiceExt;

async fn body_bytes(body: Body) -> Vec<u8> {
    body.collect().await.unwrap().to_bytes().to_vec()
}

#[tokio::test]
async fn health_capabilities_and_bearer_auth() {
    let (app, _dir) = common::build_test_app(Some("top-secret-token"), 0);
    let router = build_router(app.http_state());

    // Without token -> 401
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // With valid Bearer token -> 200
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header(header::AUTHORIZATION, "Bearer top-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health: Value = serde_json::from_slice(&body_bytes(resp.into_body()).await).unwrap();
    assert_eq!(health["status"], "ok");

    let cap_resp = router
        .oneshot(
            Request::builder()
                .uri("/v1/capabilities")
                .header(header::AUTHORIZATION, "Bearer top-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cap_resp.status(), StatusCode::OK);
    let cap: Value = serde_json::from_slice(&body_bytes(cap_resp.into_body()).await).unwrap();
    assert_eq!(cap["realtime_formats"], json!(["pcm16", "opus"]));
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn voice_preset_crud_immutability_and_preview() {
    let (app, _dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    // List factory voices filtered by pt-BR
    let list_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/voices?language=pt-BR")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_json: Value =
        serde_json::from_slice(&body_bytes(list_resp.into_body()).await).unwrap();
    assert!(list_json["data"].as_array().unwrap().len() >= 3);

    // Attempt to delete factory preset -> 403
    let del_factory = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/voices/tactical_mentor_br")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_factory.status(), StatusCode::FORBIDDEN);

    // Create custom Kokoro blended preset
    let payload = json!({
        "id": "custom_scout_br",
        "name": "Batedor BR",
        "description": "Custom blended voice",
        "language": "pt-BR",
        "tags": ["scout", "pt-br"],
        "engine": "kokoro",
        "blend": {
            "method": "slerp",
            "components": [
                { "voice": "pm_alex", "weight": 0.6 },
                { "voice": "pf_dora", "weight": 0.4 }
            ]
        },
        "prosody": { "speed": 1.1, "gain_db": 0.5 },
        "fx": { "profile": "codec_subtle" }
    });
    let create_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/voices")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_resp.status(), StatusCode::CREATED);

    // Update speed via PATCH
    let patch_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PATCH)
                .uri("/v1/voices/custom_scout_br")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "prosody": { "speed": 1.2, "gain_db": 0.0 } }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(patch_resp.status(), StatusCode::OK);

    // Preview unsaved inline blend in Opus format
    let preview_payload = json!({
        "preset": {
            "id": "ephemeral_audition",
            "name": "Audition",
            "language": "pt-BR",
            "engine": "kokoro",
            "blend": {
                "method": "slerp",
                "components": [{ "voice": "pm_alex", "weight": 1.0 }]
            },
            "fx": { "profile": "codec_tactical" }
        },
        "text": "Olá, teste de rádio.",
        "response_format": "opus"
    });
    let preview_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/voices/preview")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(preview_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(preview_resp.status(), StatusCode::OK);
    let ogg_bytes = body_bytes(preview_resp.into_body()).await;
    assert!(ogg_bytes.starts_with(b"OggS"));

    // Ephemeral preset must not be saved on disk
    let missing_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/voices/ephemeral_audition")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);

    // Delete user preset
    let del_resp = router
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/voices/custom_scout_br")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_resp.status(), StatusCode::NO_CONTENT);
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn multipart_reference_voice_upload_and_audio_endpoints() {
    let (app, _dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    // 2.0s valid reference WAV clip for Pocket TTS preset
    let wav = encode_wav_pcm16(&common::sine_wave(16_000, 2.0, 0.3), 16_000).unwrap();
    let boundary = "----InterpreteBoundary";
    let manifest = json!({
        "id": "cloned_agent_br",
        "name": "Cloned Agent",
        "language": "pt-BR",
        "engine": "pocket_tts"
    })
    .to_string();

    let mut mp_body = Vec::new();
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"manifest\"\r\n\r\n{manifest}\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"reference_audio\"; filename=\"ref.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&wav);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let create_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/voices")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_resp.status(), StatusCode::CREATED);
    let created: Value =
        serde_json::from_slice(&body_bytes(create_resp.into_body()).await).unwrap();
    assert_eq!(
        created["reference"]["audio_path"],
        "refs/cloned_agent_br.wav"
    );

    // POST /v1/audio/speech (wav + opus)
    let speech_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": "tactical_mentor_br",
                        "input": "Missão pronta. Pode prosseguir.",
                        "response_format": "wav",
                        "fx": "codec_tactical"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(speech_resp.status(), StatusCode::OK);
    let speech_wav = body_bytes(speech_resp.into_body()).await;
    assert!(speech_wav.starts_with(b"RIFF"));

    // POST /v1/audio/transcriptions using Ogg/Opus upload
    let codec = LibOpusCodec::new();
    let ogg = codec
        .encode_ogg_opus(
            &common::sine_wave(OPUS_SAMPLE_RATE, 0.5, 0.3),
            OPUS_SAMPLE_RATE,
        )
        .unwrap();
    let mut stt_body = Vec::new();
    stt_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.opus\"\r\nContent-Type: audio/ogg\r\n\r\n"
        )
        .as_bytes(),
    );
    stt_body.extend_from_slice(&ogg);
    stt_body.extend_from_slice(
        format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\npt-BR\r\n--{boundary}--\r\n")
            .as_bytes(),
    );

    let stt_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(stt_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stt_resp.status(), StatusCode::OK);
    let transcript: Value =
        serde_json::from_slice(&body_bytes(stt_resp.into_body()).await).unwrap();
    assert_eq!(transcript["language"], "pt-BR");
    assert!(transcript["duration_ms"].as_u64().unwrap() >= 400);
}
