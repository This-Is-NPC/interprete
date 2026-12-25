mod common;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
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
async fn playground_html_served_at_root() {
    let (app, _dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    let resp = router
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "text/html; charset=utf-8"
    );
    let html = String::from_utf8(body_bytes(resp.into_body()).await).unwrap();
    assert!(html.contains("/v1/audio/speech"));
    assert!(html.contains("/v1/realtime"));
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
        .clone()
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

    let models_resp = router
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::AUTHORIZATION, "Bearer top-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value =
        serde_json::from_slice(&body_bytes(models_resp.into_body()).await).unwrap();
    assert!(models_json["data"].as_array().unwrap().len() >= 4);
}

#[tokio::test]
async fn voices_endpoint_is_read_only_base_voice_catalog() {
    let (app, dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    // List built-in base voices filtered by pt-BR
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
    let voices = list_json["data"].as_array().unwrap();
    assert!(voices.len() >= 3);
    assert!(voices.iter().any(|v| v["id"] == "pm_alex"));

    // Filter by engine=pocket_tts
    let pocket_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/voices?engine=pocket_tts")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(pocket_resp.status(), StatusCode::OK);
    let pocket_json: Value =
        serde_json::from_slice(&body_bytes(pocket_resp.into_body()).await).unwrap();
    assert!(
        pocket_json["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"] == "alba")
    );

    // POST /v1/voices must be rejected (stateless service: 405 Method Not Allowed)
    let post_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/voices")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "id": "custom_voice" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(post_resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert!(!dir.path().join("voices").exists());
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn stateless_speech_synthesis_with_string_blend_and_reference_audio() {
    let (app, dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    // 1. Simple OpenAI-compatible string voice name ("pm_alex") -> WAV
    let simple_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": "pm_alex",
                        "input": "Missão pronta. Pode prosseguir.",
                        "response_format": "wav"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(simple_resp.status(), StatusCode::OK);
    assert_eq!(
        simple_resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/wav"
    );
    let wav_bytes = body_bytes(simple_resp.into_body()).await;
    assert!(wav_bytes.starts_with(b"RIFF"));

    // 2. Inline blended VoiceSpec (SLERP + codec_tactical + Opus)
    let blended_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": {
                            "engine": "kokoro",
                            "blend": {
                                "method": "slerp",
                                "components": [
                                    { "voice": "pm_alex", "weight": 0.6 },
                                    { "voice": "pf_dora", "weight": 0.4 }
                                ]
                            },
                            "prosody": { "speed": 1.1, "gain_db": 0.5 },
                            "fx": { "profile": "codec_tactical" }
                        },
                        "input": "Canal seguro estabelecido.",
                        "response_format": "opus"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(blended_resp.status(), StatusCode::OK);
    assert_eq!(
        blended_resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/ogg; codecs=opus"
    );
    let ogg_bytes = body_bytes(blended_resp.into_body()).await;
    assert!(ogg_bytes.starts_with(b"OggS"));

    // 3. Inline Pocket TTS VoiceSpec with base64-encoded WAV reference clip
    let ref_wav = encode_wav_pcm16(&common::sine_wave(16_000, 1.5, 0.3), 16_000).unwrap();
    let ref_b64 = BASE64.encode(&ref_wav);
    let pocket_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": {
                            "engine": "pocket_tts",
                            "reference_audio_b64": ref_b64,
                            "prosody": { "speed": 1.0, "gain_db": 0.0 },
                            "fx": { "profile": "codec_subtle" }
                        },
                        "input": "Zero-shot voice cloning inline.",
                        "response_format": "wav"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(pocket_resp.status(), StatusCode::OK);
    let pocket_wav = body_bytes(pocket_resp.into_body()).await;
    assert!(pocket_wav.starts_with(b"RIFF"));

    // Strictly stateless: ZERO files or directories written under data_dir/voices or refs
    assert!(!dir.path().join("voices").exists());
    assert!(!dir.path().join("refs").exists());
}

#[tokio::test]
async fn audio_transcriptions_accepts_wav_and_ogg_opus() {
    let (app, dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());
    let boundary = "----InterpreteBoundary";

    // 1. WAV upload
    let wav = encode_wav_pcm16(&common::sine_wave(16_000, 0.5, 0.3), 16_000).unwrap();
    let mut wav_body = Vec::new();
    wav_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    wav_body.extend_from_slice(&wav);
    wav_body.extend_from_slice(
        format!(
            "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen-US\r\n--{boundary}--\r\n"
        )
        .as_bytes(),
    );

    let wav_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(wav_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(wav_resp.status(), StatusCode::OK);
    let wav_transcript: Value =
        serde_json::from_slice(&body_bytes(wav_resp.into_body()).await).unwrap();
    assert_eq!(wav_transcript["language"], "en-US");
    assert!(wav_transcript["duration_ms"].as_u64().unwrap() >= 450);

    // 2. Ogg/Opus upload
    let codec = LibOpusCodec::new();
    let ogg = codec
        .encode_ogg_opus(
            &common::sine_wave(OPUS_SAMPLE_RATE, 0.5, 0.3),
            OPUS_SAMPLE_RATE,
        )
        .unwrap();
    let mut opus_body = Vec::new();
    opus_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.opus\"\r\nContent-Type: audio/ogg\r\n\r\n"
        )
        .as_bytes(),
    );
    opus_body.extend_from_slice(&ogg);
    opus_body.extend_from_slice(
        format!(
            "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\npt-BR\r\n--{boundary}--\r\n"
        )
        .as_bytes(),
    );

    let opus_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(opus_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(opus_resp.status(), StatusCode::OK);
    let opus_transcript: Value =
        serde_json::from_slice(&body_bytes(opus_resp.into_body()).await).unwrap();
    assert_eq!(opus_transcript["language"], "pt-BR");
    assert!(opus_transcript["duration_ms"].as_u64().unwrap() >= 400);
    assert!(!dir.path().join("voices").exists());
}
