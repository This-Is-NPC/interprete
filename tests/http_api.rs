mod common;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use http_body_util::BodyExt;
use interprete::adapters::driven::model_cache::FsModelCache;
use interprete::adapters::driven::opus_codec::LibOpusCodec;
use interprete::adapters::driving::http::build_router;
use interprete::application::ports::{
    AudioCodec, ModelRepository, SttEngine, SynthesisOutput, TtsEngine, VadEngine,
};
use interprete::composition::app::AppContainer;
use interprete::composition::config::AppConfig;
use interprete::domain::audio::{OPUS_SAMPLE_RATE, encode_wav_pcm16};
use interprete::domain::error::DomainError;
use interprete::domain::voice::{BaseVoiceInfo, TtsEngineKind, VoiceSpec, builtin_base_voices};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::Notify;
use tower::ServiceExt;

async fn body_bytes(body: Body) -> Vec<u8> {
    body.collect().await.unwrap().to_bytes().to_vec()
}

async fn body_json(body: Body) -> Value {
    serde_json::from_slice(&body_bytes(body).await).unwrap()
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
    assert_eq!(resp.headers().get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
    assert_eq!(
        resp.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
        "nosniff"
    );
    let csp = resp
        .headers()
        .get(header::CONTENT_SECURITY_POLICY)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(csp.contains("frame-ancestors 'none'"));
    let html = String::from_utf8(body_bytes(resp.into_body()).await).unwrap();
    assert!(html.contains("/v1/audio/speech"));
    assert!(html.contains("/v1/realtime"));
    assert!(html.contains("/v1/models/"));
    assert!(html.contains("Mackenna (Masculina"));
    assert!(html.contains("Locutor (Masculina"));
    assert!(!html.contains("Alba (Feminina"));
    assert!(!html.contains("Locutora (Feminina"));
    assert!(html.contains("Sofia (Feminina"));
    assert!(html.contains("Helena (Feminina"));
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn health_capabilities_and_bearer_auth() {
    let (app, _dir) = common::build_test_app(Some("top-secret-token"), 0);
    let router = build_router(app.http_state());

    // Without token -> 401 + WWW-Authenticate: Bearer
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
    assert_eq!(
        resp.headers().get(header::WWW_AUTHENTICATE).unwrap(),
        "Bearer"
    );
    let missing_err = body_json(resp.into_body()).await;
    assert_eq!(missing_err["error"]["code"], "UNAUTHORIZED");

    // Wrong token -> 401 + WWW-Authenticate: Bearer
    let wrong_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header(header::AUTHORIZATION, "Bearer wrong-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(wrong_resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        wrong_resp.headers().get(header::WWW_AUTHENTICATE).unwrap(),
        "Bearer"
    );
    let wrong_err = body_json(wrong_resp.into_body()).await;
    assert_eq!(wrong_err["error"]["code"], "UNAUTHORIZED");

    // Case-insensitive Bearer scheme ("bearer <token>") -> 200
    let lower_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header(header::AUTHORIZATION, "bearer top-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(lower_resp.status(), StatusCode::OK);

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
    let health = body_json(resp.into_body()).await;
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
    let cap = body_json(cap_resp.into_body()).await;
    assert_eq!(cap["realtime_formats"], json!(["pcm16", "opus"]));
    let engines: Vec<&str> = cap["engines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(!engines.contains(&"whisper"));
    for expected in [
        "kokoro",
        "parakeet_tdt",
        "piper",
        "pocket_tts",
        "silero_vad",
        "supertonic",
    ] {
        assert!(
            engines.contains(&expected),
            "expected registered engine '{expected}' in {engines:?}"
        );
    }

    let models_resp = router
        .clone()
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
    assert!(models_json["data"].as_array().unwrap().len() >= 5);

    // POST /v1/models/unknown/pull -> 404 Not Found
    let pull_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/unknown/pull")
                .header(header::AUTHORIZATION, "Bearer top-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(pull_resp.status(), StatusCode::NOT_FOUND);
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
    assert!(
        voices
            .iter()
            .any(|v| v["id"] == "M1" && v["engine"] == "supertonic")
    );
    assert!(
        voices
            .iter()
            .any(|v| v["id"] == "default_pt" && v["engine"] == "pocket_tts")
    );
    assert!(
        voices
            .iter()
            .any(|v| v["id"] == "alba" && v["engine"] == "pocket_tts")
    );
    assert!(
        voices
            .iter()
            .any(|v| v["id"] == "bruno" && v["engine"] == "pocket_tts")
    );
    assert!(
        voices
            .iter()
            .any(|v| v["id"] == "faber" && v["engine"] == "piper")
    );
    assert!(
        voices
            .iter()
            .any(|v| v["id"] == "pm_alex" && v["engine"] == "kokoro")
    );

    // Filter by each TTS engine (supertonic, pocket_tts, piper, kokoro)
    for (engine, expected_ids) in [
        ("supertonic", &["M1", "F1"][..]),
        (
            "pocket_tts",
            &[
                "default_pt",
                "alba",
                "announcer",
                "clara",
                "sofia",
                "helena",
                "luiza",
                "bruno",
                "rafael",
                "diego",
            ][..],
        ),
        ("piper", &["faber", "cadu"][..]),
        ("kokoro", &["pm_alex"][..]),
    ] {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/voices?engine={engine}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(&body_bytes(resp.into_body()).await).unwrap();
        let data = body["data"].as_array().unwrap();
        for expected in expected_ids {
            assert!(
                data.iter().any(|v| v["id"] == *expected),
                "engine {engine} missing expected voice {expected}"
            );
        }
    }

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

    // 1. Default Supertonic 2 pt-BR base voice ("M1") -> WAV
    let supertonic_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": "M1",
                        "input": "Olá! Supertonic dois pronto em português brasileiro.",
                        "response_format": "wav"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(supertonic_resp.status(), StatusCode::OK);
    assert_eq!(
        supertonic_resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/wav"
    );
    let supertonic_wav = body_bytes(supertonic_resp.into_body()).await;
    assert!(supertonic_wav.starts_with(b"RIFF"));

    // 2. Piper pt-BR lightweight voice ("faber") -> WAV
    let piper_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": "faber",
                        "input": "Piper ultraleve ativo.",
                        "response_format": "wav"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(piper_resp.status(), StatusCode::OK);
    assert_eq!(
        piper_resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/wav"
    );
    let piper_wav = body_bytes(piper_resp.into_body()).await;
    assert!(piper_wav.starts_with(b"RIFF"));

    // 3. Inline Kokoro blended VoiceSpec (SLERP + codec_tactical + Opus)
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

    // 4. Inline Pocket TTS VoiceSpec with base64-encoded WAV reference clip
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

struct GateTts {
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl TtsEngine for GateTts {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::Supertonic
    }

    fn model_id(&self) -> &'static str {
        "supertonic-2-onnx"
    }

    fn is_loaded(&self) -> bool {
        true
    }

    fn unload(&self) {}

    fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
        builtin_base_voices()
            .into_iter()
            .filter(|v| v.engine == TtsEngineKind::Supertonic)
            .collect()
    }

    async fn synthesize(
        &self,
        _voice: &VoiceSpec,
        _text: &str,
        _speed_override: Option<f32>,
        _language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError> {
        self.entered.notify_one();
        self.release.notified().await;
        Ok(SynthesisOutput {
            samples: common::sine_wave(44_100, 0.1, 0.3),
            sample_rate: 44_100,
        })
    }
}

#[tokio::test]
async fn speech_returns_429_capacity_exhausted_when_tts_concurrency_is_full() {
    let dir = TempDir::new().unwrap();
    let mut cfg = AppConfig::default();
    cfg.storage.data_dir = Some(dir.path().to_path_buf());
    cfg.runtime.max_tts_concurrency = 1;

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());

    let repo: Arc<dyn ModelRepository> = Arc::new(FsModelCache::new(dir.path()));
    let codec: Arc<dyn AudioCodec> = Arc::new(LibOpusCodec::new());
    let mut stt_engines: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
    stt_engines.insert(
        "parakeet-tdt-0.6b-v3-int8".into(),
        Arc::new(common::SyntheticStt::new()),
    );
    let mut tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
    tts_engines.insert(
        TtsEngineKind::Supertonic,
        Arc::new(GateTts {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
    );
    let vad: Arc<dyn VadEngine> = Arc::new(common::EnergyVad::new());

    let app = AppContainer::with_dependencies(cfg, repo, codec, stt_engines, tts_engines, vad);
    let router = build_router(app.http_state());

    let first_router = router.clone();
    let first_task = tokio::spawn(async move {
        first_router
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "voice": "M1", "input": "first request", "response_format": "pcm" })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap()
    });

    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .expect("first synthesis request should enter TTS engine");

    let second_resp = router
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "voice": "M1", "input": "second request", "response_format": "pcm" })
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(second_resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let err_json = body_json(second_resp.into_body()).await;
    assert_eq!(err_json["error"]["code"], "CAPACITY_EXHAUSTED");
    assert_eq!(err_json["error"]["recoverable"], true);

    release.notify_one();
    let first_resp = tokio::time::timeout(Duration::from_secs(3), first_task)
        .await
        .expect("first task should complete after release")
        .unwrap();
    assert_eq!(first_resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn unauthenticated_host_and_origin_guards_block_rebinding_csrf_and_cswsh() {
    let (app, _dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    // Non-loopback Host header (anti-DNS-rebinding) -> 403 JSON error
    let rebind_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header(header::HOST, "evil.example:7740")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rebind_resp.status(), StatusCode::FORBIDDEN);
    let rebind_err = body_json(rebind_resp.into_body()).await;
    assert_eq!(rebind_err["error"]["code"], "FORBIDDEN");

    // Cross-origin POST /v1/models/supertonic-2-onnx/pull (anti-CSRF) -> 403 JSON error
    let csrf_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/supertonic-2-onnx/pull")
                .header(header::HOST, "127.0.0.1:7740")
                .header(header::ORIGIN, "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(csrf_resp.status(), StatusCode::FORBIDDEN);
    let csrf_err = body_json(csrf_resp.into_body()).await;
    assert_eq!(csrf_err["error"]["code"], "FORBIDDEN");

    // Cross-origin WebSocket upgrade GET /v1/realtime (anti-CSWSH) -> 403 JSON error
    let cswsh_resp = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/realtime")
                .header(header::HOST, "127.0.0.1:7740")
                .header(header::ORIGIN, "https://evil.example")
                .header(header::UPGRADE, "websocket")
                .header(header::CONNECTION, "Upgrade")
                .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
                .header("sec-websocket-version", "13")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cswsh_resp.status(), StatusCode::FORBIDDEN);
    let cswsh_err = body_json(cswsh_resp.into_body()).await;
    assert_eq!(cswsh_err["error"]["code"], "FORBIDDEN");
}

#[tokio::test]
async fn whisper_model_is_registered_in_production_container_and_catalog() {
    let dir = TempDir::new().unwrap();
    let mut cfg = AppConfig::default();
    cfg.storage.data_dir = Some(dir.path().to_path_buf());
    cfg.server.auth_token = None;

    let app = AppContainer::build(cfg);
    let router = build_router(app.http_state());

    let models_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json = body_json(models_resp.into_body()).await;
    let whisper = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "whisper-small-int8")
        .expect("whisper-small-int8 should be present in /v1/models");
    assert_eq!(whisper["kind"], "stt");
    assert_eq!(whisper["engine"], "whisper");
    assert_eq!(whisper["size_mb"], 240);
    assert_eq!(whisper["installed"], false);
    assert_eq!(whisper["loaded"], false);

    let cap_resp = router
        .oneshot(
            Request::builder()
                .uri("/v1/capabilities")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cap_resp.status(), StatusCode::OK);
    let cap = body_json(cap_resp.into_body()).await;
    let engines: Vec<&str> = cap["engines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        engines.contains(&"whisper"),
        "expected 'whisper' in registered production engines: {engines:?}"
    );
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn speech_pcm_output_and_validation_errors() {
    let (app, _dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());

    // Valid PCM output
    let pcm_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "voice": "M1",
                        "input": "Raw PCM synthesis.",
                        "response_format": "pcm"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(pcm_resp.status(), StatusCode::OK);
    assert_eq!(
        pcm_resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/pcm"
    );
    let pcm_bytes = body_bytes(pcm_resp.into_body()).await;
    assert_ne!(pcm_bytes.len(), 0);
    assert_eq!(pcm_bytes.len() % 2, 0);

    // Malformed JSON -> 400 VALIDATION_ERROR
    let malformed = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{not valid json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        body_json(malformed.into_body()).await["error"]["code"],
        "VALIDATION_ERROR"
    );

    let invalid_payloads = [
        // Empty / whitespace text
        json!({ "voice": "M1", "input": "   ", "response_format": "wav" }),
        // Out-of-range top-level speed
        json!({ "voice": "M1", "input": "Hello", "speed": 2.5 }),
        json!({ "voice": "M1", "input": "Hello", "speed": 0.25 }),
        // >4 blend components
        json!({
            "voice": {
                "engine": "kokoro",
                "blend": {
                    "method": "slerp",
                    "components": [
                        { "voice": "pm_alex", "weight": 0.2 },
                        { "voice": "pf_dora", "weight": 0.2 },
                        { "voice": "pm_santa", "weight": 0.2 },
                        { "voice": "am_michael", "weight": 0.2 },
                        { "voice": "af_heart", "weight": 0.2 }
                    ]
                }
            },
            "input": "Too many components"
        }),
        // Invalid reference_audio_b64 (corrupt base64)
        json!({
            "voice": {
                "engine": "pocket_tts",
                "reference_audio_b64": "!!!not-valid-base64!!!"
            },
            "input": "Bad base64"
        }),
        // Invalid reference_audio_b64 (valid base64, not WAV)
        json!({
            "voice": {
                "engine": "pocket_tts",
                "reference_audio_b64": BASE64.encode(b"not a wav file")
            },
            "input": "Not WAV"
        }),
        // Cross-engine fields: supertonic with reference_audio_b64
        json!({
            "voice": {
                "engine": "supertonic",
                "voice": "M1",
                "reference_audio_b64": BASE64.encode(b"RIFF")
            },
            "input": "Cross engine"
        }),
        // Cross-engine fields: pocket_tts with blend
        json!({
            "voice": {
                "engine": "pocket_tts",
                "voice": "alba",
                "blend": {
                    "method": "linear",
                    "components": [{ "voice": "alba", "weight": 1.0 }]
                }
            },
            "input": "Cross engine"
        }),
        // Cross-engine fields: piper with blend
        json!({
            "voice": {
                "engine": "piper",
                "voice": "faber",
                "blend": {
                    "method": "linear",
                    "components": [{ "voice": "faber", "weight": 1.0 }]
                }
            },
            "input": "Cross engine"
        }),
    ];

    for payload in invalid_payloads {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for payload: {payload}"
        );
        let err = body_json(resp.into_body()).await;
        assert_eq!(
            err["error"]["code"], "VALIDATION_ERROR",
            "expected VALIDATION_ERROR for payload: {payload}"
        );
    }
}

struct MultipartPart<'a> {
    name: &'a str,
    filename: Option<&'a str>,
    content_type: Option<&'a str>,
    data: &'a [u8],
}

fn build_multipart_body(boundary: &str, parts: &[MultipartPart<'_>]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        if let Some(fname) = part.filename {
            body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{}\"; filename=\"{fname}\"\r\n",
                    part.name
                )
                .as_bytes(),
            );
        } else {
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{}\"\r\n", part.name).as_bytes(),
            );
        }
        if let Some(ct) = part.content_type {
            body.extend_from_slice(format!("Content-Type: {ct}\r\n").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(part.data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn transcriptions_validation_errors_content_type_fallback_and_unknown_model() {
    let (app, _dir) = common::build_test_app(None, 0);
    let router = build_router(app.http_state());
    let boundary = "----TransValidationBoundary";

    let post_multipart = |parts: &[MultipartPart<'_>]| {
        let r = router.clone();
        let body = build_multipart_body(boundary, parts);
        async move {
            r.oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/audio/transcriptions")
                    .header(
                        header::CONTENT_TYPE,
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap()
        }
    };

    // 1. Missing 'file' field -> 400 VALIDATION_ERROR
    let missing_resp = post_multipart(&[MultipartPart {
        name: "language",
        filename: None,
        content_type: None,
        data: b"pt-BR",
    }])
    .await;
    assert_eq!(missing_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        body_json(missing_resp.into_body()).await["error"]["code"],
        "VALIDATION_ERROR"
    );

    // 2. Duplicate 'file' field -> 400 VALIDATION_ERROR
    let wav = encode_wav_pcm16(&common::sine_wave(16_000, 0.3, 0.25), 16_000).unwrap();
    let dup_resp = post_multipart(&[
        MultipartPart {
            name: "file",
            filename: Some("a.wav"),
            content_type: Some("audio/wav"),
            data: &wav,
        },
        MultipartPart {
            name: "file",
            filename: Some("b.wav"),
            content_type: Some("audio/wav"),
            data: &wav,
        },
    ])
    .await;
    assert_eq!(dup_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        body_json(dup_resp.into_body()).await["error"]["code"],
        "VALIDATION_ERROR"
    );

    // 3. Empty audio payload -> 400 VALIDATION_ERROR
    let empty_resp = post_multipart(&[MultipartPart {
        name: "file",
        filename: Some("empty.wav"),
        content_type: Some("audio/wav"),
        data: b"",
    }])
    .await;
    assert_eq!(empty_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        body_json(empty_resp.into_body()).await["error"]["code"],
        "VALIDATION_ERROR"
    );

    // 4. Corrupt WAV payload -> 400 VALIDATION_ERROR
    let corrupt_resp = post_multipart(&[MultipartPart {
        name: "file",
        filename: Some("bad.wav"),
        content_type: Some("audio/wav"),
        data: b"not-a-valid-riff-wav",
    }])
    .await;
    assert_eq!(corrupt_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        body_json(corrupt_resp.into_body()).await["error"]["code"],
        "VALIDATION_ERROR"
    );

    // 5. Content-Type: audio/ogg upload without file extension -> 200 OK
    let codec = LibOpusCodec::new();
    let ogg = codec
        .encode_ogg_opus(
            &common::sine_wave(OPUS_SAMPLE_RATE, 0.4, 0.3),
            OPUS_SAMPLE_RATE,
        )
        .unwrap();
    let no_ext_resp = post_multipart(&[
        MultipartPart {
            name: "file",
            filename: Some("clip_no_ext"),
            content_type: Some("audio/ogg"),
            data: &ogg,
        },
        MultipartPart {
            name: "language",
            filename: None,
            content_type: None,
            data: b"pt-BR",
        },
    ])
    .await;
    assert_eq!(no_ext_resp.status(), StatusCode::OK);
    let no_ext_json = body_json(no_ext_resp.into_body()).await;
    assert_eq!(no_ext_json["language"], "pt-BR");
    assert!(no_ext_json["duration_ms"].as_u64().unwrap() >= 350);

    // 6. Unknown STT model -> 404 NOT_FOUND
    let unknown_model_resp = post_multipart(&[
        MultipartPart {
            name: "file",
            filename: Some("clip.wav"),
            content_type: Some("audio/wav"),
            data: &wav,
        },
        MultipartPart {
            name: "model",
            filename: None,
            content_type: None,
            data: b"unknown-stt-model",
        },
    ])
    .await;
    assert_eq!(unknown_model_resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        body_json(unknown_model_resp.into_body()).await["error"]["code"],
        "NOT_FOUND"
    );
}
