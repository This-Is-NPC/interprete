mod common;

use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use interprete::adapters::driven::opus_codec::LibOpusCodec;
use interprete::adapters::driving::http::build_router;
use interprete::application::ports::AudioCodec;
use interprete::domain::audio::{OPUS_SAMPLE_RATE, f32_to_pcm16_le};
use interprete::domain::realtime::ServerEvent;
use serde_json::json;
use tokio::net::TcpListener;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

async fn spawn_ws_server(tts_delay_ms: u64) -> (String, tempfile::TempDir) {
    let (app, dir) = common::build_test_app(None, tts_delay_ms);
    let router = build_router(app.http_state());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (format!("ws://{addr}/v1/realtime"), dir)
}

async fn recv_next_timeout<S>(ws: &mut S) -> Message
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    tokio::time::timeout(Duration::from_secs(5), ws.next())
        .await
        .expect("timed out waiting for WebSocket message")
        .expect("WebSocket stream ended unexpectedly")
        .expect("WebSocket read error")
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn realtime_ws_pcm16_vad_and_tts_streaming() {
    let (url, _dir) = spawn_ws_server(0).await;
    let (mut ws, _) = connect_async(&url).await.expect("connect WS");

    ws.send(Message::Text(
        json!({
            "type": "session.configure",
            "language": "pt-BR",
            "voice": "M1",
            "vad": { "enabled": true, "threshold": 0.5, "silence_ms": 20 },
            "input_format": "pcm16",
            "output_format": "pcm16"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let first = recv_next_timeout(&mut ws).await;
    let ready: ServerEvent = serde_json::from_str(first.to_text().unwrap()).unwrap();
    assert!(matches!(
        ready,
        ServerEvent::SessionReady {
            ref voice_engine,
            vad_enabled: true,
            ..
        } if voice_engine == "supertonic"
    ));

    // Send 100ms loud speech frame + silence frames to trigger VAD start/end + stt.final
    let speech = f32_to_pcm16_le(&common::sine_wave(16_000, 0.1, 0.4));
    ws.send(Message::Binary(speech.into())).await.unwrap();

    let ev_start: ServerEvent =
        serde_json::from_str(recv_next_timeout(&mut ws).await.to_text().unwrap()).unwrap();
    assert!(matches!(ev_start, ServerEvent::VadSpeechStart { .. }));

    let silence = f32_to_pcm16_le(&vec![0.0_f32; 320]);
    ws.send(Message::Binary(silence.clone().into()))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    ws.send(Message::Binary(silence.into())).await.unwrap();

    let ev_end: ServerEvent =
        serde_json::from_str(recv_next_timeout(&mut ws).await.to_text().unwrap()).unwrap();
    assert!(matches!(ev_end, ServerEvent::VadSpeechEnd { .. }));

    let ev_final: ServerEvent =
        serde_json::from_str(recv_next_timeout(&mut ws).await.to_text().unwrap()).unwrap();
    assert!(matches!(ev_final, ServerEvent::SttFinal { .. }));

    // Stream incremental tts.speak
    ws.send(Message::Text(
        json!({
            "type": "tts.speak",
            "utterance_id": "utt-1",
            "text": "Olá agente. ",
            "flush": false
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(Message::Text(
        json!({
            "type": "tts.speak",
            "utterance_id": "utt-1",
            "text": "Pronto para operar.",
            "flush": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut start_sample_rate = None;
    let mut binary_bytes = 0usize;
    loop {
        let msg = recv_next_timeout(&mut ws).await;
        match msg {
            Message::Text(txt) => {
                let ev: ServerEvent = serde_json::from_str(&txt).unwrap();
                match ev {
                    ServerEvent::TtsAudioStart { sample_rate, .. } => {
                        start_sample_rate = Some(sample_rate);
                    }
                    ServerEvent::TtsAudioEnd { .. } => {
                        break;
                    }
                    _ => {}
                }
            }
            Message::Binary(b) => binary_bytes += b.len(),
            _ => {}
        }
    }
    assert_eq!(start_sample_rate, Some(44_100));
    assert!(binary_bytes > 0);

    // Verify Piper override advertises its native 22_050 Hz sample rate in pcm16 mode.
    ws.send(Message::Text(
        json!({
            "type": "tts.speak",
            "utterance_id": "utt-piper",
            "text": "Teste Piper.",
            "voice": "faber",
            "flush": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut piper_rate = None;
    loop {
        let msg = recv_next_timeout(&mut ws).await;
        if let Message::Text(txt) = msg {
            let ev: ServerEvent = serde_json::from_str(&txt).unwrap();
            match ev {
                ServerEvent::TtsAudioStart { sample_rate, .. } => piper_rate = Some(sample_rate),
                ServerEvent::TtsAudioEnd { .. } => break,
                _ => {}
            }
        }
    }
    assert_eq!(piper_rate, Some(22_050));
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn realtime_ws_opus_full_duplex_with_inline_blend_and_fast_barge_in() {
    let (url, dir) = spawn_ws_server(250).await;
    let (mut ws, _) = connect_async(&url).await.expect("connect WS");

    // Configure session with an inline blended VoiceSpec + codec_tactical FX in Opus mode
    ws.send(Message::Text(
        json!({
            "type": "session.configure",
            "language": "pt-BR",
            "voice": {
                "engine": "kokoro",
                "blend": {
                    "method": "slerp",
                    "components": [
                        { "voice": "pm_alex", "weight": 0.65 },
                        { "voice": "pf_dora", "weight": 0.35 }
                    ]
                },
                "prosody": { "speed": 1.05, "gain_db": 0.0 },
                "fx": { "profile": "codec_tactical" }
            },
            "vad": { "enabled": false },
            "input_format": "opus",
            "output_format": "opus"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let ready_msg = recv_next_timeout(&mut ws).await;
    let ready: ServerEvent = serde_json::from_str(ready_msg.to_text().unwrap()).unwrap();
    assert!(matches!(
        ready,
        ServerEvent::SessionReady {
            ref voice_engine,
            vad_enabled: false,
            ..
        } if voice_engine == "kokoro"
    ));

    // Send real Opus packets + push-to-talk stt.commit
    let codec = LibOpusCodec::new();
    let packets = codec
        .encode_opus_packets(
            &common::sine_wave(OPUS_SAMPLE_RATE, 0.08, 0.3),
            OPUS_SAMPLE_RATE,
        )
        .unwrap();
    for pkt in packets {
        ws.send(Message::Binary(pkt.into())).await.unwrap();
    }
    ws.send(Message::Text(
        json!({ "type": "stt.commit" }).to_string().into(),
    ))
    .await
    .unwrap();

    let stt_msg = recv_next_timeout(&mut ws).await;
    let stt_ev: ServerEvent = serde_json::from_str(stt_msg.to_text().unwrap()).unwrap();
    assert!(matches!(stt_ev, ServerEvent::SttFinal { .. }));

    // Trigger Opus TTS synthesis and verify received binary frames decode cleanly with libopus
    ws.send(Message::Text(
        json!({
            "type": "tts.speak",
            "utterance_id": "utt-opus",
            "text": "Canal aberto.",
            "flush": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut decoded_packets = 0usize;
    loop {
        let msg = recv_next_timeout(&mut ws).await;
        match msg {
            Message::Binary(pkt) => {
                let pcm = codec.decode_opus_packet(&pkt, OPUS_SAMPLE_RATE).unwrap();
                assert_ne!(pcm.len(), 0);
                decoded_packets += 1;
            }
            Message::Text(txt) => {
                let ev: ServerEvent = serde_json::from_str(&txt).unwrap();
                if matches!(ev, ServerEvent::TtsAudioEnd { .. }) {
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(decoded_packets > 0);

    // Real concurrent barge-in preemption (NFR-03):
    // Send a complete sentence with flush=true against a 250ms TTS synthesis delay,
    // wait for tts.audio_start, immediately send tts.cancel, and assert tts.cancelled
    // arrives in < 50ms (well before the 250ms synthesis finishes).
    ws.send(Message::Text(
        json!({
            "type": "tts.speak",
            "utterance_id": "utt-cancel",
            "text": "Primeira frase completa para interromper no meio.",
            "flush": true
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let start_msg = recv_next_timeout(&mut ws).await;
    assert!(matches!(
        serde_json::from_str::<ServerEvent>(start_msg.to_text().unwrap()).unwrap(),
        ServerEvent::TtsAudioStart {
            ref utterance_id,
            ..
        } if utterance_id == "utt-cancel"
    ));

    let cancel_started = Instant::now();
    ws.send(Message::Text(
        json!({ "type": "tts.cancel", "utterance_id": "utt-cancel" })
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let cancelled_msg = recv_next_timeout(&mut ws).await;
    let cancel_elapsed = cancel_started.elapsed();
    let ev: ServerEvent = serde_json::from_str(cancelled_msg.to_text().unwrap()).unwrap();
    assert!(matches!(
        ev,
        ServerEvent::TtsCancelled {
            ref utterance_id,
            ..
        } if utterance_id == "utt-cancel"
    ));
    assert!(
        cancel_elapsed < Duration::from_millis(50),
        "barge-in cancel took {cancel_elapsed:?} (must be < 50ms)"
    );
    assert!(!dir.path().join("voices").exists());
}

#[tokio::test]
async fn realtime_ws_multi_client_vad_isolation() {
    let (url, _dir) = spawn_ws_server(0).await;
    let (mut client_a, _) = connect_async(&url).await.expect("connect client_a");
    let (mut client_b, _) = connect_async(&url).await.expect("connect client_b");

    let configure_msg = json!({
        "type": "session.configure",
        "language": "pt-BR",
        "voice": "M1",
        "vad": { "enabled": true, "threshold": 0.5, "silence_ms": 200 },
        "input_format": "pcm16",
        "output_format": "pcm16"
    })
    .to_string();

    client_a
        .send(Message::Text(configure_msg.clone().into()))
        .await
        .unwrap();
    client_b
        .send(Message::Text(configure_msg.into()))
        .await
        .unwrap();

    let ready_a: ServerEvent =
        serde_json::from_str(recv_next_timeout(&mut client_a).await.to_text().unwrap()).unwrap();
    let ready_b: ServerEvent =
        serde_json::from_str(recv_next_timeout(&mut client_b).await.to_text().unwrap()).unwrap();
    assert!(matches!(
        ready_a,
        ServerEvent::SessionReady {
            vad_enabled: true,
            ..
        }
    ));
    assert!(matches!(
        ready_b,
        ServerEvent::SessionReady {
            vad_enabled: true,
            ..
        }
    ));

    // Send sustained loud speech frames on client_a while client_b sends silence.
    // EnergyVadStream tracks consecutive_loud_frames per stream; if VAD state were shared,
    // client_b's silence frames would inherit hangover probability >= 0.5 and fire speech_start.
    let speech = f32_to_pcm16_le(&common::sine_wave(16_000, 0.05, 0.4));
    let silence = f32_to_pcm16_le(&vec![0.0_f32; 800]);
    for _ in 0..4 {
        client_a
            .send(Message::Binary(speech.clone().into()))
            .await
            .unwrap();
        client_b
            .send(Message::Binary(silence.clone().into()))
            .await
            .unwrap();
    }

    let ev_a: ServerEvent =
        serde_json::from_str(recv_next_timeout(&mut client_a).await.to_text().unwrap()).unwrap();
    assert!(matches!(ev_a, ServerEvent::VadSpeechStart { .. }));

    // client_b must stay completely silent and receive no VAD event.
    let client_b_res = tokio::time::timeout(Duration::from_millis(150), client_b.next()).await;
    assert!(
        client_b_res.is_err(),
        "expected client_b to remain silent, but received: {client_b_res:?}"
    );
}
