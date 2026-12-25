---
use_cases:
  UC-realtime-01: {dirty: false}
---

# Real-Time Full-Duplex Streaming Use Cases

## UC-realtime-01 — Full-Duplex Voice Turn with VAD, Inline Voices, Streaming TTS, and Barge-In

- **Primary actor:** Consumer (e.g. Omunculus Codec view)
- **Secondary actors:** None
- **Goal:** Conduct low-latency conversational voice turns over `WS /v1/realtime` using PCM16 or stateful Opus frames, isolated per-session Silero VAD endpointing, stateless inline `VoiceInput` (`VoiceSpec` or base voice string), concurrent incremental `tts.speak` synthesis, and `< 50 ms` `tts.cancel` barge-in.
- **Level:** User goal
- **Trigger:** Consumer opens `WS /v1/realtime` and sends `session.configure`.
- **Preconditions:** Authorized WebSocket connection (valid Bearer token or loopback `Host`/`Origin`); concurrent WebSocket session slot available (`<= 16`).
- **Main success scenario:**
  1. Driving Adapter (`http::realtime::upgrade`) acquires a permit from `ws_semaphore`, configures WebSocket frame/message caps (`256 KiB` frame / `512 KiB` message), and opens a `RealtimeSession` via `RealtimeService::open_session`.
  2. Consumer sends `session.configure` specifying `input_format` (`pcm16` | `opus`), `output_format` (`pcm16` | `opus`), `voice` (`VoiceInput`), `stt_model`, `language`, and `vad` (`enabled`, `threshold`, `silence_ms`). `RealtimeSession` validates the model, VAD bounds, and `VoiceSpec::validate()`, allocates a per-session `OpusStreamDecoder` (`AudioCodec::new_stream_decoder(16000)`) when Opus input is selected, resets any prior per-session `VadStream`/`EngineLease`, and replies with `session.ready`.
  3. Consumer streams binary microphone frames (`pcm16` or `opus`). `RealtimeSession::handle_audio_frame` decodes via PCM16 or `OpusStreamDecoder::decode_packet`, lazily acquires an `EngineLease<dyn VadEngine>` (`ModelService::resolve_vad`) and isolated per-session `VadStream` (`VadEngine::new_stream`), evaluates `VadStream::speech_probability`, appends to the bounded `60 s` `speech_buffer`, and emits `vad.speech_start` (triggering barge-in cancellation) and `vad.speech_end`.
  4. On VAD end-of-speech (or explicit `stt.commit` in push-to-talk mode), `AudioService::transcribe_pcm16k` acquires an STT semaphore permit + `EngineLease<dyn SttEngine>`, invokes `SttEngine::transcribe` (`ParakeetSttEngine` or `WhisperSttEngine`), and emits `stt.final` with `latency_ms`.
  5. Consumer streams agent text via `tts.speak` (`flush: false|true`, bounded to `8,192` buffered chars, with optional per-utterance `voice` and `speed` overrides). `RealtimeSession::start_utterance` emits `tts.audio_start` and spawns a concurrent per-utterance worker task (`run_utterance_worker`) holding a `CancellationToken` and optional `OpusStreamEncoder` (`AudioCodec::new_stream_encoder`). `SentenceChunker::push` / `flush` feeds complete sentences to the worker, which calls `AudioService::synthesize_sentence_pcm` (acquiring TTS semaphore + `EngineLease<dyn TtsEngine>`), encodes `40 ms` PCM16 chunks or stateful `OpusStreamEncoder::encode_pcm` / `flush` packets, streams binary audio frames, and emits `tts.audio_end` with `ttfa_ms` and `rtf`.
  6. If Consumer sends `tts.cancel` (or VAD speech start / a new `utterance_id` interrupts), `RealtimeSession::cancel_active_utterance` cancels the utterance `CancellationToken`, aborts the concurrent worker task immediately, drops queued audio frames, and emits `tts.cancelled(ttfa_ms, rtf)` within `50 ms`.
- **Extensions:**
  - `1a.` `ws_semaphore` exhausted (`16` active sessions) -> returns `429 CAPACITY_EXHAUSTED` before upgrading.
  - `2a.` Invalid JSON event, unknown `stt_model`, out-of-range VAD config, or invalid inline `VoiceSpec` -> server emits recoverable `error` (`VALIDATION_ERROR`).
  - `3a.` Malformed Opus packet or `speech_buffer` exceeding `60 s` -> server emits recoverable `error` event without dropping session.
  - `5a.` TTS text buffer exceeds `8,192` chars or TTS pool saturated -> server emits recoverable `error` (`VALIDATION_ERROR` / `CAPACITY_EXHAUSTED`).
- **Postconditions:** Full-duplex session completes cleanly; per-session `VadStream`, `EngineLease`, `OpusStreamDecoder`, worker task, and all in-memory buffers are released on disconnect or shutdown with zero disk writes.
- **Requirements:** `FR-realtime-01`, `FR-realtime-02`, `FR-voices-02`, `BR-voices-01`, `BR-ops-01`, `NFR-01`, `NFR-02`, `NFR-03`, `NFR-04`, `NFR-05`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::realtime
  participant APP as Application: RealtimeService / AudioService / ModelService
  participant DOM as Domain: realtime / voice::VoiceSpec / audio::SentenceChunker
  participant DRV as Driven Adapter: LibOpusCodec / VadStream / ParakeetSttEngine / WhisperSttEngine / TtsEngine

  DA->>APP: open_session(out_tx) [ws_semaphore permit]
  DA->>APP: handle_event(session.configure)
  APP->>DOM: VoiceSpec::validate()
  opt input_format == opus
    APP->>DRV: new_stream_decoder(16000)
  end
  APP-->>DA: session.ready
  loop incoming binary audio frames
    DA->>APP: handle_audio_frame(payload)
    opt input_format == opus
      APP->>DRV: OpusStreamDecoder::decode_packet(payload)
    end
    opt vad_stream uninitialized
      APP->>APP: resolve_vad() -> EngineLease
      APP->>DRV: VadEngine::new_stream() -> VadStream
    end
    APP->>DRV: VadStream::speech_probability(pcm_16k)
    opt speech boundary detected
      APP-->>DA: vad.speech_start (cancels active TTS) / vad.speech_end
    end
    opt end-of-speech or stt.commit
      APP->>APP: transcribe_pcm16k -> resolve_stt() EngineLease
      APP->>DRV: SttEngine::transcribe(pcm_16k, language)
      DRV-->>APP: TranscriptResult
      APP-->>DA: stt.final
    end
  end
  DA->>APP: handle_event(tts.speak)
  APP->>DOM: SentenceChunker::push(text) / flush()
  opt output_format == opus
    APP->>DRV: new_stream_encoder() -> OpusStreamEncoder
  end
  APP-->>DA: tts.audio_start
  APP->>APP: spawn run_utterance_worker(CancellationToken)
  loop concurrent sentence worker while not cancelled
    APP->>APP: synthesize_sentence_pcm -> resolve_tts() EngineLease
    APP->>DRV: TtsEngine::synthesize(voice_spec, sentence)
    opt output_format == opus
      APP->>DRV: OpusStreamEncoder::encode_pcm() / flush()
    end
    APP-->>DA: binary audio frame
  end
  alt tts.cancel or VAD barge-in
    DA->>APP: cancel_active_utterance() -> cancel token & abort worker
    APP-->>DA: tts.cancelled(ttfa_ms, rtf)
  else synthesis completed
    APP-->>DA: tts.audio_end(ttfa_ms, rtf)
  end
```
