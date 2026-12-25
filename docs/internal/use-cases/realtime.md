---
use_cases:
  UC-realtime-01: {dirty: true}
---

# Real-Time Full-Duplex Streaming Use Cases

## UC-realtime-01 — Full-Duplex Voice Turn with VAD, Inline Voices, Streaming TTS, and Barge-In

- **Primary actor:** Consumer (e.g. Omunculus Codec view)
- **Secondary actors:** None
- **Goal:** Conduct low-latency conversational voice turns over `WS /v1/realtime` using PCM16 or Opus frames, Silero VAD endpointing, stateless inline `VoiceInput` (`VoiceSpec` or base voice string), incremental `tts.speak` synthesis, and `< 50 ms` `tts.cancel` barge-in.
- **Level:** User goal
- **Trigger:** Consumer opens `WS /v1/realtime` and sends `session.configure`.
- **Preconditions:** Authorized WebSocket connection.
- **Main success scenario:**
  1. Driving Adapter (`http::realtime::upgrade`) opens a `RealtimeSession` via `RealtimeService::open_session`.
  2. Consumer sends `session.configure` specifying `input_format` (`pcm16` | `opus`), `output_format` (`pcm16` | `opus`), `voice` (`VoiceInput`), `stt_model`, `language`, and `vad` settings. `RealtimeSession` validates `VoiceSpec` in memory and replies with `session.ready`.
  3. Consumer streams binary microphone frames (`pcm16` or `opus`). `LibOpusCodec::decode_opus_packet` decodes Opus when configured; `VadEngine::speech_probability` detects speech boundaries and emits `vad.speech_start` / `vad.speech_end`.
  4. On VAD end-of-speech (or explicit `stt.commit` in push-to-talk mode), `AudioService::transcribe_pcm16k` invokes `SttEngine` and emits `stt.final` with `latency_ms`.
  5. Consumer streams agent text via `tts.speak` (`flush: false|true`, with optional per-utterance `voice` override). `SentenceChunker` releases complete sentences to `AudioService::synthesize_sentence_pcm`, emitting `tts.audio_start`, binary PCM16/Opus audio chunks, and `tts.audio_end` with `ttfa_ms` and `rtf`.
  6. If Consumer sends `tts.cancel` (or VAD speech start triggers barge-in), the active utterance `CancellationToken` cancels immediately, draining pending chunks and emitting `tts.cancelled` within `50 ms`.
- **Extensions:**
  - `2a.` Invalid JSON event or invalid inline `VoiceSpec` -> server emits recoverable `error` (`VALIDATION_ERROR`).
  - `3a.` Malformed Opus packet -> server emits recoverable `error` event without dropping session.
  - `5a.` TTS pool saturated -> server emits recoverable `error` (`CAPACITY_EXHAUSTED`).
- **Postconditions:** Full-duplex session completes cleanly; all in-memory audio buffers and inline voice specs are released on disconnect with zero disk writes.
- **Requirements:** `FR-realtime-01`, `FR-realtime-02`, `FR-voices-02`, `BR-voices-01`, `NFR-01`, `NFR-02`, `NFR-03`, `NFR-04`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::realtime
  participant APP as Application: RealtimeService / AudioService
  participant DOM as Domain: realtime / voice::VoiceSpec / audio::SentenceChunker
  participant DRV as Driven Adapter: LibOpusCodec / VadEngine / SttEngine / TtsEngine

  DA->>APP: handle_event(session.configure)
  APP->>DOM: VoiceSpec::validate()
  APP-->>DA: session.ready
  loop incoming binary audio frames
    DA->>APP: handle_audio_frame(payload)
    opt input_format == opus
      APP->>DRV: decode_opus_packet(payload, 48000)
    end
    APP->>DRV: speech_probability(pcm_16k)
    opt speech boundary detected
      APP-->>DA: vad.speech_start / vad.speech_end
    end
    opt end-of-speech or stt.commit
      APP->>DRV: transcribe(pcm_16k, language)
      DRV-->>APP: TranscriptResult
      APP-->>DA: stt.final
    end
  end
  DA->>APP: handle_event(tts.speak)
  APP->>DOM: SentenceChunker::push(text)
  APP-->>DA: tts.audio_start
  loop sentence chunks while not cancelled
    APP->>DRV: synthesize(voice_spec, sentence)
    opt output_format == opus
      APP->>DRV: encode_opus_packets(pcm_48k, 48000)
    end
    APP-->>DA: binary audio frame
  end
  alt tts.cancel received
    DA->>APP: handle_event(tts.cancel)
    APP-->>DA: tts.cancelled
  else synthesis completed
    APP-->>DA: tts.audio_end(ttfa_ms, rtf)
  end
```
