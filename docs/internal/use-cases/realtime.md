---
use_cases:
  UC-realtime-01: {dirty: true}
---

# Real-Time Full-Duplex Streaming Use Cases

## UC-realtime-01 — Full-Duplex Voice Turn with VAD, Streaming TTS, and Barge-In

- **Primary actor:** Consumer (e.g. Omunculus Codec view)
- **Secondary actors:** None
- **Goal:** Conduct low-latency conversational voice turns over `WS /v1/realtime` using PCM16 or Opus frames, Silero VAD endpointing, incremental `tts.speak` synthesis, and `< 50 ms` `tts.cancel` barge-in.
- **Level:** User goal
- **Trigger:** Consumer opens `WS /v1/realtime` and sends `session.configure`.
- **Preconditions:** Authorized WebSocket connection.
- **Main success scenario:**
  1. Consumer sends `session.configure` specifying `input_format` (`pcm16` | `opus`), `output_format` (`pcm16` | `opus`), `voice`, `stt_model`, and `vad` settings. Server replies with `session.ready`.
  2. Consumer streams binary microphone frames (`pcm16` or `opus`). `OpusCodec` decodes Opus if configured; `VadEngine` detects speech boundaries and emits `vad.speech_start` / `vad.speech_end`.
  3. On VAD end-of-speech (or explicit `stt.commit` in push-to-talk mode), `SttEngine` transcribes the buffered turn and emits `stt.final` with `latency_ms`.
  4. Consumer streams agent text via `tts.speak` (`flush: false|true`). `SentenceChunker` releases complete sentences to `TtsEngine`, emitting `tts.audio_start`, binary PCM16/Opus audio chunks, and `tts.audio_end` with `ttfa_ms` and `rtf`.
  5. If Consumer sends `tts.cancel` (or VAD barge-in fires), the active utterance `CancellationToken` cancels immediately, draining pending chunks and emitting `tts.cancelled` within `50 ms`.
- **Extensions:**
  - `1a.` Invalid configuration or unsupported format -> server emits recoverable `error` event.
  - `2a.` Malformed Opus packet -> server emits recoverable `error` event without dropping session.
  - `4a.` TTS pool saturated -> server emits recoverable `error` (`CAPACITY_EXHAUSTED`).
- **Postconditions:** Full-duplex session completes cleanly; all in-memory audio buffers are released on disconnect.
- **Requirements:** `FR-realtime-01`, `FR-realtime-02`, `NFR-01`, `NFR-02`, `NFR-03`, `NFR-04`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::realtime
  participant APP as Application: RealtimeService
  participant DOM as Domain: realtime / audio::SentenceChunker
  participant DRV as Driven Adapter: OpusCodec / VadEngine / SttEngine / TtsEngine

  DA->>APP: session.configure(input_format, output_format, vad, voice)
  APP-->>DA: session.ready
  loop incoming audio frames
    DA->>APP: binary frame (PCM16 or Opus)
    opt input_format == opus
      APP->>DRV: opus_decode(frame)
    end
    APP->>DRV: vad_process(pcm_16k)
    opt speech boundary detected
      APP-->>DA: vad.speech_start / vad.speech_end
    end
    opt end-of-speech or stt.commit
      APP->>DRV: stt_transcribe(utterance_pcm)
      DRV-->>APP: TranscriptResult
      APP-->>DA: stt.final
    end
  end
  DA->>APP: tts.speak(utterance_id, text, flush)
  APP->>DOM: push_text_and_extract_sentences()
  APP-->>DA: tts.audio_start
  loop sentence chunks while not cancelled
    APP->>DRV: tts_synthesize(preset, sentence)
    opt output_format == opus
      APP->>DRV: opus_encode(pcm)
    end
    APP-->>DA: binary audio frame
  end
  alt tts.cancel received
    DA->>APP: tts.cancel(utterance_id)
    APP-->>DA: tts.cancelled
  else synthesis completed
    APP-->>DA: tts.audio_end(ttfa_ms, rtf)
  end
```
