---
use_cases:
  UC-audio-01: {dirty: true}
  UC-audio-02: {dirty: true}
---

# Batch & Streaming Audio Use Cases

## UC-audio-01 — Transcribe Uploaded Audio (`POST /v1/audio/transcriptions`)

- **Primary actor:** Consumer
- **Secondary actors:** None
- **Goal:** Transcribe uploaded audio (`wav`, `pcm`, `opus`) into text, language, duration, and timed segments using OpenAI-compatible HTTP semantics.
- **Level:** User goal
- **Trigger:** Consumer sends multipart `POST /v1/audio/transcriptions`.
- **Preconditions:** Audio payload is non-empty and within configured limits; STT concurrency slot available.
- **Main success scenario:**
  1. Driving Adapter extracts multipart audio bytes, format hint, model, and language.
  2. `AudioService` acquires a permit from the bounded STT semaphore.
  3. Audio decoder / `OpusCodec` + `Domain::audio::resample_to_16k` normalizes audio to `16 kHz` mono PCM in memory.
  4. `SttEngine` runs inference and returns transcript, language, and segments.
  5. Driving Adapter returns JSON `{ text, language, duration_ms, segments }`; audio buffer is dropped without writing to disk.
- **Extensions:**
  - `2a.` STT semaphore saturated -> returns `429 CAPACITY_EXHAUSTED`.
  - `3a.` Unsupported or malformed audio format -> returns `400 VALIDATION_ERROR`.
- **Postconditions:** Caller receives transcript JSON; no audio persisted; transcript text omitted from `info` logs.
- **Requirements:** `FR-audio-01`, `BR-ops-01`, `NFR-02`, `NFR-04`, `NFR-07`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::audio
  participant APP as Application: AudioService
  participant DOM as Domain: audio::pipeline
  participant DRV as Driven Adapter: OpusCodec / SttEngine

  DA->>APP: transcribe(audio_bytes, format, model, language)
  critical acquire STT semaphore
    APP->>APP: try_acquire_stt_permit()
  end
  alt capacity exhausted
    APP-->>DA: 429 CAPACITY_EXHAUSTED
  else permit acquired
    APP->>DRV: decode_to_pcm(audio_bytes, format)
    APP->>DOM: resample_to_16k_mono(pcm)
    APP->>DRV: stt_transcribe(pcm_16k, language)
    DRV-->>APP: TranscriptResult
    APP-->>DA: 200 JSON { text, language, duration_ms, segments }
  end
```

## UC-audio-02 — Synthesize Speech (`POST /v1/audio/speech`)

- **Primary actor:** Consumer
- **Secondary actors:** None
- **Goal:** Synthesize input text into chunked streaming audio (`pcm`, `wav`, `opus`) using a voice preset and optional speed/FX overrides.
- **Level:** User goal
- **Trigger:** Consumer sends `POST /v1/audio/speech` with JSON body `{ model?, voice, input, response_format, speed?, language?, fx? }`.
- **Preconditions:** Non-empty `input`, valid voice preset, TTS concurrency slot available.
- **Main success scenario:**
  1. Driving Adapter validates request payload and calls `AudioService::synthesize_stream()`.
  2. `AudioService` resolves voice preset via `VoiceService` and acquires a bounded TTS semaphore permit.
  3. `Domain::audio::SentenceChunker` splits input text into low-latency sentence chunks.
  4. For each chunk, `TtsEngine` synthesizes `24 kHz` PCM, `Domain::audio::dsp` applies gain/speed/Codec FX, and `OpusCodec`/WAV/PCM encoder emits bytes into the HTTP chunked response stream.
- **Extensions:**
  - `2a.` Unknown voice preset -> returns `404 NOT_FOUND`.
  - `2b.` TTS semaphore saturated -> returns `429 CAPACITY_EXHAUSTED`.
- **Postconditions:** Caller receives streamed audio chunks with accurate Content-Type; no synthesized audio persisted to disk.
- **Requirements:** `FR-audio-02`, `FR-voices-02`, `BR-ops-01`, `NFR-01`, `NFR-04`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::audio
  participant APP as Application: AudioService / VoiceService
  participant DOM as Domain: audio::SentenceChunker / dsp
  participant DRV as Driven Adapter: TtsEngine / OpusCodec

  DA->>APP: synthesize_stream(request)
  APP->>APP: resolve_voice(request.voice)
  critical acquire TTS semaphore
    APP->>APP: try_acquire_tts_permit()
  end
  alt capacity exhausted
    APP-->>DA: 429 CAPACITY_EXHAUSTED
  else permit acquired
    APP->>DOM: chunk_sentences(request.input)
    loop for each sentence chunk
      APP->>DRV: synthesize(preset, chunk)
      DRV-->>APP: pcm_24k
      APP->>DOM: apply_fx(pcm_24k, fx_profile, gain_db)
      APP->>DRV: encode_stream_chunk(pcm_24k, response_format)
      APP-->>DA: stream audio bytes
    end
  end
```
