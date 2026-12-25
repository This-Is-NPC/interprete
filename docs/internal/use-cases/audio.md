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
- **Preconditions:** Audio payload is non-empty and within configured body limits; STT concurrency slot available.
- **Main success scenario:**
  1. Driving Adapter (`http::audio::transcriptions`) extracts multipart audio bytes, format hint, model, and language.
  2. `AudioService::transcribe_bytes` acquires a permit from the bounded STT semaphore.
  3. Audio decoder (`decode_wav_mono_f32` / `pcm16_le_to_f32` / `AudioCodec::decode_ogg_opus`) and `domain::audio::resample_mono` normalize audio to `16 kHz` mono PCM in memory.
  4. `ModelService::resolve_stt` returns the `SttEngine`, which runs inference and returns `TranscriptResult`.
  5. Driving Adapter returns JSON `{ text, language, duration_ms, segments }`; audio buffer is dropped without writing to disk.
- **Extensions:**
  - `2a.` STT semaphore saturated -> returns `429 CAPACITY_EXHAUSTED`.
  - `3a.` Unsupported or malformed audio format -> returns `400 VALIDATION_ERROR`.
  - `4a.` Requested STT model not registered -> returns `404 NOT_FOUND`.
- **Postconditions:** Caller receives transcript JSON; no audio persisted; transcript text omitted from `info` logs.
- **Requirements:** `FR-audio-01`, `BR-ops-01`, `NFR-02`, `NFR-04`, `NFR-07`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::audio
  participant APP as Application: AudioService / ModelService
  participant DOM as Domain: audio::resample_mono
  participant DRV as Driven Adapter: LibOpusCodec / SttEngine

  DA->>APP: transcribe_bytes(audio_bytes, format, model, language)
  critical acquire STT semaphore
    APP->>APP: stt_semaphore.try_acquire_owned()
  end
  alt capacity exhausted
    APP-->>DA: 429 CAPACITY_EXHAUSTED
  else permit acquired
    opt format == opus
      APP->>DRV: decode_ogg_opus(audio_bytes)
    end
    APP->>DOM: resample_mono(samples, sr, 16000)
    APP->>DRV: transcribe(pcm_16k, language)
    DRV-->>APP: TranscriptResult
    APP-->>DA: 200 JSON { text, language, duration_ms, segments }
  end
```

## UC-audio-02 — Synthesize Speech Statelessly (`POST /v1/audio/speech` & `interprete speak`)

- **Primary actor:** Consumer / Operator
- **Secondary actors:** None
- **Goal:** Synthesize input text into chunked streaming audio (`pcm`, `wav`, `opus`) using either an OpenAI-compatible base voice name (e.g. `"M1"` for default `pt-BR` Supertonic 2, `"default_pt"` for Pocket TTS Português, `"faber"`/`"cadu"` for Piper pt-BR, or `"pm_alex"` for Kokoro-82M) or an inline `VoiceSpec` (SLERP/linear blend, Pocket TTS `reference_audio_b64`, prosody, and radio DSP FX).
- **Level:** User goal
- **Trigger:** Consumer sends `POST /v1/audio/speech` with JSON body `{ model?, voice, input, response_format, speed?, language?, fx? }`, or Operator runs `interprete speak`.
- **Preconditions:** Non-empty `input`, valid `VoiceSpec`, TTS concurrency slot available.
- **Main success scenario:**
  1. Driving Adapter (`http::audio::speech` or `cli` `speak`) converts `VoiceInput` via `into_spec()` and calls `AudioService::synthesize_speech`.
  2. `AudioService` validates `VoiceSpec::validate()` in memory and acquires a bounded TTS semaphore permit.
  3. `ModelService::resolve_tts(voice.engine)` resolves the target `TtsEngine` (`Supertonic`, `PocketTts`, `Piper`, or `Kokoro`), and `domain::audio::chunk_text` splits input text into low-latency sentence chunks.
  4. For each chunk, `TtsEngine::synthesize` generates PCM at the engine's native sample rate (`44.1 kHz` Supertonic 2, `24 kHz` Pocket TTS/Kokoro-82M, `22.05 kHz` Piper), `domain::audio::apply_gain_db` and `apply_fx` apply prosody/Codec FX, and `encode_samples` encodes `pcm`, `wav`, or `opus` bytes for chunked HTTP streaming or file output.
- **Extensions:**
  - `2a.` Empty input or invalid `VoiceSpec` -> returns `400 VALIDATION_ERROR`.
  - `2b.` TTS semaphore saturated -> returns `429 CAPACITY_EXHAUSTED`.
  - `3a.` Target TTS engine not registered -> returns `404 NOT_FOUND`.
- **Postconditions:** Caller receives synthesized audio with accurate `Content-Type`; zero presets or audio clips are persisted inside `$DATA_DIR`.
- **Requirements:** `FR-audio-02`, `FR-voices-02`, `BR-voices-01`, `BR-voices-02`, `BR-ops-01`, `NFR-01`, `NFR-04`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::audio / cli
  participant APP as Application: AudioService / ModelService
  participant DOM as Domain: voice::VoiceSpec / audio::dsp
  participant DRV as Driven Adapter: TtsEngine / LibOpusCodec

  DA->>APP: synthesize_speech(SpeechRequest)
  APP->>DOM: VoiceSpec::validate()
  alt invalid request or voice spec
    DOM-->>APP: Err(VALIDATION_ERROR)
    APP-->>DA: 400 VALIDATION_ERROR
  else valid
    critical acquire TTS semaphore
      APP->>APP: tts_semaphore.try_acquire_owned()
    end
    alt capacity exhausted
      APP-->>DA: 429 CAPACITY_EXHAUSTED
    else permit acquired
      APP->>DOM: chunk_text(input)
      loop for each sentence chunk
        APP->>DRV: synthesize(voice_spec, chunk, speed, language)
        DRV-->>APP: SynthesisOutput (native sample rate)
        APP->>DOM: apply_gain_db() / apply_fx()
      end
      opt response_format == opus
        APP->>DRV: encode_ogg_opus(samples, sample_rate)
      end
      APP-->>DA: streamed audio bytes
    end
  end
```
