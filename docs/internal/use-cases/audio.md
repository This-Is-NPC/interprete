---
use_cases:
  UC-audio-01: {dirty: false}
  UC-audio-02: {dirty: false}
---

# Batch & Streaming Audio Use Cases

## UC-audio-01 — Transcribe Uploaded Audio (`POST /v1/audio/transcriptions`)

- **Primary actor:** Consumer
- **Secondary actors:** None
- **Goal:** Transcribe uploaded audio (`wav`, `pcm`, `opus`) into text, language, duration, and timed segments using OpenAI-compatible HTTP semantics.
- **Level:** User goal
- **Trigger:** Consumer sends multipart `POST /v1/audio/transcriptions`.
- **Preconditions:** Audio payload is non-empty, contains a single `file`/`audio` part, and fits within the `32 MiB` route body limit; STT concurrency slot available.
- **Main success scenario:**
  1. Driving Adapter (`http::audio::transcriptions`) parses and validates the multipart upload, extracting audio bytes, resolved `AudioFormat`, optional `model`, and optional `language`.
  2. `AudioService::transcribe_bytes` decodes (`decode_wav_mono_f32` / `pcm16_le_to_f32` / `AudioCodec::decode_ogg_opus`) and resamples (`domain::audio::resample_mono`) audio to `16 kHz` mono PCM in a blocking task.
  3. `AudioService::transcribe_bytes` acquires a permit from the bounded STT semaphore (`stt_semaphore.try_acquire_owned()`) and obtains an `EngineLease<dyn SttEngine>` via `ModelService::resolve_stt(model)`.
  4. `SttEngine::transcribe(pcm_16k, language)` (`ParakeetSttEngine` or `WhisperSttEngine`) runs inference and returns `TranscriptResult`; the `EngineLease` and semaphore permit drop on completion.
  5. Driving Adapter returns JSON `{ text, language, duration_ms, segments }`; audio buffer is dropped without writing to disk and transcript text is omitted from `info` logs.
- **Extensions:**
  - `1a.` Body exceeds `32 MiB` -> returns `413 PAYLOAD_TOO_LARGE` JSON envelope.
  - `1b.` Malformed multipart, duplicate audio parts, or unsupported format -> returns `400 VALIDATION_ERROR`.
  - `3a.` STT semaphore saturated -> returns `429 CAPACITY_EXHAUSTED`.
  - `3b.` Requested STT model not registered -> returns `404 NOT_FOUND`.
- **Postconditions:** Caller receives transcript JSON; no audio persisted; transcript text omitted from `info` logs.
- **Requirements:** `FR-audio-01`, `BR-ops-01`, `NFR-02`, `NFR-04`, `NFR-05`, `NFR-07`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::audio
  participant APP as Application: AudioService / ModelService
  participant DOM as Domain: audio::resample_mono
  participant DRV as Driven Adapter: LibOpusCodec / ParakeetSttEngine / WhisperSttEngine

  DA->>APP: transcribe_bytes(audio_bytes, format, model, language)
  opt format == opus
    APP->>DRV: decode_ogg_opus(audio_bytes)
  end
  APP->>DOM: resample_mono(samples, sr, 16000)
  critical acquire STT semaphore & EngineLease
    APP->>APP: stt_semaphore.try_acquire_owned()
    APP->>APP: resolve_stt(model) -> EngineLease
  end
  alt capacity exhausted
    APP-->>DA: 429 CAPACITY_EXHAUSTED
  else permit & lease acquired
    APP->>DRV: transcribe(pcm_16k, language)
    DRV-->>APP: TranscriptResult
    APP-->>DA: 200 JSON { text, language, duration_ms, segments }
  end
```

## UC-audio-02 — Synthesize Speech Statelessly (`POST /v1/audio/speech` & `interprete speak`)

- **Primary actor:** Consumer / Operator
- **Secondary actors:** None
- **Goal:** Synthesize input text into complete audio (`pcm`, `wav`, `opus`) with adaptive silence margins using either an OpenAI-compatible base voice name (e.g. `"M1"` for default `pt-BR` Supertonic 2, any of the 10 Pocket TTS Português built-in voices `default_pt`/`alba`/`announcer`/`bruno`/`rafael`/`diego`/`clara`/`sofia`/`helena`/`luiza`, `"faber"`/`"cadu"` for Piper pt-BR, or `"pm_alex"` for Kokoro-82M) or an inline `VoiceSpec` (SLERP/linear blend, Pocket TTS `reference_audio_b64`, prosody, and radio DSP FX).
- **Level:** User goal
- **Trigger:** Consumer sends `POST /v1/audio/speech` with JSON body `{ model?, voice, input, response_format, speed?, language?, fx? }`, or Operator runs `interprete speak --text ... [--voice ID] [--format wav|pcm|opus] --output <PATH|->`.
- **Preconditions:** Non-empty `input` (`<= 16,384` chars), JSON body within `10 MiB` route limit, valid `VoiceSpec` and `speed`, TTS concurrency slot available.
- **Main success scenario:**
  1. Driving Adapter (`http::audio::speech` or `cli` `run_speak`, defaulting `--voice` to `defaults.tts_voice`) converts `VoiceInput` via `into_spec()` and calls `AudioService::synthesize_speech`.
  2. `AudioService::synthesize_speech` validates non-empty input length (`<= 16,384` chars), `VoiceSpec::validate()`, and optional `speed` override (`0.50..=2.00`).
  3. `AudioService::synthesize_speech` acquires a bounded TTS semaphore permit (`tts_semaphore.try_acquire_owned()`), obtains an `EngineLease<dyn TtsEngine>` via `ModelService::resolve_tts(voice.engine)`, and calls `TtsEngine::synthesize(voice, trimmed, speed, language)` at the engine's native sample rate (`44.1 kHz` Supertonic 2, `24 kHz` Pocket TTS/Kokoro-82M, `22.05 kHz` Piper), releasing the permit and lease before encoding.
  4. In a blocking task, `AudioService` runs `domain::audio::apply_gain_db`, `apply_fx`, `ensure_silence_margins(samples, sample_rate, 250, 120)`, and encodes the complete `pcm`, `wav`, or Ogg `opus` (`AudioCodec::encode_ogg_opus`) payload.
  5. Driving Adapter returns complete audio bytes with `Content-Type` and `Content-Length` (HTTP) or writes audio bytes to `--output PATH` / `stdout` (`--output -`) with status on `stderr` (CLI).
- **Extensions:**
  - `1a.` HTTP body exceeds `10 MiB` -> returns `413 PAYLOAD_TOO_LARGE` JSON envelope; malformed JSON returns `400 VALIDATION_ERROR`.
  - `2a.` Empty/oversized input, invalid `speed`, or invalid `VoiceSpec` (including cross-engine field mismatch) -> returns `400 VALIDATION_ERROR`.
  - `3a.` TTS semaphore saturated -> returns `429 CAPACITY_EXHAUSTED`.
  - `3b.` Target TTS engine not registered -> returns `404 NOT_FOUND`.
- **Postconditions:** Caller receives complete synthesized audio with accurate `Content-Type` and silence margins; zero presets or audio clips are persisted inside `$DATA_DIR`.
- **Requirements:** `FR-audio-02`, `FR-ops-02`, `FR-voices-02`, `BR-voices-01`, `BR-voices-02`, `BR-ops-01`, `NFR-01`, `NFR-04`, `NFR-05`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::audio / cli
  participant APP as Application: AudioService / ModelService
  participant DOM as Domain: voice::VoiceSpec / audio::dsp
  participant DRV as Driven Adapter: TtsEngine / LibOpusCodec

  DA->>APP: synthesize_speech(SpeechRequest)
  APP->>DOM: VoiceSpec::validate()
  alt invalid request, speed, or voice spec
    DOM-->>APP: Err(VALIDATION_ERROR)
    APP-->>DA: 400 VALIDATION_ERROR
  else valid
    critical acquire TTS semaphore & EngineLease
      APP->>APP: tts_semaphore.try_acquire_owned()
      APP->>APP: resolve_tts(voice.engine) -> EngineLease
    end
    alt capacity exhausted
      APP-->>DA: 429 CAPACITY_EXHAUSTED
    else permit & lease acquired
      APP->>DRV: synthesize(voice_spec, trimmed, speed, language)
      DRV-->>APP: SynthesisOutput (native sample rate)
      APP->>DOM: apply_gain_db() / apply_fx() / ensure_silence_margins(250, 120)
      opt response_format == opus
        APP->>DRV: encode_ogg_opus(samples, sample_rate)
      end
      APP-->>DA: complete audio bytes (Content-Type + Content-Length)
    end
  end
```
