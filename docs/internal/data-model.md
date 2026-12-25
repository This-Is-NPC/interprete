# Data Model

## Entities & Ownership

### 1. `VoiceSpec`, `VoiceInput`, & `BaseVoiceInfo`
- **Owner:** `Domain` (`src/domain/voice.rs`), strictly stateless (in-memory per request or session; never persisted to disk).
- **`VoiceInput`:** Untagged union accepting either an OpenAI-compatible base voice name (`"M1"`, `"default_pt"`, `"faber"`, `"pm_alex"`) or an inline `VoiceSpec` object.
- **`VoiceSpec` fields:**
  - `engine`: `TtsEngineKind` (`supertonic` | `kokoro` | `pocket_tts` | `piper`, defaults to `supertonic`; default `VoiceSpec` uses `"M1"`)
  - `voice`: `Option<String>` (single base voice identifier)
  - `blend`: `Option<VoiceBlend>` (`method: slerp | linear`, `components: Vec<{ voice, weight }>`, 1..=4 items, finite weights > 0)
  - `reference_audio_b64`: `Option<String>` (inline base64-encoded WAV reference clip for zero-shot Pocket TTS cloning; decoded up to `5 MiB`, duration `1.0..=30.0 s`)
  - `prosody`: `ProsodyConfig` (`speed: 0.50..=2.00`, `gain_db: -12.0..=12.0`)
  - `fx`: `FxConfig` (`profile: none | codec_subtle | codec_tactical`)
- **`BaseVoiceInfo` fields:** read-only descriptor `{ id, engine, language }` returned by `GET /v1/voices` and `interprete voices list`.
- **Invariants:**
  - `prosody.speed` is finite and within `0.50..=2.00`; `prosody.gain_db` is finite and within `-12.0..=12.0`.
  - `voice` and `reference_audio_b64`, when supplied, must be non-empty/non-whitespace.
  - `blend.components` has `1..=4` non-empty voices with positive finite weights.
  - Engine compatibility (cross-engine fields are rejected with `VALIDATION_ERROR`):
    - `supertonic` and `kokoro` require `voice` or `blend`, and reject `reference_audio_b64`.
    - `pocket_tts` requires `reference_audio_b64` or `voice`, and rejects `blend`.
    - `piper` rejects both `blend` and `reference_audio_b64`.
  - Zero voice presets or caller audio clips are persisted under `$DATA_DIR`.

### 2. Pocket TTS Built-In Speaker Cache (Privacy-Scoped)
- **Owner:** `Driven Adapter` (`src/adapters/driven/tts_pocket/`), ephemeral in-memory LRU cache (`SpeakerEmbeddingCache`, default capacity `32`).
- **Invariants:**
  - Scoped strictly to built-in model-directory voices (`default_pt`, `alba`, `announcer`, `bruno`, `rafael`, `diego`, `clara`, `sofia`, `helena`, `luiza`, etc.); caller-supplied inline `reference_audio_b64` audio and its Mimi conditioning embeddings are never retained in the shared cache.
  - Never persisted to disk and cleared completely on `unload()`.

### 3. `ModelManifest`, `ModelRecord`, & `EngineLease`
- **Owner:** `Domain` (`src/domain/model.rs`) for catalog schemas; `Application` (`src/application/model_service.rs`) for `EngineLease<T>` and lifecycle state; `Driven Adapter` (`src/adapters/driven/model_cache.rs`) for `$DATA_DIR/models/<id>/` files.
- **Fields:** `ModelManifest` carries `id`, `name`, `kind` (`stt` | `tts` | `vad`), `engine`, `license`, `size_mb`, `languages`, `artifacts: Vec<{ filename, url, sha256 }>`; `ModelRecord` adds live `installed` and lock-free `loaded` flags. Built-in STT models are `parakeet-tdt-0.6b-v3-int8` and `whisper-small-int8`; TTS models are `supertonic-2-onnx`, `pocket-tts-onnx`, `piper-pt-br-faber`, and `kokoro-82m-onnx`; VAD is `silero-vad`.
- **`EngineLease<T>`:** RAII usage guard holding `Arc<T>`, `model_id`, and shared usage table `{ active, last_used }`. Acquiring a lease increments `active` and updates `last_used`; dropping the lease decrements `active` and refreshes `last_used`.
- **Invariants:**
  - `model_id` is `1..=128` ASCII `[a-zA-Z0-9._-]` characters and neither `.` nor `..`; artifact filenames are relative paths with normal components only.
  - Every downloaded artifact must be fetched over HTTPS within bounded download size limits, carry a non-placeholder 64-char hex SHA-256 digest, stream into a unique temporary `.part` file guarded by `TempFileGuard`, and match its pinned digest before atomic rename into `$DATA_DIR/models/<id>/`.
  - Temporary `.part` files are removed automatically on error, cancellation, or checksum mismatch.
  - Models with `active > 0` leases are never evicted by `evict_idle()` and reject `remove()` with `CAPACITY_EXHAUSTED`.

### 4. `RealtimeSession`
- **Owner:** `Application` (`src/application/realtime_service.rs`), ephemeral in-memory per WebSocket connection (capped at `16` concurrent sessions).
- **Fields:** negotiated `input_format` (`pcm16` | `opus`), `output_format` (`pcm16` | `opus`), active `stt_model`, active `VoiceSpec`, `language`, `VadConfig` (`enabled`, `threshold` in `(0.0, 1.0]`, `silence_ms` in `10..=10_000`), per-session `OpusStreamDecoder` (when `input_format == opus`), per-session `VadStream` paired with `EngineLease<dyn VadEngine>`, bounded `16 kHz` PCM `speech_buffer` (max `60 s` / `960,000` samples), `SentenceChunker` with bounded `8,192`-character text buffer, and `ActiveUtterance` running in a spawned task with per-utterance `OpusStreamEncoder` (when `output_format == opus`), `UtteranceMetrics`, and `CancellationToken`.
- **Invariants:**
  - Zero microphone or synthesized audio is written to disk.
  - VAD LSTM/context state and Opus decoder state are isolated per session (`VadStream` drops before its `EngineLease<dyn VadEngine>`).
  - Cancelling an utterance cancels its `CancellationToken`, aborts the worker task immediately, and drops pending audio frames.
