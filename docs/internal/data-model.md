# Data Model

## Entities & Ownership

### 1. `VoicePreset`
- **Owner:** `Domain` (`src/domain/voice.rs`), persisted by `FsVoicePresetStore` (`$DATA_DIR/voices/<id>.toml`).
- **Fields:**
  - `id`: `String` (`^[a-z0-9][a-z0-9_-]{0,63}$`, unique across factory and user presets)
  - `name`: `String` (1..=120 chars)
  - `description`: `String`
  - `language`: `String` (BCP-47 tag, e.g. `pt-BR`, `en-US`)
  - `tags`: `Vec<String>`
  - `engine`: `TtsEngineKind` (`kokoro` | `pocket_tts` | `piper`)
  - `blend`: `Option<VoiceBlend>` (`method: slerp | linear`, `components: Vec<{ voice, weight }>`, 1..=4 items, weights > 0)
  - `reference`: `Option<VoiceReference>` (`audio_path`, `embedding_cache`)
  - `prosody`: `{ speed: 0.50..=2.00, gain_db: -12.0..=12.0 }`
  - `fx`: `{ profile: none | codec_subtle | codec_tactical }`
  - `source`: `PresetSource` (`factory` | `user`, derived at load time)
- **Invariants:**
  - Factory presets are read-only; `PATCH`/`DELETE` return `FORBIDDEN` (`FACTORY_PRESET_IMMUTABLE`).
  - `id` never contains path separators or `..`.
  - Reference audio files live strictly inside `$DATA_DIR/refs/`, max `5 MiB`, duration `1.0..=30.0 s`.

### 2. `ModelManifest` & `ModelState`
- **Owner:** `Domain` (`src/domain/model.rs`), managed by `ModelService` and `FsModelCache` (`$DATA_DIR/models/<id>/`).
- **Fields:** `id`, `name`, `kind` (`stt` | `tts` | `vad`), `engine`, `license`, `size_bytes`, `languages`, `artifacts: Vec<{ filename, url, sha256 }>`.
- **Invariants:**
  - Every downloaded artifact must match its declared lowercase hex `sha256` before moving atomically into `$DATA_DIR/models/<id>/`.
  - Unverified temporary files are deleted on checksum mismatch.

### 3. `RealtimeSession`
- **Owner:** `Application` (`src/application/realtime_service.rs`), ephemeral in-memory per WebSocket connection.
- **Fields:** negotiated `input_format` (`pcm16` | `opus`), `output_format` (`pcm16` | `opus`), active `stt_model`, `voice`, `language`, `vad` config (`enabled`, `threshold`, `silence_ms`), incoming PCM ring buffer, active `CancellationToken` per utterance.
- **Invariants:**
  - Zero microphone or synthesized audio is written to disk.
  - Cancelling an utterance aborts synthesis and drops pending audio frames.
