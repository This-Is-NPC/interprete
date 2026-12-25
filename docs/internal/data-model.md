# Data Model

## Entities & Ownership

### 1. `VoiceSpec`, `VoiceInput`, & `BaseVoiceInfo`
- **Owner:** `Domain` (`src/domain/voice.rs`), strictly stateless (in-memory per request or session; never persisted to disk).
- **`VoiceInput`:** Untagged union accepting either an OpenAI-compatible base voice name (`"pm_alex"`) or an inline `VoiceSpec` object.
- **`VoiceSpec` fields:**
  - `engine`: `TtsEngineKind` (`kokoro` | `pocket_tts` | `piper`, defaults to `kokoro`)
  - `voice`: `Option<String>` (single base voice identifier)
  - `blend`: `Option<VoiceBlend>` (`method: slerp | linear`, `components: Vec<{ voice, weight }>`, 1..=4 items, finite weights > 0)
  - `reference_audio_b64`: `Option<String>` (inline base64-encoded WAV reference clip for zero-shot Pocket TTS cloning)
  - `prosody`: `ProsodyConfig` (`speed: 0.50..=2.00`, `gain_db: -12.0..=12.0`)
  - `fx`: `FxConfig` (`profile: none | codec_subtle | codec_tactical`)
- **`BaseVoiceInfo` fields:** read-only descriptor `{ id, engine, language }` returned by `GET /v1/voices` and `interprete voices list`.
- **Invariants:**
  - `prosody.speed` is finite and within `0.50..=2.00`; `prosody.gain_db` is finite and within `-12.0..=12.0`.
  - `blend.components` has `1..=4` non-empty voices with positive finite weights.
  - `kokoro` requires `voice` or `blend`; `pocket_tts` requires `reference_audio_b64` or `voice`.
  - Zero voice presets or audio clips are persisted under `$DATA_DIR`.

### 2. `ModelManifest` & `ModelRecord`
- **Owner:** `Domain` (`src/domain/model.rs`), managed by `ModelService` and `FsModelCache` (`$DATA_DIR/models/<id>/`).
- **Fields:** `id`, `name`, `kind` (`stt` | `tts` | `vad`), `engine`, `license`, `size_mb`, `languages`, `artifacts: Vec<{ filename, url, sha256 }>`; `ModelRecord` adds live `installed` and `loaded` flags.
- **Invariants:**
  - Every downloaded artifact must carry a non-placeholder pinned SHA-256 digest and match its declared lowercase hex `sha256` before moving atomically into `$DATA_DIR/models/<id>/`.
  - Unverified temporary `.part` files are deleted on checksum mismatch.

### 3. `RealtimeSession`
- **Owner:** `Application` (`src/application/realtime_service.rs`), ephemeral in-memory per WebSocket connection.
- **Fields:** negotiated `input_format` (`pcm16` | `opus`), `output_format` (`pcm16` | `opus`), active `stt_model`, active `VoiceSpec`, `language`, `VadConfig` (`enabled`, `threshold`, `silence_ms`), incoming `16 kHz` PCM `speech_buffer`, `SentenceChunker`, and `ActiveUtterance` with `CancellationToken`.
- **Invariants:**
  - Zero microphone or synthesized audio is written to disk.
  - Cancelling an utterance aborts synthesis and drops pending audio frames.
