# Requirements Catalog

All requirements are sourced from [spec.md](../../spec.md) and owner kickoff decisions.

## Functional Requirements

| ID | Statement | Enforced in | Test |
| --- | --- | --- | --- |
| `FR-ops-01` | The daemon shall expose `GET /health`, `GET /v1/capabilities`, and `GET /v1/models` reporting liveness, loaded engines, active sessions, RSS memory, and installed models. | `src/adapters/driving/http/system.rs`, `src/application/health_service.rs` | `tests/http_api.rs` |
| `FR-ops-02` | The CLI shall provide `serve`, `models` (`list`, `pull`, `remove`), `voices` (`list`, `preview`, `create`), and `doctor` commands. | `src/adapters/driving/cli.rs` | `tests/cli_smoke.rs` |
| `FR-models-01` | The service shall list, download, verify SHA-256 checksums, and remove STT, TTS, and VAD models on demand without checking weights into git. | `src/application/model_service.rs`, `src/adapters/driven/model_cache.rs` | `src/adapters/driven/model_cache.rs` |
| `FR-models-02` | Models shall load lazily on first use (or at startup when configured in `preload`) and evict automatically after `idle_unload_secs` of inactivity. | `src/application/model_service.rs` | `src/application/model_service.rs` |
| `FR-voices-01` | The service shall provide CRUD endpoints (`/v1/voices`, `/v1/voices/:id`) for TOML voice presets with bundled read-only `pt-BR` and `en-US` factory archetypes. | `src/application/voice_service.rs`, `src/adapters/driven/fs_voice_store.rs`, `src/adapters/driving/http/voices.rs` | `tests/http_api.rs` |
| `FR-voices-02` | The voice engine shall support SLERP and linear vector blending across 2–4 Kokoro base voice embeddings and prosody/FX parameters. | `src/domain/voice.rs`, `src/adapters/driven/tts_kokoro.rs` | `src/domain/voice.rs` |
| `FR-voices-03` | The service shall support ephemeral voice audition via `POST /v1/voices/preview` without persisting the preset. | `src/application/voice_service.rs`, `src/adapters/driving/http/voices.rs` | `tests/http_api.rs` |
| `FR-voices-04` | The service shall accept reference audio clips (WAV/PCM) for Pocket TTS voice presets, validating format, size (`<= 5 MiB`), duration (`1–30 s`), and path safety, and caching extracted embeddings. | `src/domain/voice.rs`, `src/adapters/driven/fs_voice_store.rs`, `src/adapters/driven/tts_pocket.rs` | `tests/http_api.rs` |
| `FR-audio-01` | The service shall expose OpenAI-compatible `POST /v1/audio/transcriptions` accepting multipart audio (`wav`, `pcm`, `opus`) and returning `{ text, language, duration_ms, segments }`. | `src/application/audio_service.rs`, `src/adapters/driving/http/audio.rs` | `tests/http_api.rs` |
| `FR-audio-02` | The service shall expose OpenAI-compatible `POST /v1/audio/speech` returning chunked streaming audio in `pcm`, `wav`, or `opus` with optional `speed`, `language`, and `fx` (`none`, `codec_subtle`, `codec_tactical`). | `src/application/audio_service.rs`, `src/adapters/driving/http/audio.rs`, `src/domain/audio.rs` | `tests/http_api.rs` |
| `FR-realtime-01` | The service shall expose `WS /v1/realtime` multiplexing JSON control frames and binary audio frames in both `pcm16` and `opus` formats from launch. | `src/application/realtime_service.rs`, `src/adapters/driving/http/realtime.rs`, `src/adapters/driven/opus_codec.rs` | `tests/realtime_ws.rs` |
| `FR-realtime-02` | `WS /v1/realtime` shall support Silero VAD speech start/end detection, push-to-talk `stt.commit`, incremental `tts.speak` sentence streaming, and immediate `tts.cancel` barge-in. | `src/application/realtime_service.rs`, `src/domain/audio.rs` | `tests/realtime_ws.rs` |

## Business Rules

| ID | Statement | Enforced in | Test |
| --- | --- | --- | --- |
| `BR-voices-01` | Factory voice presets are immutable; attempts to modify or delete them shall be rejected. | `src/application/voice_service.rs` | `tests/http_api.rs` |
| `BR-voices-02` | Prosody speed must stay within `[0.50, 2.00]` and gain within `[-12.0, +12.0]` dB. | `src/domain/voice.rs` | `src/domain/voice.rs` |
| `BR-ops-01` | Saturated STT or TTS concurrency pools shall fail fast with `CAPACITY_EXHAUSTED` rather than queuing unbounded memory. | `src/application/audio_service.rs` | `src/application/audio_service.rs` |

## Non-Functional Requirements

| ID | Category | Statement | Enforced in | Test |
| --- | --- | --- | --- | --- |
| `NFR-01` | performance | TTS Time-To-First-Audio (TTFA) shall stay under `400 ms` on a modern 4-core CPU for the first sentence chunk. | `src/domain/audio.rs`, `src/application/realtime_service.rs` | Benchmark pending (`G-01`) |
| `NFR-02` | performance | STT latency from end-of-speech to `stt.final` shall stay under `350 ms` for utterances under 15 s on Parakeet INT8. | `src/adapters/driven/stt_parakeet.rs` | Benchmark pending (`G-01`) |
| `NFR-03` | performance | Barge-in cancellation (`tts.cancel`) shall halt audio emission within `50 ms`. | `src/application/realtime_service.rs` | `tests/realtime_ws.rs` |
| `NFR-04` | privacy | Inference shall execute 100% offline after model download with zero telemetry and no disk persistence of microphone or synthesized audio. | `src/application/audio_service.rs`, `src/application/realtime_service.rs` | `tests/realtime_ws.rs` |
| `NFR-05` | security | The server shall bind to a Unix domain socket or loopback TCP by default and refuse non-loopback TCP binds unless Bearer token authentication is configured. | `src/composition/config.rs`, `src/adapters/driving/http/auth.rs` | `tests/http_api.rs` |
| `NFR-06` | security | All model downloads shall verify SHA-256 digests and all reference uploads shall block path traversal and enforce size/duration bounds. | `src/adapters/driven/model_cache.rs`, `src/adapters/driven/fs_voice_store.rs` | `tests/http_api.rs` |
| `NFR-07` | auditability | Structured JSON logs (`tracing`) shall emit latency/RTF metrics while never logging user transcript content at `info` level. | `src/composition/app.rs`, `src/application/audio_service.rs` | `src/application/audio_service.rs` |
