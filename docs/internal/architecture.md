# Architecture

## Architectural Style

**Hexagonal Architecture (Ports and Adapters)** — Alistair Cockburn, *Hexagonal Architecture*, 2005.

Dependency rule: dependencies point strictly inward toward `Domain`. `Driving Adapter` and `Driven Adapter` never depend on each other; `Composition` wires concrete adapters to `Application` ports.

<!-- ROLES: Driving Adapter, Application, Domain, Driven Adapter, Composition -->

## Declared Roles (Reference Order)

1. **Driving Adapter** — Inbound transport and user interfaces (HTTP/Axum handlers, WebSocket protocol handler, CLI commands). Translates transport payloads into application commands and maps domain/application errors to HTTP/WS/CLI responses.
2. **Application** — Use-case orchestration, concurrency/lifecycle coordination, and port trait definitions (`SttEngine`, `TtsEngine`, `VadEngine`, `VoicePresetStore`, `ModelRepository`, `AudioCodec`).
3. **Domain** — Pure business rules, schemas, invariants, DSP/audio math (SLERP vector blending, sentence chunker, radio DSP filter, format/validation rules, protocol types). Zero I/O or network dependencies.
4. **Driven Adapter** — Outbound infrastructure implementations: filesystem TOML voice store, HTTP/SHA-256 model cache, `ort` ONNX Runtime engines (Silero VAD, Kokoro-82M, Pocket TTS, Parakeet TDT), and `libopus` codec.
5. **Composition** — Startup configuration loading (`config.toml` + env + CLI), dependency injection, server socket/TCP binding, auth middleware wiring, and idle eviction background loop.

## Module-to-Role Map

| Module | Role | Responsibility |
| --- | --- | --- |
| `src/adapters/driving/http/` | Driving Adapter | Axum routes (`/health`, `/v1/*`, `WS /v1/realtime`), Bearer auth middleware, Unix/TCP server |
| `src/adapters/driving/cli.rs` | Driving Adapter | `clap` CLI (`serve`, `models`, `voices`, `doctor`) |
| `src/application/ports.rs` | Application | Port traits (`SttEngine`, `TtsEngine`, `VadEngine`, `VoicePresetStore`, `ModelRepository`, `AudioCodec`) |
| `src/application/audio_service.rs` | Application | Batch transcription & streaming speech synthesis orchestration, concurrency semaphores |
| `src/application/voice_service.rs` | Application | Voice preset CRUD, factory immutability, ephemeral audition |
| `src/application/model_service.rs` | Application | Model catalog, SHA-256 pull/remove, lazy load & idle eviction |
| `src/application/realtime_service.rs` | Application | Full-duplex `WS /v1/realtime` session loop, VAD endpointing, sentence streaming, barge-in cancellation |
| `src/application/health_service.rs` | Application | `/health`, `/v1/capabilities`, `/v1/models`, `doctor` diagnostics |
| `src/domain/voice.rs` | Domain | `VoicePreset`, TOML schema, validation, SLERP/linear blending, factory presets |
| `src/domain/audio.rs` | Domain | `AudioFormat`, resampling, WAV codec, Codec radio DSP, sentence chunker |
| `src/domain/model.rs` | Domain | `ModelManifest`, `ModelKind`, `ModelStatus`, built-in catalog metadata |
| `src/domain/realtime.rs` | Domain | `ClientEvent` and `ServerEvent` WebSocket protocol messages |
| `src/domain/error.rs` | Domain | Typed error taxonomy and machine-readable error codes |
| `src/adapters/driven/fs_voice_store.rs` | Driven Adapter | Filesystem `$DATA_DIR/voices/*.toml` & reference clip storage |
| `src/adapters/driven/model_cache.rs` | Driven Adapter | `$DATA_DIR/models/` storage, HTTP artifact download, SHA-256 verification |
| `src/adapters/driven/opus_codec.rs` | Driven Adapter | `libopus` PCM16 <-> Opus packet & Ogg/Opus framing |
| `src/adapters/driven/ort_runtime.rs` | Driven Adapter | Dynamic `ort` ONNX Runtime loader and CPU session builder |
| `src/adapters/driven/vad_silero.rs` | Driven Adapter | Silero VAD ONNX `VadEngine` implementation |
| `src/adapters/driven/tts_kokoro.rs` | Driven Adapter | Kokoro-82M ONNX `TtsEngine` with SLERP/linear voice blending |
| `src/adapters/driven/tts_pocket.rs` | Driven Adapter | Pocket TTS ONNX `TtsEngine` with zero-shot reference embedding cache |
| `src/adapters/driven/stt_parakeet.rs` | Driven Adapter | Parakeet TDT 0.6B v3 INT8 `SttEngine` |
| `src/composition/config.rs` | Composition | Config loading, XDG defaults, non-loopback auth guard |
| `src/composition/app.rs` | Composition | Application container wiring and graceful shutdown |

## Concurrency, Locks, and Events

- **STT/TTS Concurrency:** `tokio::sync::Semaphore` per engine class (`max_stt_concurrency`, `max_tts_concurrency`). `try_acquire_owned()` returns `CAPACITY_EXHAUSTED` immediately when saturated.
- **Model Lifecycle Lock:** `tokio::sync::RwLock` guarding loaded engine session handles and last-used timestamps; periodic background task evicts idle sessions after `idle_unload_secs`.
- **Barge-In Cancellation:** Each active `tts.speak` utterance carries a `tokio_util::sync::CancellationToken`; `tts.cancel` cancels the token immediately and drops queued audio chunks.

## Adding a New Engine or Resource

1. Define/extend the domain types in `src/domain/`.
2. Implement the corresponding port trait in `src/adapters/driven/`.
3. Register the engine/model manifest in `src/domain/model.rs` and wire it in `src/composition/app.rs`.
4. Update `docs/internal/requirements.md`, `docs/internal/use-cases/`, and `docs/gaps.md`.
