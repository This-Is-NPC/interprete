# Architecture

## Architectural Style

**Hexagonal Architecture (Ports and Adapters)** — Alistair Cockburn, *Hexagonal Architecture*, 2005.

Dependency rule: dependencies point strictly inward toward `Domain`. `Driving Adapter` and `Driven Adapter` never depend on each other; `Composition` wires concrete adapters to `Application` ports.

<!-- ROLES: Driving Adapter, Application, Domain, Driven Adapter, Composition -->

## Declared Roles (Reference Order)

1. **Driving Adapter** — Inbound transport and user interfaces (HTTP/Axum handlers, WebSocket protocol handler, CLI definitions). Translates transport payloads into application commands, enforces HTTP security/body-limit/signal-shutdown boundaries, and maps domain/application errors to HTTP/WS/CLI responses.
2. **Application** — Use-case orchestration, concurrency/lifecycle coordination (`EngineLease`, semaphores), and port trait definitions (`SttEngine`, `TtsEngine`, `VadEngine`, `VadStream`, `ModelRepository`, `AudioCodec`, `OpusStreamDecoder`, `OpusStreamEncoder`, `SystemDiagnostics`).
3. **Domain** — Pure business rules, schemas, invariants, DSP/audio math (`VoiceSpec`/`VoiceInput` validation, SLERP/linear vector blending, sentence chunker, silence-margin padding, WSOLA time scaling, radio DSP filter, format/validation rules, protocol types). Zero I/O or network dependencies.
4. **Driven Adapter** — Outbound infrastructure implementations: HTTPS/SHA-256 model cache, `ort` ONNX Runtime loader and `LocalSystemDiagnostics`, ONNX engines (Silero VAD, Supertonic 2, Pocket TTS Português INT8, Piper pt-BR, Kokoro-82M, Parakeet TDT, Whisper Small INT8), shared `.npy`/TTS helpers, and stateful `libopus` streaming/Ogg codec.
5. **Composition** — Startup configuration loading (`config.toml` + env + CLI), dependency injection (`AppContainer`), server target validation, shutdown `CancellationToken` ownership, startup preload validation, and idle eviction background loop.

## Module-to-Role Map

| Module | Role | Responsibility |
| --- | --- | --- |
| `src/adapters/driving/http/` | Driving Adapter | Axum routes (`GET /` offline playground with `CSP`/`X-Frame-Options`/`nosniff`, `/health`, `/v1/capabilities`, `/v1/models`, `POST /v1/models/{id}/pull`, read-only `/v1/voices`, `/v1/audio/*`, `WS /v1/realtime`), Bearer auth + loopback `Host`/`Origin` middleware (`auth.rs`), per-route body limits, structured JSON errors (`error.rs`), Unix (`0o700` dir / `0o600` socket) & TCP servers with `SIGINT`/`SIGTERM` graceful shutdown (`mod.rs`) |
| `src/adapters/driving/cli.rs` | Driving Adapter | `clap` CLI definitions (`serve`, `models`, `voices`, `speak`, `doctor`, `bench`) |
| `src/application/ports.rs` | Application | Port traits (`SttEngine`, `TtsEngine`, `VadEngine`, `VadStream`, `ModelRepository`, `AudioCodec`, `OpusStreamDecoder`, `OpusStreamEncoder`, `SystemDiagnostics`) |
| `src/application/audio_service.rs` | Application | Batch transcription, stateless speech synthesis (`ensure_silence_margins`), sentence PCM synthesis, read-only base voice listing, STT/TTS concurrency semaphores |
| `src/application/model_service.rs` | Application | Model catalog, per-model async-locked SHA-256 pull/remove, startup preload validation, base voice aggregation, `EngineLease` active-use tracking, lazy load & idle eviction |
| `src/application/realtime_service.rs` | Application | Full-duplex `WS /v1/realtime` session loop, per-session `VadStream` & `OpusStreamDecoder`, concurrent per-utterance worker task with `OpusStreamEncoder` & `CancellationToken` barge-in |
| `src/application/health_service.rs` | Application | `/health`, `/v1/capabilities`, `/v1/models`, `doctor` diagnostics via `SystemDiagnostics` |
| `src/domain/voice.rs` | Domain | `VoiceSpec`, `VoiceInput`, `BaseVoiceInfo`, `VoiceFilter`, cross-engine validation, SLERP/linear blending, `builtin_base_voices` |
| `src/domain/audio.rs` | Domain | `AudioFormat`, `RealtimeAudioFormat`, WAV codec, resampling, `ensure_silence_margins`, `time_scale_wsola`, Codec radio DSP, `SentenceChunker`, `split_sentences_clean` |
| `src/domain/model.rs` | Domain | `ModelManifest`, `ModelRecord`, `ModelKind`, `ModelEngine`, built-in catalog metadata |
| `src/domain/realtime.rs` | Domain | `ClientEvent`, `ServerEvent`, and `VadConfig` WebSocket protocol messages |
| `src/domain/error.rs` | Domain | Typed error taxonomy and machine-readable error codes |
| `src/adapters/driven/model_cache.rs` | Driven Adapter | `$DATA_DIR/models/` storage, HTTPS-only streaming download with size caps, unique `.part` temp files (`TempFileGuard`), SHA-256 verification, atomic rename |
| `src/adapters/driven/npy.rs` | Driven Adapter | Safe pure-Rust NumPy `.npy` (v1/v2/v3) `float32` tensor parser with checked bounds and finite-value validation |
| `src/adapters/driven/tts_common.rs` | Driven Adapter | Shared voice-name/speed validation, PCM sanitization, and bounded `espeak-ng` phonemizer |
| `src/adapters/driven/opus_codec.rs` | Driven Adapter | `libopus` `AudioCodec`, stateful `LibOpusStreamDecoder` (`OpusStreamDecoder`), `LibOpusStreamEncoder` (`OpusStreamEncoder`), CRC-verified Ogg/Opus framing with decompression cap |
| `src/adapters/driven/ort_runtime.rs` | Driven Adapter | Dynamic `ort` ONNX Runtime loader, dylib discovery (standard/multiarch paths + `~/.cache/uv`), CPU session builder, and `LocalSystemDiagnostics` (`SystemDiagnostics`) |
| `src/adapters/driven/vad_silero.rs` | Driven Adapter | Silero VAD v5 ONNX `VadEngine` and per-session `SileroVadStream` (`VadStream`) |
| `src/adapters/driven/tts_supertonic.rs` | Driven Adapter | Supertonic 2 Multilingual 44.1 kHz ONNX `TtsEngine` (default `pt-BR`, voices `M1`–`M5` / `F1`–`F5`, SLERP/linear style blending) |
| `src/adapters/driven/kokoro_g2p/` | Driven Adapter | Kokoro-82M `.npz`/`.npy` voice bank parser and `pt-BR`/`en-US` G2P tokenizer submodules |
| `src/adapters/driven/tts_kokoro.rs` | Driven Adapter | Kokoro-82M ONNX `TtsEngine` with SLERP/linear voice blending |
| `src/adapters/driven/pocket_tokenizer.rs` | Driven Adapter | Pure-Rust SentencePiece `tokenizer.model` protobuf reader and Viterbi tokenizer |
| `src/adapters/driven/tts_pocket/` | Driven Adapter | Pocket TTS Português INT8 ONNX `TtsEngine` and submodules (10 built-in `pt-BR` voices + inline `reference_audio_b64` zero-shot conditioning) |
| `src/adapters/driven/tts_piper.rs` | Driven Adapter | Piper pt-BR ONNX `TtsEngine` (`faber` and `cadu` medium voices, per-voice session mutex) |
| `src/adapters/driven/parakeet_mel.rs` | Driven Adapter | Pure-Rust NeMo 128-bin log-mel extractor, `vocab.txt` loader, and TDT detokenizer |
| `src/adapters/driven/stt_parakeet.rs` | Driven Adapter | Parakeet TDT 0.6B v3 INT8 `SttEngine` (`ParakeetSttEngine`) |
| `src/adapters/driven/stt_whisper.rs` | Driven Adapter | Whisper Small INT8 ONNX `SttEngine` (`WhisperSttEngine`, `whisper-small-int8`) |
| `scripts/bench` | Driving Adapter | `mise run bench` entrypoint running `interprete bench` CPU latency and RTF verification across installed ONNX engines |
| `src/composition/config.rs` | Composition | Config loading, XDG/fallback path resolution, strict env/token validation, non-loopback auth guard |
| `src/composition/app.rs` | Composition | `AppContainer` dependency wiring, shared shutdown `CancellationToken`, WebSocket semaphore, and idle eviction loop |
| `src/main.rs` | Composition / Driving Adapter | Binary entry point, CLI subcommand dispatch, `AppContainer` setup, startup preload, server launch, and shutdown coordination |

## Concurrency, Locks, and Graceful Shutdown

- **STT, TTS, and WebSocket Semaphores:** `tokio::sync::Semaphore` bounds `max_stt_concurrency`, `max_tts_concurrency` (`AudioService`), and `MAX_CONCURRENT_WS_SESSIONS` (`16`, `AppContainer` / `http::realtime`). `try_acquire_owned()` fails fast with `CAPACITY_EXHAUSTED` when saturated.
- **Lock-Free Load Status (`AtomicBool`):** Engine adapters maintain an `AtomicBool` (`Acquire`/`Release`) updated on session load and unload so `is_loaded()` (queried by `/health`, `/v1/models`, and `ModelService`) never contends with inference session mutexes.
- **`EngineLease` & Per-Model Lifecycle Locks:** `ModelService` serializes lifecycle operations (`pull`, `remove`, `preload_installed`, `resolve_*`, `evict_idle`) per `model_id` using `HashMap<String, Arc<tokio::sync::Mutex<()>>>` and tracks `{ active, last_used }` under a short-lived `std::sync::Mutex`. Every `resolve_*` returns an `EngineLease<T>` that increments `active` and decrements/refreshes `last_used` on `Drop`, preventing idle eviction or model removal while an engine or `VadStream` is in use.
- **Per-Voice Piper Session Mutex:** `PiperTtsEngine` holds a map of per-voice mutexes (`HashMap<String, Arc<Mutex<LoadedPiperVoice>>>`) so distinct Piper voices (`faber`, `cadu`) synthesize without blocking each other on a single engine lock.
- **Per-Session Realtime Isolation & Barge-In:** Each `RealtimeSession` owns an isolated `VadStream` (backed by an `EngineLease<dyn VadEngine>`) and optional `OpusStreamDecoder`. Each active `tts.speak` utterance runs in a spawned worker task (`run_utterance_worker`) with its own `CancellationToken` and optional `OpusStreamEncoder`; `tts.cancel` or VAD speech start cancels the token and aborts the task immediately, emitting `tts.cancelled`.
- **Graceful Shutdown Ownership:** `AppContainer` (`src/composition/app.rs`) creates and shares a root `CancellationToken` (`shutdown`) across `HttpState`, the idle eviction task (`spawn_idle_eviction`), and `WS /v1/realtime` loops. `src/adapters/driving/http/mod.rs` (`serve_tcp`, `serve_unix`, `shutdown_signal`) traps `SIGINT`/`SIGTERM`, cancels the shared token, gracefully drains HTTP/WebSocket connections (sending close frames and unlinking the Unix socket file), and `src/main.rs` cancels and awaits the idle eviction task (bounded by a 2 s timeout).

## Adding a New Engine or Resource

1. Define/extend the domain types in `src/domain/`.
2. Implement the corresponding port trait in `src/adapters/driven/`.
3. Register the engine/model manifest in `src/domain/model.rs` and wire it in `src/composition/app.rs`.
4. Update `docs/internal/requirements.md`, `docs/internal/use-cases/`, and `docs/gaps.md`.
