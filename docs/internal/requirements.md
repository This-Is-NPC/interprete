# Requirements Catalog

All requirements are sourced from owner specifications and architecture decisions.

## Functional Requirements

| ID | Statement | Enforced in | Test |
| --- | --- | --- | --- |
| `FR-ops-01` | The daemon shall expose the offline web playground (`GET /`), `GET /health`, `GET /v1/capabilities`, and `GET /v1/models` reporting liveness, loaded engines, active sessions, RSS memory, and installed models. | `src/adapters/driving/http/playground.rs`, `src/adapters/driving/http/system.rs`, `src/application/health_service.rs` | `tests/http_api.rs` |
| `FR-ops-02` | The CLI shall provide `serve`, `models` (`list`, `pull`, `remove`), `voices` (`list`), `speak`, and `doctor` commands. | `src/adapters/driving/cli.rs`, `src/main.rs` | `tests/cli_smoke.rs` |
| `FR-models-01` | The service shall list, download (via CLI or `POST /v1/models/{id}/pull`), verify SHA-256 checksums, and remove STT, TTS, and VAD models on demand without checking weights into git. | `src/adapters/driving/http/system.rs`, `src/application/model_service.rs`, `src/adapters/driven/model_cache.rs` | `src/adapters/driven/model_cache.rs`, `tests/http_api.rs` |
| `FR-models-02` | Models shall load lazily on first use and evict automatically after `idle_unload_secs` of inactivity. | `src/application/model_service.rs` | `src/application/model_service.rs` |
| `FR-voices-01` | The service shall expose read-only `GET /v1/voices` and `interprete voices list` returning built-in base voices across all TTS engines (`supertonic`, `pocket_tts`, `piper`, `kokoro`) filterable by `language` and `engine`. | `src/adapters/driving/http/voices.rs`, `src/application/model_service.rs` | `tests/http_api.rs`, `tests/cli_smoke.rs` |
| `FR-voices-02` | The voice domain and TTS engines shall accept stateless inline `VoiceSpec` (or base voice string via `VoiceInput`) supporting Supertonic 2 (`M1`–`M5`/`F1`–`F5`, default `pt-BR`) and Kokoro-82M SLERP/linear vector blending across 1–4 base voices, Pocket TTS Português INT8 (`default_pt` and inline `reference_audio_b64` cloning), Piper pt-BR (`faber`, `cadu`), prosody controls, and radio DSP FX profiles. | `src/domain/voice.rs`, `src/adapters/driven/tts_supertonic.rs`, `src/adapters/driven/tts_pocket.rs`, `src/adapters/driven/tts_piper.rs`, `src/adapters/driven/tts_kokoro.rs` | `src/domain/voice.rs`, `tests/http_api.rs` |
| `FR-audio-01` | The service shall expose OpenAI-compatible `POST /v1/audio/transcriptions` accepting multipart audio (`wav`, `pcm`, `opus`) and returning `{ text, language, duration_ms, segments }`. | `src/application/audio_service.rs`, `src/adapters/driving/http/audio.rs` | `tests/http_api.rs` |
| `FR-audio-02` | The service shall expose OpenAI-compatible `POST /v1/audio/speech` accepting a base voice name or inline `VoiceSpec` and returning chunked streaming audio in `pcm`, `wav`, or `opus` with optional `speed`, `language`, and `fx` (`none`, `codec_subtle`, `codec_tactical`). | `src/application/audio_service.rs`, `src/adapters/driving/http/audio.rs`, `src/domain/audio.rs` | `tests/http_api.rs` |
| `FR-realtime-01` | The service shall expose `WS /v1/realtime` multiplexing JSON control frames and binary audio frames in both `pcm16` and `opus` formats. | `src/application/realtime_service.rs`, `src/adapters/driving/http/realtime.rs`, `src/adapters/driven/opus_codec.rs` | `tests/realtime_ws.rs` |
| `FR-realtime-02` | `WS /v1/realtime` shall support Silero VAD speech start/end detection, push-to-talk `stt.commit`, incremental `tts.speak` sentence streaming with session or per-utterance `VoiceInput`, and immediate `tts.cancel` barge-in. | `src/application/realtime_service.rs`, `src/domain/audio.rs` | `tests/realtime_ws.rs` |

## Business Rules

| ID | Statement | Enforced in | Test |
| --- | --- | --- | --- |
| `BR-voices-01` | Intérprete shall remain strictly stateless for voice presets: no voice preset mutation routes exist and no voice preset or reference clip files are written under `$DATA_DIR`. | `src/adapters/driving/http/mod.rs`, `src/domain/voice.rs` | `tests/http_api.rs` |
| `BR-voices-02` | Prosody speed must stay within `[0.50, 2.00]`, gain within `[-12.0, +12.0]` dB, and blend components within `1..=4` with positive finite weights. | `src/domain/voice.rs` | `src/domain/voice.rs` |
| `BR-ops-01` | Saturated STT or TTS concurrency pools shall fail fast with `CAPACITY_EXHAUSTED` rather than queuing unbounded memory. | `src/application/audio_service.rs` | `src/application/audio_service.rs` |

## Non-Functional Requirements

| ID | Category | Statement | Enforced in | Test |
| --- | --- | --- | --- | --- |
| `NFR-01` | performance | TTS Time-To-First-Audio (TTFA) shall stay under `400 ms` on a modern 4-core CPU for the first sentence chunk. | `src/domain/audio.rs`, `src/application/realtime_service.rs` | Live benchmark pending (`G-02`) |
| `NFR-02` | performance | STT latency from end-of-speech to `stt.final` shall stay under `350 ms` for utterances under 15 s on Parakeet INT8. | `src/adapters/driven/stt_parakeet.rs` | Live benchmark pending (`G-02`) |
| `NFR-03` | performance | Barge-in cancellation (`tts.cancel`) shall halt audio emission within `50 ms`. | `src/application/realtime_service.rs` | `tests/realtime_ws.rs` |
| `NFR-04` | privacy | Inference shall execute 100% offline after model download with zero telemetry and no disk persistence of microphone audio, synthesized audio, or voice presets. | `src/application/audio_service.rs`, `src/application/realtime_service.rs` | `tests/http_api.rs`, `tests/realtime_ws.rs` |
| `NFR-05` | security | The server shall bind to a Unix domain socket or loopback TCP by default and refuse non-loopback TCP binds unless Bearer token authentication is configured. | `src/composition/config.rs`, `src/adapters/driving/http/auth.rs` | `src/composition/config.rs`, `tests/http_api.rs` |
| `NFR-06` | security | All model downloads shall verify pinned SHA-256 digests and reject placeholder or mismatched digests. | `src/adapters/driven/model_cache.rs` | `src/adapters/driven/model_cache.rs` |
| `NFR-07` | auditability | Structured JSON logs (`tracing`) shall emit latency/RTF metrics while never logging user transcript content at `info` level. | `src/composition/app.rs`, `src/application/audio_service.rs` | `src/application/audio_service.rs` |
