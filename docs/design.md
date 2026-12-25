# System Design

## 1. Overview

Intérprete is a single-binary Rust daemon providing CPU-first Speech-to-Text (STT), stateless Text-to-Speech (TTS), and Voice Activity Detection (VAD) over Unix domain sockets and TCP (HTTP + WebSocket).

## 2. Core Components

### 2.1 Audio & DSP Pipeline
- **Internal sample rates:** `16_000 Hz` mono `f32`/`i16` for VAD and STT; `44_100 Hz` for Supertonic 2, `24_000 Hz` for Kokoro-82M and Pocket TTS Português, and `22_050 Hz` for Piper pt-BR.
- **Resampling:** Synchronous FFT/sinc resampling (`rubato`) bridges arbitrary client WAV/PCM/Opus sample rates (`8–192 kHz`, e.g. `48 kHz` Opus <-> `16 kHz` STT or engine-native TTS sample rates).
- **Wire formats:** Raw `pcm` (`pcm16` signed little-endian), `wav` (RIFF/PCM16), and `opus` (stateful `libopus` packet streaming for `WS /v1/realtime` and CRC-verified Ogg/Opus for batch HTTP).
- **Batch HTTP synthesis (`POST /v1/audio/speech` & `interprete speak`):** Synthesizes input text in full, applies prosody gain, optional radio FX, and adaptive silence margins (`250 ms` leading / `120 ms` trailing via `ensure_silence_margins`), and returns complete `wav`, `pcm`, or `opus` audio bytes with `Content-Type` and `Content-Length`. CLI `interprete speak` writes audio bytes to `--output PATH` or stdout (`--output -`), reports status on `stderr`, and defaults `--voice` to `defaults.tts_voice`.
- **Sentence chunker (`WS /v1/realtime`):** Splits streaming LLM text deltas on sentence boundaries (`.`, `!`, `?`, `\n`, and clause-length fallbacks) so incremental TTS synthesis starts on the first complete clause without waiting for the full response.
- **Codec radio DSP (`fx.profile`):** Optional post-processing chain (`codec_subtle`, `codec_tactical`) applying a voice-band bandpass filter (`280–3600 Hz` subtle / `340–3200 Hz` tactical), soft-knee `tanh` saturation/compression, and a `28 ms` end-of-burst squelch tail for `codec_tactical`.

### 2.2 Stateless Voice Synthesis
- **Zero preset persistence:** Intérprete stores only model artifacts under `$DATA_DIR/models/`. Consumers persist voice presets and pass either an OpenAI-compatible base voice string (`"M1"`, `"default_pt"`, `"faber"`, `"pm_alex"`) or an inline `VoiceSpec` (`VoiceInput`) on `POST /v1/audio/speech` and `WS /v1/realtime` (`session.configure` and `tts.speak`).
- **Read-only base voice catalog:** `GET /v1/voices` and `interprete voices list` return built-in `BaseVoiceInfo` descriptors exposed by registered TTS engines, filterable by `language` and `engine`.
- **SLERP & Linear Style Blending (Supertonic 2 & Kokoro-82M):** Combines 1–4 base voice style tensors via Spherical Linear Interpolation (`slerp`) or weighted linear interpolation (`linear`) per synthesis request so vocal energy is preserved across arbitrary blend weights.
- **Zero-Shot Reference Cloning (Pocket TTS Português INT8):** Supports 10 built-in `pt-BR` voices (`default_pt`, `alba`, `announcer`, `bruno`, `rafael`, `diego`, `clara`, `sofia`, `helena`, `luiza`) plus an inline base64-encoded WAV clip (`reference_audio_b64`, up to `5 MiB`, `1.0–30.0 s`) inside `VoiceSpec`, computing speaker conditioning embeddings in memory via the Mimi encoder.
- **Lightweight Direct Synthesis (Piper pt-BR):** Runs `faber` and `cadu` medium ONNX models directly with per-voice session locking and minimal CPU overhead.

### 2.3 Inference & Resource Lifecycle
- **ONNX Runtime (`ort`):** Dynamically loads `libonnxruntime.so` (`load-dynamic`) with configured CPU intra-op threads (`intra_threads`, capped at `4` for Pocket TTS), single inter-op thread, and Level-3 graph optimization, with telemetry disabled.
- **Engines behind traits:** `SttEngine` (Parakeet TDT 0.6B v3 INT8 and Whisper Small INT8 ONNX), `TtsEngine` (Supertonic 2 ONNX as default `pt-BR` engine, Pocket TTS Português INT8 ONNX, Piper pt-BR ONNX, and Kokoro-82M ONNX), and `VadEngine` / `VadStream` (Silero VAD v5 ONNX).
- **Lifecycle controls:** On-demand HTTPS SHA-256 verified downloads via CLI (`interprete models pull`) or HTTP (`POST /v1/models/{id}/pull`, used by the `GET /` web playground) using unique `.part` temp files and atomic renames; startup validation of `runtime.preload`; lazy session loading on first request; `EngineLease` active-use guards preventing eviction or removal of in-use models; background idle eviction every `30 s` after `idle_unload_secs`; and Tokio semaphores enforcing `max_stt_concurrency`, `max_tts_concurrency`, and `16` concurrent WebSocket sessions with explicit `CAPACITY_EXHAUSTED` responses.

### 2.4 Real-Time Full-Duplex Protocol (`WS /v1/realtime`)
- Single WebSocket connection multiplexing JSON control frames and binary audio frames (`pcm16` or `opus`) with incremental low-latency TTS streaming.
- Incoming audio feeds a per-session `OpusStreamDecoder` (when Opus is configured) and an isolated per-session Silero `VadStream` for `vad.speech_start` / `vad.speech_end` endpointing (or manual push-to-talk via `stt.commit`).
- Outgoing `tts.speak` requests accept session-default or per-utterance `VoiceInput`, support incremental text streaming (`flush: false|true`), run synthesis in a concurrent per-utterance worker task with a per-utterance `OpusStreamEncoder` (for Opus output), and provide immediate barge-in cancellation via `CancellationToken` + task abort (`tts.cancel` or VAD speech start) targeting `< 50 ms` drain latency.

## 3. Security & Privacy Invariants

- Bind defaults to a Unix domain socket (`0600` permissions inside a `0700` parent directory, refusing to overwrite non-sockets or active listeners) or loopback TCP; non-loopback TCP refuses startup unless `auth_token` is configured.
- Protected binds enforce Bearer token authentication (case-insensitive scheme, SHA-256 constant-time comparison, `WWW-Authenticate: Bearer` on `401`). Unauthenticated loopback binds enforce loopback-only `Host` and same/loopback `Origin` checks on mutating HTTP requests and WebSocket upgrades (`403 FORBIDDEN`).
- The built-in `GET /` playground sets `Content-Security-Policy`, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`.
- Per-route HTTP body limits (`32 MiB` `/v1/audio/transcriptions`, `10 MiB` `/v1/audio/speech`, `256 KiB` default) return `413 PAYLOAD_TOO_LARGE` JSON envelopes; `WS /v1/realtime` enforces bounded frame/message sizes, session count, speech buffer (`60 s`), and TTS text buffer (`8,192` chars).
- Model downloads require HTTPS, enforce download size caps, and verify pinned SHA-256 checksums before atomic installation.
- Audio buffers and inline voice specifications live strictly in memory; zero audio or voice preset files are written to disk.
- Structured `tracing` JSON logs omit transcript text at `info` level, and `500 INTERNAL_ERROR` HTTP responses redact internal server details.

## 4. Measured CPU Performance

Observed with `interprete bench --iterations 2` (`mise run bench`, release build, `x86_64`, 12 CPU threads, probe phrase `"Olá! Teste de latência em português brasileiro."`):

| Engine | Model | Cold ms | Warm Median ms | Warm p95 ms | Audio ms | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `supertonic` | `supertonic-2-onnx` | 714.21 | 374.83 | 411.14 | 4290.9 | 0.087 |
| `pocket_tts` | `pocket-tts-onnx` | 1888.11 | 1156.30 | 1221.46 | 2920.0 | 0.396 |
| `piper` | `piper-pt-br-faber` | 485.08 | 91.93 | 97.55 | 3454.0 | 0.027 |
| `kokoro` | `kokoro-82m-onnx` | 1158.17 | 654.50 | 733.62 | 3350.0 | 0.195 |
| `whisper` | `whisper-small-int8` | 2147.09 | 1116.24 | 1156.73 | 4290.9 | 0.260 |
| `silero_vad` | `silero-vad` | 51.11 | 0.08 | 0.11 | 32.0 | 0.002 |
