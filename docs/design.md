# System Design

## 1. Overview

Intérprete is a single-binary Rust daemon providing CPU-first Speech-to-Text (STT), Text-to-Speech (TTS), Voice Activity Detection (VAD), and avatar-style Voice Preset management over Unix domain sockets and TCP (HTTP + WebSocket).

## 2. Core Components

### 2.1 Audio & DSP Pipeline
- **Internal sample rates:** `16_000 Hz` mono `f32`/`i16` for VAD and STT; `24_000 Hz` mono `f32`/`i16` for Kokoro-82M and Pocket TTS synthesis.
- **Resampling:** High-quality synchronous FFT/sinc resampling (`rubato`) bridges arbitrary client WAV/PCM/Opus sample rates (e.g. `48 kHz` Opus <-> `16 kHz` STT / `24 kHz` TTS).
- **Wire formats:** Raw `pcm` (`pcm16` signed little-endian), `wav` (RIFF/PCM16), and `opus` (live `libopus` packet framing for `WS /v1/realtime` and Ogg/Opus for batch HTTP).
- **Sentence chunker:** Splits streaming LLM text deltas on sentence boundaries (`.`, `!`, `?`, `\n`, and clause-length fallbacks) so TTS synthesis starts on the first complete clause without waiting for the full response.
- **Codec radio DSP (`fx.profile`):** Optional post-processing chain (`codec_subtle`, `codec_tactical`) applying a voice-band bandpass filter (`300–3400 Hz`), soft-knee compression, subtle harmonic saturation, and end-of-burst squelch tail.

### 2.2 Voice Avatar System
- **Declarative manifests:** User presets are persisted as TOML under `$DATA_DIR/voices/<id>.toml`; factory starter archetypes (`pt-BR` and `en-US`) are compiled in and immutable.
- **SLERP Vector Blending (Kokoro-82M):** Combines 2–4 normalized base voice style tensors via Spherical Linear Interpolation (SLERP) or weighted linear interpolation so vocal energy is preserved across arbitrary slider positions.
- **Zero-Shot Reference Cloning (Pocket TTS):** Validates uploaded 1–30s reference clips (`<= 5 MiB`, sanitized IDs, path-traversal blocked), extracts speaker conditioning embeddings via Mimi encoder, and caches them under `$DATA_DIR/cache/`.
- **Instant Audition:** `POST /v1/voices/preview` synthesizes a short sample directly from an ephemeral preset payload without touching disk.

### 2.3 Inference & Resource Lifecycle
- **ONNX Runtime (`ort`):** Dynamically loads `libonnxruntime.so` (`load-dynamic`) with configured CPU intra-op threads and graph optimization.
- **Engines behind traits:** `SttEngine` (Parakeet TDT 0.6B v3 INT8, Whisper INT8), `TtsEngine` (Kokoro-82M ONNX, Pocket TTS ONNX, Piper ONNX), and `VadEngine` (Silero VAD ONNX).
- **Lifecycle controls:** Lazy session loading on first request (or optional `preload`), background idle eviction after `idle_unload_secs`, and Tokio semaphores enforcing `max_stt_concurrency` / `max_tts_concurrency` with explicit `CAPACITY_EXHAUSTED` responses.

### 2.4 Real-Time Full-Duplex Protocol (`WS /v1/realtime`)
- Single WebSocket connection multiplexing JSON control frames and binary audio frames (`pcm16` or `opus`).
- Incoming audio feeds Silero VAD for `vad.speech_start` / `vad.speech_end` endpointing (or manual push-to-talk via `stt.commit`).
- Outgoing `tts.speak` requests support incremental text streaming (`flush: false|true`) and immediate cancellation via per-utterance `CancellationToken` (`tts.cancel`) targeting `< 50 ms` drain latency.

## 3. Security & Privacy Invariants

- Bind defaults to Unix domain socket (`0600` permissions) or loopback TCP; non-loopback TCP refuses startup unless `auth_token` is configured.
- Constant-time Bearer token comparison on protected binds.
- Model artifacts are verified against SHA-256 checksums before installation.
- Audio buffers live strictly in memory except explicit user-uploaded voice reference clips.
- Structured `tracing` JSON logs omit transcript text at `info` level.
