# System Design

## 1. Overview

Intérprete is a single-binary Rust daemon providing CPU-first Speech-to-Text (STT), stateless Text-to-Speech (TTS), and Voice Activity Detection (VAD) over Unix domain sockets and TCP (HTTP + WebSocket).

## 2. Core Components

### 2.1 Audio & DSP Pipeline
- **Internal sample rates:** `16_000 Hz` mono `f32`/`i16` for VAD and STT; `44_100 Hz` for Supertonic 2, `24_000 Hz` for Kokoro-82M and Pocket TTS Português, and `22_050 Hz` for Piper pt-BR.
- **Resampling:** Synchronous FFT/sinc resampling (`rubato`) bridges arbitrary client WAV/PCM/Opus sample rates (e.g. `48 kHz` Opus <-> `16 kHz` STT / engine TTS sample rates).
- **Wire formats:** Raw `pcm` (`pcm16` signed little-endian), `wav` (RIFF/PCM16), and `opus` (live `libopus` packet framing for `WS /v1/realtime` and Ogg/Opus for batch HTTP).
- **Sentence chunker:** Splits streaming LLM text deltas on sentence boundaries (`.`, `!`, `?`, `\n`, and clause-length fallbacks) so TTS synthesis starts on the first complete clause without waiting for the full response.
- **Codec radio DSP (`fx.profile`):** Optional post-processing chain (`codec_subtle`, `codec_tactical`) applying a voice-band bandpass filter (`300–3400 Hz`), soft-knee compression, subtle harmonic saturation, and end-of-burst squelch tail.

### 2.2 Stateless Voice Synthesis
- **Zero preset persistence:** Intérprete stores only model artifacts under `$DATA_DIR/models/`. Consumers persist voice presets and pass either an OpenAI-compatible base voice string (`"M1"`, `"default_pt"`, `"faber"`, `"pm_alex"`) or an inline `VoiceSpec` (`VoiceInput`) on `POST /v1/audio/speech` and `WS /v1/realtime` (`session.configure` and `tts.speak`).
- **Read-only base voice catalog:** `GET /v1/voices` and `interprete voices list` return built-in `BaseVoiceInfo` descriptors exposed by registered TTS engines, filterable by `language` and `engine`.
- **SLERP & Linear Style Blending (Supertonic 2 & Kokoro-82M):** Combines 1–4 base voice style tensors via Spherical Linear Interpolation (`slerp`) or weighted linear interpolation (`linear`) per synthesis request so vocal energy is preserved across arbitrary blend weights.
- **Zero-Shot Reference Cloning (Pocket TTS Português INT8):** Supports the bundled `default_pt` voice or an inline base64-encoded WAV clip (`reference_audio_b64`) inside `VoiceSpec`, computing speaker conditioning embeddings in memory via the Mimi encoder.
- **Lightweight Direct Synthesis (Piper pt-BR):** Runs `faber` and `cadu` medium ONNX models directly with minimal CPU overhead.

### 2.3 Inference & Resource Lifecycle
- **ONNX Runtime (`ort`):** Dynamically loads `libonnxruntime.so` (`load-dynamic`) with configured CPU intra-op threads and Level-3 graph optimization.
- **Engines behind traits:** `SttEngine` (Parakeet TDT 0.6B v3 INT8, planned Whisper INT8), `TtsEngine` (Supertonic 2 ONNX as default `pt-BR` engine, Pocket TTS Português INT8 ONNX, Piper pt-BR ONNX, and Kokoro-82M ONNX), and `VadEngine` (Silero VAD v5 ONNX).
- **Lifecycle controls:** On-demand SHA-256 verified downloads via CLI (`interprete models pull`) or HTTP (`POST /v1/models/{id}/pull`, used by the `GET /` web playground), lazy session loading on first request, background idle eviction after `idle_unload_secs`, and Tokio semaphores enforcing `max_stt_concurrency` / `max_tts_concurrency` with explicit `CAPACITY_EXHAUSTED` responses.

### 2.4 Real-Time Full-Duplex Protocol (`WS /v1/realtime`)
- Single WebSocket connection multiplexing JSON control frames and binary audio frames (`pcm16` or `opus`).
- Incoming audio feeds Silero VAD for `vad.speech_start` / `vad.speech_end` endpointing (or manual push-to-talk via `stt.commit`).
- Outgoing `tts.speak` requests accept session-default or per-utterance `VoiceInput`, support incremental text streaming (`flush: false|true`), and provide immediate cancellation via per-utterance `CancellationToken` (`tts.cancel`) targeting `< 50 ms` drain latency.

## 3. Security & Privacy Invariants

- Bind defaults to Unix domain socket (`0600` permissions) or loopback TCP; non-loopback TCP refuses startup unless `auth_token` is configured.
- Constant-time Bearer token comparison on protected binds.
- Model artifacts are verified against pinned SHA-256 checksums before installation.
- Audio buffers and inline voice specifications live strictly in memory; zero audio or voice preset files are written to disk.
- Structured `tracing` JSON logs omit transcript text at `info` level.
