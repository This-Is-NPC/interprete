# Intérprete

Standalone, CPU-first, real-time Speech-to-Text (STT) and stateless Text-to-Speech (TTS) service written in Rust.

Intérprete runs locally or self-hosted as a single binary daemon over a Unix domain socket or HTTP/WebSocket, giving AI agents and applications distinct voices and low-latency speech I/O without embedding ML runtimes inside consumer processes.

## Key Capabilities

- **Multi-Engine Stateless TTS:** Default `pt-BR` synthesis via **Supertonic 2** (`supertonic-2-onnx`, 44.1 kHz, voices `M1`–`M5` and `F1`–`F5`), expressive zero-shot cloning via **Pocket TTS Português INT8** (`pocket-tts-onnx`, `default_pt` + inline `reference_audio_b64`), lightweight synthesis via **Piper pt-BR** (`piper-pt-br-faber`, `faber` & `cadu`), and multilingual **Kokoro-82M** (`kokoro-82m-onnx`). Consumers store voice presets and send either an OpenAI-compatible base voice name (`"M1"`, `"faber"`, `"pm_alex"`) or an inline `VoiceSpec` with SLERP/linear style blending, prosody (`speed`, `gain_db`), and radio DSP filters (`codec_subtle`, `codec_tactical`). `GET /v1/voices` exposes a read-only catalog of built-in base voices.
- **OpenAI-Compatible Audio API:** `POST /v1/audio/transcriptions` and streaming `POST /v1/audio/speech` (`pcm`, `wav`, `opus`).
- **Real-Time Full-Duplex WebSocket (`WS /v1/realtime`):** Multiplexed JSON control events and binary **PCM16** or **Opus** frames with Silero VAD endpointing, incremental sentence chunking, and `< 50 ms` barge-in cancellation (`tts.cancel`).
- **CPU-First ONNX Runtime:** Lazy model loading, SHA-256 verified downloads via CLI or `POST /v1/models/{id}/pull`, idle eviction, and bounded STT/TTS concurrency.

## Quick Start

```bash
# Inspect CPU features, runtime library, and installed models
interprete doctor

# List and download models
interprete models list
interprete models pull silero-vad
interprete models pull supertonic-2-onnx
interprete models pull parakeet-tdt-0.6b-v3-int8

# List built-in base voices or synthesize directly to a file
interprete voices list --language pt-BR
interprete speak --text "Canal pronto." --voice M1 --output out.wav

# Start the daemon on the default Unix domain socket
interprete serve

# Or listen on loopback TCP
interprete serve --listen 127.0.0.1:7740
```

## Interface Overview

- **Built-in Web Playground:** `GET /` (simplified offline Portuguese UI to pick a voice model and voice, download missing models in 1 click via `POST /v1/models/{id}/pull`, listen immediately, and expand optional advanced/WebSocket panels)
- **System & Models:** `GET /health`, `GET /v1/capabilities`, `GET /v1/models`, `POST /v1/models/{id}/pull`
- **Built-In Base Voices (read-only):** `GET /v1/voices`
- **OpenAI-Compatible Audio:** `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`
- **Real-Time Streaming:** `WS /v1/realtime`

## Requirements & Limits

- **Runtime:** Linux x86_64 or ARM64 CPU (AVX2/AVX-512/NEON recommended), `libopus`, and ONNX Runtime shared library (`ORT_DYLIB_PATH` or system `libonnxruntime.so`) for live neural inference.
- **Privacy & Security:** 100% offline inference after model download, zero telemetry, zero disk persistence of audio or voice presets, Unix socket or loopback bind by default, and mandatory Bearer token authentication on non-loopback TCP binds.

## Documentation

- [Documentation Map](docs/README.md)
- [Configuration Reference](docs/configuration.md)
- [System Design](docs/design.md)
- [Architecture](docs/internal/architecture.md)
- [Open Gaps](docs/gaps.md)
- [Contributing](docs/CONTRIBUTING.md)

## License

[MIT](LICENSE)
