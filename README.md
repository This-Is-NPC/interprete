# Intérprete

Standalone, CPU-first, real-time Speech-to-Text (STT), Text-to-Speech (TTS), and avatar-style Voice Preset service written in Rust.

Intérprete runs locally or self-hosted as a single binary daemon over a Unix domain socket or HTTP/WebSocket, giving AI agents and applications distinct voices and low-latency speech I/O without embedding ML runtimes inside consumer processes.

## Key Capabilities

- **Voice Avatar Presets:** Declarative TOML voice presets with factory `pt-BR`/`en-US` archetypes, Kokoro-82M **SLERP/linear** embedding blending, Pocket TTS zero-shot reference cloning, prosody controls, and optional tactical radio DSP filters (`codec_subtle`, `codec_tactical`).
- **OpenAI-Compatible Audio API:** `POST /v1/audio/transcriptions` and streaming `POST /v1/audio/speech` (`pcm`, `wav`, `opus`).
- **Real-Time Full-Duplex WebSocket (`WS /v1/realtime`):** Multiplexed JSON control events and binary **PCM16** or **Opus** frames with Silero VAD endpointing, incremental sentence chunking, and `< 50 ms` barge-in cancellation (`tts.cancel`).
- **CPU-First ONNX Runtime:** Lazy model loading, SHA-256 verified downloads, idle eviction, and bounded STT/TTS concurrency.

## Quick Start

```bash
# Inspect CPU features, runtime library, and installed models
interprete doctor

# List and download models
interprete models list
interprete models pull silero-vad
interprete models pull kokoro-82m-onnx
interprete models pull parakeet-tdt-0.6b-v3-int8

# Start the daemon on the default Unix domain socket
interprete serve

# Or listen on loopback TCP
interprete serve --listen 127.0.0.1:7740
```

## Interface Overview

- **System & Models:** `GET /health`, `GET /v1/capabilities`, `GET /v1/models`
- **Voice Avatars:** `GET /v1/voices`, `GET /v1/voices/:id`, `POST /v1/voices`, `PATCH /v1/voices/:id`, `DELETE /v1/voices/:id`, `POST /v1/voices/preview`
- **OpenAI-Compatible Audio:** `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`
- **Real-Time Streaming:** `WS /v1/realtime`

## Requirements & Limits

- **Runtime:** Linux x86_64 or ARM64 CPU (AVX2/AVX-512/NEON recommended), `libopus`, and ONNX Runtime shared library (`ORT_DYLIB_PATH` or system `libonnxruntime.so`) for live neural inference.
- **Privacy & Security:** 100% offline inference after model download, zero telemetry, Unix socket or loopback bind by default, mandatory Bearer token authentication on non-loopback TCP binds.

## Documentation

- [Documentation Map](docs/README.md)
- [Configuration Reference](docs/configuration.md)
- [System Design](docs/design.md)
- [Architecture](docs/internal/architecture.md)
- [Open Gaps](docs/gaps.md)
- [Contributing](docs/CONTRIBUTING.md)

## License

[MIT](LICENSE)
