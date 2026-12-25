# Intérprete

Standalone, CPU-first, real-time Speech-to-Text (STT) and stateless Text-to-Speech (TTS) service written in Rust.

Intérprete runs locally or self-hosted as a single binary daemon over a Unix domain socket or HTTP/WebSocket, giving AI agents and applications distinct voices and low-latency speech I/O without embedding ML runtimes inside consumer processes.

## Key Capabilities

- **Multi-Engine Stateless TTS:**
  - **Supertonic 2** (`supertonic-2-onnx`, default `pt-BR` engine, 44.1 kHz, built-in voices `M1`–`M5` and `F1`–`F5`)
  - **Pocket TTS Português INT8** (`pocket-tts-onnx`, 24 kHz, 10 built-in `pt-BR` voices: `default_pt`, `alba`, `announcer`, `bruno`, `rafael`, `diego`, `clara`, `sofia`, `helena`, `luiza`, plus inline `reference_audio_b64` zero-shot cloning)
  - **Piper pt-BR** (`piper-pt-br-faber`, 22.05 kHz, lightweight `faber` and `cadu` medium voices)
  - **Kokoro-82M** (`kokoro-82m-onnx`, 24 kHz, multilingual voices including `pm_alex`, `pf_dora`, `pm_santa`, `am_michael`, `af_heart`)
  - Consumers store voice presets and send either an OpenAI-compatible base voice name (`"M1"`, `"default_pt"`, `"faber"`, `"pm_alex"`) or an inline `VoiceSpec` with SLERP/linear style blending (Supertonic 2 and Kokoro-82M), prosody (`speed`, `gain_db`), and radio DSP filters (`codec_subtle`, `codec_tactical`). `GET /v1/voices` exposes a read-only catalog of built-in base voices.
- **Multi-Engine Speech-to-Text (STT):**
  - **Parakeet TDT 0.6B v3 INT8** (`parakeet-tdt-0.6b-v3-int8`, default STT engine, multilingual `pt-BR`/`en-US`/`es`/`fr`)
  - **Whisper Small INT8** (`whisper-small-int8`, multilingual ONNX encoder-decoder STT)
- **OpenAI-Compatible Audio API:** `POST /v1/audio/transcriptions` (`wav`, `pcm`, `opus`) and `POST /v1/audio/speech` (synthesizes and returns complete `wav`, `pcm`, or `opus` audio with adaptive `250 ms` leading / `120 ms` trailing silence margins).
- **Real-Time Full-Duplex WebSocket (`WS /v1/realtime`):** Multiplexed JSON control events and binary **PCM16** or **Opus** frames with per-session Silero VAD endpointing, incremental low-latency TTS sentence streaming, and `< 50 ms` barge-in cancellation (`tts.cancel`).
- **CPU-First ONNX Runtime:** Lazy model loading, HTTPS SHA-256 verified downloads via CLI or `POST /v1/models/{id}/pull`, lease-aware idle eviction, and bounded STT/TTS/WebSocket concurrency.

## Installation

- **Prebuilt release binaries (`v0.1.0`):** Download the Linux `x86_64` archive from [GitHub Releases](https://github.com/This-Is-NPC/interprete/releases), extract `interprete`, and place it on your `PATH`.
- **Build from source (`x86_64` or `aarch64`):** Install `libopus`, `cmake`, and `mise`, then run `mise install && mise run build` (outputs `target/release/interprete`).
- Ensure `libonnxruntime.so` is installed in a standard system path, `~/.cache/uv/archive-v0`, or pointed to by `ORT_DYLIB_PATH`. See the [Install & Web Playground guide](docs/how-to-install-and-playground.md) for full steps.

## Quick Start

```bash
# Inspect CPU features, runtime library, and installed models
interprete doctor

# List and download models
interprete models list
interprete models pull silero-vad
interprete models pull supertonic-2-onnx
interprete models pull parakeet-tdt-0.6b-v3-int8

# List built-in base voices or synthesize to a file or stdout (`--voice` defaults to `defaults.tts_voice`)
interprete voices list --language pt-BR
interprete speak --text "Canal pronto." --voice M1 --output out.wav
interprete speak --text "Canal pronto." --format wav --output - > out.wav

# Start the daemon on the default Unix domain socket
interprete serve

# Or listen on loopback TCP
interprete serve --listen 127.0.0.1:7740
```

## Interface Overview

- **Built-in Web Playground:** `GET /` (offline Portuguese UI with `CSP` and `X-Frame-Options: DENY` headers to pick an engine and voice, download missing models via `POST /v1/models/{id}/pull`, synthesize audio, and inspect WebSocket streaming)
- **System & Models:** `GET /health`, `GET /v1/capabilities`, `GET /v1/models`, `POST /v1/models/{id}/pull`
- **Built-In Base Voices (read-only):** `GET /v1/voices`
- **OpenAI-Compatible Audio:** `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`
- **Real-Time Streaming:** `WS /v1/realtime`

## Requirements & Limits

- **Runtime:** Linux x86_64 or ARM64 CPU (AVX2/AVX-512/NEON recommended), `libopus`, and ONNX Runtime shared library (`ORT_DYLIB_PATH` or auto-discovered `libonnxruntime.so`) for live neural inference.
- **Privacy & Security:** 100% offline inference after model download, zero telemetry, zero disk persistence of audio or voice presets, Unix socket (`0600` in a `0700` directory) or loopback TCP with `Host`/`Origin` protection by default, and mandatory Bearer token authentication on non-loopback TCP binds.

## Documentation

- [Documentation Map](docs/README.md)
- [How-To: Install & Web Playground](docs/how-to-install-and-playground.md)
- [How-To: HTTP Audio & Real-Time WebSocket API](docs/how-to-http-and-realtime-api.md)
- [How-To: Self-Hosting, Systemd, and Benchmarks](docs/how-to-self-host.md)
- [Configuration Reference](docs/configuration.md)
- [System Design](docs/design.md)
- [Architecture](docs/internal/architecture.md)
- [Open Gaps](docs/gaps.md)
- [Contributing](docs/CONTRIBUTING.md)

## License

[MIT](LICENSE)
