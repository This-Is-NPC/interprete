# Intérprete — Technical Specification

> **Status:** Initial project specification  
> **Scope:** Standalone, CPU-first, real-time Speech-to-Text (STT), Text-to-Speech (TTS), and avatar-style Voice Preset service.  
> **Primary consumer:** Omunculus (especially its tactical **Codec** view) as an optional external dependency/sidecar, plus any other application in the ecosystem needing local or self-hosted voice I/O.

---

## 1. Purpose and Design Principles

**Intérprete** gives AI agents and applications distinct, natural voices and real-time speech understanding without embedding heavy ML runtimes inside consumer cores (such as Elixir/BEAM or web backends).

### Core Principles

1. **CPU-first, real-time, local-first:** Runs comfortably on standard multi-core CPUs with no GPU required, targeting low latency for both live speech recognition and streaming synthesis.
2. **Avatar-grade voice creation:** Voices are first-class presets ("vocal avatars"). Users and agent builders pick from curated vocal archetypes, blend existing voice embeddings with sliders (like an RPG character creator), or clone a timbre from a short ~5-second reference clip, plus tweak speed and optional audio effects.
3. **Decoupled dependency / sidecar:** Distributed as a standalone binary/service communicating over Unix domain socket or HTTP/WebSocket. Consumers stay lightweight and avoid ONNX/C++ NIF crashes, RAM overhead, or scheduler contention.
4. **Portuguese (`pt-BR`) & multilingual quality:** First-class Brazilian Portuguese and English support with explicit language/dialect handling.
5. **Standard + real-time interfaces:** Exposes OpenAI-compatible HTTP endpoints for drop-in integration, a Voice Preset API for avatar authoring, and a full-duplex WebSocket for low-latency streaming with Voice Activity Detection (VAD) and barge-in cancellation.

---

## 2. Target Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Consumer (Omunculus Codec / CLI / Web App / Third-Party App)            │
│  - Stores only voice preset ID + overrides per agent                    │
│  - Streams mic audio / receives synthesized audio chunks                │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ HTTP (OpenAI-compat + /v1/voices)       │ WS /v1/realtime
                ▼                                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Intérprete Daemon (Rust + ONNX Runtime / sherpa-onnx)                   │
│                                                                         │
│  ┌────────────────┐  ┌────────────────────┐  ┌───────────────────────┐  │
│  │ HTTP/WS Server │  │ Voice Preset Store │  │ Model Manager & Cache │  │
│  │ (axum / UDS+   │  │ (TOML manifests,   │  │ (SHA-256 download,    │  │
│  │  TCP)          │  │  SLERP blending,   │  │  lazy load, idle      │  │
│  │                │  │  ref embeddings)   │  │  eviction)            │  │
│  └───────┬────────┘  └─────────┬──────────┘  └───────────┬───────────┘  │
│          │                     │                         │              │
│  ┌───────▼─────────────────────▼─────────────────────────▼───────────┐  │
│  │ Audio Pipeline & Engines                                          │  │
│  │  - VadEngine:  Silero VAD (ONNX) — turn detection & barge-in      │  │
│  │  - SttEngine:  Parakeet TDT 0.6B v3 INT8 | Whisper small/Turbo    │  │
│  │  - TtsEngine:  Pocket TTS (zero-shot) | Kokoro-82M (SLERP) | Piper│  │
│  │  - Audio DSP:  resampler, sentence chunker, PCM/Opus/WAV, radio FX│  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Runtime & Implementation Stack

| Layer | Choice | Rationale |
| --- | --- | --- |
| **Language** | **Rust** (`tokio`, `axum`, `clap`, `tracing`) | Single static/portable binary, deterministic memory, zero Python runtime required for end users, safe concurrency around native ONNX bindings. |
| **Inference Runtime** | **`sherpa-onnx`** / **`ort` (ONNX Runtime CPU)** | Unified C/C++ ONNX execution on Linux/macOS/Windows x86_64 and ARM64 with INT8 quantization and multi-thread CPU tuning. |
| **Audio Processing** | `rubato` (resampling), `hound` (WAV), `opus` (optional streaming codec) | Clean 16 kHz (STT/VAD) and 24 kHz (TTS) PCM pipelines with minimal latency. |
| **Task Runner / Tooling** | `mise` + `scripts/` | Matches workspace standards (`AGENTS.md`). |

---

## 3. Model Selection (CPU Real-Time)

All models are pluggable behind internal traits (`SttEngine`, `TtsEngine`, `VadEngine`) and downloaded on demand (never checked into git).

### 3.1 Text-to-Speech (TTS) — Avatar Quality & Variety

| Engine | Role | CPU Speed | Size | License | Avatar Capability |
| --- | --- | --- | --- | --- | --- |
| **Pocket TTS (Kyutai ~100M, ONNX)** | **Primary — Archetypes & Cloning** | ~5–6× real-time | ~100–200 MB | MIT | Zero-shot voice cloning from a ~5s audio sample (preserves timbre, tone, emotion); supports `pt-BR` and multilingual output. |
| **Kokoro-82M (ONNX)** | **Primary — Blending & Prosody** | ~1.8× real-time | ~80–200 MB | Apache 2.0 | Highest naturalness in its class, native `pt-BR` voices (`pf_dora`, `pm_alex`, `pm_santa`), continuous voice style vectors supporting **SLERP blending** between voices. |
| **Piper (ONNX)** | **Optional — Ultra-Light Fallback** | ~5–8× real-time | ~50–75 MB | MIT / per-voice | Minimal RAM/CPU footprint for low-power hardware and 50+ languages (`pt-BR`, `pt-PT`, etc.). |

### 3.2 Speech-to-Text (STT) — Low-Latency CPU Recognition

| Engine | Role | CPU Speed | Size | Languages | Notes |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA Parakeet TDT 0.6B v3 (INT8 via `sherpa-onnx`)** | **Primary — Low-Latency CPU** | RTF ~0.03–0.05 | ~680 MB | 25 European languages incl. `pt` | Built-in punctuation and capitalization; fast enough for near-instant turn transcription on consumer CPUs. |
| **Whisper (`small` / `large-v3-turbo` INT8)** | **Secondary — `pt-BR` Accent Fidelity** | Real-time with VAD chunking | ~250–800 MB | 90+ languages | Strong Brazilian Portuguese dialect/accent robustness when Parakeet leans too `pt-PT`. |

### 3.3 Voice Activity Detection (VAD)

- **Silero VAD (ONNX, ~2 MB):** Runs continuously on incoming 16 kHz PCM frames to detect speech start/end (endpointing) and trigger immediate TTS cancellation (barge-in) when the user interrupts an agent.

---

## 4. Voice Avatar & Preset System

The differentiating feature of **Intérprete** is treating agent voices like customizable game avatars.

### 4.1 Preset Manifest Schema

Each voice preset lives as a declarative TOML file under `$DATA_DIR/voices/<id>.toml` (plus bundled read-only factory presets):

```toml
id = "tactical_mentor_br"
name = "Mentor Tático"
description = "Calm, grounded Brazilian Portuguese voice for advisory agents."
language = "pt-BR"
tags = ["calm", "deep", "mentor", "pt-br"]
engine = "kokoro" # "pocket_tts" | "kokoro" | "piper"

# Mode A: Vector blending (Kokoro)
[blend]
method = "slerp" # "slerp" | "linear"
components = [
  { voice = "pm_alex", weight = 0.70 },
  { voice = "pf_dora", weight = 0.30 }
]

# Mode B: Reference-based archetype / zero-shot cloning (Pocket TTS)
# [reference]
# audio_path = "refs/tactical_mentor.wav"   # 3-10s clean reference clip
# embedding_cache = "cache/tactical_mentor.bin"

[prosody]
speed = 1.02          # 0.50 .. 2.00
gain_db = 0.0         # -12.0 .. +12.0

[fx]
profile = "none"      # "none" | "codec_subtle" | "codec_tactical"
```

### 4.2 Authoring Capabilities

1. **Curated Archetype Pack:** Ship a starter catalog of distinct presets (e.g., *Mentor*, *Tactical*, *Analyst*, *Narrator*, *Companion*, *Neutral*) covering masculine, feminine, and neutral timbres in `pt-BR` and `en-US`.
2. **Vector Voice Blender (Kokoro):** Combine 2–4 base voice embeddings using **SLERP** (Spherical Linear Interpolation, preserving vocal energy/dynamics better than naive linear averaging) so a UI can expose real-time timbre sliders.
3. **Reference Voice Cloning (Pocket TTS):** Accept a 3–10 second WAV/PCM reference clip, extract and cache its speaker conditioning state locally, and synthesize speech in that voice without re-encoding the clip per request.
4. **Optional Codec DSP Profile:** Lightweight post-processing filter (`codec_subtle` / `codec_tactical` bandpass + subtle compression/squelch) for tactical radio aesthetics (such as Omunculus's Codec view), cleanly toggleable per preset or per call.
5. **Instant Audition (`POST /v1/voices/preview`):** Synthesize a short sample phrase from an unsaved preset/blend payload so users hear changes immediately while adjusting sliders.

---

## 5. API & Real-Time Protocol

Intérprete binds to a **Unix domain socket** by default for local sidecar usage, or **TCP** (`127.0.0.1:7740` by default). Binding to non-loopback interfaces requires Bearer token authentication.

### 5.1 System & Model Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness, loaded engines, active sessions, memory stats. |
| `GET` | `/v1/capabilities` | Installed models, supported engines, audio formats, and languages. |
| `GET` | `/v1/models` | Lists available/installed STT, TTS, and VAD models (OpenAI-compatible shape). |

### 5.2 Voice Avatar Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/voices` | List factory and user voice presets (filterable by `language`, `tag`, `engine`). |
| `GET` | `/v1/voices/:id` | Inspect a preset's full manifest. |
| `POST` | `/v1/voices` | Create a preset (JSON manifest or multipart with reference audio clip). |
| `PATCH` | `/v1/voices/:id` | Update blend weights, prosody, tags, or FX profile. |
| `DELETE` | `/v1/voices/:id` | Delete a user preset (factory presets are immutable). |
| `POST` | `/v1/voices/preview` | Ephemerally synthesize a sample line from an arbitrary preset/blend definition. |

### 5.3 OpenAI-Compatible Audio Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/audio/transcriptions` | Multipart audio (`wav`, `opus`, `pcm`, `mp3`) -> `{ text, language, duration_ms, segments? }`. |
| `POST` | `/v1/audio/speech` | JSON `{ model?, voice, input, response_format, speed?, language?, fx? }` -> chunked streaming audio (`pcm`, `wav`, `opus`). |

### 5.4 Real-Time Full-Duplex WebSocket (`WS /v1/realtime`)

Multiplexes JSON control messages and binary PCM16/Opus audio frames on a single connection for conversational voice turns:

- **Client → Server:**
  - `session.configure`: `{ stt_model?, language?, voice?, vad: { enabled, threshold?, silence_ms? }, input_format, output_format }`
  - Binary frame: raw microphone audio chunks (16 kHz mono PCM16 or Opus).
  - `stt.commit`: force finalization of buffered speech (push-to-talk mode).
  - `tts.speak`: `{ utterance_id, text, voice?, speed?, flush?: boolean }` (supports incremental LLM token/sentence streaming).
  - `tts.cancel`: `{ utterance_id? }` — immediately aborts synthesis and drains outgoing audio (barge-in).
- **Server → Client:**
  - `session.ready`: negotiated audio formats and active preset.
  - `vad.speech_start` / `vad.speech_end`: `{ timestamp_ms }` (drives live speaking indicator / waveform).
  - `stt.partial` / `stt.final`: `{ text, language, latency_ms }`.
  - `tts.audio_start`: `{ utterance_id, sample_rate, channels, format }`.
  - Binary frame: synthesized audio chunks streamed sentence-by-sentence.
  - `tts.audio_end` / `tts.cancelled`: `{ utterance_id, ttfa_ms, rtf }`.
  - `error`: `{ code, message, recoverable }`.

---

## 6. CLI & Operational Lifecycle

```text
interprete serve [--socket PATH | --listen HOST:PORT] [--config PATH]
interprete models list
interprete models pull <model-id>       # Downloads + verifies SHA-256 checksum
interprete models remove <model-id>
interprete voices list
interprete voices preview <id> --text "Olá, pronto para começar."
interprete voices create ...
interprete doctor                       # Checks CPU features (AVX2/NEON), models, latency
```

### Resource & Memory Lifecycle

- **Lazy model loading:** Models load on first request (or at startup when listed in `preload = [...]`).
- **Idle eviction:** Unload inactive STT/TTS sessions after configurable `idle_unload_secs` (default `300s`) to return RAM to the host.
- **Bounded concurrency:** Configurable worker pool (`max_stt_concurrency`, `max_tts_concurrency`) and explicit `CAPACITY_EXHAUSTED` errors under overload instead of OOM.

---

## 7. Omunculus Integration Contract

Intérprete requires zero coupling to Omunculus internals; integration happens purely through configuration and protocol:

1. **Service configuration in Omunculus (`config.toml`):**
   ```toml
   [voice]
   url = "unix:///run/user/1000/interprete.sock" # or "http://127.0.0.1:7740"
   token = "secret:INTERPRETE_TOKEN"             # optional for remote hosts
   ```
2. **Per-agent avatar voice (`[agents.<slug>]`):**
   ```toml
   [agents.planner]
   voice = "tactical_mentor_br"
   voice_speed = 1.05
   ```
3. **Codec view flow (`apps/chat/CodecView.qml`):**
   - Agent settings UI queries `GET /v1/voices` and auditions presets/sliders via `POST /v1/voices/preview`.
   - Active Codec call opens `WS /v1/realtime`: push-to-talk or Silero VAD streams mic audio -> `stt.final` submits user message to Omunculus -> streamed agent text is chunked on sentence boundaries -> `tts.speak` streams audio back while updating the Codec signal/waveform meter -> speaking or pressing interrupt sends `tts.cancel`.

---

## 8. Non-Functional Requirements & Security

| Category | Target / Invariant |
| --- | --- |
| **TTS Latency (TTFA)** | `< 400 ms` Time-To-First-Audio on a modern 4-core x86_64/ARM64 CPU (first sentence chunk). |
| **STT Latency** | `< 350 ms` from end-of-speech (VAD silence) to `stt.final` for utterances under 15s (Parakeet INT8). |
| **Barge-In Cancellation** | `< 50 ms` from `tts.cancel` to halted audio emission. |
| **Idle Footprint** | `< 50 MB` RSS when models are unloaded. |
| **Privacy** | 100% offline inference after model download; zero telemetry; microphone and synthesized audio are never written to disk except explicit user-uploaded voice reference clips. |
| **Security** | Loopback/Unix socket by default; mandatory Bearer token on non-loopback binds; strict size/duration/format validation on reference audio uploads (max 30s, max 5 MB, path traversal blocked); SHA-256 verification on all downloaded model artifacts. |
| **Observability** | Structured JSON logs (`tracing`, never logging user transcript content at `info` level by default) + latency/RTF metrics. |

---

## 9. Phased Roadmap

### Phase 1 — Core Foundation & Batch HTTP API
- Bootstrap repository (`mise.toml`, `scripts/`, CI checks, `docs/` skeleton per `AGENTS.md`).
- Implement CLI (`serve`, `models`, `doctor`), SHA-256 model registry, and Unix socket / TCP server.
- Integrate `sherpa-onnx` CPU runtime with **Parakeet TDT 0.6B v3 INT8** (STT) and **Kokoro-82M ONNX** (TTS).
- Ship OpenAI-compatible `POST /v1/audio/transcriptions` and `POST /v1/audio/speech` (with streaming chunked PCM/WAV).

### Phase 2 — Voice Avatar & Preset Engine
- Implement Voice Preset Store (`voices/*.toml`) and `/v1/voices` CRUD + `/v1/voices/preview`.
- Add **SLERP / linear voice vector blending** for Kokoro-82M.
- Integrate **Pocket TTS (ONNX)** with reference-clip embedding extraction and caching for zero-shot archetypes and custom user voices.
- Ship curated `pt-BR` and `en-US` starter archetype pack + optional Codec radio DSP profile.

### Phase 3 — Real-Time Full-Duplex Streaming
- Implement `WS /v1/realtime` with **Silero VAD** endpointing, streaming sentence chunker for incremental LLM text, and `< 50 ms` barge-in (`tts.cancel`).
- Add optional **Whisper INT8** STT backend and **Piper** ultra-light TTS fallback.
- Add latency/RTF benchmark suite (`mise run bench`) and synthetic-audio E2E tests.

### Phase 4 — Packaging & Omunculus Codec Integration
- Release standalone binaries (Linux x86_64/ARM64), container image, and `mise` install support.
- Wire `[voice]` and per-agent `voice` config into Omunculus and connect `CodecView` live audio streaming and avatar voice picker.

---

## 10. Open Decisions Before Phase 1 Kickoff

1. **Primary implementation language:** Confirm **Rust** (`axum` + `sherpa-onnx` / `ort`) for single-binary distribution and low overhead (alternative: Go with `sherpa-onnx-go` or C++).
2. **First TTS engine in Phase 1:** Start with **Kokoro-82M ONNX** (simpler integration, native `pt-BR` + instant SLERP blending) and add **Pocket TTS** in Phase 2, or prioritize **Pocket TTS** first for zero-shot reference archetypes?
3. **Default audio format for `WS /v1/realtime`:** Raw **PCM16** first (zero codec overhead on localhost/LAN) with **Opus** added for remote/WAN connections?
