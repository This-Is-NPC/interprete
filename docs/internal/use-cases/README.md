# Use Cases

## Actors

- **Consumer** — Omunculus Codec view, third-party app, or HTTP/WS client consuming Intérprete APIs.
- **Operator** — Human user or system administrator running the `interprete` CLI (`serve`, `models`, `voices`, `speak`, `doctor`).
- **Model Registry Host** — Remote HTTPS host serving ONNX model artifacts during `models pull`.

## Groups

| File | Scope | Use Cases |
| --- | --- | --- |
| [ops.md](ops.md) | Daemon health, capabilities, diagnostics, and secure binding | `UC-ops-01` |
| [models.md](models.md) | Model listing, SHA-256 download, lazy loading, and idle eviction | `UC-models-01` |
| [voices.md](voices.md) | Read-only base voice discovery and stateless inline `VoiceSpec` validation/blending | `UC-voices-01` |
| [audio.md](audio.md) | OpenAI-compatible batch STT transcription and stateless streaming TTS synthesis | `UC-audio-01`, `UC-audio-02` |
| [realtime.md](realtime.md) | Full-duplex `WS /v1/realtime` streaming with PCM16/Opus, VAD, inline voices, and barge-in | `UC-realtime-01` |
