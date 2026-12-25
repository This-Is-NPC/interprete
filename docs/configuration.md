# Configuration Reference

Intérprete loads configuration in order of precedence: CLI flags > environment variables > TOML config file (`--config PATH`) > built-in defaults.

## Server & Security

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `server.socket` | `INTERPRETE_SOCKET` | `$XDG_RUNTIME_DIR/interprete.sock` -> `$XDG_STATE_HOME/interprete/interprete.sock` -> `$HOME/.local/state/interprete/interprete.sock` -> `$DATA_DIR/interprete.sock` | Unix domain socket path when `--listen` is not set. Parent directory is created/chmodded to `0o700`, socket file to `0o600`; refuses to overwrite non-sockets or an active listener. |
| `server.listen` | `INTERPRETE_LISTEN` | *(unset)* | TCP bind address (e.g. `127.0.0.1:7740`). Overrides `server.socket` (mutually exclusive with `--socket` on CLI). |
| `server.auth_token` | `INTERPRETE_AUTH_TOKEN` | *(unset)* | Bearer token. Mandatory when `server.listen` binds to a non-loopback address (`UNAUTHORIZED` otherwise). Whitespace-only values in TOML fail startup with `VALIDATION_ERROR`; valid tokens are trimmed; empty/whitespace env values are ignored. Redacted in `Debug` output. |

## Storage & Runtime

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `storage.data_dir` | `INTERPRETE_DATA_DIR` | `$XDG_DATA_HOME/interprete` -> `$HOME/.local/share/interprete` -> `.interprete-data` | Root directory for downloaded ONNX models (`models/`). Only absolute `XDG_DATA_HOME` / `HOME` values are used before falling back to `.interprete-data`. |
| `runtime.ort_dylib_path` | `ORT_DYLIB_PATH` | *(auto-discovered)* | Explicit path to `libonnxruntime.so`. Auto-discovery checks `ORT_DYLIB_PATH`, standard/multiarch paths (`/usr/lib/libonnxruntime.so`, `/usr/lib/x86_64-linux-gnu/libonnxruntime.so`, `/usr/lib/aarch64-linux-gnu/libonnxruntime.so`, `/usr/local/lib/libonnxruntime.so`, `/usr/lib64/libonnxruntime.so`, `/opt/homebrew/lib/libonnxruntime.dylib`, `/usr/local/lib/libonnxruntime.dylib`), a direct `<hash>/onnxruntime/capi/` scan of `~/.cache/uv/archive-v0`, and a bounded recursive fallback scan of `~/.cache/uv/archive-v0` (up to 256 dirs, depth 5, newest version first). |
| `runtime.intra_threads` | *(TOML only)* | CPU cores / 2 (min 1) | ONNX Runtime intra-op CPU threads per session (capped at `4` for Pocket TTS). |
| `runtime.idle_unload_secs` | `INTERPRETE_IDLE_UNLOAD_SECS` | `300` | Seconds of inactivity before evicting loaded STT/TTS/VAD models from RAM (`0` disables idle eviction). Non-integer values in `INTERPRETE_IDLE_UNLOAD_SECS` fail startup with `VALIDATION_ERROR`. |
| `runtime.preload` | *(TOML only)* | `[]` | Model IDs validated at daemon startup (`ModelService::preload_installed`) when already installed and registered; unknown or uninstalled IDs are logged and skipped. |
| `runtime.max_stt_concurrency` | *(TOML only)* | `2` | Maximum concurrent STT inference jobs (`429 CAPACITY_EXHAUSTED` when exceeded). |
| `runtime.max_tts_concurrency` | *(TOML only)* | `2` | Maximum concurrent TTS inference jobs (`429 CAPACITY_EXHAUSTED` when exceeded). |

## Defaults

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `defaults.stt_model` | *(TOML only)* | `parakeet-tdt-0.6b-v3-int8` | Default STT model ID (supports `parakeet-tdt-0.6b-v3-int8` and `whisper-small-int8`). |
| `defaults.tts_voice` | *(TOML only)* | `M1` | Default base voice ID (Supertonic 2 `pt-BR`) for `WS /v1/realtime` sessions and `interprete speak` when `--voice` is omitted. |
| `defaults.vad_model` | *(TOML only)* | `silero-vad` | Default VAD model ID. |

## HTTP Security & Limits

- **Bearer Authentication:** When `server.auth_token` is set, every HTTP and WebSocket request must supply `Authorization: Bearer <token>` (case-insensitive `Bearer` scheme, SHA-256 constant-time comparison). Failures return `401 UNAUTHORIZED` with `WWW-Authenticate: Bearer`.
- **Loopback `Host` & `Origin` Protection:** When `server.auth_token` is unset, `Host` headers must target a loopback address (`localhost`, `127.0.0.1`, `[::1]`, `::1`; duplicate or non-loopback `Host` headers return `403 FORBIDDEN`). Mutating HTTP methods (`POST`, `PUT`, `DELETE`, `PATCH`), `/v1/realtime`, and requests carrying `Upgrade` reject duplicate, malformed, `null`, or non-loopback cross-origin `Origin` headers with `403 FORBIDDEN`.
- **Web Playground Headers (`GET /`):** Responds with `Content-Security-Policy: default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' blob:; connect-src 'self' ws: wss:; frame-ancestors 'none'`, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`.
- **Per-Route Request Body Limits** (oversized requests return `413 PAYLOAD_TOO_LARGE` JSON):
  - `POST /v1/audio/transcriptions`: `32 MiB` (rejects duplicate `file`/`audio` multipart parts)
  - `POST /v1/audio/speech`: `10 MiB` (input text capped at `16,384` characters; Pocket TTS inline `reference_audio_b64` capped at `5 MiB` decoded WAV and `1.0–30.0 s`)
  - All other HTTP routes: `256 KiB`
- **WebSocket Limits (`WS /v1/realtime`):**
  - Max concurrent sessions: `16` (`429 CAPACITY_EXHAUSTED` on excess upgrades)
  - Max message size: `512 KiB`; max frame size: `256 KiB`; outbound write timeout: `10 s`
  - Max buffered incoming speech audio: `60 s` (`960,000` samples at `16 kHz`)
  - Max buffered streaming TTS text: `8,192` characters
  - `vad.threshold` must be finite in `(0.0, 1.0]`; `vad.silence_ms` must be in `10..=10,000`

## CLI Reference

Global options: `--config PATH` (`INTERPRETE_CONFIG`), `--data-dir PATH` (`INTERPRETE_DATA_DIR`).

```text
interprete serve [--socket PATH] [--listen HOST:PORT] [--auth-token TOKEN]
interprete models list [--json]
interprete models pull <model-id>
interprete models remove <model-id>
interprete voices list [--language LANG] [--json]
interprete speak --text "<text>" [--voice ID] [--format wav|pcm|opus] --output <PATH|->
interprete doctor [--json]
interprete bench [--iterations N] [--json]
```

- `interprete speak` requires `--output PATH` (write audio to file) or `--output -` (write raw audio bytes to `stdout`). Status messages are written to `stderr`, and omitting `--voice` falls back to `defaults.tts_voice` (`M1`).
- `interprete bench` runs CPU latency and RTF benchmarks across installed ONNX engines (`--iterations N` controls measured runs per engine; `--json` emits structured results).
