# Configuration Reference

Intérprete loads configuration in order of precedence: CLI flags > environment variables > TOML config file (`--config PATH`) > built-in defaults.

## Server & Security

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `server.socket` | `INTERPRETE_SOCKET` | `$XDG_RUNTIME_DIR/interprete.sock` (fallback `/tmp/interprete.sock`) | Unix domain socket path when `--listen` is not set. |
| `server.listen` | `INTERPRETE_LISTEN` | *(unset)* | TCP bind address (e.g. `127.0.0.1:7740`). Overrides `server.socket`. |
| `server.auth_token` | `INTERPRETE_AUTH_TOKEN` | *(unset)* | Bearer token. Mandatory when `server.listen` binds to a non-loopback address. |

## Storage & Runtime

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `storage.data_dir` | `INTERPRETE_DATA_DIR` | `$XDG_DATA_HOME/interprete` (fallback `~/.local/share/interprete`) | Root directory for downloaded ONNX models (`models/`). |
| `runtime.ort_dylib_path` | `ORT_DYLIB_PATH` | *(auto-discovered)* | Explicit path to `libonnxruntime.so`. |
| `runtime.intra_threads` | *(TOML only)* | CPU cores / 2 (min 1) | ONNX Runtime intra-op CPU threads per session. |
| `runtime.idle_unload_secs` | `INTERPRETE_IDLE_UNLOAD_SECS` | `300` | Seconds of inactivity before evicting loaded STT/TTS/VAD models from RAM. |
| `runtime.preload` | *(TOML only)* | `[]` | Model IDs configured for startup preloading. |
| `runtime.max_stt_concurrency` | *(TOML only)* | `2` | Maximum concurrent STT inference jobs (`CAPACITY_EXHAUSTED` when exceeded). |
| `runtime.max_tts_concurrency` | *(TOML only)* | `2` | Maximum concurrent TTS inference jobs (`CAPACITY_EXHAUSTED` when exceeded). |

## Defaults

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `defaults.stt_model` | *(TOML only)* | `parakeet-tdt-0.6b-v3-int8` | Default STT model ID. |
| `defaults.tts_voice` | *(TOML only)* | `M1` | Default base voice ID (Supertonic 2 `pt-BR`) for `WS /v1/realtime` sessions and `interprete speak` when `voice` is omitted. |
| `defaults.vad_model` | *(TOML only)* | `silero-vad` | Default VAD model ID. |

## CLI Reference

Global options: `--config PATH` (`INTERPRETE_CONFIG`), `--data-dir PATH` (`INTERPRETE_DATA_DIR`).

```text
interprete serve [--socket PATH] [--listen HOST:PORT] [--auth-token TOKEN]
interprete models list [--json]
interprete models pull <model-id>
interprete models remove <model-id>
interprete voices list [--language LANG] [--json]
interprete speak --text "<text>" [--voice ID] [--format wav|pcm|opus] [--output PATH]
interprete doctor [--json]
```
