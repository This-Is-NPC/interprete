# Configuration Reference

Intérprete loads configuration in order of precedence: CLI flags > environment variables (`INTERPRETE_*`) > TOML config file (`--config PATH` or `$XDG_CONFIG_HOME/interprete/config.toml`) > built-in defaults.

## Server & Security

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `server.socket` | `INTERPRETE_SOCKET` | `$XDG_RUNTIME_DIR/interprete.sock` (fallback `/tmp/interprete.sock`) | Unix domain socket path when `--listen` is not set. |
| `server.listen` | `INTERPRETE_LISTEN` | *(unset)* | TCP bind address (e.g. `127.0.0.1:7740`). Overrides `server.socket`. |
| `server.auth_token` | `INTERPRETE_AUTH_TOKEN` | *(unset)* | Bearer token. Mandatory when `server.listen` binds to a non-loopback address. |

## Storage & Models

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `storage.data_dir` | `INTERPRETE_DATA_DIR` | `$XDG_DATA_HOME/interprete` (fallback `~/.local/share/interprete`) | Root directory for `models/`, `voices/`, `refs/`, and `cache/`. |
| `runtime.ort_dylib_path` | `ORT_DYLIB_PATH` | *(system default)* | Explicit path to `libonnxruntime.so` / `.dylib` / `.dll`. |
| `runtime.intra_threads` | `INTERPRETE_INTRA_THREADS` | CPU cores / 2 (min 1) | ONNX Runtime intra-op CPU threads per session. |
| `runtime.idle_unload_secs` | `INTERPRETE_IDLE_UNLOAD_SECS` | `300` | Seconds of inactivity before evicting loaded STT/TTS models from RAM. |
| `runtime.preload` | `INTERPRETE_PRELOAD` | `[]` | Comma-separated model IDs to load at daemon startup. |
| `runtime.max_stt_concurrency` | `INTERPRETE_MAX_STT_CONCURRENCY` | `2` | Maximum concurrent STT inference jobs (`CAPACITY_EXHAUSTED` when exceeded). |
| `runtime.max_tts_concurrency` | `INTERPRETE_MAX_TTS_CONCURRENCY` | `2` | Maximum concurrent TTS inference jobs (`CAPACITY_EXHAUSTED` when exceeded). |

## Defaults & Limits

| Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `defaults.stt_model` | `INTERPRETE_DEFAULT_STT_MODEL` | `parakeet-tdt-0.6b-v3-int8` | Default STT model ID. |
| `defaults.tts_voice` | `INTERPRETE_DEFAULT_VOICE` | `tactical_mentor_br` | Default voice preset ID. |
| `defaults.vad_model` | `INTERPRETE_DEFAULT_VAD_MODEL` | `silero-vad` | Default VAD model ID. |
| `limits.max_ref_audio_bytes` | `INTERPRETE_MAX_REF_AUDIO_BYTES` | `5242880` (5 MiB) | Maximum upload size for voice reference clips. |
| `limits.max_ref_audio_secs` | `INTERPRETE_MAX_REF_AUDIO_SECS` | `30.0` | Maximum duration for voice reference clips. |
| `limits.min_ref_audio_secs` | `INTERPRETE_MIN_REF_AUDIO_SECS` | `1.0` | Minimum duration for voice reference clips. |

## CLI Reference

```text
interprete serve [--socket PATH | --listen HOST:PORT] [--config PATH] [--auth-token TOKEN]
interprete models list
interprete models pull <model-id>
interprete models remove <model-id>
interprete voices list [--language LANG] [--tag TAG] [--engine ENGINE]
interprete voices preview <id> --text "<text>" [--output PATH]
interprete voices create --id <id> --name <name> --language <lang> --engine <engine> [...]
interprete doctor
```
