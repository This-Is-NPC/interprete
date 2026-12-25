# Self-Host Intérprete with Unix Sockets, Systemd, and Protected TCP

**The question:** How do I run Intérprete as a local Unix-socket systemd service or on a protected LAN/VPS host? This guide is standalone.

## Prerequisites

- `interprete` binary installed (for example `/usr/local/bin/interprete` or `~/.local/bin/interprete`).
- `libopus` and `libonnxruntime.so` installed on the host.
- ONNX models downloaded into your configured `storage.data_dir` (`interprete models pull ...`).
- `systemd` available for running a user or system service.

## 1. Run locally over the default Unix domain socket

When neither `--listen` nor `server.listen` is set, Intérprete binds a local Unix domain socket with `0o700` parent directory permissions and `0o600` socket file permissions:

```bash
interprete serve
```

By default the socket path resolves to `$XDG_RUNTIME_DIR/interprete.sock` (falling back to `$XDG_STATE_HOME/interprete/interprete.sock`, `$HOME/.local/state/interprete/interprete.sock`, or `$DATA_DIR/interprete.sock`). Verify with `curl --unix-socket`:

```bash
curl -sS --unix-socket "$XDG_RUNTIME_DIR/interprete.sock" \
  http://localhost/health
```

**Expected result:** `200 OK` JSON from `/health` while exposing zero TCP ports; `ls -l "$XDG_RUNTIME_DIR/interprete.sock"` shows `srw-------` (`0600`).

## 2. Create `/etc/interprete/config.toml` for LAN/VPS hosting

Create a configuration file for your deployment. Non-loopback TCP binds require a Bearer token (`server.auth_token` or `INTERPRETE_AUTH_TOKEN`). For untrusted networks, terminate TLS in front of Intérprete using a reverse proxy (such as Caddy or Nginx).

```toml
# /etc/interprete/config.toml
[server]
# Omit `listen` and set `socket = "/run/interprete/interprete.sock"` for local-only Unix socket mode.
listen = "0.0.0.0:7740"
# Prefer injecting `INTERPRETE_AUTH_TOKEN` via a 0600 EnvironmentFile instead of plaintext TOML.
# auth_token = "<strong-random-token>"

[storage]
data_dir = "/var/lib/interprete"

[runtime]
# Explicit path if not auto-discovered from system paths or ~/.cache/uv/archive-v0
# ort_dylib_path = "/usr/lib/libonnxruntime.so"
intra_threads = 4
idle_unload_secs = 300
preload = ["silero-vad", "supertonic-2-onnx", "parakeet-tdt-0.6b-v3-int8"]
max_stt_concurrency = 2
max_tts_concurrency = 2

[defaults]
stt_model = "parakeet-tdt-0.6b-v3-int8"
tts_voice = "M1"
vad_model = "silero-vad"
```

Validate configuration parsing before starting the service:

```bash
interprete --config /etc/interprete/config.toml doctor
```

**Expected result:** `interprete doctor` exits `0`, prints the resolved ONNX Runtime library path, and lists installed models under `storage.data_dir`.

## 3. Configure a user `systemd` service (`interprete.service`)

Store the Bearer token in a `0600` environment file so secrets stay out of unit files and process arguments:

```bash
mkdir -p ~/.config/interprete ~/.config/systemd/user
umask 077
printf 'INTERPRETE_AUTH_TOKEN=%s\n' "$(openssl rand -hex 32)" > ~/.config/interprete/env
chmod 600 ~/.config/interprete/env
```

Create `~/.config/systemd/user/interprete.service`:

```ini
[Unit]
Description=Intérprete local STT/TTS speech daemon
After=network-online.target

[Service]
Type=simple
EnvironmentFile=%h/.config/interprete/env
ExecStart=%h/.local/bin/interprete --config /etc/interprete/config.toml serve
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

Reload, enable, and verify the service:

```bash
systemctl --user daemon-reload
systemctl --user enable --now interprete.service
systemctl --user status interprete.service

TOKEN=$(cut -d= -f2- ~/.config/interprete/env)
curl -sS -H "Authorization: Bearer ${TOKEN}" http://127.0.0.1:7740/health
```

**Expected result:** `systemctl --user status` reports `active (running)` and `/health` returns `200 OK` JSON when the Bearer token header is supplied.

## 4. Use the Web Playground with an optional in-memory Bearer token

When `server.auth_token` is set on Intérprete, every HTTP and WebSocket route (including `GET /`) enforces `Authorization: Bearer <token>`. When accessing the playground through a reverse proxy that serves `GET /` (or over an authenticated loopback setup):

1. Open the Web Playground and expand **Opções avançadas**.
2. Paste your token into **Bearer Token (opcional)**.
3. The playground stores the token strictly in JavaScript memory for the active browser tab (never written to `localStorage`) and automatically attaches `Authorization: Bearer <token>` on `/v1/models`, `/v1/voices`, `/v1/models/{id}/pull`, and `/v1/audio/speech` requests.

Note that browser `WebSocket` APIs cannot attach custom `Authorization` headers; use server-side or native clients (or reverse-proxy auth) for authenticated `WS /v1/realtime` connections.

**Expected result:** Model statuses refresh without `401` errors, and synthesis succeeds using the in-memory Bearer token.

## 5. Run CPU benchmarks to tune `intra_threads` and concurrency

Measure live CPU latency and RTF on your target machine using `interprete bench` (or `mise run bench` from a source checkout):

```bash
interprete --config /etc/interprete/config.toml bench --iterations 5
interprete --config /etc/interprete/config.toml bench --iterations 5 --json
```

Use the measured timings to balance `runtime.intra_threads` against `runtime.max_stt_concurrency` and `runtime.max_tts_concurrency`:

- Keep `intra_threads * active_jobs` at or below your physical CPU core count to avoid thread oversubscription.
- Pocket TTS automatically caps ONNX Runtime intra-op threads at `4` internally.
- Set `idle_unload_secs = 0` on dedicated hosts if you want preloaded models to stay resident in RAM indefinitely.

**Expected result:** `interprete bench` prints per-engine `Cold ms`, `Warm Median ms`, `Warm p95 ms`, `Audio ms`, and `RTF` across installed ONNX engines so you can verify latency and throughput targets for your hardware.

## Troubleshooting

- **`UNAUTHORIZED` at startup on non-loopback bind:** Intérprete refuses to bind non-loopback TCP addresses (such as `0.0.0.0:7740` or a LAN IP) unless `server.auth_token` or `INTERPRETE_AUTH_TOKEN` is set to a non-empty value (`NFR-05`). Configure a token or bind to `127.0.0.1:7740` / Unix socket.
- **Stale socket or non-socket path error (`VALIDATION_ERROR`):** On Unix socket startup, Intérprete automatically removes an unreferenced stale socket file, but refuses to overwrite a regular file/directory (`refusing to overwrite non-socket path`) or a socket with a live listener (`another instance is already listening on socket`). Stop the existing daemon or remove the non-socket path before retrying.
- **`401 UNAUTHORIZED` with `WWW-Authenticate: Bearer`:** The request is missing `Authorization: Bearer <token>` or the token does not match (verified in constant time via SHA-256). Confirm your `EnvironmentFile` is readable (`0600`), contains no accidental surrounding quotes, and that any reverse proxy forwards the `Authorization` header unchanged.

## Next Guides

- [Install Intérprete and Test Voices in the Web Playground](how-to-install-and-playground.md)
- [HTTP Audio & Real-Time WebSocket API](how-to-http-and-realtime-api.md)
- [Configuration Reference](configuration.md)
- [System Design](design.md)
