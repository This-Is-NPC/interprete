# Install Intérprete and Test Voices in the Web Playground

**The question:** How do I install Intérprete, download local ONNX models, and test voices in the built-in Web Playground? This guide is standalone.

## Prerequisites

- Linux `x86_64` or `aarch64` CPU (AVX2, AVX-512, or NEON recommended).
- `libopus` installed on the host (for example `opus` on Arch, `libopus0` / `libopus-dev` on Debian/Ubuntu, or `opus` / `opus-devel` on Fedora).
- `libonnxruntime.so` installed on the host (from a distro package, an official ONNX Runtime release archive pointed to by `ORT_DYLIB_PATH`, or an existing `onnxruntime` wheel under `~/.cache/uv/archive-v0`).
- Optional when building from source: `mise`, `cmake`, and a C compiler.
- Optional for Kokoro-82M or Piper pt-BR phonemization: `espeak-ng`.

## 1. Install the `interprete` binary

### Option A: Prebuilt `v0.1.0` release binary (Linux `x86_64`)

Download the Linux `x86_64` archive from the [GitHub Releases](https://github.com/This-Is-NPC/interprete/releases) page, verify `SHA256SUMS`, extract `interprete`, and place it on your `PATH` (for Linux `aarch64`, build from source using Option B):

```bash
mkdir -p ~/.local/bin
tar -xzf interprete-v0.1.0-linux-x86_64.tar.gz --strip-components=1 -C ~/.local/bin interprete-v0.1.0-linux-x86_64/interprete
chmod +x ~/.local/bin/interprete
interprete --version
```

### Option B: Build from source

Clone the repository and compile the release binary with `mise`:

```bash
git clone https://github.com/This-Is-NPC/interprete.git
cd interprete
mise install
mise run build
./target/release/interprete --version
```

**Expected result:** `interprete --version` prints the installed binary version without missing shared-library errors.

## 2. Verify runtime libraries with `interprete doctor`

If `libonnxruntime.so` is not installed in a standard system directory (`/usr/lib`, `/usr/lib/x86_64-linux-gnu`, `/usr/lib/aarch64-linux-gnu`, `/usr/local/lib`, `/usr/lib64`) or `~/.cache/uv/archive-v0`, point `ORT_DYLIB_PATH` at the shared library:

```bash
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
interprete doctor
```

Use `interprete doctor --json` for machine-readable output.

**Expected result:** `interprete doctor` prints detected CPU SIMD features, the resolved `libonnxruntime.so` path, and the catalog of available models with their installation status.

## 3. Download local ONNX models

Inspect the built-in catalog and pull the engines you want to use. Every download uses HTTPS, verifies pinned SHA-256 checksums, and installs atomically under `$DATA_DIR/models/<model-id>/`:

```bash
interprete models list

# Text-to-Speech (pick one or more)
interprete models pull supertonic-2-onnx
interprete models pull pocket-tts-onnx
interprete models pull piper-pt-br-faber

# Speech-to-Text (pick one or both)
interprete models pull parakeet-tdt-0.6b-v3-int8
interprete models pull whisper-small-int8

# Voice Activity Detection (for WS /v1/realtime)
interprete models pull silero-vad
```

You can also skip CLI TTS pulls and download missing TTS models with one click inside the Web Playground (`POST /v1/models/{id}/pull`).

**Expected result:** `interprete models list` marks each downloaded model as installed.

## 4. Launch the server and open the Web Playground

Start Intérprete on loopback TCP and open `http://127.0.0.1:7740/` in a browser:

```bash
interprete serve --listen 127.0.0.1:7740
```

Inside the offline Web Playground (`GET /`):

1. Pick an engine under **Modelo de voz** and a voice under **Voz**:
   - **Supertonic 2** (`supertonic-2-onnx`, default `pt-BR`, 44.1 kHz): `M1`–`M5` and `F1`–`F5`.
   - **Pocket TTS** (`pocket-tts-onnx`, `pt-BR`, 24 kHz): 10 built-in voices (`default_pt`, `alba`, `announcer`, `bruno`, `rafael`, `diego`, `clara`, `sofia`, `helena`, `luiza`).
   - **Piper** (`piper-pt-br-faber`, `pt-BR`, 22.05 kHz): `faber` and `cadu`.
   - **Kokoro-82M** (`kokoro-82m-onnx`, 24 kHz): `pm_alex`, `pf_dora`, `pm_santa`, `am_michael`, `af_heart`.
2. If the selected model is not installed yet, click **Baixar modelo agora** in the banner to trigger a SHA-256 verified download.
3. Expand **Opções avançadas** to try:
   - **Velocidade** (`0.50×`–`2.00×`) and **Efeito Rádio** (`codec_subtle` or `codec_tactical`).
   - **Misturar 2 vozes (blend)** for Supertonic 2 and Kokoro-82M SLERP voice blending.
   - **Clonar voz (Pocket TTS)** to upload an inline zero-shot WAV reference clip (up to `5 MiB`, `1.0–30.0 s`; processed strictly in memory and never saved to disk).
4. Enter text and click **Ouvir** (or press `Ctrl+Enter`).

**Expected result:** The audio player loads and plays the synthesized clip, displaying synthesis latency in the status line. Zero audio files or voice presets are written to disk.

## 5. Synthesize directly from the CLI

List built-in voices or generate audio straight from the terminal without running the daemon:

```bash
interprete voices list --language pt-BR

# Write a WAV file using Pocket TTS voice "sofia"
interprete speak \
  --text "Olá! Canal local pronto para uso." \
  --voice sofia \
  --output out.wav

# Write raw audio bytes to stdout (status messages go to stderr)
interprete speak \
  --text "Transmissão confirmada." \
  --voice M1 \
  --format wav \
  --output - > stdout.wav
```

Omitting `--voice` uses `defaults.tts_voice` (`M1`). Supported formats are `wav`, `pcm`, and `opus`.

**Expected result:** `out.wav` and `stdout.wav` contain complete playable audio with automatic `250 ms` leading and `120 ms` trailing silence margins; `--output -` emits clean binary bytes on `stdout` and status text on `stderr`.

## Troubleshooting

- **`RUNTIME_UNAVAILABLE` (`503`):** `libonnxruntime.so` could not be located or loaded. Run `interprete doctor` to inspect auto-discovery, verify that the library matches your CPU architecture (`x86_64` vs `aarch64`), and set `ORT_DYLIB_PATH=/absolute/path/to/libonnxruntime.so` (or `runtime.ort_dylib_path` in `config.toml`).
- **`MODEL_NOT_INSTALLED` (`503`):** The selected engine's ONNX files are missing from `$DATA_DIR/models/<id>/`. Run `interprete models pull <model-id>` or click **Baixar modelo agora** in the Web Playground.
- **Audio onset clipping or wrong playback speed/pitch:** Batch synthesis (`POST /v1/audio/speech` and `interprete speak`) automatically pads `250 ms` leading and `120 ms` trailing silence to prevent Bluetooth or audio-device wake-up clipping. Each TTS engine outputs at its native sample rate (`44.1 kHz` for Supertonic 2, `24 kHz` for Pocket TTS and Kokoro-82M, `22.05 kHz` for Piper). When requesting `--format pcm` (headerless signed 16-bit little-endian mono), pass the engine's native sample rate to your player, or use `wav`/`opus` for self-describing headers.

## Next Guides

- [HTTP Audio & Real-Time WebSocket API](how-to-http-and-realtime-api.md)
- [Self-Hosting with Unix Sockets, Systemd, and Protected TCP](how-to-self-host.md)
- [Configuration Reference](configuration.md)
- [Documentation Map](README.md)
