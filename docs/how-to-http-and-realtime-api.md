# Integrate the HTTP Audio API and Real-Time WebSocket

**The question:** How do I integrate Intérprete's HTTP Audio API and real-time WebSocket (`WS /v1/realtime`) from an application or AI agent? This guide is standalone.

## Prerequisites

- Intérprete running on loopback TCP (for example `interprete serve --listen 127.0.0.1:7740`) or a Unix domain socket.
- Installed ONNX models for the endpoints you call:
  - TTS: `supertonic-2-onnx`, `pocket-tts-onnx`, `piper-pt-br-faber`, or `kokoro-82m-onnx`
  - STT: `parakeet-tdt-0.6b-v3-int8` and/or `whisper-small-int8`
  - VAD (for `WS /v1/realtime` speech endpointing): `silero-vad`
- `curl` for HTTP examples; `python3` with `websockets` (or any WebSocket client) for `WS /v1/realtime`.

## 1. Inspect available voices and models

Query the read-only voice catalog and model installation state:

```bash
curl -sS "http://127.0.0.1:7740/v1/voices?language=pt-BR"
curl -sS "http://127.0.0.1:7740/v1/models"
```

You can also filter `/v1/voices` by engine (for example `?language=pt-BR&engine=pocket_tts`).

**Expected result:** Both endpoints return `200 OK` JSON envelopes with `{ "object": "list", "data": [...] }`. `/v1/models` reports each model's `installed` and `loaded` flags; `/v1/voices` returns `{ "id", "engine", "language" }` entries.

## 2. Synthesize speech with `POST /v1/audio/speech`

Intérprete is strictly stateless for voices: callers send either a bare OpenAI-compatible base voice name or an inline `VoiceSpec` JSON object on every request.

### Example A: Simple base voice string

Bare voice strings automatically resolve to their owning engine (`"M1"` -> Supertonic 2, `"sofia"` -> Pocket TTS, `"faber"` -> Piper, `"pm_alex"` -> Kokoro-82M):

```bash
curl -sS -X POST http://127.0.0.1:7740/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "voice": "sofia",
    "input": "Canal operacional. Pronto para receber comandos.",
    "response_format": "wav",
    "language": "pt-BR"
  }' \
  --output sofia.wav
```

### Example B: Inline SLERP `VoiceSpec` blend + `codec_tactical` radio FX + `opus` output

Blend 1–4 base voices (supported on `supertonic` and `kokoro`) using Spherical Linear Interpolation (`slerp`) or `linear` weights, adjust prosody (`speed` in `0.50..=2.00`, `gain_db` in `-12.0..=12.0`), apply tactical radio DSP (`codec_tactical`), and return Ogg/Opus:

```bash
curl -sS -X POST http://127.0.0.1:7740/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "voice": {
      "engine": "supertonic",
      "blend": {
        "method": "slerp",
        "components": [
          { "voice": "M1", "weight": 0.65 },
          { "voice": "M3", "weight": 0.35 }
        ]
      },
      "prosody": { "speed": 1.05, "gain_db": 0.0 },
      "fx": { "profile": "codec_tactical" }
    },
    "input": "Atenção equipe, relatório confirmado no setor norte.",
    "response_format": "opus",
    "language": "pt-BR"
  }' \
  --output tactical.ogg
```

### Example C: Inline Pocket TTS zero-shot cloning (`reference_audio_b64`)

Supply a base64-encoded WAV reference clip (`1.0–30.0 s`, up to `5 MiB` decoded) directly inside `VoiceSpec`. The clip and its Mimi speaker conditioning embedding live strictly in memory for the request and are never written to disk or stored in the shared built-in voice cache:

```bash
REF_B64=$(base64 -w 0 reference.wav)

curl -sS -X POST http://127.0.0.1:7740/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{
    \"voice\": {
      \"engine\": \"pocket_tts\",
      \"reference_audio_b64\": \"${REF_B64}\",
      \"prosody\": { \"speed\": 1.0, \"gain_db\": 0.0 }
    },
    \"input\": \"Esta voz foi condicionada apenas em memória, sem salvar nada em disco.\",
    \"response_format\": \"wav\",
    \"language\": \"pt-BR\"
  }" \
  --output cloned.wav
```

**Expected result:** `200 OK` with `Content-Type` (`audio/wav`, `audio/ogg; codecs=opus`, or `audio/pcm`), `Content-Length`, and complete synthesized audio padded with adaptive `250 ms` leading and `120 ms` trailing silence margins.

## 3. Transcribe audio with `POST /v1/audio/transcriptions`

Send multipart form data with a single `file` (or `audio`) part in `wav`, `opus` (Ogg/Opus), or raw `pcm`, targeting either `parakeet-tdt-0.6b-v3-int8` or `whisper-small-int8`:

```bash
# Transcribe a WAV clip with Parakeet TDT 0.6B v3 INT8
curl -sS -X POST http://127.0.0.1:7740/v1/audio/transcriptions \
  -F "file=@sofia.wav" \
  -F "model=parakeet-tdt-0.6b-v3-int8" \
  -F "language=pt-BR"

# Transcribe an Ogg/Opus clip with Whisper Small INT8
curl -sS -X POST http://127.0.0.1:7740/v1/audio/transcriptions \
  -F "file=@tactical.ogg" \
  -F "model=whisper-small-int8" \
  -F "language=pt-BR"
```

**Expected result:** `200 OK` JSON matching:

```json
{
  "text": "Canal operacional. Pronto para receber comandos.",
  "language": "pt-BR",
  "duration_ms": 3120,
  "segments": []
}
```

Uploaded audio is resampled in memory to `16 kHz` mono PCM and discarded immediately after transcription.

## 4. Stream full-duplex audio over `WS /v1/realtime`

`WS /v1/realtime` multiplexes JSON text frames (control events) and binary WebSocket frames (raw `pcm16` signed 16-bit little-endian `16 kHz` mono audio or stateful raw `opus` packets).

### Protocol flow

1. **Configure session (`session.configure` -> `session.ready`):** Choose `input_format` (`"pcm16"` or `"opus"`), `output_format` (`"pcm16"` or `"opus"`), `stt_model`, `language`, Silero `vad` settings (`enabled`, `threshold` in `(0.0, 1.0]`, `silence_ms` in `10..=10000`), and session default `voice` (base string or inline `VoiceSpec`).
2. **Send binary microphone frames:** When `vad.enabled` is `true`, Intérprete emits `vad.speech_start` (automatically cancelling any active TTS playback for barge-in) and `vad.speech_end`, followed by `stt.final` (`{ text, language, latency_ms }`). When `vad.enabled` is `false` (push-to-talk), send `{"type":"stt.commit"}` to flush the speech buffer into STT.
3. **Stream TTS incrementally (`tts.speak`):** Send text deltas with `flush: false` as your LLM generates tokens, and `flush: true` on the final delta. Intérprete emits `tts.audio_start`, streams binary audio frames per completed sentence, and closes with `tts.audio_end` (`{ utterance_id, ttfa_ms, rtf }`).
4. **Interrupt immediately (`tts.cancel` / VAD barge-in):** Send `{"type":"tts.cancel","utterance_id":"u-1"}` (or let incoming speech trigger `vad.speech_start`). The utterance worker aborts immediately, stops emitting binary frames within `< 50 ms`, and emits `tts.cancelled`.

### Minimal Python example

```python
import asyncio
import json
import websockets

async def main():
    async with websockets.connect("ws://127.0.0.1:7740/v1/realtime") as ws:
        # 1. Configure formats, Silero VAD, and inline VoiceSpec
        await ws.send(json.dumps({
            "type": "session.configure",
            "stt_model": "parakeet-tdt-0.6b-v3-int8",
            "language": "pt-BR",
            "input_format": "pcm16",
            "output_format": "pcm16",
            "vad": {"enabled": True, "threshold": 0.5, "silence_ms": 600},
            "voice": {
                "engine": "supertonic",
                "voice": "M1",
                "prosody": {"speed": 1.0, "gain_db": 0.0},
                "fx": {"profile": "none"}
            }
        }))
        print("READY:", await ws.recv())

        # 2. Stream raw 16 kHz mono PCM16 (or Opus) microphone frames as binary
        # await ws.send(pcm16_bytes)
        # Server emits: vad.speech_start -> vad.speech_end -> stt.final

        # 3. Stream incremental TTS text chunks
        await ws.send(json.dumps({
            "type": "tts.speak",
            "utterance_id": "turn-1",
            "text": "Primeira frase pronta. ",
            "flush": False
        }))
        await ws.send(json.dumps({
            "type": "tts.speak",
            "utterance_id": "turn-1",
            "text": "Segunda frase finalizada.",
            "flush": True
        }))

        # 4. Receive tts.audio_start, binary chunks, and tts.audio_end
        # Send {"type": "tts.cancel", "utterance_id": "turn-1"} at any time to barge in (< 50 ms)
        while True:
            msg = await ws.recv()
            if isinstance(msg, bytes):
                print(f"AUDIO CHUNK: {len(msg)} bytes")
            else:
                evt = json.loads(msg)
                print("EVENT:", evt)
                if evt["type"] in ("tts.audio_end", "tts.cancelled"):
                    break

asyncio.run(main())
```

**Expected result:** The server replies with `session.ready`, streams `tts.audio_start` followed by binary audio chunks and `tts.audio_end` (reporting `ttfa_ms` and `rtf`), and halts emission with `tts.cancelled` within `< 50 ms` whenever `tts.cancel` or `vad.speech_start` occurs.

## Troubleshooting

- **`403 FORBIDDEN` (Origin/Host guard):** On unauthenticated loopback binds, Intérprete requires a loopback `Host` header (`localhost`, `127.0.0.1`, `[::1]`) and rejects cross-origin, `null`, duplicate, or non-loopback `Origin` headers on mutating HTTP requests (`POST`, `PUT`, `DELETE`, `PATCH`) and `/v1/realtime` upgrades. Omit `Origin` in server-side clients, call from a loopback origin, or enable `server.auth_token` and pass `Authorization: Bearer <token>`.
- **`413 PAYLOAD_TOO_LARGE`:** Request exceeded route limits (`32 MiB` for `/v1/audio/transcriptions`, `10 MiB` for `/v1/audio/speech`, `256 KiB` for other HTTP routes; `5 MiB` decoded WAV for `reference_audio_b64`; `512 KiB` message / `256 KiB` frame on `WS /v1/realtime`). Compress uploads to Ogg/Opus or split long recordings.
- **`429 CAPACITY_EXHAUSTED`:** Concurrency semaphores are full (`runtime.max_stt_concurrency`, `runtime.max_tts_concurrency`, or the `16` concurrent `WS /v1/realtime` session cap). Retry with backoff, close idle WebSockets, or tune concurrency limits in `config.toml`.

## Next Guides

- [Install Intérprete and Test Voices in the Web Playground](how-to-install-and-playground.md)
- [Self-Hosting with Unix Sockets, Systemd, and Protected TCP](how-to-self-host.md)
- [Configuration Reference](configuration.md)
- [Real-Time Streaming Use Case](internal/use-cases/realtime.md)
