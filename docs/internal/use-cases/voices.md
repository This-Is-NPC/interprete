---
use_cases:
  UC-voices-01: {dirty: false}
  UC-voices-02: {dirty: false}
---

# Voice Avatar Use Cases

## UC-voices-01 — Manage Voice Avatar Presets

- **Primary actor:** Consumer / Operator
- **Secondary actors:** None
- **Goal:** List, inspect, create, update, and delete voice avatar presets while keeping factory archetypes immutable.
- **Level:** User goal
- **Trigger:** Consumer calls `GET/POST /v1/voices`, `GET/PATCH/DELETE /v1/voices/:id`, or Operator runs `interprete voices list|create`.
- **Preconditions:** Writable `$DATA_DIR/voices/` for mutations.
- **Main success scenario:**
  1. Driving Adapter parses JSON or multipart payload (including optional reference WAV/PCM clip) and calls `VoiceService`.
  2. `VoiceService` validates ID format, prosody bounds, blend weights, and reference clip constraints via Domain `VoicePreset::validate()`.
  3. `FsVoicePresetStore` saves validated reference clip under `$DATA_DIR/refs/` (blocking path traversal) and writes TOML manifest atomically under `$DATA_DIR/voices/<id>.toml`.
  4. Driving Adapter returns the saved `VoicePreset`.
- **Extensions:**
  - `2a.` Invalid ID, blend weight, prosody range, or reference audio (`> 5 MiB` or outside `1–30 s`) -> returns `400 VALIDATION_ERROR`.
  - `3a.` `PATCH` or `DELETE` targeting a factory preset -> returns `403 FACTORY_PRESET_IMMUTABLE`.
  - `3b.` Unknown preset ID -> returns `404 NOT_FOUND`.
- **Postconditions:** User preset is persisted as TOML and immediately queryable via `/v1/voices`.
- **Requirements:** `FR-voices-01`, `FR-voices-02`, `FR-voices-04`, `BR-voices-01`, `BR-voices-02`, `NFR-06`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::voices / cli
  participant APP as Application: VoiceService
  participant DOM as Domain: voice::VoicePreset
  participant DRV as Driven Adapter: FsVoicePresetStore

  DA->>APP: create_or_update_voice(payload, ref_audio?)
  APP->>DOM: validate()
  alt invalid preset or reference audio
    DOM-->>APP: Err(VALIDATION_ERROR)
    APP-->>DA: 400 VALIDATION_ERROR
  else valid
    APP->>DRV: is_factory(id)
    alt factory preset mutation
      DRV-->>APP: true
      APP-->>DA: 403 FACTORY_PRESET_IMMUTABLE
    else user preset
      opt reference audio supplied
        APP->>DRV: store_reference_clip(id, wav_bytes)
      end
      APP->>DRV: save_manifest(preset)
      DRV-->>APP: Ok(preset)
      APP-->>DA: 201 / 200 VoicePreset
    end
  end
```

## UC-voices-02 — Ephemerally Preview a Voice Preset or Blend

- **Primary actor:** Consumer / Operator
- **Secondary actors:** None
- **Goal:** Audition an unsaved preset, SLERP blend slider combination, prosody setting, or radio FX profile immediately.
- **Level:** User goal
- **Trigger:** Consumer calls `POST /v1/voices/preview` or Operator runs `interprete voices preview`.
- **Preconditions:** Request carries either a valid preset ID or inline preset/blend payload and short sample text.
- **Main success scenario:**
  1. Driving Adapter forwards preview request to `VoiceService::preview()`.
  2. `VoicePreset::validate()` checks inline overrides without touching `$DATA_DIR/voices/`.
  3. `AudioService` synthesizes the sample text through the selected `TtsEngine`, applies prosody/DSP FX, and encodes the requested audio format.
  4. Driving Adapter streams synthesized audio bytes back to the caller.
- **Extensions:**
  - `2a.` Invalid blend/prosody parameters -> returns `400 VALIDATION_ERROR`.
  - `3a.` TTS pool saturated -> returns `429 CAPACITY_EXHAUSTED`.
- **Postconditions:** Caller hears synthesized preview; no preset files are created or modified on disk.
- **Requirements:** `FR-voices-02`, `FR-voices-03`, `BR-voices-02`, `BR-ops-01`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::voices / cli
  participant APP as Application: VoiceService / AudioService
  participant DOM as Domain: voice::VoicePreset / audio::dsp
  participant DRV as Driven Adapter: TtsEngine / OpusCodec

  DA->>APP: preview_voice(ephemeral_preset, text, format)
  APP->>DOM: validate()
  alt invalid payload
    DOM-->>APP: Err(VALIDATION_ERROR)
  else valid
    APP->>DRV: synthesize(ephemeral_preset, text)
    DRV-->>APP: pcm_24khz
    APP->>DOM: apply_prosody_and_fx(pcm_24khz, preset.fx)
    APP->>DRV: encode_format(pcm, format)
    APP-->>DA: audio_bytes
  end
```
