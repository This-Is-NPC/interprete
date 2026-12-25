---
use_cases:
  UC-voices-01: {dirty: false}
---

# Stateless Voice Discovery Use Cases

## UC-voices-01 — Discover Built-In Base Voices and Validate Inline Voice Specifications

- **Primary actor:** Consumer / Operator
- **Secondary actors:** None
- **Goal:** Query the read-only catalog of built-in base voices across all TTS engines (`supertonic`, `pocket_tts`, `piper`, `kokoro`) — filtered by language or engine — so consumers and the `GET /` playground can construct and validate stateless inline `VoiceSpec` payloads without storing presets in Intérprete.
- **Level:** User goal
- **Trigger:** Consumer calls `GET /v1/voices` (with optional `language` / `engine` query parameters) or Operator runs `interprete voices list`.
- **Preconditions:** None (read-only metadata endpoint; no `$DATA_DIR/voices/` storage exists).
- **Main success scenario:**
  1. Driving Adapter parses optional `VoiceFilter` (`language`, `engine`) and calls `AudioService::list_base_voices(&filter)`.
  2. `ModelService::list_base_voices` merges `domain::voice::builtin_base_voices()` with each registered `TtsEngine::list_base_voices()` output and applies `BaseVoiceInfo::matches_filter`.
  3. Driving Adapter returns `{ object: "list", data: BaseVoiceInfo[] }` (HTTP) or formatted table/JSON (CLI).
  4. When the Consumer later supplies a `VoiceInput` (simple base voice name such as `"M1"`, `"default_pt"`, `"faber"`, or `"pm_alex"`, or an inline `VoiceSpec` with Supertonic/Kokoro SLERP/linear blend or Pocket TTS `reference_audio_b64`) to synthesis or realtime endpoints, `VoiceSpec::validate()` enforces speed, gain, blend component count/weight, and engine-specific invariants strictly in memory.
- **Extensions:**
  - `1a.` Consumer attempts `POST /v1/voices` or any preset mutation route -> Driving Adapter rejects with `405 Method Not Allowed` (or `404 Not Found`); zero files are written to disk.
  - `4a.` Inline `VoiceSpec` violates prosody bounds (`speed` outside `0.50..=2.00`, `gain_db` outside `-12.0..=12.0`), blend component bounds (`1..=4`, positive finite weights), or engine-required fields -> Domain returns `400 VALIDATION_ERROR`.
- **Postconditions:** Caller receives accurate built-in base voice metadata; Intérprete persists zero voice presets or audio clips on disk.
- **Requirements:** `FR-voices-01`, `FR-voices-02`, `BR-voices-01`, `BR-voices-02`, `NFR-04`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::voices / cli
  participant APP as Application: AudioService / ModelService
  participant DOM as Domain: voice::builtin_base_voices / VoiceSpec
  participant DRV as Driven Adapter: TtsEngine

  DA->>APP: list_base_voices(filter)
  APP->>DOM: builtin_base_voices()
  loop registered TTS engines
    APP->>DRV: list_base_voices()
    DRV-->>APP: Vec<BaseVoiceInfo>
  end
  APP->>DOM: matches_filter(filter)
  APP-->>DA: Vec<BaseVoiceInfo>
  opt consumer sends inline VoiceInput on speech or realtime
    APP->>DOM: VoiceSpec::validate() / blend_vectors()
    alt invalid voice spec
      DOM-->>APP: Err(VALIDATION_ERROR)
    else valid voice spec
      DOM-->>APP: Ok(())
    end
  end
```
