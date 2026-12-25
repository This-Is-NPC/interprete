# Open Gaps

This register lists every currently open architecture gap and defect. Each gap references affected use cases and requirements; affected use cases are marked `dirty: true` in their frontmatter until the gap is closed and deleted.

### G-01 — Optional Whisper INT8 STT and Piper ONNX TTS adapters

- **Kind:** Architecture gap (missing secondary driven adapters)
- **Code location:** `src/adapters/driven/`
- **Affected UCs / Requirements:** `UC-models-01`, `UC-audio-01`, `UC-audio-02` (`FR-models-01`, `FR-audio-01`, `FR-audio-02`)
- **Required state:** Implement `SttEngine` adapter for Whisper (`small` / `large-v3-turbo` INT8) and `TtsEngine` adapter for Piper ONNX behind the existing application ports and register downloadable artifacts in `src/domain/model.rs`.

### G-02 — Live CPU latency benchmarks across all primary ONNX engines

- **Kind:** Verification gap (benchmarks pending across Parakeet TDT and Pocket TTS)
- **Code location:** `src/adapters/driven/`
- **Affected UCs / Requirements:** `UC-audio-01`, `UC-audio-02`, `UC-realtime-01` (`NFR-01`, `NFR-02`)
- **Required state:** Add reproducible CPU latency/RTF benchmark suite (`mise run bench`) verifying `TTFA < 400 ms` (Kokoro & Pocket TTS) and `STT < 350 ms` (Parakeet TDT INT8) on live ONNX artifacts.
