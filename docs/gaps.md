# Open Gaps

This register lists every currently open architecture gap and defect. Each gap references affected use cases and requirements; affected use cases are marked `dirty: true` in their frontmatter until the gap is closed and deleted.

### G-01 — Optional Whisper INT8 STT and Piper ONNX TTS adapters

- **Kind:** Architecture gap (missing secondary driven adapters)
- **Code location:** `src/adapters/driven/`, `src/domain/model.rs`, `src/composition/app.rs`
- **Affected UCs / Requirements:** `UC-models-01`, `UC-audio-01`, `UC-audio-02` (`FR-models-01`, `FR-audio-01`, `FR-audio-02`)
- **Required state:** Implement `SttEngine` adapter for Whisper (`whisper-small-int8`) and `TtsEngine` adapter for Piper (`piper-pt-br-faber`), populate their downloadable artifact manifests with pinned SHA-256 digests, and register them in `AppContainer::build`.

### G-02 — Unpinned SHA-256 digests for large ONNX model artifacts and live CPU latency benchmarks

- **Kind:** Defect (placeholder all-zero SHA-256 digests block `models pull` for Parakeet TDT, Kokoro-82M, and Pocket TTS; live neural latency benchmarks not yet recorded)
- **Code location:** `src/domain/model.rs`
- **Affected UCs / Requirements:** `UC-models-01`, `UC-audio-01`, `UC-audio-02`, `UC-realtime-01` (`FR-models-01`, `NFR-01`, `NFR-02`, `NFR-06`)
- **Required state:** Pin verified release SHA-256 checksums in `builtin_catalog()` for `parakeet-tdt-0.6b-v3-int8`, `kokoro-82m-onnx`, and `pocket-tts-onnx` artifacts so `interprete models pull` verifies and installs them cleanly, and record live CPU benchmarks confirming `NFR-01` (`TTFA < 400 ms`) and `NFR-02` (`STT < 350 ms`).
