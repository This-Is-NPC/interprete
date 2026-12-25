# Open Gaps

This register lists every currently open architecture gap and defect. Each gap references affected use cases and requirements; affected use cases are marked `dirty: true` in their frontmatter until the gap is closed and deleted.

### G-01 — Full ONNX tensor graph inference for Kokoro-82M, Pocket TTS, Parakeet TDT, and Silero VAD

- **Kind:** Architecture gap (incomplete driven adapter inference kernels)
- **Code location:** `src/adapters/driven/tts_kokoro.rs`, `src/adapters/driven/tts_pocket.rs`, `src/adapters/driven/stt_parakeet.rs`, `src/adapters/driven/vad_silero.rs`
- **Affected UCs / Requirements:** `UC-audio-01`, `UC-audio-02`, `UC-realtime-01` (`FR-audio-01`, `FR-audio-02`, `FR-realtime-02`, `NFR-01`, `NFR-02`)
- **Required state:** Complete end-to-end ONNX session execution (grapheme-to-phoneme / tokenizer, log-mel feature extraction, TDT beam/greedy decode, Mimi encoder/FlowLM/decoder loop, Silero LSTM state tensor propagation) verified against real downloaded ONNX artifacts with latency benchmarks (`TTFA < 400 ms`, `STT < 350 ms`).

### G-02 — Optional Whisper INT8 STT and Piper ONNX TTS adapters

- **Kind:** Architecture gap (missing secondary driven adapters)
- **Code location:** `src/adapters/driven/`
- **Affected UCs / Requirements:** `UC-models-01`, `UC-audio-01`, `UC-audio-02` (`FR-models-01`, `FR-audio-01`, `FR-audio-02`)
- **Required state:** Implement `SttEngine` adapter for Whisper (`small` / `large-v3-turbo` INT8) and `TtsEngine` adapter for Piper ONNX behind the existing application ports and register them in the model catalog.
