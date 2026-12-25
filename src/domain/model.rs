use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Stt,
    Tts,
    Vad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelEngine {
    ParakeetTdt,
    Whisper,
    Kokoro,
    PocketTts,
    Piper,
    SileroVad,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtifact {
    pub filename: String,
    pub url: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub id: String,
    pub name: String,
    pub kind: ModelKind,
    pub engine: ModelEngine,
    pub license: String,
    pub size_mb: u32,
    pub languages: Vec<String>,
    pub artifacts: Vec<ModelArtifact>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub id: String,
    pub name: String,
    pub kind: ModelKind,
    pub engine: ModelEngine,
    pub license: String,
    pub size_mb: u32,
    pub languages: Vec<String>,
    pub installed: bool,
    pub loaded: bool,
}

#[allow(clippy::too_many_lines)]
pub fn builtin_catalog() -> Vec<ModelManifest> {
    vec![
        ModelManifest {
            id: "silero-vad".into(),
            name: "Silero VAD v5 (ONNX)".into(),
            kind: ModelKind::Vad,
            engine: ModelEngine::SileroVad,
            license: "MIT".into(),
            size_mb: 2,
            languages: vec!["multilingual".into()],
            artifacts: vec![ModelArtifact {
                filename: "silero_vad.onnx".into(),
                url: "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx".into(),
                sha256: "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c7c279d879514".into(),
            }],
        },
        ModelManifest {
            id: "parakeet-tdt-0.6b-v3-int8".into(),
            name: "NVIDIA Parakeet TDT 0.6B v3 INT8".into(),
            kind: ModelKind::Stt,
            engine: ModelEngine::ParakeetTdt,
            license: "CC-BY-4.0".into(),
            size_mb: 680,
            languages: vec!["pt-BR".into(), "pt".into(), "en-US".into(), "es".into(), "fr".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "encoder-model.int8.onnx".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.int8.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "decoder_joint-model.int8.onnx".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/decoder_joint-model.int8.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "vocab.txt".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/vocab.txt".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
            ],
        },
        ModelManifest {
            id: "kokoro-82m-onnx".into(),
            name: "Kokoro-82M (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::Kokoro,
            license: "Apache-2.0".into(),
            size_mb: 160,
            languages: vec!["pt-BR".into(), "en-US".into(), "en-GB".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "kokoro-v1.0.onnx".into(),
                    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "voices-v1.0.bin".into(),
                    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
            ],
        },
        ModelManifest {
            id: "pocket-tts-onnx".into(),
            name: "Kyutai Pocket TTS 100M (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::PocketTts,
            license: "MIT".into(),
            size_mb: 180,
            languages: vec!["pt-BR".into(), "en-US".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "tokenizer.model".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/tokenizer.model".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "mimi_encoder.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/mimi_encoder.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "text_conditioner.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/text_conditioner.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "flow_lm_main.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/flow_lm_main.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "flow_lm_flow.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/flow_lm_flow.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
                ModelArtifact {
                    filename: "mimi_decoder.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/mimi_decoder.onnx".into(),
                    sha256: "0000000000000000000000000000000000000000000000000000000000000000".into(),
                },
            ],
        },
        ModelManifest {
            id: "whisper-small-int8".into(),
            name: "Whisper Small INT8".into(),
            kind: ModelKind::Stt,
            engine: ModelEngine::Whisper,
            license: "MIT".into(),
            size_mb: 250,
            languages: vec!["pt-BR".into(), "en-US".into(), "multilingual".into()],
            artifacts: vec![],
        },
        ModelManifest {
            id: "piper-pt-br-faber".into(),
            name: "Piper pt-BR Faber Medium (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::Piper,
            license: "MIT".into(),
            size_mb: 65,
            languages: vec!["pt-BR".into()],
            artifacts: vec![],
        },
    ]
}

pub fn find_manifest(id: &str) -> Option<ModelManifest> {
    builtin_catalog().into_iter().find(|m| m.id == id)
}
