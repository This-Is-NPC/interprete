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
                sha256: "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f".into(),
            }],
        },
        ModelManifest {
            id: "parakeet-tdt-0.6b-v3-int8".into(),
            name: "NVIDIA Parakeet TDT 0.6B v3 INT8".into(),
            kind: ModelKind::Stt,
            engine: ModelEngine::ParakeetTdt,
            license: "CC-BY-4.0".into(),
            size_mb: 660,
            languages: vec![
                "pt-BR".into(),
                "pt".into(),
                "en-US".into(),
                "es".into(),
                "fr".into(),
            ],
            artifacts: vec![
                ModelArtifact {
                    filename: "encoder-model.int8.onnx".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.int8.onnx".into(),
                    sha256: "9aae7296cc0207f48dab8f983a8a359ec21cf7bdc224d0e70af1a817681cc441".into(),
                },
                ModelArtifact {
                    filename: "decoder_joint-model.int8.onnx".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/decoder_joint-model.int8.onnx".into(),
                    sha256: "4a4a463225c6fb65618ce2d26b4a38e825a372a170b7dcbc1cd23a3e6d6dc5b0".into(),
                },
                ModelArtifact {
                    filename: "nemo128.onnx".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/nemo128.onnx".into(),
                    sha256: "52a876971ab68a567d3654ae5790234601146ca2808381204e00fdc5b99a3c07".into(),
                },
                ModelArtifact {
                    filename: "vocab.txt".into(),
                    url: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/vocab.txt".into(),
                    sha256: "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d".into(),
                },
            ],
        },
        ModelManifest {
            id: "kokoro-82m-onnx".into(),
            name: "Kokoro-82M v1.0 (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::Kokoro,
            license: "Apache-2.0".into(),
            size_mb: 338,
            languages: vec!["pt-BR".into(), "en-US".into(), "en-GB".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "kokoro-v1.0.onnx".into(),
                    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx".into(),
                    sha256: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5".into(),
                },
                ModelArtifact {
                    filename: "voices-v1.0.bin".into(),
                    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin".into(),
                    sha256: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d".into(),
                },
            ],
        },
        ModelManifest {
            id: "pocket-tts-onnx".into(),
            name: "Kyutai Pocket TTS 100M INT8 (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::PocketTts,
            license: "MIT".into(),
            size_mb: 190,
            languages: vec!["pt-BR".into(), "en-US".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "tokenizer.model".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/tokenizer.model".into(),
                    sha256: "d461765ae179566678c93091c5fa6f2984c31bbe990bf1aa62d92c64d91bc3f6".into(),
                },
                ModelArtifact {
                    filename: "mimi_encoder.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/mimi_encoder.onnx".into(),
                    sha256: "360f050cd0b1e1c9e92e25584391a2214cb7574ba16c67ac5f471f9dce8588e4".into(),
                },
                ModelArtifact {
                    filename: "text_conditioner.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/text_conditioner.onnx".into(),
                    sha256: "80ea69f46d8153a9bd42373723cedae4c88ccbde0e052c2a96e9e8f19445adf1".into(),
                },
                ModelArtifact {
                    filename: "flow_lm_main.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/flow_lm_main_int8.onnx".into(),
                    sha256: "fd5cdd7f7ab05f638af0011b9561fe95f3d86bae7be7504e921ae3d2874b5da5".into(),
                },
                ModelArtifact {
                    filename: "flow_lm_flow.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/flow_lm_flow_int8.onnx".into(),
                    sha256: "8d627d235c44a597da908e1085ebe241cbbe358964c502c5a5063d18851a5529".into(),
                },
                ModelArtifact {
                    filename: "mimi_decoder.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/mimi_decoder_int8.onnx".into(),
                    sha256: "501e16f51cf3fb91bd2928ee2a10c96d3461544eff329aafca10489e990b450c".into(),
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
