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
    Supertonic,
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
            id: "supertonic-2-onnx".into(),
            name: "Supertonic 2 Multilingual (44.1 kHz ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::Supertonic,
            license: "MIT".into(),
            size_mb: 268,
            languages: vec![
                "pt-BR".into(),
                "en-US".into(),
                "es".into(),
                "fr".into(),
                "ko".into(),
            ],
            artifacts: vec![
                ModelArtifact {
                    filename: "duration_predictor.onnx".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/duration_predictor.onnx".into(),
                    sha256: "6d556b3691165c364be91dc0bd894656b5949f5acd2750d8ec2f954010845011".into(),
                },
                ModelArtifact {
                    filename: "text_encoder.onnx".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/text_encoder.onnx".into(),
                    sha256: "dd5f535ed629f7df86071043e15f541ce1b2ab7f1bdbce4c7892b307bca79fa3".into(),
                },
                ModelArtifact {
                    filename: "vector_estimator.onnx".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/vector_estimator.onnx".into(),
                    sha256: "105e9d66fd8756876b210a6b4aa03fc393b1eaca3a8dadcc8d9a3bc785c86a35".into(),
                },
                ModelArtifact {
                    filename: "vocoder.onnx".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/vocoder.onnx".into(),
                    sha256: "19bd51f47a186069c752403518a40f7ea4c647455056d2511f7249691ecddf7c".into(),
                },
                ModelArtifact {
                    filename: "tts.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/tts.json".into(),
                    sha256: "ee531d9af9b80438a2ed703e22155ee6c83b12595ab22fd3bb6de94c7502fe96".into(),
                },
                ModelArtifact {
                    filename: "unicode_indexer.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/onnx/unicode_indexer.json".into(),
                    sha256: "b7662a73a0703f43b97c0f2e089f8e8325e26f5d841aca393b5a54c509c92df1".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/F1.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/F1.json".into(),
                    sha256: "6106950ebeb8a5da29ea22075f605db659cd07dbc288a68292543d9129aa250f".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/F2.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/F2.json".into(),
                    sha256: "8b97feb16d79ac0447136796708feac5f83dbabe92a5be1168212653c38729ae".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/F3.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/F3.json".into(),
                    sha256: "7eda5bccb4e6eb7f228fa182462d5fcf982d77628234603599027f0734d70c29".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/F4.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/F4.json".into(),
                    sha256: "e056fc2bee393edc8bff761eb28f33fb461e8dad828c3b05348a010ac1b7bb79".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/F5.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/F5.json".into(),
                    sha256: "ce7645ad7e3c13cca04e0d62bf890ef9ac401988005ba8f5e9c9b59257bc6931".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/M1.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/M1.json".into(),
                    sha256: "a04c823cbda6dd1c7de131ec68fea83bbb70d7f29d61623304eb871e3b83b5a1".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/M2.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/M2.json".into(),
                    sha256: "7ddd07bf873a3fd67d09ef4e8293b486beb658158b47e371166198e4c6926072".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/M3.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/M3.json".into(),
                    sha256: "e8e77a56459e4dc8cdfeb88e6f778dc9a0adf22e1184414f4b0e82a5d1edbe72".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/M4.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/M4.json".into(),
                    sha256: "95322725e4d25d9ed4e7dcccbf0f3726b0e9a2471d876b7942373218dbd30174".into(),
                },
                ModelArtifact {
                    filename: "voice_styles/M5.json".into(),
                    url: "https://huggingface.co/Supertone/supertonic-2/resolve/main/voice_styles/M5.json".into(),
                    sha256: "be52f82327da63ff18481ce2dd8060c7df432e0168d748745ef3e21b92d706a5".into(),
                },
            ],
        },
        ModelManifest {
            id: "pocket-tts-onnx".into(),
            name: "Kyutai Pocket TTS Português INT8 (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::PocketTts,
            license: "MIT".into(),
            size_mb: 165,
            languages: vec!["pt-BR".into(), "pt".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "bundle.json".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/bundle.json".into(),
                    sha256: "389ab9d942f044a6a71d04e86ba89b100dee21ed91ca9d099b19ac45b122d242".into(),
                },
                ModelArtifact {
                    filename: "bos_before_voice.npy".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/bos_before_voice.npy".into(),
                    sha256: "9396378d581d63554cc30f2861e5d5b825650ff3dd3594a9ddc73d18df0973f1".into(),
                },
                ModelArtifact {
                    filename: "tokenizer.model".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/tokenizer.model".into(),
                    sha256: "3aa51309c55f114771c156aaeb86f6fc325991364aa3c38af74aecf1cbd0fade".into(),
                },
                ModelArtifact {
                    filename: "mimi_encoder.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/mimi_encoder.onnx".into(),
                    sha256: "189d737f150a3d72be0818235c2b42f921cb1ad39107d11bb2e7f605fbdc7bc5".into(),
                },
                ModelArtifact {
                    filename: "text_conditioner.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/text_conditioner.onnx".into(),
                    sha256: "693523a9b8e8853a7130676fd0e8189939255411700f0207664715226a26c409".into(),
                },
                ModelArtifact {
                    filename: "flow_lm_main.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/flow_lm_main_int8.onnx".into(),
                    sha256: "119e5ce926cadc273508565143c86a7a9cd86450fa99cad6a37a79ba50f9db02".into(),
                },
                ModelArtifact {
                    filename: "flow_lm_flow.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/flow_lm_flow_int8.onnx".into(),
                    sha256: "53c50fc75f892687920c316513715bfbefbdb3b7642786e287c7971df53edb26".into(),
                },
                ModelArtifact {
                    filename: "mimi_decoder.onnx".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/portuguese/mimi_decoder_int8.onnx".into(),
                    sha256: "691f89f074585c828914cecd5396e30e0e2a14dbfa4890bd1b5806d303daeb4e".into(),
                },
                ModelArtifact {
                    filename: "default_pt.wav".into(),
                    url: "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/reference_sample.wav".into(),
                    sha256: "88fbb0d31ec26674e97e531a71758cabe4e0e4e5b5a18dafa783021a7f5c9366".into(),
                },
                ModelArtifact {
                    filename: "voices/alba.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/alba-mackenna/casual.wav".into(),
                    sha256: "46264e83cb99115c3d210260e029117566d9c64f20266d10daa78107759ede3e".into(),
                },
                ModelArtifact {
                    filename: "voices/announcer.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/alba-mackenna/announcer.wav".into(),
                    sha256: "e8b55193435db043833dda62fb759ee2779ace195811340ee8d28c7c4a4ccc24".into(),
                },
                ModelArtifact {
                    filename: "voices/clara.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/vctk/p225_023_enhanced.wav".into(),
                    sha256: "10d947a5f12cc0f3b009a91d8b22c2f9e4ecd3c42d9f63ecfbe5b8facb74004c".into(),
                },
                ModelArtifact {
                    filename: "voices/sofia.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/vctk/p229_023_enhanced.wav".into(),
                    sha256: "309cf91a895830f15842b398f69a4962cb1f7e0bfab10e25dd27838e826c204b".into(),
                },
                ModelArtifact {
                    filename: "voices/helena.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/vctk/p231_023_enhanced.wav".into(),
                    sha256: "27dc3a8c5c9986790e5dabcf86886730a98b223a0f66a16089255bbbc6e68bcd".into(),
                },
                ModelArtifact {
                    filename: "voices/bruno.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/vctk/p226_023_enhanced.wav".into(),
                    sha256: "24d12e5ffae86407fd8190448bb630c2ce60dc955ad6254dd7262d4aaf1b1f72".into(),
                },
                ModelArtifact {
                    filename: "voices/rafael.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/vctk/p227_023_enhanced.wav".into(),
                    sha256: "d1731d079f91210b30600554b38b2a8d122ab3692362ea750d71a6333157c500".into(),
                },
                ModelArtifact {
                    filename: "voices/diego.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/expresso/ex01-ex02_default_001_channel1_168s.wav".into(),
                    sha256: "7e196b0f345e11f4d54fbcf4376b3f1f845837f5122f7dd2e1c040410ec3c3c8".into(),
                },
                ModelArtifact {
                    filename: "voices/luiza.wav".into(),
                    url: "https://huggingface.co/kyutai/tts-voices/resolve/main/expresso/ex01-ex02_default_001_channel2_198s.wav".into(),
                    sha256: "c6e3c024bfa1975d4a6cc86907e589ccfac2de661ce54711bace7f79455e0b93".into(),
                },
            ],
        },
        ModelManifest {
            id: "piper-pt-br-faber".into(),
            name: "Piper pt-BR Faber & Cadu Medium (ONNX)".into(),
            kind: ModelKind::Tts,
            engine: ModelEngine::Piper,
            license: "MIT".into(),
            size_mb: 120,
            languages: vec!["pt-BR".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "faber.onnx".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx".into(),
                    sha256: "75e913eb463db0b6ac7ddf68d3e4c9ac19ace36dc3b710a81039b448352b8ffc".into(),
                },
                ModelArtifact {
                    filename: "faber.onnx.json".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json".into(),
                    sha256: "6b6801319e5a70aa4d75c63343515f55d1cd671ecd1ac511586bc16216812261".into(),
                },
                ModelArtifact {
                    filename: "cadu.onnx".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx".into(),
                    sha256: "d5a662e3f606d5a49dd29ba9ce90c304ae45dd9543f8b0c773bcb0de282499de".into(),
                },
                ModelArtifact {
                    filename: "cadu.onnx.json".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx.json".into(),
                    sha256: "28c27ae86debf5e304176c5be533bbb3a483e456f42272eeb7dbfede48dae741".into(),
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
            languages: vec!["en-US".into(), "en-GB".into(), "pt-BR".into()],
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
            id: "whisper-small-int8".into(),
            name: "Whisper Small INT8".into(),
            kind: ModelKind::Stt,
            engine: ModelEngine::Whisper,
            license: "MIT".into(),
            size_mb: 240,
            languages: vec![
                "pt-BR".into(),
                "pt".into(),
                "en-US".into(),
                "es".into(),
                "fr".into(),
                "multilingual".into(),
            ],
            artifacts: vec![
                ModelArtifact {
                    filename: "encoder_model_int8.onnx".into(),
                    url: "https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_int8.onnx".into(),
                    sha256: "2601c9eb2d345c5916d4576d36f663a7c96589740fb2273828c48c3fc2c7db75".into(),
                },
                ModelArtifact {
                    filename: "decoder_model_merged_int8.onnx".into(),
                    url: "https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/decoder_model_merged_int8.onnx".into(),
                    sha256: "ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9".into(),
                },
                ModelArtifact {
                    filename: "tokenizer.json".into(),
                    url: "https://huggingface.co/onnx-community/whisper-small/resolve/main/tokenizer.json".into(),
                    sha256: "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566".into(),
                },
                ModelArtifact {
                    filename: "config.json".into(),
                    url: "https://huggingface.co/onnx-community/whisper-small/resolve/main/config.json".into(),
                    sha256: "457854d452f17661e197d74aee12b8e74fb75ba30ebfaa7426d0d61ea1e08a18".into(),
                },
            ],
        },
    ]
}

pub fn find_manifest(id: &str) -> Option<ModelManifest> {
    builtin_catalog().into_iter().find(|m| m.id == id)
}
