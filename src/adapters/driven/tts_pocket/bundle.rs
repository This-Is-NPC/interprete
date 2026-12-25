use std::path::{Component, Path};

use ndarray::{Array3, Axis, concatenate};
use serde::Deserialize;

use crate::adapters::driven::npy::parse_npy_f32;
use crate::adapters::driven::pocket_tokenizer::PocketTokenizer;
use crate::domain::audio::split_sentences_clean;
use crate::domain::error::DomainError;

const DEFAULT_BOS_BEFORE_VOICE_FILE: &str = "bos_before_voice.npy";
const MAX_BOS_ELEMENTS: usize = 1_048_576;
const SHORT_INPUT_WORD_THRESHOLD: usize = 5;
const SHORT_INPUT_SPACE_PAD: &str = "        ";

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(super) struct StateManifestEntry {
    pub input_name: String,
    #[serde(default)]
    pub output_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub fill: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub(super) struct PocketBundleConfig {
    #[serde(default)]
    pub insert_bos_before_voice: bool,
    #[serde(default)]
    pub bos_before_voice_file: Option<String>,
    #[serde(default)]
    pub model_recommended_frames_after_eos: Option<usize>,
    #[serde(default)]
    pub max_token_per_chunk: Option<usize>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub pad_with_spaces_for_short_inputs: bool,
    #[serde(default)]
    pub remove_semicolons: bool,
    #[serde(default)]
    pub flow_lm_state_manifest: Vec<StateManifestEntry>,
    #[serde(default)]
    pub mimi_state_manifest: Vec<StateManifestEntry>,
}

pub(super) fn load_bundle_config(model_dir: &Path) -> Result<PocketBundleConfig, DomainError> {
    let path = model_dir.join("bundle.json");
    if !path.is_file() {
        return Ok(PocketBundleConfig::default());
    }
    let bytes = std::fs::read(&path).map_err(|err| {
        DomainError::Internal(format!(
            "failed to read pocket_tts bundle config {}: {err}",
            path.display()
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|err| {
        DomainError::Integrity(format!(
            "invalid pocket_tts bundle config {}: {err}",
            path.display()
        ))
    })
}

pub(super) fn load_bos_before_voice(
    model_dir: &Path,
    bundle: &PocketBundleConfig,
) -> Result<Option<Array3<f32>>, DomainError> {
    if !bundle.insert_bos_before_voice {
        return Ok(None);
    }

    let rel_file = bundle
        .bos_before_voice_file
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_BOS_BEFORE_VOICE_FILE);
    let rel_path = Path::new(rel_file);
    if rel_path.is_absolute()
        || rel_path
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(DomainError::Integrity(format!(
            "invalid bos_before_voice_file path in bundle.json: '{rel_file}'"
        )));
    }

    let full_path = model_dir.join(rel_path);
    if !full_path.is_file() {
        return Err(DomainError::ModelNotInstalled(format!(
            "missing pocket_tts BOS conditioning tensor: {}",
            full_path.display()
        )));
    }

    let bytes = std::fs::read(&full_path).map_err(|err| {
        DomainError::Internal(format!(
            "failed to read pocket_tts BOS tensor {}: {err}",
            full_path.display()
        ))
    })?;
    parse_bos_npy_f32(&bytes).map(Some)
}

/// Parses a `NumPy` `.npy` `float32` tensor of shape `[1, T, D]`, `[T, D]`, or `[D]`
/// into `[1, T, D]`, delegating header/endianness/finiteness validation to `npy::parse_npy_f32`.
pub(super) fn parse_bos_npy_f32(bytes: &[u8]) -> Result<Array3<f32>, DomainError> {
    let parsed = parse_npy_f32(bytes, MAX_BOS_ELEMENTS)?;

    let (frames, dim) = match parsed.shape.as_slice() {
        [1, frames, dim] | [frames, dim] if *frames > 0 && *dim > 0 => (*frames, *dim),
        [dim] if *dim > 0 => (1, *dim),
        _ => {
            return Err(DomainError::Integrity(format!(
                "unexpected bos_before_voice NPY shape {:?}, expected [1, 1, D] or [1, D]",
                parsed.shape
            )));
        }
    };

    Array3::from_shape_vec((1, frames, dim), parsed.data)
        .map_err(|err| DomainError::Integrity(format!("NPY tensor reshape failed: {err}")))
}

pub(super) fn prepend_bos_to_speaker_embeddings(
    bos: &Array3<f32>,
    speaker_embeddings: &Array3<f32>,
) -> Result<Array3<f32>, DomainError> {
    let bos_shape = bos.shape();
    let spk_shape = speaker_embeddings.shape();
    if bos_shape[0] != spk_shape[0] || bos_shape[2] != spk_shape[2] {
        return Err(DomainError::Integrity(format!(
            "bos_before_voice shape {bos_shape:?} is incompatible with speaker embeddings shape {spk_shape:?}"
        )));
    }
    concatenate(Axis(1), &[bos.view(), speaker_embeddings.view()])
        .map(|arr| arr.as_standard_layout().into_owned())
        .map_err(|err| {
            DomainError::Internal(format!(
                "failed to prepend bos_before_voice to speaker embeddings: {err}"
            ))
        })
}

pub(super) fn prepare_text_prompt(chunk: &str, bundle: &PocketBundleConfig) -> String {
    let mut text = chunk.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return text;
    }

    if bundle.remove_semicolons {
        text = text.replace(';', ",");
    }

    let mut chars = text.chars();
    if let Some(first) = chars.next()
        && first.is_lowercase()
    {
        let mut capitalized = String::with_capacity(text.len() + 2);
        for upper in first.to_uppercase() {
            capitalized.push(upper);
        }
        capitalized.push_str(chars.as_str());
        text = capitalized;
    }

    if text.chars().last().is_some_and(char::is_alphanumeric) {
        text.push('.');
    }

    if bundle.pad_with_spaces_for_short_inputs
        && text.split_whitespace().count() < SHORT_INPUT_WORD_THRESHOLD
    {
        text = format!("{SHORT_INPUT_SPACE_PAD}{text}");
    }

    text
}

pub(super) fn compute_frames_after_eos(
    chunk_text: &str,
    bundle_recommended: Option<usize>,
) -> usize {
    if let Some(recommended) = bundle_recommended {
        return recommended;
    }
    let word_count = chunk_text.split_whitespace().count();
    let guess = if word_count <= 4 { 3 } else { 1 };
    guess + 2
}

/// Tokenizes `text` into bounded `(prepared_prompt, token_ids)` chunks in O(W) time.
///
/// Only splits when `bundle.max_token_per_chunk` is configured and exceeded, and applies
/// [`prepare_text_prompt`] to every final sub-chunk so each chunk receives consistent
/// capitalization, terminal punctuation, and optional short-input padding.
pub(super) fn encode_chunk_bounded(
    tokenizer: &PocketTokenizer,
    text: &str,
    bundle: &PocketBundleConfig,
) -> Vec<(String, Vec<i64>)> {
    let prepared_full = prepare_text_prompt(text, bundle);
    if prepared_full.is_empty() {
        return Vec::new();
    }
    let full_tokens = tokenizer.encode(&prepared_full);
    if full_tokens.is_empty() {
        return Vec::new();
    }

    let Some(limit) = bundle.max_token_per_chunk.filter(|&n| n > 0) else {
        return vec![(prepared_full, full_tokens)];
    };
    if full_tokens.len() <= limit {
        return vec![(prepared_full, full_tokens)];
    }

    let mut out = Vec::new();
    let mut pending_sentences: Vec<String> = Vec::new();
    let mut pending_est_tokens = 0usize;

    for sentence in split_sentences_clean(text) {
        let sent_est = tokenizer.encode(&sentence).len().max(1);
        if sent_est > limit {
            if !pending_sentences.is_empty() {
                emit_bounded_words(
                    tokenizer,
                    &pending_sentences.join(" "),
                    bundle,
                    limit,
                    &mut out,
                );
                pending_sentences.clear();
                pending_est_tokens = 0;
            }
            emit_bounded_words(tokenizer, &sentence, bundle, limit, &mut out);
            continue;
        }

        if !pending_sentences.is_empty() && pending_est_tokens + sent_est > limit {
            emit_bounded_words(
                tokenizer,
                &pending_sentences.join(" "),
                bundle,
                limit,
                &mut out,
            );
            pending_sentences.clear();
            pending_est_tokens = 0;
        }

        pending_sentences.push(sentence);
        pending_est_tokens += sent_est;
    }

    if !pending_sentences.is_empty() {
        emit_bounded_words(
            tokenizer,
            &pending_sentences.join(" "),
            bundle,
            limit,
            &mut out,
        );
    }

    out
}

fn emit_bounded_words(
    tokenizer: &PocketTokenizer,
    raw_text: &str,
    bundle: &PocketBundleConfig,
    limit: usize,
    out: &mut Vec<(String, Vec<i64>)>,
) {
    let words: Vec<&str> = raw_text.split_whitespace().collect();
    if words.is_empty() {
        return;
    }

    // Encode each word once to estimate token budgets in O(W) instead of re-encoding
    // growing prefixes on every word.
    let word_token_counts: Vec<usize> = words
        .iter()
        .map(|w| tokenizer.encode(w).len().max(1))
        .collect();

    let mut idx = 0usize;
    while idx < words.len() {
        let mut end = idx + 1;
        let mut est = word_token_counts[idx];
        while end < words.len() && est + word_token_counts[end] <= limit {
            est += word_token_counts[end];
            end += 1;
        }

        loop {
            let candidate_raw = words[idx..end].join(" ");
            let prepared = prepare_text_prompt(&candidate_raw, bundle);
            let tokens = tokenizer.encode(&prepared);
            if tokens.is_empty() {
                idx = end;
                break;
            }
            if tokens.len() <= limit {
                out.push((prepared, tokens));
                idx = end;
                break;
            }
            if end - idx > 1 {
                end -= 1;
            } else {
                for slice in tokens.chunks(limit) {
                    if !slice.is_empty() {
                        out.push((prepared.clone(), slice.to_vec()));
                    }
                }
                idx = end;
                break;
            }
        }
    }
}

pub(super) fn infer_bundle_language(model_dir: &Path, bundle: &PocketBundleConfig) -> &'static str {
    if let Some(lang) = bundle.language.as_deref() {
        let lower = lang.trim().to_ascii_lowercase();
        if lower.starts_with("pt") {
            return "pt-BR";
        }
        if lower.starts_with("en") {
            return "en-US";
        }
    }
    if bundle.insert_bos_before_voice || model_dir.join("default_pt.wav").is_file() {
        "pt-BR"
    } else {
        "en-US"
    }
}

pub(super) fn infer_discovered_voice_language(
    stem: &str,
    bundle_default: &'static str,
) -> &'static str {
    let lower = stem.to_ascii_lowercase();
    if lower.ends_with("_pt") || lower.ends_with("_pt_br") || lower.starts_with("pt_") {
        "pt-BR"
    } else {
        bundle_default
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_npy_v1_f32(shape: &[usize], values: &[f32]) -> Vec<u8> {
        let shape_str = match shape {
            [d] => format!("({d},)"),
            dims => {
                let joined = dims
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("({joined})")
            }
        };
        let mut header =
            format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
        while !(10 + header.len() + 1).is_multiple_of(64) {
            header.push(' ');
        }
        header.push('\n');

        let mut out = Vec::with_capacity(10 + header.len() + values.len() * 4);
        out.extend_from_slice(b"\x93NUMPY");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn build_chunk_test_tokenizer() -> PocketTokenizer {
        fn push_varint(out: &mut Vec<u8>, mut v: u64) {
            loop {
                let byte = (v & 0x7F) as u8;
                v >>= 7;
                if v == 0 {
                    out.push(byte);
                    break;
                }
                out.push(byte | 0x80);
            }
        }
        fn push_tag(out: &mut Vec<u8>, field_num: u32, wire_type: u8) {
            push_varint(out, (u64::from(field_num) << 3) | u64::from(wire_type));
        }
        fn push_bytes(out: &mut Vec<u8>, field_num: u32, payload: &[u8]) {
            push_tag(out, field_num, 2);
            push_varint(out, payload.len() as u64);
            out.extend_from_slice(payload);
        }
        fn encode_piece(piece: &str, score: f32, ty: u64) -> Vec<u8> {
            let mut msg = Vec::new();
            push_bytes(&mut msg, 1, piece.as_bytes());
            push_tag(&mut msg, 2, 5);
            msg.extend_from_slice(&score.to_le_bytes());
            push_tag(&mut msg, 3, 0);
            push_varint(&mut msg, ty);
            msg
        }

        let mut proto = Vec::new();
        let pieces = [
            ("<unk>", 0.0_f32, 2_u64),
            ("▁", -5.0, 1),
            (".", -1.0, 1),
            ("▁Alpha", -1.0, 1),
            ("▁alpha", -1.0, 1),
            ("▁Beta", -1.0, 1),
            ("▁beta", -1.0, 1),
            ("▁Gamma", -1.0, 1),
            ("▁gamma", -1.0, 1),
            ("▁Delta", -1.0, 1),
            ("▁delta", -1.0, 1),
        ];
        for (p, s, t) in pieces {
            push_bytes(&mut proto, 1, &encode_piece(p, s, t));
        }
        PocketTokenizer::from_bytes(&proto).unwrap()
    }

    #[test]
    fn bundle_json_and_bos_before_voice_npy_parsing() {
        let tmp = tempfile::tempdir().unwrap();

        // Missing bundle.json falls back cleanly to defaults without loading BOS.
        let default_bundle = load_bundle_config(tmp.path()).unwrap();
        assert!(!default_bundle.insert_bos_before_voice);
        assert!(
            load_bos_before_voice(tmp.path(), &default_bundle)
                .unwrap()
                .is_none()
        );

        let bundle_json = r#"{
            "insert_bos_before_voice": true,
            "bos_before_voice_file": "bos_before_voice.npy",
            "model_recommended_frames_after_eos": 3,
            "max_token_per_chunk": 50,
            "pad_with_spaces_for_short_inputs": true,
            "remove_semicolons": true,
            "flow_lm_state_manifest": [
                {
                    "input_name": "state_0",
                    "output_name": "out_state_0",
                    "dtype": "float32",
                    "shape": [2, 1, 1000, 16, 64],
                    "fill": "nan"
                }
            ],
            "mimi_state_manifest": [
                {
                    "input_name": "state_0",
                    "output_name": "out_state_0",
                    "dtype": "bool",
                    "shape": [1],
                    "fill": "ones"
                }
            ],
            "extra_ignored_field": "ok"
        }"#;
        std::fs::write(tmp.path().join("bundle.json"), bundle_json).unwrap();

        let bos_values = [0.25_f32, -0.5, 1.0, 2.5];
        let npy_3d = build_npy_v1_f32(&[1, 1, 4], &bos_values);
        std::fs::write(tmp.path().join("bos_before_voice.npy"), &npy_3d).unwrap();

        let bundle = load_bundle_config(tmp.path()).unwrap();
        assert!(bundle.insert_bos_before_voice);
        assert_eq!(
            bundle.bos_before_voice_file.as_deref(),
            Some("bos_before_voice.npy")
        );
        assert_eq!(bundle.model_recommended_frames_after_eos, Some(3));
        assert_eq!(bundle.max_token_per_chunk, Some(50));
        assert!(bundle.pad_with_spaces_for_short_inputs);
        assert!(bundle.remove_semicolons);
        assert_eq!(bundle.flow_lm_state_manifest.len(), 1);
        assert_eq!(bundle.flow_lm_state_manifest[0].fill, "nan");
        assert_eq!(bundle.mimi_state_manifest.len(), 1);
        assert_eq!(bundle.mimi_state_manifest[0].dtype, "bool");
        assert_eq!(bundle.mimi_state_manifest[0].fill, "ones");

        let bos = load_bos_before_voice(tmp.path(), &bundle)
            .unwrap()
            .expect("BOS tensor should load when insert_bos_before_voice is true");
        assert_eq!(bos.shape(), &[1, 1, 4]);
        for (i, &expected) in bos_values.iter().enumerate() {
            assert!((bos[[0, 0, i]] - expected).abs() < f32::EPSILON);
        }

        // 2D shape [1, 4] reshapes cleanly to [1, 1, 4].
        let npy_2d = build_npy_v1_f32(&[1, 4], &bos_values);
        let bos_2d = parse_bos_npy_f32(&npy_2d).unwrap();
        assert_eq!(bos_2d.shape(), &[1, 1, 4]);
        assert_eq!(bos_2d, bos);

        // Non-finite values in BOS NPY are rejected via npy::parse_npy_f32.
        let bad_nan = build_npy_v1_f32(&[1, 1, 2], &[1.0, f32::NAN]);
        assert!(matches!(
            parse_bos_npy_f32(&bad_nan),
            Err(DomainError::Integrity(_))
        ));

        // Path traversal inside bundle.json bos_before_voice_file is rejected.
        let bad_bundle = PocketBundleConfig {
            insert_bos_before_voice: true,
            bos_before_voice_file: Some("../escape.npy".into()),
            ..PocketBundleConfig::default()
        };
        assert!(matches!(
            load_bos_before_voice(tmp.path(), &bad_bundle),
            Err(DomainError::Integrity(_))
        ));
    }

    #[test]
    fn prepend_bos_before_speaker_embeddings_concatenates_axis_1() {
        let bos = Array3::from_shape_vec((1, 1, 4), vec![10.0, 20.0, 30.0, 40.0]).unwrap();
        let speaker =
            Array3::from_shape_vec((1, 2, 4), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
                .unwrap();

        let combined = prepend_bos_to_speaker_embeddings(&bos, &speaker).unwrap();
        assert_eq!(combined.shape(), &[1, 3, 4]);
        assert_eq!(
            combined.as_slice().unwrap(),
            &[
                10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
            ]
        );

        let mismatched = Array3::zeros((1, 2, 8));
        assert!(matches!(
            prepend_bos_to_speaker_embeddings(&bos, &mismatched),
            Err(DomainError::Integrity(_))
        ));
    }

    #[test]
    fn prepare_text_prompt_normalizes_case_punctuation_and_bundle_flags() {
        let default_bundle = PocketBundleConfig::default();

        assert_eq!(
            prepare_text_prompt("  olá   mundo  ", &default_bundle),
            "Olá mundo."
        );
        assert_eq!(
            prepare_text_prompt("hello world!", &default_bundle),
            "Hello world!"
        );
        assert_eq!(
            prepare_text_prompt("Already capitalized", &default_bundle),
            "Already capitalized."
        );
        assert_eq!(prepare_text_prompt("   \t\n  ", &default_bundle), "");
        assert_eq!(
            prepare_text_prompt("primeira parte; segunda parte", &default_bundle),
            "Primeira parte; segunda parte."
        );

        let semicolon_bundle = PocketBundleConfig {
            remove_semicolons: true,
            ..PocketBundleConfig::default()
        };
        assert_eq!(
            prepare_text_prompt("primeira parte; segunda parte", &semicolon_bundle),
            "Primeira parte, segunda parte."
        );

        let padded_bundle = PocketBundleConfig {
            pad_with_spaces_for_short_inputs: true,
            ..PocketBundleConfig::default()
        };
        assert_eq!(
            prepare_text_prompt("oi tudo bem", &padded_bundle),
            "        Oi tudo bem."
        );
        assert_eq!(
            prepare_text_prompt("uma frase longa com cinco palavras", &padded_bundle),
            "Uma frase longa com cinco palavras."
        );
    }

    #[test]
    fn encode_chunk_bounded_prepares_each_sub_chunk_and_respects_token_limit() {
        let tok = build_chunk_test_tokenizer();
        let bundle = PocketBundleConfig {
            max_token_per_chunk: Some(3),
            pad_with_spaces_for_short_inputs: true,
            ..PocketBundleConfig::default()
        };

        let chunks = encode_chunk_bounded(&tok, "alpha beta gamma delta", &bundle);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0, "        Alpha beta.");
        assert_eq!(chunks[1].0, "        Gamma delta.");
        for (_, tokens) in &chunks {
            assert!(
                tokens.len() <= 3,
                "expected <= 3 tokens, got {}",
                tokens.len()
            );
        }
    }

    #[test]
    fn compute_frames_after_eos_heuristic_and_bundle_override() {
        // Short chunks (<= 4 words) get 5 frames (400 ms).
        assert_eq!(compute_frames_after_eos("Olá!", None), 5);
        assert_eq!(compute_frames_after_eos("Um dois três quatro", None), 5);

        // Longer chunks (> 4 words) get 3 frames (240 ms).
        assert_eq!(
            compute_frames_after_eos("Um dois três quatro cinco", None),
            3
        );
        assert_eq!(
            compute_frames_after_eos("Falando em português brasileiro com naturalidade.", None),
            3
        );

        // Explicit bundle recommendation overrides the word-count heuristic.
        assert_eq!(compute_frames_after_eos("Olá!", Some(2)), 2);
        assert_eq!(
            compute_frames_after_eos("Uma frase longa com muitas palavras", Some(7)),
            7
        );
    }
}
