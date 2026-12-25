use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::value::{DynValue, TensorRef};
use rand::Rng;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::audio::chunk_text_grouped;
use crate::domain::error::DomainError;
use crate::domain::voice::{
    BaseVoiceInfo, MAX_SPEED, MIN_SPEED, TtsEngineKind, VoiceBlend, VoiceSpec, blend_vectors,
    builtin_base_voices,
};

pub const SUPERTONIC_MODEL_ID: &str = "supertonic-2-onnx";
pub const SUPERTONIC_SAMPLE_RATE: u32 = 44_100;

const DEFAULT_DENOISING_STEPS: usize = 10;
const INTER_CHUNK_SILENCE_SECS: f32 = 0.15;

const TTS_CONFIG_FILE: &str = "tts.json";
const UNICODE_INDEXER_FILE: &str = "unicode_indexer.json";
const DURATION_PREDICTOR_FILE: &str = "duration_predictor.onnx";
const TEXT_ENCODER_FILE: &str = "text_encoder.onnx";
const VECTOR_ESTIMATOR_FILE: &str = "vector_estimator.onnx";
const VOCODER_FILE: &str = "vocoder.onnx";
const VOICE_STYLES_DIR: &str = "voice_styles";

#[derive(Debug, Clone, Deserialize)]
struct SupertonicConfig {
    ae: AeConfig,
    ttl: TtlConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct AeConfig {
    sample_rate: u32,
    base_chunk_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct TtlConfig {
    chunk_compress_factor: usize,
    latent_dim: usize,
}

impl SupertonicConfig {
    fn from_file(path: &Path) -> Result<Self, DomainError> {
        let bytes = std::fs::read(path).map_err(|err| {
            DomainError::Internal(format!(
                "failed to read supertonic config {}: {err}",
                path.display()
            ))
        })?;
        let config: Self = serde_json::from_slice(&bytes).map_err(|err| {
            DomainError::Internal(format!(
                "failed to parse supertonic config {}: {err}",
                path.display()
            ))
        })?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), DomainError> {
        if self.ae.sample_rate == 0
            || self.ae.base_chunk_size == 0
            || self.ttl.chunk_compress_factor == 0
            || self.ttl.latent_dim == 0
        {
            return Err(DomainError::Internal(
                "invalid supertonic tts.json: sample_rate, base_chunk_size, chunk_compress_factor, and latent_dim must be non-zero".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct StyleTensorJson {
    dims: Vec<usize>,
    data: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Deserialize)]
struct VoiceStyleJson {
    style_ttl: StyleTensorJson,
    style_dp: StyleTensorJson,
}

#[derive(Debug, Clone)]
struct VoiceStyle {
    ttl_dims: [usize; 3],
    ttl_data: Vec<f32>,
    dp_dims: [usize; 3],
    dp_data: Vec<f32>,
}

#[derive(Debug, Clone)]
struct BlendedStyle {
    ttl: Array3<f32>,
    dp: Array3<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LatentShape {
    wav_len: usize,
    chunk_size: usize,
    latent_channels: usize,
    latent_len: usize,
}

struct SupertonicLoaded {
    config: SupertonicConfig,
    unicode_indexer: Vec<i64>,
    duration_predictor: Session,
    text_encoder: Session,
    vector_estimator: Session,
    vocoder: Session,
    voice_styles: HashMap<String, VoiceStyle>,
}

/// Supertonic 2 multilingual ONNX TTS engine (`Supertone/supertonic-2`, 44.1 kHz studio audio).
pub struct SupertonicTtsEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    loaded: Arc<Mutex<Option<SupertonicLoaded>>>,
    cached_voice_list: Mutex<Option<Vec<BaseVoiceInfo>>>,
}

impl SupertonicTtsEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            loaded: Arc::new(Mutex::new(None)),
            cached_voice_list: Mutex::new(None),
        }
    }

    fn load_into_slot(
        slot: &mut Option<SupertonicLoaded>,
        model_dir: &Path,
        runtime: &OrtRuntime,
    ) -> Result<(), DomainError> {
        if slot.is_some() {
            return Ok(());
        }

        let config_path = model_dir.join(TTS_CONFIG_FILE);
        let indexer_path = model_dir.join(UNICODE_INDEXER_FILE);
        let dp_path = model_dir.join(DURATION_PREDICTOR_FILE);
        let te_path = model_dir.join(TEXT_ENCODER_FILE);
        let ve_path = model_dir.join(VECTOR_ESTIMATOR_FILE);
        let voc_path = model_dir.join(VOCODER_FILE);

        for (label, path) in [
            ("config", &config_path),
            ("unicode indexer", &indexer_path),
            ("duration predictor ONNX", &dp_path),
            ("text encoder ONNX", &te_path),
            ("vector estimator ONNX", &ve_path),
            ("vocoder ONNX", &voc_path),
        ] {
            if !path.exists() {
                return Err(DomainError::ModelNotInstalled(format!(
                    "missing Supertonic {label} file: {}",
                    path.display()
                )));
            }
        }

        let config = SupertonicConfig::from_file(&config_path)?;
        let unicode_indexer = load_unicode_indexer(&indexer_path)?;
        let duration_predictor = runtime.load_session(&dp_path)?;
        let text_encoder = runtime.load_session(&te_path)?;
        let vector_estimator = runtime.load_session(&ve_path)?;
        let vocoder = runtime.load_session(&voc_path)?;

        *slot = Some(SupertonicLoaded {
            config,
            unicode_indexer,
            duration_predictor,
            text_encoder,
            vector_estimator,
            vocoder,
            voice_styles: HashMap::new(),
        });
        Ok(())
    }
}

fn load_unicode_indexer(path: &Path) -> Result<Vec<i64>, DomainError> {
    let bytes = std::fs::read(path).map_err(|err| {
        DomainError::Internal(format!(
            "failed to read supertonic unicode indexer {}: {err}",
            path.display()
        ))
    })?;
    let indexer: Vec<i64> = serde_json::from_slice(&bytes).map_err(|err| {
        DomainError::Internal(format!(
            "failed to parse supertonic unicode indexer {}: {err}",
            path.display()
        ))
    })?;
    if indexer.is_empty() {
        return Err(DomainError::Internal(
            "supertonic unicode_indexer.json is empty".into(),
        ));
    }
    Ok(indexer)
}

fn validate_voice_name(name: &str) -> Result<&str, DomainError> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(DomainError::Validation(format!(
            "invalid supertonic voice name '{name}': only ASCII alphanumeric, '_', and '-' characters are permitted"
        )));
    }
    Ok(name)
}

fn parse_style_tensor(
    tensor: StyleTensorJson,
    label: &str,
) -> Result<([usize; 3], Vec<f32>), DomainError> {
    if tensor.dims.len() != 3 {
        return Err(DomainError::Internal(format!(
            "supertonic {label} dims must be 3D, got {:?}",
            tensor.dims
        )));
    }
    let dims = [tensor.dims[0], tensor.dims[1], tensor.dims[2]];
    if dims[0] != 1 || dims[1] == 0 || dims[2] == 0 {
        return Err(DomainError::Internal(format!(
            "supertonic {label} dims must be [1, rows, cols] with positive dimensions, got {dims:?}"
        )));
    }
    let expected = dims[0]
        .checked_mul(dims[1])
        .and_then(|v| v.checked_mul(dims[2]))
        .ok_or_else(|| DomainError::Internal(format!("supertonic {label} dims overflow")))?;

    let mut flat = Vec::with_capacity(expected);
    for batch in tensor.data {
        for row in batch {
            flat.extend(row);
        }
    }
    if flat.len() != expected {
        return Err(DomainError::Internal(format!(
            "supertonic {label} element count mismatch: dims {dims:?} expect {expected}, found {}",
            flat.len()
        )));
    }
    if !flat.iter().all(|v| v.is_finite()) {
        return Err(DomainError::Internal(format!(
            "supertonic {label} contains non-finite values"
        )));
    }
    Ok((dims, flat))
}

fn load_voice_style(path: &Path) -> Result<VoiceStyle, DomainError> {
    let bytes = std::fs::read(path).map_err(|err| {
        DomainError::Internal(format!(
            "failed to read supertonic voice style {}: {err}",
            path.display()
        ))
    })?;
    let parsed: VoiceStyleJson = serde_json::from_slice(&bytes).map_err(|err| {
        DomainError::Internal(format!(
            "failed to parse supertonic voice style {}: {err}",
            path.display()
        ))
    })?;
    let (ttl_dims, ttl_data) = parse_style_tensor(parsed.style_ttl, "style_ttl")?;
    let (dp_dims, dp_data) = parse_style_tensor(parsed.style_dp, "style_dp")?;
    Ok(VoiceStyle {
        ttl_dims,
        ttl_data,
        dp_dims,
        dp_data,
    })
}

fn resolve_blended_style(
    model_dir: &Path,
    cache: &mut HashMap<String, VoiceStyle>,
    blend: &VoiceBlend,
) -> Result<BlendedStyle, DomainError> {
    let styles_dir = model_dir.join(VOICE_STYLES_DIR);
    let mut keys: Vec<&str> = Vec::with_capacity(blend.components.len());

    for comp in &blend.components {
        let valid_name = validate_voice_name(&comp.voice)?;
        if !cache.contains_key(valid_name) {
            let path = styles_dir.join(format!("{valid_name}.json"));
            if !path.exists() {
                if !styles_dir.exists() {
                    return Err(DomainError::ModelNotInstalled(format!(
                        "missing Supertonic voice styles directory: {}",
                        styles_dir.display()
                    )));
                }
                return Err(DomainError::NotFound(format!(
                    "supertonic voice style not found: {valid_name}"
                )));
            }
            let style = load_voice_style(&path)?;
            cache.insert(valid_name.to_string(), style);
        }
        keys.push(valid_name);
    }

    let first = cache.get(keys[0]).ok_or_else(|| {
        DomainError::Internal("supertonic primary voice style unexpectedly absent".into())
    })?;
    let ttl_dims = first.ttl_dims;
    let dp_dims = first.dp_dims;

    let mut ttl_items: Vec<(&[f32], f32)> = Vec::with_capacity(blend.components.len());
    let mut dp_items: Vec<(&[f32], f32)> = Vec::with_capacity(blend.components.len());
    for (key, comp) in keys.iter().zip(&blend.components) {
        let style = cache.get(*key).ok_or_else(|| {
            DomainError::Internal(format!(
                "supertonic voice style '{key}' unexpectedly absent"
            ))
        })?;
        if style.ttl_dims != ttl_dims || style.dp_dims != dp_dims {
            return Err(DomainError::Validation(format!(
                "supertonic voice '{key}' has incompatible style tensor dimensions"
            )));
        }
        ttl_items.push((&style.ttl_data, comp.weight));
        dp_items.push((&style.dp_data, comp.weight));
    }

    let blended_ttl = blend_vectors(&ttl_items, blend.method)?;
    let blended_dp = blend_vectors(&dp_items, blend.method)?;

    let ttl = Array3::from_shape_vec((ttl_dims[0], ttl_dims[1], ttl_dims[2]), blended_ttl)
        .map_err(|err| {
            DomainError::Internal(format!("supertonic style_ttl ndarray shape error: {err}"))
        })?;
    let dp = Array3::from_shape_vec((dp_dims[0], dp_dims[1], dp_dims[2]), blended_dp).map_err(
        |err| DomainError::Internal(format!("supertonic style_dp ndarray shape error: {err}")),
    )?;

    Ok(BlendedStyle { ttl, dp })
}

fn normalize_language_tag(language: Option<&str>) -> &'static str {
    let Some(raw) = language.map(str::trim).filter(|s| !s.is_empty()) else {
        return "pt";
    };
    let primary = raw
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match primary.as_str() {
        "en" => "en",
        "es" => "es",
        "fr" => "fr",
        "ko" => "ko",
        _ => "pt",
    }
}

fn is_emoji_or_modifier(ch: char) -> bool {
    matches!(
        ch as u32,
        0x1F600..=0x1F64F
            | 0x1F300..=0x1F5FF
            | 0x1F680..=0x1F6FF
            | 0x1F700..=0x1F77F
            | 0x1F780..=0x1F7FF
            | 0x1F800..=0x1F8FF
            | 0x1F900..=0x1F9FF
            | 0x1FA00..=0x1FA6F
            | 0x1FA70..=0x1FAFF
            | 0x1F1E6..=0x1F1FF
            | 0x2600..=0x26FF
            | 0x2700..=0x27BF
            | 0xFE0E..=0xFE0F
            | 0x200D
    )
}

fn ends_with_punctuation(text: &str) -> bool {
    text.chars().last().is_some_and(|ch| {
        matches!(
            ch,
            '.' | '!'
                | '?'
                | ';'
                | ':'
                | ','
                | '\''
                | '"'
                | ')'
                | ']'
                | '}'
                | '…'
                | '。'
                | '！'
                | '？'
                | '」'
                | '』'
                | '】'
                | '〉'
                | '》'
                | '›'
                | '»'
        )
    })
}

/// Pure-Rust Supertonic 2 text normalization matching the upstream pipeline:
/// NFKD decomposition, emoji stripping, dash/quote/symbol normalization, whitespace collapse,
/// trailing punctuation insertion, and `<{lang}>...</{lang}>` wrapping.
fn preprocess_text(text: &str, lang: &str) -> String {
    let mut normalized = String::with_capacity(text.len() + 16);
    for ch in text.nfkd() {
        if is_emoji_or_modifier(ch) {
            continue;
        }
        match ch {
            '\u{2013}' | '\u{2011}' | '\u{2014}' => normalized.push('-'),
            '_' | '[' | ']' | '|' | '/' | '#' | '→' | '←' => normalized.push(' '),
            '\u{201C}' | '\u{201D}' => normalized.push('"'),
            '\u{2018}' | '\u{2019}' | '\u{00B4}' | '`' => normalized.push('\''),
            '♥' | '☆' | '♡' | '©' | '\\' => {}
            '@' => normalized.push_str(" at "),
            c if c.is_whitespace() => normalized.push(' '),
            c => normalized.push(c),
        }
    }

    // Collapse duplicate quotes, repeated spaces, and spaces immediately preceding punctuation.
    let mut cleaned = String::with_capacity(normalized.len() + 1);
    let mut prev_char: Option<char> = None;
    for ch in normalized.chars() {
        if ch == ' ' && (prev_char.is_none() || prev_char == Some(' ')) {
            continue;
        }
        if matches!(ch, '"' | '\'') && prev_char == Some(ch) {
            continue;
        }
        if matches!(ch, ',' | '.' | '!' | '?' | ';' | ':') && cleaned.ends_with(' ') {
            cleaned.pop();
        }
        cleaned.push(ch);
        prev_char = Some(ch);
    }

    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let mut body = trimmed.to_string();
    if !ends_with_punctuation(&body) {
        body.push('.');
    }

    format!("<{lang}>{body}</{lang}>")
}

fn encode_text_ids(wrapped_text: &str, indexer: &[i64]) -> Vec<i64> {
    wrapped_text
        .chars()
        .filter_map(|ch| {
            let code = ch as usize;
            let id = *indexer.get(code)?;
            (id >= 0).then_some(id)
        })
        .collect()
}

fn compute_latent_shape(duration_secs: f32, config: &SupertonicConfig) -> LatentShape {
    let wav_len = (duration_secs * config.ae.sample_rate as f32).max(1.0) as usize;
    let chunk_size = config
        .ae
        .base_chunk_size
        .saturating_mul(config.ttl.chunk_compress_factor)
        .max(1);
    let latent_len = wav_len.div_ceil(chunk_size).max(1);
    let latent_channels = config
        .ttl
        .latent_dim
        .saturating_mul(config.ttl.chunk_compress_factor)
        .max(1);
    LatentShape {
        wav_len,
        chunk_size,
        latent_channels,
        latent_len,
    }
}

fn fill_standard_normal(buf: &mut [f32], rng: &mut impl Rng) {
    let mut idx = 0;
    while idx < buf.len() {
        let u1 = rng.random::<f32>().max(1e-7);
        let u2 = rng.random::<f32>();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * PI * u2;
        buf[idx] = radius * angle.cos();
        if idx + 1 < buf.len() {
            buf[idx + 1] = radius * angle.sin();
        }
        idx += 2;
    }
}

fn sample_noisy_latent(
    shape: LatentShape,
    rng: &mut impl Rng,
) -> Result<(Array3<f32>, Array3<f32>), DomainError> {
    let total = shape
        .latent_channels
        .checked_mul(shape.latent_len)
        .ok_or_else(|| DomainError::Internal("supertonic latent tensor size overflow".into()))?;
    let mut data = vec![0.0_f32; total];
    fill_standard_normal(&mut data, rng);

    let latent_mask = Array3::<f32>::ones((1, 1, shape.latent_len));
    let mut xt = Array3::from_shape_vec((1, shape.latent_channels, shape.latent_len), data)
        .map_err(|err| {
            DomainError::Internal(format!("supertonic noisy latent shape error: {err}"))
        })?;

    for c in 0..shape.latent_channels {
        for t in 0..shape.latent_len {
            xt[[0, c, t]] *= latent_mask[[0, 0, t]];
        }
    }

    Ok((xt, latent_mask))
}

fn extract_array3(val: &DynValue, label: &str) -> Result<Array3<f32>, DomainError> {
    let (shape, slice) = val.try_extract_tensor::<f32>().map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic {label} tensor extraction: {err}"))
    })?;
    if shape.len() != 3 {
        return Err(DomainError::RuntimeUnavailable(format!(
            "supertonic {label} expected 3D tensor, got shape {shape:?}"
        )));
    }
    let d0 = usize::try_from(shape[0]).map_err(|_| {
        DomainError::RuntimeUnavailable(format!("supertonic {label} negative dim {}", shape[0]))
    })?;
    let d1 = usize::try_from(shape[1]).map_err(|_| {
        DomainError::RuntimeUnavailable(format!("supertonic {label} negative dim {}", shape[1]))
    })?;
    let d2 = usize::try_from(shape[2]).map_err(|_| {
        DomainError::RuntimeUnavailable(format!("supertonic {label} negative dim {}", shape[2]))
    })?;
    Array3::from_shape_vec((d0, d1, d2), slice.to_vec()).map_err(|err| {
        DomainError::Internal(format!("supertonic {label} ndarray reshape failed: {err}"))
    })
}

fn run_duration_predictor(
    session: &mut Session,
    text_ids: &Array2<i64>,
    style_dp: &Array3<f32>,
    text_mask: &Array3<f32>,
    speed: f32,
) -> Result<f32, DomainError> {
    let text_ids_ref = TensorRef::from_array_view(text_ids.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic dp text_ids view: {err}"))
    })?;
    let style_dp_ref = TensorRef::from_array_view(style_dp.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic dp style_dp view: {err}"))
    })?;
    let text_mask_ref = TensorRef::from_array_view(text_mask.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic dp text_mask view: {err}"))
    })?;

    let outputs = session
        .run(ort::inputs![
            "text_ids" => text_ids_ref,
            "style_dp" => style_dp_ref,
            "text_mask" => text_mask_ref,
        ])
        .map_err(|err| {
            DomainError::RuntimeUnavailable(format!(
                "supertonic duration_predictor inference failed: {err}"
            ))
        })?;

    let dur_val = outputs
        .get("duration")
        .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable(
                "supertonic duration_predictor returned no outputs".into(),
            )
        })?;
    let (_, dur_slice) = dur_val.try_extract_tensor::<f32>().map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic duration extraction failed: {err}"))
    })?;
    let raw_duration = dur_slice.first().copied().ok_or_else(|| {
        DomainError::RuntimeUnavailable("supertonic duration tensor is empty".into())
    })?;
    if !raw_duration.is_finite() || raw_duration <= 0.0 {
        return Err(DomainError::RuntimeUnavailable(format!(
            "supertonic duration_predictor returned invalid duration: {raw_duration}"
        )));
    }
    Ok(raw_duration / speed)
}

fn run_text_encoder(
    session: &mut Session,
    text_ids: &Array2<i64>,
    style_ttl: &Array3<f32>,
    text_mask: &Array3<f32>,
) -> Result<Array3<f32>, DomainError> {
    let text_ids_ref = TensorRef::from_array_view(text_ids.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic text_encoder text_ids view: {err}"))
    })?;
    let style_ttl_ref = TensorRef::from_array_view(style_ttl.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic text_encoder style_ttl view: {err}"))
    })?;
    let text_mask_ref = TensorRef::from_array_view(text_mask.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic text_encoder text_mask view: {err}"))
    })?;

    let outputs = session
        .run(ort::inputs![
            "text_ids" => text_ids_ref,
            "style_ttl" => style_ttl_ref,
            "text_mask" => text_mask_ref,
        ])
        .map_err(|err| {
            DomainError::RuntimeUnavailable(format!(
                "supertonic text_encoder inference failed: {err}"
            ))
        })?;

    let emb_val = outputs
        .get("text_emb")
        .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("supertonic text_encoder returned no outputs".into())
        })?;
    extract_array3(emb_val, "text_emb")
}

fn run_vector_estimator(
    session: &mut Session,
    mut xt: Array3<f32>,
    text_emb: &Array3<f32>,
    style_ttl: &Array3<f32>,
    latent_mask: &Array3<f32>,
    text_mask: &Array3<f32>,
    total_steps: usize,
) -> Result<Array3<f32>, DomainError> {
    let total_step_arr = Array1::from_vec(vec![total_steps as f32]);

    for step in 0..total_steps {
        let current_step_arr = Array1::from_vec(vec![step as f32]);
        let noisy_ref = TensorRef::from_array_view(xt.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic noisy_latent view: {err}"))
        })?;
        let emb_ref = TensorRef::from_array_view(text_emb.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic text_emb view: {err}"))
        })?;
        let ttl_ref = TensorRef::from_array_view(style_ttl.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic style_ttl view: {err}"))
        })?;
        let latent_mask_ref = TensorRef::from_array_view(latent_mask.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic latent_mask view: {err}"))
        })?;
        let text_mask_ref = TensorRef::from_array_view(text_mask.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic text_mask view: {err}"))
        })?;
        let current_ref = TensorRef::from_array_view(current_step_arr.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic current_step view: {err}"))
        })?;
        let total_ref = TensorRef::from_array_view(total_step_arr.view()).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic total_step view: {err}"))
        })?;

        let outputs = session
            .run(ort::inputs![
                "noisy_latent" => noisy_ref,
                "text_emb" => emb_ref,
                "style_ttl" => ttl_ref,
                "latent_mask" => latent_mask_ref,
                "text_mask" => text_mask_ref,
                "current_step" => current_ref,
                "total_step" => total_ref,
            ])
            .map_err(|err| {
                DomainError::RuntimeUnavailable(format!(
                    "supertonic vector_estimator step {step} failed: {err}"
                ))
            })?;

        let denoised_val = outputs
            .get("denoised_latent")
            .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
            .ok_or_else(|| {
                DomainError::RuntimeUnavailable(
                    "supertonic vector_estimator returned no outputs".into(),
                )
            })?;
        xt = extract_array3(denoised_val, "denoised_latent")?;
    }

    Ok(xt)
}

fn run_vocoder(
    session: &mut Session,
    latent: &Array3<f32>,
    wav_len: usize,
) -> Result<Vec<f32>, DomainError> {
    let latent_ref = TensorRef::from_array_view(latent.view()).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic vocoder latent view: {err}"))
    })?;

    let outputs = session
        .run(ort::inputs![
            "latent" => latent_ref,
        ])
        .map_err(|err| {
            DomainError::RuntimeUnavailable(format!("supertonic vocoder inference failed: {err}"))
        })?;

    let wav_val = outputs
        .get("wav_tts")
        .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("supertonic vocoder returned no outputs".into())
        })?;
    let (_, wav_slice) = wav_val.try_extract_tensor::<f32>().map_err(|err| {
        DomainError::RuntimeUnavailable(format!("supertonic wav_tts extraction failed: {err}"))
    })?;

    let keep = wav_len.min(wav_slice.len());
    let mut out = Vec::with_capacity(keep);
    out.extend(
        wav_slice[..keep]
            .iter()
            .copied()
            .map(|s| if s.is_finite() { s } else { 0.0 }),
    );
    Ok(out)
}

fn synthesize_chunk(
    loaded: &mut SupertonicLoaded,
    style: &BlendedStyle,
    chunk_text: &str,
    lang: &str,
    speed: f32,
    rng: &mut impl Rng,
) -> Result<Vec<f32>, DomainError> {
    let wrapped = preprocess_text(chunk_text, lang);
    if wrapped.is_empty() {
        return Ok(Vec::new());
    }

    let token_ids = encode_text_ids(&wrapped, &loaded.unicode_indexer);
    if token_ids.is_empty() {
        return Ok(Vec::new());
    }

    let seq_len = token_ids.len();
    let text_ids = Array2::from_shape_vec((1, seq_len), token_ids).map_err(|err| {
        DomainError::Internal(format!("supertonic text_ids ndarray shape error: {err}"))
    })?;
    let text_mask = Array3::<f32>::ones((1, 1, seq_len));

    let duration_secs = run_duration_predictor(
        &mut loaded.duration_predictor,
        &text_ids,
        &style.dp,
        &text_mask,
        speed,
    )?;

    let text_emb = run_text_encoder(&mut loaded.text_encoder, &text_ids, &style.ttl, &text_mask)?;

    let latent_shape = compute_latent_shape(duration_secs, &loaded.config);
    let (xt, latent_mask) = sample_noisy_latent(latent_shape, rng)?;

    let denoised = run_vector_estimator(
        &mut loaded.vector_estimator,
        xt,
        &text_emb,
        &style.ttl,
        &latent_mask,
        &text_mask,
        DEFAULT_DENOISING_STEPS,
    )?;

    run_vocoder(&mut loaded.vocoder, &denoised, latent_shape.wav_len)
}

fn discover_installed_voices(model_dir: &Path) -> Option<Vec<BaseVoiceInfo>> {
    let styles_dir = model_dir.join(VOICE_STYLES_DIR);
    let entries = std::fs::read_dir(styles_dir).ok()?;

    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                return None;
            }
            let stem = path.file_stem().and_then(|s| s.to_str())?;
            validate_voice_name(stem).ok()?;
            Some(stem.to_string())
        })
        .collect();

    if names.is_empty() {
        return None;
    }
    names.sort();
    names.dedup();

    Some(
        names
            .into_iter()
            .map(|id| BaseVoiceInfo {
                id,
                engine: TtsEngineKind::Supertonic,
                language: "pt-BR".into(),
            })
            .collect(),
    )
}

#[async_trait]
impl TtsEngine for SupertonicTtsEngine {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::Supertonic
    }

    fn model_id(&self) -> &'static str {
        SUPERTONIC_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.loaded.lock().is_ok_and(|g| g.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.loaded.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.cached_voice_list.lock() {
            *guard = None;
        }
    }

    fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
        if let Ok(guard) = self.cached_voice_list.lock()
            && let Some(cached) = guard.as_ref()
        {
            return cached.clone();
        }

        if let Some(discovered) = discover_installed_voices(&self.model_dir) {
            if let Ok(mut guard) = self.cached_voice_list.lock() {
                *guard = Some(discovered.clone());
            }
            return discovered;
        }

        builtin_base_voices()
            .into_iter()
            .filter(|v| v.engine == TtsEngineKind::Supertonic)
            .collect()
    }

    async fn synthesize(
        &self,
        voice: &VoiceSpec,
        text: &str,
        speed_override: Option<f32>,
        language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError> {
        voice.validate()?;
        let blend = voice.resolved_blend()?;
        for comp in &blend.components {
            validate_voice_name(&comp.voice)?;
        }

        let speed = speed_override.unwrap_or(voice.prosody.speed);
        if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
            return Err(DomainError::Validation(format!(
                "speed must be within {MIN_SPEED}..={MAX_SPEED}"
            )));
        }

        let lang = normalize_language_tag(language_override);
        let text_owned = text.to_string();
        let loaded_arc = Arc::clone(&self.loaded);
        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();

        tokio::task::spawn_blocking(move || {
            let mut guard = loaded_arc
                .lock()
                .map_err(|_| DomainError::Internal("supertonic session lock poisoned".into()))?;
            Self::load_into_slot(&mut guard, &model_dir, &runtime)?;

            let loaded = guard.as_mut().ok_or_else(|| {
                DomainError::Internal("supertonic session unexpectedly unloaded".into())
            })?;
            let sample_rate = loaded.config.ae.sample_rate;

            let chunks = chunk_text_grouped(&text_owned, 260);
            if chunks.is_empty() {
                return Ok(SynthesisOutput {
                    samples: Vec::new(),
                    sample_rate,
                });
            }

            let style = resolve_blended_style(&model_dir, &mut loaded.voice_styles, &blend)?;
            let silence_samples = (sample_rate as f32 * INTER_CHUNK_SILENCE_SECS) as usize;
            let mut rng = rand::rng();
            let mut samples = Vec::new();

            for chunk in chunks {
                let chunk_pcm = synthesize_chunk(loaded, &style, &chunk, lang, speed, &mut rng)?;
                if chunk_pcm.is_empty() {
                    continue;
                }
                if !samples.is_empty() && silence_samples > 0 {
                    samples.resize(samples.len() + silence_samples, 0.0);
                }
                samples.extend_from_slice(&chunk_pcm);
            }

            Ok(SynthesisOutput {
                samples,
                sample_rate,
            })
        })
        .await
        .map_err(|err| DomainError::Internal(format!("supertonic worker task failed: {err}")))?
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use tempfile::tempdir;

    use super::*;
    use crate::domain::voice::{BlendComponent, BlendMethod, FxConfig, ProsodyConfig};

    fn write_style_json(dir: &Path, voice: &str, ttl: &[f32], dp: &[f32]) {
        let styles_dir = dir.join(VOICE_STYLES_DIR);
        std::fs::create_dir_all(&styles_dir).expect("create voice_styles dir");

        let ttl_rows: Vec<Vec<f32>> = ttl.chunks(4).map(<[f32]>::to_vec).collect();
        let dp_rows: Vec<Vec<f32>> = dp.chunks(2).map(<[f32]>::to_vec).collect();
        let payload = serde_json::json!({
            "style_ttl": {
                "dims": [1, ttl_rows.len(), 4],
                "data": [ttl_rows],
            },
            "style_dp": {
                "dims": [1, dp_rows.len(), 2],
                "data": [dp_rows],
            },
        });
        std::fs::write(
            styles_dir.join(format!("{voice}.json")),
            serde_json::to_vec(&payload).expect("serialize style json"),
        )
        .expect("write style json");
    }

    #[test]
    fn nfkd_portuguese_preprocessing_and_lang_wrapping() {
        assert_eq!(normalize_language_tag(None), "pt");
        assert_eq!(normalize_language_tag(Some("pt-BR")), "pt");
        assert_eq!(normalize_language_tag(Some("en-US")), "en");
        assert_eq!(normalize_language_tag(Some("en-GB")), "en");
        assert_eq!(normalize_language_tag(Some("es-ES")), "es");
        assert_eq!(normalize_language_tag(Some("fr")), "fr");
        assert_eq!(normalize_language_tag(Some("ko-KR")), "ko");

        let processed = preprocess_text("Olá, ação — café 😊   com  açúcar", "pt");
        assert!(processed.starts_with("<pt>"));
        assert!(processed.ends_with(".</pt>"));
        assert!(!processed.contains('😊'));
        assert!(!processed.contains('—'));
        assert!(processed.contains('-'));
        assert!(!processed.contains("  "));
        // Verify NFKD decomposition of Portuguese accented characters (`á`, `ç`, `ã`).
        assert!(processed.contains("Ola\u{0301},"));
        assert!(processed.contains("ac\u{0327}a\u{0303}o"));
        assert!(processed.contains("ac\u{0327}u\u{0301}car."));

        // Existing terminal punctuation is preserved without doubling periods.
        let excl = preprocess_text("Tudo pronto !", "pt");
        assert_eq!(excl, "<pt>Tudo pronto!</pt>");

        // Whitespace/emoji-only input yields empty string.
        assert_eq!(preprocess_text("   😊🔥  ", "pt"), "");

        // Unicode indexer filters out unmapped (-1) and out-of-range characters.
        let mut indexer = vec![-1_i64; 128];
        indexer['<' as usize] = 1;
        indexer['p' as usize] = 2;
        indexer['t' as usize] = 3;
        indexer['>' as usize] = 4;
        indexer['/' as usize] = 5;
        indexer['a' as usize] = 6;
        let ids = encode_text_ids("<pt>a\u{0301}\u{4E00}</pt>", &indexer);
        assert_eq!(ids, vec![1, 2, 3, 4, 6, 1, 5, 2, 3, 4]);
    }

    #[test]
    fn voice_style_json_loading_and_slerp_blending() {
        let dir = tempdir().expect("tempdir");

        // Orthogonal unit vectors in both style_ttl (shape [1, 2, 4]) and style_dp (shape [1, 2, 2]).
        let mut ttl_a = vec![0.0_f32; 8];
        let mut ttl_b = vec![0.0_f32; 8];
        ttl_a[0] = 1.0;
        ttl_b[1] = 1.0;

        let mut dp_a = vec![0.0_f32; 4];
        let mut dp_b = vec![0.0_f32; 4];
        dp_a[0] = 1.0;
        dp_b[1] = 1.0;

        write_style_json(dir.path(), "M1", &ttl_a, &dp_a);
        write_style_json(dir.path(), "F1", &ttl_b, &dp_b);

        let blend = VoiceBlend {
            method: BlendMethod::Slerp,
            components: vec![
                BlendComponent {
                    voice: "M1".into(),
                    weight: 0.5,
                },
                BlendComponent {
                    voice: "F1".into(),
                    weight: 0.5,
                },
            ],
        };

        let mut cache = HashMap::new();
        let blended = resolve_blended_style(dir.path(), &mut cache, &blend).expect("blend styles");
        assert_eq!(blended.ttl.shape(), &[1, 2, 4]);
        assert_eq!(blended.dp.shape(), &[1, 2, 2]);
        assert_eq!(cache.len(), 2);

        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert!((blended.ttl[[0, 0, 0]] - expected).abs() < 1e-4);
        assert!((blended.ttl[[0, 0, 1]] - expected).abs() < 1e-4);
        assert!((blended.dp[[0, 0, 0]] - expected).abs() < 1e-4);
        assert!((blended.dp[[0, 0, 1]] - expected).abs() < 1e-4);

        let ttl_norm: f32 = blended.ttl.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((ttl_norm - 1.0).abs() < 1e-4);

        // Dynamic voice discovery picks up installed voice_styles/*.json.
        let engine = SupertonicTtsEngine::new(dir.path().to_path_buf(), OrtRuntime::new(1, None));
        let discovered = engine.list_base_voices();
        assert_eq!(discovered.len(), 2);
        assert_eq!(discovered[0].id, "F1");
        assert_eq!(discovered[1].id, "M1");
        assert!(
            discovered
                .iter()
                .all(|v| v.engine == TtsEngineKind::Supertonic && v.language == "pt-BR")
        );
    }

    #[test]
    fn noisy_latent_shape_math_and_standard_normal_sampling() {
        let cfg = SupertonicConfig {
            ae: AeConfig {
                sample_rate: 44_100,
                base_chunk_size: 512,
            },
            ttl: TtlConfig {
                chunk_compress_factor: 6,
                latent_dim: 24,
            },
        };

        let shape = compute_latent_shape(1.0, &cfg);
        assert_eq!(shape.wav_len, 44_100);
        assert_eq!(shape.chunk_size, 3_072);
        assert_eq!(shape.latent_channels, 144);
        assert_eq!(shape.latent_len, 15);

        let tiny = compute_latent_shape(0.0, &cfg);
        assert_eq!(tiny.wav_len, 1);
        assert_eq!(tiny.latent_len, 1);

        let mut rng = StdRng::seed_from_u64(42);
        let (xt, mask) = sample_noisy_latent(shape, &mut rng).expect("sample noisy latent");
        assert_eq!(xt.shape(), &[1, 144, 15]);
        assert_eq!(mask.shape(), &[1, 1, 15]);
        assert!(xt.iter().all(|v| v.is_finite()));
        assert!(mask.iter().all(|&v| (v - 1.0).abs() < f32::EPSILON));

        let mean = xt.iter().sum::<f32>() / xt.len() as f32;
        let var = xt.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / xt.len() as f32;
        assert!(mean.abs() < 0.15, "unexpected normal mean: {mean}");
        assert!((var - 1.0).abs() < 0.2, "unexpected normal variance: {var}");
    }

    #[tokio::test]
    async fn rejects_path_traversal_voice_names() {
        let dir = tempdir().expect("tempdir");
        let engine = SupertonicTtsEngine::new(dir.path().to_path_buf(), OrtRuntime::new(1, None));

        for bad_name in [
            "../etc/passwd",
            "..\\M1",
            "voice_styles/M1",
            "M1.json",
            "M1/../../secret",
            "bad voice",
        ] {
            let spec = VoiceSpec {
                engine: TtsEngineKind::Supertonic,
                voice: Some(bad_name.into()),
                blend: None,
                reference_audio_b64: None,
                prosody: ProsodyConfig::default(),
                fx: FxConfig::default(),
            };
            let err = engine
                .synthesize(&spec, "Olá", None, Some("pt-BR"))
                .await
                .expect_err("expected path traversal rejection");
            assert!(
                matches!(err, DomainError::Validation(_)),
                "expected Validation error for '{bad_name}', got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn returns_model_not_installed_and_default_voices_when_absent() {
        let dir = tempdir().expect("tempdir");
        let engine = SupertonicTtsEngine::new(dir.path().to_path_buf(), OrtRuntime::new(1, None));

        let defaults = engine.list_base_voices();
        assert_eq!(defaults.len(), 10);
        assert!(
            defaults
                .iter()
                .all(|v| v.engine == TtsEngineKind::Supertonic && v.language == "pt-BR")
        );

        let spec = VoiceSpec::from_base_voice("M1");
        let err = engine
            .synthesize(&spec, "Olá mundo!", None, Some("pt-BR"))
            .await
            .expect_err("expected missing model error");
        assert!(
            matches!(err, DomainError::ModelNotInstalled(_)),
            "expected ModelNotInstalled, got {err:?}"
        );
        assert!(!engine.is_loaded());
    }
}
