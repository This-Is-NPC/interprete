use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::f32::consts::PI;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use ndarray::{Array1, Array2, Array3, ArrayD, Axis, Ix3, concatenate};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Outlet, Tensor, TensorElementType, TensorRef, ValueType};
use rand::Rng;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::adapters::driven::pocket_tokenizer::PocketTokenizer;
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::audio::{
    TTS_SAMPLE_RATE, chunk_text_grouped, resample_mono, validate_reference_wav,
};
use crate::domain::error::DomainError;
use crate::domain::voice::{
    BaseVoiceInfo, MAX_SPEED, MIN_SPEED, TtsEngineKind, VoiceSpec, builtin_base_voices,
};

pub const POCKET_TTS_MODEL_ID: &str = "pocket-tts-onnx";
pub const MAX_REFERENCE_AUDIO_BYTES: usize = 5 * 1024 * 1024;
pub const MIN_REFERENCE_AUDIO_SECS: f32 = 1.0;
pub const MAX_REFERENCE_AUDIO_SECS: f32 = 30.0;

const DEFAULT_MAX_SPEAKER_CACHE_ENTRIES: usize = 32;
const DEFAULT_LATENT_DIM: usize = 32;
const DEFAULT_EMBED_DIM: usize = 1024;
const DEFAULT_BOS_BEFORE_VOICE_FILE: &str = "bos_before_voice.npy";
const FLOW_MATCHING_STEPS: usize = 8;
const FLOW_TEMPERATURE: f32 = 0.7;
const EOS_LOGIT_THRESHOLD: f32 = -4.0;
const MIN_GENERATION_FRAMES: usize = 4;
const MAX_GENERATION_FRAMES: usize = 1_500;
const MIMI_DECODE_CHUNK_FRAMES: usize = 15;
const INTER_CHUNK_SILENCE_SAMPLES: usize = 2_880;
const SHORT_INPUT_WORD_THRESHOLD: usize = 5;
const SHORT_INPUT_SPACE_PAD: &str = "        ";

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct StateManifestEntry {
    input_name: String,
    #[serde(default)]
    output_name: String,
    dtype: String,
    shape: Vec<usize>,
    fill: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
struct PocketBundleConfig {
    #[serde(default)]
    insert_bos_before_voice: bool,
    #[serde(default)]
    bos_before_voice_file: Option<String>,
    #[serde(default)]
    model_recommended_frames_after_eos: Option<usize>,
    #[serde(default)]
    max_token_per_chunk: Option<usize>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    pad_with_spaces_for_short_inputs: bool,
    #[serde(default)]
    remove_semicolons: bool,
    #[serde(default)]
    flow_lm_state_manifest: Vec<StateManifestEntry>,
    #[serde(default)]
    mimi_state_manifest: Vec<StateManifestEntry>,
}

struct PocketLoaded {
    bundle: PocketBundleConfig,
    bos_before_voice: Option<Array3<f32>>,
    tokenizer: PocketTokenizer,
    mimi_encoder: Session,
    text_conditioner: Session,
    flow_lm_main: Session,
    flow_lm_flow: Session,
    mimi_decoder: Session,
}

/// Bounded in-memory LRU cache of Mimi speaker conditioning tensors keyed by SHA-256 of raw audio bytes.
/// Never persisted to disk; cleared completely on `unload()`.
#[derive(Debug)]
struct SpeakerEmbeddingCache {
    max_entries: usize,
    entries: HashMap<[u8; 32], Array3<f32>>,
    order: VecDeque<[u8; 32]>,
}

impl SpeakerEmbeddingCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Array3<f32>> {
        let tensor = self.entries.get(key)?.clone();
        self.touch(key);
        Some(tensor)
    }

    fn insert(&mut self, key: [u8; 32], tensor: Array3<f32>) {
        if let Some(slot) = self.entries.get_mut(&key) {
            *slot = tensor;
            self.touch(&key);
            return;
        }
        while self.entries.len() >= self.max_entries {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            } else {
                break;
            }
        }
        self.entries.insert(key, tensor);
        self.order.push_back(key);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn touch(&mut self, key: &[u8; 32]) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
    }
}

/// Stateless Kyutai Pocket TTS ONNX engine supporting zero-shot inline reference audio cloning.
pub struct PocketTtsEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    sessions: Arc<Mutex<Option<PocketLoaded>>>,
    speaker_cache: Arc<Mutex<SpeakerEmbeddingCache>>,
}

impl PocketTtsEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            sessions: Arc::new(Mutex::new(None)),
            speaker_cache: Arc::new(Mutex::new(SpeakerEmbeddingCache::new(
                DEFAULT_MAX_SPEAKER_CACHE_ENTRIES,
            ))),
        }
    }

    #[cfg(test)]
    fn with_cache_capacity(model_dir: PathBuf, runtime: OrtRuntime, capacity: usize) -> Self {
        Self {
            model_dir,
            runtime,
            sessions: Arc::new(Mutex::new(None)),
            speaker_cache: Arc::new(Mutex::new(SpeakerEmbeddingCache::new(capacity))),
        }
    }

    #[cfg(test)]
    fn cached_speaker_count(&self) -> usize {
        self.speaker_cache.lock().map_or(0, |cache| cache.len())
    }
}

#[async_trait]
impl TtsEngine for PocketTtsEngine {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::PocketTts
    }

    fn model_id(&self) -> &'static str {
        POCKET_TTS_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.sessions.lock().is_ok_and(|g| g.is_some())
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.sessions.lock() {
            *guard = None;
        }
        if let Ok(mut cache) = self.speaker_cache.lock() {
            cache.clear();
        }
    }

    fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
        let mut voices: Vec<BaseVoiceInfo> = builtin_base_voices()
            .into_iter()
            .filter(|v| v.engine == TtsEngineKind::PocketTts)
            .collect();

        let bundle = load_bundle_config(&self.model_dir).unwrap_or_default();
        let default_language = infer_bundle_language(&self.model_dir, &bundle);
        let voices_dir = self.model_dir.join("voices");

        for dir in [self.model_dir.as_path(), voices_dir.as_path()] {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if !path.is_file() {
                        continue;
                    }
                    let is_voice_asset =
                        path.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|ext| {
                                ext.eq_ignore_ascii_case("wav") || ext.eq_ignore_ascii_case("bin")
                            });
                    if !is_voice_asset {
                        continue;
                    }
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                        && is_safe_voice_id(stem)
                        && !voices.iter().any(|v| v.id.eq_ignore_ascii_case(stem))
                    {
                        voices.push(BaseVoiceInfo {
                            id: stem.to_string(),
                            engine: TtsEngineKind::PocketTts,
                            language: infer_discovered_voice_language(stem, default_language)
                                .to_string(),
                        });
                    }
                }
            }
        }

        voices.sort_by(|a, b| a.id.cmp(&b.id));
        voices
    }

    async fn synthesize(
        &self,
        voice: &VoiceSpec,
        text: &str,
        speed_override: Option<f32>,
        _language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError> {
        voice.validate()?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(DomainError::Validation("text cannot be empty".into()));
        }

        let speed = speed_override.unwrap_or(voice.prosody.speed);
        if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
            return Err(DomainError::Validation(format!(
                "speed must be within {MIN_SPEED}..={MAX_SPEED}"
            )));
        }

        // Validate inline reference audio or voice ID before loading ONNX sessions so client
        // validation errors fail fast with 400 even when the model is not yet installed.
        let prepared_voice = prepare_voice_input(voice)?;

        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();
        let sessions = Arc::clone(&self.sessions);
        let speaker_cache = Arc::clone(&self.speaker_cache);
        let text_owned = trimmed.to_string();

        tokio::task::spawn_blocking(move || {
            run_synthesis_blocking(
                &model_dir,
                &runtime,
                &sessions,
                &speaker_cache,
                prepared_voice,
                &text_owned,
                speed,
            )
        })
        .await
        .map_err(|err| DomainError::Internal(format!("pocket_tts worker join error: {err}")))?
    }
}

fn run_synthesis_blocking(
    model_dir: &Path,
    runtime: &OrtRuntime,
    sessions: &Arc<Mutex<Option<PocketLoaded>>>,
    speaker_cache: &Arc<Mutex<SpeakerEmbeddingCache>>,
    prepared_voice: PreparedVoiceInput,
    text: &str,
    speed: f32,
) -> Result<SynthesisOutput, DomainError> {
    let mut guard = sessions
        .lock()
        .map_err(|_| DomainError::Internal("pocket_tts session lock poisoned".into()))?;
    if guard.is_none() {
        *guard = Some(load_pocket_sessions(model_dir, runtime)?);
    }
    let loaded = guard
        .as_mut()
        .ok_or_else(|| DomainError::Internal("pocket_tts sessions missing after load".into()))?;

    let voice_source = resolve_voice_source(model_dir, prepared_voice)?;
    let flow_main_plan =
        inspect_flow_lm_main(&loaded.flow_lm_main, &loaded.bundle.flow_lm_state_manifest)?;
    let flow_net_plan = inspect_flow_lm_flow(&loaded.flow_lm_flow)?;

    let raw_speaker_prompt = compute_or_get_speaker_prompt(
        &mut loaded.mimi_encoder,
        speaker_cache,
        voice_source,
        flow_main_plan.embed_dim,
    )?;
    let speaker_prompt = if let Some(bos) = &loaded.bos_before_voice {
        prepend_bos_to_speaker_embeddings(bos, &raw_speaker_prompt)?
    } else {
        raw_speaker_prompt
    };

    let max_tokens_per_chunk = loaded.bundle.max_token_per_chunk.filter(|&n| n > 0);
    let text_chunks = chunk_text_grouped(text, 200);
    let mut token_chunks: Vec<(String, Vec<i64>)> = Vec::with_capacity(text_chunks.len());
    for chunk in &text_chunks {
        let prepared = prepare_text_prompt(chunk, &loaded.bundle);
        if prepared.is_empty() {
            continue;
        }
        token_chunks.extend(encode_chunk_bounded(
            &loaded.tokenizer,
            &prepared,
            max_tokens_per_chunk,
        ));
    }

    let mut pcm = Vec::new();
    let mut rng = rand::rng();

    for (chunk_idx, (chunk_text, token_ids)) in token_chunks.iter().enumerate() {
        if token_ids.is_empty() {
            continue;
        }

        let effective_frames_after_eos =
            compute_frames_after_eos(chunk_text, loaded.bundle.model_recommended_frames_after_eos);
        let text_embeddings = run_text_conditioner(&mut loaded.text_conditioner, token_ids)?;
        let latents = generate_latent_frames(
            loaded,
            &flow_main_plan,
            &flow_net_plan,
            &speaker_prompt,
            &text_embeddings,
            effective_frames_after_eos,
            &mut rng,
        )?;

        if latents.is_empty() {
            continue;
        }

        let chunk_pcm = run_mimi_decoder(
            &mut loaded.mimi_decoder,
            &latents,
            flow_main_plan.latent_dim,
            &loaded.bundle.mimi_state_manifest,
        )?;

        if chunk_idx > 0 && !pcm.is_empty() && !chunk_pcm.is_empty() {
            pcm.resize(pcm.len() + INTER_CHUNK_SILENCE_SAMPLES, 0.0);
        }
        pcm.extend_from_slice(&chunk_pcm);
    }

    if (speed - 1.0).abs() > 1e-3 && !pcm.is_empty() {
        pcm = time_scale_wsola(&pcm, speed);
    }

    Ok(SynthesisOutput {
        samples: pcm,
        sample_rate: TTS_SAMPLE_RATE,
    })
}

enum PreparedVoiceInput {
    InlinePcm24k { sha256: [u8; 32], samples: Vec<f32> },
    BuiltinVoiceId(String),
}

enum ResolvedVoiceSource {
    /// Decoded and resampled 24 kHz mono reference clip with its SHA-256 content hash.
    AudioPcm24k { sha256: [u8; 32], samples: Vec<f32> },
    /// Precomputed speaker conditioning tensor read-only from `model_dir` (e.g. `.bin`).
    PrecomputedLatents { sha256: [u8; 32], bytes: Vec<u8> },
}

fn load_pocket_sessions(
    model_dir: &Path,
    runtime: &OrtRuntime,
) -> Result<PocketLoaded, DomainError> {
    let bundle = load_bundle_config(model_dir)?;
    let bos_before_voice = load_bos_before_voice(model_dir, &bundle)?;
    let tokenizer = PocketTokenizer::from_file(&model_dir.join("tokenizer.model"))?;
    let mimi_encoder = runtime.load_session(&model_dir.join("mimi_encoder.onnx"))?;
    let text_conditioner = runtime.load_session(&model_dir.join("text_conditioner.onnx"))?;
    let flow_lm_main = runtime.load_session(&model_dir.join("flow_lm_main.onnx"))?;
    let flow_lm_flow = runtime.load_session(&model_dir.join("flow_lm_flow.onnx"))?;
    let mimi_decoder = runtime.load_session(&model_dir.join("mimi_decoder.onnx"))?;

    Ok(PocketLoaded {
        bundle,
        bos_before_voice,
        tokenizer,
        mimi_encoder,
        text_conditioner,
        flow_lm_main,
        flow_lm_flow,
        mimi_decoder,
    })
}

fn load_bundle_config(model_dir: &Path) -> Result<PocketBundleConfig, DomainError> {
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

fn load_bos_before_voice(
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

/// Parses a `NumPy` `.npy` (v1.0/v2.0/v3.0) `float32` tensor of shape `[1, 1, D]`, `[1, T, D]`,
/// `[1, D]`, `[T, D]`, or `[D]` into a `[1, T, D]` tensor without `unsafe`.
fn parse_bos_npy_f32(bytes: &[u8]) -> Result<Array3<f32>, DomainError> {
    const MAGIC: &[u8; 6] = b"\x93NUMPY";

    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(DomainError::Integrity("invalid NPY magic header".into()));
    }

    let major = bytes[6];
    let (header_start, header_len) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10_usize, len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(DomainError::Integrity(
                    "truncated NPY v2 header length".into(),
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12_usize, len)
        }
        other => {
            return Err(DomainError::Integrity(format!(
                "unsupported NPY format version {other}"
            )));
        }
    };

    let data_start = header_start
        .checked_add(header_len)
        .ok_or_else(|| DomainError::Integrity("NPY header length overflow".into()))?;
    if bytes.len() < data_start {
        return Err(DomainError::Integrity(
            "NPY header extends beyond buffer".into(),
        ));
    }

    let header = std::str::from_utf8(&bytes[header_start..data_start])
        .map_err(|err| DomainError::Integrity(format!("NPY header is not valid UTF-8: {err}")))?;

    let descr = parse_npy_string_field(header, "descr")?;
    let little_endian = match descr.as_str() {
        "<f4" | "=f4" | "f4" => true,
        ">f4" => false,
        other => {
            return Err(DomainError::Integrity(format!(
                "unsupported NPY dtype '{other}', expected float32 (<f4)"
            )));
        }
    };

    let fortran_order = parse_npy_bool_field(header, "fortran_order")?;
    let shape = parse_npy_shape(header)?;
    if fortran_order && shape.iter().filter(|&&d| d > 1).count() > 1 {
        return Err(DomainError::Integrity(
            "Fortran-ordered multi-dimensional NPY arrays are not supported".into(),
        ));
    }

    let (frames, dim) = match shape.as_slice() {
        [1, frames, dim] | [frames, dim] if *frames > 0 && *dim > 0 => (*frames, *dim),
        [dim] if *dim > 0 => (1, *dim),
        _ => {
            return Err(DomainError::Integrity(format!(
                "unexpected bos_before_voice NPY shape {shape:?}, expected [1, 1, D] or [1, D]"
            )));
        }
    };

    let expected_elems = frames
        .checked_mul(dim)
        .ok_or_else(|| DomainError::Integrity("NPY element count overflow".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| DomainError::Integrity("NPY byte length overflow".into()))?;

    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(DomainError::Integrity(format!(
            "NPY payload size mismatch: expected {expected_bytes} bytes, got {}",
            payload.len()
        )));
    }

    let mut floats = Vec::with_capacity(expected_elems);
    for &raw in payload.as_chunks::<4>().0 {
        let val = if little_endian {
            f32::from_le_bytes(raw)
        } else {
            f32::from_be_bytes(raw)
        };
        floats.push(val);
    }

    Array3::from_shape_vec((1, frames, dim), floats)
        .map_err(|err| DomainError::Integrity(format!("NPY tensor reshape failed: {err}")))
}

fn find_npy_key<'a>(header: &'a str, key: &str) -> Result<&'a str, DomainError> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let pos = header
        .find(&single)
        .map(|i| i + single.len())
        .or_else(|| header.find(&double).map(|i| i + double.len()))
        .ok_or_else(|| DomainError::Integrity(format!("NPY header missing '{key}' field")))?;
    let rest = header[pos..].trim_start();
    rest.strip_prefix(':')
        .map(str::trim_start)
        .ok_or_else(|| DomainError::Integrity(format!("NPY header malformed around '{key}'")))
}

fn parse_npy_string_field(header: &str, key: &str) -> Result<String, DomainError> {
    let rest = find_npy_key(header, key)?;
    let quote = rest
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| DomainError::Integrity(format!("NPY field '{key}' is not a string")))?;
    let after_open = &rest[quote.len_utf8()..];
    let end = after_open
        .find(quote)
        .ok_or_else(|| DomainError::Integrity(format!("unterminated NPY string for '{key}'")))?;
    Ok(after_open[..end].to_string())
}

fn parse_npy_bool_field(header: &str, key: &str) -> Result<bool, DomainError> {
    let rest = find_npy_key(header, key)?;
    if rest.starts_with("False") {
        Ok(false)
    } else if rest.starts_with("True") {
        Ok(true)
    } else {
        Err(DomainError::Integrity(format!(
            "invalid boolean value for NPY field '{key}'"
        )))
    }
}

fn parse_npy_shape(header: &str) -> Result<Vec<usize>, DomainError> {
    let rest = find_npy_key(header, "shape")?;
    let after_open = rest
        .strip_prefix('(')
        .ok_or_else(|| DomainError::Integrity("NPY shape missing opening '('".into()))?;
    let close = after_open
        .find(')')
        .ok_or_else(|| DomainError::Integrity("NPY shape missing closing ')'".into()))?;
    let inner = after_open[..close].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let dim = token.parse::<usize>().map_err(|err| {
            DomainError::Integrity(format!("invalid NPY shape dimension '{token}': {err}"))
        })?;
        dims.push(dim);
    }
    Ok(dims)
}

fn prepend_bos_to_speaker_embeddings(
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

fn prepare_text_prompt(chunk: &str, bundle: &PocketBundleConfig) -> String {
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

fn compute_frames_after_eos(chunk_text: &str, bundle_recommended: Option<usize>) -> usize {
    if let Some(recommended) = bundle_recommended {
        return recommended;
    }
    let word_count = chunk_text.split_whitespace().count();
    let guess = if word_count <= 4 { 3 } else { 1 };
    guess + 2
}

fn encode_chunk_bounded(
    tokenizer: &PocketTokenizer,
    chunk: &str,
    max_tokens: Option<usize>,
) -> Vec<(String, Vec<i64>)> {
    let full_tokens = tokenizer.encode(chunk);
    if full_tokens.is_empty() {
        return Vec::new();
    }
    let Some(limit) = max_tokens.filter(|&n| n > 0) else {
        return vec![(chunk.to_string(), full_tokens)];
    };
    if full_tokens.len() <= limit {
        return vec![(chunk.to_string(), full_tokens)];
    }

    let mut out = Vec::new();
    let mut current_text = String::new();
    let mut current_tokens: Vec<i64> = Vec::new();

    for word in chunk.split_whitespace() {
        let candidate_text = if current_text.is_empty() {
            word.to_string()
        } else {
            format!("{current_text} {word}")
        };
        let candidate_tokens = tokenizer.encode(&candidate_text);
        if candidate_tokens.len() <= limit {
            current_text = candidate_text;
            current_tokens = candidate_tokens;
            continue;
        }

        if !current_tokens.is_empty() {
            out.push((
                std::mem::take(&mut current_text),
                std::mem::take(&mut current_tokens),
            ));
        }

        let word_tokens = tokenizer.encode(word);
        if word_tokens.len() <= limit {
            current_text.push_str(word);
            current_tokens = word_tokens;
        } else {
            for slice in word_tokens.chunks(limit) {
                if !slice.is_empty() {
                    out.push((word.to_string(), slice.to_vec()));
                }
            }
        }
    }

    if !current_tokens.is_empty() {
        out.push((current_text, current_tokens));
    }
    out
}

fn infer_bundle_language(model_dir: &Path, bundle: &PocketBundleConfig) -> &'static str {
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

fn infer_discovered_voice_language(stem: &str, bundle_default: &'static str) -> &'static str {
    let lower = stem.to_ascii_lowercase();
    if lower.ends_with("_pt") || lower.ends_with("_pt_br") || lower.starts_with("pt_") {
        "pt-BR"
    } else {
        bundle_default
    }
}

fn is_safe_voice_id(voice_id: &str) -> bool {
    !voice_id.is_empty()
        && voice_id.len() <= 64
        && voice_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Decodes an inline base64 WAV payload, validates size & duration bounds, hashes raw bytes,
/// and resamples to 24 kHz mono `f32`.
pub(crate) fn decode_and_validate_reference_b64(
    reference_b64: &str,
) -> Result<([u8; 32], Vec<f32>), DomainError> {
    let trimmed = reference_b64.trim();
    if trimmed.is_empty() {
        return Err(DomainError::Validation(
            "reference_audio_b64 cannot be empty".into(),
        ));
    }

    let raw_bytes = BASE64_STANDARD
        .decode(trimmed)
        .map_err(|err| DomainError::Validation(format!("invalid base64 reference audio: {err}")))?;

    let sha256: [u8; 32] = Sha256::digest(&raw_bytes).into();
    let (samples, sample_rate, _duration_secs) = validate_reference_wav(
        &raw_bytes,
        MAX_REFERENCE_AUDIO_BYTES,
        MIN_REFERENCE_AUDIO_SECS,
        MAX_REFERENCE_AUDIO_SECS,
    )?;

    let pcm_24k = resample_mono(&samples, sample_rate, TTS_SAMPLE_RATE)?;
    Ok((sha256, pcm_24k))
}

fn prepare_voice_input(voice: &VoiceSpec) -> Result<PreparedVoiceInput, DomainError> {
    if let Some(ref_b64) = &voice.reference_audio_b64 {
        let (sha256, samples) = decode_and_validate_reference_b64(ref_b64)?;
        return Ok(PreparedVoiceInput::InlinePcm24k { sha256, samples });
    }

    let voice_id = voice.voice.as_deref().ok_or_else(|| {
        DomainError::Validation(
            "pocket_tts voice spec requires 'reference_audio_b64' or 'voice'".into(),
        )
    })?;

    if !is_safe_voice_id(voice_id) {
        return Err(DomainError::Validation(format!(
            "invalid pocket_tts voice identifier: '{voice_id}'"
        )));
    }

    Ok(PreparedVoiceInput::BuiltinVoiceId(voice_id.to_string()))
}

fn resolve_voice_source(
    model_dir: &Path,
    prepared: PreparedVoiceInput,
) -> Result<ResolvedVoiceSource, DomainError> {
    let voice_id = match prepared {
        PreparedVoiceInput::InlinePcm24k { sha256, samples } => {
            return Ok(ResolvedVoiceSource::AudioPcm24k { sha256, samples });
        }
        PreparedVoiceInput::BuiltinVoiceId(id) => id,
    };

    let wav_candidates = [
        model_dir.join(format!("{voice_id}.wav")),
        model_dir.join("voices").join(format!("{voice_id}.wav")),
    ];
    for candidate in &wav_candidates {
        if candidate.is_file() {
            let raw_bytes = std::fs::read(candidate).map_err(|err| {
                DomainError::Internal(format!(
                    "failed to read built-in voice reference {}: {err}",
                    candidate.display()
                ))
            })?;
            let sha256: [u8; 32] = Sha256::digest(&raw_bytes).into();
            let (samples, sample_rate, _duration) = validate_reference_wav(
                &raw_bytes,
                MAX_REFERENCE_AUDIO_BYTES,
                MIN_REFERENCE_AUDIO_SECS,
                MAX_REFERENCE_AUDIO_SECS,
            )?;
            let pcm_24k = resample_mono(&samples, sample_rate, TTS_SAMPLE_RATE)?;
            return Ok(ResolvedVoiceSource::AudioPcm24k {
                sha256,
                samples: pcm_24k,
            });
        }
    }

    let bin_candidates = [
        model_dir.join(format!("{voice_id}.bin")),
        model_dir.join("voices").join(format!("{voice_id}.bin")),
    ];
    for candidate in &bin_candidates {
        if candidate.is_file() {
            let bytes = std::fs::read(candidate).map_err(|err| {
                DomainError::Internal(format!(
                    "failed to read built-in voice embedding {}: {err}",
                    candidate.display()
                ))
            })?;
            let sha256: [u8; 32] = Sha256::digest(&bytes).into();
            return Ok(ResolvedVoiceSource::PrecomputedLatents { sha256, bytes });
        }
    }

    Err(DomainError::NotFound(format!(
        "pocket_tts base voice '{voice_id}' not found in model directory; supply 'default_pt' or inline 'reference_audio_b64' for zero-shot cloning"
    )))
}

fn compute_or_get_speaker_prompt(
    mimi_encoder: &mut Session,
    speaker_cache: &Arc<Mutex<SpeakerEmbeddingCache>>,
    source: ResolvedVoiceSource,
    expected_embed_dim: usize,
) -> Result<Array3<f32>, DomainError> {
    let key = match &source {
        ResolvedVoiceSource::AudioPcm24k { sha256, .. }
        | ResolvedVoiceSource::PrecomputedLatents { sha256, .. } => *sha256,
    };

    if let Ok(mut cache) = speaker_cache.lock()
        && let Some(hit) = cache.get(&key)
    {
        return Ok(hit);
    }

    let computed = match source {
        ResolvedVoiceSource::AudioPcm24k { samples, .. } => {
            run_mimi_encoder(mimi_encoder, &samples, expected_embed_dim)?
        }
        ResolvedVoiceSource::PrecomputedLatents { bytes, .. } => {
            decode_precomputed_latents(&bytes, expected_embed_dim)?
        }
    };

    if let Ok(mut cache) = speaker_cache.lock() {
        cache.insert(key, computed.clone());
    }
    Ok(computed)
}

fn decode_precomputed_latents(
    bytes: &[u8],
    expected_embed_dim: usize,
) -> Result<Array3<f32>, DomainError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(DomainError::Integrity(
            "precomputed voice embedding binary has invalid byte length".into(),
        ));
    }
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();
    if expected_embed_dim == 0 || !floats.len().is_multiple_of(expected_embed_dim) {
        return Err(DomainError::Integrity(format!(
            "precomputed voice embedding float count ({}) is not divisible by embed dim ({expected_embed_dim})",
            floats.len()
        )));
    }
    let frames = floats.len() / expected_embed_dim;
    Array3::from_shape_vec((1, frames, expected_embed_dim), floats)
        .map_err(|err| DomainError::Internal(format!("precomputed voice reshape failed: {err}")))
}

fn run_mimi_encoder(
    session: &mut Session,
    pcm_24k: &[f32],
    expected_embed_dim: usize,
) -> Result<Array3<f32>, DomainError> {
    let (input_name, input_rank, output_name) = {
        let first_in = session.inputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("mimi_encoder.onnx exposes no inputs".into())
        })?;
        let first_out = session.outputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("mimi_encoder.onnx exposes no outputs".into())
        })?;
        let rank = first_in
            .dtype()
            .tensor_shape()
            .map_or(3, |shape| shape.len());
        (
            first_in.name().to_string(),
            rank,
            first_out.name().to_string(),
        )
    };

    let input_tensor: DynValue = match input_rank {
        1 => Tensor::from_array(Array1::from_vec(pcm_24k.to_vec()))
            .map_err(|err| DomainError::Internal(format!("mimi_encoder input tensor: {err}")))?
            .into_dyn(),
        2 => Tensor::from_array(
            Array2::from_shape_vec((1, pcm_24k.len()), pcm_24k.to_vec())
                .map_err(|err| DomainError::Internal(format!("mimi_encoder 2D reshape: {err}")))?,
        )
        .map_err(|err| DomainError::Internal(format!("mimi_encoder input tensor: {err}")))?
        .into_dyn(),
        _ => Tensor::from_array(
            Array3::from_shape_vec((1, 1, pcm_24k.len()), pcm_24k.to_vec())
                .map_err(|err| DomainError::Internal(format!("mimi_encoder 3D reshape: {err}")))?,
        )
        .map_err(|err| DomainError::Internal(format!("mimi_encoder input tensor: {err}")))?
        .into_dyn(),
    };

    let inputs = vec![(
        Cow::Owned(input_name),
        SessionInputValue::from(input_tensor),
    )];
    let outputs = session.run(inputs).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("mimi_encoder run failed: {err}"))
    })?;

    let first_out = outputs.get(&output_name).ok_or_else(|| {
        DomainError::RuntimeUnavailable("mimi_encoder.onnx returned no outputs".into())
    })?;
    let view = first_out
        .try_extract_array::<f32>()
        .map_err(|err| DomainError::Internal(format!("mimi_encoder output extract: {err}")))?;

    normalize_to_3d_embeddings(view.to_owned(), expected_embed_dim, "mimi_encoder")
}

fn run_text_conditioner(
    session: &mut Session,
    token_ids: &[i64],
) -> Result<Array3<f32>, DomainError> {
    let (input_name, input_rank, output_name) = {
        let first_in = session.inputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("text_conditioner.onnx exposes no inputs".into())
        })?;
        let first_out = session.outputs().first().ok_or_else(|| {
            DomainError::RuntimeUnavailable("text_conditioner.onnx exposes no outputs".into())
        })?;
        let rank = first_in
            .dtype()
            .tensor_shape()
            .map_or(2, |shape| shape.len());
        (
            first_in.name().to_string(),
            rank,
            first_out.name().to_string(),
        )
    };

    let input_tensor: DynValue = if input_rank == 1 {
        Tensor::from_array(Array1::from_vec(token_ids.to_vec()))
            .map_err(|err| DomainError::Internal(format!("text_conditioner input tensor: {err}")))?
            .into_dyn()
    } else {
        Tensor::from_array(
            Array2::from_shape_vec((1, token_ids.len()), token_ids.to_vec()).map_err(|err| {
                DomainError::Internal(format!("text_conditioner 2D reshape: {err}"))
            })?,
        )
        .map_err(|err| DomainError::Internal(format!("text_conditioner input tensor: {err}")))?
        .into_dyn()
    };

    let inputs = vec![(
        Cow::Owned(input_name),
        SessionInputValue::from(input_tensor),
    )];
    let outputs = session.run(inputs).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("text_conditioner run failed: {err}"))
    })?;

    let first_out = outputs.get(&output_name).ok_or_else(|| {
        DomainError::RuntimeUnavailable("text_conditioner.onnx returned no outputs".into())
    })?;
    let view = first_out
        .try_extract_array::<f32>()
        .map_err(|err| DomainError::Internal(format!("text_conditioner output extract: {err}")))?;

    let owned = view.to_owned();
    let dims = owned.shape().to_vec();
    match dims.as_slice() {
        [b, t, d] => owned.into_dimensionality::<Ix3>().map_err(|err| {
            DomainError::Internal(format!(
                "text_conditioner 3D view failed ({b}x{t}x{d}): {err}"
            ))
        }),
        [t, d] => {
            let flat = owned.into_raw_vec_and_offset().0;
            Array3::from_shape_vec((1, *t, *d), flat).map_err(|err| {
                DomainError::Internal(format!("text_conditioner 2D->3D reshape failed: {err}"))
            })
        }
        other => Err(DomainError::RuntimeUnavailable(format!(
            "unexpected text_conditioner output shape {other:?}"
        ))),
    }
}

fn normalize_to_3d_embeddings(
    arr: ArrayD<f32>,
    expected_embed_dim: usize,
    stage: &str,
) -> Result<Array3<f32>, DomainError> {
    let dims = arr.shape().to_vec();
    match dims.as_slice() {
        [_, d1, d2] => {
            let arr3 = arr.into_dimensionality::<Ix3>().map_err(|err| {
                DomainError::Internal(format!("{stage} 3D conversion failed: {err}"))
            })?;
            if *d2 == expected_embed_dim || *d1 != expected_embed_dim {
                Ok(arr3.as_standard_layout().into_owned())
            } else {
                // Transpose [B, D, T] -> [B, T, D] so channel dimension is always last.
                Ok(arr3
                    .permuted_axes([0, 2, 1])
                    .as_standard_layout()
                    .into_owned())
            }
        }
        [d1, d2] => {
            let flat = arr.into_raw_vec_and_offset().0;
            let raw = Array3::from_shape_vec((1, *d1, *d2), flat)
                .map_err(|err| DomainError::Internal(format!("{stage} 2D->3D reshape: {err}")))?;
            if *d2 == expected_embed_dim || *d1 != expected_embed_dim {
                Ok(raw)
            } else {
                Ok(raw
                    .permuted_axes([0, 2, 1])
                    .as_standard_layout()
                    .into_owned())
            }
        }
        other => Err(DomainError::RuntimeUnavailable(format!(
            "unexpected {stage} output shape {other:?}"
        ))),
    }
}

struct StateSlot {
    input_name: String,
    output_name: String,
}

struct FlowLmMainPlan {
    sequence_input: String,
    text_embeddings_input: String,
    conditioning_output: String,
    eos_output: String,
    latent_dim: usize,
    embed_dim: usize,
    state_slots: Vec<StateSlot>,
}

fn inspect_flow_lm_main(
    session: &Session,
    manifest: &[StateManifestEntry],
) -> Result<FlowLmMainPlan, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 2 || outputs.len() < 2 {
        return Err(DomainError::RuntimeUnavailable(
            "flow_lm_main.onnx must declare at least 2 inputs and 2 outputs".into(),
        ));
    }

    let sequence_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("sequence") || n.contains("latent") || n.contains("audio")
        })
        .unwrap_or(&inputs[0]);

    let text_outlet = inputs
        .iter()
        .find(|o| {
            o.name() != sequence_outlet.name() && {
                let n = o.name().to_ascii_lowercase();
                n.contains("text") || n.contains("embed") || n.contains("cond")
            }
        })
        .or_else(|| inputs.iter().find(|o| o.name() != sequence_outlet.name()))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable(
                "flow_lm_main.onnx missing text_embeddings input".into(),
            )
        })?;

    let conditioning_output = outputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("conditioning") || n.contains("cond")
        })
        .unwrap_or(&outputs[0])
        .name()
        .to_string();

    let eos_output = outputs
        .iter()
        .find(|o| o.name() != conditioning_output && o.name().to_ascii_lowercase().contains("eos"))
        .or_else(|| outputs.iter().find(|o| o.name() != conditioning_output))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("flow_lm_main.onnx missing eos_logit output".into())
        })?
        .name()
        .to_string();

    let latent_dim = static_last_dim(sequence_outlet).unwrap_or(DEFAULT_LATENT_DIM);
    let embed_dim = static_last_dim(text_outlet).unwrap_or(DEFAULT_EMBED_DIM);

    let state_slots = build_state_slots(
        inputs,
        outputs,
        &[sequence_outlet.name(), text_outlet.name()],
        &[&conditioning_output, &eos_output],
        manifest,
    )?;

    Ok(FlowLmMainPlan {
        sequence_input: sequence_outlet.name().to_string(),
        text_embeddings_input: text_outlet.name().to_string(),
        conditioning_output,
        eos_output,
        latent_dim,
        embed_dim,
        state_slots,
    })
}

struct FlowLmFlowPlan {
    cond_input: String,
    cond_rank: usize,
    start_time_input: Option<(String, usize)>,
    end_time_input: (String, usize),
    latent_input: String,
    latent_rank: usize,
    output_name: String,
}

fn inspect_flow_lm_flow(session: &Session) -> Result<FlowLmFlowPlan, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.len() < 3 || outputs.is_empty() {
        return Err(DomainError::RuntimeUnavailable(
            "flow_lm_flow.onnx must declare at least 3 inputs and 1 output".into(),
        ));
    }

    let cond_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n == "c" || n.contains("cond")
        })
        .unwrap_or(&inputs[0]);

    let start_outlet = inputs.iter().find(|o| {
        let n = o.name().to_ascii_lowercase();
        n == "s" || n == "start_t" || n == "t_start"
    });

    let end_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            (n == "t" || n.contains("time") || n == "end_t")
                && start_outlet.is_none_or(|s| s.name() != o.name())
        })
        .or_else(|| {
            inputs.iter().find(|o| {
                o.name() != cond_outlet.name() && start_outlet.is_none_or(|s| s.name() != o.name())
            })
        })
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("flow_lm_flow.onnx missing time input 't'".into())
        })?;

    let latent_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            (n == "x" || n.contains("latent") || n.contains("noise"))
                && o.name() != cond_outlet.name()
                && o.name() != end_outlet.name()
                && start_outlet.is_none_or(|s| s.name() != o.name())
        })
        .or_else(|| {
            inputs.iter().find(|o| {
                o.name() != cond_outlet.name()
                    && o.name() != end_outlet.name()
                    && start_outlet.is_none_or(|s| s.name() != o.name())
            })
        })
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("flow_lm_flow.onnx missing latent input 'x'".into())
        })?;

    Ok(FlowLmFlowPlan {
        cond_input: cond_outlet.name().to_string(),
        cond_rank: outlet_rank(cond_outlet).unwrap_or(2),
        start_time_input: start_outlet.map(|o| (o.name().to_string(), outlet_rank(o).unwrap_or(2))),
        end_time_input: (
            end_outlet.name().to_string(),
            outlet_rank(end_outlet).unwrap_or(2),
        ),
        latent_input: latent_outlet.name().to_string(),
        latent_rank: outlet_rank(latent_outlet).unwrap_or(2),
        output_name: outputs[0].name().to_string(),
    })
}

fn static_last_dim(outlet: &Outlet) -> Option<usize> {
    let shape = outlet.dtype().tensor_shape()?;
    let last = *shape.last()?;
    usize::try_from(last).ok().filter(|&v| v > 0)
}

fn outlet_rank(outlet: &Outlet) -> Option<usize> {
    outlet.dtype().tensor_shape().map(|shape| shape.len())
}

fn build_state_slots(
    inputs: &[Outlet],
    outputs: &[Outlet],
    primary_inputs: &[&str],
    primary_outputs: &[&str],
    manifest: &[StateManifestEntry],
) -> Result<Vec<StateSlot>, DomainError> {
    let manifest_outputs: HashMap<&str, &str> = manifest
        .iter()
        .filter(|entry| !entry.output_name.is_empty())
        .map(|entry| (entry.input_name.as_str(), entry.output_name.as_str()))
        .collect();

    let state_inputs: Vec<&str> = inputs
        .iter()
        .map(Outlet::name)
        .filter(|name| !primary_inputs.contains(name))
        .collect();

    let mut remaining_outputs: Vec<&str> = outputs
        .iter()
        .map(Outlet::name)
        .filter(|name| !primary_outputs.contains(name))
        .collect();

    let mut slots = Vec::with_capacity(state_inputs.len());
    for in_name in state_inputs {
        let mut candidates = Vec::with_capacity(5);
        if let Some(&mapped_out) = manifest_outputs.get(in_name) {
            candidates.push(mapped_out.to_string());
        }
        candidates.push(format!("out_{in_name}"));
        candidates.push(format!("{in_name}_out"));
        candidates.push(in_name.replacen("past_", "present_", 1));
        candidates.push(in_name.to_string());

        let matched_idx = candidates
            .iter()
            .find_map(|cand| {
                remaining_outputs
                    .iter()
                    .position(|out| *out == cand.as_str())
            })
            .or((!remaining_outputs.is_empty()).then_some(0));

        let out_idx = matched_idx.ok_or_else(|| {
            DomainError::RuntimeUnavailable(format!(
                "missing matching ONNX state output for input '{in_name}'"
            ))
        })?;
        let out_name = remaining_outputs.remove(out_idx).to_string();
        slots.push(StateSlot {
            input_name: in_name.to_string(),
            output_name: out_name,
        });
    }

    Ok(slots)
}

fn allocate_initial_states(
    session: &Session,
    slots: &[StateSlot],
    manifest: &[StateManifestEntry],
) -> Result<HashMap<String, DynValue>, DomainError> {
    let manifest_by_name: HashMap<&str, &StateManifestEntry> = manifest
        .iter()
        .map(|entry| (entry.input_name.as_str(), entry))
        .collect();

    let mut states = HashMap::with_capacity(slots.len());
    for slot in slots {
        let initial = if let Some(entry) = manifest_by_name.get(slot.input_name.as_str()) {
            tensor_from_manifest_entry(entry)?
        } else {
            let outlet = session
                .inputs()
                .iter()
                .find(|o| o.name() == slot.input_name)
                .ok_or_else(|| {
                    DomainError::Internal(format!(
                        "state input '{}' not found in ONNX session",
                        slot.input_name
                    ))
                })?;
            zero_tensor_for_outlet(outlet)?
        };
        states.insert(slot.input_name.clone(), initial);
    }
    Ok(states)
}

#[derive(Debug, Clone, PartialEq)]
enum ManifestTensorData {
    Float32(Vec<usize>, Vec<f32>),
    Float64(Vec<usize>, Vec<f64>),
    Bool(Vec<usize>, Vec<bool>),
    Int64(Vec<usize>, Vec<i64>),
    Int32(Vec<usize>, Vec<i32>),
    Uint8(Vec<usize>, Vec<u8>),
    Int8(Vec<usize>, Vec<i8>),
}

fn build_manifest_tensor_data(
    entry: &StateManifestEntry,
) -> Result<ManifestTensorData, DomainError> {
    let shape = entry.shape.clone();
    let num_elements = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            DomainError::Integrity(format!(
                "state manifest shape overflow for '{}': {:?}",
                entry.input_name, entry.shape
            ))
        })?;

    let dtype = entry.dtype.trim().to_ascii_lowercase();
    let fill = entry.fill.trim().to_ascii_lowercase();

    match dtype.as_str() {
        "float32" | "f32" | "float" => {
            let val = match fill.as_str() {
                "nan" => f32::NAN,
                "ones" => 1.0_f32,
                _ => 0.0_f32,
            };
            Ok(ManifestTensorData::Float32(shape, vec![val; num_elements]))
        }
        "float64" | "f64" | "double" => {
            let val = match fill.as_str() {
                "nan" => f64::NAN,
                "ones" => 1.0_f64,
                _ => 0.0_f64,
            };
            Ok(ManifestTensorData::Float64(shape, vec![val; num_elements]))
        }
        "bool" => Ok(ManifestTensorData::Bool(
            shape,
            vec![fill == "ones"; num_elements],
        )),
        "int64" | "i64" => Ok(ManifestTensorData::Int64(
            shape,
            vec![i64::from(fill == "ones"); num_elements],
        )),
        "int32" | "i32" => Ok(ManifestTensorData::Int32(
            shape,
            vec![i32::from(fill == "ones"); num_elements],
        )),
        "uint8" | "u8" => Ok(ManifestTensorData::Uint8(
            shape,
            vec![u8::from(fill == "ones"); num_elements],
        )),
        "int8" | "i8" => Ok(ManifestTensorData::Int8(
            shape,
            vec![i8::from(fill == "ones"); num_elements],
        )),
        other => Err(DomainError::RuntimeUnavailable(format!(
            "unsupported state manifest dtype '{other}' for '{}'",
            entry.input_name
        ))),
    }
}

fn tensor_from_manifest_entry(entry: &StateManifestEntry) -> Result<DynValue, DomainError> {
    let data = build_manifest_tensor_data(entry)?;
    let map_err = |err: ort::Error| {
        DomainError::Internal(format!(
            "init {} manifest state {}: {err}",
            entry.dtype, entry.input_name
        ))
    };

    let tensor: DynValue = match data {
        ManifestTensorData::Float32(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        ManifestTensorData::Float64(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        ManifestTensorData::Bool(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        ManifestTensorData::Int64(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        ManifestTensorData::Int32(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        ManifestTensorData::Uint8(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        ManifestTensorData::Int8(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
    };

    Ok(tensor)
}

fn zero_tensor_for_outlet(outlet: &Outlet) -> Result<DynValue, DomainError> {
    let ValueType::Tensor {
        ty,
        shape,
        dimension_symbols,
    } = outlet.dtype()
    else {
        return Err(DomainError::RuntimeUnavailable(format!(
            "unsupported non-tensor ONNX state input '{}'",
            outlet.name()
        )));
    };

    let mut concrete_shape = Vec::with_capacity(shape.len());
    for (axis, &dim) in shape.iter().enumerate() {
        if dim >= 0 {
            concrete_shape.push(dim as usize);
        } else {
            let sym = dimension_symbols
                .get(axis)
                .map_or("", String::as_str)
                .to_ascii_lowercase();
            let resolved = usize::from(sym.contains("batch") || sym == "b");
            concrete_shape.push(resolved);
        }
    }

    let num_elements: usize = concrete_shape.iter().copied().product();
    let tensor: DynValue = match ty {
        TensorElementType::Float32 => {
            Tensor::from_array((concrete_shape, vec![0.0_f32; num_elements]))
                .map_err(|err| {
                    DomainError::Internal(format!("init f32 state {}: {err}", outlet.name()))
                })?
                .into_dyn()
        }
        TensorElementType::Float64 => {
            Tensor::from_array((concrete_shape, vec![0.0_f64; num_elements]))
                .map_err(|err| {
                    DomainError::Internal(format!("init f64 state {}: {err}", outlet.name()))
                })?
                .into_dyn()
        }
        TensorElementType::Int64 => Tensor::from_array((concrete_shape, vec![0_i64; num_elements]))
            .map_err(|err| {
                DomainError::Internal(format!("init i64 state {}: {err}", outlet.name()))
            })?
            .into_dyn(),
        TensorElementType::Int32 => Tensor::from_array((concrete_shape, vec![0_i32; num_elements]))
            .map_err(|err| {
                DomainError::Internal(format!("init i32 state {}: {err}", outlet.name()))
            })?
            .into_dyn(),
        TensorElementType::Bool => Tensor::from_array((concrete_shape, vec![false; num_elements]))
            .map_err(|err| {
                DomainError::Internal(format!("init bool state {}: {err}", outlet.name()))
            })?
            .into_dyn(),
        TensorElementType::Uint8 => Tensor::from_array((concrete_shape, vec![0_u8; num_elements]))
            .map_err(|err| {
                DomainError::Internal(format!("init u8 state {}: {err}", outlet.name()))
            })?
            .into_dyn(),
        TensorElementType::Int8 => Tensor::from_array((concrete_shape, vec![0_i8; num_elements]))
            .map_err(|err| {
                DomainError::Internal(format!("init i8 state {}: {err}", outlet.name()))
            })?
            .into_dyn(),
        other => {
            return Err(DomainError::RuntimeUnavailable(format!(
                "unsupported ONNX state tensor element type {other} for '{}'",
                outlet.name()
            )));
        }
    };
    Ok(tensor)
}

fn generate_latent_frames(
    loaded: &mut PocketLoaded,
    main_plan: &FlowLmMainPlan,
    flow_plan: &FlowLmFlowPlan,
    speaker_prompt: &Array3<f32>,
    text_embeddings: &Array3<f32>,
    frames_after_eos: usize,
    rng: &mut impl Rng,
) -> Result<Vec<Vec<f32>>, DomainError> {
    let mut states = allocate_initial_states(
        &loaded.flow_lm_main,
        &main_plan.state_slots,
        &loaded.bundle.flow_lm_state_manifest,
    )?;

    let empty_seq = Array3::<f32>::zeros((1, 0, main_plan.latent_dim));
    let empty_text = Array3::<f32>::zeros((1, 0, main_plan.embed_dim));

    // Step 1: Prefill FlowLM KV-cache with Mimi speaker conditioning latents
    // (including prepended bos_before_voice when configured by bundle.json).
    if speaker_prompt.shape()[1] > 0 {
        let _ = run_flow_lm_step(
            &mut loaded.flow_lm_main,
            main_plan,
            &mut states,
            &empty_seq,
            speaker_prompt,
        )?;
    }

    // Step 2: Prefill FlowLM KV-cache with text token embeddings.
    if text_embeddings.shape()[1] > 0 {
        let _ = run_flow_lm_step(
            &mut loaded.flow_lm_main,
            main_plan,
            &mut states,
            &empty_seq,
            text_embeddings,
        )?;
    }

    let text_tokens = text_embeddings.shape()[1];
    let min_frames = MIN_GENERATION_FRAMES
        .saturating_add(frames_after_eos)
        .min(MAX_GENERATION_FRAMES);
    let max_frames = (text_tokens.saturating_mul(8) + 48).clamp(min_frames, MAX_GENERATION_FRAMES);

    // Kyutai Pocket TTS uses NaN as the BOS sentinel frame on the first generation step.
    let mut current_seq = Array3::<f32>::from_elem((1, 1, main_plan.latent_dim), f32::NAN);
    let mut generated_latents = Vec::with_capacity(max_frames.min(256));
    let mut eos_step: Option<usize> = None;

    for step in 0..max_frames {
        let (conditioning, eos_logit) = run_flow_lm_step(
            &mut loaded.flow_lm_main,
            main_plan,
            &mut states,
            &current_seq,
            &empty_text,
        )?;

        if eos_step.is_none()
            && step >= MIN_GENERATION_FRAMES
            && eos_logit.is_finite()
            && eos_logit > EOS_LOGIT_THRESHOLD
        {
            eos_step = Some(step);
        }

        if let Some(detected_at) = eos_step
            && step >= detected_at.saturating_add(frames_after_eos)
            && !generated_latents.is_empty()
        {
            break;
        }

        let next_latent = run_flow_matching_euler(
            &mut loaded.flow_lm_flow,
            flow_plan,
            &conditioning,
            main_plan.latent_dim,
            rng,
        )?;

        for (k, &val) in next_latent.iter().enumerate() {
            current_seq[[0, 0, k]] = val;
        }
        generated_latents.push(next_latent);
    }

    Ok(generated_latents)
}

fn run_flow_lm_step(
    session: &mut Session,
    plan: &FlowLmMainPlan,
    states: &mut HashMap<String, DynValue>,
    sequence: &Array3<f32>,
    text_embeddings: &Array3<f32>,
) -> Result<(Vec<f32>, f32), DomainError> {
    let seq_ref = TensorRef::from_array_view(sequence.view())
        .map_err(|err| DomainError::Internal(format!("flow_lm_main sequence view: {err}")))?;
    let text_ref = TensorRef::from_array_view(text_embeddings.view())
        .map_err(|err| DomainError::Internal(format!("flow_lm_main text view: {err}")))?;

    let mut next_states: Vec<(String, DynValue)> = Vec::with_capacity(plan.state_slots.len());
    let (conditioning, eos_logit) = {
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + plan.state_slots.len());
        inputs.push((Cow::Borrowed(&plan.sequence_input), seq_ref.into()));
        inputs.push((Cow::Borrowed(&plan.text_embeddings_input), text_ref.into()));
        for slot in &plan.state_slots {
            let val = states.get(&slot.input_name).ok_or_else(|| {
                DomainError::Internal(format!("missing FlowLM state '{}'", slot.input_name))
            })?;
            inputs.push((
                Cow::Borrowed(&slot.input_name),
                SessionInputValue::from(val),
            ));
        }

        let mut outputs = session.run(inputs).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("flow_lm_main run failed: {err}"))
        })?;

        let cond_vec = {
            let cond_val = outputs.get(&plan.conditioning_output).ok_or_else(|| {
                DomainError::RuntimeUnavailable(format!(
                    "flow_lm_main missing output '{}'",
                    plan.conditioning_output
                ))
            })?;
            let (_, data) = cond_val.try_extract_tensor::<f32>().map_err(|err| {
                DomainError::Internal(format!("flow_lm_main conditioning extract: {err}"))
            })?;
            // Take the last time step's conditioning vector if shape is [1, T, D].
            if data.len() > plan.embed_dim {
                data[data.len() - plan.embed_dim..].to_vec()
            } else {
                data.to_vec()
            }
        };

        let eos_val = outputs.get(&plan.eos_output).ok_or_else(|| {
            DomainError::RuntimeUnavailable(format!(
                "flow_lm_main missing output '{}'",
                plan.eos_output
            ))
        })?;
        let (_, eos_data) = eos_val.try_extract_tensor::<f32>().map_err(|err| {
            DomainError::Internal(format!("flow_lm_main eos_logit extract: {err}"))
        })?;
        let eos_scalar = eos_data.last().copied().unwrap_or(f32::NEG_INFINITY);

        for slot in &plan.state_slots {
            let updated = outputs.remove(&slot.output_name).ok_or_else(|| {
                DomainError::RuntimeUnavailable(format!(
                    "flow_lm_main missing state output '{}'",
                    slot.output_name
                ))
            })?;
            next_states.push((slot.input_name.clone(), updated));
        }

        (cond_vec, eos_scalar)
    };

    for (name, val) in next_states {
        states.insert(name, val);
    }

    Ok((conditioning, eos_logit))
}

fn run_flow_matching_euler(
    session: &mut Session,
    plan: &FlowLmFlowPlan,
    conditioning: &[f32],
    latent_dim: usize,
    rng: &mut impl Rng,
) -> Result<Vec<f32>, DomainError> {
    let std_dev = FLOW_TEMPERATURE.sqrt();
    let mut x = sample_gaussian_vec(latent_dim, std_dev, rng);
    let dt = 1.0_f32 / FLOW_MATCHING_STEPS as f32;

    let cond_tensor = make_ranked_f32_tensor(conditioning, plan.cond_rank)?;

    for step in 0..FLOW_MATCHING_STEPS {
        let start_t = step as f32 * dt;
        let end_t = (step + 1) as f32 * dt;

        let end_tensor = make_scalar_time_tensor(end_t, plan.end_time_input.1)?;
        let latent_tensor = make_ranked_f32_tensor(&x, plan.latent_rank)?;

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(4);
        inputs.push((
            Cow::Borrowed(&plan.cond_input),
            SessionInputValue::from(&cond_tensor),
        ));
        if let Some((start_name, start_rank)) = &plan.start_time_input {
            let start_tensor = make_scalar_time_tensor(start_t, *start_rank)?;
            inputs.push((
                Cow::Borrowed(start_name),
                SessionInputValue::from(start_tensor),
            ));
        }
        inputs.push((
            Cow::Borrowed(&plan.end_time_input.0),
            SessionInputValue::from(end_tensor),
        ));
        inputs.push((
            Cow::Borrowed(&plan.latent_input),
            SessionInputValue::from(latent_tensor),
        ));

        let outputs = session.run(inputs).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("flow_lm_flow run failed: {err}"))
        })?;
        let out_val = outputs.get(&plan.output_name).ok_or_else(|| {
            DomainError::RuntimeUnavailable(format!(
                "flow_lm_flow missing output '{}'",
                plan.output_name
            ))
        })?;
        let (_, velocity) = out_val.try_extract_tensor::<f32>().map_err(|err| {
            DomainError::Internal(format!("flow_lm_flow velocity extract: {err}"))
        })?;

        if velocity.len() < latent_dim {
            return Err(DomainError::RuntimeUnavailable(format!(
                "flow_lm_flow returned {} values, expected at least {latent_dim}",
                velocity.len()
            )));
        }

        for (xi, &vi) in x.iter_mut().zip(velocity.iter().take(latent_dim)) {
            *xi += vi * dt;
        }
    }

    Ok(x)
}

fn make_ranked_f32_tensor(data: &[f32], rank: usize) -> Result<DynValue, DomainError> {
    let shape: Vec<usize> = match rank {
        1 => vec![data.len()],
        3 => vec![1, 1, data.len()],
        _ => vec![1, data.len()],
    };
    Tensor::from_array((shape, data.to_vec()))
        .map(Tensor::into_dyn)
        .map_err(|err| DomainError::Internal(format!("build flow tensor failed: {err}")))
}

fn make_scalar_time_tensor(value: f32, rank: usize) -> Result<DynValue, DomainError> {
    let shape: Vec<usize> = match rank {
        0 => Vec::new(),
        1 => vec![1],
        3 => vec![1, 1, 1],
        _ => vec![1, 1],
    };
    Tensor::from_array((shape, vec![value]))
        .map(Tensor::into_dyn)
        .map_err(|err| DomainError::Internal(format!("build scalar time tensor failed: {err}")))
}

fn sample_gaussian_vec(len: usize, std_dev: f32, rng: &mut impl Rng) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        // Box-Muller transform for standard normal samples without extra crate dependencies.
        let u1 = rng.random::<f32>().clamp(f32::EPSILON, 1.0);
        let u2 = rng.random::<f32>();
        let radius = (-2.0_f32 * u1.ln()).sqrt() * std_dev;
        let theta = 2.0_f32 * PI * u2;
        out.push(radius * theta.cos());
        if out.len() < len {
            out.push(radius * theta.sin());
        }
    }
    out
}

struct MimiDecoderPlan {
    latent_input_name: String,
    audio_output_name: String,
    channel_first: bool,
    fixed_chunk_frames: Option<usize>,
    state_slots: Vec<StateSlot>,
}

fn inspect_mimi_decoder(
    session: &Session,
    latent_dim: usize,
    manifest: &[StateManifestEntry],
) -> Result<MimiDecoderPlan, DomainError> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.is_empty() || outputs.is_empty() {
        return Err(DomainError::RuntimeUnavailable(
            "mimi_decoder.onnx must declare at least 1 input and 1 output".into(),
        ));
    }

    let latent_outlet = inputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("latent") || n == "x" || n == "z"
        })
        .unwrap_or(&inputs[0]);

    let audio_outlet = outputs
        .iter()
        .find(|o| {
            let n = o.name().to_ascii_lowercase();
            n.contains("audio") || n.contains("wav") || n.contains("pcm")
        })
        .unwrap_or(&outputs[0]);

    let (channel_first, fixed_chunk_frames) = detect_mimi_decoder_layout(latent_outlet, latent_dim);
    let state_slots = build_state_slots(
        inputs,
        outputs,
        &[latent_outlet.name()],
        &[audio_outlet.name()],
        manifest,
    )?;

    Ok(MimiDecoderPlan {
        latent_input_name: latent_outlet.name().to_string(),
        audio_output_name: audio_outlet.name().to_string(),
        channel_first,
        fixed_chunk_frames,
        state_slots,
    })
}

fn build_mimi_chunk_tensor(
    chunk: &[Vec<f32>],
    target_frames: usize,
    latent_dim: usize,
    channel_first: bool,
) -> Result<DynValue, DomainError> {
    if channel_first {
        // [1, latent_dim, T]
        let mut buf = vec![0.0_f32; latent_dim * target_frames];
        for (t, frame) in chunk.iter().enumerate() {
            for (c, &val) in frame.iter().take(latent_dim).enumerate() {
                buf[c * target_frames + t] = val;
            }
        }
        Tensor::from_array((vec![1usize, latent_dim, target_frames], buf))
            .map(Tensor::into_dyn)
            .map_err(|err| DomainError::Internal(format!("mimi_decoder input tensor: {err}")))
    } else {
        // [1, T, latent_dim]
        let mut buf = vec![0.0_f32; target_frames * latent_dim];
        for (t, frame) in chunk.iter().enumerate() {
            let offset = t * latent_dim;
            for (c, &val) in frame.iter().take(latent_dim).enumerate() {
                buf[offset + c] = val;
            }
        }
        Tensor::from_array((vec![1usize, target_frames, latent_dim], buf))
            .map(Tensor::into_dyn)
            .map_err(|err| DomainError::Internal(format!("mimi_decoder input tensor: {err}")))
    }
}

fn run_mimi_decoder(
    session: &mut Session,
    latents: &[Vec<f32>],
    latent_dim: usize,
    mimi_state_manifest: &[StateManifestEntry],
) -> Result<Vec<f32>, DomainError> {
    let plan = inspect_mimi_decoder(session, latent_dim, mimi_state_manifest)?;
    let mut states = allocate_initial_states(session, &plan.state_slots, mimi_state_manifest)?;

    let chunk_frames = if let Some(fixed) = plan.fixed_chunk_frames {
        fixed.max(1)
    } else if plan.state_slots.is_empty() {
        latents.len().max(1)
    } else {
        MIMI_DECODE_CHUNK_FRAMES
    };
    let mut pcm = Vec::with_capacity(latents.len().saturating_mul(1_920));

    for chunk in latents.chunks(chunk_frames) {
        let actual_frames = chunk.len();
        let target_frames = plan.fixed_chunk_frames.unwrap_or(actual_frames);
        let latent_tensor =
            build_mimi_chunk_tensor(chunk, target_frames, latent_dim, plan.channel_first)?;

        let mut next_states: Vec<(String, DynValue)> = Vec::with_capacity(plan.state_slots.len());
        let chunk_audio: Vec<f32> = {
            let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(1 + plan.state_slots.len());
            inputs.push((
                Cow::Borrowed(&plan.latent_input_name),
                SessionInputValue::from(latent_tensor),
            ));
            for slot in &plan.state_slots {
                let val = states.get(&slot.input_name).ok_or_else(|| {
                    DomainError::Internal(format!(
                        "missing mimi_decoder state '{}'",
                        slot.input_name
                    ))
                })?;
                inputs.push((
                    Cow::Borrowed(&slot.input_name),
                    SessionInputValue::from(val),
                ));
            }

            let mut outputs = session.run(inputs).map_err(|err| {
                DomainError::RuntimeUnavailable(format!("mimi_decoder run failed: {err}"))
            })?;

            let audio_val = outputs.get(&plan.audio_output_name).ok_or_else(|| {
                DomainError::RuntimeUnavailable(format!(
                    "mimi_decoder missing output '{}'",
                    plan.audio_output_name
                ))
            })?;
            let (_, samples) = audio_val.try_extract_tensor::<f32>().map_err(|err| {
                DomainError::Internal(format!("mimi_decoder audio extract: {err}"))
            })?;

            let keep_len = if actual_frames < target_frames {
                (samples.len() * actual_frames) / target_frames
            } else {
                samples.len()
            };
            let collected = samples[..keep_len]
                .iter()
                .map(|&s| {
                    if s.is_finite() {
                        s.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();

            for slot in &plan.state_slots {
                let updated = outputs.remove(&slot.output_name).ok_or_else(|| {
                    DomainError::RuntimeUnavailable(format!(
                        "mimi_decoder missing state output '{}'",
                        slot.output_name
                    ))
                })?;
                next_states.push((slot.input_name.clone(), updated));
            }

            collected
        };

        for (name, val) in next_states {
            states.insert(name, val);
        }
        pcm.extend_from_slice(&chunk_audio);
    }

    // Apply 5 ms half-cosine fade-in and fade-out (120 samples at 24 kHz) to eliminate boundary clicks.
    let fade = (pcm.len() / 2).min(120);
    if fade > 0 {
        for (i, sample) in pcm[..fade].iter_mut().enumerate() {
            let ramp = 0.5 * (1.0 - (PI * i as f32 / fade as f32).cos());
            *sample *= ramp;
        }
        let tail_start = pcm.len() - fade;
        for (i, sample) in pcm[tail_start..].iter_mut().enumerate() {
            let ramp = f32::midpoint(1.0, (PI * (i + 1) as f32 / fade as f32).cos());
            *sample *= ramp;
        }
    }

    Ok(pcm)
}

/// Inspects `mimi_decoder` input 0 shape to distinguish `[1, 32, T]` from `[1, T, 32]`.
fn detect_mimi_decoder_layout(outlet: &Outlet, latent_dim: usize) -> (bool, Option<usize>) {
    let Some(shape) = outlet.dtype().tensor_shape() else {
        return (true, None);
    };
    if shape.len() != 3 {
        return (true, None);
    }
    let dim1 = shape[1];
    let dim2 = shape[2];
    let expected = latent_dim as i64;

    if dim1 == expected && dim2 != expected {
        let fixed_t = usize::try_from(dim2).ok().filter(|&v| v > 0);
        (true, fixed_t)
    } else if dim2 == expected && dim1 != expected {
        let fixed_t = usize::try_from(dim1).ok().filter(|&v| v > 0);
        (false, fixed_t)
    } else {
        (true, None)
    }
}

/// Pitch-preserving Hann-windowed overlap-add time-scale modification for `speed != 1.0`.
fn time_scale_wsola(samples: &[f32], speed: f32) -> Vec<f32> {
    let win_len = 480usize; // 20 ms at 24 kHz
    if samples.len() <= win_len {
        return samples.to_vec();
    }

    let synthesis_hop = win_len / 2;
    let analysis_hop = ((synthesis_hop as f32) * speed).round().max(1.0) as usize;
    let max_search = 64usize;

    let window: Vec<f32> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / win_len as f32).cos()))
        .collect();

    let expected_len = ((samples.len() as f32) / speed).ceil() as usize + win_len;
    let mut output = vec![0.0_f32; expected_len];
    let mut norm = vec![0.0_f32; expected_len];

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;

    while in_pos + win_len <= samples.len() && out_pos + win_len <= output.len() {
        let best_in = if out_pos == 0 {
            in_pos
        } else {
            let search_start = in_pos.saturating_sub(max_search);
            let search_end = (in_pos + max_search).min(samples.len() - win_len);
            let mut best_offset = in_pos;
            let mut best_corr = f32::NEG_INFINITY;
            for cand in search_start..=search_end {
                let mut corr = 0.0_f32;
                for j in (0..synthesis_hop).step_by(2) {
                    corr += output[out_pos + j] * samples[cand + j];
                }
                if corr > best_corr {
                    best_corr = corr;
                    best_offset = cand;
                }
            }
            best_offset
        };

        for j in 0..win_len {
            let w = window[j];
            output[out_pos + j] += samples[best_in + j] * w;
            norm[out_pos + j] += w;
        }

        in_pos = in_pos.saturating_add(analysis_hop);
        out_pos = out_pos.saturating_add(synthesis_hop);
    }

    let final_len = out_pos.min(output.len());
    output.truncate(final_len);
    for (s, n) in output.iter_mut().zip(norm.iter().take(final_len)) {
        if *n > 1e-4 {
            *s = (*s / *n).clamp(-1.0, 1.0);
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::audio::encode_wav_pcm16;
    use crate::domain::voice::{FxConfig, ProsodyConfig};

    fn make_sine_wav_bytes(duration_secs: f32, sample_rate: u32) -> Vec<u8> {
        let num_samples = (duration_secs * sample_rate as f32).round() as usize;
        let samples: Vec<f32> = (0..num_samples)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / sample_rate as f32).sin() * 0.4)
            .collect();
        encode_wav_pcm16(&samples, sample_rate).unwrap()
    }

    fn make_sine_wav_b64(duration_secs: f32, sample_rate: u32) -> String {
        BASE64_STANDARD.encode(make_sine_wav_bytes(duration_secs, sample_rate))
    }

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

    #[test]
    fn base64_reference_wav_validation_and_resampling() {
        // Valid 1.5s clip at 16 kHz resamples cleanly to 24 kHz mono (~36_000 samples).
        let valid_b64 = make_sine_wav_b64(1.5, 16_000);
        let (hash_a, pcm_a) = decode_and_validate_reference_b64(&valid_b64).unwrap();
        let (hash_b, _) = decode_and_validate_reference_b64(&valid_b64).unwrap();
        assert_eq!(hash_a, hash_b);
        assert!((pcm_a.len() as i32 - 36_000).abs() <= 32);

        // Invalid base64 fails with Validation.
        assert!(matches!(
            decode_and_validate_reference_b64("%%%not-base64%%%"),
            Err(DomainError::Validation(_))
        ));

        // Too short (< 1.0s) fails with Validation.
        let short_b64 = make_sine_wav_b64(0.4, 24_000);
        assert!(matches!(
            decode_and_validate_reference_b64(&short_b64),
            Err(DomainError::Validation(_))
        ));

        // Too long (> 30.0s) fails with Validation.
        let long_b64 = make_sine_wav_b64(31.0, 8_000);
        assert!(matches!(
            decode_and_validate_reference_b64(&long_b64),
            Err(DomainError::Validation(_))
        ));

        // Oversized (> 5 MiB) fails with Validation.
        let huge = vec![0_u8; MAX_REFERENCE_AUDIO_BYTES + 16];
        let huge_b64 = BASE64_STANDARD.encode(huge);
        assert!(matches!(
            decode_and_validate_reference_b64(&huge_b64),
            Err(DomainError::Validation(_))
        ));
    }

    #[test]
    fn speaker_embedding_cache_lru_and_unload_eviction() {
        let tmp = tempfile::tempdir().unwrap();
        let runtime = OrtRuntime::new(1, None);
        let engine = PocketTtsEngine::with_cache_capacity(tmp.path().to_path_buf(), runtime, 2);

        let key1: [u8; 32] = Sha256::digest(b"speaker-one").into();
        let key2: [u8; 32] = Sha256::digest(b"speaker-two").into();
        let key3: [u8; 32] = Sha256::digest(b"speaker-three").into();

        {
            let mut cache = engine.speaker_cache.lock().unwrap();
            cache.insert(key1, Array3::from_elem((1, 4, 8), 1.0));
            cache.insert(key2, Array3::from_elem((1, 4, 8), 2.0));
            // Touch key1 so key2 becomes LRU.
            let hit1 = cache.get(&key1).unwrap();
            assert!((hit1[[0, 0, 0]] - 1.0).abs() < f32::EPSILON);

            // Inserting key3 evicts key2 while preserving key1.
            cache.insert(key3, Array3::from_elem((1, 4, 8), 3.0));
            assert_eq!(cache.len(), 2);
            assert!(cache.get(&key2).is_none());
            assert!(cache.get(&key1).is_some());
            assert!(cache.get(&key3).is_some());
        }

        assert_eq!(engine.cached_speaker_count(), 2);
        engine.unload();
        assert_eq!(engine.cached_speaker_count(), 0);
        assert!(!engine.is_loaded());
    }

    #[tokio::test]
    async fn missing_model_and_stateless_voice_checks() {
        let tmp = tempfile::tempdir().unwrap();
        let runtime = OrtRuntime::new(1, None);
        let engine = PocketTtsEngine::new(tmp.path().to_path_buf(), runtime);

        // Built-in base voice metadata includes "default_pt" (pt-BR).
        let voices = engine.list_base_voices();
        assert!(
            voices
                .iter()
                .any(|v| v.id == "default_pt" && v.language == "pt-BR")
        );

        // Valid inline reference audio proceeds to model load and reports ModelNotInstalled
        // without creating any files inside model_dir.
        let valid_b64 = make_sine_wav_b64(1.2, 24_000);
        let spec = VoiceSpec {
            engine: TtsEngineKind::PocketTts,
            voice: None,
            blend: None,
            reference_audio_b64: Some(valid_b64),
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        let err = engine
            .synthesize(&spec, "Hello world", None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, DomainError::ModelNotInstalled(_)));
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);

        // Path traversal attempt in voice name is rejected with Validation.
        let traversal = VoiceSpec {
            engine: TtsEngineKind::PocketTts,
            voice: Some("../etc/passwd".into()),
            blend: None,
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        let err = engine
            .synthesize(&traversal, "Hello world", None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn wsola_time_scaling_adjusts_duration_proportionally() {
        let samples: Vec<f32> = (0..12_000)
            .map(|i| (2.0 * PI * 300.0 * i as f32 / TTS_SAMPLE_RATE as f32).sin() * 0.5)
            .collect();
        let faster = time_scale_wsola(&samples, 1.5);
        let slower = time_scale_wsola(&samples, 0.75);
        assert!(faster.len() < samples.len());
        assert!(slower.len() > samples.len());
        assert!(faster.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(slower.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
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
    fn resolve_default_pt_wav_in_model_dir_read_only() {
        let tmp = tempfile::tempdir().unwrap();
        let wav_bytes = make_sine_wav_bytes(1.5, 16_000);
        let expected_sha: [u8; 32] = Sha256::digest(&wav_bytes).into();
        std::fs::write(tmp.path().join("default_pt.wav"), &wav_bytes).unwrap();
        std::fs::write(tmp.path().join("narrator_pt.wav"), &wav_bytes).unwrap();

        let runtime = OrtRuntime::new(1, None);
        let engine = PocketTtsEngine::new(tmp.path().to_path_buf(), runtime);
        let voices = engine.list_base_voices();
        assert!(
            voices
                .iter()
                .any(|v| v.id == "default_pt" && v.language == "pt-BR")
        );
        assert!(
            voices
                .iter()
                .any(|v| v.id == "narrator_pt" && v.language == "pt-BR")
        );
        assert_eq!(
            voices.iter().filter(|v| v.id == "default_pt").count(),
            1,
            "default_pt should not be duplicated"
        );

        let spec = VoiceSpec {
            engine: TtsEngineKind::PocketTts,
            voice: Some("default_pt".into()),
            blend: None,
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        let prepared = prepare_voice_input(&spec).unwrap();
        let resolved = resolve_voice_source(tmp.path(), prepared).unwrap();
        match resolved {
            ResolvedVoiceSource::AudioPcm24k { sha256, samples } => {
                assert_eq!(sha256, expected_sha);
                assert!((samples.len() as i32 - 36_000).abs() <= 32);
            }
            ResolvedVoiceSource::PrecomputedLatents { .. } => {
                panic!("expected AudioPcm24k for default_pt.wav");
            }
        }

        // Resolving a built-in voice never writes cache or sidecar files to model_dir.
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 2);

        // Missing voice ID fails with NotFound.
        let missing = prepare_voice_input(&VoiceSpec {
            engine: TtsEngineKind::PocketTts,
            voice: Some("unknown_voice".into()),
            blend: None,
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        })
        .unwrap();
        assert!(matches!(
            resolve_voice_source(tmp.path(), missing),
            Err(DomainError::NotFound(_))
        ));
    }

    #[test]
    fn tensor_from_manifest_entry_initializes_manifest_dtypes_and_fills() {
        let nan_entry = StateManifestEntry {
            input_name: "state_0".into(),
            output_name: "out_state_0".into(),
            dtype: "float32".into(),
            shape: vec![2, 1, 4],
            fill: "nan".into(),
        };
        match build_manifest_tensor_data(&nan_entry).unwrap() {
            ManifestTensorData::Float32(shape, data) => {
                assert_eq!(shape, vec![2, 1, 4]);
                assert_eq!(data.len(), 8);
                assert!(data.iter().all(|v| v.is_nan()));
            }
            other => panic!("expected Float32 NaN tensor, got {other:?}"),
        }

        let bool_ones_entry = StateManifestEntry {
            input_name: "state_0".into(),
            output_name: "out_state_0".into(),
            dtype: "bool".into(),
            shape: vec![1],
            fill: "ones".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&bool_ones_entry).unwrap(),
            ManifestTensorData::Bool(vec![1], vec![true])
        );

        let empty_entry = StateManifestEntry {
            input_name: "state_1".into(),
            output_name: "out_state_1".into(),
            dtype: "float32".into(),
            shape: vec![0],
            fill: "empty".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&empty_entry).unwrap(),
            ManifestTensorData::Float32(vec![0], Vec::new())
        );

        let empty_3d_entry = StateManifestEntry {
            input_name: "state_8".into(),
            output_name: "out_state_8".into(),
            dtype: "float32".into(),
            shape: vec![1, 128, 0],
            fill: "empty".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&empty_3d_entry).unwrap(),
            ManifestTensorData::Float32(vec![1, 128, 0], Vec::new())
        );

        let i64_zeros_entry = StateManifestEntry {
            input_name: "state_2".into(),
            output_name: "out_state_2".into(),
            dtype: "int64".into(),
            shape: vec![1],
            fill: "zeros".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&i64_zeros_entry).unwrap(),
            ManifestTensorData::Int64(vec![1], vec![0_i64])
        );

        // When ONNX Runtime dynamic library is present, also verify end-to-end ORT DynValue creation.
        if OrtRuntime::new(1, None).environment().is_ok() {
            let nan_tensor = tensor_from_manifest_entry(&nan_entry).unwrap();
            let (nan_shape, nan_data) = nan_tensor.try_extract_tensor::<f32>().unwrap();
            assert_eq!(&**nan_shape, &[2, 1, 4]);
            assert_eq!(nan_data.len(), 8);
            assert!(nan_data.iter().all(|v| v.is_nan()));

            let bool_tensor = tensor_from_manifest_entry(&bool_ones_entry).unwrap();
            let (bool_shape, bool_data) = bool_tensor.try_extract_tensor::<bool>().unwrap();
            assert_eq!(&**bool_shape, &[1]);
            assert_eq!(bool_data, &[true]);

            let empty_tensor = tensor_from_manifest_entry(&empty_entry).unwrap();
            let (empty_shape, empty_data) = empty_tensor.try_extract_tensor::<f32>().unwrap();
            assert_eq!(&**empty_shape, &[0]);
            assert_eq!(empty_data, &[0.0_f32; 0]);

            let empty_3d_tensor = tensor_from_manifest_entry(&empty_3d_entry).unwrap();
            let (empty_3d_shape, empty_3d_data) =
                empty_3d_tensor.try_extract_tensor::<f32>().unwrap();
            assert_eq!(&**empty_3d_shape, &[1, 128, 0]);
            assert_eq!(empty_3d_data, &[0.0_f32; 0]);

            let i64_tensor = tensor_from_manifest_entry(&i64_zeros_entry).unwrap();
            let (i64_shape, i64_data) = i64_tensor.try_extract_tensor::<i64>().unwrap();
            assert_eq!(&**i64_shape, &[1]);
            assert_eq!(i64_data, &[0_i64]);
        }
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
