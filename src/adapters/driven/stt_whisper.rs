use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use ndarray::Array3;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Outlet, Tensor, TensorRef};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use serde::Deserialize;

use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::application::ports::{SttEngine, TranscriptResult, TranscriptSegment};
use crate::domain::error::DomainError;

pub const WHISPER_MODEL_ID: &str = "whisper-small-int8";

const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 400;
const N_FREQS: usize = N_FFT / 2 + 1;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 80;
const N_FRAMES: usize = 3_000;
const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
const MAX_STT_AUDIO_SECS: usize = 600;
const MAX_STT_AUDIO_SAMPLES: usize = MAX_STT_AUDIO_SECS * SAMPLE_RATE;
const SILENCE_PEAK_THRESHOLD: f32 = 1e-4;
const MAX_TOKENS_PER_WINDOW: usize = 224;
const MAX_CONSECUTIVE_TOKEN_REPEATS: usize = 8;

const F_MIN_HZ: f64 = 0.0;
const F_MAX_HZ: f64 = 8_000.0;

const DEFAULT_EOT_ID: i64 = 50_257;
const DEFAULT_SOT_ID: i64 = 50_258;
const DEFAULT_TRANSCRIBE_ID: i64 = 50_359;
const DEFAULT_NO_TIMESTAMPS_ID: i64 = 50_363;
const DEFAULT_TIMESTAMP_BEGIN_ID: i64 = 50_364;

const DEFAULT_DECODER_LAYERS: usize = 12;
const DEFAULT_DECODER_ATTENTION_HEADS: usize = 12;
const DEFAULT_D_MODEL: usize = 768;
const DEFAULT_MAX_TARGET_POSITIONS: usize = 448;

const ENCODER_FILENAME: &str = "encoder_model_int8.onnx";
const DECODER_FILENAME: &str = "decoder_model_merged_int8.onnx";
const TOKENIZER_FILENAME: &str = "tokenizer.json";
const CONFIG_FILENAME: &str = "config.json";

struct MelBin {
    start_bin: usize,
    weights: Vec<f32>,
}

struct WhisperMelCache {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; N_FFT],
    mel_bins: Vec<MelBin>,
}

static WHISPER_MEL_CACHE: OnceLock<WhisperMelCache> = OnceLock::new();

fn whisper_mel_cache() -> &'static WhisperMelCache {
    WHISPER_MEL_CACHE.get_or_init(|| {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let window = build_periodic_hann_window();
        let mel_bins = build_slaney_mel_filterbank_80();
        WhisperMelCache {
            fft,
            window,
            mel_bins,
        }
    })
}

fn build_periodic_hann_window() -> [f32; N_FFT] {
    let mut window = [0.0_f32; N_FFT];
    for (i, slot) in window.iter_mut().enumerate() {
        let phase = 2.0 * std::f64::consts::PI * (i as f64) / (N_FFT as f64);
        *slot = (0.5 * (1.0 - phase.cos())) as f32;
    }
    window
}

fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if freq_hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq_hz / MIN_LOG_HZ).ln() / logstep
    } else {
        freq_hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * logstep).exp()
    } else {
        F_SP * mel
    }
}

fn build_slaney_mel_filterbank_80() -> Vec<MelBin> {
    let mel_min = hz_to_mel_slaney(F_MIN_HZ);
    let mel_max = hz_to_mel_slaney(F_MAX_HZ);
    let n_points = N_MELS + 2;

    let mel_freqs: Vec<f64> = (0..n_points)
        .map(|i| {
            let frac = (i as f64) / ((n_points - 1) as f64);
            mel_to_hz_slaney(mel_min + (mel_max - mel_min) * frac)
        })
        .collect();

    let fft_freqs: Vec<f64> = (0..N_FREQS)
        .map(|k| (k as f64) * (SAMPLE_RATE as f64) / (N_FFT as f64))
        .collect();

    let mut bins = Vec::with_capacity(N_MELS);
    for m in 0..N_MELS {
        let f_left = mel_freqs[m];
        let f_center = mel_freqs[m + 1];
        let f_right = mel_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        let lower_span = f_center - f_left;
        let upper_span = f_right - f_center;

        let mut start_bin = None;
        let mut weights = Vec::new();
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / lower_span;
            let upper = (f_right - freq) / upper_span;
            let w = lower.min(upper).max(0.0) * enorm;
            if w > 0.0 {
                if start_bin.is_none() {
                    start_bin = Some(k);
                }
                weights.push(w as f32);
            } else if start_bin.is_some() {
                break;
            }
        }
        bins.push(MelBin {
            start_bin: start_bin.unwrap_or(0),
            weights,
        });
    }
    bins
}

/// Extracts an `OpenAI` `Whisper`-compatible 80-bin Slaney log-mel spectrogram from 16 kHz mono PCM.
///
/// Pads or truncates the input window to 30.0 s (`480_000` samples), sanitizes non-finite PCM to
/// `0.0`, applies center reflect padding (`N_FFT / 2 = 200`), computes a 400-point STFT with a
/// periodic Hann window and 160-sample hop, projects power magnitudes onto the Slaney-normalized
/// 80-bin mel filterbank (`0..=8000 Hz`), applies `log10`, clamps dynamic range to 8.0 below the
/// peak, and normalizes with `(log_spec + 4.0) / 4.0`. Output shape is `[1, 80, 3000]`.
pub fn extract_whisper_mel_80(pcm_16k: &[f32]) -> Array3<f32> {
    let cache = whisper_mel_cache();
    let pad = N_FFT / 2;
    let mut padded = vec![0.0_f32; CHUNK_SAMPLES + 2 * pad];

    let copy_len = pcm_16k.len().min(CHUNK_SAMPLES);
    for (dst, &sample) in padded[pad..pad + copy_len]
        .iter_mut()
        .zip(&pcm_16k[..copy_len])
    {
        *dst = if sample.is_finite() { sample } else { 0.0 };
    }

    // Center reflect padding matching `torch.stft(..., center=True, pad_mode="reflect")`.
    for i in 0..pad {
        padded[i] = padded[pad + (pad - i)];
    }
    let right_start = pad + CHUNK_SAMPLES;
    for i in 0..pad {
        padded[right_start + i] = padded[right_start - 2 - i];
    }

    let mut features = Array3::<f32>::zeros((1, N_MELS, N_FRAMES));
    let mut fft_buf = [Complex32::new(0.0, 0.0); N_FFT];
    let mut scratch = vec![Complex32::new(0.0, 0.0); cache.fft.get_inplace_scratch_len()];
    let mut power = [0.0_f32; N_FREQS];
    let mut max_log_spec = f32::NEG_INFINITY;

    for t in 0..N_FRAMES {
        let start = t * HOP_LENGTH;
        let frame = &padded[start..start + N_FFT];
        for ((dst, &sample), &win) in fft_buf.iter_mut().zip(frame).zip(&cache.window) {
            *dst = Complex32::new(sample * win, 0.0);
        }

        cache.fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (dst, &bin) in power.iter_mut().zip(&fft_buf[..N_FREQS]) {
            *dst = bin.norm_sqr();
        }

        for (m, bin) in cache.mel_bins.iter().enumerate() {
            let mut energy = 0.0_f32;
            for (offset, &weight) in bin.weights.iter().enumerate() {
                energy += power[bin.start_bin + offset] * weight;
            }
            let log_spec = energy.max(1e-10_f32).log10();
            if log_spec > max_log_spec {
                max_log_spec = log_spec;
            }
            features[[0, m, t]] = log_spec;
        }
    }

    let min_log_spec = max_log_spec - 8.0_f32;
    for val in &mut features {
        let clamped = val.max(min_log_spec);
        *val = (clamped + 4.0_f32) / 4.0_f32;
    }

    features
}

/// Builds the exact `GPT-2` byte-level BPE `bytes_to_unicode` table and its inverse.
fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut direct_bytes = [false; 256];
    let mut unicode_to_byte = HashMap::with_capacity(256);

    for b in (b'!'..=b'~')
        .chain(0xA1_u8..=0xAC_u8)
        .chain(0xAE_u8..=0xFF_u8)
    {
        direct_bytes[usize::from(b)] = true;
        unicode_to_byte.insert(char::from(b), b);
    }

    let mut next_offset = 0_u32;
    for (byte_idx, &is_direct) in direct_bytes.iter().enumerate() {
        if !is_direct {
            if let Some(ch) = char::from_u32(256 + next_offset) {
                unicode_to_byte.insert(ch, byte_idx as u8);
            }
            next_offset += 1;
        }
    }

    unicode_to_byte
}

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    model: TokenizerModelJson,
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
}

#[derive(Debug, Deserialize)]
struct TokenizerModelJson {
    vocab: HashMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenJson {
    id: usize,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Clone)]
struct WhisperTokenizer {
    id_to_token: Vec<Option<String>>,
    special_token_ids: HashSet<usize>,
    language_tokens: HashMap<String, i64>,
    sorted_language_tokens: Vec<(String, i64)>,
    unicode_to_byte: HashMap<char, u8>,
    sot_id: i64,
    eot_id: i64,
    transcribe_id: i64,
    no_timestamps_id: i64,
    timestamp_begin_id: i64,
}

impl WhisperTokenizer {
    fn from_file(path: &Path) -> Result<Self, DomainError> {
        if !path.is_file() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Whisper tokenizer file: {}",
                path.display()
            )));
        }
        let raw = fs::read_to_string(path).map_err(|err| {
            DomainError::RuntimeUnavailable(format!(
                "failed to read Whisper tokenizer {}: {err}",
                path.display()
            ))
        })?;
        Self::parse(&raw)
    }

    fn parse(raw: &str) -> Result<Self, DomainError> {
        let parsed: TokenizerJson = serde_json::from_str(raw).map_err(|err| {
            DomainError::Integrity(format!("invalid Whisper tokenizer.json: {err}"))
        })?;

        let max_vocab_id = parsed.model.vocab.values().copied().max().unwrap_or(0);
        let max_added_id = parsed.added_tokens.iter().map(|t| t.id).max().unwrap_or(0);
        let table_len = max_vocab_id.max(max_added_id) + 1;

        let mut id_to_token = vec![None; table_len];
        for (token, id) in parsed.model.vocab {
            id_to_token[id] = Some(token);
        }

        let mut special_token_ids = HashSet::new();
        let mut language_tokens = HashMap::new();
        let mut sot_id = DEFAULT_SOT_ID;
        let mut eot_id = DEFAULT_EOT_ID;
        let mut transcribe_id = DEFAULT_TRANSCRIBE_ID;
        let mut no_timestamps_id = DEFAULT_NO_TIMESTAMPS_ID;
        let mut timestamp_begin_id = DEFAULT_TIMESTAMP_BEGIN_ID;

        for added in parsed.added_tokens {
            let is_angle_special = added.content.starts_with("<|") && added.content.ends_with("|>");
            if added.special || is_angle_special {
                special_token_ids.insert(added.id);
            }
            match added.content.as_str() {
                "<|startoftranscript|>" => sot_id = added.id as i64,
                "<|endoftext|>" => eot_id = added.id as i64,
                "<|transcribe|>" => transcribe_id = added.id as i64,
                "<|notimestamps|>" => no_timestamps_id = added.id as i64,
                "<|0.00|>" => timestamp_begin_id = added.id as i64,
                content if is_angle_special => {
                    let inner = &content[2..content.len() - 2];
                    if (2..=3).contains(&inner.len())
                        && inner.bytes().all(|b| b.is_ascii_lowercase())
                    {
                        language_tokens.insert(inner.to_string(), added.id as i64);
                    }
                }
                _ => {}
            }
            id_to_token[added.id] = Some(added.content);
        }

        let mut sorted_language_tokens: Vec<(String, i64)> = language_tokens
            .iter()
            .map(|(code, &id)| (code.clone(), id))
            .collect();
        sorted_language_tokens.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        Ok(Self {
            id_to_token,
            special_token_ids,
            language_tokens,
            sorted_language_tokens,
            unicode_to_byte: build_gpt2_unicode_to_byte(),
            sot_id,
            eot_id,
            transcribe_id,
            no_timestamps_id,
            timestamp_begin_id,
        })
    }

    fn decode_tokens(&self, token_ids: &[i64]) -> String {
        let mut bytes = Vec::new();
        let mut utf8_buf = [0_u8; 4];

        for &token_id in token_ids {
            if token_id < 0 || token_id >= self.eot_id {
                continue;
            }
            let idx = token_id as usize;
            if self.special_token_ids.contains(&idx) {
                continue;
            }
            let Some(token) = self.id_to_token.get(idx).and_then(Option::as_deref) else {
                continue;
            };
            for ch in token.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                }
            }
        }

        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

#[derive(Debug, Deserialize)]
struct WhisperConfigJson {
    #[serde(default)]
    decoder_layers: Option<usize>,
    #[serde(default)]
    decoder_attention_heads: Option<usize>,
    #[serde(default)]
    d_model: Option<usize>,
    #[serde(default)]
    max_target_positions: Option<usize>,
    #[serde(default)]
    suppress_tokens: Option<Vec<i64>>,
    #[serde(default)]
    begin_suppress_tokens: Option<Vec<i64>>,
    #[serde(default)]
    eos_token_id: Option<i64>,
}

#[derive(Debug, Clone)]
struct WhisperConfig {
    decoder_layers: usize,
    decoder_attention_heads: usize,
    d_model: usize,
    head_dim: usize,
    max_target_positions: usize,
    eot_id: i64,
    suppress_mask: Vec<bool>,
    begin_suppress_mask: Vec<bool>,
}

impl WhisperConfig {
    fn from_file(path: &Path, fallback_eot_id: i64) -> Result<Self, DomainError> {
        if !path.is_file() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Whisper config file: {}",
                path.display()
            )));
        }
        let raw = fs::read_to_string(path).map_err(|err| {
            DomainError::RuntimeUnavailable(format!(
                "failed to read Whisper config {}: {err}",
                path.display()
            ))
        })?;
        Self::parse(&raw, fallback_eot_id)
    }

    fn parse(raw: &str, fallback_eot_id: i64) -> Result<Self, DomainError> {
        let parsed: WhisperConfigJson = serde_json::from_str(raw)
            .map_err(|err| DomainError::Integrity(format!("invalid Whisper config.json: {err}")))?;

        let decoder_layers = parsed.decoder_layers.unwrap_or(DEFAULT_DECODER_LAYERS);
        let decoder_attention_heads = parsed
            .decoder_attention_heads
            .unwrap_or(DEFAULT_DECODER_ATTENTION_HEADS);
        let d_model = parsed.d_model.unwrap_or(DEFAULT_D_MODEL);
        let max_target_positions = parsed
            .max_target_positions
            .unwrap_or(DEFAULT_MAX_TARGET_POSITIONS);

        if decoder_layers == 0
            || decoder_attention_heads == 0
            || d_model == 0
            || !d_model.is_multiple_of(decoder_attention_heads)
            || max_target_positions <= 4
        {
            return Err(DomainError::Integrity(format!(
                "invalid Whisper config dimensions: layers={decoder_layers}, heads={decoder_attention_heads}, d_model={d_model}, max_target_positions={max_target_positions}"
            )));
        }

        let head_dim = d_model / decoder_attention_heads;
        let eot_id = parsed.eos_token_id.unwrap_or(fallback_eot_id);
        let suppress_mask = build_token_mask(&parsed.suppress_tokens.unwrap_or_default());
        let begin_suppress_mask =
            build_token_mask(&parsed.begin_suppress_tokens.unwrap_or_default());

        Ok(Self {
            decoder_layers,
            decoder_attention_heads,
            d_model,
            head_dim,
            max_target_positions,
            eot_id,
            suppress_mask,
            begin_suppress_mask,
        })
    }
}

fn build_token_mask(token_ids: &[i64]) -> Vec<bool> {
    let Some(max_id) = token_ids
        .iter()
        .copied()
        .filter(|&id| id >= 0)
        .map(|id| id as usize)
        .max()
    else {
        return Vec::new();
    };
    let mut mask = vec![false; max_id + 1];
    for &id in token_ids {
        if id >= 0 {
            mask[id as usize] = true;
        }
    }
    mask
}

struct KvLayerNames {
    past_decoder_key: String,
    past_decoder_value: String,
    past_encoder_key: String,
    past_encoder_value: String,
    present_decoder_key: String,
    present_decoder_value: String,
    present_encoder_key: String,
    present_encoder_value: String,
}

impl KvLayerNames {
    fn for_layers(num_layers: usize) -> Vec<Self> {
        (0..num_layers)
            .map(|layer| Self {
                past_decoder_key: format!("past_key_values.{layer}.decoder.key"),
                past_decoder_value: format!("past_key_values.{layer}.decoder.value"),
                past_encoder_key: format!("past_key_values.{layer}.encoder.key"),
                past_encoder_value: format!("past_key_values.{layer}.encoder.value"),
                present_decoder_key: format!("present.{layer}.decoder.key"),
                present_decoder_value: format!("present.{layer}.decoder.value"),
                present_encoder_key: format!("present.{layer}.encoder.key"),
                present_encoder_value: format!("present.{layer}.encoder.value"),
            })
            .collect()
    }
}

struct WhisperSessions {
    encoder: Session,
    decoder: Session,
    tokenizer: WhisperTokenizer,
    config: WhisperConfig,
    kv_names: Vec<KvLayerNames>,
}

pub struct WhisperSttEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    sessions: Arc<Mutex<Option<WhisperSessions>>>,
    loaded: Arc<AtomicBool>,
}

impl WhisperSttEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            sessions: Arc::new(Mutex::new(None)),
            loaded: Arc::new(AtomicBool::new(false)),
        }
    }

    fn load_sessions(
        model_dir: &Path,
        runtime: &OrtRuntime,
    ) -> Result<WhisperSessions, DomainError> {
        let tokenizer = WhisperTokenizer::from_file(&model_dir.join(TOKENIZER_FILENAME))?;
        let config = WhisperConfig::from_file(&model_dir.join(CONFIG_FILENAME), tokenizer.eot_id)?;
        let encoder = runtime.load_session(&model_dir.join(ENCODER_FILENAME))?;
        let decoder = runtime.load_session(&model_dir.join(DECODER_FILENAME))?;
        let kv_names = KvLayerNames::for_layers(config.decoder_layers);

        validate_sessions(&encoder, &decoder, &kv_names)?;

        Ok(WhisperSessions {
            encoder,
            decoder,
            tokenizer,
            config,
            kv_names,
        })
    }
}

#[async_trait]
impl SttEngine for WhisperSttEngine {
    fn model_id(&self) -> &'static str {
        WHISPER_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.sessions.lock() {
            *guard = None;
            self.loaded.store(false, Ordering::Release);
        }
    }

    async fn transcribe(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
    ) -> Result<TranscriptResult, DomainError> {
        if pcm_16k.len() > MAX_STT_AUDIO_SAMPLES {
            return Err(DomainError::Validation(format!(
                "audio exceeds maximum supported duration of {MAX_STT_AUDIO_SECS}s"
            )));
        }

        let sessions = Arc::clone(&self.sessions);
        let loaded_flag = Arc::clone(&self.loaded);
        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();
        let pcm = pcm_16k.to_vec();
        let requested_language = language
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        tokio::task::spawn_blocking(move || {
            let mut guard = sessions
                .lock()
                .map_err(|_| DomainError::Internal("whisper session lock poisoned".into()))?;
            if guard.is_none() {
                let loaded = Self::load_sessions(&model_dir, &runtime)?;
                *guard = Some(loaded);
                loaded_flag.store(true, Ordering::Release);
            }
            let loaded = guard
                .as_mut()
                .ok_or_else(|| DomainError::Internal("whisper sessions missing".into()))?;
            run_whisper_inference(loaded, &pcm, requested_language.as_deref())
        })
        .await
        .map_err(|err| DomainError::Internal(format!("whisper worker join error: {err}")))?
    }
}

fn validate_sessions(
    encoder: &Session,
    decoder: &Session,
    kv_names: &[KvLayerNames],
) -> Result<(), DomainError> {
    if !encoder
        .inputs()
        .iter()
        .any(|o| o.name() == "input_features")
        || !encoder
            .outputs()
            .iter()
            .any(|o| o.name() == "last_hidden_state")
    {
        return Err(DomainError::RuntimeUnavailable(
            "invalid Whisper encoder_model_int8.onnx IO signature".into(),
        ));
    }

    let dec_inputs: HashSet<&str> = decoder.inputs().iter().map(Outlet::name).collect();
    let dec_outputs: HashSet<&str> = decoder.outputs().iter().map(Outlet::name).collect();
    for required_in in ["input_ids", "encoder_hidden_states", "use_cache_branch"] {
        if !dec_inputs.contains(required_in) {
            return Err(DomainError::RuntimeUnavailable(format!(
                "Whisper decoder missing required input '{required_in}'"
            )));
        }
    }
    if !dec_outputs.contains("logits") {
        return Err(DomainError::RuntimeUnavailable(
            "Whisper decoder missing required output 'logits'".into(),
        ));
    }
    for layer in kv_names {
        for name in [
            layer.past_decoder_key.as_str(),
            layer.past_decoder_value.as_str(),
            layer.past_encoder_key.as_str(),
            layer.past_encoder_value.as_str(),
        ] {
            if !dec_inputs.contains(name) {
                return Err(DomainError::RuntimeUnavailable(format!(
                    "Whisper decoder missing KV input '{name}'"
                )));
            }
        }
        for name in [
            layer.present_decoder_key.as_str(),
            layer.present_decoder_value.as_str(),
            layer.present_encoder_key.as_str(),
            layer.present_encoder_value.as_str(),
        ] {
            if !dec_outputs.contains(name) {
                return Err(DomainError::RuntimeUnavailable(format!(
                    "Whisper decoder missing KV output '{name}'"
                )));
            }
        }
    }
    Ok(())
}

fn samples_to_ms(samples: usize) -> u64 {
    (samples as u64).saturating_mul(1_000) / (SAMPLE_RATE as u64)
}

fn normalize_language_code(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lowered = trimmed.to_ascii_lowercase().replace('_', "-");
    let primary = lowered.split('-').next().unwrap_or("");
    if primary.is_empty() || primary == "auto" {
        None
    } else {
        Some(primary.to_string())
    }
}

fn run_whisper_inference(
    loaded: &mut WhisperSessions,
    pcm_16k: &[f32],
    requested_language: Option<&str>,
) -> Result<TranscriptResult, DomainError> {
    let duration_ms = samples_to_ms(pcm_16k.len());
    let explicit_lang_id = requested_language
        .and_then(normalize_language_code)
        .and_then(|code| loaded.tokenizer.language_tokens.get(&code).copied());

    let mut resolved_language = requested_language
        .filter(|lang| !lang.eq_ignore_ascii_case("auto"))
        .map_or_else(|| "auto".to_string(), str::to_string);
    let mut resolved_lang_id = explicit_lang_id;

    if pcm_16k.is_empty() {
        return Ok(TranscriptResult {
            text: String::new(),
            language: resolved_language,
            duration_ms: 0,
            segments: Vec::new(),
        });
    }

    let empty_kv = Tensor::from_array((
        [
            1_usize,
            loaded.config.decoder_attention_heads,
            0_usize,
            loaded.config.head_dim,
        ],
        Vec::<f32>::new(),
    ))
    .map_err(|err| ort_err("whisper empty KV tensor", &err))?
    .into_dyn();

    let mut texts = Vec::new();
    let mut segments = Vec::new();

    for (window_idx, chunk) in pcm_16k.chunks(CHUNK_SAMPLES).enumerate() {
        let peak = chunk
            .iter()
            .filter(|s| s.is_finite())
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        if peak < SILENCE_PEAK_THRESHOLD {
            continue;
        }

        let mel = extract_whisper_mel_80(chunk);
        let encoder_hidden = run_encoder(&mut loaded.encoder, &mel, loaded.config.d_model)?;

        let lang_id = if let Some(id) = resolved_lang_id {
            id
        } else {
            let (detected_code, detected_id) = detect_language(loaded, &encoder_hidden, &empty_kv)?;
            resolved_language = detected_code;
            resolved_lang_id = Some(detected_id);
            detected_id
        };

        let window_text = decode_window(loaded, &encoder_hidden, &empty_kv, lang_id)?;
        if !window_text.is_empty() {
            let start_ms = samples_to_ms(window_idx * CHUNK_SAMPLES);
            let end_ms = samples_to_ms(window_idx * CHUNK_SAMPLES + chunk.len());
            texts.push(window_text.clone());
            segments.push(TranscriptSegment {
                start_ms,
                end_ms,
                text: window_text,
            });
        }
    }

    Ok(TranscriptResult {
        text: texts.join(" "),
        language: resolved_language,
        duration_ms,
        segments,
    })
}

fn run_encoder(
    encoder: &mut Session,
    mel: &Array3<f32>,
    expected_d_model: usize,
) -> Result<DynValue, DomainError> {
    let mel_std = mel.as_standard_layout();
    let mel_val: SessionInputValue<'_> = TensorRef::from_array_view(mel_std.view())
        .map_err(|err| ort_err("whisper encoder input_features tensor", &err))?
        .into();

    let mut outputs = encoder
        .run(vec![(Cow::Borrowed("input_features"), mel_val)])
        .map_err(|err| ort_err("whisper encoder inference", &err))?;

    let hidden = outputs.remove("last_hidden_state").ok_or_else(|| {
        DomainError::RuntimeUnavailable("whisper encoder missing 'last_hidden_state' output".into())
    })?;

    if let Some(shape) = hidden.dtype().tensor_shape()
        && (shape.len() != 3
            || shape[0] != 1
            || shape[1] <= 0
            || shape[2] != expected_d_model as i64)
    {
        return Err(DomainError::RuntimeUnavailable(format!(
            "unexpected whisper encoder hidden state shape: {shape:?}"
        )));
    }

    Ok(hidden)
}

fn detect_language(
    loaded: &mut WhisperSessions,
    encoder_hidden: &DynValue,
    empty_kv: &DynValue,
) -> Result<(String, i64), DomainError> {
    if loaded.tokenizer.sorted_language_tokens.is_empty() {
        return Err(DomainError::RuntimeUnavailable(
            "Whisper tokenizer defines no language tokens for auto-detection".into(),
        ));
    }

    let sot_ids = [loaded.tokenizer.sot_id];
    let use_cache = [false];
    let inputs = build_initial_decoder_inputs(
        &sot_ids,
        encoder_hidden,
        empty_kv,
        &loaded.kv_names,
        &use_cache,
    )?;

    let outputs = loaded
        .decoder
        .run(inputs)
        .map_err(|err| ort_err("whisper language detection inference", &err))?;

    let logits_val = outputs.get("logits").ok_or_else(|| {
        DomainError::RuntimeUnavailable("whisper language detection missing 'logits' output".into())
    })?;
    let last_logits = extract_last_step_logits(logits_val)?;
    validate_finite_logits(last_logits)?;

    let mut best: Option<(&str, i64, f32)> = None;
    for (code, lang_id) in &loaded.tokenizer.sorted_language_tokens {
        let Ok(idx) = usize::try_from(*lang_id) else {
            continue;
        };
        let Some(&score) = last_logits.get(idx) else {
            continue;
        };
        if best.is_none_or(|(_, _, best_score)| score > best_score) {
            best = Some((code.as_str(), *lang_id, score));
        }
    }

    best.map(|(code, id, _)| (code.to_string(), id))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable(
                "Whisper language detection found no valid language token within logits".into(),
            )
        })
}

struct DecoderPrefillResult {
    first_token: i64,
    decoder_kv: Vec<(DynValue, DynValue)>,
    encoder_kv: Vec<(DynValue, DynValue)>,
}

fn run_decoder_prefill(
    loaded: &mut WhisperSessions,
    prompt: &[i64],
    encoder_hidden: &DynValue,
    empty_kv: &DynValue,
    timestamp_begin: usize,
) -> Result<Option<DecoderPrefillResult>, DomainError> {
    let use_cache_false = [false];
    let inputs = build_initial_decoder_inputs(
        prompt,
        encoder_hidden,
        empty_kv,
        &loaded.kv_names,
        &use_cache_false,
    )?;
    let mut outputs = loaded
        .decoder
        .run(inputs)
        .map_err(|err| ort_err("whisper decoder step 0 inference", &err))?;

    let first_token = {
        let logits_val = outputs.get("logits").ok_or_else(|| {
            DomainError::RuntimeUnavailable("whisper decoder step 0 missing 'logits'".into())
        })?;
        let last_logits = extract_last_step_logits(logits_val)?;
        select_greedy_token(
            last_logits,
            &loaded.config.suppress_mask,
            Some(&loaded.config.begin_suppress_mask),
            timestamp_begin,
        )?
    };

    if first_token == loaded.config.eot_id {
        return Ok(None);
    }

    let mut decoder_kv = Vec::with_capacity(loaded.kv_names.len());
    let mut encoder_kv = Vec::with_capacity(loaded.kv_names.len());
    for names in &loaded.kv_names {
        let dec_k = remove_output(&mut outputs, &names.present_decoder_key)?;
        let dec_v = remove_output(&mut outputs, &names.present_decoder_value)?;
        let enc_k = remove_output(&mut outputs, &names.present_encoder_key)?;
        let enc_v = remove_output(&mut outputs, &names.present_encoder_value)?;
        decoder_kv.push((dec_k, dec_v));
        encoder_kv.push((enc_k, enc_v));
    }

    Ok(Some(DecoderPrefillResult {
        first_token,
        decoder_kv,
        encoder_kv,
    }))
}

fn decode_window(
    loaded: &mut WhisperSessions,
    encoder_hidden: &DynValue,
    empty_kv: &DynValue,
    lang_id: i64,
) -> Result<String, DomainError> {
    let prompt = [
        loaded.tokenizer.sot_id,
        lang_id,
        loaded.tokenizer.transcribe_id,
        loaded.tokenizer.no_timestamps_id,
    ];
    let max_tokens = MAX_TOKENS_PER_WINDOW.min(
        loaded
            .config
            .max_target_positions
            .saturating_sub(prompt.len()),
    );
    if max_tokens == 0 {
        return Ok(String::new());
    }

    let eot_id = loaded.config.eot_id;
    let timestamp_begin =
        usize::try_from(loaded.tokenizer.timestamp_begin_id).unwrap_or(usize::MAX);

    let Some(prefill) =
        run_decoder_prefill(loaded, &prompt, encoder_hidden, empty_kv, timestamp_begin)?
    else {
        return Ok(String::new());
    };

    let mut decoder_kv = prefill.decoder_kv;
    let encoder_kv = prefill.encoder_kv;
    let mut generated = Vec::with_capacity(max_tokens.min(64));
    generated.push(prefill.first_token);
    let mut prev_token = prefill.first_token;
    let mut consecutive_repeats = 1_usize;
    let use_cache_true = [true];

    // Steps 1..max_tokens: single token with cached KV (`use_cache_branch = [true]`).
    for _step in 1..max_tokens {
        let step_id = [prev_token];
        let mut next_decoder_kv = Vec::with_capacity(loaded.kv_names.len());
        let next_token = {
            let inputs = build_cached_decoder_inputs(
                &step_id,
                encoder_hidden,
                &decoder_kv,
                &encoder_kv,
                &loaded.kv_names,
                &use_cache_true,
            )?;
            let mut outputs = loaded
                .decoder
                .run(inputs)
                .map_err(|err| ort_err("whisper decoder cached step inference", &err))?;

            let token = {
                let logits_val = outputs.get("logits").ok_or_else(|| {
                    DomainError::RuntimeUnavailable("whisper decoder missing 'logits'".into())
                })?;
                let last_logits = extract_last_step_logits(logits_val)?;
                select_greedy_token(
                    last_logits,
                    &loaded.config.suppress_mask,
                    None,
                    timestamp_begin,
                )?
            };

            if token != eot_id {
                for names in &loaded.kv_names {
                    let dec_k = remove_output(&mut outputs, &names.present_decoder_key)?;
                    let dec_v = remove_output(&mut outputs, &names.present_decoder_value)?;
                    next_decoder_kv.push((dec_k, dec_v));
                }
            }
            token
        };

        if next_token == eot_id {
            break;
        }
        if next_token == prev_token {
            consecutive_repeats += 1;
            if consecutive_repeats > MAX_CONSECUTIVE_TOKEN_REPEATS {
                break;
            }
        } else {
            consecutive_repeats = 1;
        }

        generated.push(next_token);
        prev_token = next_token;
        decoder_kv = next_decoder_kv;
    }

    Ok(loaded.tokenizer.decode_tokens(&generated))
}

fn build_initial_decoder_inputs<'a>(
    input_ids: &'a [i64],
    encoder_hidden: &'a DynValue,
    empty_kv: &'a DynValue,
    kv_names: &'a [KvLayerNames],
    use_cache_branch: &'a [bool; 1],
) -> Result<Vec<(Cow<'a, str>, SessionInputValue<'a>)>, DomainError> {
    let mut inputs = Vec::with_capacity(3 + kv_names.len() * 4);
    let ids_val: SessionInputValue<'a> =
        TensorRef::from_array_view(([1_usize, input_ids.len()], input_ids))
            .map_err(|err| ort_err("whisper decoder input_ids tensor", &err))?
            .into();
    let cache_val: SessionInputValue<'a> =
        TensorRef::from_array_view(([1_usize], use_cache_branch.as_slice()))
            .map_err(|err| ort_err("whisper decoder use_cache_branch tensor", &err))?
            .into();

    inputs.push((Cow::Borrowed("input_ids"), ids_val));
    inputs.push((
        Cow::Borrowed("encoder_hidden_states"),
        SessionInputValue::from(encoder_hidden),
    ));
    for names in kv_names {
        inputs.push((
            Cow::Borrowed(names.past_decoder_key.as_str()),
            SessionInputValue::from(empty_kv),
        ));
        inputs.push((
            Cow::Borrowed(names.past_decoder_value.as_str()),
            SessionInputValue::from(empty_kv),
        ));
        inputs.push((
            Cow::Borrowed(names.past_encoder_key.as_str()),
            SessionInputValue::from(empty_kv),
        ));
        inputs.push((
            Cow::Borrowed(names.past_encoder_value.as_str()),
            SessionInputValue::from(empty_kv),
        ));
    }
    inputs.push((Cow::Borrowed("use_cache_branch"), cache_val));
    Ok(inputs)
}

fn build_cached_decoder_inputs<'a>(
    input_id: &'a [i64; 1],
    encoder_hidden: &'a DynValue,
    decoder_kv: &'a [(DynValue, DynValue)],
    encoder_kv: &'a [(DynValue, DynValue)],
    kv_names: &'a [KvLayerNames],
    use_cache_branch: &'a [bool; 1],
) -> Result<Vec<(Cow<'a, str>, SessionInputValue<'a>)>, DomainError> {
    let mut inputs = Vec::with_capacity(3 + kv_names.len() * 4);
    let ids_val: SessionInputValue<'a> =
        TensorRef::from_array_view(([1_usize, 1_usize], input_id.as_slice()))
            .map_err(|err| ort_err("whisper decoder input_ids tensor", &err))?
            .into();
    let cache_val: SessionInputValue<'a> =
        TensorRef::from_array_view(([1_usize], use_cache_branch.as_slice()))
            .map_err(|err| ort_err("whisper decoder use_cache_branch tensor", &err))?
            .into();

    inputs.push((Cow::Borrowed("input_ids"), ids_val));
    inputs.push((
        Cow::Borrowed("encoder_hidden_states"),
        SessionInputValue::from(encoder_hidden),
    ));
    for ((names, (dec_k, dec_v)), (enc_k, enc_v)) in kv_names
        .iter()
        .zip(decoder_kv.iter())
        .zip(encoder_kv.iter())
    {
        inputs.push((
            Cow::Borrowed(names.past_decoder_key.as_str()),
            SessionInputValue::from(dec_k),
        ));
        inputs.push((
            Cow::Borrowed(names.past_decoder_value.as_str()),
            SessionInputValue::from(dec_v),
        ));
        inputs.push((
            Cow::Borrowed(names.past_encoder_key.as_str()),
            SessionInputValue::from(enc_k),
        ));
        inputs.push((
            Cow::Borrowed(names.past_encoder_value.as_str()),
            SessionInputValue::from(enc_v),
        ));
    }
    inputs.push((Cow::Borrowed("use_cache_branch"), cache_val));
    Ok(inputs)
}

fn remove_output(
    outputs: &mut ort::session::SessionOutputs<'_>,
    name: &str,
) -> Result<DynValue, DomainError> {
    outputs.remove(name).ok_or_else(|| {
        DomainError::RuntimeUnavailable(format!("whisper decoder missing output '{name}'"))
    })
}

fn extract_last_step_logits(logits_val: &DynValue) -> Result<&[f32], DomainError> {
    let (shape, data) = logits_val
        .try_extract_tensor::<f32>()
        .map_err(|err| ort_err("whisper decoder logits extract", &err))?;

    if shape.len() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 {
        return Err(DomainError::RuntimeUnavailable(format!(
            "unexpected whisper decoder logits shape: {shape:?}"
        )));
    }
    let seq_len = shape[1] as usize;
    let vocab_size = shape[2] as usize;
    let expected = seq_len.checked_mul(vocab_size).ok_or_else(|| {
        DomainError::RuntimeUnavailable("whisper decoder logits shape overflow".into())
    })?;
    if data.len() != expected {
        return Err(DomainError::RuntimeUnavailable(format!(
            "whisper decoder logits element count mismatch: expected {expected}, got {}",
            data.len()
        )));
    }
    let offset = (seq_len - 1) * vocab_size;
    Ok(&data[offset..offset + vocab_size])
}

fn validate_finite_logits(logits: &[f32]) -> Result<(), DomainError> {
    if logits.is_empty() {
        return Err(DomainError::RuntimeUnavailable(
            "whisper decoder returned empty logits".into(),
        ));
    }
    if let Some((idx, _)) = logits.iter().enumerate().find(|(_, val)| !val.is_finite()) {
        return Err(DomainError::RuntimeUnavailable(format!(
            "whisper decoder produced non-finite logit at token {idx}"
        )));
    }
    Ok(())
}

fn select_greedy_token(
    logits: &[f32],
    suppress_mask: &[bool],
    begin_suppress_mask: Option<&[bool]>,
    timestamp_begin: usize,
) -> Result<i64, DomainError> {
    validate_finite_logits(logits)?;

    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    let limit = logits.len().min(timestamp_begin);

    for (idx, &val) in logits[..limit].iter().enumerate() {
        if suppress_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if begin_suppress_mask.is_some_and(|mask| mask.get(idx).copied().unwrap_or(false)) {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }

    best_idx.map(|idx| idx as i64).ok_or_else(|| {
        DomainError::RuntimeUnavailable("whisper decoder had no eligible unmasked token".into())
    })
}

fn ort_err(context: &str, err: &ort::Error) -> DomainError {
    DomainError::RuntimeUnavailable(format!("{context}: {err}"))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use serde_json::json;

    use super::*;

    fn byte_to_gpt2_unicode_table() -> [char; 256] {
        let mut table = ['\0'; 256];
        for (ch, byte) in build_gpt2_unicode_to_byte() {
            table[usize::from(byte)] = ch;
        }
        table
    }

    #[tokio::test]
    async fn missing_model_dir_returns_model_not_installed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = WhisperSttEngine::new(dir.path().to_path_buf(), runtime);

        assert_eq!(engine.model_id(), WHISPER_MODEL_ID);
        assert!(!engine.is_loaded());

        let err = engine
            .transcribe(&[0.1_f32; 1_600], Some("pt-BR"))
            .await
            .expect_err("missing model files must fail");
        assert!(
            matches!(err, DomainError::ModelNotInstalled(_)),
            "expected ModelNotInstalled, got {err:?}"
        );
        assert!(!engine.is_loaded());
    }

    #[test]
    fn is_loaded_is_lock_free_while_sessions_mutex_is_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = WhisperSttEngine::new(dir.path().to_path_buf(), runtime);

        let guard = engine.sessions.lock().expect("lock sessions");
        assert!(!engine.is_loaded());
        engine.loaded.store(true, Ordering::Release);
        assert!(engine.is_loaded());
        drop(guard);

        engine.unload();
        assert!(!engine.is_loaded());
    }

    #[tokio::test]
    async fn audio_exceeding_max_duration_fails_validation_before_loading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = WhisperSttEngine::new(dir.path().to_path_buf(), runtime);

        let oversized = vec![0.0_f32; MAX_STT_AUDIO_SAMPLES + 1];
        let err = engine
            .transcribe(&oversized, Some("pt-BR"))
            .await
            .expect_err("audio > 600s must be rejected before loading sessions");
        assert!(
            matches!(
                err,
                DomainError::Validation(ref msg)
                    if msg == "audio exceeds maximum supported duration of 600s"
            ),
            "expected Validation error for >600s audio, got {err:?}"
        );
        assert!(!engine.is_loaded());
    }

    #[test]
    fn extract_whisper_mel_80_shape_bounds_and_non_finite_sanitization() {
        let mut pcm: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| (2.0 * PI * 440.0 * (i as f32) / (SAMPLE_RATE as f32)).sin() * 0.25)
            .collect();
        pcm[10] = f32::NAN;
        pcm[20] = f32::INFINITY;
        pcm[30] = f32::NEG_INFINITY;

        let mel = extract_whisper_mel_80(&pcm);
        assert_eq!(mel.shape(), &[1, N_MELS, N_FRAMES]);

        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &v in &mel {
            assert!(v.is_finite(), "mel feature must be finite, got {v}");
            min_val = min_val.min(v);
            max_val = max_val.max(v);
        }
        assert!(
            min_val >= -1.0 && max_val <= 1.5,
            "expected mel range within [-1.0, 1.5], got [{min_val}, {max_val}]"
        );
    }

    #[test]
    fn slaney_mel_filterbank_is_non_negative_and_normalized() {
        let bins = build_slaney_mel_filterbank_80();
        assert_eq!(bins.len(), N_MELS);

        let df = (SAMPLE_RATE as f64) / (N_FFT as f64);
        for (m, bin) in bins.iter().enumerate() {
            assert!(
                !bin.weights.is_empty(),
                "mel bin {m} must have non-zero support"
            );
            assert!(
                bin.start_bin + bin.weights.len() <= N_FREQS,
                "mel bin {m} exceeds Nyquist bin {N_FREQS}"
            );
            let mut area = 0.0_f64;
            for &w in &bin.weights {
                assert!(
                    w.is_finite() && w >= 0.0,
                    "mel bin {m} weight must be non-negative finite, got {w}"
                );
                area += f64::from(w) * df;
            }
            // Slaney area normalization gives each triangular filter unit area (~1.0),
            // with discrete FFT-grid sampling error mostly on the narrowest low-frequency bins.
            assert!(
                area > 0.4 && area < 1.6,
                "mel bin {m} discrete Slaney area out of expected range: {area}"
            );
        }
    }

    #[test]
    fn gpt2_bpe_decoder_handles_utf8_portuguese_accents_and_special_tokens() {
        let target = "Olá, português brasileiro!";
        let byte_to_char = byte_to_gpt2_unicode_table();
        let bytes = target.as_bytes();

        // Split UTF-8 bytes across multiple tokens, including mid-codepoint splits for accented chars.
        let pieces: Vec<String> = bytes
            .chunks(3)
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|&b| byte_to_char[usize::from(b)])
                    .collect()
            })
            .collect();

        let mut vocab = serde_json::Map::new();
        for (idx, piece) in pieces.iter().enumerate() {
            vocab.insert(piece.clone(), json!(idx));
        }

        let tokenizer_json = json!({
            "model": { "vocab": vocab },
            "added_tokens": [
                { "id": 50257, "content": "<|endoftext|>", "special": true },
                { "id": 50258, "content": "<|startoftranscript|>", "special": true },
                { "id": 50259, "content": "<|en|>", "special": true },
                { "id": 50267, "content": "<|pt|>", "special": true },
                { "id": 50359, "content": "<|transcribe|>", "special": true },
                { "id": 50363, "content": "<|notimestamps|>", "special": true },
                { "id": 50364, "content": "<|0.00|>", "special": true }
            ]
        });

        let tokenizer =
            WhisperTokenizer::parse(&tokenizer_json.to_string()).expect("parse tokenizer");
        assert_eq!(tokenizer.sot_id, 50_258);
        assert_eq!(tokenizer.eot_id, 50_257);
        assert_eq!(tokenizer.transcribe_id, 50_359);
        assert_eq!(tokenizer.no_timestamps_id, 50_363);
        assert_eq!(tokenizer.timestamp_begin_id, 50_364);
        assert_eq!(tokenizer.language_tokens.get("pt"), Some(&50_267));
        assert_eq!(tokenizer.language_tokens.get("en"), Some(&50_259));

        let mut token_ids = vec![50_258_i64, 50_267, 50_359, 50_363];
        token_ids.extend((0..pieces.len()).map(|i| i as i64));
        token_ids.push(50_364);
        token_ids.push(50_257);

        assert_eq!(tokenizer.decode_tokens(&token_ids), target);
    }

    #[test]
    fn greedy_selection_masks_suppressed_timestamps_and_rejects_non_finite_logits() {
        let suppress = build_token_mask(&[1]);
        let begin_suppress = build_token_mask(&[2]);
        let logits = [0.5_f32, 9.0, 8.0, 3.0, 12.0];

        // On step 0, token 1 (suppress), token 2 (begin_suppress), and token 4 (>= timestamp_begin=4)
        // are masked, leaving token 3 as winner.
        assert_eq!(
            select_greedy_token(&logits, &suppress, Some(&begin_suppress), 4).unwrap(),
            3
        );
        // On subsequent steps, begin_suppress is inactive so token 2 wins.
        assert_eq!(select_greedy_token(&logits, &suppress, None, 4).unwrap(), 2);

        let bad_logits = [0.5_f32, f32::NAN, 1.0];
        assert!(matches!(
            select_greedy_token(&bad_logits, &suppress, None, 4),
            Err(DomainError::RuntimeUnavailable(_))
        ));
    }

    #[test]
    fn language_normalization_extracts_primary_subtag() {
        assert_eq!(normalize_language_code("pt-BR").as_deref(), Some("pt"));
        assert_eq!(normalize_language_code("pt_BR").as_deref(), Some("pt"));
        assert_eq!(normalize_language_code("en-US").as_deref(), Some("en"));
        assert_eq!(normalize_language_code("auto"), None);
        assert_eq!(normalize_language_code("  "), None);
    }
}
