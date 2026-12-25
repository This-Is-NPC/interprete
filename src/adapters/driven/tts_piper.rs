use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::adapters::driven::kokoro_g2p::g2p_pure_rust;
use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::adapters::driven::tts_common::{
    sanitize_pcm_samples, try_espeak_ng, validate_speed, validate_voice_name,
};
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::audio::split_sentences_clean;
use crate::domain::error::DomainError;
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind, VoiceSpec, builtin_base_voices};

pub const PIPER_MODEL_ID: &str = "piper-pt-br-faber";
pub const DEFAULT_PIPER_VOICE: &str = "faber";
pub const DEFAULT_PIPER_SAMPLE_RATE: u32 = 22_050;

const DEFAULT_NOISE_SCALE: f32 = 0.667;
const DEFAULT_LENGTH_SCALE: f32 = 1.0;
const DEFAULT_NOISE_W: f32 = 0.8;
const DEFAULT_ESPEAK_VOICE: &str = "pt-br";
const ESPEAK_TIMEOUT: Duration = Duration::from_secs(5);

const PAD_SYMBOL: &str = "_";
const BOS_SYMBOL: &str = "^";
const EOS_SYMBOL: &str = "$";
const DEFAULT_PAD_ID: i64 = 0;
const DEFAULT_BOS_ID: i64 = 1;
const DEFAULT_EOS_ID: i64 = 2;

#[derive(Debug, Clone, Deserialize)]
struct PiperAudioConfig {
    #[serde(default = "default_sample_rate")]
    sample_rate: u32,
}

impl Default for PiperAudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: default_sample_rate(),
        }
    }
}

const fn default_sample_rate() -> u32 {
    DEFAULT_PIPER_SAMPLE_RATE
}

#[derive(Debug, Clone, Deserialize)]
struct PiperInferenceConfig {
    #[serde(default = "default_noise_scale")]
    noise_scale: f32,
    #[serde(default = "default_length_scale")]
    length_scale: f32,
    #[serde(default = "default_noise_w")]
    noise_w: f32,
}

impl Default for PiperInferenceConfig {
    fn default() -> Self {
        Self {
            noise_scale: default_noise_scale(),
            length_scale: default_length_scale(),
            noise_w: default_noise_w(),
        }
    }
}

const fn default_noise_scale() -> f32 {
    DEFAULT_NOISE_SCALE
}

const fn default_length_scale() -> f32 {
    DEFAULT_LENGTH_SCALE
}

const fn default_noise_w() -> f32 {
    DEFAULT_NOISE_W
}

#[derive(Debug, Clone, Deserialize)]
struct PiperEspeakConfig {
    #[serde(default = "default_espeak_voice")]
    voice: String,
}

impl Default for PiperEspeakConfig {
    fn default() -> Self {
        Self {
            voice: default_espeak_voice(),
        }
    }
}

fn default_espeak_voice() -> String {
    DEFAULT_ESPEAK_VOICE.to_string()
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PiperLanguageConfig {
    #[serde(default)]
    code: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct PiperVoiceConfig {
    #[serde(default)]
    audio: PiperAudioConfig,
    #[serde(default)]
    inference: PiperInferenceConfig,
    #[serde(default)]
    espeak: PiperEspeakConfig,
    #[serde(default)]
    language: PiperLanguageConfig,
    #[serde(default)]
    phoneme_map: HashMap<String, Vec<String>>,
    phoneme_id_map: HashMap<String, Vec<i64>>,
}

impl PiperVoiceConfig {
    fn from_json_str(raw: &str) -> Result<Self, DomainError> {
        let config: Self = serde_json::from_str(raw)
            .map_err(|err| DomainError::Integrity(format!("invalid piper .onnx.json: {err}")))?;
        config.validate()?;
        Ok(config)
    }

    fn from_file(path: &Path) -> Result<Self, DomainError> {
        if !path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Piper voice config file: {}",
                path.display()
            )));
        }
        let raw = std::fs::read_to_string(path).map_err(|err| {
            DomainError::Integrity(format!(
                "failed to read Piper voice config {}: {err}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    fn validate(&self) -> Result<(), DomainError> {
        if self.audio.sample_rate == 0 {
            return Err(DomainError::Integrity(
                "piper voice config audio.sample_rate must be greater than zero".into(),
            ));
        }
        if !self.inference.noise_scale.is_finite()
            || self.inference.noise_scale < 0.0
            || !self.inference.length_scale.is_finite()
            || self.inference.length_scale <= 0.0
            || !self.inference.noise_w.is_finite()
            || self.inference.noise_w < 0.0
        {
            return Err(DomainError::Integrity(
                "piper voice config inference scales must be finite with noise_scale >= 0, noise_w >= 0, and length_scale > 0".into(),
            ));
        }
        let espeak_voice = self.espeak.voice.trim();
        if espeak_voice.starts_with('-') || validate_voice_name(espeak_voice).is_err() {
            return Err(DomainError::Integrity(format!(
                "piper voice config has invalid espeak.voice '{espeak_voice}'"
            )));
        }
        if self.phoneme_id_map.is_empty() {
            return Err(DomainError::Integrity(
                "piper voice config phoneme_id_map cannot be empty".into(),
            ));
        }
        for (symbol, ids) in &self.phoneme_id_map {
            if ids.iter().any(|&id| id < 0) {
                return Err(DomainError::Integrity(format!(
                    "piper voice config phoneme_id_map entry '{symbol}' contains negative token ID"
                )));
            }
        }
        Ok(())
    }

    fn bcp47_language(&self) -> String {
        let raw = self
            .language
            .code
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.espeak.voice.trim());
        normalize_bcp47_language(raw)
    }
}

struct LoadedPiperVoice {
    session: Session,
    config: Arc<PiperVoiceConfig>,
    has_sid_input: bool,
}

type PiperVoiceMap = HashMap<String, Arc<Mutex<LoadedPiperVoice>>>;

pub struct PiperTtsEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    voices: Arc<Mutex<PiperVoiceMap>>,
    loaded: Arc<AtomicBool>,
    cached_voice_list: Mutex<Option<Vec<BaseVoiceInfo>>>,
}

impl PiperTtsEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            voices: Arc::new(Mutex::new(HashMap::new())),
            loaded: Arc::new(AtomicBool::new(false)),
            cached_voice_list: Mutex::new(None),
        }
    }
}

fn voice_artifact_paths(model_dir: &Path, voice_name: &str) -> (PathBuf, PathBuf) {
    let onnx_path = model_dir.join(format!("{voice_name}.onnx"));
    let config_path = model_dir.join(format!("{voice_name}.onnx.json"));
    (onnx_path, config_path)
}

fn load_piper_voice(
    model_dir: &Path,
    voice_name: &str,
    runtime: &OrtRuntime,
) -> Result<LoadedPiperVoice, DomainError> {
    let (onnx_path, config_path) = voice_artifact_paths(model_dir, voice_name);
    if !onnx_path.exists() {
        return Err(DomainError::ModelNotInstalled(format!(
            "missing Piper ONNX model file: {}",
            onnx_path.display()
        )));
    }
    if !config_path.exists() {
        return Err(DomainError::ModelNotInstalled(format!(
            "missing Piper voice config file: {}",
            config_path.display()
        )));
    }

    let config = Arc::new(PiperVoiceConfig::from_file(&config_path)?);
    let session = runtime.load_session(&onnx_path)?;
    let has_sid_input = session.inputs().iter().any(|input| input.name() == "sid");

    Ok(LoadedPiperVoice {
        session,
        config,
        has_sid_input,
    })
}

fn normalize_bcp47_language(raw: &str) -> String {
    let parts: Vec<&str> = raw
        .trim()
        .split(['-', '_'])
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        return "pt-BR".to_string();
    }

    let mut out = String::new();
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            out.push('-');
        }
        if idx == 0 {
            out.push_str(&part.to_ascii_lowercase());
        } else if part.len() == 2 && part.bytes().all(|b| b.is_ascii_alphabetic()) {
            out.push_str(&part.to_ascii_uppercase());
        } else {
            out.push_str(&part.to_ascii_lowercase());
        }
    }
    out
}

fn scan_installed_voices(model_dir: &Path) -> Vec<BaseVoiceInfo> {
    let Ok(entries) = std::fs::read_dir(model_dir) else {
        return Vec::new();
    };

    let mut voices = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(stem) = file_name.strip_suffix(".onnx") else {
            continue;
        };
        if validate_voice_name(stem).is_err() {
            continue;
        }
        let config_path = model_dir.join(format!("{stem}.onnx.json"));
        if !config_path.is_file() {
            continue;
        }
        let language = PiperVoiceConfig::from_file(&config_path)
            .map_or_else(|_| "pt-BR".to_string(), |cfg| cfg.bcp47_language());
        voices.push(BaseVoiceInfo {
            id: stem.to_string(),
            engine: TtsEngineKind::Piper,
            language,
        });
    }

    voices.sort_by(|a, b| a.id.cmp(&b.id));
    voices
}

fn ipa_fallback_expansion(ch: char) -> Option<&'static str> {
    match ch {
        'ʧ' => Some("tʃ"),
        'ʤ' => Some("dʒ"),
        'ʦ' => Some("ts"),
        'ʣ' => Some("dz"),
        'ʨ' => Some("tɕ"),
        'ʥ' => Some("dʑ"),
        'ɡ' => Some("g"),
        'g' => Some("ɡ"),
        '—' | '–' => Some("-"),
        _ => None,
    }
}

fn push_mapped_symbol(
    symbol: &str,
    config: &PiperVoiceConfig,
    pad_ids: &[i64],
    ids: &mut Vec<i64>,
    has_phonemes: &mut bool,
) -> bool {
    if let Some(aliases) = config.phoneme_map.get(symbol) {
        let mut matched = false;
        for alias in aliases {
            if let Some(mapped) = config.phoneme_id_map.get(alias)
                && !mapped.is_empty()
            {
                ids.extend_from_slice(mapped);
                ids.extend_from_slice(pad_ids);
                *has_phonemes = true;
                matched = true;
            }
        }
        if matched {
            return true;
        }
    }

    if let Some(mapped) = config.phoneme_id_map.get(symbol)
        && !mapped.is_empty()
    {
        ids.extend_from_slice(mapped);
        ids.extend_from_slice(pad_ids);
        *has_phonemes = true;
        return true;
    }

    false
}

fn push_char_or_fallback(
    ch: char,
    config: &PiperVoiceConfig,
    pad_ids: &[i64],
    ids: &mut Vec<i64>,
    has_phonemes: &mut bool,
) -> bool {
    let mut utf8 = [0_u8; 4];
    let symbol = ch.encode_utf8(&mut utf8);
    if push_mapped_symbol(symbol, config, pad_ids, ids, has_phonemes) {
        return true;
    }

    if let Some(expanded) = ipa_fallback_expansion(ch) {
        let mut matched_any = false;
        for part in expanded.chars() {
            let mut part_buf = [0_u8; 4];
            let part_str = part.encode_utf8(&mut part_buf);
            if push_mapped_symbol(part_str, config, pad_ids, ids, has_phonemes) {
                matched_any = true;
            }
        }
        return matched_any;
    }

    false
}

/// Encodes an IPA string into Piper VITS phoneme token IDs using NFC/NFKD lookup against
/// `phoneme_id_map`, interleaving pad tokens between phonemes, prepending BOS (`^`), and
/// appending EOS (`$`).
fn encode_ipa_to_ids(ipa: &str, config: &PiperVoiceConfig) -> Vec<i64> {
    let pad_ids = config
        .phoneme_id_map
        .get(PAD_SYMBOL)
        .filter(|v| !v.is_empty())
        .map_or(&[DEFAULT_PAD_ID][..], Vec::as_slice);
    let bos_ids = config
        .phoneme_id_map
        .get(BOS_SYMBOL)
        .filter(|v| !v.is_empty())
        .map_or(&[DEFAULT_BOS_ID][..], Vec::as_slice);
    let eos_ids = config
        .phoneme_id_map
        .get(EOS_SYMBOL)
        .filter(|v| !v.is_empty())
        .map_or(&[DEFAULT_EOS_ID][..], Vec::as_slice);

    let mut ids = Vec::with_capacity(ipa.len() * 2 + 4);
    ids.extend_from_slice(bos_ids);
    ids.extend_from_slice(pad_ids);

    let mut has_phonemes = false;
    for ch in ipa.nfc() {
        let mut utf8 = [0_u8; 4];
        let direct: &str = ch.encode_utf8(&mut utf8);
        if push_mapped_symbol(direct, config, pad_ids, &mut ids, &mut has_phonemes) {
            continue;
        }

        let nfd_str: String = ch.nfd().collect();
        if nfd_str != direct
            && push_mapped_symbol(&nfd_str, config, pad_ids, &mut ids, &mut has_phonemes)
        {
            continue;
        }

        let nfkd_chars: Vec<char> = ch.nfkd().collect();
        if nfkd_chars.as_slice() != [ch] {
            let mut matched_any = false;
            for decomposed in nfkd_chars {
                if push_char_or_fallback(decomposed, config, pad_ids, &mut ids, &mut has_phonemes) {
                    matched_any = true;
                }
            }
            if matched_any {
                continue;
            }
        }

        let _ = push_char_or_fallback(ch, config, pad_ids, &mut ids, &mut has_phonemes);
    }

    if !has_phonemes {
        return Vec::new();
    }

    ids.extend_from_slice(eos_ids);
    ids
}

fn is_pure_rust_fallback_voice(espeak_voice: &str) -> bool {
    let primary = espeak_voice
        .trim()
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(primary.as_str(), "pt" | "en")
}

fn phonemize_piper_fallback(sentence: &str, espeak_voice: &str) -> Result<String, DomainError> {
    if is_pure_rust_fallback_voice(espeak_voice) {
        Ok(g2p_pure_rust(sentence, espeak_voice))
    } else {
        Err(DomainError::RuntimeUnavailable(format!(
            "espeak-ng is required to phonemize Piper voice language '{espeak_voice}'"
        )))
    }
}

fn phonemize_piper_sentence(sentence: &str, espeak_voice: &str) -> Result<String, DomainError> {
    let voice = espeak_voice.trim();
    if let Some(ipa) = try_espeak_ng(voice, sentence, ESPEAK_TIMEOUT)
        && !ipa.trim().is_empty()
    {
        return Ok(ipa);
    }
    phonemize_piper_fallback(sentence, voice)
}

fn run_piper_sentence(
    loaded: &mut LoadedPiperVoice,
    phoneme_ids: Vec<i64>,
    speed: f32,
) -> Result<Vec<f32>, DomainError> {
    let seq_len = phoneme_ids.len();
    let input_arr = Array2::from_shape_vec((1, seq_len), phoneme_ids)
        .map_err(|err| DomainError::Internal(format!("piper input ndarray shape error: {err}")))?;
    let lengths_arr = Array1::from_vec(vec![seq_len as i64]);
    let scales_arr = Array1::from_vec(vec![
        loaded.config.inference.noise_scale,
        loaded.config.inference.length_scale / speed,
        loaded.config.inference.noise_w,
    ]);

    let input_tensor = Tensor::from_array(input_arr).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("piper input tensor creation: {err}"))
    })?;
    let lengths_tensor = Tensor::from_array(lengths_arr).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("piper input_lengths tensor creation: {err}"))
    })?;
    let scales_tensor = Tensor::from_array(scales_arr).map_err(|err| {
        DomainError::RuntimeUnavailable(format!("piper scales tensor creation: {err}"))
    })?;

    let outputs = if loaded.has_sid_input {
        let sid_tensor = Tensor::from_array(Array1::from_vec(vec![0_i64])).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("piper sid tensor creation: {err}"))
        })?;
        loaded.session.run(ort::inputs![
            "input" => input_tensor,
            "input_lengths" => lengths_tensor,
            "scales" => scales_tensor,
            "sid" => sid_tensor,
        ])
    } else {
        loaded.session.run(ort::inputs![
            "input" => input_tensor,
            "input_lengths" => lengths_tensor,
            "scales" => scales_tensor,
        ])
    }
    .map_err(|err| {
        DomainError::RuntimeUnavailable(format!("piper ONNX inference failed: {err}"))
    })?;

    let audio_val = outputs
        .get("output")
        .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
        .ok_or_else(|| {
            DomainError::RuntimeUnavailable("piper ONNX session returned no outputs".into())
        })?;
    let (_shape, audio_slice) = audio_val.try_extract_tensor::<f32>().map_err(|err| {
        DomainError::RuntimeUnavailable(format!("piper audio tensor extraction failed: {err}"))
    })?;

    Ok(sanitize_pcm_samples(audio_slice))
}

#[async_trait]
impl TtsEngine for PiperTtsEngine {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::Piper
    }

    fn model_id(&self) -> &'static str {
        PIPER_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.voices.lock() {
            guard.clear();
            self.loaded.store(false, Ordering::Release);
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

        let discovered = scan_installed_voices(&self.model_dir);
        if !discovered.is_empty() {
            if let Ok(mut guard) = self.cached_voice_list.lock() {
                *guard = Some(discovered.clone());
            }
            return discovered;
        }
        builtin_base_voices()
            .into_iter()
            .filter(|v| v.engine == TtsEngineKind::Piper)
            .collect()
    }

    async fn synthesize(
        &self,
        voice: &VoiceSpec,
        text: &str,
        speed_override: Option<f32>,
        _language_override: Option<&str>,
    ) -> Result<SynthesisOutput, DomainError> {
        voice.validate()?;

        let speed = validate_speed(speed_override.unwrap_or(voice.prosody.speed))?;
        let voice_name =
            validate_voice_name(voice.voice.as_deref().unwrap_or(DEFAULT_PIPER_VOICE))?.to_string();
        let text_owned = text.to_string();
        let voice_map = Arc::clone(&self.voices);
        let loaded_flag = Arc::clone(&self.loaded);
        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();

        tokio::task::spawn_blocking(move || {
            // Outer map lock is held only for lookup/insert; loading runs without holding it.
            let existing = {
                let guard = voice_map
                    .lock()
                    .map_err(|_| DomainError::Internal("piper voice map lock poisoned".into()))?;
                guard.get(&voice_name).cloned()
            };
            let voice_session = if let Some(handle) = existing {
                handle
            } else {
                let loaded_voice = load_piper_voice(&model_dir, &voice_name, &runtime)?;
                let mut guard = voice_map
                    .lock()
                    .map_err(|_| DomainError::Internal("piper voice map lock poisoned".into()))?;
                let handle = Arc::clone(
                    guard
                        .entry(voice_name.clone())
                        .or_insert_with(|| Arc::new(Mutex::new(loaded_voice))),
                );
                loaded_flag.store(true, Ordering::Release);
                handle
            };

            // Read immutable voice config once so phonemization executes outside every mutex.
            let config = {
                let guard = voice_session
                    .lock()
                    .map_err(|_| DomainError::Internal("piper session lock poisoned".into()))?;
                Arc::clone(&guard.config)
            };

            let sample_rate = config.audio.sample_rate;
            let sentences = split_sentences_clean(&text_owned);
            if sentences.is_empty() {
                return Ok(SynthesisOutput {
                    samples: Vec::new(),
                    sample_rate,
                });
            }

            let espeak_voice = config.espeak.voice.trim();
            let mut encoded_sentences = Vec::with_capacity(sentences.len());
            for sentence in &sentences {
                let ipa = phonemize_piper_sentence(sentence, espeak_voice)?;
                let phoneme_ids = encode_ipa_to_ids(&ipa, &config);
                if !phoneme_ids.is_empty() {
                    encoded_sentences.push(phoneme_ids);
                }
            }

            let mut samples = Vec::new();
            for phoneme_ids in encoded_sentences {
                // Inner voice mutex is held strictly for ONNX inference of this voice.
                let chunk = {
                    let mut guard = voice_session
                        .lock()
                        .map_err(|_| DomainError::Internal("piper session lock poisoned".into()))?;
                    run_piper_sentence(&mut guard, phoneme_ids, speed)?
                };
                samples.extend(chunk);
            }

            Ok(SynthesisOutput {
                samples,
                sample_rate,
            })
        })
        .await
        .map_err(|err| DomainError::Internal(format!("piper worker task failed: {err}")))?
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn sample_pt_br_config_json() -> &'static str {
        r#"{
            "audio": { "sample_rate": 22050, "quality": "medium" },
            "espeak": { "voice": "pt-br" },
            "inference": { "noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8 },
            "language": { "code": "pt_BR" },
            "phoneme_id_map": {
                "_": [0],
                "^": [1],
                "$": [2],
                " ": [3],
                "!": [4],
                ",": [7],
                ".": [10],
                "a": [14],
                "b": [15],
                "d": [17],
                "e": [18],
                "f": [19],
                "g": [20],
                "i": [21],
                "j": [22],
                "k": [23],
                "l": [24],
                "m": [25],
                "n": [26],
                "o": [27],
                "p": [28],
                "s": [31],
                "t": [32],
                "u": [33],
                "v": [34],
                "w": [35],
                "z": [38],
                "ɐ": [50],
                "ɔ": [55],
                "ɛ": [61],
                "ɡ": [67],
                "ɲ": [85],
                "ɾ": [95],
                "ʁ": [97],
                "ʃ": [100],
                "ʎ": [110],
                "ʒ": [116],
                "ˈ": [120],
                "ˌ": [121],
                "ː": [122],
                "\u0303": [126]
            }
        }"#
    }

    #[test]
    fn parses_piper_onnx_json_with_explicit_values_and_defaults() {
        let full = PiperVoiceConfig::from_json_str(sample_pt_br_config_json())
            .expect("parse full piper config");
        assert_eq!(full.audio.sample_rate, 22_050);
        assert!((full.inference.noise_scale - 0.667).abs() < 1e-6);
        assert!((full.inference.length_scale - 1.0).abs() < 1e-6);
        assert!((full.inference.noise_w - 0.8).abs() < 1e-6);
        assert_eq!(full.espeak.voice, "pt-br");
        assert_eq!(full.bcp47_language(), "pt-BR");
        assert_eq!(full.phoneme_id_map.get("^"), Some(&vec![1]));
        assert_eq!(full.phoneme_id_map.get("$"), Some(&vec![2]));
        assert_eq!(full.phoneme_id_map.get("_"), Some(&vec![0]));

        let minimal = PiperVoiceConfig::from_json_str(
            r#"{ "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "a": [14] } }"#,
        )
        .expect("parse minimal piper config with defaults");
        assert_eq!(minimal.audio.sample_rate, 22_050);
        assert!((minimal.inference.noise_scale - 0.667).abs() < 1e-6);
        assert!((minimal.inference.length_scale - 1.0).abs() < 1e-6);
        assert!((minimal.inference.noise_w - 0.8).abs() < 1e-6);
        assert_eq!(minimal.espeak.voice, "pt-br");
        assert_eq!(minimal.bcp47_language(), "pt-BR");
    }

    #[test]
    fn encodes_portuguese_ipa_with_bos_interleaved_pad_nfkd_and_eos() {
        let config =
            PiperVoiceConfig::from_json_str(sample_pt_br_config_json()).expect("parse config");

        // Direct IPA with precomposed 'ã' decomposed via NFKD into 'a' (14) + combining tilde (126).
        let ids = encode_ipa_to_ids("oˈlã", &config);
        assert_eq!(ids, vec![1, 0, 27, 0, 120, 0, 24, 0, 14, 0, 126, 0, 2]);

        // Full Portuguese text through Piper's phonemization pipeline.
        let ipa = phonemize_piper_sentence("Bom dia, mundo!", "pt-br").expect("phonemize pt-br");
        assert!(!ipa.is_empty(), "expected non-empty Portuguese IPA");
        let sentence_ids = encode_ipa_to_ids(&ipa, &config);
        assert!(
            sentence_ids.len() >= 7,
            "expected encoded Portuguese phoneme IDs, got {sentence_ids:?}"
        );
        assert_eq!(&sentence_ids[..2], &[1, 0], "must start with BOS + PAD");
        assert_eq!(sentence_ids.last(), Some(&2), "must end with EOS");
        // Every phoneme token between BOS+PAD and EOS must be followed by PAD (0).
        let inner = &sentence_ids[2..sentence_ids.len() - 1];
        let (pairs, remainder) = inner.as_chunks::<2>();
        assert_eq!(remainder, &[] as &[i64]);
        for &[phoneme, pad] in pairs {
            assert_ne!(phoneme, 0);
            assert_eq!(pad, 0);
        }
    }

    #[test]
    fn phoneme_map_takes_precedence_over_phoneme_id_map() {
        let config = PiperVoiceConfig::from_json_str(
            r#"{
                "phoneme_map": {
                    "g": ["ɡ"],
                    "x": ["k", "s"]
                },
                "phoneme_id_map": {
                    "_": [0],
                    "^": [1],
                    "$": [2],
                    "g": [20],
                    "ɡ": [67],
                    "k": [23],
                    "s": [31],
                    "x": [99]
                }
            }"#,
        )
        .expect("parse config");

        // "g" exists in both maps; phoneme_map override ("ɡ" -> 67) must win over direct 20.
        assert_eq!(encode_ipa_to_ids("g", &config), vec![1, 0, 67, 0, 2]);
        // Multi-phoneme expansion in phoneme_map ("x" -> ["k", "s"]) must win over direct 99.
        assert_eq!(encode_ipa_to_ids("x", &config), vec![1, 0, 23, 0, 31, 0, 2]);
    }

    #[test]
    fn rejects_negative_inference_scales_negative_token_ids_and_invalid_espeak_voice() {
        let neg_noise_scale = r#"{
            "inference": { "noise_scale": -0.1, "length_scale": 1.0, "noise_w": 0.8 },
            "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "a": [14] }
        }"#;
        assert!(matches!(
            PiperVoiceConfig::from_json_str(neg_noise_scale),
            Err(DomainError::Integrity(_))
        ));

        let neg_noise_w = r#"{
            "inference": { "noise_scale": 0.667, "length_scale": 1.0, "noise_w": -0.5 },
            "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "a": [14] }
        }"#;
        assert!(matches!(
            PiperVoiceConfig::from_json_str(neg_noise_w),
            Err(DomainError::Integrity(_))
        ));

        let neg_token_id = r#"{
            "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "a": [-3] }
        }"#;
        assert!(matches!(
            PiperVoiceConfig::from_json_str(neg_token_id),
            Err(DomainError::Integrity(_))
        ));

        let bad_espeak_voice = r#"{
            "espeak": { "voice": "--eval" },
            "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "a": [14] }
        }"#;
        assert!(matches!(
            PiperVoiceConfig::from_json_str(bad_espeak_voice),
            Err(DomainError::Integrity(_))
        ));
    }

    #[test]
    fn split_sentences_clean_preserves_decimals_and_versions() {
        let sentences = split_sentences_clean("O preço é 3.50 reais. Versão v1.0 pronta!");
        assert_eq!(
            sentences,
            vec!["O preço é 3.50 reais.", "Versão v1.0 pronta!"]
        );
    }

    #[test]
    fn pure_rust_fallback_supports_only_portuguese_and_english() {
        assert!(is_pure_rust_fallback_voice("pt-br"));
        assert!(is_pure_rust_fallback_voice("pt"));
        assert!(is_pure_rust_fallback_voice("en-us"));
        assert!(is_pure_rust_fallback_voice("en_GB"));
        assert!(!is_pure_rust_fallback_voice("de"));
        assert!(!is_pure_rust_fallback_voice("fr-fr"));
        assert!(!is_pure_rust_fallback_voice("ja"));

        assert!(phonemize_piper_fallback("Olá", "pt-br").is_ok());
        assert!(phonemize_piper_fallback("Hello", "en-us").is_ok());
        assert!(matches!(
            phonemize_piper_fallback("Hallo", "de"),
            Err(DomainError::RuntimeUnavailable(_))
        ));
    }

    #[test]
    fn encodes_nfc_precomposed_phoneme_when_present_in_map() {
        let config = PiperVoiceConfig::from_json_str(
            r#"{ "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "ã": [99] } }"#,
        )
        .expect("parse config");

        // Decomposed 'a' + U+0303 normalizes to NFC 'ã' and hits key "ã" directly.
        let ids = encode_ipa_to_ids("a\u{0303}", &config);
        assert_eq!(ids, vec![1, 0, 99, 0, 2]);
    }

    #[test]
    fn rejects_path_traversal_and_unsafe_voice_names() {
        for bad in [
            "",
            "..",
            "../faber",
            "faber/../../etc/passwd",
            "sub/faber",
            "faber\\cadu",
            "faber.onnx",
            "faber name",
            "faber\0",
        ] {
            let err = validate_voice_name(bad).expect_err("unsafe voice name must be rejected");
            assert!(
                matches!(err, DomainError::Validation(_)),
                "expected Validation error for '{bad:?}', got {err:?}"
            );
        }

        for good in ["faber", "cadu", "pt_BR-faber-medium", "voice_01"] {
            assert_eq!(validate_voice_name(good).expect("safe voice name"), good);
        }
    }

    #[test]
    fn list_base_voices_scans_paired_onnx_files_or_falls_back_to_defaults() {
        let dir = tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = PiperTtsEngine::new(dir.path().to_path_buf(), runtime);

        // Empty model_dir falls back to faber and cadu in pt-BR.
        let defaults = engine.list_base_voices();
        assert_eq!(defaults.len(), 2);
        assert_eq!(defaults[0].id, "faber");
        assert_eq!(defaults[0].language, "pt-BR");
        assert_eq!(defaults[1].id, "cadu");
        assert_eq!(defaults[1].language, "pt-BR");
        assert!(defaults.iter().all(|v| v.engine == TtsEngineKind::Piper));

        // Paired custom voice + unpaired .onnx (must be ignored).
        std::fs::write(dir.path().join("cadu.onnx"), b"stub").expect("write cadu.onnx");
        std::fs::write(
            dir.path().join("cadu.onnx.json"),
            sample_pt_br_config_json(),
        )
        .expect("write cadu.onnx.json");
        std::fs::write(dir.path().join("orphan.onnx"), b"stub").expect("write orphan.onnx");

        let discovered = engine.list_base_voices();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].id, "cadu");
        assert_eq!(discovered[0].engine, TtsEngineKind::Piper);
        assert_eq!(discovered[0].language, "pt-BR");

        // Cached voice list stays warm until unload(), which invalidates the cache.
        std::fs::write(dir.path().join("faber.onnx"), b"stub").expect("write faber.onnx");
        std::fs::write(
            dir.path().join("faber.onnx.json"),
            sample_pt_br_config_json(),
        )
        .expect("write faber.onnx.json");
        assert_eq!(engine.list_base_voices().len(), 1);
        engine.unload();
        let refreshed = engine.list_base_voices();
        assert_eq!(refreshed.len(), 2);
        assert_eq!(refreshed[0].id, "cadu");
        assert_eq!(refreshed[1].id, "faber");
    }

    #[tokio::test]
    async fn synthesize_returns_model_not_installed_when_files_missing() {
        let dir = tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = PiperTtsEngine::new(dir.path().to_path_buf(), runtime);

        let spec = VoiceSpec::from_base_voice("faber");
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

    #[tokio::test]
    async fn synthesize_rejects_path_traversal_voice_name() {
        let dir = tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = PiperTtsEngine::new(dir.path().to_path_buf(), runtime);

        let mut spec = VoiceSpec::from_base_voice("faber");
        spec.voice = Some("../secret".into());
        let err = engine
            .synthesize(&spec, "Olá", None, None)
            .await
            .expect_err("expected validation error");
        assert!(
            matches!(err, DomainError::Validation(_)),
            "expected Validation error, got {err:?}"
        );
    }
}
