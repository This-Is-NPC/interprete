mod bundle;
mod onnx_state;
mod pipeline;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use ndarray::Array3;
use ort::session::Session;
use sha2::{Digest, Sha256};

use self::bundle::{
    PocketBundleConfig, compute_frames_after_eos, encode_chunk_bounded, infer_bundle_language,
    infer_discovered_voice_language, load_bos_before_voice, load_bundle_config,
    prepend_bos_to_speaker_embeddings,
};
use self::pipeline::{
    FLOW_MATCHING_STEPS, FlowLmFlowPlan, FlowLmMainPlan, FlowTimeStep, MimiDecoderPlan,
    decode_precomputed_latents, generate_latent_frames, inspect_flow_lm_flow, inspect_flow_lm_main,
    inspect_mimi_decoder, precompute_flow_time_steps, run_mimi_decoder, run_mimi_encoder,
    run_text_conditioner,
};
use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::adapters::driven::pocket_tokenizer::PocketTokenizer;
use crate::adapters::driven::tts_common::{validate_speed, validate_voice_name};
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::audio::{
    TTS_SAMPLE_RATE, resample_mono, time_scale_wsola, validate_reference_wav,
};
use crate::domain::error::DomainError;
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind, VoiceSpec, builtin_base_voices};

pub const POCKET_TTS_MODEL_ID: &str = "pocket-tts-onnx";
pub const MAX_REFERENCE_AUDIO_BYTES: usize = 5 * 1024 * 1024;
pub const MIN_REFERENCE_AUDIO_SECS: f32 = 1.0;
pub const MAX_REFERENCE_AUDIO_SECS: f32 = 30.0;

const DEFAULT_MAX_SPEAKER_CACHE_ENTRIES: usize = 32;
const INTER_CHUNK_SILENCE_SAMPLES: usize = 2_880;

struct PocketStatic {
    bundle: PocketBundleConfig,
    bos_before_voice: Option<Array3<f32>>,
    tokenizer: PocketTokenizer,
    flow_main_plan: FlowLmMainPlan,
    flow_net_plan: FlowLmFlowPlan,
    mimi_decoder_plan: MimiDecoderPlan,
    flow_time_steps: [FlowTimeStep; FLOW_MATCHING_STEPS],
}

struct PocketSessions {
    mimi_encoder: Mutex<Session>,
    text_conditioner: Mutex<Session>,
    flow_lm_main: Mutex<Session>,
    flow_lm_flow: Mutex<Session>,
    mimi_decoder: Mutex<Session>,
}

struct PocketLoaded {
    meta: Arc<PocketStatic>,
    sessions: Arc<PocketSessions>,
}

/// Bounded in-memory LRU cache of Mimi speaker conditioning tensors (with `bos_before_voice`
/// already prepended) for **built-in** `model_dir` voices only, keyed by SHA-256 of raw file bytes.
///
/// Inline user-supplied `reference_audio_b64` biometric embeddings are NEVER inserted into this
/// cache so voice cloning remains strictly stateless across requests. Never persisted to disk;
/// cleared completely on `unload()`.
#[derive(Debug)]
struct SpeakerEmbeddingCache {
    max_entries: usize,
    entries: HashMap<[u8; 32], Arc<Array3<f32>>>,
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

    fn get(&mut self, key: &[u8; 32]) -> Option<Arc<Array3<f32>>> {
        let tensor = Arc::clone(self.entries.get(key)?);
        self.touch(key);
        Some(tensor)
    }

    fn insert(&mut self, key: [u8; 32], tensor: Arc<Array3<f32>>) {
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
    state: Arc<Mutex<Option<Arc<PocketLoaded>>>>,
    loaded: Arc<AtomicBool>,
    speaker_cache: Arc<Mutex<SpeakerEmbeddingCache>>,
    cached_voice_list: Mutex<Option<Vec<BaseVoiceInfo>>>,
}

impl PocketTtsEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            state: Arc::new(Mutex::new(None)),
            loaded: Arc::new(AtomicBool::new(false)),
            speaker_cache: Arc::new(Mutex::new(SpeakerEmbeddingCache::new(
                DEFAULT_MAX_SPEAKER_CACHE_ENTRIES,
            ))),
            cached_voice_list: Mutex::new(None),
        }
    }

    #[cfg(test)]
    fn with_cache_capacity(model_dir: PathBuf, runtime: OrtRuntime, capacity: usize) -> Self {
        Self {
            model_dir,
            runtime,
            state: Arc::new(Mutex::new(None)),
            loaded: Arc::new(AtomicBool::new(false)),
            speaker_cache: Arc::new(Mutex::new(SpeakerEmbeddingCache::new(capacity))),
            cached_voice_list: Mutex::new(None),
        }
    }

    #[cfg(test)]
    fn cached_speaker_count(&self) -> usize {
        self.speaker_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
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
        self.loaded.load(Ordering::Acquire)
    }

    fn unload(&self) {
        self.loaded.store(false, Ordering::Release);
        *self.state.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.speaker_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        *self
            .cached_voice_list
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
        let mut cache_guard = self
            .cached_voice_list
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(cached) = cache_guard.as_ref() {
            return cached.clone();
        }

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
                        && validate_voice_name(stem).is_ok()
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
        *cache_guard = Some(voices.clone());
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

        let speed = validate_speed(speed_override.unwrap_or(voice.prosody.speed))?;

        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();
        let state = Arc::clone(&self.state);
        let loaded_flag = Arc::clone(&self.loaded);
        let speaker_cache = Arc::clone(&self.speaker_cache);
        let voice_owned = voice.clone();
        let text_owned = trimmed.to_string();

        tokio::task::spawn_blocking(move || {
            run_synthesis_blocking(
                &model_dir,
                &runtime,
                &state,
                &loaded_flag,
                &speaker_cache,
                &voice_owned,
                &text_owned,
                speed,
            )
        })
        .await
        .map_err(|err| DomainError::Internal(format!("pocket_tts worker join error: {err}")))?
    }
}

#[allow(clippy::too_many_arguments)]
fn run_synthesis_blocking(
    model_dir: &Path,
    runtime: &OrtRuntime,
    state: &Arc<Mutex<Option<Arc<PocketLoaded>>>>,
    loaded_flag: &Arc<AtomicBool>,
    speaker_cache: &Arc<Mutex<SpeakerEmbeddingCache>>,
    voice: &VoiceSpec,
    text: &str,
    speed: f32,
) -> Result<SynthesisOutput, DomainError> {
    // Validate and decode inline reference audio or built-in voice ID BEFORE loading ONNX
    // sessions so 400 validation errors fail fast without touching ONNX models, while keeping
    // heavy base64 decoding + Rubato resampling off Tokio async worker threads.
    let prepared_voice = prepare_voice_input(voice)?;

    let loaded = get_or_load_pocket(model_dir, runtime, state, loaded_flag)?;

    // Resolve built-in voice assets and tokenize text outside all ONNX session locks.
    let voice_source = resolve_voice_source(model_dir, prepared_voice)?;
    let token_chunks = encode_chunk_bounded(&loaded.meta.tokenizer, text, &loaded.meta.bundle);

    let speaker_prompt = compute_or_get_speaker_prompt(
        &loaded.sessions.mimi_encoder,
        speaker_cache,
        voice_source,
        loaded.meta.flow_main_plan.embed_dim,
        loaded.meta.bos_before_voice.as_ref(),
    )?;

    let mut pcm = Vec::new();
    let mut rng = rand::rng();

    for (chunk_idx, (chunk_text, token_ids)) in token_chunks.iter().enumerate() {
        if token_ids.is_empty() {
            continue;
        }

        let effective_frames_after_eos = compute_frames_after_eos(
            chunk_text,
            loaded.meta.bundle.model_recommended_frames_after_eos,
        );

        let text_embeddings = {
            let mut text_cond = loaded.sessions.text_conditioner.lock().map_err(|_| {
                DomainError::Internal("pocket_tts text_conditioner lock poisoned".into())
            })?;
            run_text_conditioner(&mut text_cond, token_ids)?
        };

        let latents = {
            // Canonical lock order: flow_lm_main -> flow_lm_flow.
            let mut flow_main = loaded.sessions.flow_lm_main.lock().map_err(|_| {
                DomainError::Internal("pocket_tts flow_lm_main lock poisoned".into())
            })?;
            let mut flow_net = loaded.sessions.flow_lm_flow.lock().map_err(|_| {
                DomainError::Internal("pocket_tts flow_lm_flow lock poisoned".into())
            })?;
            generate_latent_frames(
                &mut flow_main,
                &mut flow_net,
                &loaded.meta.flow_main_plan,
                &loaded.meta.flow_net_plan,
                &loaded.meta.flow_time_steps,
                &loaded.meta.bundle.flow_lm_state_manifest,
                &speaker_prompt,
                &text_embeddings,
                effective_frames_after_eos,
                &mut rng,
            )?
        };

        if latents.is_empty() {
            continue;
        }

        let chunk_pcm = {
            let mut mimi_dec = loaded.sessions.mimi_decoder.lock().map_err(|_| {
                DomainError::Internal("pocket_tts mimi_decoder lock poisoned".into())
            })?;
            run_mimi_decoder(
                &mut mimi_dec,
                &loaded.meta.mimi_decoder_plan,
                &latents,
                loaded.meta.flow_main_plan.latent_dim,
                &loaded.meta.bundle.mimi_state_manifest,
            )?
        };

        if chunk_idx > 0 && !pcm.is_empty() && !chunk_pcm.is_empty() {
            pcm.resize(pcm.len() + INTER_CHUNK_SILENCE_SAMPLES, 0.0);
        }
        pcm.extend_from_slice(&chunk_pcm);
    }

    // Run WSOLA outside all ONNX session locks.
    if (speed - 1.0).abs() > 1e-3 && !pcm.is_empty() {
        pcm = time_scale_wsola(&pcm, speed, TTS_SAMPLE_RATE);
    }

    Ok(SynthesisOutput {
        samples: pcm,
        sample_rate: TTS_SAMPLE_RATE,
    })
}

fn get_or_load_pocket(
    model_dir: &Path,
    runtime: &OrtRuntime,
    state: &Arc<Mutex<Option<Arc<PocketLoaded>>>>,
    loaded_flag: &Arc<AtomicBool>,
) -> Result<Arc<PocketLoaded>, DomainError> {
    let mut guard = state
        .lock()
        .map_err(|_| DomainError::Internal("pocket_tts session lock poisoned".into()))?;
    if let Some(existing) = guard.as_ref() {
        return Ok(Arc::clone(existing));
    }
    let loaded = Arc::new(load_pocket_sessions(model_dir, runtime)?);
    *guard = Some(Arc::clone(&loaded));
    loaded_flag.store(true, Ordering::Release);
    Ok(loaded)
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

    let flow_main_plan = inspect_flow_lm_main(&flow_lm_main, &bundle.flow_lm_state_manifest)?;
    let flow_net_plan = inspect_flow_lm_flow(&flow_lm_flow)?;
    let mimi_decoder_plan = inspect_mimi_decoder(
        &mimi_decoder,
        flow_main_plan.latent_dim,
        &bundle.mimi_state_manifest,
    )?;
    let flow_time_steps = precompute_flow_time_steps(&flow_net_plan)?;

    Ok(PocketLoaded {
        meta: Arc::new(PocketStatic {
            bundle,
            bos_before_voice,
            tokenizer,
            flow_main_plan,
            flow_net_plan,
            mimi_decoder_plan,
            flow_time_steps,
        }),
        sessions: Arc::new(PocketSessions {
            mimi_encoder: Mutex::new(mimi_encoder),
            text_conditioner: Mutex::new(text_conditioner),
            flow_lm_main: Mutex::new(flow_lm_main),
            flow_lm_flow: Mutex::new(flow_lm_flow),
            mimi_decoder: Mutex::new(mimi_decoder),
        }),
    })
}

enum PreparedVoiceInput {
    /// Ephemeral inline user-supplied reference clip; never cached globally.
    InlinePcm24k(Vec<f32>),
    /// Built-in voice identifier in `model_dir`; eligible for read-only cache.
    BuiltinVoiceId(String),
}

enum ResolvedVoiceSource {
    /// Ephemeral inline 24 kHz mono reference clip (never cached).
    InlineAudioPcm24k(Vec<f32>),
    /// Built-in 24 kHz mono reference clip from `model_dir` with its SHA-256 content hash.
    BuiltinAudioPcm24k { sha256: [u8; 32], samples: Vec<f32> },
    /// Precomputed speaker conditioning tensor read-only from `model_dir` (`.bin`).
    BuiltinPrecomputedLatents { sha256: [u8; 32], bytes: Vec<u8> },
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
        let (_sha256, samples) = decode_and_validate_reference_b64(ref_b64)?;
        return Ok(PreparedVoiceInput::InlinePcm24k(samples));
    }

    let voice_id = voice.voice.as_deref().ok_or_else(|| {
        DomainError::Validation(
            "pocket_tts voice spec requires 'reference_audio_b64' or 'voice'".into(),
        )
    })?;

    validate_voice_name(voice_id)?;
    Ok(PreparedVoiceInput::BuiltinVoiceId(voice_id.to_string()))
}

fn resolve_voice_source(
    model_dir: &Path,
    prepared: PreparedVoiceInput,
) -> Result<ResolvedVoiceSource, DomainError> {
    let voice_id = match prepared {
        PreparedVoiceInput::InlinePcm24k(samples) => {
            return Ok(ResolvedVoiceSource::InlineAudioPcm24k(samples));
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
            return Ok(ResolvedVoiceSource::BuiltinAudioPcm24k {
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
            return Ok(ResolvedVoiceSource::BuiltinPrecomputedLatents { sha256, bytes });
        }
    }

    Err(DomainError::NotFound(format!(
        "pocket_tts base voice '{voice_id}' not found in model directory; supply 'default_pt' or inline 'reference_audio_b64' for zero-shot cloning"
    )))
}

fn compute_or_get_speaker_prompt(
    mimi_encoder: &Mutex<Session>,
    speaker_cache: &Arc<Mutex<SpeakerEmbeddingCache>>,
    source: ResolvedVoiceSource,
    expected_embed_dim: usize,
    bos_before_voice: Option<&Array3<f32>>,
) -> Result<Arc<Array3<f32>>, DomainError> {
    compute_or_get_speaker_prompt_with(
        speaker_cache,
        source,
        expected_embed_dim,
        bos_before_voice,
        |samples| {
            let mut enc = mimi_encoder.lock().map_err(|_| {
                DomainError::Internal("pocket_tts mimi_encoder lock poisoned".into())
            })?;
            run_mimi_encoder(&mut enc, samples, expected_embed_dim)
        },
    )
}

fn compute_or_get_speaker_prompt_with<F>(
    speaker_cache: &Arc<Mutex<SpeakerEmbeddingCache>>,
    source: ResolvedVoiceSource,
    expected_embed_dim: usize,
    bos_before_voice: Option<&Array3<f32>>,
    encode_audio: F,
) -> Result<Arc<Array3<f32>>, DomainError>
where
    F: FnOnce(&[f32]) -> Result<Array3<f32>, DomainError>,
{
    let finalize_prompt = |raw: Array3<f32>| -> Result<Arc<Array3<f32>>, DomainError> {
        let combined = if let Some(bos) = bos_before_voice {
            prepend_bos_to_speaker_embeddings(bos, &raw)?
        } else {
            raw
        };
        Ok(Arc::new(combined))
    };

    match source {
        // Inline user-supplied reference audio is strictly ephemeral and never enters the global cache.
        ResolvedVoiceSource::InlineAudioPcm24k(samples) => {
            let raw = encode_audio(&samples)?;
            finalize_prompt(raw)
        }
        ResolvedVoiceSource::BuiltinAudioPcm24k { sha256, samples } => {
            if let Some(hit) = speaker_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&sha256)
            {
                return Ok(hit);
            }
            let raw = encode_audio(&samples)?;
            let prompt = finalize_prompt(raw)?;
            speaker_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(sha256, Arc::clone(&prompt));
            Ok(prompt)
        }
        ResolvedVoiceSource::BuiltinPrecomputedLatents { sha256, bytes } => {
            if let Some(hit) = speaker_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&sha256)
            {
                return Ok(hit);
            }
            let raw = decode_precomputed_latents(&bytes, expected_embed_dim)?;
            let prompt = finalize_prompt(raw)?;
            speaker_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(sha256, Arc::clone(&prompt));
            Ok(prompt)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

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
            cache.insert(key1, Arc::new(Array3::from_elem((1, 4, 8), 1.0)));
            cache.insert(key2, Arc::new(Array3::from_elem((1, 4, 8), 2.0)));
            // Touch key1 so key2 becomes LRU.
            let hit1 = cache.get(&key1).unwrap();
            assert!((hit1[[0, 0, 0]] - 1.0).abs() < f32::EPSILON);

            // Inserting key3 evicts key2 while preserving key1.
            cache.insert(key3, Arc::new(Array3::from_elem((1, 4, 8), 3.0)));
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

    #[test]
    fn builtin_voice_cached_as_arc_with_bos_while_inline_reference_never_cached() {
        let cache = Arc::new(Mutex::new(SpeakerEmbeddingCache::new(8)));
        let bos = Array3::from_shape_vec((1, 1, 4), vec![9.0, 8.0, 7.0, 6.0]).unwrap();

        // Inline reference audio must NOT be retained in the global cache.
        let mut encode_calls = 0usize;
        let inline_prompt = compute_or_get_speaker_prompt_with(
            &cache,
            ResolvedVoiceSource::InlineAudioPcm24k(vec![0.1, 0.2]),
            4,
            Some(&bos),
            |_| {
                encode_calls += 1;
                Ok(Array3::from_shape_vec((1, 1, 4), vec![1.0, 2.0, 3.0, 4.0]).unwrap())
            },
        )
        .unwrap();
        assert_eq!(encode_calls, 1);
        assert_eq!(inline_prompt.shape(), &[1, 2, 4]);
        assert_eq!(cache.lock().unwrap().len(), 0);

        // Built-in voice IS cached as Arc with BOS already prepended; second lookup hits O(1).
        let builtin_sha: [u8; 32] = Sha256::digest(b"default_pt.wav").into();
        let first = compute_or_get_speaker_prompt_with(
            &cache,
            ResolvedVoiceSource::BuiltinAudioPcm24k {
                sha256: builtin_sha,
                samples: vec![0.3, 0.4],
            },
            4,
            Some(&bos),
            |_| {
                encode_calls += 1;
                Ok(Array3::from_shape_vec((1, 1, 4), vec![5.0, 6.0, 7.0, 8.0]).unwrap())
            },
        )
        .unwrap();
        assert_eq!(encode_calls, 2);
        assert_eq!(cache.lock().unwrap().len(), 1);
        assert_eq!(first.shape(), &[1, 2, 4]);
        assert_eq!(
            first.as_slice().unwrap(),
            &[9.0, 8.0, 7.0, 6.0, 5.0, 6.0, 7.0, 8.0]
        );

        let second = compute_or_get_speaker_prompt_with(
            &cache,
            ResolvedVoiceSource::BuiltinAudioPcm24k {
                sha256: builtin_sha,
                samples: vec![0.3, 0.4],
            },
            4,
            Some(&bos),
            |_| {
                encode_calls += 1;
                panic!("encoder should not be invoked on built-in cache hit");
            },
        )
        .unwrap();
        assert_eq!(encode_calls, 2);
        assert!(
            Arc::ptr_eq(&first, &second),
            "cache hit must return zero-copy Arc clone"
        );
    }

    #[test]
    fn is_loaded_is_lock_free_while_state_mutex_held() {
        let tmp = tempfile::tempdir().unwrap();
        let runtime = OrtRuntime::new(1, None);
        let engine = PocketTtsEngine::new(tmp.path().to_path_buf(), runtime);

        // Hold the state mutex on this thread; calling is_loaded() must NOT deadlock.
        let _guard = engine.state.lock().unwrap();
        assert!(!engine.is_loaded());
        engine.loaded.store(true, Ordering::Release);
        assert!(engine.is_loaded());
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

        // Path traversal attempt in voice name is rejected with Validation before model load.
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
    fn resolve_default_pt_wav_in_model_dir_read_only_and_voice_list_cache_invalidation() {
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

        // Adding a new voice file does not change cached list until unload() invalidates it.
        std::fs::write(tmp.path().join("extra_pt.wav"), &wav_bytes).unwrap();
        assert!(!engine.list_base_voices().iter().any(|v| v.id == "extra_pt"));
        engine.unload();
        assert!(engine.list_base_voices().iter().any(|v| v.id == "extra_pt"));
        std::fs::remove_file(tmp.path().join("extra_pt.wav")).unwrap();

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
            ResolvedVoiceSource::BuiltinAudioPcm24k { sha256, samples } => {
                assert_eq!(sha256, expected_sha);
                assert!((samples.len() as i32 - 36_000).abs() <= 32);
            }
            _ => {
                panic!("expected BuiltinAudioPcm24k for default_pt.wav, got different variant");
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
}
