use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Tensor;

use crate::adapters::driven::kokoro_g2p::{
    STYLE_DIM, VoiceBank, base_voices_from_names, infer_language_from_voice_id,
    list_voice_names_from_npz, tokenize_chunks,
};
use crate::adapters::driven::ort_runtime::OrtRuntime;
use crate::adapters::driven::tts_common::{sanitize_pcm_samples, validate_speed};
use crate::application::ports::{SynthesisOutput, TtsEngine};
use crate::domain::error::DomainError;
use crate::domain::voice::{
    BaseVoiceInfo, TtsEngineKind, VoiceBlend, VoiceSpec, blend_vectors, builtin_base_voices,
};

pub const KOKORO_MODEL_ID: &str = "kokoro-82m-onnx";
pub const KOKORO_SAMPLE_RATE: u32 = 24_000;

const KOKORO_ONNX_FILE: &str = "kokoro-v1.0.onnx";
const KOKORO_VOICES_FILE: &str = "voices-v1.0.bin";

#[derive(Debug, Clone)]
struct KokoroInputNames {
    tokens: String,
    style: String,
    speed: String,
}

struct KokoroLoaded {
    session: Session,
    voices: VoiceBank,
    input_names: KokoroInputNames,
}

pub struct KokoroTtsEngine {
    model_dir: PathBuf,
    runtime: OrtRuntime,
    session: Arc<Mutex<Option<KokoroLoaded>>>,
    loaded: Arc<AtomicBool>,
    cached_voice_list: Mutex<Option<Vec<BaseVoiceInfo>>>,
}

impl KokoroTtsEngine {
    pub fn new(model_dir: PathBuf, runtime: OrtRuntime) -> Self {
        Self {
            model_dir,
            runtime,
            session: Arc::new(Mutex::new(None)),
            loaded: Arc::new(AtomicBool::new(false)),
            cached_voice_list: Mutex::new(None),
        }
    }

    fn load_into_slot(
        slot: &mut Option<KokoroLoaded>,
        loaded: &AtomicBool,
        model_dir: &Path,
        runtime: &OrtRuntime,
    ) -> Result<(), DomainError> {
        if slot.is_some() {
            return Ok(());
        }
        let onnx_path = model_dir.join(KOKORO_ONNX_FILE);
        let voices_path = model_dir.join(KOKORO_VOICES_FILE);
        if !onnx_path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Kokoro ONNX model file: {}",
                onnx_path.display()
            )));
        }
        if !voices_path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Kokoro voice bank file: {}",
                voices_path.display()
            )));
        }

        let voices = VoiceBank::from_file(&voices_path)?;
        let session = runtime.load_session(&onnx_path)?;
        let input_names = detect_input_names(&session);
        *slot = Some(KokoroLoaded {
            session,
            voices,
            input_names,
        });
        loaded.store(true, Ordering::Release);
        Ok(())
    }
}

fn detect_input_names(session: &Session) -> KokoroInputNames {
    let names: Vec<&str> = session
        .inputs()
        .iter()
        .map(ort::value::Outlet::name)
        .collect();
    let tokens = names
        .iter()
        .copied()
        .find(|&n| n == "tokens" || n == "input_ids")
        .or_else(|| names.first().copied())
        .unwrap_or("tokens")
        .to_string();
    let style = names
        .iter()
        .copied()
        .find(|&n| n == "style")
        .or_else(|| names.get(1).copied())
        .unwrap_or("style")
        .to_string();
    let speed = names
        .iter()
        .copied()
        .find(|&n| n == "speed")
        .or_else(|| names.get(2).copied())
        .unwrap_or("speed")
        .to_string();
    KokoroInputNames {
        tokens,
        style,
        speed,
    }
}

/// Picks the blend component with the highest weight (first component wins ties) for language
/// inference when no explicit `language_override` is supplied.
fn primary_voice_for_language(blend: &VoiceBlend) -> &str {
    let mut best: Option<(&str, f32)> = None;
    for comp in &blend.components {
        if best.is_none_or(|(_, best_weight)| comp.weight > best_weight) {
            best = Some((comp.voice.as_str(), comp.weight));
        }
    }
    best.map_or("pm_alex", |(voice, _)| voice)
}

fn resolve_synthesis_language(blend: &VoiceBlend, language_override: Option<&str>) -> String {
    language_override
        .map(str::trim)
        .filter(|lang| !lang.is_empty())
        .unwrap_or_else(|| infer_language_from_voice_id(primary_voice_for_language(blend)))
        .to_string()
}

/// Resolves and blends the 256-dim style vector for a chunk of length `token_count`
/// across 1..=4 component voices using the requested blend method (SLERP or linear).
fn resolve_chunk_style(
    voices: &VoiceBank,
    blend: &VoiceBlend,
    token_count: usize,
) -> Result<Vec<f32>, DomainError> {
    let mut items: Vec<(&[f32], f32)> = Vec::with_capacity(blend.components.len());
    for comp in &blend.components {
        let slice = voices.style_vector(&comp.voice, token_count)?;
        items.push((slice, comp.weight));
    }
    blend_vectors(&items, blend.method)
}

fn run_kokoro_chunks(
    loaded: &mut KokoroLoaded,
    blend: &VoiceBlend,
    chunks: Vec<Vec<i64>>,
    speed: f32,
) -> Result<Vec<f32>, DomainError> {
    let KokoroLoaded {
        session,
        voices,
        input_names,
    } = loaded;

    let mut samples = Vec::new();
    for chunk_tokens in chunks {
        let token_len = chunk_tokens.len();
        let style_vec = resolve_chunk_style(voices, blend, token_len)?;

        let tokens_arr = Array2::from_shape_vec((1, token_len), chunk_tokens).map_err(|err| {
            DomainError::Internal(format!("kokoro tokens ndarray shape error: {err}"))
        })?;
        let style_arr = Array2::from_shape_vec((1, STYLE_DIM), style_vec).map_err(|err| {
            DomainError::Internal(format!("kokoro style ndarray shape error: {err}"))
        })?;
        let speed_arr = Array1::from_vec(vec![speed]);

        let tokens_tensor = Tensor::from_array(tokens_arr).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("kokoro tokens tensor creation: {err}"))
        })?;
        let style_tensor = Tensor::from_array(style_arr).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("kokoro style tensor creation: {err}"))
        })?;
        let speed_tensor = Tensor::from_array(speed_arr).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("kokoro speed tensor creation: {err}"))
        })?;

        let inputs = ort::inputs![
            input_names.tokens.as_str() => tokens_tensor,
            input_names.style.as_str() => style_tensor,
            input_names.speed.as_str() => speed_tensor,
        ];
        let outputs = session.run(inputs).map_err(|err| {
            DomainError::RuntimeUnavailable(format!("kokoro ONNX inference failed: {err}"))
        })?;

        let audio_val = outputs
            .get("audio")
            .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
            .ok_or_else(|| {
                DomainError::RuntimeUnavailable("kokoro ONNX session returned no outputs".into())
            })?;
        let (_shape, audio_slice) = audio_val.try_extract_tensor::<f32>().map_err(|err| {
            DomainError::RuntimeUnavailable(format!("kokoro audio tensor extraction failed: {err}"))
        })?;

        samples.extend(sanitize_pcm_samples(audio_slice));
    }

    Ok(samples)
}

#[async_trait]
impl TtsEngine for KokoroTtsEngine {
    fn kind(&self) -> TtsEngineKind {
        TtsEngineKind::Kokoro
    }

    fn model_id(&self) -> &'static str {
        KOKORO_MODEL_ID
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    fn unload(&self) {
        if let Ok(mut guard) = self.session.lock() {
            *guard = None;
            self.loaded.store(false, Ordering::Release);
        } else {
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

        let voices_path = self.model_dir.join(KOKORO_VOICES_FILE);
        if voices_path.exists()
            && let Ok(names) = list_voice_names_from_npz(&voices_path)
        {
            let list = base_voices_from_names(names);
            if let Ok(mut guard) = self.cached_voice_list.lock() {
                *guard = Some(list.clone());
            }
            return list;
        }

        builtin_base_voices()
            .into_iter()
            .filter(|v| v.engine == TtsEngineKind::Kokoro)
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
        let speed = validate_speed(speed_override.unwrap_or(voice.prosody.speed))?;
        let language = resolve_synthesis_language(&blend, language_override);

        let text_owned = text.to_string();
        let session_arc = Arc::clone(&self.session);
        let loaded_flag = Arc::clone(&self.loaded);
        let model_dir = self.model_dir.clone();
        let runtime = self.runtime.clone();

        let samples = tokio::task::spawn_blocking(move || {
            // Run G2P/tokenization before acquiring the ONNX session mutex so espeak-ng/G2P
            // never stalls inference or concurrent status checks.
            let chunks = tokenize_chunks(&text_owned, &language);
            if chunks.is_empty() {
                return Ok(Vec::new());
            }
            let mut guard = session_arc
                .lock()
                .map_err(|_| DomainError::Internal("kokoro session lock poisoned".into()))?;
            Self::load_into_slot(&mut guard, &loaded_flag, &model_dir, &runtime)?;
            let loaded = guard.as_mut().ok_or_else(|| {
                DomainError::Internal("kokoro session unexpectedly unloaded".into())
            })?;
            run_kokoro_chunks(loaded, &blend, chunks, speed)
        })
        .await
        .map_err(|err| DomainError::Internal(format!("kokoro worker task failed: {err}")))??;

        Ok(SynthesisOutput {
            samples,
            sample_rate: KOKORO_SAMPLE_RATE,
        })
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::adapters::driven::kokoro_g2p::test_helpers::build_npz;
    use crate::domain::voice::{BlendComponent, BlendMethod};

    #[test]
    fn slerp_style_slicing_blends_length_indexed_vectors_preserving_energy() {
        let mut voice_a = vec![0.0_f32; 4 * STYLE_DIM];
        let mut voice_b = vec![0.0_f32; 4 * STYLE_DIM];
        // Row index 2 (token_count = 4): orthogonal unit vectors in dims 0 and 1.
        voice_a[2 * STYLE_DIM] = 1.0;
        voice_b[2 * STYLE_DIM + 1] = 1.0;

        let npz = build_npz(&[
            ("pm_alex", &[4, 1, STYLE_DIM], voice_a, false),
            ("pf_dora", &[4, 1, STYLE_DIM], voice_b, false),
        ]);
        let bank = VoiceBank::from_bytes(&npz).expect("parse bank");

        let blend = VoiceBlend {
            method: BlendMethod::Slerp,
            components: vec![
                BlendComponent {
                    voice: "pm_alex".into(),
                    weight: 0.5,
                },
                BlendComponent {
                    voice: "pf_dora".into(),
                    weight: 0.5,
                },
            ],
        };

        let style = resolve_chunk_style(&bank, &blend, 4).expect("resolve slerp style");
        assert_eq!(style.len(), STYLE_DIM);
        let norm: f32 = style.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert!((style[0] - expected).abs() < 1e-4);
        assert!((style[1] - expected).abs() < 1e-4);
    }

    #[test]
    fn list_base_voices_reads_installed_voice_bank_or_falls_back_to_defaults() {
        let dir = tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = KokoroTtsEngine::new(dir.path().to_path_buf(), runtime);

        // Fallback to built-in Kokoro voices when voices-v1.0.bin is absent.
        let defaults = engine.list_base_voices();
        assert_ne!(defaults.len(), 0);
        assert!(defaults.iter().all(|v| v.engine == TtsEngineKind::Kokoro));

        // Once voices-v1.0.bin exists, list_base_voices dynamically discovers its entries.
        let npz = build_npz(&[
            (
                "jf_alpha",
                &[2, 1, STYLE_DIM],
                vec![0.1_f32; 2 * STYLE_DIM],
                false,
            ),
            (
                "pm_santa",
                &[2, STYLE_DIM],
                vec![0.2_f32; 2 * STYLE_DIM],
                true,
            ),
        ]);
        std::fs::write(dir.path().join(KOKORO_VOICES_FILE), npz).expect("write voices.bin");

        let dynamic = engine.list_base_voices();
        assert_eq!(dynamic.len(), 2);
        assert_eq!(dynamic[0].id, "jf_alpha");
        assert_eq!(dynamic[0].language, "ja");
        assert_eq!(dynamic[1].id, "pm_santa");
        assert_eq!(dynamic[1].language, "pt-BR");

        // Unloading invalidates the cached voice list so subsequent changes are picked up.
        let npz2 = build_npz(&[(
            "ff_siwis",
            &[2, STYLE_DIM],
            vec![0.3_f32; 2 * STYLE_DIM],
            false,
        )]);
        std::fs::write(dir.path().join(KOKORO_VOICES_FILE), npz2).expect("overwrite voices.bin");
        assert_eq!(engine.list_base_voices().len(), 2);
        engine.unload();
        let refreshed = engine.list_base_voices();
        assert_eq!(refreshed.len(), 1);
        assert_eq!(refreshed[0].id, "ff_siwis");
        assert_eq!(refreshed[0].language, "fr");
    }

    #[test]
    fn blend_language_inference_uses_highest_weight_component() {
        let blend = VoiceBlend {
            method: BlendMethod::Slerp,
            components: vec![
                BlendComponent {
                    voice: "af_heart".into(),
                    weight: 0.2,
                },
                BlendComponent {
                    voice: "pm_alex".into(),
                    weight: 0.8,
                },
            ],
        };
        assert_eq!(resolve_synthesis_language(&blend, None), "pt-BR");
        assert_eq!(resolve_synthesis_language(&blend, Some("  ")), "pt-BR");
        assert_eq!(resolve_synthesis_language(&blend, Some("fr")), "fr");

        let tie_blend = VoiceBlend {
            method: BlendMethod::Linear,
            components: vec![
                BlendComponent {
                    voice: "jf_alpha".into(),
                    weight: 0.5,
                },
                BlendComponent {
                    voice: "pm_alex".into(),
                    weight: 0.5,
                },
            ],
        };
        assert_eq!(resolve_synthesis_language(&tie_blend, None), "ja");
    }

    #[test]
    fn is_loaded_is_lock_free_while_session_mutex_is_held() {
        let dir = tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = KokoroTtsEngine::new(dir.path().to_path_buf(), runtime);

        // Hold the session mutex on the current thread; if `is_loaded()` attempted to lock the
        // mutex, this call would deadlock immediately.
        let _guard = engine.session.lock().expect("lock session");
        assert!(!engine.is_loaded());

        engine.loaded.store(true, Ordering::Release);
        assert!(engine.is_loaded());
    }

    #[tokio::test]
    async fn synthesize_returns_model_not_installed_when_files_missing() {
        let dir = tempdir().expect("tempdir");
        let runtime = OrtRuntime::new(1, None);
        let engine = KokoroTtsEngine::new(dir.path().to_path_buf(), runtime);

        let spec = VoiceSpec::from_base_voice("pm_alex");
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
