use serde::{Deserialize, Serialize};

use crate::domain::error::DomainError;

pub const MIN_SPEED: f32 = 0.50;
pub const MAX_SPEED: f32 = 2.00;
pub const MIN_GAIN_DB: f32 = -12.0;
pub const MAX_GAIN_DB: f32 = 12.0;
pub const MAX_BLEND_COMPONENTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TtsEngineKind {
    #[default]
    Supertonic,
    Kokoro,
    PocketTts,
    Piper,
}

impl TtsEngineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supertonic => "supertonic",
            Self::Kokoro => "kokoro",
            Self::PocketTts => "pocket_tts",
            Self::Piper => "piper",
        }
    }

    pub const fn native_sample_rate(self) -> u32 {
        match self {
            Self::Supertonic => 44_100,
            Self::Piper => 22_050,
            Self::Kokoro | Self::PocketTts => 24_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BlendMethod {
    #[default]
    Slerp,
    Linear,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlendComponent {
    pub voice: String,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceBlend {
    #[serde(default)]
    pub method: BlendMethod,
    pub components: Vec<BlendComponent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProsodyConfig {
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub gain_db: f32,
}

const fn default_speed() -> f32 {
    1.0
}

impl Default for ProsodyConfig {
    fn default() -> Self {
        Self {
            speed: default_speed(),
            gain_db: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FxProfile {
    #[default]
    None,
    CodecSubtle,
    CodecTactical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FxConfig {
    #[serde(default)]
    pub profile: FxProfile,
}

/// Stateless voice specification supplied inline on each synthesis request or realtime session.
/// Intérprete never persists voice presets on disk; consumers store presets and send specs here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceSpec {
    #[serde(default)]
    pub engine: TtsEngineKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<VoiceBlend>,
    /// Inline base64-encoded WAV reference clip for zero-shot Pocket TTS cloning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_audio_b64: Option<String>,
    #[serde(default)]
    pub prosody: ProsodyConfig,
    #[serde(default)]
    pub fx: FxConfig,
}

impl Default for VoiceSpec {
    fn default() -> Self {
        Self::from_base_voice("M1")
    }
}

impl VoiceSpec {
    pub fn from_base_voice(voice_id: impl Into<String>) -> Self {
        let id = voice_id.into();
        let engine = infer_engine_from_voice_id(&id);
        Self {
            engine,
            voice: Some(id),
            blend: None,
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        }
    }

    /// Resolves effective blend components from either explicit `blend` or single `voice`.
    pub fn resolved_blend(&self) -> Result<VoiceBlend, DomainError> {
        if let Some(blend) = &self.blend {
            return Ok(blend.clone());
        }
        if let Some(voice) = &self.voice {
            return Ok(VoiceBlend {
                method: BlendMethod::Slerp,
                components: vec![BlendComponent {
                    voice: voice.clone(),
                    weight: 1.0,
                }],
            });
        }
        Err(DomainError::Validation(format!(
            "{} voice specification requires either 'voice' or 'blend'",
            self.engine.as_str()
        )))
    }

    pub fn validate(&self) -> Result<(), DomainError> {
        if !self.prosody.speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&self.prosody.speed)
        {
            return Err(DomainError::Validation(format!(
                "prosody.speed must be within {MIN_SPEED}..={MAX_SPEED}"
            )));
        }

        if !self.prosody.gain_db.is_finite()
            || !(MIN_GAIN_DB..=MAX_GAIN_DB).contains(&self.prosody.gain_db)
        {
            return Err(DomainError::Validation(format!(
                "prosody.gain_db must be within {MIN_GAIN_DB}..={MAX_GAIN_DB}"
            )));
        }

        if let Some(voice) = &self.voice
            && voice.trim().is_empty()
        {
            return Err(DomainError::Validation("voice name cannot be empty".into()));
        }

        if let Some(ref_audio) = &self.reference_audio_b64
            && ref_audio.trim().is_empty()
        {
            return Err(DomainError::Validation(
                "reference_audio_b64 cannot be empty".into(),
            ));
        }

        if let Some(blend) = &self.blend {
            if blend.components.is_empty() || blend.components.len() > MAX_BLEND_COMPONENTS {
                return Err(DomainError::Validation(format!(
                    "blend.components must contain 1..={MAX_BLEND_COMPONENTS} voices"
                )));
            }
            for comp in &blend.components {
                if comp.voice.trim().is_empty() {
                    return Err(DomainError::Validation(
                        "blend component voice cannot be empty".into(),
                    ));
                }
                if !comp.weight.is_finite() || comp.weight <= 0.0 {
                    return Err(DomainError::Validation(
                        "blend component weight must be a finite positive number".into(),
                    ));
                }
            }
        }

        match self.engine {
            TtsEngineKind::Supertonic | TtsEngineKind::Kokoro => {
                if self.reference_audio_b64.is_some() {
                    return Err(DomainError::Validation(format!(
                        "{} voice spec does not support 'reference_audio_b64'",
                        self.engine.as_str()
                    )));
                }
                if self.voice.is_none() && self.blend.is_none() {
                    return Err(DomainError::Validation(format!(
                        "{} voice spec requires 'voice' or 'blend'",
                        self.engine.as_str()
                    )));
                }
            }
            TtsEngineKind::PocketTts => {
                if self.blend.is_some() {
                    return Err(DomainError::Validation(
                        "pocket_tts voice spec does not support 'blend'".into(),
                    ));
                }
                if self.reference_audio_b64.is_none() && self.voice.is_none() {
                    return Err(DomainError::Validation(
                        "pocket_tts voice spec requires 'reference_audio_b64' or 'voice'".into(),
                    ));
                }
            }
            TtsEngineKind::Piper => {
                if self.blend.is_some() || self.reference_audio_b64.is_some() {
                    return Err(DomainError::Validation(
                        "piper voice spec does not support 'blend' or 'reference_audio_b64'".into(),
                    ));
                }
            }
        }

        Ok(())
    }
}

/// Accepts either an OpenAI-compatible base voice string (`"pm_alex"`) or an inline `VoiceSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VoiceInput {
    Name(String),
    Spec(Box<VoiceSpec>),
}

impl VoiceInput {
    pub fn into_spec(self) -> VoiceSpec {
        match self {
            Self::Name(name) => VoiceSpec::from_base_voice(name),
            Self::Spec(spec) => *spec,
        }
    }
}

/// Read-only descriptor of an engine's built-in base voice exposed by `GET /v1/voices`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseVoiceInfo {
    pub id: String,
    pub engine: TtsEngineKind,
    pub language: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct VoiceFilter {
    pub language: Option<String>,
    pub engine: Option<TtsEngineKind>,
}

impl BaseVoiceInfo {
    pub fn matches_filter(&self, filter: &VoiceFilter) -> bool {
        if let Some(lang) = &filter.language
            && !self.language.eq_ignore_ascii_case(lang)
        {
            return false;
        }
        if let Some(engine) = filter.engine
            && self.engine != engine
        {
            return false;
        }
        true
    }
}

/// Blends 1..=4 voice style vectors using either normalized Linear interpolation
/// or multi-component Spherical Linear Interpolation (SLERP) to preserve vocal energy.
pub fn blend_vectors(
    items: &[(&[f32], f32)],
    method: BlendMethod,
) -> Result<Vec<f32>, DomainError> {
    if items.is_empty() || items.len() > MAX_BLEND_COMPONENTS {
        return Err(DomainError::Validation(format!(
            "blend requires 1..={MAX_BLEND_COMPONENTS} vectors"
        )));
    }
    let dim = items[0].0.len();
    if dim == 0 {
        return Err(DomainError::Validation(
            "voice embedding dimension cannot be zero".into(),
        ));
    }
    let mut total_weight = 0.0_f32;
    for (vec, weight) in items {
        if vec.len() != dim {
            return Err(DomainError::Validation(
                "all blended voice vectors must share the same dimension".into(),
            ));
        }
        if !weight.is_finite() || *weight <= 0.0 {
            return Err(DomainError::Validation(
                "blend weights must be positive finite values".into(),
            ));
        }
        total_weight += *weight;
    }

    if items.len() == 1 {
        return Ok(items[0].0.to_vec());
    }

    match method {
        BlendMethod::Linear => {
            let mut out = vec![0.0_f32; dim];
            for (vec, weight) in items {
                let w = *weight / total_weight;
                for (dst, src) in out.iter_mut().zip(vec.iter()) {
                    *dst += *src * w;
                }
            }
            Ok(out)
        }
        BlendMethod::Slerp => {
            let mut acc = items[0].0.to_vec();
            let mut acc_weight = items[0].1;
            for (vec, weight) in &items[1..] {
                let t = *weight / (acc_weight + *weight);
                acc = slerp_pair(&acc, vec, t);
                acc_weight += *weight;
            }
            Ok(acc)
        }
    }
}

fn slerp_pair(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    let norm_a = l2_norm(a);
    let norm_b = l2_norm(b);
    if norm_a <= f32::EPSILON || norm_b <= f32::EPSILON {
        return a
            .iter()
            .zip(b)
            .map(|(x, y)| x * (1.0 - t) + y * t)
            .collect();
    }

    let dot: f32 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x / norm_a) * (y / norm_b))
        .sum();
    let cos_omega = dot.clamp(-1.0, 1.0);
    let target_norm = norm_a * (1.0 - t) + norm_b * t;

    let omega = cos_omega.acos();
    let sin_omega = omega.sin();

    if cos_omega > 0.9995 || cos_omega < -0.9995 || sin_omega.abs() < 1e-4 {
        if cos_omega < 0.0 && a.len() >= 2 {
            // Anti-parallel vectors: rotate smoothly along a deterministic great circle.
            let mut min_idx = 0;
            let mut min_abs = f32::INFINITY;
            for (i, &x) in a.iter().enumerate() {
                let abs_u = (x / norm_a).abs();
                if abs_u < min_abs {
                    min_abs = abs_u;
                    min_idx = i;
                }
            }
            let ua_k = a[min_idx] / norm_a;
            let mut ortho: Vec<f32> = a
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let e = if i == min_idx { 1.0 } else { 0.0 };
                    e - ua_k * (x / norm_a)
                })
                .collect();
            let ortho_norm = l2_norm(&ortho).max(f32::EPSILON);
            for v in &mut ortho {
                *v /= ortho_norm;
            }
            let angle = std::f32::consts::PI * t;
            let (sin_a, cos_a) = angle.sin_cos();
            return a
                .iter()
                .zip(&ortho)
                .map(|(&x, &p)| ((x / norm_a) * cos_a + p * sin_a) * target_norm)
                .collect();
        }

        let mut out: Vec<f32> = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x / norm_a) * (1.0 - t) + (y / norm_b) * t)
            .collect();
        let n = l2_norm(&out);
        if n > 1e-6 {
            for v in &mut out {
                *v = (*v / n) * target_norm;
            }
        }
        return out;
    }

    let s0 = ((1.0 - t) * omega).sin() / sin_omega;
    let s1 = (t * omega).sin() / sin_omega;

    a.iter()
        .zip(b)
        .map(|(x, y)| ((x / norm_a) * s0 + (y / norm_b) * s1) * target_norm)
        .collect()
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Infers the default TTS engine when a caller sends a bare OpenAI-compatible voice string.
pub fn infer_engine_from_voice_id(id: &str) -> TtsEngineKind {
    match id {
        "F1" | "F2" | "F3" | "F4" | "F5" | "M1" | "M2" | "M3" | "M4" | "M5" => {
            TtsEngineKind::Supertonic
        }
        "faber" | "cadu" => TtsEngineKind::Piper,
        "default_pt" | "alba" | "announcer" | "clara" | "sofia" | "helena" | "luiza" | "bruno"
        | "rafael" | "diego" | "azelma" | "cosette" | "eponine" | "fantine" | "javert" | "jean"
        | "marius" => TtsEngineKind::PocketTts,
        _ => TtsEngineKind::Kokoro,
    }
}

/// Curated list of built-in base voice identifiers across supported TTS engines (read-only metadata).
pub fn builtin_base_voices() -> Vec<BaseVoiceInfo> {
    let mut voices = Vec::new();
    for id in ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"] {
        voices.push(BaseVoiceInfo {
            id: id.into(),
            engine: TtsEngineKind::Supertonic,
            language: "pt-BR".into(),
        });
    }
    for id in [
        "default_pt",
        "alba",
        "announcer",
        "clara",
        "sofia",
        "helena",
        "luiza",
        "bruno",
        "rafael",
        "diego",
    ] {
        voices.push(BaseVoiceInfo {
            id: id.into(),
            engine: TtsEngineKind::PocketTts,
            language: "pt-BR".into(),
        });
    }
    voices.extend([
        BaseVoiceInfo {
            id: "faber".into(),
            engine: TtsEngineKind::Piper,
            language: "pt-BR".into(),
        },
        BaseVoiceInfo {
            id: "cadu".into(),
            engine: TtsEngineKind::Piper,
            language: "pt-BR".into(),
        },
        BaseVoiceInfo {
            id: "pm_alex".into(),
            engine: TtsEngineKind::Kokoro,
            language: "pt-BR".into(),
        },
        BaseVoiceInfo {
            id: "pf_dora".into(),
            engine: TtsEngineKind::Kokoro,
            language: "pt-BR".into(),
        },
        BaseVoiceInfo {
            id: "pm_santa".into(),
            engine: TtsEngineKind::Kokoro,
            language: "pt-BR".into(),
        },
        BaseVoiceInfo {
            id: "am_michael".into(),
            engine: TtsEngineKind::Kokoro,
            language: "en-US".into(),
        },
        BaseVoiceInfo {
            id: "af_heart".into(),
            engine: TtsEngineKind::Kokoro,
            language: "en-US".into(),
        },
    ]);
    voices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slerp_preserves_norm_on_orthogonal_vectors() {
        let a = [1.0_f32, 0.0, 0.0];
        let b = [0.0_f32, 1.0, 0.0];
        let blended = blend_vectors(&[(&a, 0.5), (&b, 0.5)], BlendMethod::Slerp).unwrap();
        let norm = l2_norm(&blended);
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        assert!((blended[0] - blended[1]).abs() < 1e-4);
    }

    #[test]
    fn linear_blend_computes_weighted_average() {
        let a = [2.0_f32, 0.0];
        let b = [0.0_f32, 4.0];
        let blended = blend_vectors(&[(&a, 0.75), (&b, 0.25)], BlendMethod::Linear).unwrap();
        assert!((blended[0] - 1.5).abs() < 1e-5);
        assert!((blended[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn voice_spec_validates_bounds_and_deserializes_name_or_spec() {
        let name_input: VoiceInput = serde_json::from_str("\"pm_alex\"").unwrap();
        let spec = name_input.into_spec();
        assert!(spec.validate().is_ok());

        let mut bad = spec;
        bad.prosody.speed = 2.5;
        assert!(bad.validate().is_err());
        bad.prosody.speed = 1.0;
        bad.prosody.gain_db = -20.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn slerp_handles_antiparallel_vectors_smoothly_and_finitely() {
        let a = [1.0_f32, 0.0];
        let b = [-1.0_f32, 0.0];
        for step in 0..=10 {
            let t = step as f32 / 10.0;
            let out = slerp_pair(&a, &b, t);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "non-finite slerp output at t={t}: {out:?}"
            );
            let norm = l2_norm(&out);
            assert!(
                (norm - 1.0).abs() < 1e-4,
                "expected unit norm at t={t}, got {norm} ({out:?})"
            );
        }

        let mid = blend_vectors(&[(&a, 0.5), (&b, 0.5)], BlendMethod::Slerp).unwrap();
        assert!(mid.iter().all(|v| v.is_finite()));
        assert!((l2_norm(&mid) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn voice_spec_rejects_empty_reference_audio_and_cross_engine_fields() {
        let sample_blend = VoiceBlend {
            method: BlendMethod::Slerp,
            components: vec![BlendComponent {
                voice: "M1".into(),
                weight: 1.0,
            }],
        };

        // Empty/whitespace reference_audio_b64 rejected.
        let empty_ref = VoiceSpec {
            engine: TtsEngineKind::PocketTts,
            voice: None,
            blend: None,
            reference_audio_b64: Some("   ".into()),
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        assert!(empty_ref.validate().is_err());

        // Supertonic & Kokoro reject reference_audio_b64.
        for engine in [TtsEngineKind::Supertonic, TtsEngineKind::Kokoro] {
            let spec = VoiceSpec {
                engine,
                voice: Some("M1".into()),
                blend: None,
                reference_audio_b64: Some("UklGRg==".into()),
                prosody: ProsodyConfig::default(),
                fx: FxConfig::default(),
            };
            assert!(spec.validate().is_err());
        }

        // PocketTts rejects blend.
        let pocket_blend = VoiceSpec {
            engine: TtsEngineKind::PocketTts,
            voice: Some("alba".into()),
            blend: Some(sample_blend.clone()),
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        assert!(pocket_blend.validate().is_err());

        // Piper rejects both blend and reference_audio_b64.
        let piper_blend = VoiceSpec {
            engine: TtsEngineKind::Piper,
            voice: Some("faber".into()),
            blend: Some(sample_blend),
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        assert!(piper_blend.validate().is_err());

        let piper_ref = VoiceSpec {
            engine: TtsEngineKind::Piper,
            voice: Some("faber".into()),
            blend: None,
            reference_audio_b64: Some("UklGRg==".into()),
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        assert!(piper_ref.validate().is_err());

        // resolved_blend reports the active engine name.
        let missing_supertonic = VoiceSpec {
            engine: TtsEngineKind::Supertonic,
            voice: None,
            blend: None,
            reference_audio_b64: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig::default(),
        };
        let err = missing_supertonic.resolved_blend().unwrap_err();
        assert!(err.to_string().contains("supertonic"));
    }
}
