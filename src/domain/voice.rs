use serde::{Deserialize, Serialize};

use crate::domain::error::DomainError;

pub const MIN_SPEED: f32 = 0.50;
pub const MAX_SPEED: f32 = 2.00;
pub const MIN_GAIN_DB: f32 = -12.0;
pub const MAX_GAIN_DB: f32 = 12.0;
pub const MAX_BLEND_COMPONENTS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsEngineKind {
    Kokoro,
    PocketTts,
    Piper,
}

impl TtsEngineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kokoro => "kokoro",
            Self::PocketTts => "pocket_tts",
            Self::Piper => "piper",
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceReference {
    pub audio_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_cache: Option<String>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PresetSource {
    Factory,
    #[default]
    User,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoicePreset {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub language: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub engine: TtsEngineKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<VoiceBlend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<VoiceReference>,
    #[serde(default)]
    pub prosody: ProsodyConfig,
    #[serde(default)]
    pub fx: FxConfig,
    #[serde(default)]
    pub source: PresetSource,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoicePresetPatch {
    pub name: Option<String>,
    pub description: Option<String>,
    pub language: Option<String>,
    pub tags: Option<Vec<String>>,
    pub blend: Option<VoiceBlend>,
    pub prosody: Option<ProsodyConfig>,
    pub fx: Option<FxConfig>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct VoiceFilter {
    pub language: Option<String>,
    pub tag: Option<String>,
    pub engine: Option<TtsEngineKind>,
}

impl VoicePreset {
    pub fn validate(&self) -> Result<(), DomainError> {
        validate_preset_id(&self.id)?;

        let name = self.name.trim();
        if name.is_empty() || name.len() > 120 {
            return Err(DomainError::Validation(
                "preset name must be between 1 and 120 characters".into(),
            ));
        }

        let lang = self.language.trim();
        if lang.is_empty() || lang.len() > 32 {
            return Err(DomainError::Validation(
                "language must be a non-empty BCP-47 tag".into(),
            ));
        }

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

        if let Some(reference) = &self.reference {
            validate_relative_safe_path(&reference.audio_path, "reference.audio_path")?;
            if let Some(cache) = &reference.embedding_cache {
                validate_relative_safe_path(cache, "reference.embedding_cache")?;
            }
        }

        match self.engine {
            TtsEngineKind::Kokoro => {
                if self.blend.is_none() {
                    return Err(DomainError::Validation(
                        "kokoro preset requires a [blend] voice definition".into(),
                    ));
                }
            }
            TtsEngineKind::PocketTts => {
                if self.reference.is_none() && self.blend.is_none() {
                    return Err(DomainError::Validation(
                        "pocket_tts preset requires [reference] or [blend]".into(),
                    ));
                }
            }
            TtsEngineKind::Piper => {}
        }

        Ok(())
    }

    pub fn apply_patch(&mut self, patch: VoicePresetPatch) -> Result<(), DomainError> {
        if let Some(name) = patch.name {
            self.name = name;
        }
        if let Some(description) = patch.description {
            self.description = description;
        }
        if let Some(language) = patch.language {
            self.language = language;
        }
        if let Some(tags) = patch.tags {
            self.tags = tags;
        }
        if let Some(blend) = patch.blend {
            self.blend = Some(blend);
        }
        if let Some(prosody) = patch.prosody {
            self.prosody = prosody;
        }
        if let Some(fx) = patch.fx {
            self.fx = fx;
        }
        self.validate()
    }

    pub fn matches_filter(&self, filter: &VoiceFilter) -> bool {
        if let Some(lang) = &filter.language
            && !self.language.eq_ignore_ascii_case(lang)
        {
            return false;
        }
        if let Some(tag) = &filter.tag
            && !self.tags.iter().any(|t| t.eq_ignore_ascii_case(tag))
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

pub fn validate_preset_id(id: &str) -> Result<(), DomainError> {
    if id.is_empty() || id.len() > 64 {
        return Err(DomainError::Validation(
            "preset id must be 1..=64 ASCII characters".into(),
        ));
    }
    let bytes = id.as_bytes();
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return Err(DomainError::Validation(
            "preset id must start with a lowercase letter or digit".into(),
        ));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
    {
        return Err(DomainError::Validation(
            "preset id may contain only lowercase ASCII letters, digits, '_' and '-'".into(),
        ));
    }
    Ok(())
}

pub fn validate_relative_safe_path(path: &str, field: &str) -> Result<(), DomainError> {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') || path.contains("..") {
        return Err(DomainError::Validation(format!(
            "{field} must be a relative path without '..' traversal"
        )));
    }
    Ok(())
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

    // Nearly collinear vectors fall back smoothly to normalized linear interpolation.
    if cos_omega > 0.9995 {
        let mut out: Vec<f32> = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x / norm_a) * (1.0 - t) + (y / norm_b) * t)
            .collect();
        let n = l2_norm(&out).max(f32::EPSILON);
        for v in &mut out {
            *v = (*v / n) * target_norm;
        }
        return out;
    }

    let omega = cos_omega.acos();
    let sin_omega = omega.sin();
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

/// Curated factory archetypes shipped read-only in pt-BR and en-US.
#[allow(clippy::too_many_lines)]
pub fn factory_presets() -> Vec<VoicePreset> {
    vec![
        VoicePreset {
            id: "tactical_mentor_br".into(),
            name: "Mentor Tático".into(),
            description: "Calm, grounded Brazilian Portuguese voice for advisory agents.".into(),
            language: "pt-BR".into(),
            tags: vec![
                "calm".into(),
                "deep".into(),
                "mentor".into(),
                "pt-br".into(),
            ],
            engine: TtsEngineKind::Kokoro,
            blend: Some(VoiceBlend {
                method: BlendMethod::Slerp,
                components: vec![
                    BlendComponent {
                        voice: "pm_alex".into(),
                        weight: 0.70,
                    },
                    BlendComponent {
                        voice: "pf_dora".into(),
                        weight: 0.30,
                    },
                ],
            }),
            reference: None,
            prosody: ProsodyConfig {
                speed: 1.02,
                gain_db: 0.0,
            },
            fx: FxConfig {
                profile: FxProfile::None,
            },
            source: PresetSource::Factory,
        },
        VoicePreset {
            id: "codec_ops_br".into(),
            name: "Operador Codec".into(),
            description: "Crisp tactical radio Brazilian Portuguese voice for Codec channels."
                .into(),
            language: "pt-BR".into(),
            tags: vec![
                "tactical".into(),
                "codec".into(),
                "crisp".into(),
                "pt-br".into(),
            ],
            engine: TtsEngineKind::Kokoro,
            blend: Some(VoiceBlend {
                method: BlendMethod::Slerp,
                components: vec![
                    BlendComponent {
                        voice: "pm_alex".into(),
                        weight: 0.85,
                    },
                    BlendComponent {
                        voice: "pm_santa".into(),
                        weight: 0.15,
                    },
                ],
            }),
            reference: None,
            prosody: ProsodyConfig {
                speed: 1.06,
                gain_db: 1.0,
            },
            fx: FxConfig {
                profile: FxProfile::CodecTactical,
            },
            source: PresetSource::Factory,
        },
        VoicePreset {
            id: "analyst_br".into(),
            name: "Analista BR".into(),
            description: "Clear, articulate Brazilian Portuguese feminine voice for briefings."
                .into(),
            language: "pt-BR".into(),
            tags: vec![
                "analyst".into(),
                "clear".into(),
                "feminine".into(),
                "pt-br".into(),
            ],
            engine: TtsEngineKind::Kokoro,
            blend: Some(VoiceBlend {
                method: BlendMethod::Slerp,
                components: vec![BlendComponent {
                    voice: "pf_dora".into(),
                    weight: 1.0,
                }],
            }),
            reference: None,
            prosody: ProsodyConfig {
                speed: 1.0,
                gain_db: 0.0,
            },
            fx: FxConfig {
                profile: FxProfile::None,
            },
            source: PresetSource::Factory,
        },
        VoicePreset {
            id: "tactical_en".into(),
            name: "Tactical Brief".into(),
            description: "Direct, focused English voice with subtle Codec filter.".into(),
            language: "en-US".into(),
            tags: vec!["tactical".into(), "codec".into(), "en-us".into()],
            engine: TtsEngineKind::Kokoro,
            blend: Some(VoiceBlend {
                method: BlendMethod::Slerp,
                components: vec![
                    BlendComponent {
                        voice: "am_michael".into(),
                        weight: 0.65,
                    },
                    BlendComponent {
                        voice: "af_heart".into(),
                        weight: 0.35,
                    },
                ],
            }),
            reference: None,
            prosody: ProsodyConfig {
                speed: 1.04,
                gain_db: 0.0,
            },
            fx: FxConfig {
                profile: FxProfile::CodecSubtle,
            },
            source: PresetSource::Factory,
        },
        VoicePreset {
            id: "narrator_en".into(),
            name: "Warm Narrator".into(),
            description: "Balanced English storytelling and companion voice.".into(),
            language: "en-US".into(),
            tags: vec!["narrator".into(), "companion".into(), "en-us".into()],
            engine: TtsEngineKind::Kokoro,
            blend: Some(VoiceBlend {
                method: BlendMethod::Slerp,
                components: vec![
                    BlendComponent {
                        voice: "af_bella".into(),
                        weight: 0.60,
                    },
                    BlendComponent {
                        voice: "af_sarah".into(),
                        weight: 0.40,
                    },
                ],
            }),
            reference: None,
            prosody: ProsodyConfig::default(),
            fx: FxConfig {
                profile: FxProfile::None,
            },
            source: PresetSource::Factory,
        },
        VoicePreset {
            id: "pocket_neutral_en".into(),
            name: "Pocket Neutral".into(),
            description: "Zero-shot Pocket TTS archetype voice.".into(),
            language: "en-US".into(),
            tags: vec!["neutral".into(), "zero-shot".into(), "en-us".into()],
            engine: TtsEngineKind::PocketTts,
            blend: None,
            reference: Some(VoiceReference {
                audio_path: "refs/alba_default.wav".into(),
                embedding_cache: Some("cache/alba_default.bin".into()),
            }),
            prosody: ProsodyConfig::default(),
            fx: FxConfig {
                profile: FxProfile::None,
            },
            source: PresetSource::Factory,
        },
    ]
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
    fn validation_rejects_traversal_and_invalid_prosody() {
        assert!(validate_preset_id("../evil").is_err());
        assert!(validate_preset_id("valid_voice-1").is_ok());
        assert!(validate_relative_safe_path("../secret.wav", "audio_path").is_err());

        let mut preset = factory_presets().remove(0);
        preset.prosody.speed = 2.5;
        assert!(preset.validate().is_err());
        preset.prosody.speed = 1.0;
        preset.prosody.gain_db = -20.0;
        assert!(preset.validate().is_err());
    }

    #[test]
    fn all_factory_presets_are_valid() {
        for preset in factory_presets() {
            preset.validate().expect("factory preset must validate");
            assert_eq!(preset.source, PresetSource::Factory);
        }
    }
}
