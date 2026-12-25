use std::sync::Arc;

use crate::application::ports::VoicePresetStore;
use crate::domain::audio::validate_reference_wav;
use crate::domain::error::DomainError;
use crate::domain::voice::{
    PresetSource, VoiceFilter, VoicePreset, VoicePresetPatch, VoiceReference, validate_preset_id,
};

#[derive(Debug, Clone, Copy)]
pub struct ReferenceLimits {
    pub max_bytes: usize,
    pub min_secs: f32,
    pub max_secs: f32,
}

impl Default for ReferenceLimits {
    fn default() -> Self {
        Self {
            max_bytes: 5 * 1024 * 1024,
            min_secs: 1.0,
            max_secs: 30.0,
        }
    }
}

pub struct VoiceService {
    store: Arc<dyn VoicePresetStore>,
    limits: ReferenceLimits,
}

impl VoiceService {
    pub fn new(store: Arc<dyn VoicePresetStore>, limits: ReferenceLimits) -> Self {
        Self { store, limits }
    }

    pub async fn list(&self, filter: &VoiceFilter) -> Result<Vec<VoicePreset>, DomainError> {
        self.store.list(filter).await
    }

    pub async fn get(&self, id: &str) -> Result<VoicePreset, DomainError> {
        validate_preset_id(id)?;
        self.store
            .get(id)
            .await?
            .ok_or_else(|| DomainError::NotFound(format!("voice preset '{id}' not found")))
    }

    pub async fn create(
        &self,
        mut preset: VoicePreset,
        reference_wav: Option<&[u8]>,
    ) -> Result<VoicePreset, DomainError> {
        preset.source = PresetSource::User;
        validate_preset_id(&preset.id)?;

        if let Some(existing) = self.store.get(&preset.id).await? {
            if existing.source == PresetSource::Factory {
                return Err(DomainError::FactoryPresetImmutable(preset.id));
            }
            return Err(DomainError::Conflict(format!(
                "voice preset '{}' already exists",
                preset.id
            )));
        }

        if let Some(wav_bytes) = reference_wav {
            let _ = validate_reference_wav(
                wav_bytes,
                self.limits.max_bytes,
                self.limits.min_secs,
                self.limits.max_secs,
            )?;
            let rel_path = self
                .store
                .store_reference_audio(&preset.id, wav_bytes)
                .await?;
            let cache_rel = format!("cache/{}.bin", preset.id);
            preset.reference = Some(VoiceReference {
                audio_path: rel_path,
                embedding_cache: Some(cache_rel),
            });
        }

        preset.validate()?;
        self.store.save(&preset).await?;
        Ok(preset)
    }

    pub async fn update(
        &self,
        id: &str,
        patch: VoicePresetPatch,
    ) -> Result<VoicePreset, DomainError> {
        let mut preset = self.get(id).await?;
        if preset.source == PresetSource::Factory {
            return Err(DomainError::FactoryPresetImmutable(id.to_string()));
        }
        preset.apply_patch(patch)?;
        self.store.save(&preset).await?;
        Ok(preset)
    }

    pub async fn delete(&self, id: &str) -> Result<(), DomainError> {
        let preset = self.get(id).await?;
        if preset.source == PresetSource::Factory {
            return Err(DomainError::FactoryPresetImmutable(id.to_string()));
        }
        let deleted = self.store.delete(id).await?;
        if !deleted {
            return Err(DomainError::NotFound(format!(
                "voice preset '{id}' not found"
            )));
        }
        Ok(())
    }
}
