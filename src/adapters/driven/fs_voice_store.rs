use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use async_trait::async_trait;
use tokio::fs;

use crate::application::ports::VoicePresetStore;
use crate::domain::error::DomainError;
use crate::domain::voice::{
    PresetSource, VoiceFilter, VoicePreset, factory_presets, validate_preset_id,
    validate_relative_safe_path,
};

pub struct FsVoicePresetStore {
    data_dir: PathBuf,
}

impl FsVoicePresetStore {
    pub fn new(data_dir: PathBuf) -> Self {
        Self { data_dir }
    }

    fn voices_dir(&self) -> PathBuf {
        self.data_dir.join("voices")
    }

    fn refs_dir(&self) -> PathBuf {
        self.data_dir.join("refs")
    }

    fn preset_path(&self, id: &str) -> Result<PathBuf, DomainError> {
        validate_preset_id(id)?;
        Ok(self.voices_dir().join(format!("{id}.toml")))
    }

    async fn load_user_presets(&self) -> Result<Vec<VoicePreset>, DomainError> {
        let dir = self.voices_dir();
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut entries = fs::read_dir(&dir)
            .await
            .map_err(|err| DomainError::Internal(format!("read voices dir failed: {err}")))?;
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|err| DomainError::Internal(format!("iterate voices dir failed: {err}")))?
        {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let raw = fs::read_to_string(&path)
                .await
                .map_err(|err| DomainError::Internal(format!("read {}: {err}", path.display())))?;
            let mut preset: VoicePreset = toml::from_str(&raw)
                .map_err(|err| DomainError::Internal(format!("parse {}: {err}", path.display())))?;
            preset.source = PresetSource::User;
            out.push(preset);
        }
        Ok(out)
    }
}

#[async_trait]
impl VoicePresetStore for FsVoicePresetStore {
    async fn list(&self, filter: &VoiceFilter) -> Result<Vec<VoicePreset>, DomainError> {
        let mut by_id: BTreeMap<String, VoicePreset> = BTreeMap::new();
        for preset in factory_presets() {
            by_id.insert(preset.id.clone(), preset);
        }
        for preset in self.load_user_presets().await? {
            by_id.entry(preset.id.clone()).or_insert(preset);
        }
        Ok(by_id
            .into_values()
            .filter(|p| p.matches_filter(filter))
            .collect())
    }

    async fn get(&self, id: &str) -> Result<Option<VoicePreset>, DomainError> {
        validate_preset_id(id)?;
        if let Some(factory) = factory_presets().into_iter().find(|p| p.id == id) {
            return Ok(Some(factory));
        }
        let path = self.preset_path(id)?;
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)
            .await
            .map_err(|err| DomainError::Internal(format!("read preset failed: {err}")))?;
        let mut preset: VoicePreset = toml::from_str(&raw)
            .map_err(|err| DomainError::Internal(format!("parse preset failed: {err}")))?;
        preset.source = PresetSource::User;
        Ok(Some(preset))
    }

    async fn save(&self, preset: &VoicePreset) -> Result<(), DomainError> {
        let dir = self.voices_dir();
        fs::create_dir_all(&dir)
            .await
            .map_err(|err| DomainError::Internal(format!("create voices dir failed: {err}")))?;

        let path = self.preset_path(&preset.id)?;
        let tmp_path = dir.join(format!(".{}.toml.tmp", preset.id));

        let mut persisted = preset.clone();
        persisted.source = PresetSource::User;
        let toml_body = toml::to_string_pretty(&persisted)
            .map_err(|err| DomainError::Internal(format!("serialize preset failed: {err}")))?;

        fs::write(&tmp_path, toml_body)
            .await
            .map_err(|err| DomainError::Internal(format!("write temp preset failed: {err}")))?;
        fs::rename(&tmp_path, &path)
            .await
            .map_err(|err| DomainError::Internal(format!("commit preset failed: {err}")))?;
        Ok(())
    }

    async fn delete(&self, id: &str) -> Result<bool, DomainError> {
        let path = self.preset_path(id)?;
        if !path.exists() {
            return Ok(false);
        }
        fs::remove_file(&path)
            .await
            .map_err(|err| DomainError::Internal(format!("delete preset failed: {err}")))?;

        let ref_file = self.refs_dir().join(format!("{id}.wav"));
        if ref_file.exists() {
            let _ = fs::remove_file(ref_file).await;
        }
        Ok(true)
    }

    async fn store_reference_audio(
        &self,
        preset_id: &str,
        wav_bytes: &[u8],
    ) -> Result<String, DomainError> {
        validate_preset_id(preset_id)?;
        let dir = self.refs_dir();
        fs::create_dir_all(&dir)
            .await
            .map_err(|err| DomainError::Internal(format!("create refs dir failed: {err}")))?;
        let rel = format!("refs/{preset_id}.wav");
        let target = self.resolve_reference_path(&rel)?;
        let tmp = dir.join(format!(".{preset_id}.wav.tmp"));
        fs::write(&tmp, wav_bytes)
            .await
            .map_err(|err| DomainError::Internal(format!("write temp ref clip failed: {err}")))?;
        fs::rename(&tmp, &target)
            .await
            .map_err(|err| DomainError::Internal(format!("commit ref clip failed: {err}")))?;
        Ok(rel)
    }

    fn resolve_reference_path(&self, rel_path: &str) -> Result<PathBuf, DomainError> {
        validate_relative_safe_path(rel_path, "reference_path")?;
        let candidate = Path::new(rel_path);
        for comp in candidate.components() {
            if !matches!(comp, Component::Normal(_)) {
                return Err(DomainError::Validation(
                    "reference path contains disallowed path component".into(),
                ));
            }
        }
        Ok(self.data_dir.join(candidate))
    }
}
