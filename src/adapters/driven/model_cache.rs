use std::path::{Path, PathBuf};

use async_trait::async_trait;
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tokio::fs;
use tokio::io::AsyncWriteExt;

use crate::application::ports::ModelRepository;
use crate::domain::error::DomainError;
use crate::domain::model::ModelManifest;

pub struct FsModelCache {
    models_root: PathBuf,
    http: reqwest::Client,
}

impl FsModelCache {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            models_root: data_dir.join("models"),
            http: reqwest::Client::new(),
        }
    }
}

pub fn verify_sha256_bytes(bytes: &[u8], expected_hex: &str) -> Result<(), DomainError> {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let actual = hex::encode(hasher.finalize());
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(DomainError::Integrity(format!(
            "SHA-256 mismatch: expected {expected_hex}, got {actual}"
        )));
    }
    Ok(())
}

#[async_trait]
impl ModelRepository for FsModelCache {
    fn is_installed(&self, manifest: &ModelManifest) -> bool {
        if manifest.artifacts.is_empty() {
            return false;
        }
        let dir = self.model_dir(&manifest.id);
        manifest
            .artifacts
            .iter()
            .all(|art| dir.join(&art.filename).exists())
    }

    fn model_dir(&self, model_id: &str) -> PathBuf {
        self.models_root.join(model_id)
    }

    async fn pull(&self, manifest: &ModelManifest) -> Result<PathBuf, DomainError> {
        let dir = self.model_dir(&manifest.id);
        fs::create_dir_all(&dir)
            .await
            .map_err(|err| DomainError::Internal(format!("create model dir failed: {err}")))?;

        for artifact in &manifest.artifacts {
            let final_path = dir.join(&artifact.filename);
            if final_path.exists() {
                continue;
            }
            if let Some(parent) = final_path.parent() {
                fs::create_dir_all(parent).await.map_err(|err| {
                    DomainError::Internal(format!("create artifact dir failed: {err}"))
                })?;
            }
            if artifact.sha256.chars().all(|c| c == '0') {
                return Err(DomainError::Integrity(format!(
                    "manifest artifact '{}' has an unpinned placeholder SHA-256",
                    artifact.filename
                )));
            }

            let part_name = format!(
                ".{}.part",
                final_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("artifact")
            );
            let part_path = final_path.parent().unwrap_or(&dir).join(part_name);
            let resp = self
                .http
                .get(&artifact.url)
                .send()
                .await
                .map_err(|err| DomainError::Internal(format!("download failed: {err}")))?
                .error_for_status()
                .map_err(|err| DomainError::Internal(format!("download status error: {err}")))?;

            let mut file = fs::File::create(&part_path)
                .await
                .map_err(|err| DomainError::Internal(format!("create temp file failed: {err}")))?;
            let mut hasher = Sha256::new();
            let mut stream = resp.bytes_stream();

            while let Some(chunk) = stream.next().await {
                let bytes = chunk
                    .map_err(|err| DomainError::Internal(format!("stream read error: {err}")))?;
                hasher.update(&bytes);
                file.write_all(&bytes).await.map_err(|err| {
                    DomainError::Internal(format!("write artifact failed: {err}"))
                })?;
            }
            file.flush()
                .await
                .map_err(|err| DomainError::Internal(format!("flush artifact failed: {err}")))?;
            drop(file);

            let actual = hex::encode(hasher.finalize());
            if !actual.eq_ignore_ascii_case(&artifact.sha256) {
                let _ = fs::remove_file(&part_path).await;
                return Err(DomainError::Integrity(format!(
                    "SHA-256 mismatch for {}: expected {}, got {}",
                    artifact.filename, artifact.sha256, actual
                )));
            }

            fs::rename(&part_path, &final_path)
                .await
                .map_err(|err| DomainError::Internal(format!("commit artifact failed: {err}")))?;
        }

        Ok(dir)
    }

    async fn remove(&self, model_id: &str) -> Result<bool, DomainError> {
        let dir = self.model_dir(model_id);
        if !dir.exists() {
            return Ok(false);
        }
        fs::remove_dir_all(&dir)
            .await
            .map_err(|err| DomainError::Internal(format!("remove model dir failed: {err}")))?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_verification_passes_and_rejects_mismatch() {
        let digest = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";
        assert!(verify_sha256_bytes(b"hello world", digest).is_ok());
        assert!(verify_sha256_bytes(b"tampered", digest).is_err());
    }
}
