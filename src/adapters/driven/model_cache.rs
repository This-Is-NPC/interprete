use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tokio::fs;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::application::ports::ModelRepository;
use crate::domain::error::DomainError;
use crate::domain::model::{ModelArtifact, ModelManifest};

const MAX_MODEL_ID_LEN: usize = 128;
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(60);
const HTTP_MAX_REDIRECTS: usize = 5;
const HASH_READ_BUFFER_BYTES: usize = 64 * 1024;

pub struct FsModelCache {
    models_root: PathBuf,
    http: reqwest::Client,
    max_bytes_override: Option<u64>,
}

impl FsModelCache {
    pub fn new(data_dir: &Path) -> Self {
        let http = reqwest::Client::builder()
            .https_only(true)
            .connect_timeout(HTTP_CONNECT_TIMEOUT)
            .read_timeout(HTTP_READ_TIMEOUT)
            .redirect(reqwest::redirect::Policy::limited(HTTP_MAX_REDIRECTS))
            .build()
            .expect("failed to build hardened reqwest client");
        Self {
            models_root: data_dir.join("models"),
            http,
            max_bytes_override: None,
        }
    }

    #[cfg(test)]
    fn with_client(data_dir: &Path, client: reqwest::Client) -> Self {
        Self {
            models_root: data_dir.join("models"),
            http: client,
            max_bytes_override: None,
        }
    }

    #[cfg(test)]
    fn with_client_and_max_bytes(data_dir: &Path, client: reqwest::Client, max_bytes: u64) -> Self {
        Self {
            models_root: data_dir.join("models"),
            http: client,
            max_bytes_override: Some(max_bytes),
        }
    }

    fn validated_model_dir(&self, model_id: &str) -> Result<PathBuf, DomainError> {
        validate_model_id(model_id)?;
        Ok(self.models_root.join(model_id))
    }

    fn max_bytes_for(&self, manifest: &ModelManifest) -> u64 {
        self.max_bytes_override
            .unwrap_or_else(|| max_artifact_bytes(manifest))
    }

    async fn download_artifact(
        &self,
        dir: &Path,
        artifact: &ModelArtifact,
        rel_path: &Path,
        max_bytes: u64,
    ) -> Result<(), DomainError> {
        let final_path = dir.join(rel_path);
        if final_path.is_file() && file_matches_sha256(&final_path, &artifact.sha256).await? {
            return Ok(());
        }

        let parent = final_path.parent().unwrap_or(dir);
        fs::create_dir_all(parent)
            .await
            .map_err(|err| DomainError::Internal(format!("create artifact dir failed: {err}")))?;

        let resp = self
            .http
            .get(&artifact.url)
            .send()
            .await
            .map_err(|err| DomainError::Internal(format!("download failed: {err}")))?
            .error_for_status()
            .map_err(|err| DomainError::Internal(format!("download status error: {err}")))?;

        if let Some(content_length) = resp.content_length()
            && content_length > max_bytes
        {
            return Err(DomainError::Integrity(format!(
                "artifact '{}' content length ({content_length} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
                artifact.filename
            )));
        }

        let file_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact");
        let part_name = format!(
            ".{file_name}.{}.{:016x}.part",
            std::process::id(),
            rand::random::<u64>()
        );
        let part_path = parent.join(part_name);

        // Declare the RAII guard before the file handle so on any early return or cancellation
        // the handle closes before the temp file is unlinked.
        let mut temp_guard = TempFileGuard::unarmed();
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part_path)
            .await
            .map_err(|err| DomainError::Internal(format!("create temp file failed: {err}")))?;
        temp_guard.arm(part_path);

        let mut hasher = Sha256::new();
        let mut stream = resp.bytes_stream();
        let mut downloaded: u64 = 0;

        while let Some(chunk) = stream.next().await {
            let bytes =
                chunk.map_err(|err| DomainError::Internal(format!("stream read error: {err}")))?;
            downloaded = downloaded.saturating_add(bytes.len() as u64);
            if downloaded > max_bytes {
                return Err(DomainError::Integrity(format!(
                    "artifact '{}' exceeded maximum allowed download size ({max_bytes} bytes)",
                    artifact.filename
                )));
            }
            hasher.update(&bytes);
            file.write_all(&bytes)
                .await
                .map_err(|err| DomainError::Internal(format!("write artifact failed: {err}")))?;
        }

        file.flush()
            .await
            .map_err(|err| DomainError::Internal(format!("flush artifact failed: {err}")))?;
        file.sync_all()
            .await
            .map_err(|err| DomainError::Internal(format!("sync artifact failed: {err}")))?;
        drop(file);

        let actual = hex::encode(hasher.finalize());
        if !actual.eq_ignore_ascii_case(&artifact.sha256) {
            return Err(DomainError::Integrity(format!(
                "SHA-256 mismatch for {}: expected {}, got {actual}",
                artifact.filename, artifact.sha256
            )));
        }

        fs::rename(temp_guard.path(), &final_path)
            .await
            .map_err(|err| DomainError::Internal(format!("commit artifact failed: {err}")))?;
        temp_guard.disarm();
        Ok(())
    }
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn unarmed() -> Self {
        Self { path: None }
    }

    fn arm(&mut self, path: PathBuf) {
        self.path = Some(path);
    }

    fn path(&self) -> &Path {
        self.path
            .as_deref()
            .expect("TempFileGuard path accessed while unarmed")
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub fn validate_model_id(model_id: &str) -> Result<(), DomainError> {
    if model_id.is_empty()
        || model_id.len() > MAX_MODEL_ID_LEN
        || model_id == "."
        || model_id == ".."
        || !model_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(DomainError::Validation(format!(
            "invalid model_id '{model_id}': must be 1..={MAX_MODEL_ID_LEN} ASCII [a-zA-Z0-9._-] characters and not '.' or '..'"
        )));
    }
    Ok(())
}

pub fn validate_artifact_filename(filename: &str) -> Result<&Path, DomainError> {
    if filename.is_empty()
        || filename.contains('\\')
        || filename.contains('\0')
        || filename
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(DomainError::Validation(format!(
            "invalid artifact filename '{filename}'"
        )));
    }
    let path = Path::new(filename);
    let mut component_count = 0usize;
    for component in path.components() {
        match component {
            Component::Normal(_) => component_count += 1,
            _ => {
                return Err(DomainError::Validation(format!(
                    "invalid artifact filename '{filename}': must be a relative path with normal components only"
                )));
            }
        }
    }
    if component_count == 0 {
        return Err(DomainError::Validation(format!(
            "invalid artifact filename '{filename}'"
        )));
    }
    Ok(path)
}

fn validate_sha256_hex(sha256: &str, filename: &str) -> Result<(), DomainError> {
    if sha256.len() != 64
        || !sha256.chars().all(|c| c.is_ascii_hexdigit())
        || sha256.chars().all(|c| c == '0')
    {
        return Err(DomainError::Integrity(format!(
            "manifest artifact '{filename}' has an invalid or unpinned SHA-256"
        )));
    }
    Ok(())
}

fn max_artifact_bytes(manifest: &ModelManifest) -> u64 {
    u64::from(manifest.size_mb.max(10))
        .saturating_mul(2)
        .saturating_add(64)
        .saturating_mul(1024 * 1024)
}

async fn file_matches_sha256(path: &Path, expected_hex: &str) -> Result<bool, DomainError> {
    let mut file = fs::File::open(path)
        .await
        .map_err(|err| DomainError::Internal(format!("open existing artifact failed: {err}")))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_READ_BUFFER_BYTES];
    loop {
        let read = file.read(&mut buf).await.map_err(|err| {
            DomainError::Internal(format!("read existing artifact failed: {err}"))
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let actual = hex::encode(hasher.finalize());
    Ok(actual.eq_ignore_ascii_case(expected_hex))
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
        let Ok(dir) = self.validated_model_dir(&manifest.id) else {
            return false;
        };
        manifest.artifacts.iter().all(|art| {
            validate_artifact_filename(&art.filename)
                .is_ok_and(|rel_path| dir.join(rel_path).is_file())
        })
    }

    fn model_dir(&self, model_id: &str) -> PathBuf {
        if validate_model_id(model_id).is_ok() {
            self.models_root.join(model_id)
        } else {
            let sanitized: String = model_id
                .chars()
                .take(MAX_MODEL_ID_LEN)
                .map(|c| {
                    if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let safe_name = if sanitized.is_empty() {
                "_invalid".to_owned()
            } else {
                format!("_invalid_{sanitized}")
            };
            self.models_root.join(safe_name)
        }
    }

    async fn pull(&self, manifest: &ModelManifest) -> Result<PathBuf, DomainError> {
        let dir = self.validated_model_dir(&manifest.id)?;
        let mut validated = Vec::with_capacity(manifest.artifacts.len());
        for artifact in &manifest.artifacts {
            let rel_path = validate_artifact_filename(&artifact.filename)?;
            validate_sha256_hex(&artifact.sha256, &artifact.filename)?;
            validated.push((artifact, rel_path));
        }

        fs::create_dir_all(&dir)
            .await
            .map_err(|err| DomainError::Internal(format!("create model dir failed: {err}")))?;

        let max_bytes = self.max_bytes_for(manifest);
        for (artifact, rel_path) in validated {
            self.download_artifact(&dir, artifact, rel_path, max_bytes)
                .await?;
        }

        Ok(dir)
    }

    async fn remove(&self, model_id: &str) -> Result<bool, DomainError> {
        let dir = self.validated_model_dir(model_id)?;
        let meta = match fs::symlink_metadata(&dir).await {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => {
                return Err(DomainError::Internal(format!(
                    "inspect model dir failed: {err}"
                )));
            }
        };
        if meta.file_type().is_dir() {
            fs::remove_dir_all(&dir)
                .await
                .map_err(|err| DomainError::Internal(format!("remove model dir failed: {err}")))?;
        } else {
            fs::remove_file(&dir).await.map_err(|err| {
                DomainError::Internal(format!("remove model entry failed: {err}"))
            })?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;
    use crate::domain::model::{ModelEngine, ModelKind};

    fn sha256_hex(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hex::encode(hasher.finalize())
    }

    fn sample_manifest(id: &str, filename: &str, url: String, sha256: String) -> ModelManifest {
        ModelManifest {
            id: id.into(),
            name: "Test Model".into(),
            kind: ModelKind::Vad,
            engine: ModelEngine::SileroVad,
            license: "MIT".into(),
            size_mb: 1,
            languages: vec!["en-US".into()],
            artifacts: vec![ModelArtifact {
                filename: filename.into(),
                url,
                sha256,
            }],
        }
    }

    fn count_part_files(root: &Path) -> usize {
        fn walk(dir: &Path, count: &mut usize) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, count);
                } else if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
                {
                    *count += 1;
                }
            }
        }
        let mut count = 0;
        walk(root, &mut count);
        count
    }

    async fn spawn_http_server(
        response: Vec<u8>,
        max_requests: usize,
    ) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local test listener");
        let addr = listener.local_addr().expect("local addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);

        let handle = tokio::spawn(async move {
            for _ in 0..max_requests {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                hits_clone.fetch_add(1, Ordering::SeqCst);
                let mut req_buf = [0u8; 4096];
                let mut total = 0usize;
                while total < req_buf.len() {
                    let Ok(n) = stream.read(&mut req_buf[total..]).await else {
                        break;
                    };
                    if n == 0 {
                        break;
                    }
                    total += n;
                    if req_buf[..total].windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                let _ = stream.write_all(&response).await;
                let _ = stream.shutdown().await;
            }
        });

        (format!("http://{addr}/artifact.bin"), hits, handle)
    }

    fn build_ok_response(body: &[u8]) -> Vec<u8> {
        let mut resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        resp.extend_from_slice(body);
        resp
    }

    fn build_chunked_response(chunks: &[&[u8]]) -> Vec<u8> {
        let mut resp =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
        for chunk in chunks {
            resp.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            resp.extend_from_slice(chunk);
            resp.extend_from_slice(b"\r\n");
        }
        resp.extend_from_slice(b"0\r\n\r\n");
        resp
    }

    #[test]
    fn sha256_verification_passes_and_rejects_mismatch() {
        let digest = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";
        assert!(verify_sha256_bytes(b"hello world", digest).is_ok());
        assert!(verify_sha256_bytes(b"tampered", digest).is_err());
    }

    #[test]
    fn max_artifact_bytes_formula_matches_spec() {
        let mut manifest = sample_manifest("test", "a.bin", String::new(), "a".repeat(64));
        manifest.size_mb = 0;
        assert_eq!(max_artifact_bytes(&manifest), 84 * 1024 * 1024);
        manifest.size_mb = 10;
        assert_eq!(max_artifact_bytes(&manifest), 84 * 1024 * 1024);
        manifest.size_mb = 100;
        assert_eq!(max_artifact_bytes(&manifest), 264 * 1024 * 1024);
    }

    #[tokio::test]
    async fn pull_downloads_verifies_and_skips_idempotent_repull() {
        let tmp = TempDir::new().expect("temp dir");
        let payload = b"verified-onnx-weights-payload";
        let digest = sha256_hex(payload);
        let (url, hits, server) = spawn_http_server(build_ok_response(payload), 2).await;

        let cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());
        let manifest = sample_manifest("test-model-1.0", "nested/model.onnx", url, digest);

        assert!(!cache.is_installed(&manifest));

        let dir = cache.pull(&manifest).await.expect("initial pull");
        assert!(cache.is_installed(&manifest));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(
            std::fs::read(dir.join("nested/model.onnx")).expect("read artifact"),
            payload
        );
        assert_eq!(count_part_files(tmp.path()), 0);

        // Second pull should verify existing file hash and skip HTTP download.
        let dir_again = cache.pull(&manifest).await.expect("idempotent repull");
        assert_eq!(dir_again, dir);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(count_part_files(tmp.path()), 0);

        server.abort();
    }

    #[tokio::test]
    async fn pull_sha256_mismatch_returns_integrity_and_cleans_up_part_file() {
        let tmp = TempDir::new().expect("temp dir");
        let payload = b"unexpected-tampered-bytes";
        let wrong_digest = sha256_hex(b"expected-clean-bytes");
        let (url, hits, server) = spawn_http_server(build_ok_response(payload), 1).await;

        let cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());
        let manifest = sample_manifest("mismatch-model", "weights.onnx", url, wrong_digest);

        let err = cache.pull(&manifest).await.expect_err("mismatch must fail");
        assert!(matches!(err, DomainError::Integrity(_)));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(!cache.is_installed(&manifest));
        assert!(
            !cache
                .model_dir("mismatch-model")
                .join("weights.onnx")
                .exists()
        );
        assert_eq!(count_part_files(tmp.path()), 0);

        server.abort();
    }

    #[tokio::test]
    async fn pull_repairs_corrupt_existing_file() {
        let tmp = TempDir::new().expect("temp dir");
        let valid_payload = b"valid-repaired-model-bytes";
        let digest = sha256_hex(valid_payload);
        let (url, hits, server) = spawn_http_server(build_ok_response(valid_payload), 1).await;

        let cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());
        let manifest = sample_manifest("repair-model", "weights.onnx", url, digest);

        // Pre-seed corrupt/truncated file at destination.
        let model_dir = cache.model_dir("repair-model");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        let final_path = model_dir.join("weights.onnx");
        std::fs::write(&final_path, b"corrupt-truncated").expect("seed corrupt file");

        cache
            .pull(&manifest)
            .await
            .expect("pull should repair file");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(
            std::fs::read(&final_path).expect("read repaired"),
            valid_payload
        );
        assert_eq!(count_part_files(tmp.path()), 0);

        server.abort();
    }

    #[tokio::test]
    async fn path_traversal_in_model_id_and_artifact_filename_rejected() {
        let tmp = TempDir::new().expect("temp dir");
        let cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());
        let valid_digest = sha256_hex(b"ok");

        let long_id = "a".repeat(MAX_MODEL_ID_LEN + 1);
        for bad_id in ["../evil", ".", "..", "", "foo/bar", "bad id", &long_id] {
            let manifest = sample_manifest(
                bad_id,
                "model.onnx",
                "http://127.0.0.1:9/unused".into(),
                valid_digest.clone(),
            );
            assert!(!cache.is_installed(&manifest), "bad id: {bad_id}");
            assert!(
                matches!(cache.pull(&manifest).await, Err(DomainError::Validation(_))),
                "pull must reject bad id: {bad_id}"
            );
            assert!(
                matches!(cache.remove(bad_id).await, Err(DomainError::Validation(_))),
                "remove must reject bad id: {bad_id}"
            );
            let sanitized_dir = cache.model_dir(bad_id);
            assert!(
                sanitized_dir.starts_with(tmp.path().join("models")),
                "model_dir must stay inside models_root for bad id: {bad_id}"
            );
        }

        for bad_file in [
            "../escape.bin",
            "/etc/passwd",
            "sub/../escape.bin",
            "./model.onnx",
            "sub/./model.onnx",
            "sub//model.onnx",
            "sub/",
            "sub\\escape.bin",
            "",
        ] {
            let manifest = sample_manifest(
                "valid-model",
                bad_file,
                "http://127.0.0.1:9/unused".into(),
                valid_digest.clone(),
            );
            assert!(!cache.is_installed(&manifest), "bad file: {bad_file}");
            assert!(
                matches!(cache.pull(&manifest).await, Err(DomainError::Validation(_))),
                "pull must reject bad filename: {bad_file}"
            );
        }

        // is_installed must require a regular file, not a directory.
        let dir_only_manifest = sample_manifest(
            "dir-as-file-model",
            "model.onnx",
            "http://127.0.0.1:9/unused".into(),
            valid_digest,
        );
        std::fs::create_dir_all(cache.model_dir("dir-as-file-model").join("model.onnx"))
            .expect("create dir at artifact path");
        assert!(!cache.is_installed(&dir_only_manifest));
    }

    #[tokio::test]
    async fn invalid_or_all_zero_sha256_rejected_before_http_request() {
        let tmp = TempDir::new().expect("temp dir");
        let (url, hits, server) = spawn_http_server(build_ok_response(b"unused"), 1).await;
        let cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());

        for bad_sha in [
            "0".repeat(64),
            "deadbeef".to_owned(),
            "z".repeat(64),
            "a".repeat(65),
            String::new(),
        ] {
            let manifest = sample_manifest("bad-sha-model", "model.onnx", url.clone(), bad_sha);
            let err = cache
                .pull(&manifest)
                .await
                .expect_err("invalid sha256 must fail");
            assert!(matches!(err, DomainError::Integrity(_)));
        }

        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert_eq!(count_part_files(tmp.path()), 0);
        server.abort();
    }

    #[tokio::test]
    async fn pull_exceeding_max_bytes_aborts_and_cleans_up_part_file() {
        let tmp = TempDir::new().expect("temp dir");
        let chunk = vec![b'x'; 512];
        let body = build_chunked_response(&[&chunk, &chunk, &chunk, &chunk]);
        let (url, hits, server) = spawn_http_server(body, 1).await;

        let cache =
            FsModelCache::with_client_and_max_bytes(tmp.path(), reqwest::Client::new(), 1024);
        let manifest = sample_manifest("oversized-stream", "big.onnx", url, sha256_hex(b"ignored"));

        let err = cache
            .pull(&manifest)
            .await
            .expect_err("oversized stream must fail");
        assert!(matches!(err, DomainError::Integrity(_)));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(!cache.is_installed(&manifest));
        assert_eq!(count_part_files(tmp.path()), 0);
        server.abort();

        // Also verify Content-Length header rejection against the production byte cap formula.
        let huge_header =
            b"HTTP/1.1 200 OK\r\nContent-Length: 90000000\r\nConnection: close\r\n\r\n".to_vec();
        let (url2, hits2, server2) = spawn_http_server(huge_header, 1).await;
        let default_cap_cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());
        let manifest2 = sample_manifest("oversized-cl", "big.onnx", url2, sha256_hex(b"ignored"));

        let err2 = default_cap_cache
            .pull(&manifest2)
            .await
            .expect_err("oversized content-length must fail");
        assert!(matches!(err2, DomainError::Integrity(_)));
        assert_eq!(hits2.load(Ordering::SeqCst), 1);
        assert_eq!(count_part_files(tmp.path()), 0);
        server2.abort();
    }

    #[tokio::test]
    async fn default_client_rejects_plain_http() {
        let tmp = TempDir::new().expect("temp dir");
        let (url, hits, server) = spawn_http_server(build_ok_response(b"plaintext"), 1).await;
        let cache = FsModelCache::new(tmp.path());
        let manifest = sample_manifest("https-only-model", "a.bin", url, sha256_hex(b"plaintext"));

        let err = cache
            .pull(&manifest)
            .await
            .expect_err("default client must enforce https_only");
        assert!(matches!(err, DomainError::Internal(_)));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert_eq!(count_part_files(tmp.path()), 0);
        server.abort();
    }

    #[tokio::test]
    async fn remove_deletes_installed_model_and_handles_missing() {
        let tmp = TempDir::new().expect("temp dir");
        let payload = b"removable-model";
        let (url, _, server) = spawn_http_server(build_ok_response(payload), 1).await;
        let cache = FsModelCache::with_client(tmp.path(), reqwest::Client::new());
        let manifest = sample_manifest("remove-me", "a.bin", url, sha256_hex(payload));

        assert!(!cache.remove("remove-me").await.expect("missing remove"));
        cache.pull(&manifest).await.expect("pull before remove");
        assert!(cache.is_installed(&manifest));
        assert!(cache.remove("remove-me").await.expect("installed remove"));
        assert!(!cache.is_installed(&manifest));
        assert!(!cache.remove("remove-me").await.expect("second remove"));

        server.abort();
    }
}
