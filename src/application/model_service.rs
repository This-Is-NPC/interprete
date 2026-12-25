use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::RwLock;

use crate::application::ports::{ModelRepository, SttEngine, TtsEngine, VadEngine};
use crate::domain::error::DomainError;
use crate::domain::model::{ModelRecord, builtin_catalog, find_manifest};
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind, VoiceFilter, builtin_base_voices};

pub struct ModelService {
    repo: Arc<dyn ModelRepository>,
    stt_engines: HashMap<String, Arc<dyn SttEngine>>,
    tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>>,
    vad_engine: Arc<dyn VadEngine>,
    last_used: RwLock<HashMap<String, Instant>>,
    idle_unload: Duration,
}

impl ModelService {
    pub fn new(
        repo: Arc<dyn ModelRepository>,
        stt_engines: HashMap<String, Arc<dyn SttEngine>>,
        tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>>,
        vad_engine: Arc<dyn VadEngine>,
        idle_unload_secs: u64,
    ) -> Self {
        Self {
            repo,
            stt_engines,
            tts_engines,
            vad_engine,
            last_used: RwLock::new(HashMap::new()),
            idle_unload: Duration::from_secs(idle_unload_secs),
        }
    }

    pub fn list(&self) -> Vec<ModelRecord> {
        builtin_catalog()
            .into_iter()
            .map(|manifest| {
                let installed = self.repo.is_installed(&manifest);
                let loaded = self.is_model_loaded(&manifest.id);
                ModelRecord {
                    id: manifest.id,
                    name: manifest.name,
                    kind: manifest.kind,
                    engine: manifest.engine,
                    license: manifest.license,
                    size_mb: manifest.size_mb,
                    languages: manifest.languages,
                    installed,
                    loaded,
                }
            })
            .collect()
    }

    /// Returns read-only base voices discovered from registered TTS engines and built-in catalog.
    pub fn list_base_voices(&self, filter: &VoiceFilter) -> Vec<BaseVoiceInfo> {
        let mut by_key: BTreeMap<(String, String), BaseVoiceInfo> = BTreeMap::new();
        for voice in builtin_base_voices() {
            by_key.insert((voice.engine.as_str().to_string(), voice.id.clone()), voice);
        }
        for engine in self.tts_engines.values() {
            for voice in engine.list_base_voices() {
                by_key.insert((voice.engine.as_str().to_string(), voice.id.clone()), voice);
            }
        }
        by_key
            .into_values()
            .filter(|v| v.matches_filter(filter))
            .collect()
    }

    pub async fn pull(&self, model_id: &str) -> Result<PathBuf, DomainError> {
        let manifest = find_manifest(model_id)
            .ok_or_else(|| DomainError::NotFound(format!("unknown model '{model_id}'")))?;
        if manifest.artifacts.is_empty() {
            return Err(DomainError::Validation(format!(
                "model '{model_id}' has no downloadable artifacts configured yet"
            )));
        }
        self.repo.pull(&manifest).await
    }

    pub async fn remove(&self, model_id: &str) -> Result<bool, DomainError> {
        let _ = find_manifest(model_id)
            .ok_or_else(|| DomainError::NotFound(format!("unknown model '{model_id}'")))?;
        self.unload_model(model_id).await;
        self.repo.remove(model_id).await
    }

    pub async fn resolve_stt(&self, model_id: &str) -> Result<Arc<dyn SttEngine>, DomainError> {
        let engine = self.stt_engines.get(model_id).cloned().ok_or_else(|| {
            DomainError::NotFound(format!("STT model '{model_id}' not registered"))
        })?;
        self.touch(engine.model_id()).await;
        Ok(engine)
    }

    pub async fn resolve_tts(
        &self,
        kind: TtsEngineKind,
    ) -> Result<Arc<dyn TtsEngine>, DomainError> {
        let engine = self.tts_engines.get(&kind).cloned().ok_or_else(|| {
            DomainError::NotFound(format!("TTS engine '{}' not registered", kind.as_str()))
        })?;
        self.touch(engine.model_id()).await;
        Ok(engine)
    }

    pub async fn resolve_vad(&self) -> Arc<dyn VadEngine> {
        self.touch(self.vad_engine.model_id()).await;
        Arc::clone(&self.vad_engine)
    }

    pub fn loaded_engines(&self) -> Vec<String> {
        let mut loaded = Vec::new();
        for engine in self.stt_engines.values() {
            if engine.is_loaded() {
                loaded.push(engine.model_id().to_string());
            }
        }
        for engine in self.tts_engines.values() {
            if engine.is_loaded() {
                loaded.push(engine.model_id().to_string());
            }
        }
        if self.vad_engine.is_loaded() {
            loaded.push(self.vad_engine.model_id().to_string());
        }
        loaded.sort();
        loaded
    }

    pub async fn touch(&self, model_id: &str) {
        self.last_used
            .write()
            .await
            .insert(model_id.to_string(), Instant::now());
    }

    pub async fn evict_idle(&self) -> Vec<String> {
        if self.idle_unload.is_zero() {
            return Vec::new();
        }
        let now = Instant::now();
        let mut evicted = Vec::new();
        let snapshot: Vec<(String, Instant)> = {
            let guard = self.last_used.read().await;
            guard.iter().map(|(k, v)| (k.clone(), *v)).collect()
        };
        for (model_id, ts) in snapshot {
            if now.duration_since(ts) >= self.idle_unload && self.is_model_loaded(&model_id) {
                self.unload_model(&model_id).await;
                evicted.push(model_id);
            }
        }
        evicted
    }

    async fn unload_model(&self, model_id: &str) {
        for engine in self.stt_engines.values() {
            if engine.model_id() == model_id {
                engine.unload();
            }
        }
        for engine in self.tts_engines.values() {
            if engine.model_id() == model_id {
                engine.unload();
            }
        }
        if self.vad_engine.model_id() == model_id {
            self.vad_engine.unload();
        }
        self.last_used.write().await.remove(model_id);
    }

    fn is_model_loaded(&self, model_id: &str) -> bool {
        self.stt_engines
            .values()
            .any(|e| e.model_id() == model_id && e.is_loaded())
            || self
                .tts_engines
                .values()
                .any(|e| e.model_id() == model_id && e.is_loaded())
            || (self.vad_engine.model_id() == model_id && self.vad_engine.is_loaded())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use async_trait::async_trait;

    use super::*;
    use crate::application::ports::{SynthesisOutput, TranscriptResult};
    use crate::domain::model::ModelManifest;
    use crate::domain::voice::VoiceSpec;

    struct DummyRepo;
    #[async_trait]
    impl ModelRepository for DummyRepo {
        fn is_installed(&self, _m: &ModelManifest) -> bool {
            true
        }
        fn model_dir(&self, id: &str) -> PathBuf {
            PathBuf::from(id)
        }
        async fn pull(&self, m: &ModelManifest) -> Result<PathBuf, DomainError> {
            Ok(PathBuf::from(&m.id))
        }
        async fn remove(&self, _id: &str) -> Result<bool, DomainError> {
            Ok(true)
        }
    }

    struct DummyStt(AtomicBool);
    #[async_trait]
    impl SttEngine for DummyStt {
        fn model_id(&self) -> &'static str {
            "parakeet-tdt-0.6b-v3-int8"
        }
        fn is_loaded(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
        fn unload(&self) {
            self.0.store(false, Ordering::Relaxed);
        }
        async fn transcribe(
            &self,
            _: &[f32],
            _: Option<&str>,
        ) -> Result<TranscriptResult, DomainError> {
            self.0.store(true, Ordering::Relaxed);
            Ok(TranscriptResult {
                text: "ok".into(),
                language: "pt-BR".into(),
                duration_ms: 100,
                segments: vec![],
            })
        }
    }

    struct DummyTts(AtomicBool);
    #[async_trait]
    impl TtsEngine for DummyTts {
        fn kind(&self) -> TtsEngineKind {
            TtsEngineKind::Kokoro
        }
        fn model_id(&self) -> &'static str {
            "kokoro-82m-onnx"
        }
        fn is_loaded(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
        fn unload(&self) {
            self.0.store(false, Ordering::Relaxed);
        }
        fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
            vec![]
        }
        async fn synthesize(
            &self,
            _: &VoiceSpec,
            _: &str,
            _: Option<f32>,
            _: Option<&str>,
        ) -> Result<SynthesisOutput, DomainError> {
            self.0.store(true, Ordering::Relaxed);
            Ok(SynthesisOutput {
                samples: vec![0.0; 240],
                sample_rate: 24_000,
            })
        }
    }

    struct DummyVad(AtomicBool);
    impl VadEngine for DummyVad {
        fn model_id(&self) -> &'static str {
            "silero-vad"
        }
        fn is_loaded(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
        fn unload(&self) {
            self.0.store(false, Ordering::Relaxed);
        }
        fn speech_probability(&self, _: &[f32]) -> Result<f32, DomainError> {
            self.0.store(true, Ordering::Relaxed);
            Ok(0.9)
        }
    }

    #[tokio::test]
    async fn evicts_idle_loaded_models() {
        let mut stt_map: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
        let stt = Arc::new(DummyStt(AtomicBool::new(true)));
        stt_map.insert(stt.model_id().to_string(), stt.clone());
        let mut tts_map: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
        tts_map.insert(
            TtsEngineKind::Kokoro,
            Arc::new(DummyTts(AtomicBool::new(false))),
        );
        let vad = Arc::new(DummyVad(AtomicBool::new(false)));

        let service = ModelService::new(Arc::new(DummyRepo), stt_map, tts_map, vad, 1);
        service.last_used.write().await.insert(
            stt.model_id().to_string(),
            Instant::now().checked_sub(Duration::from_secs(5)).unwrap(),
        );

        let evicted = service.evict_idle().await;
        assert_eq!(evicted, vec!["parakeet-tdt-0.6b-v3-int8"]);
        assert!(!stt.is_loaded());
    }
}
