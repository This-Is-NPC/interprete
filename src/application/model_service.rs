use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::Mutex as AsyncMutex;
use tracing::{info, warn};

use crate::application::ports::{ModelRepository, SttEngine, TtsEngine, VadEngine};
use crate::domain::error::DomainError;
use crate::domain::model::{ModelEngine, ModelRecord, builtin_catalog, find_manifest};
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind, VoiceFilter, builtin_base_voices};

#[derive(Debug, Clone, Copy)]
struct UsageEntry {
    active: usize,
    last_used: Instant,
}

/// Active usage lease for a resolved engine.
///
/// While at least one lease is live for a model, idle eviction and removal
/// will not unload that model. Dropping the lease decrements the active
/// counter and refreshes `last_used` without blocking the async runtime.
pub struct EngineLease<T: ?Sized> {
    engine: Arc<T>,
    model_id: String,
    usage: Arc<StdMutex<HashMap<String, UsageEntry>>>,
}

impl<T: ?Sized> Deref for EngineLease<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl<T: ?Sized> Drop for EngineLease<T> {
    fn drop(&mut self) {
        let mut map = lock_unpoisoned(&self.usage);
        let entry = map
            .entry(self.model_id.clone())
            .or_insert_with(|| UsageEntry {
                active: 0,
                last_used: Instant::now(),
            });
        entry.active = entry.active.saturating_sub(1);
        entry.last_used = Instant::now();
    }
}

pub struct ModelService {
    repo: Arc<dyn ModelRepository>,
    stt_engines: HashMap<String, Arc<dyn SttEngine>>,
    tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>>,
    vad_engine: Arc<dyn VadEngine>,
    usage: Arc<StdMutex<HashMap<String, UsageEntry>>>,
    model_locks: StdMutex<HashMap<String, Arc<AsyncMutex<()>>>>,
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
            usage: Arc::new(StdMutex::new(HashMap::new())),
            model_locks: StdMutex::new(HashMap::new()),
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

    pub fn has_stt_model(&self, model_id: &str) -> bool {
        self.stt_engines.contains_key(model_id)
    }

    pub fn registered_engine_names(&self) -> Vec<String> {
        let mut names = BTreeSet::new();
        for engine in self.stt_engines.values() {
            let name = find_manifest(engine.model_id()).map_or_else(
                || engine.model_id().to_string(),
                |manifest| engine_name(manifest.engine).to_string(),
            );
            names.insert(name);
        }
        for kind in self.tts_engines.keys() {
            names.insert(kind.as_str().to_string());
        }
        let vad_name = find_manifest(self.vad_engine.model_id()).map_or_else(
            || self.vad_engine.model_id().to_string(),
            |manifest| engine_name(manifest.engine).to_string(),
        );
        names.insert(vad_name);
        names.into_iter().collect()
    }

    pub fn supported_languages(&self) -> Vec<String> {
        let mut languages = BTreeSet::new();
        for manifest in builtin_catalog() {
            if self.is_model_registered(&manifest.id) {
                for lang in manifest.languages {
                    if lang != "multilingual" {
                        languages.insert(lang);
                    }
                }
            }
        }
        languages.into_iter().collect()
    }

    pub async fn preload_installed(&self, model_ids: &[String]) {
        for model_id in model_ids {
            let Some(manifest) = find_manifest(model_id) else {
                warn!(
                    target: "interprete::models",
                    model_id = %model_id,
                    "configured preload model is unknown; skipping"
                );
                continue;
            };

            let lock = self.lock_for(model_id);
            let _guard = lock.lock().await;

            if !self.repo.is_installed(&manifest) {
                info!(
                    target: "interprete::models",
                    model_id = %model_id,
                    "configured preload model is not installed; skipping"
                );
                continue;
            }

            if !self.is_model_registered(model_id) {
                warn!(
                    target: "interprete::models",
                    model_id = %model_id,
                    "configured preload model has no registered engine; skipping"
                );
                continue;
            }

            self.touch(model_id);
            info!(
                target: "interprete::models",
                model_id = %model_id,
                kind = ?manifest.kind,
                "validated installed preload model"
            );
        }
    }

    pub async fn pull(&self, model_id: &str) -> Result<PathBuf, DomainError> {
        let manifest = find_manifest(model_id)
            .ok_or_else(|| DomainError::NotFound(format!("unknown model '{model_id}'")))?;
        if manifest.artifacts.is_empty() {
            return Err(DomainError::Validation(format!(
                "model '{model_id}' has no downloadable artifacts configured yet"
            )));
        }
        let lock = self.lock_for(model_id);
        let _guard = lock.lock().await;
        self.repo.pull(&manifest).await
    }

    pub async fn remove(&self, model_id: &str) -> Result<bool, DomainError> {
        let _ = find_manifest(model_id)
            .ok_or_else(|| DomainError::NotFound(format!("unknown model '{model_id}'")))?;
        let lock = self.lock_for(model_id);
        let _guard = lock.lock().await;

        let active = lock_unpoisoned(&self.usage)
            .get(model_id)
            .map_or(0, |entry| entry.active);
        if active > 0 {
            return Err(DomainError::CapacityExhausted(format!(
                "model '{model_id}' is currently in use by {active} active request(s)"
            )));
        }

        self.unload_model_blocking(model_id).await;
        lock_unpoisoned(&self.usage).remove(model_id);
        self.repo.remove(model_id).await
    }

    pub async fn resolve_stt(
        &self,
        model_id: &str,
    ) -> Result<EngineLease<dyn SttEngine>, DomainError> {
        let engine = self.stt_engines.get(model_id).cloned().ok_or_else(|| {
            DomainError::NotFound(format!("STT model '{model_id}' not registered"))
        })?;
        let id = engine.model_id().to_string();
        let lock = self.lock_for(&id);
        let _guard = lock.lock().await;
        Ok(self.acquire_lease(&id, engine))
    }

    pub async fn resolve_tts(
        &self,
        kind: TtsEngineKind,
    ) -> Result<EngineLease<dyn TtsEngine>, DomainError> {
        let engine = self.tts_engines.get(&kind).cloned().ok_or_else(|| {
            DomainError::NotFound(format!("TTS engine '{}' not registered", kind.as_str()))
        })?;
        let id = engine.model_id().to_string();
        let lock = self.lock_for(&id);
        let _guard = lock.lock().await;
        Ok(self.acquire_lease(&id, engine))
    }

    pub async fn resolve_vad(&self) -> EngineLease<dyn VadEngine> {
        let id = self.vad_engine.model_id().to_string();
        let lock = self.lock_for(&id);
        let _guard = lock.lock().await;
        self.acquire_lease(&id, Arc::clone(&self.vad_engine))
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

    pub fn touch(&self, model_id: &str) {
        let mut map = lock_unpoisoned(&self.usage);
        let entry = map
            .entry(model_id.to_string())
            .or_insert_with(|| UsageEntry {
                active: 0,
                last_used: Instant::now(),
            });
        entry.last_used = Instant::now();
    }

    pub async fn evict_idle(&self) -> Vec<String> {
        if self.idle_unload.is_zero() {
            return Vec::new();
        }
        let now = Instant::now();
        let candidates: Vec<String> = {
            let map = lock_unpoisoned(&self.usage);
            map.iter()
                .filter(|(_, entry)| {
                    entry.active == 0
                        && now.saturating_duration_since(entry.last_used) >= self.idle_unload
                })
                .map(|(id, _)| id.clone())
                .collect()
        };

        let mut evicted = Vec::new();
        for model_id in candidates {
            let lock = self.lock_for(&model_id);
            let _guard = lock.lock().await;

            let still_idle = {
                let map = lock_unpoisoned(&self.usage);
                map.get(&model_id).is_some_and(|entry| {
                    entry.active == 0
                        && Instant::now().saturating_duration_since(entry.last_used)
                            >= self.idle_unload
                })
            };

            if !still_idle || !self.is_model_loaded(&model_id) {
                continue;
            }

            self.unload_model_blocking(&model_id).await;
            lock_unpoisoned(&self.usage).remove(&model_id);
            evicted.push(model_id);
        }
        evicted
    }

    fn lock_for(&self, model_id: &str) -> Arc<AsyncMutex<()>> {
        let mut locks = lock_unpoisoned(&self.model_locks);
        Arc::clone(
            locks
                .entry(model_id.to_string())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    fn acquire_lease<T: ?Sized>(&self, model_id: &str, engine: Arc<T>) -> EngineLease<T> {
        let mut map = lock_unpoisoned(&self.usage);
        let entry = map
            .entry(model_id.to_string())
            .or_insert_with(|| UsageEntry {
                active: 0,
                last_used: Instant::now(),
            });
        entry.active = entry.active.saturating_add(1);
        entry.last_used = Instant::now();
        EngineLease {
            engine,
            model_id: model_id.to_string(),
            usage: Arc::clone(&self.usage),
        }
    }

    async fn unload_model_blocking(&self, model_id: &str) {
        let stt: Vec<Arc<dyn SttEngine>> = self
            .stt_engines
            .values()
            .filter(|e| e.model_id() == model_id)
            .cloned()
            .collect();
        let tts: Vec<Arc<dyn TtsEngine>> = self
            .tts_engines
            .values()
            .filter(|e| e.model_id() == model_id)
            .cloned()
            .collect();
        let vad = (self.vad_engine.model_id() == model_id).then(|| Arc::clone(&self.vad_engine));

        if stt.is_empty() && tts.is_empty() && vad.is_none() {
            return;
        }

        let _ = tokio::task::spawn_blocking(move || {
            for engine in stt {
                engine.unload();
            }
            for engine in tts {
                engine.unload();
            }
            if let Some(engine) = vad {
                engine.unload();
            }
        })
        .await;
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

    fn is_model_registered(&self, model_id: &str) -> bool {
        self.stt_engines.values().any(|e| e.model_id() == model_id)
            || self.tts_engines.values().any(|e| e.model_id() == model_id)
            || self.vad_engine.model_id() == model_id
    }
}

const fn engine_name(engine: ModelEngine) -> &'static str {
    match engine {
        ModelEngine::ParakeetTdt => "parakeet_tdt",
        ModelEngine::Whisper => "whisper",
        ModelEngine::Supertonic => "supertonic",
        ModelEngine::Kokoro => "kokoro",
        ModelEngine::PocketTts => "pocket_tts",
        ModelEngine::Piper => "piper",
        ModelEngine::SileroVad => "silero_vad",
    }
}

fn lock_unpoisoned<T>(mutex: &StdMutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use async_trait::async_trait;

    use super::*;
    use crate::application::ports::{SynthesisOutput, TranscriptResult, VadStream};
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

    struct DummyVadStream;
    #[async_trait]
    impl VadStream for DummyVadStream {
        async fn speech_probability(&mut self, _: &[f32]) -> Result<f32, DomainError> {
            Ok(0.9)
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
        fn new_stream(&self) -> Result<Box<dyn VadStream>, DomainError> {
            self.0.store(true, Ordering::Relaxed);
            Ok(Box::new(DummyVadStream))
        }
    }

    fn build_service(stt_loaded: bool) -> (ModelService, Arc<DummyStt>) {
        let mut stt_map: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
        let stt = Arc::new(DummyStt(AtomicBool::new(stt_loaded)));
        stt_map.insert(stt.model_id().to_string(), stt.clone());
        let mut tts_map: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
        tts_map.insert(
            TtsEngineKind::Kokoro,
            Arc::new(DummyTts(AtomicBool::new(false))),
        );
        let vad = Arc::new(DummyVad(AtomicBool::new(false)));

        let service = ModelService::new(Arc::new(DummyRepo), stt_map, tts_map, vad, 1);
        (service, stt)
    }

    #[tokio::test]
    async fn evicts_idle_loaded_models() {
        let (service, stt) = build_service(true);
        lock_unpoisoned(&service.usage).insert(
            stt.model_id().to_string(),
            UsageEntry {
                active: 0,
                last_used: Instant::now().checked_sub(Duration::from_secs(5)).unwrap(),
            },
        );

        let evicted = service.evict_idle().await;
        assert_eq!(evicted, vec!["parakeet-tdt-0.6b-v3-int8"]);
        assert!(!stt.is_loaded());
    }

    #[tokio::test]
    async fn active_lease_prevents_idle_eviction() {
        let (service, stt) = build_service(true);
        let lease = service.resolve_stt(stt.model_id()).await.unwrap();

        // Backdate last_used while the lease is still active.
        lock_unpoisoned(&service.usage)
            .get_mut(stt.model_id())
            .unwrap()
            .last_used = Instant::now().checked_sub(Duration::from_secs(5)).unwrap();

        let evicted_while_leased = service.evict_idle().await;
        assert_eq!(evicted_while_leased, Vec::<String>::new());
        assert!(stt.is_loaded());

        // Dropping the lease decrements active to 0 and refreshes last_used.
        drop(lease);
        assert_eq!(service.evict_idle().await, Vec::<String>::new());
        assert!(stt.is_loaded());

        // Once idle past threshold with zero active leases, eviction succeeds.
        lock_unpoisoned(&service.usage)
            .get_mut(stt.model_id())
            .unwrap()
            .last_used = Instant::now().checked_sub(Duration::from_secs(5)).unwrap();

        let evicted = service.evict_idle().await;
        assert_eq!(evicted, vec!["parakeet-tdt-0.6b-v3-int8"]);
        assert!(!stt.is_loaded());
    }

    #[test]
    fn reports_registered_engines_and_languages() {
        let (service, stt) = build_service(false);
        assert!(service.has_stt_model(stt.model_id()));
        assert!(!service.has_stt_model("whisper-small-int8"));
        assert_eq!(
            service.registered_engine_names(),
            vec!["kokoro", "parakeet_tdt", "silero_vad"]
        );
        assert_eq!(
            service.supported_languages(),
            vec!["en-GB", "en-US", "es", "fr", "pt", "pt-BR"]
        );
    }
}
