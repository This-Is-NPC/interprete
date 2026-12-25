use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::adapters::driven::model_cache::FsModelCache;
use crate::adapters::driven::opus_codec::LibOpusCodec;
use crate::adapters::driven::ort_runtime::{LocalSystemDiagnostics, OrtRuntime};
use crate::adapters::driven::stt_parakeet::{PARAKEET_MODEL_ID, ParakeetSttEngine};
use crate::adapters::driven::stt_whisper::{WHISPER_MODEL_ID, WhisperSttEngine};
use crate::adapters::driven::tts_kokoro::{KOKORO_MODEL_ID, KokoroTtsEngine};
use crate::adapters::driven::tts_piper::{PIPER_MODEL_ID, PiperTtsEngine};
use crate::adapters::driven::tts_pocket::{POCKET_TTS_MODEL_ID, PocketTtsEngine};
use crate::adapters::driven::tts_supertonic::{SUPERTONIC_MODEL_ID, SupertonicTtsEngine};
use crate::adapters::driven::vad_silero::{SILERO_VAD_MODEL_ID, SileroVadEngine};
use crate::adapters::driving::http::HttpState;
use crate::application::audio_service::AudioService;
use crate::application::health_service::HealthService;
use crate::application::model_service::ModelService;
use crate::application::ports::{
    AudioCodec, ModelRepository, SttEngine, SystemDiagnostics, TtsEngine, VadEngine,
};
use crate::application::realtime_service::RealtimeService;
use crate::composition::config::AppConfig;
use crate::domain::voice::{TtsEngineKind, VoiceSpec};

const MAX_CONCURRENT_WS_SESSIONS: usize = 16;
const POCKET_TTS_MAX_INTRA_THREADS: usize = 4;

pub struct AppContainer {
    pub models: Arc<ModelService>,
    pub audio: Arc<AudioService>,
    pub health: Arc<HealthService>,
    pub realtime: Arc<RealtimeService>,
    pub config: AppConfig,
    pub shutdown: CancellationToken,
    pub ws_semaphore: Arc<Semaphore>,
}

impl AppContainer {
    pub fn build(config: AppConfig) -> Self {
        let data_dir = config.resolved_data_dir();
        let ort_runtime = OrtRuntime::new(
            config.runtime.intra_threads,
            config.runtime.ort_dylib_path.clone(),
        );

        let model_repo: Arc<dyn ModelRepository> = Arc::new(FsModelCache::new(&data_dir));
        let audio_codec: Arc<dyn AudioCodec> = Arc::new(LibOpusCodec::new());

        let mut stt_engines: HashMap<String, Arc<dyn SttEngine>> = HashMap::new();
        stt_engines.insert(
            PARAKEET_MODEL_ID.to_string(),
            Arc::new(ParakeetSttEngine::new(
                model_repo.model_dir(PARAKEET_MODEL_ID),
                ort_runtime.clone(),
            )),
        );
        stt_engines.insert(
            WHISPER_MODEL_ID.to_string(),
            Arc::new(WhisperSttEngine::new(
                model_repo.model_dir(WHISPER_MODEL_ID),
                ort_runtime.clone(),
            )),
        );

        let mut tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>> = HashMap::new();
        tts_engines.insert(
            TtsEngineKind::Supertonic,
            Arc::new(SupertonicTtsEngine::new(
                model_repo.model_dir(SUPERTONIC_MODEL_ID),
                ort_runtime.clone(),
            )),
        );
        tts_engines.insert(
            TtsEngineKind::Kokoro,
            Arc::new(KokoroTtsEngine::new(
                model_repo.model_dir(KOKORO_MODEL_ID),
                ort_runtime.clone(),
            )),
        );
        tts_engines.insert(
            TtsEngineKind::PocketTts,
            Arc::new(PocketTtsEngine::new(
                model_repo.model_dir(POCKET_TTS_MODEL_ID),
                ort_runtime.with_max_intra_threads(POCKET_TTS_MAX_INTRA_THREADS),
            )),
        );
        tts_engines.insert(
            TtsEngineKind::Piper,
            Arc::new(PiperTtsEngine::new(
                model_repo.model_dir(PIPER_MODEL_ID),
                ort_runtime.clone(),
            )),
        );

        let vad_engine: Arc<dyn VadEngine> = Arc::new(SileroVadEngine::new(
            model_repo.model_dir(SILERO_VAD_MODEL_ID),
            ort_runtime,
        ));

        Self::with_dependencies(
            config,
            model_repo,
            audio_codec,
            stt_engines,
            tts_engines,
            vad_engine,
        )
    }

    pub fn with_dependencies(
        config: AppConfig,
        model_repo: Arc<dyn ModelRepository>,
        audio_codec: Arc<dyn AudioCodec>,
        stt_engines: HashMap<String, Arc<dyn SttEngine>>,
        tts_engines: HashMap<TtsEngineKind, Arc<dyn TtsEngine>>,
        vad_engine: Arc<dyn VadEngine>,
    ) -> Self {
        let active_sessions = Arc::new(AtomicUsize::new(0));
        let shutdown = CancellationToken::new();
        let ws_semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_WS_SESSIONS));
        let models = Arc::new(ModelService::new(
            model_repo,
            stt_engines,
            tts_engines,
            vad_engine,
            config.runtime.idle_unload_secs,
        ));
        let audio = Arc::new(AudioService::new(
            Arc::clone(&models),
            Arc::clone(&audio_codec),
            config.defaults.stt_model.clone(),
            config.runtime.max_stt_concurrency,
            config.runtime.max_tts_concurrency,
        ));
        let diagnostics: Arc<dyn SystemDiagnostics> = Arc::new(LocalSystemDiagnostics::new(
            config.runtime.ort_dylib_path.clone(),
        ));
        let health = Arc::new(HealthService::new(
            Arc::clone(&models),
            Arc::clone(&active_sessions),
            diagnostics,
        ));
        let realtime = Arc::new(RealtimeService::new(
            Arc::clone(&models),
            Arc::clone(&audio),
            audio_codec,
            VoiceSpec::from_base_voice(config.defaults.tts_voice.clone()),
            active_sessions,
        ));

        Self {
            models,
            audio,
            health,
            realtime,
            config,
            shutdown,
            ws_semaphore,
        }
    }

    pub fn http_state(&self) -> HttpState {
        HttpState {
            health: Arc::clone(&self.health),
            models: Arc::clone(&self.models),
            audio: Arc::clone(&self.audio),
            realtime: Arc::clone(&self.realtime),
            auth_token: self.config.server.auth_token.clone(),
            shutdown: self.shutdown.clone(),
            ws_semaphore: Arc::clone(&self.ws_semaphore),
        }
    }

    pub fn spawn_idle_eviction(&self) -> tokio::task::JoinHandle<()> {
        let models = Arc::clone(&self.models);
        let shutdown = self.shutdown.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            loop {
                tokio::select! {
                    () = shutdown.cancelled() => break,
                    _ = ticker.tick() => {
                        let evicted = models.evict_idle().await;
                        for model_id in evicted {
                            tracing::info!(
                                target: "interprete::models",
                                model_id = %model_id,
                                "evicted idle model"
                            );
                        }
                    }
                }
            }
        })
    }
}

pub fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .json()
        .with_env_filter(filter)
        .try_init();
}
