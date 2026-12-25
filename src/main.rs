use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::Parser;
use interprete::adapters::driving::cli::{
    Cli, CliAudioFormat, Commands, ModelsAction, VoicesAction,
};
use interprete::adapters::driving::http::{serve_tcp, serve_unix};
use interprete::application::audio_service::SpeechRequest;
use interprete::composition::app::{AppContainer, init_tracing};
use interprete::composition::config::{AppConfig, BindTarget};
use interprete::domain::audio::{AudioFormat, STT_SAMPLE_RATE, resample_mono};
use interprete::domain::error::DomainError;
use interprete::domain::voice::{TtsEngineKind, VoiceFilter, VoiceSpec};
use serde::Serialize;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error [{}]: {err}", err.code());
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), DomainError> {
    let mut cfg = AppConfig::load(cli.config.as_deref())?;
    if let Some(dir) = cli.data_dir.filter(|d| !d.as_os_str().is_empty()) {
        cfg.storage.data_dir = Some(dir);
    }

    match cli.command {
        Commands::Serve {
            socket,
            listen,
            auth_token,
        } => run_serve(cfg, socket, listen, auth_token).await,
        Commands::Models { action } => run_models(cfg, action).await,
        Commands::Voices { action } => run_voices(cfg, action),
        Commands::Speak {
            text,
            voice,
            format,
            output,
        } => run_speak(cfg, text, voice, format, output).await,
        Commands::Doctor { json } => run_doctor(cfg, json),
        Commands::Bench { iterations, json } => {
            let app = AppContainer::build(cfg);
            run_bench(&app, iterations, json).await
        }
    }
}

async fn run_serve(
    mut cfg: AppConfig,
    socket: Option<PathBuf>,
    listen: Option<String>,
    auth_token: Option<String>,
) -> Result<(), DomainError> {
    init_tracing();
    if let Some(sock) = socket.filter(|p| !p.as_os_str().is_empty()) {
        cfg.server.socket = Some(sock);
        cfg.server.listen = None;
    }
    if let Some(addr) = listen
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        cfg.server.listen = Some(addr);
    }
    if let Some(tok) = auth_token
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        cfg.server.auth_token = Some(tok);
    }

    let target = cfg.resolve_and_validate_bind()?;
    let app = AppContainer::build(cfg);
    app.models
        .preload_installed(&app.config.runtime.preload)
        .await;
    let mut eviction = app.spawn_idle_eviction();
    let state = app.http_state();

    let result = match target {
        BindTarget::Tcp(addr) => {
            tracing::info!(target: "interprete::server", listen = %addr, "starting TCP server");
            serve_tcp(addr, state).await
        }
        BindTarget::Unix(path) => {
            tracing::info!(target: "interprete::server", socket = %path.display(), "starting Unix socket server");
            serve_unix(&path, state).await
        }
    };

    app.shutdown.cancel();
    if tokio::time::timeout(Duration::from_secs(2), &mut eviction)
        .await
        .is_err()
    {
        eviction.abort();
    }

    result
}

async fn run_models(cfg: AppConfig, action: ModelsAction) -> Result<(), DomainError> {
    let app = AppContainer::build(cfg);
    match action {
        ModelsAction::List { json } => {
            let models = app.models.list();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&models)
                        .map_err(|e| DomainError::Internal(e.to_string()))?
                );
            } else {
                for m in models {
                    println!(
                        "{:<28} {:<5} {:>4} MB  installed={:<5}  loaded={}",
                        m.id,
                        format!("{:?}", m.kind).to_lowercase(),
                        m.size_mb,
                        m.installed,
                        m.loaded
                    );
                }
            }
            Ok(())
        }
        ModelsAction::Pull { model_id } => {
            let dir = app.models.pull(&model_id).await?;
            println!("Installed {model_id} into {}", dir.display());
            Ok(())
        }
        ModelsAction::Remove { model_id } => {
            let removed = app.models.remove(&model_id).await?;
            if removed {
                println!("Removed {model_id}");
            } else {
                println!("Model {model_id} was not installed");
            }
            Ok(())
        }
    }
}

fn run_voices(cfg: AppConfig, action: VoicesAction) -> Result<(), DomainError> {
    let app = AppContainer::build(cfg);
    match action {
        VoicesAction::List { language, json } => {
            let voices = app.audio.list_base_voices(&VoiceFilter {
                language,
                engine: None,
            });
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&voices)
                        .map_err(|e| DomainError::Internal(e.to_string()))?
                );
            } else {
                for v in voices {
                    println!("{:<18} {:<8} {}", v.id, v.language, v.engine.as_str());
                }
            }
            Ok(())
        }
    }
}

async fn run_speak(
    cfg: AppConfig,
    text: String,
    voice: Option<String>,
    format: CliAudioFormat,
    output: Option<PathBuf>,
) -> Result<(), DomainError> {
    let Some(output_path) = output.filter(|p| !p.as_os_str().is_empty()) else {
        return Err(DomainError::Validation(
            "--output PATH or --output - is required".into(),
        ));
    };

    let resolved_voice = voice
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| cfg.defaults.tts_voice.clone());
    let app = AppContainer::build(cfg);
    let fmt = AudioFormat::from(format);
    let bytes = app
        .audio
        .synthesize_speech(SpeechRequest {
            voice: VoiceSpec::from_base_voice(resolved_voice),
            input: text,
            response_format: fmt,
            speed: None,
            language: None,
            fx: None,
        })
        .await?;

    if output_path.as_os_str() == "-" {
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(&bytes)
            .map_err(|e| DomainError::Internal(format!("write stdout failed: {e}")))?;
        stdout
            .flush()
            .map_err(|e| DomainError::Internal(format!("flush stdout failed: {e}")))?;
        eprintln!("Wrote {} bytes to stdout", bytes.len());
    } else {
        tokio::fs::write(&output_path, &bytes)
            .await
            .map_err(|e| DomainError::Internal(e.to_string()))?;
        eprintln!("Wrote {} bytes to {}", bytes.len(), output_path.display());
    }
    Ok(())
}

fn run_doctor(cfg: AppConfig, json: bool) -> Result<(), DomainError> {
    let app = AppContainer::build(cfg);
    let report = app.health.doctor();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|e| DomainError::Internal(e.to_string()))?
        );
    } else {
        println!("Arch:             {}", report.arch);
        println!("CPU threads:      {}", report.cpu_threads);
        println!("CPU SIMD:         {}", report.cpu_features.join(", "));
        println!(
            "ONNX Runtime:     {}",
            if report.ort_dylib_available {
                "available"
            } else {
                "missing (set ORT_DYLIB_PATH)"
            }
        );
        println!("RSS memory:       {:.1} MB", report.rss_mb);
        println!(
            "Models installed: {}/{}",
            report.models.iter().filter(|m| m.installed).count(),
            report.models.len()
        );
    }
    Ok(())
}

const BENCH_SAMPLE_TEXT: &str = "Olá! Teste de latência em português brasileiro.";
const BENCH_LANGUAGE: &str = "pt-BR";
const BENCH_MIN_ITERATIONS: usize = 1;
const BENCH_MAX_ITERATIONS: usize = 20;
const VAD_FRAME_SAMPLES: usize = 512;
const VAD_FRAME_MS: f64 = 32.0;
const VAD_FRAMES_PER_ITERATION: usize = 20;
const SILERO_VAD_ID: &str = "silero-vad";

struct TtsBenchTarget {
    engine: &'static str,
    model_id: &'static str,
    kind: TtsEngineKind,
    voice: &'static str,
}

const TTS_BENCH_TARGETS: &[TtsBenchTarget] = &[
    TtsBenchTarget {
        engine: "supertonic",
        model_id: "supertonic-2-onnx",
        kind: TtsEngineKind::Supertonic,
        voice: "M1",
    },
    TtsBenchTarget {
        engine: "pocket_tts",
        model_id: "pocket-tts-onnx",
        kind: TtsEngineKind::PocketTts,
        voice: "default_pt",
    },
    TtsBenchTarget {
        engine: "piper",
        model_id: "piper-pt-br-faber",
        kind: TtsEngineKind::Piper,
        voice: "faber",
    },
    TtsBenchTarget {
        engine: "kokoro",
        model_id: "kokoro-82m-onnx",
        kind: TtsEngineKind::Kokoro,
        voice: "pm_alex",
    },
];

struct SttBenchTarget {
    engine: &'static str,
    model_id: &'static str,
}

const STT_BENCH_TARGETS: &[SttBenchTarget] = &[
    SttBenchTarget {
        engine: "parakeet_tdt",
        model_id: "parakeet-tdt-0.6b-v3-int8",
    },
    SttBenchTarget {
        engine: "whisper",
        model_id: "whisper-small-int8",
    },
];

#[derive(Debug, Clone, Serialize)]
struct BenchEntry {
    category: &'static str,
    engine: &'static str,
    model: &'static str,
    status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cold_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warm_median_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warm_p95_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_duration_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rtf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transcript_preview_len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frames_measured: Option<usize>,
}

impl BenchEntry {
    fn skipped(category: &'static str, engine: &'static str, model: &'static str) -> Self {
        Self::with_status(category, engine, model, "skipped (not installed)")
    }

    fn with_status(
        category: &'static str,
        engine: &'static str,
        model: &'static str,
        status: impl Into<String>,
    ) -> Self {
        Self {
            category,
            engine,
            model,
            status: status.into(),
            cold_ms: None,
            warm_median_ms: None,
            warm_p95_ms: None,
            audio_duration_ms: None,
            rtf: None,
            transcript_preview_len: None,
            frames_measured: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    arch: &'static str,
    cpu_threads: usize,
    cpu_features: Vec<&'static str>,
    ort_dylib_available: bool,
    iterations: usize,
    sample_text: &'static str,
    speech_probe_source: String,
    results: Vec<BenchEntry>,
}

async fn run_bench(app: &AppContainer, iterations: usize, json: bool) -> Result<(), DomainError> {
    let report = collect_bench_report(app, iterations).await?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|e| DomainError::Internal(e.to_string()))?
        );
    } else {
        print_bench_table(&report);
    }
    Ok(())
}

async fn collect_bench_report(
    app: &AppContainer,
    iterations: usize,
) -> Result<BenchReport, DomainError> {
    if !(BENCH_MIN_ITERATIONS..=BENCH_MAX_ITERATIONS).contains(&iterations) {
        return Err(DomainError::Validation(format!(
            "iterations must be within {BENCH_MIN_ITERATIONS}..={BENCH_MAX_ITERATIONS}"
        )));
    }

    let doctor = app.health.doctor();
    let installed_models: HashSet<String> = app
        .models
        .list()
        .into_iter()
        .filter(|m| m.installed)
        .map(|m| m.id)
        .collect();

    let (mut results, captured_probe) = bench_tts_engines(app, &installed_models, iterations).await;

    let (speech_pcm_16k, speech_probe_source) = captured_probe.unwrap_or_else(|| {
        (
            synthetic_speech_probe_16k(),
            "synthetic 2.0s 16kHz speech-band probe".to_string(),
        )
    });

    results.extend(bench_stt_engines(app, &installed_models, &speech_pcm_16k, iterations).await);
    results.push(bench_vad_engine(app, &installed_models, &speech_pcm_16k, iterations).await);

    Ok(BenchReport {
        arch: doctor.arch,
        cpu_threads: doctor.cpu_threads,
        cpu_features: doctor.cpu_features,
        ort_dylib_available: doctor.ort_dylib_available,
        iterations,
        sample_text: BENCH_SAMPLE_TEXT,
        speech_probe_source,
        results,
    })
}

async fn bench_tts_engines(
    app: &AppContainer,
    installed_models: &HashSet<String>,
    iterations: usize,
) -> (Vec<BenchEntry>, Option<(Vec<f32>, String)>) {
    let mut results = Vec::with_capacity(TTS_BENCH_TARGETS.len());
    let mut speech_probe: Option<(Vec<f32>, String)> = None;

    for target in TTS_BENCH_TARGETS {
        if !installed_models.contains(target.model_id) {
            results.push(BenchEntry::skipped("tts", target.engine, target.model_id));
            continue;
        }

        let (entry, maybe_audio) = bench_single_tts(app, target, iterations).await;
        if speech_probe.is_none()
            && let Some((samples, sample_rate)) = maybe_audio
            && !samples.is_empty()
            && let Ok(pcm_16k) = resample_mono(&samples, sample_rate, STT_SAMPLE_RATE)
            && !pcm_16k.is_empty()
        {
            speech_probe = Some((pcm_16k, format!("tts:{} ({})", target.engine, target.voice)));
        }
        results.push(entry);
    }

    (results, speech_probe)
}

async fn bench_single_tts(
    app: &AppContainer,
    target: &TtsBenchTarget,
    iterations: usize,
) -> (BenchEntry, Option<(Vec<f32>, u32)>) {
    let voice = VoiceSpec {
        engine: target.kind,
        voice: Some(target.voice.to_string()),
        ..VoiceSpec::default()
    };

    let cold_start = Instant::now();
    let cold_audio = match app
        .audio
        .synthesize_sentence_pcm(&voice, BENCH_SAMPLE_TEXT, None, Some(BENCH_LANGUAGE))
        .await
    {
        Ok(audio) => audio,
        Err(err) => {
            return (
                BenchEntry::with_status(
                    "tts",
                    target.engine,
                    target.model_id,
                    format!("error: {err}"),
                ),
                None,
            );
        }
    };
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;

    let mut warm_latencies_ms = Vec::with_capacity(iterations);
    let mut measured_audio_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        match app
            .audio
            .synthesize_sentence_pcm(&voice, BENCH_SAMPLE_TEXT, None, Some(BENCH_LANGUAGE))
            .await
        {
            Ok((samples, sample_rate)) => {
                warm_latencies_ms.push(start.elapsed().as_secs_f64() * 1000.0);
                let duration_ms = if sample_rate > 0 {
                    samples.len() as f64 * 1000.0 / f64::from(sample_rate)
                } else {
                    0.0
                };
                measured_audio_ms.push(duration_ms);
            }
            Err(err) => {
                return (
                    BenchEntry::with_status(
                        "tts",
                        target.engine,
                        target.model_id,
                        format!("error: {err}"),
                    ),
                    Some(cold_audio),
                );
            }
        }
    }

    let warm_median_ms = percentile_ms(&warm_latencies_ms, 50.0);
    let warm_p95_ms = percentile_ms(&warm_latencies_ms, 95.0);
    let audio_duration_ms = percentile_ms(&measured_audio_ms, 50.0);
    let rtf = (audio_duration_ms > 0.0).then_some(warm_median_ms / audio_duration_ms);

    let entry = BenchEntry {
        category: "tts",
        engine: target.engine,
        model: target.model_id,
        status: "ok".to_string(),
        cold_ms: Some(cold_ms),
        warm_median_ms: Some(warm_median_ms),
        warm_p95_ms: Some(warm_p95_ms),
        audio_duration_ms: Some(audio_duration_ms),
        rtf,
        transcript_preview_len: None,
        frames_measured: None,
    };

    (entry, Some(cold_audio))
}

async fn bench_stt_engines(
    app: &AppContainer,
    installed_models: &HashSet<String>,
    speech_pcm_16k: &[f32],
    iterations: usize,
) -> Vec<BenchEntry> {
    let mut results = Vec::with_capacity(STT_BENCH_TARGETS.len());
    for target in STT_BENCH_TARGETS {
        if !installed_models.contains(target.model_id) {
            results.push(BenchEntry::skipped("stt", target.engine, target.model_id));
            continue;
        }
        if !app.models.has_stt_model(target.model_id) {
            results.push(BenchEntry::with_status(
                "stt",
                target.engine,
                target.model_id,
                "skipped (engine not registered)",
            ));
            continue;
        }
        results.push(bench_single_stt(app, target, speech_pcm_16k, iterations).await);
    }
    results
}

async fn bench_single_stt(
    app: &AppContainer,
    target: &SttBenchTarget,
    speech_pcm_16k: &[f32],
    iterations: usize,
) -> BenchEntry {
    let audio_duration_ms = speech_pcm_16k.len() as f64 * 1000.0 / f64::from(STT_SAMPLE_RATE);

    let cold_start = Instant::now();
    let cold_res = match app
        .audio
        .transcribe_pcm16k(speech_pcm_16k, Some(target.model_id), Some(BENCH_LANGUAGE))
        .await
    {
        Ok(res) => res,
        Err(err) => {
            return BenchEntry::with_status(
                "stt",
                target.engine,
                target.model_id,
                format!("error: {err}"),
            );
        }
    };
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    let mut transcript_preview_len = cold_res.text.trim().chars().count();

    let mut warm_latencies_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        match app
            .audio
            .transcribe_pcm16k(speech_pcm_16k, Some(target.model_id), Some(BENCH_LANGUAGE))
            .await
        {
            Ok(res) => {
                warm_latencies_ms.push(start.elapsed().as_secs_f64() * 1000.0);
                transcript_preview_len = res.text.trim().chars().count();
            }
            Err(err) => {
                return BenchEntry::with_status(
                    "stt",
                    target.engine,
                    target.model_id,
                    format!("error: {err}"),
                );
            }
        }
    }

    let warm_median_ms = percentile_ms(&warm_latencies_ms, 50.0);
    let warm_p95_ms = percentile_ms(&warm_latencies_ms, 95.0);
    let rtf = (audio_duration_ms > 0.0).then_some(warm_median_ms / audio_duration_ms);

    BenchEntry {
        category: "stt",
        engine: target.engine,
        model: target.model_id,
        status: "ok".to_string(),
        cold_ms: Some(cold_ms),
        warm_median_ms: Some(warm_median_ms),
        warm_p95_ms: Some(warm_p95_ms),
        audio_duration_ms: Some(audio_duration_ms),
        rtf,
        transcript_preview_len: Some(transcript_preview_len),
        frames_measured: None,
    }
}

async fn bench_vad_engine(
    app: &AppContainer,
    installed_models: &HashSet<String>,
    speech_pcm_16k: &[f32],
    iterations: usize,
) -> BenchEntry {
    if !installed_models.contains(SILERO_VAD_ID) {
        return BenchEntry::skipped("vad", "silero_vad", SILERO_VAD_ID);
    }

    let vad = app.models.resolve_vad().await;
    let mut stream = match vad.new_stream() {
        Ok(stream) => stream,
        Err(err) => {
            return BenchEntry::with_status(
                "vad",
                "silero_vad",
                SILERO_VAD_ID,
                format!("error: {err}"),
            );
        }
    };

    let warmup_frame = vad_frame_at(speech_pcm_16k, 0);
    let cold_start = Instant::now();
    if let Err(err) = stream.speech_probability(&warmup_frame).await {
        return BenchEntry::with_status(
            "vad",
            "silero_vad",
            SILERO_VAD_ID,
            format!("error: {err}"),
        );
    }
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;

    let total_frames = iterations.saturating_mul(VAD_FRAMES_PER_ITERATION);
    let mut frame_latencies_ms = Vec::with_capacity(total_frames);
    for idx in 1..=total_frames {
        let frame = vad_frame_at(speech_pcm_16k, idx);
        let start = Instant::now();
        if let Err(err) = stream.speech_probability(&frame).await {
            return BenchEntry::with_status(
                "vad",
                "silero_vad",
                SILERO_VAD_ID,
                format!("error: {err}"),
            );
        }
        frame_latencies_ms.push(start.elapsed().as_secs_f64() * 1000.0);
    }

    let warm_median_ms = percentile_ms(&frame_latencies_ms, 50.0);
    let warm_p95_ms = percentile_ms(&frame_latencies_ms, 95.0);

    BenchEntry {
        category: "vad",
        engine: "silero_vad",
        model: SILERO_VAD_ID,
        status: "ok".to_string(),
        cold_ms: Some(cold_ms),
        warm_median_ms: Some(warm_median_ms),
        warm_p95_ms: Some(warm_p95_ms),
        audio_duration_ms: Some(VAD_FRAME_MS),
        rtf: Some(warm_median_ms / VAD_FRAME_MS),
        transcript_preview_len: None,
        frames_measured: Some(total_frames),
    }
}

fn percentile_ms(values: &[f64], percentile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = (percentile / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn synthetic_speech_probe_16k() -> Vec<f32> {
    const DURATION_SECS: usize = 2;
    let total_samples = STT_SAMPLE_RATE as usize * DURATION_SECS;
    let sr = STT_SAMPLE_RATE as f32;
    (0..total_samples)
        .map(|i| {
            let t = i as f32 / sr;
            let envelope = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.5 * t).sin();
            let f0 = 180.0 + 35.0 * (2.0 * std::f32::consts::PI * 1.2 * t).sin();
            let signal = 0.50 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                + 0.30 * (2.0 * std::f32::consts::PI * 520.0 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * 1350.0 * t).sin();
            (signal * envelope * 0.35).clamp(-1.0, 1.0)
        })
        .collect()
}

fn vad_frame_at(pcm_16k: &[f32], frame_idx: usize) -> [f32; VAD_FRAME_SAMPLES] {
    let mut frame = [0.0_f32; VAD_FRAME_SAMPLES];
    if pcm_16k.is_empty() {
        return frame;
    }
    let start = (frame_idx.saturating_mul(VAD_FRAME_SAMPLES)) % pcm_16k.len();
    for (offset, dst) in frame.iter_mut().enumerate() {
        *dst = pcm_16k[(start + offset) % pcm_16k.len()];
    }
    frame
}

fn format_opt_ms(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_string(), |v| format!("{v:.2}"))
}

fn format_opt_audio_ms(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_string(), |v| format!("{v:.1}"))
}

fn format_opt_rtf(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_string(), |v| format!("{v:.3}"))
}

fn print_bench_table(report: &BenchReport) {
    println!(
        "# Interprete CPU Benchmark ({}, {} threads, iterations={}, probe={})",
        report.arch, report.cpu_threads, report.iterations, report.speech_probe_source
    );
    println!();
    println!(
        "| Engine | Model | Status | Cold ms | Warm Median ms | Warm p95 ms | Audio ms | RTF |"
    );
    println!("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |");
    for row in &report.results {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            row.engine,
            row.model,
            row.status,
            format_opt_ms(row.cold_ms),
            format_opt_ms(row.warm_median_ms),
            format_opt_ms(row.warm_p95_ms),
            format_opt_audio_ms(row.audio_duration_ms),
            format_opt_rtf(row.rtf),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_ms_computes_median_and_p95() {
        assert_eq!(percentile_ms(&[], 50.0).to_bits(), 0);
        assert!((percentile_ms(&[42.0], 50.0) - 42.0).abs() < 1e-9);
        assert!((percentile_ms(&[30.0, 10.0, 20.0], 50.0) - 20.0).abs() < 1e-9);
        assert!((percentile_ms(&[40.0, 10.0, 30.0, 20.0], 50.0) - 25.0).abs() < 1e-9);
        let p95 = percentile_ms(&[10.0, 20.0, 30.0], 95.0);
        assert!((p95 - 29.0).abs() < 1e-9);
    }

    #[test]
    fn synthetic_probe_and_vad_frame_slicing_are_valid() {
        let probe = synthetic_speech_probe_16k();
        assert_eq!(probe.len(), STT_SAMPLE_RATE as usize * 2);
        assert!(probe.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(probe.iter().any(|s| s.abs() > 0.05));

        let frame = vad_frame_at(&probe, 0);
        assert_eq!(frame.len(), VAD_FRAME_SAMPLES);
        assert!((frame[0] - probe[0]).abs() < f32::EPSILON);

        let wrapped = vad_frame_at(&[0.25_f32, -0.5], 3);
        assert_eq!(wrapped.len(), VAD_FRAME_SAMPLES);
        assert!((wrapped[0] - 0.25).abs() < f32::EPSILON);
        assert!((wrapped[1] + 0.5).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn bench_rejects_out_of_range_iterations_and_skips_uninstalled_models() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cfg = AppConfig::default();
        cfg.storage.data_dir = Some(tmp.path().to_path_buf());
        let app = AppContainer::build(cfg);

        assert!(matches!(
            collect_bench_report(&app, 0).await,
            Err(DomainError::Validation(_))
        ));
        assert!(matches!(
            collect_bench_report(&app, 21).await,
            Err(DomainError::Validation(_))
        ));

        let report = collect_bench_report(&app, 2)
            .await
            .expect("empty cache bench should skip all models");
        assert_eq!(report.iterations, 2);
        assert_eq!(report.results.len(), 7);
        assert!(
            report
                .results
                .iter()
                .all(|entry| entry.status == "skipped (not installed)")
        );
    }
}
