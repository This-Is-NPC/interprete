use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use interprete::adapters::driving::cli::{Cli, Commands, ModelsAction, VoicesAction};
use interprete::adapters::driving::http::{serve_tcp, serve_unix};
use interprete::application::audio_service::SpeechRequest;
use interprete::composition::app::{AppContainer, init_tracing};
use interprete::composition::config::{AppConfig, BindTarget};
use interprete::domain::audio::AudioFormat;
use interprete::domain::error::DomainError;
use interprete::domain::voice::{VoiceFilter, VoiceSpec};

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
    if let Some(dir) = cli.data_dir {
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
        } => run_speak(cfg, text, voice, &format, output).await,
        Commands::Doctor { json } => run_doctor(cfg, json),
    }
}

async fn run_serve(
    mut cfg: AppConfig,
    socket: Option<PathBuf>,
    listen: Option<String>,
    auth_token: Option<String>,
) -> Result<(), DomainError> {
    init_tracing();
    if socket.is_some() {
        cfg.server.socket = socket;
    }
    if listen.is_some() {
        cfg.server.listen = listen;
    }
    if auth_token.is_some() {
        cfg.server.auth_token = auth_token;
    }

    let target = cfg.resolve_and_validate_bind()?;
    let app = AppContainer::build(cfg);
    let _eviction = app.spawn_idle_eviction();
    let state = app.http_state();

    match target {
        BindTarget::Tcp(addr) => {
            tracing::info!(target: "interprete::server", listen = %addr, "starting TCP server");
            serve_tcp(addr, state).await
        }
        BindTarget::Unix(path) => {
            tracing::info!(target: "interprete::server", socket = %path.display(), "starting Unix socket server");
            serve_unix(&path, state).await
        }
    }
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
    voice: String,
    format: &str,
    output: Option<PathBuf>,
) -> Result<(), DomainError> {
    let app = AppContainer::build(cfg);
    let fmt = AudioFormat::parse_loose(format)?;
    let bytes = app
        .audio
        .synthesize_speech(SpeechRequest {
            voice: VoiceSpec::from_base_voice(voice),
            input: text,
            response_format: fmt,
            speed: None,
            language: None,
            fx: None,
        })
        .await?;
    if let Some(path) = output {
        tokio::fs::write(&path, &bytes)
            .await
            .map_err(|e| DomainError::Internal(e.to_string()))?;
        println!("Wrote {} bytes to {}", bytes.len(), path.display());
    } else {
        println!("Synthesized {} bytes ({})", bytes.len(), fmt.content_type());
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
