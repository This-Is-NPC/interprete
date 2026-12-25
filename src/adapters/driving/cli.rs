use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "interprete",
    version,
    about = "Standalone, CPU-first, real-time STT and stateless TTS service"
)]
pub struct Cli {
    /// Path to TOML configuration file
    #[arg(long, global = true, env = "INTERPRETE_CONFIG")]
    pub config: Option<PathBuf>,

    /// Override data directory (`$DATA_DIR`)
    #[arg(long, global = true, env = "INTERPRETE_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Start the HTTP + WebSocket daemon
    Serve {
        /// Unix domain socket path
        #[arg(long, env = "INTERPRETE_SOCKET")]
        socket: Option<PathBuf>,

        /// TCP bind address (e.g. 127.0.0.1:7740); overrides --socket
        #[arg(long, env = "INTERPRETE_LISTEN")]
        listen: Option<String>,

        /// Bearer authentication token (required for non-loopback TCP binds)
        #[arg(long, env = "INTERPRETE_AUTH_TOKEN")]
        auth_token: Option<String>,
    },

    /// Inspect, download, or remove ONNX models
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },

    /// List built-in base voices available across TTS engines (read-only)
    Voices {
        #[command(subcommand)]
        action: VoicesAction,
    },

    /// Synthesize text directly to an audio file (stateless)
    Speak {
        /// Text to synthesize
        #[arg(long)]
        text: String,

        /// Base voice ID (e.g. `M1`, `F1`, `default_pt`, `faber`, `pm_alex`)
        #[arg(long, default_value = "M1")]
        voice: String,

        /// Output format (wav, pcm, opus)
        #[arg(long, default_value = "wav")]
        format: String,

        /// Optional output file path
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Inspect CPU features, ONNX Runtime availability, and installed models
    Doctor {
        /// Output diagnostics as JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum ModelsAction {
    /// List available and installed models
    List {
        #[arg(long)]
        json: bool,
    },
    /// Download and SHA-256 verify a model by ID
    Pull { model_id: String },
    /// Remove a downloaded model from local cache
    Remove { model_id: String },
}

#[derive(Debug, Subcommand)]
pub enum VoicesAction {
    /// List built-in base voices (read-only)
    List {
        #[arg(long)]
        language: Option<String>,
        #[arg(long)]
        json: bool,
    },
}
