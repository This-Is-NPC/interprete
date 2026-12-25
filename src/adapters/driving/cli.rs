use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use crate::domain::audio::AudioFormat;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum CliAudioFormat {
    Wav,
    Pcm,
    Opus,
}

impl From<CliAudioFormat> for AudioFormat {
    fn from(value: CliAudioFormat) -> Self {
        match value {
            CliAudioFormat::Wav => Self::Wav,
            CliAudioFormat::Pcm => Self::Pcm,
            CliAudioFormat::Opus => Self::Opus,
        }
    }
}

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
        #[arg(long, env = "INTERPRETE_SOCKET", conflicts_with = "listen")]
        socket: Option<PathBuf>,

        /// TCP bind address (e.g. 127.0.0.1:7740)
        #[arg(long, env = "INTERPRETE_LISTEN", conflicts_with = "socket")]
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

    /// Synthesize text directly to an audio file or stdout (`-`) (stateless)
    Speak {
        /// Text to synthesize
        #[arg(long)]
        text: String,

        /// Base voice ID (defaults to `defaults.tts_voice` in config)
        #[arg(long)]
        voice: Option<String>,

        /// Output format (wav, pcm, opus)
        #[arg(long, value_enum, default_value_t = CliAudioFormat::Wav)]
        format: CliAudioFormat,

        /// Output file path, or `-` to write raw audio bytes to stdout
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Inspect CPU features, ONNX Runtime availability, and installed models
    Doctor {
        /// Output diagnostics as JSON
        #[arg(long)]
        json: bool,
    },

    /// Benchmark installed ONNX TTS, STT, and VAD engines on CPU
    Bench {
        /// Number of measured warm iterations per engine
        #[arg(long, default_value_t = 3)]
        iterations: usize,

        /// Print machine-readable JSON benchmark report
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_rejects_conflicting_socket_and_listen() {
        let res = Cli::try_parse_from([
            "interprete",
            "serve",
            "--socket",
            "/tmp/interprete.sock",
            "--listen",
            "127.0.0.1:7740",
        ]);
        assert!(res.is_err());
    }

    #[test]
    fn speak_uses_typed_audio_format_and_optional_voice() {
        let cli = Cli::try_parse_from(["interprete", "speak", "--text", "hello"]).unwrap();
        match cli.command {
            Commands::Speak {
                text,
                voice,
                format,
                output,
            } => {
                assert_eq!(text, "hello");
                assert!(voice.is_none());
                assert_eq!(format, CliAudioFormat::Wav);
                assert!(output.is_none());
            }
            _ => panic!("expected Speak command"),
        }

        let cli_opus = Cli::try_parse_from([
            "interprete",
            "speak",
            "--text",
            "hello",
            "--format",
            "opus",
            "--output",
            "-",
        ])
        .unwrap();
        match cli_opus.command {
            Commands::Speak { format, output, .. } => {
                assert_eq!(format, CliAudioFormat::Opus);
                assert_eq!(output, Some(PathBuf::from("-")));
            }
            _ => panic!("expected Speak command"),
        }

        let invalid = Cli::try_parse_from([
            "interprete",
            "speak",
            "--text",
            "hello",
            "--format",
            "mp3",
            "--output",
            "-",
        ]);
        assert!(invalid.is_err());
    }

    #[test]
    fn bench_parses_default_and_custom_flags() {
        let cli = Cli::try_parse_from(["interprete", "bench"]).unwrap();
        match cli.command {
            Commands::Bench { iterations, json } => {
                assert_eq!(iterations, 3);
                assert!(!json);
            }
            _ => panic!("expected Bench command"),
        }

        let cli_custom =
            Cli::try_parse_from(["interprete", "bench", "--iterations", "5", "--json"]).unwrap();
        match cli_custom.command {
            Commands::Bench { iterations, json } => {
                assert_eq!(iterations, 5);
                assert!(json);
            }
            _ => panic!("expected Bench command"),
        }
    }
}
