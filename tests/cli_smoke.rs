use std::process::Command;

use serde_json::Value;
use tempfile::TempDir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_interprete")
}

#[test]
fn cli_doctor_models_and_voices_list() {
    let dir = TempDir::new().unwrap();

    let doctor = Command::new(bin())
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "doctor",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        doctor.status.success(),
        "doctor stderr: {}",
        String::from_utf8_lossy(&doctor.stderr)
    );
    let doc_json: Value = serde_json::from_slice(&doctor.stdout).unwrap();
    assert!(doc_json["cpu_threads"].as_u64().unwrap() >= 1);
    assert_ne!(doc_json["arch"].as_str().unwrap(), "");

    let models = Command::new(bin())
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "models",
            "list",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        models.status.success(),
        "models stderr: {}",
        String::from_utf8_lossy(&models.stderr)
    );
    let models_json: Value = serde_json::from_slice(&models.stdout).unwrap();
    assert!(models_json.as_array().unwrap().len() >= 4);

    let voices = Command::new(bin())
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "voices",
            "list",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        voices.status.success(),
        "voices stderr: {}",
        String::from_utf8_lossy(&voices.stderr)
    );
    let voices_json: Value = serde_json::from_slice(&voices.stdout).unwrap();
    let voice_list = voices_json.as_array().unwrap();
    assert!(voice_list.len() >= 5);
    assert!(voice_list.iter().any(|v| v["id"] == "pm_alex"));

    let pt_voices = Command::new(bin())
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "voices",
            "list",
            "--language",
            "pt-BR",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(pt_voices.status.success());
    let pt_json: Value = serde_json::from_slice(&pt_voices.stdout).unwrap();
    assert!(pt_json.as_array().unwrap().len() >= 3);
    assert!(!dir.path().join("voices").exists());
}

#[test]
fn cli_serve_refuses_non_loopback_without_auth_token() {
    let dir = TempDir::new().unwrap();
    let out = Command::new(bin())
        .env_remove("INTERPRETE_AUTH_TOKEN")
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "serve",
            "--listen",
            "0.0.0.0:0",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("UNAUTHORIZED") || stderr.contains("auth_token"),
        "expected auth_token refusal in stderr, got: {stderr}"
    );
}

#[test]
fn cli_serve_rejects_conflicting_listen_and_socket_flags() {
    let out = Command::new(bin())
        .env_remove("INTERPRETE_SOCKET")
        .env_remove("INTERPRETE_LISTEN")
        .args([
            "serve",
            "--listen",
            "127.0.0.1:0",
            "--socket",
            "/tmp/x.sock",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cannot be used with") || stderr.contains("--socket"),
        "expected clap conflict message in stderr, got: {stderr}"
    );
}

#[test]
fn cli_models_remove_unknown_exits_nonzero() {
    let dir = TempDir::new().unwrap();
    let out = Command::new(bin())
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "models",
            "remove",
            "unknown-model",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("NOT_FOUND"),
        "expected NOT_FOUND in stderr, got: {stderr}"
    );
}

#[test]
fn cli_speak_requires_output_flag() {
    let dir = TempDir::new().unwrap();
    let out = Command::new(bin())
        .args([
            "--data-dir",
            dir.path().to_str().unwrap(),
            "speak",
            "--text",
            "hello",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--output"),
        "expected clear --output error in stderr, got: {stderr}"
    );
}

#[test]
fn cli_missing_config_file_exits_nonzero() {
    let out = Command::new(bin())
        .args(["--config", "/nonexistent/interprete.toml", "doctor"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("VALIDATION_ERROR") && stderr.contains("cannot read config"),
        "expected config read error in stderr, got: {stderr}"
    );
}
