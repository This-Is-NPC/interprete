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
