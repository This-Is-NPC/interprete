use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::domain::error::DomainError;
use crate::domain::voice::{MAX_SPEED, MIN_SPEED};

/// Maximum permitted length for a TTS voice identifier.
pub const MAX_VOICE_NAME_LEN: usize = 64;

/// Maximum UTF-8 byte length sent to a single `espeak-ng` invocation.
pub const MAX_ESPEAK_BYTES: usize = 16_384;

/// Maximum stdout bytes read from a single `espeak-ng` invocation.
const MAX_ESPEAK_OUTPUT_BYTES: usize = 256 * 1024;

const ESPEAK_POLL_INTERVAL: Duration = Duration::from_millis(5);

static ESPEAK_AVAILABLE: OnceLock<bool> = OnceLock::new();

/// Validates that a voice identifier is non-empty, at most [`MAX_VOICE_NAME_LEN`] bytes,
/// and contains only ASCII alphanumeric characters, `_`, and `-`.
pub fn validate_voice_name(voice: &str) -> Result<&str, DomainError> {
    if voice.is_empty()
        || voice.len() > MAX_VOICE_NAME_LEN
        || !voice
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(DomainError::Validation(format!(
            "invalid voice name '{voice}': must be 1..={MAX_VOICE_NAME_LEN} ASCII alphanumeric, '_', or '-' characters"
        )));
    }
    Ok(voice)
}

/// Validates that synthesis speed is finite and within [`MIN_SPEED`]..=[`MAX_SPEED`].
pub fn validate_speed(speed: f32) -> Result<f32, DomainError> {
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(DomainError::Validation(format!(
            "speed must be within {MIN_SPEED}..={MAX_SPEED}"
        )));
    }
    Ok(speed)
}

/// Replaces non-finite PCM samples (`NaN`, `±Inf`) with `0.0` and clamps finite samples to `[-1.0, 1.0]`.
pub fn sanitize_pcm_samples(samples: &[f32]) -> Vec<f32> {
    samples
        .iter()
        .copied()
        .map(|s| {
            if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TextSegment<'a> {
    Text(&'a str),
    Punct(&'a str),
}

fn is_valid_espeak_voice(voice: &str) -> bool {
    !voice.is_empty()
        && voice.len() <= MAX_VOICE_NAME_LEN
        && !voice.starts_with('-')
        && voice
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn espeak_ng_available() -> bool {
    *ESPEAK_AVAILABLE.get_or_init(|| {
        Command::new("espeak-ng")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

fn is_clause_punctuation(text: &str, idx: usize, ch: char) -> bool {
    match ch {
        '!' | '?' | ';' => true,
        '.' | ',' | ':' => {
            // Keep numeric/time separators like `3.50`, `1,000`, `12:30` intact inside text spans.
            let prev_is_digit = text[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_digit());
            let next_is_digit = text[idx + ch.len_utf8()..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit());
            !(prev_is_digit && next_is_digit)
        }
        _ => false,
    }
}

/// Splits `text` into alternating trimmed non-empty text spans and preserved punctuation runs
/// (`.`, `,`, `!`, `?`, `;`, `:`).
fn split_text_and_punctuation(text: &str) -> Vec<TextSegment<'_>> {
    let mut segments = Vec::new();
    let mut text_start = 0;
    let mut iter = text.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        if !is_clause_punctuation(text, idx, ch) {
            continue;
        }

        let before = text[text_start..idx].trim();
        if !before.is_empty() {
            segments.push(TextSegment::Text(before));
        }

        let punct_start = idx;
        let mut punct_end = idx + ch.len_utf8();
        while let Some(&(next_idx, next_ch)) = iter.peek() {
            if is_clause_punctuation(text, next_idx, next_ch) {
                punct_end = next_idx + next_ch.len_utf8();
                iter.next();
            } else {
                break;
            }
        }
        segments.push(TextSegment::Punct(&text[punct_start..punct_end]));
        text_start = punct_end;
    }

    let tail = text[text_start..].trim();
    if !tail.is_empty() {
        segments.push(TextSegment::Text(tail));
    }

    segments
}

/// Splits a UTF-8 span into chunks of at most `max_bytes`, preferring whitespace boundaries.
fn split_span_bytes(span: &str, max_bytes: usize) -> Vec<&str> {
    if span.len() <= max_bytes {
        return vec![span];
    }

    let limit = max_bytes.max(4);
    let mut out = Vec::new();
    let mut rest = span;
    while rest.len() > limit {
        let mut split_at = limit;
        while split_at > 0 && !rest.is_char_boundary(split_at) {
            split_at -= 1;
        }
        if let Some(ws_idx) = rest[..split_at].rfind(char::is_whitespace)
            && ws_idx > 0
        {
            split_at = ws_idx;
        }
        if split_at == 0 {
            // Single char larger than `limit` cannot happen with `limit >= 4`, guard anyway.
            split_at = rest.chars().next().map_or(rest.len(), char::len_utf8);
        }
        let head = rest[..split_at].trim();
        if !head.is_empty() {
            out.push(head);
        }
        rest = rest[split_at..].trim_start();
    }
    let tail = rest.trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn run_espeak_ng_span(voice: &str, span: &str, deadline: Instant) -> Option<String> {
    if Instant::now() >= deadline {
        return None;
    }

    let mut child = Command::new("espeak-ng")
        .args(["-q", "--ipa", "-v", voice, "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let input_bytes = span.as_bytes().to_vec();
    let writer = if let Some(mut stdin) = child.stdin.take() {
        let Ok(handle) = std::thread::Builder::new().spawn(move || {
            let _ = stdin.write_all(&input_bytes);
        }) else {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        };
        Some(handle)
    } else {
        None
    };

    let reader = if let Some(stdout) = child.stdout.take() {
        let Ok(handle) = std::thread::Builder::new().spawn(move || {
            let mut buf = Vec::new();
            let mut limited = stdout.take(MAX_ESPEAK_OUTPUT_BYTES as u64);
            limited.read_to_end(&mut buf).map(|_| buf)
        }) else {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(w) = writer {
                let _ = w.join();
            }
            return None;
        };
        Some(handle)
    } else {
        None
    };

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(remaining.min(ESPEAK_POLL_INTERVAL));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    if let Some(w) = writer {
        let _ = w.join();
    }
    let output_bytes = reader.and_then(|r| r.join().ok()).and_then(Result::ok);

    let exit_status = status?;
    if !exit_status.success() {
        return None;
    }

    let ipa = String::from_utf8(output_bytes?).ok()?;
    let joined = ipa
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    Some(joined)
}

fn assemble_segments_with<F>(text: &str, mut phonemize_span: F) -> Option<String>
where
    F: FnMut(&str) -> Option<String>,
{
    let segments = split_text_and_punctuation(text);
    if segments.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(text.len() * 2);
    for segment in segments {
        match segment {
            TextSegment::Text(span) => {
                for piece in split_span_bytes(span, MAX_ESPEAK_BYTES) {
                    let ipa = phonemize_span(piece)?;
                    let trimmed = ipa.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(trimmed);
                }
            }
            TextSegment::Punct(punct) => {
                out.push_str(punct);
            }
        }
    }

    if out.trim().is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Converts `text` to IPA via `espeak-ng -q --ipa -v <voice> --stdin` with:
/// - Strict ASCII `[A-Za-z0-9_-]` voice validation (no flag injection),
/// - Punctuation-preserving clause splitting (`.`, `,`, `!`, `?`, `;`, `:`),
/// - Concurrent stdin writing + bounded stdout reading (no >64 KiB pipe deadlock),
/// - Bounded wall-clock `timeout` with guaranteed `kill()` + `wait()` cleanup.
pub fn try_espeak_ng(voice: &str, text: &str, timeout: Duration) -> Option<String> {
    if !is_valid_espeak_voice(voice) || text.trim().is_empty() || !espeak_ng_available() {
        return None;
    }

    let deadline = Instant::now() + timeout;
    assemble_segments_with(text, |piece| run_espeak_ng_span(voice, piece, deadline))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_voice_names_strictly() {
        for good in ["M1", "faber", "pt_BR-faber-medium", "a", &"x".repeat(64)] {
            assert_eq!(validate_voice_name(good).expect("valid voice name"), good);
        }

        let too_long = "a".repeat(65);
        for bad in [
            "",
            &too_long,
            "../etc/passwd",
            "faber.onnx",
            "faber name",
            "sub/faber",
            "faber\\cadu",
            "faber\0",
            "café",
        ] {
            let err = validate_voice_name(bad).expect_err("invalid voice name must fail");
            assert!(
                matches!(err, DomainError::Validation(_)),
                "expected Validation error for '{bad:?}', got {err:?}"
            );
        }
    }

    #[test]
    fn validates_espeak_voice_rejects_flag_injection() {
        assert!(is_valid_espeak_voice("pt-br"));
        assert!(is_valid_espeak_voice("en-us"));
        assert!(is_valid_espeak_voice("en_US"));
        assert!(!is_valid_espeak_voice("-v"));
        assert!(!is_valid_espeak_voice("--eval"));
        assert!(!is_valid_espeak_voice("pt-br;rm -rf /"));
        assert!(!is_valid_espeak_voice(""));
    }

    #[test]
    fn validates_speed_bounds_and_finiteness() {
        assert!((validate_speed(MIN_SPEED).expect("min speed") - MIN_SPEED).abs() < f32::EPSILON);
        assert!((validate_speed(1.0).expect("normal speed") - 1.0).abs() < f32::EPSILON);
        assert!((validate_speed(MAX_SPEED).expect("max speed") - MAX_SPEED).abs() < f32::EPSILON);

        for bad in [
            0.0,
            -1.0,
            MIN_SPEED - 0.01,
            MAX_SPEED + 0.01,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let err = validate_speed(bad).expect_err("invalid speed must fail");
            assert!(matches!(err, DomainError::Validation(_)));
        }
    }

    #[test]
    fn sanitizes_non_finite_and_out_of_range_pcm() {
        let input = [0.5, -1.75, 2.25, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let clean = sanitize_pcm_samples(&input);
        assert_eq!(clean, vec![0.5, -1.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn splits_and_reassembles_preserving_punctuation_and_decimals() {
        let segs = split_text_and_punctuation("Olá, mundo! Valor: 3.50 reais; ok?");
        assert_eq!(
            segs,
            vec![
                TextSegment::Text("Olá"),
                TextSegment::Punct(","),
                TextSegment::Text("mundo"),
                TextSegment::Punct("!"),
                TextSegment::Text("Valor"),
                TextSegment::Punct(":"),
                TextSegment::Text("3.50 reais"),
                TextSegment::Punct(";"),
                TextSegment::Text("ok"),
                TextSegment::Punct("?"),
            ]
        );

        let assembled =
            assemble_segments_with("Olá, mundo! Tudo bem?!", |span| Some(format!("[{span}]")))
                .expect("assembled IPA");
        assert_eq!(assembled, "[Olá], [mundo]! [Tudo bem]?!");

        // Time and thousand separators stay intact inside text spans.
        let time_segs = split_text_and_punctuation("Às 12:30, paguei 1,000.");
        assert_eq!(
            time_segs,
            vec![
                TextSegment::Text("Às 12:30"),
                TextSegment::Punct(","),
                TextSegment::Text("paguei 1,000"),
                TextSegment::Punct("."),
            ]
        );
    }

    #[test]
    fn split_span_bytes_respects_utf8_boundaries() {
        let text = "olá mundo bonito café";
        let chunks = split_span_bytes(text, 10);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| c.len() <= 10));
        assert_eq!(chunks.join(" "), text);
    }
}
