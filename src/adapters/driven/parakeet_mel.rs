use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use ndarray::Array3;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::application::ports::TranscriptSegment;
use crate::domain::error::DomainError;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_MELS: usize = 128;
pub const N_FFT: usize = 512;
pub const N_FREQS: usize = N_FFT / 2 + 1;
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const PREEMPHASIS: f32 = 0.97;
/// `2^-24`, matching `NeMo` `AudioToMelSpectrogramPreprocessor` `log_zero_guard_value`.
pub const LOG_ZERO_GUARD: f32 = 1.0 / 16_777_216.0;
pub const NORM_EPS: f64 = 1e-5;
/// 8x `FastConformer` subsampling over 10 ms mel frames = 80 ms per encoder frame.
pub const ENCODER_FRAME_MS: u64 = 80;
/// Token-and-Duration Transducer (TDT) duration bins for Parakeet TDT 0.6B v3.
pub const TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];
/// Upper bound on zero-duration non-blank emissions at a single encoder frame.
pub const MAX_SYMBOLS_PER_STEP: usize = 10;

const F_MIN_HZ: f64 = 0.0;
const F_MAX_HZ: f64 = 8_000.0;
const SENTENCEPIECE_SPACE: char = '\u{2581}';

struct MelBin {
    start_bin: usize,
    weights: Vec<f32>,
}

struct MelExtractorCache {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; N_FFT],
    mel_bins: Vec<MelBin>,
}

static MEL_CACHE: OnceLock<MelExtractorCache> = OnceLock::new();

fn mel_cache() -> &'static MelExtractorCache {
    MEL_CACHE.get_or_init(|| {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let window = build_centered_hann_window();
        let mel_bins = build_slaney_mel_filterbank();
        MelExtractorCache {
            fft,
            window,
            mel_bins,
        }
    })
}

fn build_centered_hann_window() -> [f32; N_FFT] {
    let mut window = [0.0_f32; N_FFT];
    let pad_left = (N_FFT - WIN_LENGTH) / 2;
    for (n, slot) in window[pad_left..pad_left + WIN_LENGTH]
        .iter_mut()
        .enumerate()
    {
        let phase = 2.0 * std::f64::consts::PI * (n as f64) / (WIN_LENGTH as f64);
        *slot = (0.5 - 0.5 * phase.cos()) as f32;
    }
    window
}

fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if freq_hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq_hz / MIN_LOG_HZ).ln() / logstep
    } else {
        freq_hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * logstep).exp()
    } else {
        F_SP * mel
    }
}

fn build_slaney_mel_filterbank() -> Vec<MelBin> {
    let mel_min = hz_to_mel_slaney(F_MIN_HZ);
    let mel_max = hz_to_mel_slaney(F_MAX_HZ);
    let n_points = N_MELS + 2;

    let mel_freqs: Vec<f64> = (0..n_points)
        .map(|i| {
            let frac = (i as f64) / ((n_points - 1) as f64);
            mel_to_hz_slaney(mel_min + (mel_max - mel_min) * frac)
        })
        .collect();

    let fft_freqs: Vec<f64> = (0..N_FREQS)
        .map(|k| (k as f64) * (SAMPLE_RATE as f64) / (N_FFT as f64))
        .collect();

    let mut bins = Vec::with_capacity(N_MELS);
    for m in 0..N_MELS {
        let f_left = mel_freqs[m];
        let f_center = mel_freqs[m + 1];
        let f_right = mel_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        let lower_span = f_center - f_left;
        let upper_span = f_right - f_center;

        let mut start_bin = None;
        let mut weights = Vec::new();
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / lower_span;
            let upper = (f_right - freq) / upper_span;
            let w = lower.min(upper).max(0.0) * enorm;
            if w > 0.0 {
                if start_bin.is_none() {
                    start_bin = Some(k);
                }
                weights.push(w as f32);
            } else if start_bin.is_some() {
                break;
            }
        }
        bins.push(MelBin {
            start_bin: start_bin.unwrap_or(0),
            weights,
        });
    }
    bins
}

/// Extracts `NeMo`-compatible 128-bin normalized log-mel spectrograms from 16 kHz mono PCM.
///
/// Matches `AudioToMelSpectrogramPreprocessor` (pre-emphasis 0.97, 400-sample periodic Hann
/// window, 160-sample hop, `n_fft = 512`, 128 Slaney-normalized mel bins over `0..=8000 Hz`,
/// power spectrum `|FFT|^2`, `ln(mel + 2^-24)`, and per-feature mean/variance normalization).
/// Output shape is `[1, 128, num_frames]`.
pub fn extract_nemo_mel_128(pcm_16k: &[f32]) -> Array3<f32> {
    if pcm_16k.is_empty() {
        return Array3::zeros((1, N_MELS, 0));
    }

    let sanitize = |s: f32| if s.is_finite() { s } else { 0.0 };

    let cache = mel_cache();
    let pad = N_FFT / 2;
    let mut padded = vec![0.0_f32; pcm_16k.len() + 2 * pad];
    let mut prev = sanitize(pcm_16k[0]);
    padded[pad] = prev;
    for (dst, &sample) in padded[pad + 1..pad + pcm_16k.len()]
        .iter_mut()
        .zip(&pcm_16k[1..])
    {
        let cur = sanitize(sample);
        *dst = cur - PREEMPHASIS * prev;
        prev = cur;
    }

    let num_frames = (pcm_16k.len() / HOP_LENGTH) + 1;
    let mut features = Array3::<f32>::zeros((1, N_MELS, num_frames));

    let mut fft_buf = [Complex32::new(0.0, 0.0); N_FFT];
    let mut scratch = vec![Complex32::new(0.0, 0.0); cache.fft.get_inplace_scratch_len()];
    let mut power = [0.0_f32; N_FREQS];

    for t in 0..num_frames {
        let start = t * HOP_LENGTH;
        let frame = &padded[start..start + N_FFT];
        for ((dst, &sample), &win) in fft_buf.iter_mut().zip(frame).zip(&cache.window) {
            *dst = Complex32::new(sample * win, 0.0);
        }

        cache.fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (dst, &bin) in power.iter_mut().zip(&fft_buf[..N_FREQS]) {
            *dst = bin.norm_sqr();
        }

        for (m, bin) in cache.mel_bins.iter().enumerate() {
            let mut energy = 0.0_f32;
            for (offset, &weight) in bin.weights.iter().enumerate() {
                energy += power[bin.start_bin + offset] * weight;
            }
            features[[0, m, t]] = (energy + LOG_ZERO_GUARD).ln();
        }
    }

    normalize_per_feature(&mut features);
    features
}

fn normalize_per_feature(features: &mut Array3<f32>) {
    let num_frames = features.shape()[2];
    if num_frames == 0 {
        return;
    }

    for m in 0..N_MELS {
        let mut sum = 0.0_f64;
        for t in 0..num_frames {
            sum += f64::from(features[[0, m, t]]);
        }
        let mean = sum / (num_frames as f64);

        let std = if num_frames > 1 {
            let mut sq_sum = 0.0_f64;
            for t in 0..num_frames {
                let diff = f64::from(features[[0, m, t]]) - mean;
                sq_sum += diff * diff;
            }
            (sq_sum / ((num_frames - 1) as f64)).sqrt()
        } else {
            0.0
        };

        let denom = std + NORM_EPS;
        for t in 0..num_frames {
            let val = (f64::from(features[[0, m, t]]) - mean) / denom;
            features[[0, m, t]] = val as f32;
        }
    }
}

/// Decoded single-step TDT decision from joint network logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TdtStepDecision {
    pub token: u32,
    pub is_blank: bool,
    pub duration: usize,
}

/// Returns the index of the maximum finite element in `values` (0 if empty).
pub fn argmax(values: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// Splits joint network logits into token and duration heads and returns the greedy TDT decision.
pub fn decode_tdt_step(
    logits: &[f32],
    vocab_size: usize,
    blank_id: u32,
) -> Result<TdtStepDecision, DomainError> {
    if vocab_size == 0 || logits.len() < vocab_size {
        return Err(DomainError::RuntimeUnavailable(format!(
            "decoder_joint logits length ({}) is smaller than vocab size ({vocab_size})",
            logits.len()
        )));
    }

    if !logits.iter().all(|v| v.is_finite()) {
        return Err(DomainError::RuntimeUnavailable(
            "Parakeet decoder produced non-finite logits".into(),
        ));
    }

    let token_logits = &logits[..vocab_size];
    let duration_logits = &logits[vocab_size..];

    let token = argmax(token_logits) as u32;
    let is_blank = token == blank_id;
    let duration = if duration_logits.is_empty() {
        usize::from(is_blank)
    } else {
        let dur_idx = argmax(duration_logits);
        TDT_DURATIONS.get(dur_idx).copied().unwrap_or(dur_idx)
    };

    Ok(TdtStepDecision {
        token,
        is_blank,
        duration,
    })
}

/// Non-blank token emitted by TDT greedy decoding with its half-open encoder frame span
/// `[start_frame, end_frame)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmittedToken {
    pub token_id: usize,
    pub start_frame: usize,
    pub end_frame: usize,
}

/// Advances the TDT `(frame_index, symbols_emitted_on_frame)` cursor after a single decode step.
///
/// Guarantees forward progress on blank tokens with duration `0` and bounds consecutive
/// zero-duration non-blank emissions at the same encoder frame to `MAX_SYMBOLS_PER_STEP`.
pub fn advance_tdt_cursor(
    frame_idx: usize,
    emitted_on_frame: usize,
    decision: TdtStepDecision,
) -> (usize, usize) {
    let emitted = if decision.is_blank {
        emitted_on_frame
    } else {
        emitted_on_frame + 1
    };

    if decision.duration > 0 {
        (frame_idx + decision.duration, 0)
    } else if decision.is_blank || emitted >= MAX_SYMBOLS_PER_STEP {
        (frame_idx + 1, 0)
    } else {
        (frame_idx, emitted)
    }
}

/// `SentencePiece` vocabulary loaded from Parakeet `vocab.txt`.
#[derive(Debug, Clone)]
pub struct Vocab {
    tokens: Vec<String>,
    blank_id: u32,
}

impl Vocab {
    pub fn from_file(path: &Path) -> Result<Self, DomainError> {
        if !path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Parakeet vocab file: {}",
                path.display()
            )));
        }
        let contents = fs::read_to_string(path).map_err(|err| {
            DomainError::RuntimeUnavailable(format!(
                "failed to read Parakeet vocab {}: {err}",
                path.display()
            ))
        })?;
        Self::parse(&contents)
    }

    pub fn parse(contents: &str) -> Result<Self, DomainError> {
        let mut indexed: Vec<(usize, String)> = Vec::new();
        let mut next_seq_id = 0usize;

        for raw_line in contents.lines() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if let Some((token, id_str)) = line.rsplit_once(' ')
                && let Ok(id) = id_str.parse::<usize>()
            {
                indexed.push((id, token.to_string()));
                next_seq_id = id + 1;
            } else {
                indexed.push((next_seq_id, line.to_string()));
                next_seq_id += 1;
            }
        }

        if indexed.is_empty() {
            return Err(DomainError::Validation(
                "Parakeet vocab.txt is empty".into(),
            ));
        }

        let max_id = indexed.iter().map(|(id, _)| *id).max().unwrap_or(0);
        let mut tokens = vec![String::new(); max_id + 1];
        let mut explicit_blank: Option<u32> = None;

        for (id, token) in indexed {
            if is_blank_token(&token) {
                explicit_blank = Some(id as u32);
            }
            tokens[id] = token;
        }

        let blank_id = explicit_blank.unwrap_or((tokens.len() - 1) as u32);
        Ok(Self { tokens, blank_id })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn blank_id(&self) -> u32 {
        self.blank_id
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Detokenizes emitted TDT tokens with `[start_frame, end_frame)` spans into full transcript
    /// text and word-level timestamped segments (`80 ms` per subsampled 8x `FastConformer` frame).
    pub fn detokenize_with_timestamps(
        &self,
        pieces: &[EmittedToken],
    ) -> (String, Vec<TranscriptSegment>) {
        let mut segments: Vec<TranscriptSegment> = Vec::new();
        let mut cur_text = String::new();
        let mut cur_start_frame: Option<usize> = None;
        let mut cur_end_frame: usize = 0;

        for &piece in pieces {
            if piece.token_id == self.blank_id as usize {
                continue;
            }
            let Some(raw) = self.tokens.get(piece.token_id).map(String::as_str) else {
                continue;
            };
            if raw.is_empty() || is_special_token(raw) {
                continue;
            }

            let piece_end = piece.end_frame.max(piece.start_frame.saturating_add(1));
            let decoded = raw.replace(SENTENCEPIECE_SPACE, " ");
            for ch in decoded.chars() {
                if ch.is_whitespace() {
                    flush_segment(
                        &mut segments,
                        &mut cur_text,
                        &mut cur_start_frame,
                        &mut cur_end_frame,
                    );
                } else {
                    if cur_start_frame.is_none() {
                        cur_start_frame = Some(piece.start_frame);
                    }
                    cur_end_frame = cur_end_frame.max(piece_end);
                    cur_text.push(ch);
                }
            }
        }

        flush_segment(
            &mut segments,
            &mut cur_text,
            &mut cur_start_frame,
            &mut cur_end_frame,
        );

        let full_text = segments
            .iter()
            .map(|seg| seg.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        (full_text, segments)
    }
}

fn flush_segment(
    segments: &mut Vec<TranscriptSegment>,
    cur_text: &mut String,
    cur_start_frame: &mut Option<usize>,
    cur_end_frame: &mut usize,
) {
    if cur_text.is_empty() {
        return;
    }
    let start_frame = cur_start_frame.take().unwrap_or(*cur_end_frame);
    let end_frame = (*cur_end_frame).max(start_frame.saturating_add(1));
    *cur_end_frame = 0;
    segments.push(TranscriptSegment {
        start_ms: (start_frame as u64) * ENCODER_FRAME_MS,
        end_ms: (end_frame as u64) * ENCODER_FRAME_MS,
        text: std::mem::take(cur_text),
    });
}

fn is_blank_token(token: &str) -> bool {
    matches!(token, "<blk>" | "<blank>" | "<epsilon>")
}

fn is_special_token(token: &str) -> bool {
    matches!(
        token,
        "<blk>" | "<blank>" | "<epsilon>" | "<unk>" | "<pad>" | "<bos>" | "<eos>" | "<s>" | "</s>"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_128_shape_and_normalization_on_sine_wave() {
        // 1 second of 16 kHz amplitude-modulated 440 Hz sine wave so energy varies over time.
        let num_samples = SAMPLE_RATE;
        let pcm: Vec<f32> = (0..num_samples)
            .map(|i| {
                let t = (i as f32) / (SAMPLE_RATE as f32);
                let env = 0.25 + 0.75 * (std::f32::consts::TAU * 2.0 * t).sin().abs();
                env * (std::f32::consts::TAU * 440.0 * t).sin()
            })
            .collect();

        let mel = extract_nemo_mel_128(&pcm);
        assert_eq!(mel.shape(), &[1, N_MELS, (num_samples / HOP_LENGTH) + 1]);
        assert!(mel.iter().all(|v| v.is_finite()));

        // Every mel bin must be zero-mean across time frames, with unit-ish variance.
        let num_frames = mel.shape()[2];
        for m in 0..N_MELS {
            let mean: f64 = (0..num_frames)
                .map(|t| f64::from(mel[[0, m, t]]))
                .sum::<f64>()
                / (num_frames as f64);
            assert!(
                mean.abs() < 1e-4,
                "mel bin {m} mean expected ~0.0, got {mean}"
            );

            let var: f64 = (0..num_frames)
                .map(|t| {
                    let d = f64::from(mel[[0, m, t]]) - mean;
                    d * d
                })
                .sum::<f64>()
                / ((num_frames - 1) as f64);
            let std = var.sqrt();
            assert!(std <= 1.01, "mel bin {m} std expected <= 1.0, got {std}");
        }
    }

    #[test]
    fn mel_128_handles_empty_and_silence() {
        let empty = extract_nemo_mel_128(&[]);
        assert_eq!(empty.shape(), &[1, N_MELS, 0]);

        let silence = vec![0.0_f32; 1_600];
        let mel = extract_nemo_mel_128(&silence);
        assert_eq!(mel.shape(), &[1, N_MELS, 11]);
        assert!(mel.iter().all(|v| v.is_finite() && v.abs() < 1e-4));
    }

    #[test]
    fn mel_128_sanitizes_non_finite_pcm_samples() {
        let mut pcm = vec![0.1_f32; 1_600];
        pcm[0] = f32::NAN;
        pcm[42] = f32::INFINITY;
        pcm[500] = f32::NEG_INFINITY;
        pcm[1_599] = f32::NAN;

        let mel = extract_nemo_mel_128(&pcm);
        assert_eq!(mel.shape(), &[1, N_MELS, 11]);
        assert!(
            mel.iter().all(|v| v.is_finite()),
            "mel output must remain finite when input PCM contains NaN/Inf"
        );
    }

    #[test]
    fn vocab_parses_indexed_and_plain_formats() {
        let indexed = "<unk> 0\n\u{2581}hello 1\n\u{2581}world 2\n<blk> 3\n";
        let vocab = Vocab::parse(indexed).expect("parse indexed vocab");
        assert_eq!(vocab.len(), 4);
        assert_eq!(vocab.blank_id(), 3);
        assert_eq!(vocab.token(1), Some("\u{2581}hello"));

        let plain = "<unk>\n\u{2581}ol\u{00e1}\n\u{2581}mundo\n";
        let vocab_plain = Vocab::parse(plain).expect("parse plain vocab");
        assert_eq!(vocab_plain.len(), 3);
        // Falls back to last token when no explicit <blk> marker is present.
        assert_eq!(vocab_plain.blank_id(), 2);
        assert_eq!(vocab_plain.token(1), Some("\u{2581}ol\u{00e1}"));
    }

    #[test]
    fn detokenize_sentencepiece_and_timestamps() {
        let raw = "\
<unk> 0
\u{2581}Hel 1
lo 2
, 3
\u{2581}wor 4
ld 5
! 6
<blk> 7
";
        let vocab = Vocab::parse(raw).expect("parse vocab");
        let pieces = vec![
            EmittedToken {
                token_id: 7,
                start_frame: 0,
                end_frame: 1,
            }, // blank skipped
            EmittedToken {
                token_id: 1,
                start_frame: 1,
                end_frame: 2,
            }, // "▁Hel" @ frame 1..2
            EmittedToken {
                token_id: 2,
                start_frame: 2,
                end_frame: 3,
            }, // "lo" @ frame 2..3
            EmittedToken {
                token_id: 3,
                start_frame: 2,
                end_frame: 3,
            }, // "," @ frame 2..3
            EmittedToken {
                token_id: 0,
                start_frame: 3,
                end_frame: 4,
            }, // <unk> skipped
            EmittedToken {
                token_id: 4,
                start_frame: 5,
                end_frame: 6,
            }, // "▁wor" @ frame 5..6
            EmittedToken {
                token_id: 5,
                start_frame: 6,
                end_frame: 7,
            }, // "ld" @ frame 6..7
            EmittedToken {
                token_id: 6,
                start_frame: 7,
                end_frame: 8,
            }, // "!" @ frame 7..8
        ];

        let (text, segments) = vocab.detokenize_with_timestamps(&pieces);
        assert_eq!(text, "Hello, world!");
        assert_eq!(segments.len(), 2);

        assert_eq!(segments[0].text, "Hello,");
        assert_eq!(segments[0].start_ms, 80);
        assert_eq!(segments[0].end_ms, 240);

        assert_eq!(segments[1].text, "world!");
        assert_eq!(segments[1].start_ms, 400);
        assert_eq!(segments[1].end_ms, 640);
    }

    #[test]
    fn detokenize_uses_predicted_tdt_duration_for_end_ms() {
        let raw = "<unk> 0\n\u{2581}hello 1\n\u{2581}world 2\n<blk> 3\n";
        let vocab = Vocab::parse(raw).expect("parse vocab");
        let pieces = vec![
            // Frame 2 with predicted duration 4 -> end_frame = 6 -> end_ms = 6 * 80 = 480 ms.
            EmittedToken {
                token_id: 1,
                start_frame: 2,
                end_frame: 6,
            },
            // Subsequent word at earlier/distinct frame span confirms cur_end_frame resets on flush.
            EmittedToken {
                token_id: 2,
                start_frame: 6,
                end_frame: 9,
            },
        ];

        let (text, segments) = vocab.detokenize_with_timestamps(&pieces);
        assert_eq!(text, "hello world");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].start_ms, 160);
        assert_eq!(segments[0].end_ms, 480);
        assert_eq!(segments[1].start_ms, 480);
        assert_eq!(segments[1].end_ms, 720);
    }

    #[test]
    fn tdt_step_rejects_non_finite_logits() {
        let mut nan_token = vec![0.0_f32; 9];
        nan_token[2] = f32::NAN;
        let err = decode_tdt_step(&nan_token, 4, 3).expect_err("NaN token logit must fail");
        assert!(
            matches!(err, DomainError::RuntimeUnavailable(_)),
            "expected RuntimeUnavailable, got {err:?}"
        );

        let mut inf_dur = vec![0.0_f32; 9];
        inf_dur[4 + 1] = f32::INFINITY;
        let err = decode_tdt_step(&inf_dur, 4, 3).expect_err("Inf duration logit must fail");
        assert!(
            matches!(err, DomainError::RuntimeUnavailable(_)),
            "expected RuntimeUnavailable, got {err:?}"
        );

        let mut neg_inf = vec![0.0_f32; 9];
        neg_inf[0] = f32::NEG_INFINITY;
        let err = decode_tdt_step(&neg_inf, 4, 3).expect_err("-Inf logit must fail");
        assert!(
            matches!(err, DomainError::RuntimeUnavailable(_)),
            "expected RuntimeUnavailable, got {err:?}"
        );
    }

    #[test]
    fn tdt_step_splits_token_and_duration_logits() {
        // vocab_size = 4 (blank_id = 3), 5 duration logits [0, 1, 2, 3, 4]
        let mut logits = vec![-1.0_f32; 9];
        logits[1] = 5.0; // token 1
        logits[4 + 2] = 3.0; // duration index 2 -> advance 2 frames

        let decision = decode_tdt_step(&logits, 4, 3).expect("valid TDT logits");
        assert_eq!(decision.token, 1);
        assert!(!decision.is_blank);
        assert_eq!(decision.duration, 2);

        let mut blank_logits = vec![-1.0_f32; 9];
        blank_logits[3] = 4.0; // blank
        blank_logits[4] = 2.0; // duration 0
        let blank_decision = decode_tdt_step(&blank_logits, 4, 3).expect("valid blank logits");
        assert!(blank_decision.is_blank);
        assert_eq!(blank_decision.duration, 0);
    }

    #[test]
    fn tdt_cursor_advances_and_guards_zero_duration_loops() {
        // Blank with duration 0 must still advance by 1 frame.
        let blank_zero = TdtStepDecision {
            token: 3,
            is_blank: true,
            duration: 0,
        };
        assert_eq!(advance_tdt_cursor(4, 2, blank_zero), (5, 0));

        // Non-blank with duration > 0 advances by duration and resets counter.
        let non_blank_skip = TdtStepDecision {
            token: 1,
            is_blank: false,
            duration: 3,
        };
        assert_eq!(advance_tdt_cursor(4, 2, non_blank_skip), (7, 0));

        // Zero-duration non-blank emissions stay on frame up to MAX_SYMBOLS_PER_STEP, then advance.
        let zero_dur = TdtStepDecision {
            token: 1,
            is_blank: false,
            duration: 0,
        };
        let mut frame = 2;
        let mut emitted = 0;
        for step in 1..MAX_SYMBOLS_PER_STEP {
            (frame, emitted) = advance_tdt_cursor(frame, emitted, zero_dur);
            assert_eq!(frame, 2);
            assert_eq!(emitted, step);
        }
        (frame, emitted) = advance_tdt_cursor(frame, emitted, zero_dur);
        assert_eq!(frame, 3);
        assert_eq!(emitted, 0);
    }
}
