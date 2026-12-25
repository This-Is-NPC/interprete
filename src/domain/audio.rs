use std::f32::consts::PI;
use std::io::Cursor;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use rubato::{
    FftFixedIn, Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use serde::{Deserialize, Serialize};

use crate::domain::error::DomainError;
use crate::domain::voice::FxProfile;

pub const STT_SAMPLE_RATE: u32 = 16_000;
pub const TTS_SAMPLE_RATE: u32 = 24_000;
pub const OPUS_SAMPLE_RATE: u32 = 48_000;
pub const MIN_AUDIO_SAMPLE_RATE: u32 = 8_000;
pub const MAX_AUDIO_SAMPLE_RATE: u32 = 192_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    Pcm,
    #[default]
    Wav,
    Opus,
}

impl AudioFormat {
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Pcm => "audio/pcm",
            Self::Wav => "audio/wav",
            Self::Opus => "audio/ogg; codecs=opus",
        }
    }

    pub fn parse_loose(raw: &str) -> Result<Self, DomainError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcm" | "pcm16" | "raw" | "audio/pcm" => Ok(Self::Pcm),
            "wav" | "wave" | "audio/wav" | "audio/x-wav" => Ok(Self::Wav),
            "opus" | "ogg" | "audio/opus" | "audio/ogg" => Ok(Self::Opus),
            other => Err(DomainError::Validation(format!(
                "unsupported audio format: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RealtimeAudioFormat {
    #[default]
    Pcm16,
    Opus,
}

pub fn pcm16_le_to_f32(bytes: &[u8]) -> Result<Vec<f32>, DomainError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(DomainError::Validation(
            "PCM16 byte length must be even".into(),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[lo, hi] in bytes.as_chunks::<2>().0 {
        let s = i16::from_le_bytes([lo, hi]);
        out.push(f32::from(s) / 32768.0);
    }
    Ok(out)
}

pub fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let quantized = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&quantized.to_le_bytes());
    }
    out
}

pub fn f32_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}

pub fn i16_to_f32(samples: &[i16]) -> Vec<f32> {
    samples.iter().map(|&s| f32::from(s) / 32768.0).collect()
}

pub fn decode_wav_mono_f32(bytes: &[u8]) -> Result<(Vec<f32>, u32), DomainError> {
    let cursor = Cursor::new(bytes);
    let mut reader = WavReader::new(cursor)
        .map_err(|err| DomainError::Validation(format!("invalid WAV payload: {err}")))?;
    let spec = reader.spec();
    if spec.channels == 0
        || spec.channels > 8
        || !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&spec.sample_rate)
    {
        return Err(DomainError::Validation(format!(
            "invalid WAV channels ({}) or sample rate ({} Hz)",
            spec.channels, spec.sample_rate
        )));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .map(|r| {
                let s = r.map_err(|err| {
                    DomainError::Validation(format!("WAV float decode failed: {err}"))
                })?;
                if !s.is_finite() {
                    return Err(DomainError::Validation(
                        "WAV contains non-finite float sample".into(),
                    ));
                }
                Ok(s.clamp(-1.0, 1.0))
            })
            .collect::<Result<Vec<_>, _>>()?,
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|r| r.map(|s| f32::from(s) / 32768.0))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| DomainError::Validation(format!("WAV i16 decode failed: {err}")))?,
        (SampleFormat::Int, 24 | 32) => {
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 / scale))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| DomainError::Validation(format!("WAV i32 decode failed: {err}")))?
        }
        (fmt, bits) => {
            return Err(DomainError::Validation(format!(
                "unsupported WAV format {fmt:?} ({bits} bits)"
            )));
        }
    };

    let channels = usize::from(spec.channels);
    if channels == 1 {
        return Ok((interleaved, spec.sample_rate));
    }

    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().sum();
        mono.push(sum / channels as f32);
    }
    Ok((mono, spec.sample_rate))
}

pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, DomainError> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|err| DomainError::Internal(format!("WAV writer init failed: {err}")))?;
        for &s in samples {
            let quantized = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer
                .write_sample(quantized)
                .map_err(|err| DomainError::Internal(format!("WAV write failed: {err}")))?;
        }
        writer
            .finalize()
            .map_err(|err| DomainError::Internal(format!("WAV finalize failed: {err}")))?;
    }
    Ok(cursor.into_inner())
}

pub fn validate_reference_wav(
    bytes: &[u8],
    max_bytes: usize,
    min_secs: f32,
    max_secs: f32,
) -> Result<(Vec<f32>, u32, f32), DomainError> {
    if bytes.is_empty() {
        return Err(DomainError::Validation(
            "reference audio clip cannot be empty".into(),
        ));
    }
    if bytes.len() > max_bytes {
        return Err(DomainError::Validation(format!(
            "reference audio clip exceeds limit of {max_bytes} bytes"
        )));
    }
    let (samples, sr) = decode_wav_mono_f32(bytes)?;
    let duration_secs = samples.len() as f32 / sr as f32;
    if duration_secs < min_secs || duration_secs > max_secs {
        return Err(DomainError::Validation(format!(
            "reference audio duration ({duration_secs:.2}s) must be within {min_secs}..={max_secs}s"
        )));
    }
    Ok((samples, sr, duration_secs))
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn run_resampler<R: Resampler<f32>>(
    resampler: &mut R,
    samples: &[f32],
    expected_len: usize,
) -> Result<Vec<f32>, DomainError> {
    let delay = resampler.output_delay();
    let needed = delay + expected_len;
    let chunk_size = resampler.input_frames_max();

    let mut in_buf = vec![vec![0.0_f32; chunk_size]];
    let mut out_buf = resampler.output_buffer_allocate(true);
    let mut output = Vec::with_capacity(needed + resampler.output_frames_max());

    let mut pos = 0;
    while pos < samples.len() {
        let frames = resampler.input_frames_next();
        let end = (pos + frames).min(samples.len());
        let take = end - pos;
        in_buf[0][..take].copy_from_slice(&samples[pos..end]);
        if take < frames {
            in_buf[0][take..frames].fill(0.0);
        }
        let (_, written) = resampler
            .process_into_buffer(&in_buf, &mut out_buf, None)
            .map_err(|err| DomainError::Internal(format!("resample failed: {err}")))?;
        output.extend_from_slice(&out_buf[0][..written]);
        pos = end;
    }

    in_buf[0].fill(0.0);
    while output.len() < needed {
        let (_, written) = resampler
            .process_into_buffer(&in_buf, &mut out_buf, None)
            .map_err(|err| DomainError::Internal(format!("resample failed: {err}")))?;
        if written == 0 {
            break;
        }
        output.extend_from_slice(&out_buf[0][..written]);
    }

    let end = (delay + expected_len).min(output.len());
    let start = delay.min(end);
    Ok(output[start..end].to_vec())
}

pub fn resample_mono(samples: &[f32], from_hz: u32, to_hz: u32) -> Result<Vec<f32>, DomainError> {
    if !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&from_hz)
        || !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&to_hz)
    {
        return Err(DomainError::Validation(format!(
            "resample sample rates ({from_hz} Hz -> {to_hz} Hz) must be within {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE} Hz"
        )));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if from_hz == to_hz {
        return Ok(samples.to_vec());
    }

    let expected_len = ((samples.len() as u128 * u128::from(to_hz) + u128::from(from_hz) / 2)
        / u128::from(from_hz)) as usize;
    if expected_len == 0 {
        return Ok(Vec::new());
    }

    let chunk_size = 1024;
    let ratio_num = from_hz / gcd_u32(from_hz, to_hz);
    if ratio_num <= 2048 {
        let mut resampler =
            FftFixedIn::<f32>::new(from_hz as usize, to_hz as usize, chunk_size, 2, 1)
                .map_err(|err| DomainError::Internal(format!("resampler init failed: {err}")))?;
        run_resampler(&mut resampler, samples, expected_len)
    } else {
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let resample_ratio = f64::from(to_hz) / f64::from(from_hz);
        let mut resampler = SincFixedIn::<f32>::new(resample_ratio, 1.0, params, chunk_size, 1)
            .map_err(|err| DomainError::Internal(format!("resampler init failed: {err}")))?;
        run_resampler(&mut resampler, samples, expected_len)
    }
}

pub fn apply_gain_db(samples: &mut [f32], gain_db: f32) {
    if gain_db.abs() < 1e-4 {
        return;
    }
    let gain = 10.0_f32.powf(gain_db / 20.0);
    for s in samples.iter_mut() {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }
}

/// Ensures synthesized audio has at least `min_lead_ms` of leading silence and
/// `min_trail_ms` of trailing silence so playback backends do not clip utterance edges.
pub fn ensure_silence_margins(
    samples: &mut Vec<f32>,
    sample_rate: u32,
    min_lead_ms: u32,
    min_trail_ms: u32,
) {
    const ACTIVE_THRESHOLD: f32 = 0.0015;

    if samples.is_empty() || sample_rate == 0 {
        return;
    }

    let Some(first_active) = samples.iter().position(|s| s.abs() > ACTIVE_THRESHOLD) else {
        return;
    };
    let last_active = samples
        .iter()
        .rposition(|s| s.abs() > ACTIVE_THRESHOLD)
        .unwrap_or(first_active);

    let min_lead_samples = (u64::from(sample_rate) * u64::from(min_lead_ms) / 1000) as usize;
    let min_trail_samples = (u64::from(sample_rate) * u64::from(min_trail_ms) / 1000) as usize;

    let lead_pad = min_lead_samples.saturating_sub(first_active);
    let existing_trail = samples.len().saturating_sub(last_active + 1);
    let trail_pad = min_trail_samples.saturating_sub(existing_trail);

    if lead_pad == 0 && trail_pad == 0 {
        return;
    }

    if lead_pad > 0 {
        let mut padded = Vec::with_capacity(lead_pad + samples.len() + trail_pad);
        padded.resize(lead_pad, 0.0);
        padded.extend_from_slice(samples);
        if trail_pad > 0 {
            padded.resize(padded.len() + trail_pad, 0.0);
        }
        *samples = padded;
    } else if trail_pad > 0 {
        samples.resize(samples.len() + trail_pad, 0.0);
    }
}

/// Applies optional tactical radio DSP chain (bandpass 300-3400Hz + soft compression + squelch tail).
pub fn apply_fx(samples: &mut Vec<f32>, sample_rate: u32, profile: FxProfile) {
    if matches!(profile, FxProfile::None) || sample_rate == 0 || samples.is_empty() {
        return;
    }

    let (hp_hz, lp_hz, drive, wet, squelch_ms) = match profile {
        FxProfile::None => return,
        FxProfile::CodecSubtle => (280.0_f32, 3600.0_f32, 1.4_f32, 0.55_f32, 0_u32),
        FxProfile::CodecTactical => (340.0_f32, 3200.0_f32, 2.2_f32, 0.85_f32, 28_u32),
    };

    let sr = sample_rate as f32;
    let mut hp = Biquad::highpass(sr, hp_hz, 0.707);
    let mut lp = Biquad::lowpass(sr, lp_hz, 0.707);

    for sample in samples.iter_mut() {
        let dry = if sample.is_finite() { *sample } else { 0.0 };
        let filtered = lp.process(hp.process(dry));
        let compressed = (filtered * drive).tanh() / drive.tanh();
        *sample = (dry * (1.0 - wet) + compressed * wet).clamp(-1.0, 1.0);
    }

    if squelch_ms > 0 {
        let tail_len = (u64::from(sample_rate) * u64::from(squelch_ms) / 1000) as usize;
        let mut lcg: u32 = 0x51A7_C0DE;
        for i in 0..tail_len {
            lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white = ((lcg >> 8) as f32 / (u32::MAX >> 8) as f32) * 2.0 - 1.0;
            let env = 1.0 - (i as f32 / tail_len as f32);
            samples.push((white * 0.03 * env).clamp(-1.0, 1.0));
        }
    }
}

struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn highpass(sr: f32, freq: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * (freq / sr).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: f32::midpoint(1.0, cos_w0) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: f32::midpoint(1.0, cos_w0) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn lowpass(sr: f32, freq: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * (freq / sr).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn process(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Incrementally extracts low-latency sentence chunks from streaming LLM tokens.
#[derive(Debug, Default)]
pub struct SentenceChunker {
    buffer: String,
    max_clause_chars: usize,
}

impl SentenceChunker {
    pub fn new(max_clause_chars: usize) -> Self {
        Self {
            buffer: String::new(),
            max_clause_chars: max_clause_chars.max(32),
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buffer.push_str(delta);
        let mut ready = Vec::new();
        while let Some(split_idx) = self.find_split_point() {
            let tail = self.buffer.split_off(split_idx);
            let chunk = self.buffer.trim().to_string();
            self.buffer = tail.trim_start().to_string();
            if !chunk.is_empty() {
                ready.push(chunk);
            }
        }
        ready
    }

    pub fn flush(&mut self) -> Option<String> {
        let remaining = self.buffer.trim().to_string();
        self.buffer.clear();
        if remaining.is_empty() {
            None
        } else {
            Some(remaining)
        }
    }

    fn find_split_point(&self) -> Option<usize> {
        for (idx, ch) in self.buffer.char_indices() {
            let next_idx = idx + ch.len_utf8();
            if matches!(ch, '.' | '!' | '?' | '\n') {
                let followed_by_space_or_end = self.buffer[next_idx..]
                    .chars()
                    .next()
                    .is_none_or(char::is_whitespace);
                if ch == '\n' || followed_by_space_or_end {
                    return Some(next_idx);
                }
            }
        }

        if self.buffer.chars().count() >= self.max_clause_chars {
            // Fall back to last clause delimiter or whitespace.
            if let Some((idx, ch)) = self
                .buffer
                .char_indices()
                .rev()
                .find(|(_, c)| matches!(c, ',' | ';' | ':' | ' '))
            {
                return Some(idx + ch.len_utf8());
            }
            // Force-split cleanly on a UTF-8 char boundary so unpunctuated input stays bounded.
            return Some(
                self.buffer
                    .char_indices()
                    .nth(self.max_clause_chars)
                    .map_or(self.buffer.len(), |(idx, _)| idx),
            );
        }
        None
    }
}

/// Whitespace-aware sentence splitter that splits on `.`, `!`, `?` only when followed by
/// whitespace or end-of-string (after optional closing quotes/brackets), or directly on `\n`.
/// Preserves decimals (`3.50`), version numbers (`v1.0`), and domains (`example.com`).
pub fn split_sentences_clean(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if ch == '\n' {
            let piece = text[start..idx].trim();
            if !piece.is_empty() {
                sentences.push(piece.to_string());
            }
            start = idx + ch.len_utf8();
            continue;
        }

        if matches!(ch, '.' | '!' | '?') {
            let after_punct = idx + ch.len_utf8();
            let rest = &text[after_punct..];
            let mut closing_bytes = 0;
            for c in rest.chars() {
                if matches!(c, '"' | '”' | '’' | ')' | ']') {
                    closing_bytes += c.len_utf8();
                } else {
                    break;
                }
            }
            let end = after_punct + closing_bytes;
            let followed_by_ws_or_end = text[end..].chars().next().is_none_or(char::is_whitespace);

            if followed_by_ws_or_end {
                while let Some(&(next_idx, _)) = chars.peek() {
                    if next_idx < end {
                        chars.next();
                    } else {
                        break;
                    }
                }
                let piece = text[start..end].trim();
                if !piece.is_empty() {
                    sentences.push(piece.to_string());
                }
                start = end;
            }
        }
    }

    let tail = text[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }
    sentences
}

fn find_best_wsola_offset(
    samples: &[f32],
    overlap_ref: &[f32],
    in_pos: usize,
    win_len: usize,
    max_search: usize,
) -> usize {
    let mut energy_ref = 0.0_f32;
    for &r in overlap_ref.iter().step_by(2) {
        energy_ref += r * r;
    }
    if energy_ref <= 1e-12 {
        return in_pos;
    }

    let search_start = in_pos.saturating_sub(max_search);
    let search_end = (in_pos + max_search).min(samples.len() - win_len);
    let mut best_offset = in_pos;
    let mut best_corr = f32::NEG_INFINITY;

    for cand in search_start..=search_end {
        let mut dot = 0.0_f32;
        let mut energy_cand = 0.0_f32;
        for (j, &r) in overlap_ref.iter().enumerate().step_by(2) {
            let c = samples[cand + j];
            dot += r * c;
            energy_cand += c * c;
        }
        let denom = (energy_ref * energy_cand).sqrt();
        let ncc = if denom > 1e-12 { dot / denom } else { 0.0 };
        if ncc > best_corr {
            best_corr = ncc;
            best_offset = cand;
        }
    }
    best_offset
}

/// Pitch-preserving Hann-windowed WSOLA time-scale modification for `speed != 1.0`.
pub fn time_scale_wsola(samples: &[f32], speed: f32, sample_rate: u32) -> Vec<f32> {
    if samples.is_empty()
        || sample_rate == 0
        || !speed.is_finite()
        || speed <= 0.0
        || (speed - 1.0).abs() < 1e-4
    {
        return samples.to_vec();
    }

    let win_len = (((sample_rate as usize) * 20 / 1000).clamp(160, 1024)) & !1;
    if samples.len() <= win_len {
        return samples.to_vec();
    }

    let synthesis_hop = win_len / 2;
    let analysis_step = synthesis_hop as f64 * f64::from(speed);
    let max_search = ((sample_rate as usize) * 8 / 1000).clamp(64, 240);

    let window: Vec<f32> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / win_len as f32).cos()))
        .collect();

    let init_cap = ((samples.len() as f64 / f64::from(speed)).ceil() as usize) + win_len * 2;
    let mut output = Vec::with_capacity(init_cap);
    let mut norm = Vec::with_capacity(init_cap);

    let mut in_pos_f = 0.0_f64;
    let mut out_pos = 0_usize;
    let mut last_out_pos = 0_usize;
    let mut last_best_in = 0_usize;

    loop {
        let in_pos = in_pos_f.round() as usize;
        if in_pos + win_len > samples.len() {
            break;
        }

        let needed_len = out_pos + win_len;
        if output.len() < needed_len {
            output.resize(needed_len, 0.0);
            norm.resize(needed_len, 0.0);
        }

        let best_in = if out_pos == 0 {
            in_pos
        } else {
            find_best_wsola_offset(
                samples,
                &output[out_pos..out_pos + synthesis_hop],
                in_pos,
                win_len,
                max_search,
            )
        };

        if out_pos == 0 {
            // Preserve the initial half-window directly so Hann edge zeros never cause a discontinuity.
            output[..synthesis_hop].copy_from_slice(&samples[best_in..best_in + synthesis_hop]);
            norm[..synthesis_hop].fill(1.0);
            for j in synthesis_hop..win_len {
                let w = window[j];
                output[j] += samples[best_in + j] * w;
                norm[j] += w;
            }
        } else {
            for j in 0..win_len {
                let w = window[j];
                output[out_pos + j] += samples[best_in + j] * w;
                norm[out_pos + j] += w;
            }
        }

        last_out_pos = out_pos;
        last_best_in = best_in;
        in_pos_f += analysis_step;
        out_pos = out_pos.saturating_add(synthesis_hop);
    }

    if !output.is_empty() {
        // Preserve the final half-window cleanly without dividing by near-zero Hann edges.
        let tail_start = last_out_pos + synthesis_hop;
        let tail_end = (last_out_pos + win_len).min(output.len());
        let src_start = last_best_in + synthesis_hop;
        let copy_len = tail_end.saturating_sub(tail_start);
        output[tail_start..tail_end].copy_from_slice(&samples[src_start..src_start + copy_len]);
        norm[tail_start..tail_end].fill(1.0);

        for (s, &n) in output.iter_mut().zip(&norm) {
            if n > 1e-4 {
                *s = (*s / n).clamp(-1.0, 1.0);
            } else {
                *s = 0.0;
            }
        }
    }

    output
}

pub fn chunk_text(text: &str) -> Vec<String> {
    let mut chunker = SentenceChunker::new(160);
    let mut chunks = chunker.push(text);
    if let Some(rem) = chunker.flush() {
        chunks.push(rem);
    }
    chunks
}

/// Groups consecutive short sentences into natural-prosody chunks up to `max_chars`
/// so batch TTS engines never synthesize isolated 1-word fragments (e.g. "Olá!").
pub fn chunk_text_grouped(text: &str, max_chars: usize) -> Vec<String> {
    let sentences = chunk_text(text);
    let limit = max_chars.max(60);
    let mut grouped = Vec::new();
    let mut current = String::new();

    for sentence in sentences {
        let cur_len = current.chars().count();
        let next_len = sentence.chars().count();
        if !current.is_empty() && cur_len + 1 + next_len > limit {
            grouped.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&sentence);
    }
    if !current.is_empty() {
        grouped.push(current);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_chunker_splits_streaming_deltas() {
        let mut chunker = SentenceChunker::new(120);
        assert_eq!(chunker.push("Olá, agente"), Vec::<String>::new());
        let first = chunker.push(". Tudo pronto? Sim");
        assert_eq!(first, vec!["Olá, agente.", "Tudo pronto?"]);
        assert_eq!(chunker.flush().as_deref(), Some("Sim"));
    }

    #[test]
    fn chunk_text_grouped_packs_short_greetings_with_next_sentence() {
        let grouped = chunk_text_grouped(
            "Olá! Agora estou falando com uma voz muito mais natural em português brasileiro.",
            220,
        );
        assert_eq!(grouped.len(), 1);
        assert_eq!(
            grouped[0],
            "Olá! Agora estou falando com uma voz muito mais natural em português brasileiro."
        );

        let split = chunk_text_grouped(
            "Primeira frase longa com bastante contexto para testar agrupamento. Segunda frase longa com bastante contexto para forçar divisão.",
            75,
        );
        assert_eq!(split.len(), 2);
    }

    #[test]
    fn wav_roundtrip_and_resample() {
        let sr = 24_000;
        let samples: Vec<f32> = (0..2400)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();
        let wav = encode_wav_pcm16(&samples, sr).unwrap();
        let (decoded, decoded_sr) = decode_wav_mono_f32(&wav).unwrap();
        assert_eq!(decoded_sr, sr);
        assert_eq!(decoded.len(), samples.len());

        let down = resample_mono(&decoded, 24_000, 16_000).unwrap();
        assert!((down.len() as i32 - 1600).abs() <= 2);
    }

    #[test]
    fn codec_tactical_fx_applies_bandpass_and_squelch() {
        let mut samples = vec![0.4_f32; 2400];
        apply_fx(&mut samples, TTS_SAMPLE_RATE, FxProfile::CodecTactical);
        assert!(samples.len() > 2400);
        assert!(samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        // Zero sample rate returns early without mutating or panicking.
        let mut zero_sr = vec![0.2_f32; 16];
        apply_fx(&mut zero_sr, 0, FxProfile::CodecTactical);
        assert_eq!(zero_sr, vec![0.2_f32; 16]);

        // Non-finite input does not poison biquad state.
        let mut with_nan = vec![0.2_f32, f32::NAN, f32::INFINITY, 0.2_f32, -0.2_f32];
        apply_fx(&mut with_nan, TTS_SAMPLE_RATE, FxProfile::CodecSubtle);
        assert!(with_nan.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn ensure_silence_margins_pads_immediate_onset_and_tail() {
        let mut samples = vec![0.5_f32; 1000];
        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);

        let expected_lead = 6_000; // 250 ms at 24 kHz
        let expected_trail = 2_880; // 120 ms at 24 kHz
        assert_eq!(samples.len(), expected_lead + 1000 + expected_trail);
        assert!(samples[..expected_lead].iter().all(|&s| s == 0.0));
        assert!(
            samples[expected_lead..expected_lead + 1000]
                .iter()
                .all(|&s| (s - 0.5).abs() < f32::EPSILON)
        );
        assert!(samples[expected_lead + 1000..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn ensure_silence_margins_skips_extra_leading_pad_when_sufficient() {
        let lead = 7_000; // > 6_000 (250 ms at 24 kHz)
        let active = 1_000;
        let mut samples = vec![0.0_f32; lead];
        samples.extend(std::iter::repeat_n(0.4_f32, active));

        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);

        // No extra leading padding added; only 120 ms (2880 samples) appended at tail.
        assert_eq!(samples.len(), lead + active + 2_880);
        assert_eq!(samples.iter().position(|s| s.abs() > 0.0015), Some(lead));
        assert!(samples[lead + active..].iter().all(|&s| s == 0.0));

        // Already having both sufficient lead and trail is a complete no-op.
        let len_before = samples.len();
        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);
        assert_eq!(samples.len(), len_before);
    }

    #[test]
    fn ensure_silence_margins_detects_quiet_trailing_fricatives() {
        // Quiet trailing breath (~-50 dBFS = 0.003) must count as active speech.
        let mut samples = vec![0.0_f32; 6_000];
        samples.extend(std::iter::repeat_n(0.3_f32, 1_000));
        samples.extend(std::iter::repeat_n(0.003_f32, 500));

        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);
        assert_eq!(samples.len(), 6_000 + 1_000 + 500 + 2_880);
    }

    #[test]
    fn ensure_silence_margins_empty_buffer_is_noop() {
        let mut samples = Vec::new();
        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);
        assert_eq!(samples, [] as [f32; 0]);
    }

    #[test]
    fn resample_mono_preserves_length_and_phase_for_short_20ms_and_44k_frames() {
        // 20 ms at 48 kHz = 960 samples -> 320 samples at 16 kHz.
        let freq = 440.0_f32;
        let frame_48k: Vec<f32> = (0..960)
            .map(|i| (2.0 * PI * freq * i as f32 / 48_000.0).sin() * 0.6)
            .collect();
        let down_16k = resample_mono(&frame_48k, 48_000, 16_000).unwrap();
        assert_eq!(down_16k.len(), 320);

        let peak = down_16k.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(
            peak > 0.4,
            "expected non-empty resampled signal, got peak {peak}"
        );

        // Check phase alignment in the interior of the 20 ms frame (away from edge transients).
        let mut max_err = 0.0_f32;
        for (i, &actual) in down_16k.iter().enumerate().take(280).skip(40) {
            let expected = (2.0 * PI * freq * i as f32 / 16_000.0).sin() * 0.6;
            max_err = max_err.max((actual - expected).abs());
        }
        assert!(
            max_err < 0.08,
            "expected phase-aligned 48k->16k signal, max interior error was {max_err}"
        );

        // 44.1 kHz -> 16 kHz (coprime/non-power-of-two ratio).
        let frame_44k: Vec<f32> = (0..4_410)
            .map(|i| (2.0 * PI * freq * i as f32 / 44_100.0).sin() * 0.5)
            .collect();
        let down_44k = resample_mono(&frame_44k, 44_100, 16_000).unwrap();
        assert_eq!(down_44k.len(), 1_600);
        let rms = (down_44k.iter().map(|s| s * s).sum::<f32>() / down_44k.len() as f32).sqrt();
        assert!(rms > 0.3, "expected preserved signal energy, got rms {rms}");

        // Coprime prime sample rate falls back cleanly to SincFixedIn without excessive allocation.
        let prime_sr = 44_101;
        let frame_prime: Vec<f32> = (0..2_205)
            .map(|i| (2.0 * PI * freq * i as f32 / prime_sr as f32).sin() * 0.5)
            .collect();
        let down_prime = resample_mono(&frame_prime, prime_sr, 16_000).unwrap();
        assert_eq!(down_prime.len(), 800);
    }

    #[test]
    fn resample_mono_rejects_invalid_sample_rates() {
        assert!(resample_mono(&[0.1, 0.2], 0, 0).is_err());
        assert!(resample_mono(&[0.1, 0.2], 0, 16_000).is_err());
        assert!(resample_mono(&[0.1, 0.2], 16_000, 0).is_err());
        assert!(resample_mono(&[0.1, 0.2], 4_294_967_291, 16_000).is_err());
        assert!(resample_mono(&[0.1, 0.2], 4_000, 16_000).is_err());
        assert!(resample_mono(&[0.1, 0.2], 16_000, 200_000).is_err());
    }

    #[test]
    fn decode_wav_mono_f32_rejects_invalid_sample_rate_and_nan_float32() {
        // Out-of-range sample rate (1000 Hz < MIN_AUDIO_SAMPLE_RATE).
        let bad_sr_wav = encode_wav_pcm16(&[0.1, 0.2, 0.3], 1_000).unwrap();
        assert!(decode_wav_mono_f32(&bad_sr_wav).is_err());

        // Float32 WAV containing NaN.
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut cursor, spec).unwrap();
            writer.write_sample(0.25_f32).unwrap();
            writer.write_sample(f32::NAN).unwrap();
            writer.write_sample(-0.25_f32).unwrap();
            writer.finalize().unwrap();
        }
        let err = decode_wav_mono_f32(&cursor.into_inner()).unwrap_err();
        assert!(err.to_string().contains("non-finite"));

        // Float32 WAV with finite out-of-range values gets clamped to [-1.0, 1.0].
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut cursor, spec).unwrap();
            writer.write_sample(2.5_f32).unwrap();
            writer.write_sample(-3.0_f32).unwrap();
            writer.finalize().unwrap();
        }
        let (decoded, sr) = decode_wav_mono_f32(&cursor.into_inner()).unwrap();
        assert_eq!(sr, 16_000);
        assert_eq!(decoded, vec![1.0, -1.0]);
    }

    #[test]
    fn sentence_chunker_force_splits_long_unpunctuated_input() {
        let mut chunker = SentenceChunker::new(40);
        let long_word = "á".repeat(105);
        let chunks = chunker.push(&long_word);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].chars().count(), 40);
        assert_eq!(chunks[1].chars().count(), 40);
        let rem = chunker.flush().unwrap();
        assert_eq!(rem.chars().count(), 25);
    }

    #[test]
    fn split_sentences_clean_preserves_decimals_versions_and_domains() {
        let text = "The price is $3.50 for v1.0 at example.com.\nDoes v2.1 work? Yes! Visit sub.example.com/docs today.";
        let sentences = split_sentences_clean(text);
        assert_eq!(
            sentences,
            vec![
                "The price is $3.50 for v1.0 at example.com.",
                "Does v2.1 work?",
                "Yes!",
                "Visit sub.example.com/docs today.",
            ]
        );
    }

    #[test]
    fn time_scale_wsola_preserves_duration_without_tail_truncation() {
        let sr = TTS_SAMPLE_RATE;
        // 10 seconds of 220 Hz sine wave so rounding drift at 0.502x would otherwise truncate.
        let n = sr as usize * 10;
        let samples: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();

        let slow = time_scale_wsola(&samples, 0.502, sr);
        let expected_slow = (n as f64 / 0.502).round() as usize;
        assert!(
            slow.len().abs_diff(expected_slow) <= 600,
            "slow length {} drifted from expected {expected_slow}",
            slow.len()
        );
        assert!(slow.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        // Tail must remain active (not truncated or zeroed).
        let slow_tail_peak = slow[slow.len() - 480..]
            .iter()
            .map(|s| s.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            slow_tail_peak > 0.3,
            "slow tail energy lost: {slow_tail_peak}"
        );

        let fast = time_scale_wsola(&samples, 1.5, sr);
        let expected_fast = (n as f64 / 1.5).round() as usize;
        assert!(
            fast.len().abs_diff(expected_fast) <= 600,
            "fast length {} drifted from expected {expected_fast}",
            fast.len()
        );
        assert!(fast.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let fast_tail_peak = fast[fast.len() - 480..]
            .iter()
            .map(|s| s.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            fast_tail_peak > 0.3,
            "fast tail energy lost: {fast_tail_peak}"
        );
    }
}
