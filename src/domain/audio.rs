use std::f32::consts::PI;
use std::io::Cursor;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use rubato::{FftFixedIn, Resampler};
use serde::{Deserialize, Serialize};

use crate::domain::error::DomainError;
use crate::domain::voice::FxProfile;

pub const STT_SAMPLE_RATE: u32 = 16_000;
pub const TTS_SAMPLE_RATE: u32 = 24_000;
pub const OPUS_SAMPLE_RATE: u32 = 48_000;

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
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(DomainError::Validation(
            "invalid WAV channels or sample rate".into(),
        ));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| DomainError::Validation(format!("WAV float decode failed: {err}")))?,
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

pub fn resample_mono(samples: &[f32], from_hz: u32, to_hz: u32) -> Result<Vec<f32>, DomainError> {
    if from_hz == to_hz || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let chunk_size = 1024;
    let mut resampler = FftFixedIn::<f32>::new(from_hz as usize, to_hz as usize, chunk_size, 2, 1)
        .map_err(|err| DomainError::Internal(format!("resampler init failed: {err}")))?;

    let expected_len = ((samples.len() as u64) * u64::from(to_hz) / u64::from(from_hz)) as usize;
    let mut output = Vec::with_capacity(expected_len + 64);

    let mut pos = 0;
    while pos < samples.len() {
        let end = (pos + chunk_size).min(samples.len());
        let mut block = Vec::with_capacity(chunk_size);
        block.extend_from_slice(&samples[pos..end]);
        if block.len() < chunk_size {
            block.resize(chunk_size, 0.0);
        }
        let res = resampler
            .process(&[block], None)
            .map_err(|err| DomainError::Internal(format!("resample failed: {err}")))?;
        output.extend_from_slice(&res[0]);
        pos = end;
    }

    output.truncate(expected_len.max(1));
    Ok(output)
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
    if samples.is_empty() || sample_rate == 0 {
        return;
    }

    let Some(first_active) = samples.iter().position(|s| s.abs() > 0.01) else {
        return;
    };
    let last_active = samples
        .iter()
        .rposition(|s| s.abs() > 0.01)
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
    if matches!(profile, FxProfile::None) || samples.is_empty() {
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
        let dry = *sample;
        let filtered = lp.process(hp.process(dry));
        let compressed = (filtered * drive).tanh() / drive.tanh();
        *sample = (dry * (1.0 - wet) + compressed * wet).clamp(-1.0, 1.0);
    }

    if squelch_ms > 0 {
        let tail_len = (sample_rate * squelch_ms / 1000) as usize;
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
        }
        None
    }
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
        assert_eq!(samples.iter().position(|s| s.abs() > 0.01), Some(lead));
        assert!(samples[lead + active..].iter().all(|&s| s == 0.0));

        // Already having both sufficient lead and trail is a complete no-op.
        let len_before = samples.len();
        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);
        assert_eq!(samples.len(), len_before);
    }

    #[test]
    fn ensure_silence_margins_empty_buffer_is_noop() {
        let mut samples = Vec::new();
        ensure_silence_margins(&mut samples, TTS_SAMPLE_RATE, 250, 120);
        assert_eq!(samples, [] as [f32; 0]);
    }
}
