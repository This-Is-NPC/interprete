use opus::{Application, Bitrate, Channels, Decoder, Encoder};

use crate::application::ports::{AudioCodec, OpusStreamDecoder, OpusStreamEncoder};
use crate::domain::audio::{OPUS_SAMPLE_RATE, resample_mono};
use crate::domain::error::DomainError;

/// 20 ms frame at 48 kHz mono = 960 samples.
const OPUS_FRAME_SAMPLES_48K: usize = 960;
const OPUS_DEFAULT_PRE_SKIP: u16 = 312;
const OPUS_MAX_PACKET_BYTES: usize = 4000;
const OPUS_MAX_FRAME_MS: usize = 120;
const OGG_MAX_PAGE_SEGMENTS: usize = 255;
const OGG_FLAG_CONTINUED: u8 = 0x01;
const OGG_FLAG_BOS: u8 = 0x02;
const OGG_FLAG_EOS: u8 = 0x04;

/// 15 minutes at 48 kHz mono cap to defeat Opus decompression bombs.
pub const MAX_DECODED_OGG_SAMPLES: usize = 48_000 * 60 * 15;

const OGG_CRC32_TABLE: [u32; 256] = build_ogg_crc32_table();

const fn build_ogg_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut r = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (r & 0x8000_0000) != 0 {
                r = (r << 1) ^ 0x04C1_1DB7;
            } else {
                r <<= 1;
            }
            bit += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
}

fn ogg_crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        let idx = (((crc >> 24) as u8) ^ byte) as usize;
        crc = (crc << 8) ^ OGG_CRC32_TABLE[idx];
    }
    crc
}

fn ogg_crc32(data: &[u8]) -> u32 {
    ogg_crc32_update(0, data)
}

fn verify_ogg_page_crc(page: &[u8], expected_crc: u32) -> bool {
    let mut crc = 0_u32;
    crc = ogg_crc32_update(crc, &page[..22]);
    crc = ogg_crc32_update(crc, &[0_u8; 4]);
    crc = ogg_crc32_update(crc, &page[26..]);
    crc == expected_crc
}

fn create_opus_encoder() -> Result<Encoder, DomainError> {
    let mut encoder = Encoder::new(OPUS_SAMPLE_RATE, Channels::Mono, Application::Voip)
        .map_err(|err| DomainError::Internal(format!("opus encoder init failed: {err}")))?;
    encoder
        .set_bitrate(Bitrate::Bits(32_000))
        .map_err(|err| DomainError::Internal(format!("opus bitrate set failed: {err}")))?;
    Ok(encoder)
}

fn query_pre_skip(encoder: &mut Encoder) -> u16 {
    encoder
        .get_lookahead()
        .ok()
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(OPUS_DEFAULT_PRE_SKIP)
}

pub struct LibOpusStreamDecoder {
    decoder: Decoder,
    scratch: Vec<f32>,
}

impl LibOpusStreamDecoder {
    pub fn new(sample_rate: u32) -> Result<Self, DomainError> {
        if !matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000) {
            return Err(DomainError::Validation(format!(
                "unsupported Opus decoder sample rate: {sample_rate}"
            )));
        }
        let decoder = Decoder::new(sample_rate, Channels::Mono)
            .map_err(|err| DomainError::Internal(format!("opus decoder init failed: {err}")))?;
        let max_samples = (sample_rate as usize * OPUS_MAX_FRAME_MS) / 1000;
        Ok(Self {
            decoder,
            scratch: vec![0.0_f32; max_samples],
        })
    }
}

impl OpusStreamDecoder for LibOpusStreamDecoder {
    fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, DomainError> {
        if packet.is_empty() {
            return Err(DomainError::Validation("empty Opus packet".into()));
        }
        let sample_count = self
            .decoder
            .decode_float(packet, &mut self.scratch, false)
            .map_err(|err| DomainError::Validation(format!("invalid Opus packet: {err}")))?;
        Ok(self.scratch[..sample_count].to_vec())
    }
}

pub struct LibOpusStreamEncoder {
    encoder: Encoder,
    pending: Vec<f32>,
    packet_buf: Vec<u8>,
    lookahead: usize,
    has_audio: bool,
}

impl LibOpusStreamEncoder {
    pub fn new() -> Result<Self, DomainError> {
        let mut encoder = create_opus_encoder()?;
        let lookahead = usize::from(query_pre_skip(&mut encoder));
        Ok(Self {
            encoder,
            pending: Vec::new(),
            packet_buf: vec![0_u8; OPUS_MAX_PACKET_BYTES],
            lookahead,
            has_audio: false,
        })
    }

    fn drain_full_frames(&mut self) -> Result<Vec<Vec<u8>>, DomainError> {
        let mut packets = Vec::with_capacity(self.pending.len() / OPUS_FRAME_SAMPLES_48K);
        let mut consumed = 0;
        let result = (|| {
            while self.pending.len() - consumed >= OPUS_FRAME_SAMPLES_48K {
                let frame = &self.pending[consumed..consumed + OPUS_FRAME_SAMPLES_48K];
                let len = self
                    .encoder
                    .encode_float(frame, &mut self.packet_buf)
                    .map_err(|err| DomainError::Internal(format!("opus encode failed: {err}")))?;
                packets.push(self.packet_buf[..len].to_vec());
                consumed += OPUS_FRAME_SAMPLES_48K;
            }
            Ok(())
        })();
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        result?;
        Ok(packets)
    }
}

impl OpusStreamEncoder for LibOpusStreamEncoder {
    fn encode_pcm(&mut self, pcm: &[f32], sample_rate: u32) -> Result<Vec<Vec<u8>>, DomainError> {
        if sample_rate == 0 {
            return Err(DomainError::Validation(
                "sample rate must be greater than zero".into(),
            ));
        }
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        if sample_rate == OPUS_SAMPLE_RATE {
            self.pending.extend_from_slice(pcm);
        } else {
            let pcm_48k = resample_mono(pcm, sample_rate, OPUS_SAMPLE_RATE)?;
            self.pending.extend_from_slice(&pcm_48k);
        }
        self.has_audio = true;
        self.drain_full_frames()
    }

    fn flush(&mut self) -> Result<Vec<Vec<u8>>, DomainError> {
        if !self.has_audio && self.pending.is_empty() {
            return Ok(Vec::new());
        }
        self.pending
            .resize(self.pending.len() + self.lookahead, 0.0_f32);
        let rem = self.pending.len() % OPUS_FRAME_SAMPLES_48K;
        if rem != 0 {
            self.pending
                .resize(self.pending.len() + (OPUS_FRAME_SAMPLES_48K - rem), 0.0_f32);
        }
        let packets = self.drain_full_frames()?;
        self.pending.clear();
        self.has_audio = false;
        Ok(packets)
    }
}

pub struct LibOpusCodec;

impl LibOpusCodec {
    pub fn new() -> Self {
        Self
    }
}

impl Default for LibOpusCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCodec for LibOpusCodec {
    fn decode_opus_packet(&self, packet: &[u8], sample_rate: u32) -> Result<Vec<f32>, DomainError> {
        let mut decoder = LibOpusStreamDecoder::new(sample_rate)?;
        decoder.decode_packet(packet)
    }

    fn encode_opus_packets(
        &self,
        pcm: &[f32],
        sample_rate: u32,
    ) -> Result<Vec<Vec<u8>>, DomainError> {
        if sample_rate == 0 {
            return Err(DomainError::Validation(
                "sample rate must be greater than zero".into(),
            ));
        }
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let pcm_48k = resample_mono(pcm, sample_rate, OPUS_SAMPLE_RATE)?;
        let mut encoder = create_opus_encoder()?;

        let mut packets = Vec::with_capacity(pcm_48k.len().div_ceil(OPUS_FRAME_SAMPLES_48K));
        let mut buf = vec![0_u8; OPUS_MAX_PACKET_BYTES];
        let mut padded_frame = [0.0_f32; OPUS_FRAME_SAMPLES_48K];
        for chunk in pcm_48k.chunks(OPUS_FRAME_SAMPLES_48K) {
            let frame: &[f32] = if chunk.len() == OPUS_FRAME_SAMPLES_48K {
                chunk
            } else {
                padded_frame.fill(0.0);
                padded_frame[..chunk.len()].copy_from_slice(chunk);
                &padded_frame
            };
            let len = encoder
                .encode_float(frame, &mut buf)
                .map_err(|err| DomainError::Internal(format!("opus encode failed: {err}")))?;
            packets.push(buf[..len].to_vec());
        }
        Ok(packets)
    }

    fn encode_ogg_opus(&self, pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>, DomainError> {
        if sample_rate == 0 {
            return Err(DomainError::Validation(
                "sample rate must be greater than zero".into(),
            ));
        }
        let pcm_48k = resample_mono(pcm, sample_rate, OPUS_SAMPLE_RATE)?;
        let total_48k_samples = pcm_48k.len() as u64;

        let mut encoder = create_opus_encoder()?;
        let pre_skip = query_pre_skip(&mut encoder);
        let serial: u32 = rand::random();
        let mut out = Vec::new();
        let mut seq = 0_u32;

        // Page 0: OpusHead (RFC 7845 §5.1)
        let mut head = Vec::with_capacity(19);
        head.extend_from_slice(b"OpusHead");
        head.push(1); // version
        head.push(1); // channel count (mono)
        head.extend_from_slice(&pre_skip.to_le_bytes());
        head.extend_from_slice(&sample_rate.to_le_bytes());
        head.extend_from_slice(&0_i16.to_le_bytes()); // output gain
        head.push(0); // channel mapping family
        write_ogg_page(&mut out, OGG_FLAG_BOS, 0, serial, &mut seq, &[&head]);

        // Page 1: OpusTags (RFC 7845 §5.2)
        let vendor = b"interprete";
        let mut tags = Vec::with_capacity(16 + vendor.len());
        tags.extend_from_slice(b"OpusTags");
        tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        tags.extend_from_slice(vendor);
        tags.extend_from_slice(&0_u32.to_le_bytes()); // user comment list length
        write_ogg_page(&mut out, 0x00, 0, serial, &mut seq, &[&tags]);

        // Pad input with `pre_skip` trailing zeros to flush encoder lookahead cleanly.
        let mut padded_pcm = pcm_48k;
        padded_pcm.resize(padded_pcm.len() + usize::from(pre_skip), 0.0_f32);

        let mut packets = Vec::with_capacity(padded_pcm.len().div_ceil(OPUS_FRAME_SAMPLES_48K));
        let mut buf = vec![0_u8; OPUS_MAX_PACKET_BYTES];
        let mut padded_frame = [0.0_f32; OPUS_FRAME_SAMPLES_48K];
        for chunk in padded_pcm.chunks(OPUS_FRAME_SAMPLES_48K) {
            let frame: &[f32] = if chunk.len() == OPUS_FRAME_SAMPLES_48K {
                chunk
            } else {
                padded_frame.fill(0.0);
                padded_frame[..chunk.len()].copy_from_slice(chunk);
                &padded_frame
            };
            let len = encoder
                .encode_float(frame, &mut buf)
                .map_err(|err| DomainError::Internal(format!("opus encode failed: {err}")))?;
            packets.push(buf[..len].to_vec());
        }

        let eos_granule = u64::from(pre_skip) + total_48k_samples;
        if packets.is_empty() {
            // Emit a valid EOS page even if both input and pre_skip are empty.
            write_ogg_page(&mut out, OGG_FLAG_EOS, eos_granule, serial, &mut seq, &[]);
        } else {
            let last_idx = packets.len() - 1;
            for (idx, packet) in packets.iter().enumerate() {
                let is_last = idx == last_idx;
                let header_type = if is_last { OGG_FLAG_EOS } else { 0x00 };
                let granule = if is_last {
                    eos_granule
                } else {
                    (idx as u64 + 1) * OPUS_FRAME_SAMPLES_48K as u64
                };
                write_ogg_page(&mut out, header_type, granule, serial, &mut seq, &[packet]);
            }
        }

        Ok(out)
    }

    fn decode_ogg_opus(&self, bytes: &[u8]) -> Result<(Vec<f32>, u32), DomainError> {
        let stream = extract_ogg_stream(bytes)?;
        if stream.packets.len() < 2 {
            return Err(DomainError::Validation("missing Ogg/Opus headers".into()));
        }

        let head = parse_opus_head(&stream.packets[0])?;
        if !stream.packets[1].starts_with(b"OpusTags") {
            return Err(DomainError::Validation(
                "missing OpusTags comment header".into(),
            ));
        }

        let opus_channels = if head.channels == 2 {
            Channels::Stereo
        } else {
            Channels::Mono
        };
        let channel_count = usize::from(head.channels);
        let mut decoder = Decoder::new(OPUS_SAMPLE_RATE, opus_channels)
            .map_err(|err| DomainError::Internal(format!("opus decoder init failed: {err}")))?;

        let max_samples_per_ch = (OPUS_SAMPLE_RATE as usize * OPUS_MAX_FRAME_MS) / 1000;
        let mut frame = vec![0.0_f32; max_samples_per_ch * channel_count];
        let mut out = Vec::new();

        for packet in &stream.packets[2..] {
            if packet.is_empty() {
                return Err(DomainError::Validation(
                    "empty Opus audio packet in Ogg stream".into(),
                ));
            }
            let samples_per_channel = decoder
                .decode_float(packet, &mut frame, false)
                .map_err(|err| DomainError::Validation(format!("invalid Opus packet: {err}")))?;
            if out.len().saturating_add(samples_per_channel) > MAX_DECODED_OGG_SAMPLES {
                return Err(DomainError::Validation(format!(
                    "decoded Ogg/Opus stream exceeds maximum length of {MAX_DECODED_OGG_SAMPLES} samples"
                )));
            }
            if channel_count == 1 {
                out.extend_from_slice(&frame[..samples_per_channel]);
            } else {
                out.reserve(samples_per_channel);
                for &[left, right] in frame[..samples_per_channel * 2].as_chunks::<2>().0 {
                    out.push(f32::midpoint(left, right));
                }
            }
        }

        if let Some(eos_granule) = stream.eos_granule
            && let Ok(limit) = usize::try_from(eos_granule)
            && out.len() > limit
        {
            out.truncate(limit);
        }

        let skip = usize::from(head.pre_skip).min(out.len());
        if skip > 0 {
            out.drain(..skip);
        }

        if head.output_gain != 0 {
            let gain = 10.0_f32.powf(f32::from(head.output_gain) / (20.0 * 256.0));
            for sample in &mut out {
                *sample = (*sample * gain).clamp(-1.0, 1.0);
            }
        }

        Ok((out, OPUS_SAMPLE_RATE))
    }

    fn new_stream_decoder(
        &self,
        sample_rate: u32,
    ) -> Result<Box<dyn OpusStreamDecoder>, DomainError> {
        Ok(Box::new(LibOpusStreamDecoder::new(sample_rate)?))
    }

    fn new_stream_encoder(&self) -> Result<Box<dyn OpusStreamEncoder>, DomainError> {
        Ok(Box::new(LibOpusStreamEncoder::new()?))
    }
}

struct OpusHead {
    channels: u8,
    pre_skip: u16,
    output_gain: i16,
}

fn parse_opus_head(packet: &[u8]) -> Result<OpusHead, DomainError> {
    if packet.len() < 19 || &packet[0..8] != b"OpusHead" {
        return Err(DomainError::Validation("invalid OpusHead packet".into()));
    }
    let version = packet[8];
    if (version & 0xF0) != 0 {
        return Err(DomainError::Validation(format!(
            "unsupported OpusHead major version: {version}"
        )));
    }
    let channels = packet[9];
    if !matches!(channels, 1 | 2) {
        return Err(DomainError::Validation(format!(
            "unsupported OpusHead channel count: {channels}"
        )));
    }
    let pre_skip = u16::from_le_bytes([packet[10], packet[11]]);
    let output_gain = i16::from_le_bytes([packet[16], packet[17]]);
    let channel_mapping_family = packet[18];
    if channel_mapping_family != 0 {
        return Err(DomainError::Validation(format!(
            "unsupported OpusHead channel mapping family: {channel_mapping_family}"
        )));
    }
    Ok(OpusHead {
        channels,
        pre_skip,
        output_gain,
    })
}

struct OggStream {
    packets: Vec<Vec<u8>>,
    eos_granule: Option<u64>,
}

fn write_single_ogg_page(
    out: &mut Vec<u8>,
    header_type: u8,
    granule_pos: u64,
    serial: u32,
    seq: u32,
    segments: &[(u8, &[u8], bool)],
) {
    let payload_len: usize = segments.iter().map(|(_, data, _)| data.len()).sum();
    let page_start = out.len();
    out.reserve(27 + segments.len() + payload_len);
    out.extend_from_slice(b"OggS");
    out.push(0); // stream_structure_version
    out.push(header_type);
    out.extend_from_slice(&granule_pos.to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    let crc_offset = out.len();
    out.extend_from_slice(&0_u32.to_le_bytes()); // CRC placeholder
    out.push(segments.len() as u8);
    for &(seg_len, _, _) in segments {
        out.push(seg_len);
    }
    for &(_, data, _) in segments {
        out.extend_from_slice(data);
    }

    let crc = ogg_crc32(&out[page_start..]);
    out[crc_offset..crc_offset + 4].copy_from_slice(&crc.to_le_bytes());
}

fn write_ogg_page(
    out: &mut Vec<u8>,
    header_type: u8,
    granule_pos: u64,
    serial: u32,
    seq: &mut u32,
    packets: &[&[u8]],
) {
    if packets.is_empty() {
        write_single_ogg_page(out, header_type, granule_pos, serial, *seq, &[]);
        *seq = seq.wrapping_add(1);
        return;
    }

    let mut segments: Vec<(u8, &[u8], bool)> = Vec::new();
    for pkt in packets {
        let mut offset = 0;
        while pkt.len() - offset >= 255 {
            segments.push((255_u8, &pkt[offset..offset + 255], false));
            offset += 255;
        }
        segments.push(((pkt.len() - offset) as u8, &pkt[offset..], true));
    }

    let total_pages = segments.len().div_ceil(OGG_MAX_PAGE_SEGMENTS);
    for (page_idx, chunk) in segments.chunks(OGG_MAX_PAGE_SEGMENTS).enumerate() {
        let is_first = page_idx == 0;
        let is_last = page_idx + 1 == total_pages;

        let mut page_flags = header_type;
        if !is_first {
            page_flags &= !OGG_FLAG_BOS;
            let prev_last_completed = segments[page_idx * OGG_MAX_PAGE_SEGMENTS - 1].2;
            if !prev_last_completed {
                page_flags |= OGG_FLAG_CONTINUED;
            }
        }
        if !is_last {
            page_flags &= !OGG_FLAG_EOS;
        }

        let page_granule = if is_last {
            granule_pos
        } else {
            u64::MAX // -1 per RFC 3533 for intermediate continuation pages
        };

        write_single_ogg_page(out, page_flags, page_granule, serial, *seq, chunk);
        *seq = seq.wrapping_add(1);
    }
}

struct ParsedOggPage<'a> {
    is_continued: bool,
    starts_stream: bool,
    ends_stream: bool,
    granule_pos: u64,
    serial: u32,
    segments: &'a [u8],
    body: &'a [u8],
    next_pos: usize,
}

fn parse_ogg_page(bytes: &[u8], pos: usize) -> Result<ParsedOggPage<'_>, DomainError> {
    if pos + 27 > bytes.len() || &bytes[pos..pos + 4] != b"OggS" {
        return Err(DomainError::Validation("corrupt Ogg page header".into()));
    }
    let version = bytes[pos + 4];
    if version != 0 {
        return Err(DomainError::Validation(format!(
            "unsupported Ogg stream version: {version}"
        )));
    }

    let header_type = bytes[pos + 5];
    let granule_pos = u64::from_le_bytes(
        bytes[pos + 6..pos + 14]
            .try_into()
            .map_err(|_| DomainError::Validation("corrupt Ogg granule position".into()))?,
    );
    let serial = u32::from_le_bytes(
        bytes[pos + 14..pos + 18]
            .try_into()
            .map_err(|_| DomainError::Validation("corrupt Ogg serial number".into()))?,
    );
    let expected_crc = u32::from_le_bytes(
        bytes[pos + 22..pos + 26]
            .try_into()
            .map_err(|_| DomainError::Validation("corrupt Ogg CRC field".into()))?,
    );
    let seg_count = usize::from(bytes[pos + 26]);
    let table_start = pos + 27;
    let body_start = table_start + seg_count;
    if body_start > bytes.len() {
        return Err(DomainError::Validation(
            "truncated Ogg segment table".into(),
        ));
    }

    let segments = &bytes[table_start..body_start];
    let body_len: usize = segments.iter().map(|&s| usize::from(s)).sum();
    let page_end = body_start + body_len;
    if page_end > bytes.len() {
        return Err(DomainError::Validation("truncated Ogg page body".into()));
    }
    if !verify_ogg_page_crc(&bytes[pos..page_end], expected_crc) {
        return Err(DomainError::Validation("Ogg page CRC32 mismatch".into()));
    }

    Ok(ParsedOggPage {
        is_continued: (header_type & OGG_FLAG_CONTINUED) != 0,
        starts_stream: (header_type & OGG_FLAG_BOS) != 0,
        ends_stream: (header_type & OGG_FLAG_EOS) != 0,
        granule_pos,
        serial,
        segments,
        body: &bytes[body_start..page_end],
        next_pos: page_end,
    })
}

fn extract_ogg_stream(bytes: &[u8]) -> Result<OggStream, DomainError> {
    if bytes.is_empty() {
        return Err(DomainError::Validation("empty Ogg stream".into()));
    }

    let mut packets = Vec::new();
    let mut current = Vec::new();
    let mut target_serial: Option<u32> = None;
    let mut in_packet = false;
    let mut saw_eos = false;
    let mut eos_granule: Option<u64> = None;
    let mut pos = 0;

    while pos < bytes.len() {
        let page = parse_ogg_page(bytes, pos)?;
        pos = page.next_pos;

        match target_serial {
            None => {
                if !page.starts_stream {
                    return Err(DomainError::Validation("missing Ogg BOS page".into()));
                }
                target_serial = Some(page.serial);
            }
            Some(expected_serial) if page.serial != expected_serial => continue,
            Some(_) => {
                if saw_eos {
                    return Err(DomainError::Validation(
                        "unexpected Ogg page after EOS".into(),
                    ));
                }
            }
        }

        if page.is_continued != in_packet {
            return Err(DomainError::Validation(
                "invalid Ogg continuation flag".into(),
            ));
        }

        let mut cursor = 0;
        for &seg_len in page.segments {
            let len = usize::from(seg_len);
            current.extend_from_slice(&page.body[cursor..cursor + len]);
            cursor += len;
            if seg_len < 255 {
                let pkt = std::mem::take(&mut current);
                if packets.len() >= 2 && pkt.is_empty() {
                    return Err(DomainError::Validation(
                        "empty Opus audio packet in Ogg stream".into(),
                    ));
                }
                packets.push(pkt);
                in_packet = false;
            } else {
                in_packet = true;
            }
        }

        if page.ends_stream {
            if in_packet {
                return Err(DomainError::Validation(
                    "truncated Ogg packet at EOS".into(),
                ));
            }
            eos_granule = (page.granule_pos != u64::MAX).then_some(page.granule_pos);
            saw_eos = true;
        }
    }

    if in_packet {
        return Err(DomainError::Validation(
            "truncated Ogg stream ending mid-packet".into(),
        ));
    }

    Ok(OggStream {
        packets,
        eos_granule,
    })
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    fn sine_wave(len: usize, freq_hz: f32, sample_rate: u32) -> Vec<f32> {
        (0..len)
            .map(|i| (2.0 * PI * freq_hz * i as f32 / sample_rate as f32).sin() * 0.4)
            .collect()
    }

    #[test]
    fn opus_packet_and_ogg_roundtrip_preserves_exact_sample_count() {
        let codec = LibOpusCodec::new();
        for &sample_count in &[OPUS_FRAME_SAMPLES_48K * 3, 1_000, 3_333] {
            let samples = sine_wave(sample_count, 440.0, OPUS_SAMPLE_RATE);

            let ogg = codec.encode_ogg_opus(&samples, OPUS_SAMPLE_RATE).unwrap();
            assert!(ogg.starts_with(b"OggS"));
            let (decoded_ogg, sr) = codec.decode_ogg_opus(&ogg).unwrap();
            assert_eq!(sr, OPUS_SAMPLE_RATE);
            assert_eq!(decoded_ogg.len(), sample_count);
        }

        let samples = sine_wave(OPUS_FRAME_SAMPLES_48K * 3, 440.0, OPUS_SAMPLE_RATE);
        let packets = codec
            .encode_opus_packets(&samples, OPUS_SAMPLE_RATE)
            .unwrap();
        assert_eq!(packets.len(), 3);
        let decoded_pkt = codec
            .decode_opus_packet(&packets[0], OPUS_SAMPLE_RATE)
            .unwrap();
        assert_eq!(decoded_pkt.len(), OPUS_FRAME_SAMPLES_48K);
    }

    #[test]
    fn stateful_stream_decoder_at_16khz_and_stream_encoder_with_flush() {
        let codec = LibOpusCodec::new();
        let mut encoder = codec.new_stream_encoder().unwrap();
        let mut decoder_16k = codec.new_stream_decoder(16_000).unwrap();

        // Feed non-frame-aligned chunks at 48 kHz (500 + 700 + 400 = 1600 samples).
        let input = sine_wave(1_600, 440.0, OPUS_SAMPLE_RATE);
        let mut all_packets = Vec::new();
        all_packets.extend(encoder.encode_pcm(&input[..500], OPUS_SAMPLE_RATE).unwrap());
        assert_eq!(all_packets, Vec::<Vec<u8>>::new());

        all_packets.extend(
            encoder
                .encode_pcm(&input[500..1_200], OPUS_SAMPLE_RATE)
                .unwrap(),
        );
        assert_eq!(all_packets.len(), 1);

        all_packets.extend(
            encoder
                .encode_pcm(&input[1_200..], OPUS_SAMPLE_RATE)
                .unwrap(),
        );
        assert_eq!(all_packets.len(), 1);

        let flushed = encoder.flush().unwrap();
        assert_ne!(flushed, Vec::<Vec<u8>>::new());
        all_packets.extend(flushed);

        // Second flush without new audio is a no-op.
        assert_eq!(encoder.flush().unwrap(), Vec::<Vec<u8>>::new());

        // Decode every packet directly at 16 kHz mono (320 samples per 20 ms frame).
        let mut pcm_16k_out = Vec::new();
        for pkt in &all_packets {
            let pcm = decoder_16k.decode_packet(pkt).unwrap();
            assert_eq!(pcm.len(), 320);
            pcm_16k_out.extend_from_slice(&pcm);
        }
        assert_eq!(pcm_16k_out.len(), all_packets.len() * 320);

        // Empty packets must be rejected to prevent PLC amplification.
        let err = decoder_16k
            .decode_packet(&[])
            .expect_err("empty packet must fail");
        assert!(matches!(err, DomainError::Validation(_)));

        // Unsupported decoder sample rate must be rejected.
        let err = codec
            .new_stream_decoder(44_100)
            .err()
            .expect("44.1kHz unsupported by Opus");
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn empty_input_ogg_opus_emits_valid_eos_and_roundtrips() {
        let codec = LibOpusCodec::new();
        let ogg = codec.encode_ogg_opus(&[], OPUS_SAMPLE_RATE).unwrap();

        let stream = extract_ogg_stream(&ogg).unwrap();
        let head = parse_opus_head(&stream.packets[0]).unwrap();
        assert_eq!(stream.eos_granule, Some(u64::from(head.pre_skip)));

        let (decoded, sr) = codec.decode_ogg_opus(&ogg).unwrap();
        assert_eq!(sr, OPUS_SAMPLE_RATE);
        assert_eq!(decoded, Vec::<f32>::new());
    }

    #[test]
    fn corrupt_ogg_crc32_is_rejected() {
        let codec = LibOpusCodec::new();
        let samples = sine_wave(OPUS_FRAME_SAMPLES_48K, 440.0, OPUS_SAMPLE_RATE);
        let mut ogg = codec.encode_ogg_opus(&samples, OPUS_SAMPLE_RATE).unwrap();

        // Flip a byte inside the OpusHead payload without recomputing CRC.
        ogg[35] ^= 0xFF;

        let err = codec
            .decode_ogg_opus(&ogg)
            .expect_err("corrupt CRC32 must be rejected");
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn empty_lacing_plc_bomb_is_rejected() {
        let codec = LibOpusCodec::new();
        let serial = 0x1234_5678_u32;
        let mut ogg = Vec::new();
        let mut seq = 0_u32;

        let mut head = Vec::with_capacity(19);
        head.extend_from_slice(b"OpusHead");
        head.push(1);
        head.push(1);
        head.extend_from_slice(&312_u16.to_le_bytes());
        head.extend_from_slice(&OPUS_SAMPLE_RATE.to_le_bytes());
        head.extend_from_slice(&0_i16.to_le_bytes());
        head.push(0);
        write_ogg_page(&mut ogg, OGG_FLAG_BOS, 0, serial, &mut seq, &[&head]);

        let mut tags = Vec::new();
        tags.extend_from_slice(b"OpusTags");
        tags.extend_from_slice(&0_u32.to_le_bytes());
        tags.extend_from_slice(&0_u32.to_le_bytes());
        write_ogg_page(&mut ogg, 0x00, 0, serial, &mut seq, &[&tags]);

        // Craft an audio page with 100 zero-length lacing entries (0x00) that would
        // trigger 100x PLC amplification if passed to libopus.
        let empty_packets: Vec<&[u8]> = vec![&[]; 100];
        write_ogg_page(
            &mut ogg,
            OGG_FLAG_EOS,
            960,
            serial,
            &mut seq,
            &empty_packets,
        );

        let err = codec
            .decode_ogg_opus(&ogg)
            .expect_err("0x00 lacing PLC bomb must be rejected");
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn write_ogg_page_splits_large_packets_across_continuation_pages() {
        let serial = 0xCAFE_BABE_u32;
        let mut ogg = Vec::new();
        let mut seq = 0_u32;

        // 70,000 bytes requires 275 lacing segments (> 255), forcing 2 pages.
        let large_packet: Vec<u8> = (0..70_000).map(|i| (i % 251) as u8).collect();
        write_ogg_page(
            &mut ogg,
            OGG_FLAG_BOS | OGG_FLAG_EOS,
            12_345,
            serial,
            &mut seq,
            &[&large_packet],
        );
        assert_eq!(seq, 2);

        // Verify page 0 has granule -1 (u64::MAX) and BOS without EOS.
        assert_eq!(ogg[5], OGG_FLAG_BOS);
        let page0_granule = u64::from_le_bytes(ogg[6..14].try_into().unwrap());
        assert_eq!(page0_granule, u64::MAX);

        let stream = extract_ogg_stream(&ogg).unwrap();
        assert_eq!(stream.packets.len(), 1);
        assert_eq!(stream.packets[0], large_packet);
        assert_eq!(stream.eos_granule, Some(12_345));
    }

    #[test]
    fn truncated_stream_ending_mid_packet_is_rejected() {
        let serial = 0x1122_3344_u32;
        let mut ogg = Vec::new();
        let seg_data = vec![0xAA_u8; 255];
        // Emit a page whose only segment has length 255 (mid-packet) with no continuation.
        write_single_ogg_page(
            &mut ogg,
            OGG_FLAG_BOS,
            u64::MAX,
            serial,
            0,
            &[(255, &seg_data, false)],
        );

        let err = extract_ogg_stream(&ogg)
            .err()
            .expect("truncated mid-packet stream must fail");
        assert!(matches!(err, DomainError::Validation(_)));
    }

    #[test]
    fn table_ogg_crc32_matches_bitwise_reference() {
        fn bitwise_crc32(data: &[u8]) -> u32 {
            let mut crc: u32 = 0;
            for &byte in data {
                crc ^= u32::from(byte) << 24;
                for _ in 0..8 {
                    if (crc & 0x8000_0000) != 0 {
                        crc = (crc << 1) ^ 0x04C1_1DB7;
                    } else {
                        crc <<= 1;
                    }
                }
            }
            crc
        }

        let payload = b"OggS\x00\x02test-payload-for-rfc3533-crc-verification";
        assert_eq!(ogg_crc32(payload), bitwise_crc32(payload));
    }

    #[test]
    fn opus_head_validation_and_stereo_gain_decoding() {
        let mut bad_head = b"OpusHead\x10\x01\x00\x00\x80\xbb\x00\x00\x00\x00\x00".to_vec();
        assert!(matches!(
            parse_opus_head(&bad_head),
            Err(DomainError::Validation(_))
        ));

        // Fix version, break channel count = 3.
        bad_head[8] = 1;
        bad_head[9] = 3;
        assert!(matches!(
            parse_opus_head(&bad_head),
            Err(DomainError::Validation(_))
        ));

        // Fix channels = 2, break channel mapping family = 1.
        bad_head[9] = 2;
        bad_head[18] = 1;
        assert!(matches!(
            parse_opus_head(&bad_head),
            Err(DomainError::Validation(_))
        ));

        // Encode a 2-channel stereo Ogg/Opus stream with -6 dB output_gain (-1536 Q7.8).
        let mut stereo_enc =
            Encoder::new(OPUS_SAMPLE_RATE, Channels::Stereo, Application::Audio).unwrap();
        let pre_skip = query_pre_skip(&mut stereo_enc);
        let mono_len = OPUS_FRAME_SAMPLES_48K * 2;
        let mut stereo_pcm = Vec::with_capacity((mono_len + usize::from(pre_skip)) * 2);
        for i in 0..(mono_len + usize::from(pre_skip)) {
            let s = if i < mono_len {
                (2.0 * PI * 440.0 * i as f32 / OPUS_SAMPLE_RATE as f32).sin() * 0.6
            } else {
                0.0
            };
            stereo_pcm.push(s);
            stereo_pcm.push(s);
        }
        let mut pkt_buf = vec![0_u8; OPUS_MAX_PACKET_BYTES];
        let mut packets = Vec::new();
        for chunk in stereo_pcm.chunks(OPUS_FRAME_SAMPLES_48K * 2) {
            let mut frame = vec![0.0_f32; OPUS_FRAME_SAMPLES_48K * 2];
            frame[..chunk.len()].copy_from_slice(chunk);
            let n = stereo_enc.encode_float(&frame, &mut pkt_buf).unwrap();
            packets.push(pkt_buf[..n].to_vec());
        }

        let serial = 0x55AA_1234_u32;
        let other_serial = 0x9999_8888_u32;
        let mut ogg = Vec::new();
        let mut seq = 0_u32;

        let mut head = Vec::with_capacity(19);
        head.extend_from_slice(b"OpusHead");
        head.push(1);
        head.push(2); // stereo
        head.extend_from_slice(&pre_skip.to_le_bytes());
        head.extend_from_slice(&OPUS_SAMPLE_RATE.to_le_bytes());
        head.extend_from_slice(&(-1536_i16).to_le_bytes()); // -6.0 dB in Q7.8
        head.push(0);
        write_ogg_page(&mut ogg, OGG_FLAG_BOS, 0, serial, &mut seq, &[&head]);

        // Interleave a page from an unrelated logical stream; decoder must ignore it.
        let mut other_seq = 0_u32;
        write_ogg_page(
            &mut ogg,
            OGG_FLAG_BOS,
            0,
            other_serial,
            &mut other_seq,
            &[b"ignored-stream"],
        );

        let mut tags = Vec::new();
        tags.extend_from_slice(b"OpusTags");
        tags.extend_from_slice(&0_u32.to_le_bytes());
        tags.extend_from_slice(&0_u32.to_le_bytes());
        write_ogg_page(&mut ogg, 0x00, 0, serial, &mut seq, &[&tags]);

        let eos_granule = u64::from(pre_skip) + mono_len as u64;
        for (idx, pkt) in packets.iter().enumerate() {
            let is_last = idx + 1 == packets.len();
            let flags = if is_last { OGG_FLAG_EOS } else { 0x00 };
            let granule = if is_last {
                eos_granule
            } else {
                (idx as u64 + 1) * OPUS_FRAME_SAMPLES_48K as u64
            };
            write_ogg_page(&mut ogg, flags, granule, serial, &mut seq, &[pkt]);
        }

        let codec = LibOpusCodec::new();
        let (decoded, sr) = codec.decode_ogg_opus(&ogg).unwrap();
        assert_eq!(sr, OPUS_SAMPLE_RATE);
        assert_eq!(decoded.len(), mono_len);
        // With -6 dB gain applied to ~0.6 peak sine, peak should be around ~0.3 (< 0.45).
        let peak = decoded
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        assert!(
            peak > 0.1 && peak < 0.45,
            "unexpected attenuated peak: {peak}"
        );
    }
}
