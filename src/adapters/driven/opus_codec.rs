use opus::{Application, Bitrate, Channels, Decoder, Encoder};

use crate::application::ports::AudioCodec;
use crate::domain::audio::{OPUS_SAMPLE_RATE, f32_to_i16, i16_to_f32, resample_mono};
use crate::domain::error::DomainError;

/// 20 ms frame at 48 kHz mono = 960 samples.
const OPUS_FRAME_SAMPLES_48K: usize = 960;
const OPUS_PRE_SKIP: u16 = 312;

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
        if packet.is_empty() {
            return Err(DomainError::Validation("empty Opus packet".into()));
        }
        let mut decoder = Decoder::new(sample_rate, Channels::Mono)
            .map_err(|err| DomainError::Internal(format!("opus decoder init failed: {err}")))?;
        // Max Opus frame duration is 120 ms (5760 samples at 48 kHz).
        let max_samples = (sample_rate as usize * 120) / 1000;
        let mut pcm_i16 = vec![0_i16; max_samples];
        let sample_count = decoder
            .decode(packet, &mut pcm_i16, false)
            .map_err(|err| DomainError::Validation(format!("invalid Opus packet: {err}")))?;
        pcm_i16.truncate(sample_count);
        Ok(i16_to_f32(&pcm_i16))
    }

    fn encode_opus_packets(
        &self,
        pcm: &[f32],
        sample_rate: u32,
    ) -> Result<Vec<Vec<u8>>, DomainError> {
        let pcm_48k = resample_mono(pcm, sample_rate, OPUS_SAMPLE_RATE)?;
        let pcm_i16 = f32_to_i16(&pcm_48k);
        let mut encoder = Encoder::new(OPUS_SAMPLE_RATE, Channels::Mono, Application::Voip)
            .map_err(|err| DomainError::Internal(format!("opus encoder init failed: {err}")))?;
        encoder
            .set_bitrate(Bitrate::Bits(32_000))
            .map_err(|err| DomainError::Internal(format!("opus bitrate set failed: {err}")))?;

        let mut packets = Vec::new();
        let mut buf = vec![0_u8; 4000];
        for chunk in pcm_i16.chunks(OPUS_FRAME_SAMPLES_48K) {
            let mut frame = Vec::with_capacity(OPUS_FRAME_SAMPLES_48K);
            frame.extend_from_slice(chunk);
            if frame.len() < OPUS_FRAME_SAMPLES_48K {
                frame.resize(OPUS_FRAME_SAMPLES_48K, 0);
            }
            let len = encoder
                .encode(&frame, &mut buf)
                .map_err(|err| DomainError::Internal(format!("opus encode failed: {err}")))?;
            packets.push(buf[..len].to_vec());
        }
        Ok(packets)
    }

    fn encode_ogg_opus(&self, pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>, DomainError> {
        let packets = self.encode_opus_packets(pcm, sample_rate)?;
        let serial: u32 = 0x494E_5452; // "INTR"
        let mut out = Vec::new();

        // Page 0: OpusHead (RFC 7845 §5.1)
        let mut head = Vec::with_capacity(19);
        head.extend_from_slice(b"OpusHead");
        head.push(1); // version
        head.push(1); // channel count (mono)
        head.extend_from_slice(&OPUS_PRE_SKIP.to_le_bytes());
        head.extend_from_slice(&sample_rate.to_le_bytes());
        head.extend_from_slice(&0_i16.to_le_bytes()); // output gain
        head.push(0); // channel mapping family
        write_ogg_page(&mut out, 0x02, 0, serial, 0, &[&head]);

        // Page 1: OpusTags (RFC 7845 §5.2)
        let vendor = b"interprete";
        let mut tags = Vec::with_capacity(16 + vendor.len());
        tags.extend_from_slice(b"OpusTags");
        tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        tags.extend_from_slice(vendor);
        tags.extend_from_slice(&0_u32.to_le_bytes()); // user comment list length
        write_ogg_page(&mut out, 0x00, 0, serial, 1, &[&tags]);

        // Audio pages (one packet per page for low-latency streaming compatibility).
        let mut granule = u64::from(OPUS_PRE_SKIP);
        for (idx, packet) in packets.iter().enumerate() {
            granule += OPUS_FRAME_SAMPLES_48K as u64;
            let header_type = if idx + 1 == packets.len() { 0x04 } else { 0x00 };
            write_ogg_page(
                &mut out,
                header_type,
                granule,
                serial,
                (idx + 2) as u32,
                &[packet],
            );
        }

        Ok(out)
    }

    fn decode_ogg_opus(&self, bytes: &[u8]) -> Result<(Vec<f32>, u32), DomainError> {
        let packets = extract_ogg_packets(bytes)?;
        if packets.len() < 3 || !packets[0].starts_with(b"OpusHead") {
            return Err(DomainError::Validation("invalid Ogg/Opus container".into()));
        }
        let mut decoder = Decoder::new(OPUS_SAMPLE_RATE, Channels::Mono)
            .map_err(|err| DomainError::Internal(format!("opus decoder init failed: {err}")))?;
        let mut out_i16 = Vec::new();
        let mut frame = vec![0_i16; 5760];
        for packet in &packets[2..] {
            let sample_count = decoder
                .decode(packet, &mut frame, false)
                .map_err(|err| DomainError::Validation(format!("invalid Opus packet: {err}")))?;
            out_i16.extend_from_slice(&frame[..sample_count]);
        }
        Ok((i16_to_f32(&out_i16), OPUS_SAMPLE_RATE))
    }
}

fn write_ogg_page(
    out: &mut Vec<u8>,
    header_type: u8,
    granule_pos: u64,
    serial: u32,
    seq: u32,
    packets: &[&[u8]],
) {
    let mut lacing = Vec::new();
    let mut payload_len = 0;
    for pkt in packets {
        payload_len += pkt.len();
        let mut remaining = pkt.len();
        while remaining >= 255 {
            lacing.push(255_u8);
            remaining -= 255;
        }
        lacing.push(remaining as u8);
    }

    let page_start = out.len();
    out.extend_from_slice(b"OggS");
    out.push(0); // stream_structure_version
    out.push(header_type);
    out.extend_from_slice(&granule_pos.to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    let crc_offset = out.len();
    out.extend_from_slice(&0_u32.to_le_bytes()); // CRC placeholder
    out.push(lacing.len() as u8);
    out.extend_from_slice(&lacing);
    out.reserve(payload_len);
    for pkt in packets {
        out.extend_from_slice(pkt);
    }

    let crc = ogg_crc32(&out[page_start..]);
    out[crc_offset..crc_offset + 4].copy_from_slice(&crc.to_le_bytes());
}

fn extract_ogg_packets(bytes: &[u8]) -> Result<Vec<Vec<u8>>, DomainError> {
    let mut packets = Vec::new();
    let mut current = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        if pos + 27 > bytes.len() || &bytes[pos..pos + 4] != b"OggS" {
            return Err(DomainError::Validation("corrupt Ogg page header".into()));
        }
        let seg_count = usize::from(bytes[pos + 26]);
        let table_start = pos + 27;
        let body_start = table_start + seg_count;
        if body_start > bytes.len() {
            return Err(DomainError::Validation(
                "truncated Ogg segment table".into(),
            ));
        }
        let segments = &bytes[table_start..body_start];
        let mut cursor = body_start;
        for &seg_len in segments {
            let len = usize::from(seg_len);
            if cursor + len > bytes.len() {
                return Err(DomainError::Validation("truncated Ogg page body".into()));
            }
            current.extend_from_slice(&bytes[cursor..cursor + len]);
            cursor += len;
            if seg_len < 255 {
                packets.push(std::mem::take(&mut current));
            }
        }
        pos = cursor;
    }
    Ok(packets)
}

fn ogg_crc32(data: &[u8]) -> u32 {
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

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    #[test]
    fn opus_packet_and_ogg_roundtrip() {
        let codec = LibOpusCodec::new();
        let samples: Vec<f32> = (0..OPUS_FRAME_SAMPLES_48K * 3)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / OPUS_SAMPLE_RATE as f32).sin() * 0.4)
            .collect();

        let packets = codec
            .encode_opus_packets(&samples, OPUS_SAMPLE_RATE)
            .unwrap();
        assert_eq!(packets.len(), 3);
        let decoded_pkt = codec
            .decode_opus_packet(&packets[0], OPUS_SAMPLE_RATE)
            .unwrap();
        assert_eq!(decoded_pkt.len(), OPUS_FRAME_SAMPLES_48K);

        let ogg = codec.encode_ogg_opus(&samples, OPUS_SAMPLE_RATE).unwrap();
        assert!(ogg.starts_with(b"OggS"));
        let (decoded_ogg, sr) = codec.decode_ogg_opus(&ogg).unwrap();
        assert_eq!(sr, OPUS_SAMPLE_RATE);
        assert_eq!(decoded_ogg.len(), samples.len());
    }
}
