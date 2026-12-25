use std::collections::HashMap;
use std::path::Path;

use unicode_normalization::UnicodeNormalization;

use crate::domain::error::DomainError;

/// `SentencePiece` whitespace marker (`▁`, U+2581).
pub const SPIECE_UNDERLINE: char = '\u{2581}';

/// Maximum allowed nesting depth for deprecated protobuf wire-type 3/4 groups.
const MAX_PROTO_GROUP_DEPTH: usize = 64;

/// Piece classification matching `sentencepiece.ModelProto.SentencePiece.Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl PieceType {
    fn from_proto(value: u64) -> Self {
        match value {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }
}

/// Single vocabulary entry decoded from `ModelProto.pieces`.
#[derive(Debug, Clone, PartialEq)]
pub struct SentencePieceEntry {
    pub piece: String,
    pub score: f32,
    pub piece_type: PieceType,
}

#[derive(Debug, Clone)]
struct NormalizerConfig {
    name: String,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

impl Default for NormalizerConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TrainerConfig {
    byte_fallback: bool,
    unk_id: Option<i64>,
    #[cfg(test)]
    bos_id: Option<i64>,
    #[cfg(test)]
    eos_id: Option<i64>,
}

/// Pure-Rust `SentencePiece` Unigram tokenizer loaded from a `tokenizer.model` protobuf file.
#[derive(Debug, Clone)]
pub struct PocketTokenizer {
    #[cfg(test)]
    pieces: Vec<SentencePieceEntry>,
    vocab_map: HashMap<String, (i64, f32)>,
    byte_pieces: [Option<i64>; 256],
    max_piece_bytes: usize,
    unk_id: i64,
    #[cfg(test)]
    bos_id: Option<i64>,
    #[cfg(test)]
    eos_id: Option<i64>,
    unk_score: f64,
    byte_fallback: bool,
    normalizer: NormalizerConfig,
}

#[derive(Debug, Clone, Copy)]
enum ViterbiStep {
    None,
    Token(i64),
    UnknownChar,
}

impl PocketTokenizer {
    /// Loads and parses a `SentencePiece` `tokenizer.model` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, DomainError> {
        if !path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing SentencePiece tokenizer model: {}",
                path.display()
            )));
        }
        let bytes = std::fs::read(path).map_err(|err| {
            DomainError::Internal(format!(
                "failed to read tokenizer model {}: {err}",
                path.display()
            ))
        })?;
        Self::from_bytes(&bytes)
    }

    /// Parses a `SentencePiece` `ModelProto` directly from serialized protobuf bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DomainError> {
        let mut reader = ProtoReader::new(bytes);
        let mut pieces = Vec::new();
        let mut trainer = TrainerConfig::default();
        let mut normalizer = NormalizerConfig::default();

        while !reader.is_empty() {
            let (field_number, wire_type) = reader.read_tag()?;
            match (field_number, wire_type) {
                (1, 2) => {
                    let sub = reader.read_bytes()?;
                    pieces.push(parse_sentence_piece(sub)?);
                }
                (2, 2) => {
                    let sub = reader.read_bytes()?;
                    trainer = parse_trainer_spec(sub)?;
                }
                (3, 2) => {
                    let sub = reader.read_bytes()?;
                    normalizer = parse_normalizer_spec(sub)?;
                }
                (_, wt) => reader.skip_field(wt)?,
            }
        }

        if pieces.is_empty() {
            return Err(DomainError::Integrity(
                "SentencePiece ModelProto contains no vocabulary pieces".into(),
            ));
        }

        let mut vocab_map = HashMap::with_capacity(pieces.len());
        let mut byte_pieces = [None; 256];
        let mut max_piece_bytes = 0usize;
        let mut min_normal_score = f32::INFINITY;
        let mut detected_unk_id = None;
        let mut has_byte_pieces = false;

        for (idx, entry) in pieces.iter().enumerate() {
            let id = idx as i64;
            match entry.piece_type {
                PieceType::Normal | PieceType::UserDefined => {
                    if !entry.piece.is_empty() {
                        let score = if entry.piece_type == PieceType::UserDefined {
                            0.0
                        } else {
                            if !entry.score.is_finite() {
                                continue;
                            }
                            min_normal_score = min_normal_score.min(entry.score);
                            entry.score
                        };
                        max_piece_bytes = max_piece_bytes.max(entry.piece.len());
                        vocab_map.entry(entry.piece.clone()).or_insert((id, score));
                    }
                }
                PieceType::Unknown => {
                    if detected_unk_id.is_none() {
                        detected_unk_id = Some(id);
                    }
                }
                PieceType::Byte => {
                    if let Some(byte_val) = parse_byte_piece(&entry.piece) {
                        byte_pieces[usize::from(byte_val)] = Some(id);
                        has_byte_pieces = true;
                    }
                }
                PieceType::Control | PieceType::Unused => {}
            }
        }

        let unk_id = detected_unk_id.or(trainer.unk_id).unwrap_or(0);
        let unk_score = if min_normal_score.is_finite() {
            f64::from(min_normal_score) - 10.0
        } else {
            -100.0
        };

        Ok(Self {
            #[cfg(test)]
            pieces,
            vocab_map,
            byte_pieces,
            max_piece_bytes: max_piece_bytes.max(1),
            unk_id,
            #[cfg(test)]
            bos_id: trainer.bos_id.filter(|&id| id >= 0),
            #[cfg(test)]
            eos_id: trainer.eos_id.filter(|&id| id >= 0),
            unk_score,
            byte_fallback: trainer.byte_fallback || has_byte_pieces,
            normalizer,
        })
    }

    /// Returns the total vocabulary size.
    #[cfg(test)]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Returns the `<unk>` token ID.
    #[cfg(test)]
    pub fn unk_id(&self) -> i64 {
        self.unk_id
    }

    /// Returns the configured BOS token ID if present.
    #[cfg(test)]
    pub fn bos_id(&self) -> Option<i64> {
        self.bos_id
    }

    /// Returns the configured EOS token ID if present.
    #[cfg(test)]
    pub fn eos_id(&self) -> Option<i64> {
        self.eos_id
    }

    /// Looks up the raw piece string for a token ID.
    #[cfg(test)]
    pub fn decode_piece(&self, id: i64) -> Option<&str> {
        let idx = usize::try_from(id).ok()?;
        self.pieces.get(idx).map(|p| p.piece.as_str())
    }

    /// Normalizes input text and performs Viterbi unigram segmentation into token IDs.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let normalized = self.normalize(text);
        if normalized.is_empty() {
            return Vec::new();
        }

        let mut boundaries: Vec<usize> = normalized.char_indices().map(|(i, _)| i).collect();
        boundaries.push(normalized.len());
        let num_chars = boundaries.len() - 1;

        let mut best_score = vec![f64::NEG_INFINITY; num_chars + 1];
        let mut best_prev = vec![0usize; num_chars + 1];
        let mut best_step = vec![ViterbiStep::None; num_chars + 1];
        best_score[0] = 0.0;

        for start_idx in 0..num_chars {
            let base = best_score[start_idx];
            if !base.is_finite() {
                continue;
            }

            let start_byte = boundaries[start_idx];
            let mut matched_single_char = false;

            for end_idx in (start_idx + 1)..=num_chars {
                let end_byte = boundaries[end_idx];
                if end_byte - start_byte > self.max_piece_bytes {
                    break;
                }
                if let Some(&(id, score)) = self.vocab_map.get(&normalized[start_byte..end_byte]) {
                    if end_idx == start_idx + 1 {
                        matched_single_char = true;
                    }
                    let cand = base + f64::from(score);
                    if cand > best_score[end_idx] {
                        best_score[end_idx] = cand;
                        best_prev[end_idx] = start_idx;
                        best_step[end_idx] = ViterbiStep::Token(id);
                    }
                }
            }

            if !matched_single_char {
                let next_idx = start_idx + 1;
                let unk_cand = base + self.unk_score;
                if unk_cand > best_score[next_idx] {
                    best_score[next_idx] = unk_cand;
                    best_prev[next_idx] = start_idx;
                    best_step[next_idx] = ViterbiStep::UnknownChar;
                }
            }
        }

        // Backtrack from end to start over character boundary indices.
        let mut segments = Vec::new();
        let mut cursor = num_chars;
        while cursor > 0 {
            let prev = best_prev[cursor];
            segments.push((boundaries[prev], boundaries[cursor], best_step[cursor]));
            cursor = prev;
        }
        segments.reverse();

        let mut token_ids = Vec::with_capacity(segments.len());
        let mut last_was_unk = false;

        for (start, end, step) in segments {
            match step {
                ViterbiStep::Token(id) => {
                    token_ids.push(id);
                    last_was_unk = false;
                }
                ViterbiStep::UnknownChar | ViterbiStep::None => {
                    let span_bytes = &normalized.as_bytes()[start..end];
                    if self.byte_fallback
                        && span_bytes
                            .iter()
                            .all(|&b| self.byte_pieces[usize::from(b)].is_some())
                    {
                        for &b in span_bytes {
                            if let Some(byte_id) = self.byte_pieces[usize::from(b)] {
                                token_ids.push(byte_id);
                            }
                        }
                        last_was_unk = false;
                    } else if !last_was_unk {
                        token_ids.push(self.unk_id);
                        last_was_unk = true;
                    }
                }
            }
        }

        token_ids
    }

    fn normalize(&self, text: &str) -> String {
        let lower_name = self.normalizer.name.to_ascii_lowercase();
        let unicode_norm: String = if lower_name.contains("nfkc") || lower_name.contains("nmt") {
            text.nfkc().collect()
        } else {
            text.nfc().collect()
        };

        let collapsed = if self.normalizer.remove_extra_whitespaces {
            let mut out = String::with_capacity(unicode_norm.len());
            for (idx, word) in unicode_norm.split_whitespace().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                out.push_str(word);
            }
            out
        } else {
            unicode_norm
        };

        if collapsed.is_empty() {
            return collapsed;
        }

        if self.normalizer.escape_whitespaces {
            let mut out = String::with_capacity(collapsed.len() + 4);
            if self.normalizer.add_dummy_prefix && !collapsed.starts_with(SPIECE_UNDERLINE) {
                out.push(SPIECE_UNDERLINE);
            }
            for ch in collapsed.chars() {
                if ch.is_whitespace() {
                    out.push(SPIECE_UNDERLINE);
                } else {
                    out.push(ch);
                }
            }
            out
        } else if self.normalizer.add_dummy_prefix && !collapsed.starts_with(' ') {
            format!(" {collapsed}")
        } else {
            collapsed
        }
    }
}

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let hex_part = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex_part.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex_part, 16).ok()
}

fn parse_sentence_piece(bytes: &[u8]) -> Result<SentencePieceEntry, DomainError> {
    let mut reader = ProtoReader::new(bytes);
    let mut piece = String::new();
    let mut score = 0.0_f32;
    let mut piece_type = PieceType::Normal;

    while !reader.is_empty() {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            (1, 2) => piece = reader.read_string()?,
            (2, 5) => score = reader.read_f32()?,
            (3, 0) => piece_type = PieceType::from_proto(reader.read_varint()?),
            (_, wt) => reader.skip_field(wt)?,
        }
    }

    Ok(SentencePieceEntry {
        piece,
        score,
        piece_type,
    })
}

fn parse_trainer_spec(bytes: &[u8]) -> Result<TrainerConfig, DomainError> {
    let mut reader = ProtoReader::new(bytes);
    let mut cfg = TrainerConfig::default();

    while !reader.is_empty() {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            (35, 0) => cfg.byte_fallback = reader.read_varint()? != 0,
            (40, 0) => cfg.unk_id = Some(i64::from(reader.read_varint()? as i32)),
            (41, 0) => {
                let val = i64::from(reader.read_varint()? as i32);
                #[cfg(test)]
                {
                    cfg.bos_id = Some(val);
                }
                #[cfg(not(test))]
                let _ = val;
            }
            (42, 0) => {
                let val = i64::from(reader.read_varint()? as i32);
                #[cfg(test)]
                {
                    cfg.eos_id = Some(val);
                }
                #[cfg(not(test))]
                let _ = val;
            }
            (_, wt) => reader.skip_field(wt)?,
        }
    }

    Ok(cfg)
}

fn parse_normalizer_spec(bytes: &[u8]) -> Result<NormalizerConfig, DomainError> {
    let mut reader = ProtoReader::new(bytes);
    let mut cfg = NormalizerConfig::default();

    while !reader.is_empty() {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            (1, 2) => cfg.name = reader.read_string()?,
            (3, 0) => cfg.add_dummy_prefix = reader.read_varint()? != 0,
            (4, 0) => cfg.remove_extra_whitespaces = reader.read_varint()? != 0,
            (5, 0) => cfg.escape_whitespaces = reader.read_varint()? != 0,
            (_, wt) => reader.skip_field(wt)?,
        }
    }

    Ok(cfg)
}

/// Minimal zero-dependency protobuf wire-format decoder.
struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64, DomainError> {
        let mut result = 0_u64;
        let mut shift = 0_u32;

        for _ in 0..10 {
            let byte = *self.buf.get(self.pos).ok_or_else(|| {
                DomainError::Integrity("truncated varint in SentencePiece protobuf".into())
            })?;
            self.pos += 1;
            result |= u64::from(byte & 0x7F) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }

        Err(DomainError::Integrity(
            "varint overflow in SentencePiece protobuf".into(),
        ))
    }

    fn read_tag(&mut self) -> Result<(u32, u8), DomainError> {
        let tag = self.read_varint()?;
        let wire_type = (tag & 0x07) as u8;
        let field_number = (tag >> 3) as u32;
        if field_number == 0 {
            return Err(DomainError::Integrity(
                "invalid field number 0 in SentencePiece protobuf".into(),
            ));
        }
        Ok((field_number, wire_type))
    }

    fn read_f32(&mut self) -> Result<f32, DomainError> {
        let end = self.pos.checked_add(4).ok_or_else(|| {
            DomainError::Integrity("offset overflow reading f32 in protobuf".into())
        })?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            DomainError::Integrity("truncated 32-bit field in SentencePiece protobuf".into())
        })?;
        self.pos = end;
        let arr: [u8; 4] = slice
            .try_into()
            .map_err(|_| DomainError::Integrity("invalid 32-bit field length".into()))?;
        Ok(f32::from_le_bytes(arr))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8], DomainError> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            DomainError::Integrity("length-delimited field exceeds addressable size".into())
        })?;
        let end = self.pos.checked_add(len).ok_or_else(|| {
            DomainError::Integrity("length-delimited field offset overflow".into())
        })?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            DomainError::Integrity(
                "truncated length-delimited field in SentencePiece protobuf".into(),
            )
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<String, DomainError> {
        let raw = self.read_bytes()?;
        String::from_utf8(raw.to_vec()).map_err(|err| {
            DomainError::Integrity(format!(
                "invalid UTF-8 piece in SentencePiece protobuf: {err}"
            ))
        })
    }

    fn skip_field(&mut self, wire_type: u8) -> Result<(), DomainError> {
        self.skip_field_with_depth(wire_type, 0)
    }

    fn skip_field_with_depth(&mut self, wire_type: u8, depth: usize) -> Result<(), DomainError> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            1 => {
                let end = self.pos.checked_add(8).ok_or_else(|| {
                    DomainError::Integrity("offset overflow skipping 64-bit protobuf field".into())
                })?;
                if end > self.buf.len() {
                    return Err(DomainError::Integrity(
                        "truncated 64-bit field in SentencePiece protobuf".into(),
                    ));
                }
                self.pos = end;
                Ok(())
            }
            2 => {
                let _ = self.read_bytes()?;
                Ok(())
            }
            3 => {
                if depth >= MAX_PROTO_GROUP_DEPTH {
                    return Err(DomainError::Integrity(format!(
                        "protobuf group nesting exceeds maximum depth {MAX_PROTO_GROUP_DEPTH}"
                    )));
                }
                // Deprecated protobuf start-group; consume until matching end-group (4).
                loop {
                    let (_, inner_wt) = self.read_tag()?;
                    if inner_wt == 4 {
                        return Ok(());
                    }
                    self.skip_field_with_depth(inner_wt, depth + 1)?;
                }
            }
            5 => {
                let _ = self.read_f32()?;
                Ok(())
            }
            other => Err(DomainError::Integrity(format!(
                "unsupported protobuf wire type {other} in SentencePiece model"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn push_tag(out: &mut Vec<u8>, field_num: u32, wire_type: u8) {
        push_varint(out, (u64::from(field_num) << 3) | u64::from(wire_type));
    }

    fn push_bytes_field(out: &mut Vec<u8>, field_num: u32, payload: &[u8]) {
        push_tag(out, field_num, 2);
        push_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn encode_piece(piece: &str, score: f32, piece_type: u64) -> Vec<u8> {
        let mut msg = Vec::new();
        push_bytes_field(&mut msg, 1, piece.as_bytes());
        push_tag(&mut msg, 2, 5);
        msg.extend_from_slice(&score.to_le_bytes());
        push_tag(&mut msg, 3, 0);
        push_varint(&mut msg, piece_type);
        msg
    }

    fn encode_trainer_spec(byte_fallback: bool, unk_id: i32, bos_id: i32, eos_id: i32) -> Vec<u8> {
        let mut msg = Vec::new();
        push_tag(&mut msg, 35, 0);
        push_varint(&mut msg, u64::from(byte_fallback));
        push_tag(&mut msg, 40, 0);
        push_varint(&mut msg, i64::from(unk_id) as u64);
        push_tag(&mut msg, 41, 0);
        push_varint(&mut msg, i64::from(bos_id) as u64);
        push_tag(&mut msg, 42, 0);
        push_varint(&mut msg, i64::from(eos_id) as u64);
        msg
    }

    fn build_synthetic_model(include_bytes: bool) -> Vec<u8> {
        let mut proto = Vec::new();
        let pieces: Vec<(&str, f32, u64)> = vec![
            ("<unk>", 0.0, 2),    // 0
            ("<s>", 0.0, 3),      // 1
            ("</s>", 0.0, 3),     // 2
            ("▁", -5.0, 1),       // 3
            ("▁hello", -1.5, 1),  // 4
            ("▁he", -3.0, 1),     // 5
            ("llo", -3.5, 1),     // 6
            ("▁world", -1.2, 1),  // 7
            ("▁wor", -4.0, 1),    // 8
            ("ld", -4.0, 1),      // 9
            ("!", -2.0, 1),       // 10
            ("h", -6.0, 1),       // 11
            ("e", -6.0, 1),       // 12
            ("l", -6.0, 1),       // 13
            ("o", -6.0, 1),       // 14
            ("▁o", -2.5, 1),      // 15
            ("l", -6.0, 1),       // 16 (duplicate ignored by vocab_map)
            ("<CUSTOM>", 0.0, 4), // 17 user-defined
        ];

        for (piece, score, ty) in pieces {
            let encoded = encode_piece(piece, score, ty);
            push_bytes_field(&mut proto, 1, &encoded);
        }

        if include_bytes {
            for b in 0..=255u8 {
                let piece = format!("<0x{b:02X}>");
                let encoded = encode_piece(&piece, 0.0, 6);
                push_bytes_field(&mut proto, 1, &encoded);
            }
        }

        let trainer = encode_trainer_spec(include_bytes, 0, 1, 2);
        push_bytes_field(&mut proto, 2, &trainer);

        // Add an unknown 64-bit field (field 99) to ensure wire skipping works cleanly.
        push_tag(&mut proto, 99, 1);
        proto.extend_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());

        proto
    }

    fn encode_normalizer_spec(
        name: Option<&str>,
        add_dummy_prefix: bool,
        remove_extra_whitespaces: bool,
        escape_whitespaces: bool,
    ) -> Vec<u8> {
        let mut msg = Vec::new();
        if let Some(n) = name {
            push_bytes_field(&mut msg, 1, n.as_bytes());
        }
        push_tag(&mut msg, 3, 0);
        push_varint(&mut msg, u64::from(add_dummy_prefix));
        push_tag(&mut msg, 4, 0);
        push_varint(&mut msg, u64::from(remove_extra_whitespaces));
        push_tag(&mut msg, 5, 0);
        push_varint(&mut msg, u64::from(escape_whitespaces));
        msg
    }

    #[test]
    fn viterbi_prefers_higher_scoring_unigram_segmentation() {
        let model_bytes = build_synthetic_model(false);
        let tok = PocketTokenizer::from_bytes(&model_bytes).unwrap();

        assert_eq!(tok.unk_id(), 0);
        assert_eq!(tok.bos_id(), Some(1));
        assert_eq!(tok.eos_id(), Some(2));
        assert_eq!(tok.vocab_size(), 18);
        assert_eq!(tok.decode_piece(4), Some("▁hello"));

        // "▁hello" (-1.5) beats "▁he" (-3.0) + "llo" (-3.5) = -6.5.
        // "▁world" (-1.2) beats "▁wor" (-4.0) + "ld" (-4.0) = -8.0.
        let ids = tok.encode("  hello   world! \n");
        assert_eq!(ids, vec![4, 7, 10]);

        // Empty / whitespace-only input encodes to empty vector.
        assert_eq!(tok.encode("   \t\n  "), Vec::<i64>::new());
    }

    #[test]
    fn viterbi_handles_user_defined_and_unk_collapsing() {
        let model_bytes = build_synthetic_model(false);
        let tok = PocketTokenizer::from_bytes(&model_bytes).unwrap();

        // Unknown chars 'x', 'y', 'z' collapse into a single <unk> (0) when byte_fallback=false.
        let ids = tok.encode("xyz hello");
        assert_eq!(ids, vec![3, 0, 4]);

        // User-defined token "<CUSTOM>" has score 0.0 and segments cleanly.
        let custom_ids = tok.encode("<CUSTOM>!");
        assert_eq!(custom_ids, vec![3, 17, 10]);
    }

    #[test]
    fn byte_fallback_encodes_unseen_multibyte_utf8_characters() {
        let model_bytes = build_synthetic_model(true);
        let tok = PocketTokenizer::from_bytes(&model_bytes).unwrap();

        // 'ã' is UTF-8 [0xC3, 0xA3]; byte piece IDs start at index 18.
        let ids = tok.encode("ã");
        assert_eq!(ids, vec![3, 18 + 0xC3, 18 + 0xA3]);
        assert_eq!(tok.decode_piece(18 + 0xC3), Some("<0xC3>"));
        assert_eq!(tok.decode_piece(18 + 0xA3), Some("<0xA3>"));
    }

    #[test]
    fn truncated_or_empty_protobuf_returns_integrity_error() {
        assert!(matches!(
            PocketTokenizer::from_bytes(&[]),
            Err(DomainError::Integrity(_))
        ));
        // Field 1 length-delimited claiming 50 bytes, but only 2 provided.
        let truncated = vec![0x0A, 50, 0x01, 0x02];
        assert!(matches!(
            PocketTokenizer::from_bytes(&truncated),
            Err(DomainError::Integrity(_))
        ));
    }

    #[test]
    fn normalizer_spec_uses_sentencepiece_proto_field_numbers() {
        let mut model_bytes = build_synthetic_model(false);
        let normalizer = encode_normalizer_spec(None, true, false, true);
        push_bytes_field(&mut model_bytes, 3, &normalizer);

        let tok = PocketTokenizer::from_bytes(&model_bytes).unwrap();
        assert!(tok.normalizer.add_dummy_prefix);
        assert!(!tok.normalizer.remove_extra_whitespaces);
        assert!(tok.normalizer.escape_whitespaces);

        // Leading dummy prefix `▁` must be prepended so "hello" encodes as `▁hello` (ID 4).
        let ids = tok.encode("hello world!");
        assert_eq!(ids, vec![4, 7, 10]);
        assert_eq!(tok.decode_piece(ids[0]), Some("▁hello"));

        // With remove_extra_whitespaces=false, repeated spaces remain as explicit `▁` pieces.
        let spaced_ids = tok.encode("hello  world!");
        assert_eq!(spaced_ids, vec![4, 3, 7, 10]);
    }

    #[test]
    fn deep_protobuf_group_nesting_is_rejected_with_integrity_error() {
        let mut crafted = Vec::new();
        // Nest MAX_PROTO_GROUP_DEPTH + 1 start-group tags (wire type 3) on field 99.
        for _ in 0..=MAX_PROTO_GROUP_DEPTH {
            push_tag(&mut crafted, 99, 3);
        }
        for _ in 0..=MAX_PROTO_GROUP_DEPTH {
            push_tag(&mut crafted, 99, 4);
        }
        let err = PocketTokenizer::from_bytes(&crafted)
            .expect_err("deeply nested protobuf groups must fail");
        assert!(matches!(err, DomainError::Integrity(_)));
    }

    #[test]
    fn non_finite_piece_scores_are_filtered_out() {
        let mut proto = Vec::new();
        let pieces: Vec<(&str, f32, u64)> = vec![
            ("<unk>", 0.0, 2),               // 0
            ("▁", -5.0, 1),                  // 1
            ("▁bad", f32::NAN, 1),           // 2 (filtered out)
            ("▁inf", f32::INFINITY, 1),      // 3 (filtered out)
            ("▁ninf", f32::NEG_INFINITY, 1), // 4 (filtered out)
            ("▁ok", -1.0, 1),                // 5
            ("b", -4.0, 1),                  // 6
            ("a", -4.0, 1),                  // 7
            ("d", -4.0, 1),                  // 8
        ];
        for (piece, score, ty) in pieces {
            push_bytes_field(&mut proto, 1, &encode_piece(piece, score, ty));
        }
        let tok = PocketTokenizer::from_bytes(&proto).unwrap();

        // "bad" must fall back to valid character pieces rather than picking the NaN piece (ID 2).
        assert_eq!(tok.encode("bad"), vec![1, 6, 7, 8]);
        // "ok" encodes cleanly to ID 5.
        assert_eq!(tok.encode("ok"), vec![5]);
        // "+inf"/"-inf" pieces are absent from vocab_map.
        assert!(!tok.vocab_map.contains_key("▁bad"));
        assert!(!tok.vocab_map.contains_key("▁inf"));
        assert!(!tok.vocab_map.contains_key("▁ninf"));
    }

    #[test]
    fn nfd_portuguese_normalizes_to_nfc_and_nfkc_when_configured() {
        let mut proto = Vec::new();
        let pieces: Vec<(&str, f32, u64)> = vec![
            ("<unk>", 0.0, 2), // 0
            ("▁", -5.0, 1),    // 1
            ("▁não", -1.0, 1), // 2 (precomposed NFC 'ã')
            ("▁fi", -1.0, 1),  // 3 (NFKC target for 'ﬁ' U+FB01)
        ];
        for (piece, score, ty) in pieces {
            push_bytes_field(&mut proto, 1, &encode_piece(piece, score, ty));
        }

        // Default normalizer (no NFKC/NMT name) applies NFC so NFD "na\u{0303}o" matches "▁não".
        let default_tok = PocketTokenizer::from_bytes(&proto).unwrap();
        assert_eq!(default_tok.encode("na\u{0303}o"), vec![2]);

        // NormalizerSpec name containing "nmt" or "nfkc" applies NFKC so 'ﬁ' -> "fi".
        let mut nfkc_proto = proto;
        let norm = encode_normalizer_spec(Some("nmt_nfkc"), true, true, true);
        push_bytes_field(&mut nfkc_proto, 3, &norm);
        let compat_tok = PocketTokenizer::from_bytes(&nfkc_proto).unwrap();
        assert_eq!(compat_tok.encode("na\u{0303}o \u{FB01}"), vec![2, 3]);
    }

    #[test]
    fn non_ascii_whitespace_escapes_to_spiece_underline() {
        let mut model_bytes = build_synthetic_model(false);
        // remove_extra_whitespaces=false, escape_whitespaces=true, NFC (not NFKC) so \u{00A0}
        // remains a non-ASCII whitespace char until escape_whitespaces converts it.
        let normalizer = encode_normalizer_spec(Some("identity"), true, false, true);
        push_bytes_field(&mut model_bytes, 3, &normalizer);

        let tok = PocketTokenizer::from_bytes(&model_bytes).unwrap();
        // Both NBSP (\u{00A0}) and tab (\t) escape to `▁`, allowing "▁world" (ID 7) to match.
        assert_eq!(tok.encode("hello\u{00A0}world!"), vec![4, 7, 10]);
        assert_eq!(tok.encode("hello\tworld!"), vec![4, 7, 10]);
        assert_eq!(tok.encode("hello\u{00A0}\tworld!"), vec![4, 3, 7, 10]);
    }
}
