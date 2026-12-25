use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use zip::ZipArchive;

use crate::domain::error::DomainError;
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind};

/// Embedding dimensionality of each Kokoro-82M v1.0 voice style vector.
pub const STYLE_DIM: usize = 256;

/// Maximum number of phoneme tokens per Kokoro-82M v1.0 inference pass
/// (excluding the leading and trailing `0` pad tokens, yielding at most 512 total tokens).
pub const MAX_PHONEME_TOKENS: usize = 510;

/// Total size of the Kokoro-82M v1.0 token vocabulary (`0..=177`).
pub const KOKORO_VOCAB_SIZE: usize = 178;

static ESPEAK_AVAILABLE: OnceLock<bool> = OnceLock::new();

/// Loaded Kokoro-82M v1.0 voice style bank parsed from a `.npz` (`voices-v1.0.bin`) archive.
///
/// Each voice entry stores `N * 256` little-endian `f32` style embeddings indexed by phoneme
/// sequence length.
#[derive(Debug, Clone)]
pub struct VoiceBank {
    voices: HashMap<String, Vec<f32>>,
}

impl VoiceBank {
    /// Loads and validates a Kokoro `.npz` voice bank from disk.
    pub fn from_file(path: &Path) -> Result<Self, DomainError> {
        if !path.exists() {
            return Err(DomainError::ModelNotInstalled(format!(
                "missing Kokoro voice bank file: {}",
                path.display()
            )));
        }
        let file = File::open(path).map_err(|err| {
            DomainError::Integrity(format!(
                "failed to open Kokoro voice bank {}: {err}",
                path.display()
            ))
        })?;
        Self::from_reader(file)
    }

    /// Loads and validates a Kokoro `.npz` voice bank from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DomainError> {
        Self::from_reader(Cursor::new(bytes))
    }

    fn from_reader<R: Read + Seek>(reader: R) -> Result<Self, DomainError> {
        let mut archive = ZipArchive::new(reader).map_err(|err| {
            DomainError::Integrity(format!("invalid Kokoro .npz zip archive: {err}"))
        })?;

        let mut voices = HashMap::new();
        for idx in 0..archive.len() {
            let mut entry = archive.by_index(idx).map_err(|err| {
                DomainError::Integrity(format!("failed to read .npz entry #{idx}: {err}"))
            })?;
            let raw_name = entry.name().to_string();
            let Some(stem) = raw_name
                .rsplit('/')
                .next()
                .and_then(|file| file.strip_suffix(".npy"))
            else {
                continue;
            };
            if stem.is_empty() {
                continue;
            }

            let mut buf = Vec::new();
            entry.read_to_end(&mut buf).map_err(|err| {
                DomainError::Integrity(format!(
                    "failed to decompress .npy entry '{raw_name}': {err}"
                ))
            })?;
            let weights = parse_npy_f32(&buf).map_err(|err| {
                DomainError::Integrity(format!("invalid .npy voice tensor '{raw_name}': {err}"))
            })?;
            voices.insert(stem.to_string(), weights);
        }

        if voices.is_empty() {
            return Err(DomainError::Integrity(
                "Kokoro voice bank archive contains no .npy voice entries".into(),
            ));
        }

        Ok(Self { voices })
    }

    /// Number of loaded base voices.
    pub fn len(&self) -> usize {
        self.voices.len()
    }

    /// Returns `true` if no voices are present.
    pub fn is_empty(&self) -> bool {
        self.voices.is_empty()
    }

    /// Sorted list of available base voice identifiers.
    pub fn voice_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.voices.keys().cloned().collect();
        names.sort();
        names
    }

    /// Builds sorted `BaseVoiceInfo` descriptors inferred from installed voice IDs.
    pub fn list_base_voices(&self) -> Vec<BaseVoiceInfo> {
        self.voice_names()
            .into_iter()
            .map(|id| {
                let language = infer_language_from_voice_id(&id).to_string();
                BaseVoiceInfo {
                    id,
                    engine: TtsEngineKind::Kokoro,
                    language,
                }
            })
            .collect()
    }

    /// Slices the 256-dim style vector corresponding to a padded token sequence of length
    /// `token_count` (`style_idx = (token_count.saturating_sub(2)).min(max_rows - 1)`).
    pub fn style_vector(
        &self,
        voice_name: &str,
        token_count: usize,
    ) -> Result<&[f32], DomainError> {
        let data = self.voices.get(voice_name).ok_or_else(|| {
            DomainError::NotFound(format!("kokoro base voice not found: {voice_name}"))
        })?;
        let max_rows = data.len() / STYLE_DIM;
        if max_rows == 0 {
            return Err(DomainError::Integrity(format!(
                "kokoro voice '{voice_name}' has empty style table"
            )));
        }
        let style_idx = token_count.saturating_sub(2).min(max_rows - 1);
        let start = style_idx * STYLE_DIM;
        let end = start + STYLE_DIM;
        Ok(&data[start..end])
    }
}

/// Infers a BCP-47 language tag from a Kokoro voice identifier prefix.
pub fn infer_language_from_voice_id(voice_id: &str) -> &'static str {
    match voice_id.bytes().next().map(|b| b.to_ascii_lowercase()) {
        Some(b'p') => "pt-BR",
        Some(b'b') => "en-GB",
        Some(b'e') => "es",
        Some(b'f') => "fr",
        Some(b'h') => "hi",
        Some(b'i') => "it",
        Some(b'j') => "ja",
        Some(b'z') => "zh",
        _ => "en-US",
    }
}

/// Parses a `NumPy` `.npy` (v1.0/v2.0/v3.0) `float32` tensor of shape `[N, 1, 256]`, `[N, 256]`,
/// or `[256]` into a contiguous `Vec<f32>` with stride `256`.
pub fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, DomainError> {
    const MAGIC: &[u8; 6] = b"\x93NUMPY";

    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(DomainError::Integrity("invalid NPY magic header".into()));
    }

    let major = bytes[6];
    // bytes[7] holds the NPY minor format version (currently 0).
    let (header_start, header_len) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10_usize, len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(DomainError::Integrity(
                    "truncated NPY v2 header length".into(),
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12_usize, len)
        }
        other => {
            return Err(DomainError::Integrity(format!(
                "unsupported NPY format version {other}"
            )));
        }
    };

    let data_start = header_start
        .checked_add(header_len)
        .ok_or_else(|| DomainError::Integrity("NPY header length overflow".into()))?;
    if bytes.len() < data_start {
        return Err(DomainError::Integrity(
            "NPY header extends beyond buffer".into(),
        ));
    }

    let header = std::str::from_utf8(&bytes[header_start..data_start])
        .map_err(|err| DomainError::Integrity(format!("NPY header is not valid UTF-8: {err}")))?;

    let descr = parse_npy_string_field(header, "descr")?;
    let little_endian = match descr.as_str() {
        "<f4" | "=f4" | "f4" => true,
        ">f4" => false,
        other => {
            return Err(DomainError::Integrity(format!(
                "unsupported NPY dtype '{other}', expected float32 (<f4)"
            )));
        }
    };

    let fortran_order = parse_npy_bool_field(header, "fortran_order")?;
    let shape = parse_npy_shape(header)?;
    if fortran_order && shape.len() > 1 {
        return Err(DomainError::Integrity(
            "Fortran-ordered multi-dimensional NPY arrays are not supported".into(),
        ));
    }

    let rows = match shape.as_slice() {
        [n, 1, dim] | [n, dim] if *dim == STYLE_DIM && *n > 0 => *n,
        [dim] if *dim == STYLE_DIM => 1,
        _ => {
            return Err(DomainError::Integrity(format!(
                "unexpected Kokoro voice tensor shape {shape:?}, expected [N, 1, {STYLE_DIM}] or [N, {STYLE_DIM}]"
            )));
        }
    };

    let expected_elems = rows
        .checked_mul(STYLE_DIM)
        .ok_or_else(|| DomainError::Integrity("NPY element count overflow".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| DomainError::Integrity("NPY byte length overflow".into()))?;

    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(DomainError::Integrity(format!(
            "NPY payload size mismatch: expected {expected_bytes} bytes, got {}",
            payload.len()
        )));
    }

    let mut out = Vec::with_capacity(expected_elems);
    for &raw in payload.as_chunks::<4>().0 {
        let val = if little_endian {
            f32::from_le_bytes(raw)
        } else {
            f32::from_be_bytes(raw)
        };
        out.push(val);
    }

    Ok(out)
}

fn find_npy_key<'a>(header: &'a str, key: &str) -> Result<&'a str, DomainError> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let pos = header
        .find(&single)
        .map(|i| i + single.len())
        .or_else(|| header.find(&double).map(|i| i + double.len()))
        .ok_or_else(|| DomainError::Integrity(format!("NPY header missing '{key}' field")))?;
    let rest = header[pos..].trim_start();
    rest.strip_prefix(':')
        .map(str::trim_start)
        .ok_or_else(|| DomainError::Integrity(format!("NPY header malformed around '{key}'")))
}

fn parse_npy_string_field(header: &str, key: &str) -> Result<String, DomainError> {
    let rest = find_npy_key(header, key)?;
    let quote = rest
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| DomainError::Integrity(format!("NPY field '{key}' is not a string")))?;
    let after_open = &rest[quote.len_utf8()..];
    let end = after_open
        .find(quote)
        .ok_or_else(|| DomainError::Integrity(format!("unterminated NPY string for '{key}'")))?;
    Ok(after_open[..end].to_string())
}

fn parse_npy_bool_field(header: &str, key: &str) -> Result<bool, DomainError> {
    let rest = find_npy_key(header, key)?;
    if rest.starts_with("False") {
        Ok(false)
    } else if rest.starts_with("True") {
        Ok(true)
    } else {
        Err(DomainError::Integrity(format!(
            "invalid boolean value for NPY field '{key}'"
        )))
    }
}

fn parse_npy_shape(header: &str) -> Result<Vec<usize>, DomainError> {
    let rest = find_npy_key(header, "shape")?;
    let after_open = rest
        .strip_prefix('(')
        .ok_or_else(|| DomainError::Integrity("NPY shape missing opening '('".into()))?;
    let close = after_open
        .find(')')
        .ok_or_else(|| DomainError::Integrity("NPY shape missing closing ')'".into()))?;
    let inner = after_open[..close].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let dim = token.parse::<usize>().map_err(|err| {
            DomainError::Integrity(format!("invalid NPY shape dimension '{token}': {err}"))
        })?;
        dims.push(dim);
    }
    Ok(dims)
}

/// Exact Kokoro-82M v1.0 178-entry (`0..=177`) IPA symbol-to-token-ID lookup table.
///
/// Token `0` is reserved for the start/end pad delimiter (`$`).
#[allow(clippy::too_many_lines)]
pub const fn char_to_token_id(ch: char) -> Option<i64> {
    match ch {
        ';' => Some(1),
        ':' => Some(2),
        ',' => Some(3),
        '.' => Some(4),
        '!' => Some(5),
        '?' => Some(6),
        '¡' => Some(7),
        '¿' => Some(8),
        '—' => Some(9),
        '…' => Some(10),
        '"' => Some(11),
        '(' => Some(12),
        ')' => Some(13),
        '“' => Some(14),
        '”' => Some(15),
        ' ' => Some(16),
        '\u{0303}' => Some(17),
        'ʣ' => Some(18),
        'ʥ' => Some(19),
        'ʦ' => Some(20),
        'ʨ' => Some(21),
        'ᵝ' => Some(22),
        'ꭧ' => Some(23),
        'A' => Some(24),
        'I' => Some(25),
        'O' => Some(26),
        'Q' => Some(27),
        'S' => Some(28),
        'T' => Some(29),
        'W' => Some(30),
        'Y' => Some(31),
        'ᵊ' => Some(32),
        'a' => Some(43),
        'b' => Some(44),
        'c' => Some(45),
        'd' => Some(46),
        'e' => Some(47),
        'f' => Some(48),
        'h' => Some(50),
        'i' => Some(51),
        'j' => Some(52),
        'k' => Some(53),
        'l' => Some(54),
        'm' => Some(55),
        'n' => Some(56),
        'o' => Some(57),
        'p' => Some(58),
        'q' => Some(59),
        'r' => Some(60),
        's' => Some(61),
        't' => Some(62),
        'u' => Some(63),
        'v' => Some(64),
        'w' => Some(65),
        'x' => Some(66),
        'y' => Some(67),
        'z' => Some(68),
        'ɑ' => Some(69),
        'ɐ' => Some(70),
        'ɒ' => Some(71),
        'æ' => Some(72),
        'ɓ' => Some(73),
        'ʙ' => Some(74),
        'β' => Some(75),
        'ɔ' => Some(76),
        'ɕ' => Some(77),
        'ç' => Some(78),
        'ɗ' => Some(79),
        'ɖ' => Some(80),
        'ð' => Some(81),
        'ʤ' => Some(82),
        'ə' => Some(83),
        'ɘ' => Some(84),
        'ɚ' => Some(85),
        'ɛ' => Some(86),
        'ɜ' => Some(87),
        'ɝ' => Some(88),
        'ɞ' => Some(89),
        'ɟ' => Some(90),
        'ʄ' => Some(91),
        'g' | 'ɡ' => Some(92),
        'ɠ' => Some(93),
        'ɢ' => Some(94),
        'ʛ' => Some(95),
        'ɦ' => Some(96),
        'ɧ' => Some(97),
        'ħ' => Some(98),
        'ɥ' => Some(99),
        'ʜ' => Some(100),
        'ɨ' => Some(101),
        'ɪ' => Some(102),
        'ʝ' => Some(103),
        'ɭ' => Some(104),
        'ɬ' => Some(105),
        'ɫ' => Some(106),
        'ɮ' => Some(107),
        'ʟ' => Some(108),
        'ɱ' => Some(109),
        'ɯ' => Some(110),
        'ɰ' => Some(111),
        'ŋ' => Some(112),
        'ɳ' => Some(113),
        'ɲ' => Some(114),
        'ɴ' => Some(115),
        'ø' => Some(116),
        'ɵ' => Some(117),
        'ɸ' => Some(118),
        'θ' => Some(119),
        'œ' => Some(120),
        'ɶ' => Some(121),
        'ʘ' => Some(122),
        'ɹ' => Some(123),
        'ɺ' => Some(124),
        'ɾ' => Some(125),
        'ɻ' => Some(126),
        'ʀ' => Some(127),
        'ʁ' => Some(128),
        'ɽ' => Some(129),
        'ʂ' => Some(130),
        'ʃ' => Some(131),
        'ʈ' => Some(132),
        'ʧ' => Some(133),
        'ʉ' => Some(134),
        'ʊ' => Some(135),
        'ʋ' => Some(136),
        'ⱱ' => Some(137),
        'ʌ' => Some(138),
        'ɣ' => Some(139),
        'ɤ' => Some(140),
        'ʍ' => Some(141),
        'χ' => Some(142),
        'ʎ' => Some(143),
        'ʏ' => Some(144),
        'ʑ' => Some(145),
        'ʐ' => Some(146),
        'ʒ' => Some(147),
        'ʔ' => Some(148),
        'ʡ' => Some(149),
        'ʕ' => Some(150),
        'ʢ' => Some(151),
        'ǀ' => Some(152),
        'ǁ' => Some(153),
        'ǂ' => Some(154),
        'ǃ' => Some(155),
        'ˈ' => Some(156),
        'ˌ' => Some(157),
        'ː' => Some(158),
        'ˑ' => Some(159),
        'ʼ' => Some(160),
        'ʴ' => Some(161),
        'ʰ' => Some(162),
        'ʱ' => Some(163),
        'ʲ' => Some(164),
        'ʷ' => Some(165),
        'ˠ' => Some(166),
        'ˤ' => Some(167),
        '˞' => Some(168),
        '↓' => Some(169),
        '↑' => Some(170),
        '→' => Some(171),
        '↗' => Some(172),
        '↘' => Some(173),
        '\'' => Some(174),
        '\u{0329}' => Some(175),
        '’' => Some(176),
        'ᵻ' => Some(177),
        _ => None,
    }
}

/// Normalizes an IPA string (from `espeak-ng` or pure-Rust G2P) into Kokoro v1.0 symbol form.
pub fn normalize_ipa(ipa: &str) -> String {
    let mut s = ipa
        .replace("t\u{0361}ʃ", "ʧ")
        .replace("d\u{0361}ʒ", "ʤ")
        .replace("t\u{0361}s", "ʦ")
        .replace("d\u{0361}z", "ʣ")
        .replace("t\u{0361}ɕ", "ʨ")
        .replace("d\u{0361}ʑ", "ʥ")
        .replace("tʃ", "ʧ")
        .replace("dʒ", "ʤ")
        .replace("...", "…")
        .replace("--", "—");

    let mut out = String::with_capacity(s.len());
    let mut last_was_space = false;

    for ch in s.drain(..) {
        match ch {
            '\u{0361}' | '\u{035C}' => {}
            'ã' => {
                out.push('ɐ');
                out.push('\u{0303}');
                last_was_space = false;
            }
            'ẽ' => {
                out.push('e');
                out.push('\u{0303}');
                last_was_space = false;
            }
            'ĩ' => {
                out.push('i');
                out.push('\u{0303}');
                last_was_space = false;
            }
            'õ' => {
                out.push('o');
                out.push('\u{0303}');
                last_was_space = false;
            }
            'ũ' => {
                out.push('u');
                out.push('\u{0303}');
                last_was_space = false;
            }
            'g' => {
                out.push('ɡ');
                last_was_space = false;
            }
            '–' => {
                out.push('—');
                last_was_space = false;
            }
            '«' => {
                out.push('“');
                last_was_space = false;
            }
            '»' => {
                out.push('”');
                last_was_space = false;
            }
            c if c.is_whitespace() => {
                if !out.is_empty() && !last_was_space {
                    out.push(' ');
                    last_was_space = true;
                }
            }
            other => {
                out.push(other);
                last_was_space = false;
            }
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Maps an IPA string into raw Kokoro v1.0 token IDs (without leading/trailing `0` pad tokens).
pub fn ipa_to_token_ids(ipa: &str) -> Vec<i64> {
    let normalized = normalize_ipa(ipa);
    normalized.chars().filter_map(char_to_token_id).collect()
}

/// Converts text into a single Kokoro v1.0 padded token sequence `[0, ...ids..., 0]`,
/// clamping the inner phoneme span to at most [`MAX_PHONEME_TOKENS`] (510).
pub fn tokenize_text(text: &str, language: &str) -> Vec<i64> {
    let ipa = text_to_ipa(text, language);
    let mut ids = ipa_to_token_ids(&ipa);
    if ids.len() > MAX_PHONEME_TOKENS {
        ids.truncate(MAX_PHONEME_TOKENS);
    }
    let mut padded = Vec::with_capacity(ids.len() + 2);
    padded.push(0);
    padded.extend(ids);
    padded.push(0);
    padded
}

/// Converts arbitrary-length text into one or more Kokoro v1.0 padded token chunks
/// `[0, ...ids..., 0]`, where every chunk contains `1..=510` phoneme tokens.
pub fn tokenize_chunks(text: &str, language: &str) -> Vec<Vec<i64>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let sentences = split_sentences(trimmed);
    let space_id = char_to_token_id(' ').unwrap_or(16);
    let mut chunks: Vec<Vec<i64>> = Vec::new();
    let mut current: Vec<i64> = Vec::new();

    for sentence in sentences {
        let ipa = text_to_ipa(&sentence, language);
        let ids = ipa_to_token_ids(&ipa);
        if ids.is_empty() {
            continue;
        }

        if ids.len() > MAX_PHONEME_TOKENS {
            if !current.is_empty() {
                chunks.push(wrap_padded(&current));
                current.clear();
            }
            for piece in split_token_span(&ids, space_id, MAX_PHONEME_TOKENS) {
                if !piece.is_empty() {
                    chunks.push(wrap_padded(&piece));
                }
            }
            continue;
        }

        let needed = if current.is_empty() {
            ids.len()
        } else {
            ids.len() + 1
        };
        if !current.is_empty() && current.len() + needed > MAX_PHONEME_TOKENS {
            chunks.push(wrap_padded(&current));
            current.clear();
        }
        if !current.is_empty() {
            current.push(space_id);
        }
        current.extend(ids);
    }

    if !current.is_empty() {
        chunks.push(wrap_padded(&current));
    }

    chunks
}

fn wrap_padded(ids: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(ids.len() + 2);
    out.push(0);
    out.extend_from_slice(ids);
    out.push(0);
    out
}

fn split_token_span(ids: &[i64], space_id: i64, max_len: usize) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let remaining = ids.len() - start;
        if remaining <= max_len {
            let slice = trim_space_tokens(&ids[start..], space_id);
            if !slice.is_empty() {
                out.push(slice.to_vec());
            }
            break;
        }
        let window_end = start + max_len;
        let split_at = ids[start..window_end]
            .iter()
            .rposition(|&tok| tok == space_id)
            .filter(|&rel| rel > 0)
            .map_or(window_end, |rel| start + rel);
        let slice = trim_space_tokens(&ids[start..split_at], space_id);
        if !slice.is_empty() {
            out.push(slice.to_vec());
        }
        start = split_at;
        while start < ids.len() && ids[start] == space_id {
            start += 1;
        }
    }
    out
}

fn trim_space_tokens(mut slice: &[i64], space_id: i64) -> &[i64] {
    while let Some((&first, rest)) = slice.split_first() {
        if first == space_id {
            slice = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = slice.split_last() {
        if last == space_id {
            slice = rest;
        } else {
            break;
        }
    }
    slice
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\n' {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            current.clear();
            continue;
        }
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | ';' | '…') {
            while let Some(&next) = chars.peek() {
                if matches!(next, '.' | '!' | '?' | '"' | '”' | ')') {
                    current.push(next);
                    chars.next();
                } else {
                    break;
                }
            }
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            current.clear();
        }
    }

    let trimmed = current.trim();
    if !trimmed.is_empty() {
        sentences.push(trimmed.to_string());
    }
    sentences
}

/// Converts text into IPA using `espeak-ng -q --ipa` when installed on `PATH`,
/// falling back seamlessly to the built-in pure-Rust G2P engine.
pub fn text_to_ipa(text: &str, language: &str) -> String {
    if let Some(ipa) = try_espeak_ng(text, language)
        && !ipa.trim().is_empty()
    {
        return normalize_ipa(&ipa);
    }
    normalize_ipa(&g2p_pure_rust(text, language))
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

fn espeak_voice_for_language(language: &str) -> &'static str {
    let lower = language.trim().to_ascii_lowercase();
    if lower.starts_with("pt") {
        "pt-br"
    } else if lower.starts_with("en-gb") || lower.starts_with("en_gb") {
        "en-gb"
    } else if lower.starts_with("es") {
        "es"
    } else if lower.starts_with("fr") {
        "fr-fr"
    } else if lower.starts_with("it") {
        "it"
    } else if lower.starts_with("hi") {
        "hi"
    } else if lower.starts_with("ja") {
        "ja"
    } else if lower.starts_with("zh") {
        "cmn"
    } else {
        "en-us"
    }
}

fn try_espeak_ng(text: &str, language: &str) -> Option<String> {
    if !espeak_ng_available() || text.trim().is_empty() {
        return None;
    }
    let voice = espeak_voice_for_language(language);
    let mut child = Command::new("espeak-ng")
        .args(["-q", "--ipa", "-v", voice, "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(text.as_bytes()).ok()?;
    }
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    let ipa = String::from_utf8(output.stdout).ok()?;
    let joined = ipa
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    Some(joined)
}

/// Pure-Rust grapheme-to-phoneme (G2P) converter producing Kokoro-compatible IPA strings.
///
/// Supports Brazilian Portuguese (`pt-BR` / `pt`) and American English (`en-US` / `en`).
pub fn g2p_pure_rust(text: &str, language: &str) -> String {
    let is_pt = language.trim().to_ascii_lowercase().starts_with("pt");
    let mut out = String::with_capacity(text.len() * 2);
    let mut chars = text.chars().peekable();

    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            continue;
        }

        if ch.is_ascii_digit() {
            let mut digits = String::new();
            while let Some(&d) = chars.peek() {
                if d.is_ascii_digit() {
                    digits.push(d);
                    chars.next();
                } else {
                    break;
                }
            }
            let spoken = if is_pt {
                number_to_words_pt(&digits)
            } else {
                number_to_words_en(&digits)
            };
            let ipa = if is_pt {
                g2p_sentence_words_pt(&spoken)
            } else {
                g2p_sentence_words_en(&spoken)
            };
            append_spaced(&mut out, &ipa);
            continue;
        }

        if is_word_char(ch) {
            let mut word = String::new();
            while let Some(&w) = chars.peek() {
                if is_word_char(w) {
                    word.push(w);
                    chars.next();
                } else if (w == '\'' || w == '’') && !is_pt {
                    chars.next();
                    if chars.peek().is_some_and(|&n| n.is_alphabetic()) {
                        word.push('\'');
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let ipa = if is_pt {
                g2p_word_pt(&word)
            } else {
                g2p_word_en(&word)
            };
            append_spaced(&mut out, &ipa);
            continue;
        }

        chars.next();
        match ch {
            ';' | ':' | ',' | '.' | '!' | '?' | '¡' | '¿' | '—' | '…' | '"' | '(' | ')' | '“'
            | '”' => {
                if matches!(ch, ';' | ':' | ',' | '.' | '!' | '?' | '…' | ')') && out.ends_with(' ')
                {
                    out.pop();
                }
                out.push(ch);
            }
            '-' | '–' => {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            '%' => {
                let pct = if is_pt {
                    g2p_sentence_words_pt("por cento")
                } else {
                    g2p_sentence_words_en("percent")
                };
                append_spaced(&mut out, &pct);
            }
            _ => {}
        }
    }

    normalize_ipa(&out)
}

fn append_spaced(dst: &mut String, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if !dst.is_empty() && !dst.ends_with(' ') && !dst.ends_with('(') && !dst.ends_with('“') {
        dst.push(' ');
    }
    dst.push_str(piece);
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphabetic()
}

fn g2p_sentence_words_pt(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(g2p_word_pt)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn g2p_sentence_words_en(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(g2p_word_en)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// Brazilian Portuguese (pt-BR) phonological G2P
// ---------------------------------------------------------------------------

fn is_pt_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'á'
            | 'à'
            | 'â'
            | 'ã'
            | 'é'
            | 'ê'
            | 'í'
            | 'ó'
            | 'ô'
            | 'õ'
            | 'ú'
            | 'ü'
    )
}

fn is_pt_front_vowel(ch: char) -> bool {
    matches!(ch, 'e' | 'i' | 'é' | 'ê' | 'í')
}

fn is_pt_accented(ch: char) -> bool {
    matches!(ch, 'á' | 'à' | 'â' | 'é' | 'ê' | 'í' | 'ó' | 'ô' | 'ú')
}

fn is_pt_voiced_consonant(ch: char) -> bool {
    matches!(
        ch,
        'b' | 'd' | 'g' | 'v' | 'm' | 'n' | 'l' | 'r' | 'j' | 'z'
    )
}

fn pt_is_unstressed_function_word(word: &str) -> bool {
    matches!(
        word,
        "o" | "a"
            | "os"
            | "as"
            | "de"
            | "do"
            | "da"
            | "dos"
            | "das"
            | "em"
            | "no"
            | "na"
            | "nos"
            | "nas"
            | "e"
            | "ou"
            | "que"
            | "se"
            | "me"
            | "te"
            | "lhe"
            | "por"
            | "com"
            | "para"
            | "um"
            | "uma"
    )
}

/// Finds the character index of the primary stressed vowel nucleus in a lowercase `pt-BR` word.
fn pt_stressed_vowel_index(chars: &[char]) -> Option<usize> {
    let mut vowel_positions = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if is_pt_vowel(ch) {
            // Skip silent 'u' inside qu/gu before e/i.
            let silent_u = ch == 'u'
                && i > 0
                && matches!(chars[i - 1], 'q' | 'g')
                && chars.get(i + 1).is_some_and(|&n| is_pt_front_vowel(n));
            if !silent_u {
                if is_pt_accented(ch) {
                    return Some(i);
                }
                vowel_positions.push(i);
                // Group falling diphthongs (ai, ei, oi, ui, au, eu, ou, ão, ãe, õe) into one nucleus.
                if let Some(&next) = chars.get(i + 1)
                    && matches!(
                        (ch, next),
                        ('a' | 'e' | 'o' | 'ã' | 'õ', 'i' | 'u' | 'e' | 'o') | ('u', 'i')
                    )
                    && !is_pt_accented(next)
                    && !matches!((ch, next), ('a', 'e' | 'o') | ('e', 'o') | ('o', 'e'))
                {
                    i += 2;
                    continue;
                }
            }
        }
        i += 1;
    }

    if vowel_positions.is_empty() {
        return None;
    }
    if vowel_positions.len() == 1 {
        return Some(vowel_positions[0]);
    }

    // Words with ã/õ in final syllable are stressed there.
    if let Some(&pos) = vowel_positions
        .iter()
        .rev()
        .find(|&&p| matches!(chars[p], 'ã' | 'õ'))
    {
        return Some(pos);
    }

    // Portuguese oxítona endings: r, l, z, i, u, x, im, um, ins, uns.
    let word: String = chars.iter().collect();
    let is_oxitona = word.ends_with(['r', 'l', 'z', 'i', 'u', 'x'])
        || word.ends_with("im")
        || word.ends_with("um")
        || word.ends_with("ins")
        || word.ends_with("uns");

    if is_oxitona {
        vowel_positions.last().copied()
    } else {
        vowel_positions.get(vowel_positions.len() - 2).copied()
    }
}

#[allow(clippy::too_many_lines)]
fn g2p_word_pt(raw_word: &str) -> String {
    let lower = raw_word.to_lowercase();
    if lower.is_empty() {
        return String::new();
    }

    // High-frequency pt-BR exceptions with irregular stress/vowels.
    match lower.as_str() {
        "e" => return "i".into(),
        "é" => return "ˈɛ".into(),
        "o" => return "u".into(),
        "os" => return "us".into(),
        "a" => return "ɐ".into(),
        "as" => return "ɐs".into(),
        "de" => return "ʤi".into(),
        "que" => return "ki".into(),
        "com" => return "ko\u{0303}".into(),
        "em" => return "e\u{0303}j".into(),
        "um" => return "u\u{0303}".into(),
        "uma" => return "ˈu\u{0303}mɐ".into(),
        "não" => return "ˈnɐ\u{0303}w".into(),
        "sim" => return "ˈsi\u{0303}".into(),
        "muito" => return "ˈmu\u{0303}jtu".into(),
        "muita" => return "ˈmu\u{0303}jtɐ".into(),
        "muitos" => return "ˈmu\u{0303}jtus".into(),
        "muitas" => return "ˈmu\u{0303}jtɐs".into(),
        "olá" => return "oˈla".into(),
        "você" => return "voˈse".into(),
        "vocês" => return "voˈses".into(),
        "também" => return "tɐ\u{0303}ˈbe\u{0303}j".into(),
        "bem" => return "ˈbe\u{0303}j".into(),
        "bom" => return "ˈbo\u{0303}".into(),
        "boa" => return "ˈboɐ".into(),
        "dia" => return "ˈʤiɐ".into(),
        "tarde" => return "ˈtaʁʤi".into(),
        "noite" => return "ˈnojʧi".into(),
        "brasil" => return "bɾaˈziw".into(),
        "português" => return "poʁtuˈɡes".into(),
        "próximo" => return "ˈpɾɔsimu".into(),
        "máximo" => return "ˈmasimu".into(),
        "táxi" => return "ˈtaksi".into(),
        _ => {}
    }

    let chars: Vec<char> = lower.chars().collect();
    let len = chars.len();
    let stressed_idx = if pt_is_unstressed_function_word(&lower) {
        None
    } else {
        pt_stressed_vowel_index(&chars)
    };

    let mut out = String::with_capacity(len * 2);
    let mut i = 0;

    while i < len {
        let ch = chars[i];
        let prev = i.checked_sub(1).and_then(|p| chars.get(p)).copied();
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if stressed_idx == Some(i) {
            out.push('ˈ');
        }

        // Digraphs and multi-letter rules.
        match (ch, next) {
            ('l', Some('h')) => {
                out.push('ʎ');
                i += 2;
                continue;
            }
            ('n', Some('h')) => {
                out.push('ɲ');
                i += 2;
                continue;
            }
            ('c', Some('h')) => {
                out.push('ʃ');
                i += 2;
                continue;
            }
            ('r', Some('r')) => {
                out.push('ʁ');
                i += 2;
                continue;
            }
            ('s', Some('s' | 'ç')) => {
                out.push('s');
                i += 2;
                continue;
            }
            ('s' | 'x', Some('c')) if next2.is_some_and(is_pt_front_vowel) => {
                out.push('s');
                i += 2;
                continue;
            }
            ('q', Some('u')) => {
                if next2.is_some_and(is_pt_front_vowel) {
                    out.push('k');
                    i += 2;
                } else {
                    out.push_str("kw");
                    i += 2;
                }
                continue;
            }
            ('q', Some('ü')) => {
                out.push_str("kw");
                i += 2;
                continue;
            }
            ('g', Some('u')) if next2.is_some_and(is_pt_front_vowel) => {
                out.push('ɡ');
                i += 2;
                continue;
            }
            ('g', Some('ü')) => {
                out.push_str("ɡw");
                i += 2;
                continue;
            }
            _ => {}
        }

        // Nasal diphthongs ã + o / ã + e / õ + e.
        match (ch, next) {
            ('ã', Some('o')) => {
                out.push_str("ɐ\u{0303}w");
                i += 2;
                continue;
            }
            ('ã', Some('e')) => {
                out.push_str("ɐ\u{0303}j");
                i += 2;
                continue;
            }
            ('õ', Some('e')) => {
                out.push_str("o\u{0303}j");
                i += 2;
                continue;
            }
            _ => {}
        }

        // Vowel + coda m/n nasalization (before consonant or at word end).
        if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'â' | 'ê' | 'ô')
            && matches!(next, Some('m' | 'n'))
            && next2.is_none_or(|c| !is_pt_vowel(c) && c != 'h')
        {
            let at_word_end = next2.is_none();
            let final_plural = next2 == Some('s') && i + 3 == len;
            match ch {
                'a' | 'â' => {
                    out.push_str("ɐ\u{0303}");
                    if at_word_end && next == Some('m') && stressed_idx != Some(i) {
                        out.push('w');
                    }
                }
                'e' | 'ê' => {
                    out.push_str("e\u{0303}");
                    if at_word_end || final_plural {
                        out.push('j');
                    }
                }
                'i' => out.push_str("i\u{0303}"),
                'o' | 'ô' => out.push_str("o\u{0303}"),
                'u' => out.push_str("u\u{0303}"),
                _ => {}
            }
            i += 2;
            continue;
        }

        // Brazilian Portuguese palatalization of t/d before /i/ (including unstressed final e/es).
        if matches!(ch, 't' | 'd') {
            let followed_by_i_sound = match next {
                Some('i' | 'í') => true,
                Some('e') => {
                    let is_final_e = i + 2 == len;
                    let is_final_es = next2 == Some('s') && i + 3 == len;
                    (is_final_e || is_final_es) && stressed_idx != Some(i + 1)
                }
                _ => false,
            };
            if followed_by_i_sound {
                out.push(if ch == 't' { 'ʧ' } else { 'ʤ' });
            } else {
                out.push(ch);
            }
            i += 1;
            continue;
        }

        // Vowel before 'nh' receives nasalization in pt-BR.
        if is_pt_vowel(ch) && next == Some('n') && next2 == Some('h') {
            let base = match ch {
                'a' | 'á' | 'à' | 'â' | 'ã' => 'ɐ',
                'e' | 'é' | 'ê' => 'e',
                'i' | 'í' => 'i',
                'o' | 'ó' | 'ô' | 'õ' => 'o',
                'u' | 'ú' | 'ü' => 'u',
                _ => ch,
            };
            out.push(base);
            out.push('\u{0303}');
            i += 1;
            continue;
        }

        // Single-character phonological rules.
        match ch {
            'a' => {
                let is_unstressed_final = stressed_idx != Some(i)
                    && (i + 1 == len || (next == Some('s') && i + 2 == len));
                if is_unstressed_final {
                    out.push('ɐ');
                } else {
                    out.push('a');
                }
                if next == Some('i') && stressed_idx != Some(i + 1) {
                    out.push('j');
                    i += 2;
                    continue;
                }
                if next == Some('u') && stressed_idx != Some(i + 1) {
                    out.push('w');
                    i += 2;
                    continue;
                }
            }
            'á' | 'à' => out.push('a'),
            'â' => out.push('ɐ'),
            'ã' => out.push_str("ɐ\u{0303}"),
            'e' => {
                let is_unstressed_final = stressed_idx != Some(i)
                    && (i + 1 == len || (next == Some('s') && i + 2 == len));
                if is_unstressed_final {
                    out.push('i');
                } else {
                    out.push('e');
                    if next == Some('i') && stressed_idx != Some(i + 1) {
                        out.push('j');
                        i += 2;
                        continue;
                    }
                    if next == Some('u') && stressed_idx != Some(i + 1) {
                        out.push('w');
                        i += 2;
                        continue;
                    }
                }
            }
            'é' => out.push('ɛ'),
            'ê' => out.push('e'),
            'i' | 'í' | 'y' => out.push('i'),
            'o' => {
                let is_unstressed_final = stressed_idx != Some(i)
                    && (i + 1 == len || (next == Some('s') && i + 2 == len));
                if is_unstressed_final {
                    out.push('u');
                } else if next == Some('u') && stressed_idx != Some(i + 1) {
                    out.push('o');
                    i += 2;
                    continue;
                } else {
                    out.push('o');
                    if next == Some('i') && stressed_idx != Some(i + 1) {
                        out.push('j');
                        i += 2;
                        continue;
                    }
                }
            }
            'ó' => out.push('ɔ'),
            'ô' => out.push('o'),
            'õ' => out.push_str("o\u{0303}"),
            'u' | 'ú' | 'ü' => {
                out.push('u');
                if next == Some('i') && stressed_idx != Some(i + 1) {
                    out.push('j');
                    i += 2;
                    continue;
                }
            }
            'c' => {
                if next.is_some_and(is_pt_front_vowel) {
                    out.push('s');
                } else {
                    out.push('k');
                }
            }
            'ç' => out.push('s'),
            'g' => {
                if next.is_some_and(is_pt_front_vowel) {
                    out.push('ʒ');
                } else {
                    out.push('ɡ');
                }
            }
            'j' => out.push('ʒ'),
            'l' => {
                // Signature pt-BR coda l-vocalization: Brasil -> bɾaˈziw, alto -> ˈawtu.
                if next.is_none_or(|n| !is_pt_vowel(n)) {
                    out.push('w');
                } else {
                    out.push('l');
                }
            }
            'r' => {
                let strong_r = i == 0
                    || matches!(prev, Some('n' | 'l' | 's'))
                    || next.is_none_or(|n| !is_pt_vowel(n));
                out.push(if strong_r { 'ʁ' } else { 'ɾ' });
            }
            's' => {
                let intervocalic = prev.is_some_and(is_pt_vowel) && next.is_some_and(is_pt_vowel);
                let before_voiced = next.is_some_and(is_pt_voiced_consonant);
                out.push(if intervocalic || before_voiced {
                    'z'
                } else {
                    's'
                });
            }
            'x' => {
                if i == 1 && prev == Some('e') && next.is_some_and(is_pt_vowel) {
                    out.push('z');
                } else if i == 1 && prev == Some('e') && next.is_some_and(|n| !is_pt_vowel(n)) {
                    out.push('s');
                } else if lower.contains("fix")
                    || lower.contains("tax")
                    || lower.contains("box")
                    || lower.contains("flex")
                    || lower.contains("conex")
                {
                    out.push_str("ks");
                } else {
                    out.push('ʃ');
                }
            }
            'z' => {
                if next.is_none() {
                    out.push('s');
                } else {
                    out.push('z');
                }
            }
            'b' | 'f' | 'k' | 'm' | 'n' | 'p' | 'v' | 'w' => out.push(ch),
            // Silent 'h' and any unmapped characters are skipped.
            _ => {}
        }

        i += 1;
    }

    out
}

// ---------------------------------------------------------------------------
// American English (en-US) lexicon + orthographic G2P
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn en_us_lexicon(word: &str) -> Option<&'static str> {
    match word {
        "a" => Some("ə"),
        "about" => Some("əˈbaʊt"),
        "active" => Some("ˈæktɪv"),
        "after" => Some("ˈæftɚ"),
        "all" => Some("ɔːl"),
        "also" => Some("ˈɔːlsoʊ"),
        "am" => Some("æm"),
        "an" => Some("æn"),
        "and" => Some("ænd"),
        "any" => Some("ˈɛni"),
        "are" => Some("ɑɹ"),
        "as" => Some("æz"),
        "at" => Some("æt"),
        "audio" => Some("ˈɔːdioʊ"),
        "back" => Some("bæk"),
        "be" => Some("biː"),
        "because" => Some("bɪˈkɔːz"),
        "been" => Some("bɪn"),
        "brazil" => Some("bɹəˈzɪl"),
        "brazilian" => Some("bɹəˈzɪljən"),
        "but" => Some("bʌt"),
        "by" => Some("baɪ"),
        "call" => Some("kɔːl"),
        "can" => Some("kæn"),
        "can't" => Some("kænt"),
        "channel" => Some("ˈʧænəl"),
        "check" => Some("ʧɛk"),
        "client" => Some("ˈklaɪənt"),
        "come" => Some("kʌm"),
        "could" => Some("kʊd"),
        "data" => Some("ˈdeɪtə"),
        "day" => Some("deɪ"),
        "did" => Some("dɪd"),
        "do" => Some("duː"),
        "don't" => Some("doʊnt"),
        "down" => Some("daʊn"),
        "each" => Some("iːʧ"),
        "engine" => Some("ˈɛnʤɪn"),
        "english" => Some("ˈɪŋɡlɪʃ"),
        "enough" => Some("ɪˈnʌf"),
        "error" => Some("ˈɛɹɚ"),
        "even" => Some("ˈiːvən"),
        "evening" => Some("ˈiːvnɪŋ"),
        "find" => Some("faɪnd"),
        "first" => Some("fɝst"),
        "for" | "four" => Some("fɔɹ"),
        "from" => Some("fɹʌm"),
        "get" => Some("ɡɛt"),
        "give" => Some("ɡɪv"),
        "go" => Some("ɡoʊ"),
        "good" => Some("ɡʊd"),
        "great" => Some("ɡɹeɪt"),
        "had" => Some("hæd"),
        "has" => Some("hæz"),
        "have" => Some("hæv"),
        "he" => Some("hiː"),
        "hello" => Some("həˈloʊ"),
        "her" => Some("hɝ"),
        "here" => Some("hɪɹ"),
        "hi" | "high" => Some("haɪ"),
        "him" => Some("hɪm"),
        "his" => Some("hɪz"),
        "how" => Some("haʊ"),
        "i" => Some("aɪ"),
        "i'm" => Some("aɪm"),
        "if" => Some("ɪf"),
        "in" => Some("ɪn"),
        "into" => Some("ˈɪntuː"),
        "is" => Some("ɪz"),
        "it" => Some("ɪt"),
        "it's" | "its" => Some("ɪts"),
        "just" => Some("ʤʌst"),
        "know" | "no" => Some("noʊ"),
        "kokoro" => Some("koʊˈkoʊɹoʊ"),
        "language" => Some("ˈlæŋɡwɪʤ"),
        "laugh" => Some("læf"),
        "light" => Some("laɪt"),
        "like" => Some("laɪk"),
        "local" => Some("ˈloʊkəl"),
        "long" => Some("lɔːŋ"),
        "look" => Some("lʊk"),
        "made" => Some("meɪd"),
        "make" => Some("meɪk"),
        "many" => Some("ˈmɛni"),
        "may" => Some("meɪ"),
        "me" => Some("miː"),
        "might" => Some("maɪt"),
        "model" => Some("ˈmɑdəl"),
        "more" => Some("mɔɹ"),
        "morning" => Some("ˈmɔɹnɪŋ"),
        "most" => Some("moʊst"),
        "my" => Some("maɪ"),
        "new" => Some("nuː"),
        "night" => Some("naɪt"),
        "not" => Some("nɑt"),
        "now" => Some("naʊ"),
        "of" => Some("ʌv"),
        "offline" => Some("ˈɔːflaɪn"),
        "ok" | "okay" => Some("oʊˈkeɪ"),
        "on" => Some("ɑn"),
        "one" => Some("wʌn"),
        "online" => Some("ˈɑnlaɪn"),
        "only" => Some("ˈoʊnli"),
        "or" => Some("ɔɹ"),
        "other" => Some("ˈʌðɚ"),
        "our" => Some("aʊɚ"),
        "out" => Some("aʊt"),
        "part" => Some("pɑɹt"),
        "people" => Some("ˈpiːpəl"),
        "percent" => Some("pɚˈsɛnt"),
        "please" => Some("pliːz"),
        "portuguese" => Some("ˌpɔɹʧəˈɡiːz"),
        "ready" => Some("ˈɹɛdi"),
        "realtime" => Some("ˈɹiːəltaɪm"),
        "right" | "write" => Some("ɹaɪt"),
        "said" => Some("sɛd"),
        "say" => Some("seɪ"),
        "see" => Some("siː"),
        "server" => Some("ˈsɝvɚ"),
        "she" => Some("ʃiː"),
        "should" => Some("ʃʊd"),
        "signal" => Some("ˈsɪɡnəl"),
        "so" => Some("soʊ"),
        "some" => Some("sʌm"),
        "speech" => Some("spiːʧ"),
        "start" => Some("stɑɹt"),
        "status" => Some("ˈstætəs"),
        "stop" => Some("stɑp"),
        "stream" => Some("stɹiːm"),
        "synthesis" => Some("ˈsɪnθəsɪs"),
        "system" => Some("ˈsɪstəm"),
        "take" => Some("teɪk"),
        "test" => Some("tɛst"),
        "testing" => Some("ˈtɛstɪŋ"),
        "than" => Some("ðæn"),
        "thank" => Some("θæŋk"),
        "thanks" => Some("θæŋks"),
        "that" => Some("ðæt"),
        "the" => Some("ðə"),
        "their" | "there" => Some("ðɛɹ"),
        "them" => Some("ðɛm"),
        "then" => Some("ðɛn"),
        "these" => Some("ðiːz"),
        "they" => Some("ðeɪ"),
        "thing" => Some("θɪŋ"),
        "think" => Some("θɪŋk"),
        "this" => Some("ðɪs"),
        "those" => Some("ðoʊz"),
        "though" => Some("ðoʊ"),
        "thought" => Some("θɔːt"),
        "through" => Some("θɹuː"),
        "time" => Some("taɪm"),
        "to" | "two" => Some("tuː"),
        "transcription" => Some("tɹænˈskɹɪpʃən"),
        "up" => Some("ʌp"),
        "us" => Some("ʌs"),
        "use" => Some("juːz"),
        "very" => Some("ˈvɛɹi"),
        "voice" => Some("vɔɪs"),
        "want" => Some("wɑnt"),
        "was" => Some("wʌz"),
        "water" => Some("ˈwɔːtɚ"),
        "way" => Some("weɪ"),
        "we" => Some("wiː"),
        "welcome" => Some("ˈwɛlkəm"),
        "well" => Some("wɛl"),
        "were" => Some("wɝ"),
        "what" => Some("wʌt"),
        "when" => Some("wɛn"),
        "where" => Some("wɛɹ"),
        "which" => Some("wɪʧ"),
        "who" => Some("huː"),
        "why" => Some("waɪ"),
        "will" => Some("wɪl"),
        "with" => Some("wɪð"),
        "word" => Some("wɝd"),
        "work" => Some("wɝk"),
        "world" => Some("wɝld"),
        "would" => Some("wʊd"),
        "year" => Some("jɪɹ"),
        "yes" => Some("jɛs"),
        "you" => Some("juː"),
        "you're" | "your" => Some("jʊɹ"),
        "zero" => Some("ˈzɪɹoʊ"),
        "three" => Some("θɹiː"),
        "five" => Some("faɪv"),
        "six" => Some("sɪks"),
        "seven" => Some("ˈsɛvən"),
        "eight" => Some("eɪt"),
        "nine" => Some("naɪn"),
        "ten" => Some("tɛn"),
        "eleven" => Some("ɪˈlɛvən"),
        "twelve" => Some("twɛlv"),
        "thirteen" => Some("ˌθɝˈtiːn"),
        "fourteen" => Some("ˌfɔɹˈtiːn"),
        "fifteen" => Some("ˌfɪfˈtiːn"),
        "sixteen" => Some("ˌsɪksˈtiːn"),
        "seventeen" => Some("ˌsɛvənˈtiːn"),
        "eighteen" => Some("ˌeɪˈtiːn"),
        "nineteen" => Some("ˌnaɪnˈtiːn"),
        "twenty" => Some("ˈtwɛnti"),
        "thirty" => Some("ˈθɝti"),
        "forty" => Some("ˈfɔɹti"),
        "fifty" => Some("ˈfɪfti"),
        "sixty" => Some("ˈsɪksti"),
        "seventy" => Some("ˈsɛvənti"),
        "eighty" => Some("ˈeɪti"),
        "ninety" => Some("ˈnaɪnti"),
        "hundred" => Some("ˈhʌndɹəd"),
        "thousand" => Some("ˈθaʊzənd"),
        _ => None,
    }
}

fn is_en_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

#[allow(clippy::too_many_lines)]
fn g2p_word_en(raw_word: &str) -> String {
    let lower = raw_word.to_ascii_lowercase();
    if lower.is_empty() {
        return String::new();
    }
    if let Some(hit) = en_us_lexicon(&lower) {
        return hit.to_string();
    }

    // Handle simple plural/possessive or -ing/-ed stems present in lexicon.
    if let Some(stem) = lower.strip_suffix("'s")
        && let Some(base) = en_us_lexicon(stem)
    {
        return format!("{base}z");
    }
    if let Some(stem) = lower.strip_suffix('s')
        && stem.len() >= 3
        && let Some(base) = en_us_lexicon(stem)
    {
        let suffix = if base.ends_with(['p', 't', 'k', 'f', 'θ']) {
            "s"
        } else if base.ends_with(['s', 'z', 'ʃ', 'ʒ', 'ʧ', 'ʤ']) {
            "ɪz"
        } else {
            "z"
        };
        return format!("{base}{suffix}");
    }

    let chars: Vec<char> = lower.chars().filter(char::is_ascii_alphabetic).collect();
    if chars.is_empty() {
        return String::new();
    }

    // Detect silent final 'e' ("magic e") for words like "make", "note", "line".
    let has_magic_e = chars.len() >= 3
        && chars[chars.len() - 1] == 'e'
        && !is_en_vowel(chars[chars.len() - 2])
        && chars[chars.len() - 2] != 'l'
        && chars[..chars.len() - 2].iter().any(|&c| is_en_vowel(c));
    let effective_len = if has_magic_e {
        chars.len() - 1
    } else {
        chars.len()
    };

    let mut out = String::with_capacity(chars.len() * 2);
    if chars.len() >= 3 {
        out.push('ˈ');
    }

    let mut i = 0;
    while i < effective_len {
        let rest: String = chars[i..effective_len].iter().collect();

        // Common multi-letter English suffixes and clusters.
        if rest == "tion" {
            out.push_str("ʃən");
            break;
        }
        if rest == "sion" {
            out.push_str("ʒən");
            break;
        }
        if rest == "ment" && i > 0 {
            out.push_str("mənt");
            break;
        }
        if rest == "ness" && i > 0 {
            out.push_str("nəs");
            break;
        }
        if rest == "able" || rest == "ible" {
            out.push_str("əbəl");
            break;
        }
        if rest == "ing" && i >= 2 {
            out.push_str("ɪŋ");
            break;
        }
        if rest == "ous" && i >= 2 {
            out.push_str("əs");
            break;
        }
        if rest == "igh" || rest.starts_with("igh") {
            out.push_str("aɪ");
            i += 3;
            continue;
        }
        if rest.starts_with("tch") {
            out.push('ʧ');
            i += 3;
            continue;
        }
        if rest.starts_with("dge") {
            out.push('ʤ');
            i += 3;
            continue;
        }
        if rest == "le" && i >= 2 && !is_en_vowel(chars[i - 1]) {
            out.push_str("əl");
            break;
        }

        let ch = chars[i];
        let next = chars.get(i + 1).copied();

        // Silent onset pairs.
        if i == 0 && ch == 'k' && next == Some('n') {
            out.push('n');
            i += 2;
            continue;
        }
        if i == 0 && ch == 'w' && next == Some('r') {
            out.push('ɹ');
            i += 2;
            continue;
        }

        // Digraphs.
        match (ch, next) {
            ('c', Some('h')) => {
                out.push('ʧ');
                i += 2;
                continue;
            }
            ('s', Some('h')) => {
                out.push('ʃ');
                i += 2;
                continue;
            }
            ('t', Some('h')) => {
                out.push('θ');
                i += 2;
                continue;
            }
            ('p', Some('h')) => {
                out.push('f');
                i += 2;
                continue;
            }
            ('w', Some('h')) => {
                out.push('w');
                i += 2;
                continue;
            }
            ('c', Some('k')) => {
                out.push('k');
                i += 2;
                continue;
            }
            ('n', Some('g')) => {
                out.push('ŋ');
                i += 2;
                continue;
            }
            ('q', Some('u')) => {
                out.push_str("kw");
                i += 2;
                continue;
            }
            ('g', Some('h')) => {
                if i == 0 {
                    out.push('ɡ');
                }
                i += 2;
                continue;
            }
            // Vowel digraphs & r-colored vowels.
            ('e', Some('e' | 'a')) | ('i', Some('e')) => {
                out.push_str("iː");
                i += 2;
                continue;
            }
            ('o', Some('o')) => {
                out.push_str("uː");
                i += 2;
                continue;
            }
            ('a', Some('i' | 'y')) => {
                out.push_str("eɪ");
                i += 2;
                continue;
            }
            ('o', Some('i' | 'y')) => {
                out.push_str("ɔɪ");
                i += 2;
                continue;
            }
            ('o', Some('u' | 'w')) => {
                out.push_str("aʊ");
                i += 2;
                continue;
            }
            ('a', Some('u' | 'w')) => {
                out.push_str("ɔː");
                i += 2;
                continue;
            }
            ('o', Some('a')) => {
                out.push_str("oʊ");
                i += 2;
                continue;
            }
            ('e', Some('u' | 'w')) => {
                out.push_str("juː");
                i += 2;
                continue;
            }
            ('a', Some('r')) => {
                out.push_str("ɑɹ");
                i += 2;
                continue;
            }
            ('e' | 'i' | 'u', Some('r')) => {
                out.push(if i + 2 == effective_len { 'ɚ' } else { 'ɝ' });
                i += 2;
                continue;
            }
            ('o', Some('r')) => {
                out.push_str("ɔɹ");
                i += 2;
                continue;
            }
            _ => {}
        }

        // Collapse double identical consonants (e.g., "butter", "running").
        if next == Some(ch) && !is_en_vowel(ch) {
            i += 1;
            continue;
        }

        // Magic-e vowel lengthening when vowel immediately precedes the final consonant.
        let is_magic_e_vowel = has_magic_e && i + 2 == effective_len;

        match ch {
            'a' => out.push_str(if is_magic_e_vowel { "eɪ" } else { "æ" }),
            'e' => out.push_str(if is_magic_e_vowel { "iː" } else { "ɛ" }),
            'i' => out.push_str(if is_magic_e_vowel { "aɪ" } else { "ɪ" }),
            'o' => out.push_str(if is_magic_e_vowel { "oʊ" } else { "ɑ" }),
            'u' => out.push_str(if is_magic_e_vowel { "juː" } else { "ʌ" }),
            'y' => {
                if i == 0 {
                    out.push('j');
                } else if i + 1 == effective_len {
                    out.push('i');
                } else {
                    out.push('ɪ');
                }
            }
            'c' => {
                if matches!(next, Some('e' | 'i' | 'y')) {
                    out.push('s');
                } else {
                    out.push('k');
                }
            }
            'g' => {
                if matches!(next, Some('e' | 'i' | 'y')) {
                    out.push('ʤ');
                } else {
                    out.push('ɡ');
                }
            }
            'j' => out.push('ʤ'),
            'r' => out.push('ɹ'),
            'x' => out.push_str("ks"),
            'q' => out.push('k'),
            'b' | 'd' | 'f' | 'h' | 'k' | 'l' | 'm' | 'n' | 'p' | 's' | 't' | 'v' | 'w' | 'z' => {
                out.push(ch);
            }
            _ => {}
        }

        i += 1;
    }

    out
}

// ---------------------------------------------------------------------------
// Number verbalization helpers (pt-BR and en-US)
// ---------------------------------------------------------------------------

fn number_to_words_pt(digits: &str) -> String {
    if digits.len() <= 4
        && let Ok(n) = digits.parse::<u32>()
    {
        return u32_to_words_pt(n);
    }
    digits
        .chars()
        .filter_map(|c| c.to_digit(10))
        .map(u32_to_words_pt)
        .collect::<Vec<_>>()
        .join(" ")
}

fn u32_to_words_pt(n: u32) -> String {
    const UNITS: [&str; 20] = [
        "zero",
        "um",
        "dois",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
        "dez",
        "onze",
        "doze",
        "treze",
        "catorze",
        "quinze",
        "dezesseis",
        "dezessete",
        "dezoito",
        "dezenove",
    ];
    const TENS: [&str; 10] = [
        "",
        "dez",
        "vinte",
        "trinta",
        "quarenta",
        "cinquenta",
        "sessenta",
        "setenta",
        "oitenta",
        "noventa",
    ];
    const HUNDREDS: [&str; 10] = [
        "",
        "cento",
        "duzentos",
        "trezentos",
        "quatrocentos",
        "quinhentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    ];

    if n < 20 {
        return UNITS[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let u = n % 10;
        return if u == 0 {
            TENS[t].to_string()
        } else {
            format!("{} e {}", TENS[t], UNITS[u as usize])
        };
    }
    if n == 100 {
        return "cem".to_string();
    }
    if n < 1000 {
        let h = (n / 100) as usize;
        let rem = n % 100;
        return if rem == 0 {
            HUNDREDS[h].to_string()
        } else {
            format!("{} e {}", HUNDREDS[h], u32_to_words_pt(rem))
        };
    }
    let th = n / 1000;
    let rem = n % 1000;
    let prefix = if th == 1 {
        "mil".to_string()
    } else {
        format!("{} mil", u32_to_words_pt(th))
    };
    if rem == 0 {
        prefix
    } else if rem < 100 || rem.is_multiple_of(100) {
        format!("{prefix} e {}", u32_to_words_pt(rem))
    } else {
        format!("{prefix} {}", u32_to_words_pt(rem))
    }
}

fn number_to_words_en(digits: &str) -> String {
    if digits.len() <= 4
        && let Ok(n) = digits.parse::<u32>()
    {
        return u32_to_words_en(n);
    }
    digits
        .chars()
        .filter_map(|c| c.to_digit(10))
        .map(u32_to_words_en)
        .collect::<Vec<_>>()
        .join(" ")
}

fn u32_to_words_en(n: u32) -> String {
    const UNITS: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    if n < 20 {
        return UNITS[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let u = n % 10;
        return if u == 0 {
            TENS[t].to_string()
        } else {
            format!("{} {}", TENS[t], UNITS[u as usize])
        };
    }
    if n < 1000 {
        let h = n / 100;
        let rem = n % 100;
        return if rem == 0 {
            format!("{} hundred", UNITS[h as usize])
        } else {
            format!("{} hundred {}", UNITS[h as usize], u32_to_words_en(rem))
        };
    }
    let th = n / 1000;
    let rem = n % 1000;
    if rem == 0 {
        format!("{} thousand", u32_to_words_en(th))
    } else {
        format!("{} thousand {}", u32_to_words_en(th), u32_to_words_en(rem))
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use std::io::{Cursor, Write};

    use zip::CompressionMethod;
    use zip::write::SimpleFileOptions;

    use super::STYLE_DIM;

    /// Builds a valid `NumPy` `.npy` v1.0 or v2.0 `float32` payload for testing.
    pub(crate) fn build_npy_f32(shape: &[usize], values: &[f32], v2: bool) -> Vec<u8> {
        let shape_str = match shape {
            [a] => format!("({a},)"),
            dims => {
                let joined = dims
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("({joined})")
            }
        };
        let mut header =
            format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
        let prefix_len = if v2 { 12 } else { 10 };
        while !(prefix_len + header.len() + 1).is_multiple_of(64) {
            header.push(' ');
        }
        header.push('\n');

        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY");
        if v2 {
            out.push(2);
            out.push(0);
            out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        } else {
            out.push(1);
            out.push(0);
            out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        }
        out.extend_from_slice(header.as_bytes());
        for &val in values {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Builds a synthetic Kokoro `.npz` archive in memory from `(voice_name, shape, values)`.
    pub(crate) fn build_npz(entries: &[(&str, &[usize], Vec<f32>, bool)]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        for (name, shape, values, v2) in entries {
            let npy = build_npy_f32(shape, values, *v2);
            writer
                .start_file(format!("{name}.npy"), options)
                .expect("start zip entry");
            writer.write_all(&npy).expect("write npy payload");
        }
        writer.finish().expect("finish zip").into_inner()
    }

    /// Creates a deterministic `[rows, STYLE_DIM]` style table where row `r` has constant value
    /// `base + r as f32` in slot `0` and `0.5` elsewhere.
    pub(crate) fn synthetic_voice_rows(rows: usize, base: f32) -> Vec<f32> {
        let mut data = vec![0.0_f32; rows * STYLE_DIM];
        for r in 0..rows {
            let row = &mut data[r * STYLE_DIM..(r + 1) * STYLE_DIM];
            row[0] = base + r as f32;
            row[1] = 1.0;
        }
        data
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{build_npy_f32, build_npz, synthetic_voice_rows};
    use super::*;

    #[test]
    fn vocab_covers_exact_kokoro_v1_checkpoints() {
        assert_eq!(char_to_token_id(';'), Some(1));
        assert_eq!(char_to_token_id(' '), Some(16));
        assert_eq!(char_to_token_id('\u{0303}'), Some(17));
        assert_eq!(char_to_token_id('A'), Some(24));
        assert_eq!(char_to_token_id('a'), Some(43));
        assert_eq!(char_to_token_id('h'), Some(50));
        assert_eq!(char_to_token_id('i'), Some(51));
        assert_eq!(char_to_token_id('z'), Some(68));
        assert_eq!(char_to_token_id('ɑ'), Some(69));
        assert_eq!(char_to_token_id('ɡ'), Some(92));
        assert_eq!(char_to_token_id('g'), Some(92));
        assert_eq!(char_to_token_id('ʊ'), Some(135));
        assert_eq!(char_to_token_id('ʌ'), Some(138));
        assert_eq!(char_to_token_id('ʎ'), Some(143));
        assert_eq!(char_to_token_id('ˈ'), Some(156));
        assert_eq!(char_to_token_id('ʰ'), Some(162));
        assert_eq!(char_to_token_id('↘'), Some(173));
        assert_eq!(char_to_token_id('ᵻ'), Some(177));
    }

    #[test]
    fn parses_synthetic_npz_with_v1_and_v2_npy_headers() {
        let alex = synthetic_voice_rows(4, 10.0);
        let heart = synthetic_voice_rows(3, 20.0);
        let bytes = build_npz(&[
            ("pm_alex", &[4, 1, STYLE_DIM], alex, false),
            ("af_heart", &[3, STYLE_DIM], heart, true),
        ]);

        let bank = VoiceBank::from_bytes(&bytes).expect("parse synthetic npz");
        assert_eq!(bank.len(), 2);
        assert_eq!(bank.voice_names(), vec!["af_heart", "pm_alex"]);

        // token_count = 4 => style_idx = 2.
        let s_alex = bank.style_vector("pm_alex", 4).expect("alex row 2");
        assert_eq!(s_alex.len(), STYLE_DIM);
        assert!((s_alex[0] - 12.0).abs() < 1e-6);

        // token_count = 100 => clamped to max_rows - 1 = 2 for af_heart.
        let s_heart = bank.style_vector("af_heart", 100).expect("heart clamped");
        assert!((s_heart[0] - 22.0).abs() < 1e-6);

        let voices = bank.list_base_voices();
        assert_eq!(voices[0].id, "af_heart");
        assert_eq!(voices[0].language, "en-US");
        assert_eq!(voices[1].id, "pm_alex");
        assert_eq!(voices[1].language, "pt-BR");
    }

    #[test]
    fn rejects_invalid_npy_shape_and_dtype() {
        let bad_shape = build_npy_f32(&[2, 128], &vec![0.0_f32; 256], false);
        assert!(parse_npy_f32(&bad_shape).is_err());

        let bad_magic = b"NOTNUMPY00000000";
        assert!(parse_npy_f32(bad_magic).is_err());
    }

    #[test]
    fn pt_br_pure_rust_g2p_applies_brazilian_phonology() {
        // Palatalization (dia -> ʤiɐ, noite -> nojʧi), final l-vocalization (Brasil -> bɾaˈziw),
        // digraphs (filho -> ʎ, manhã -> ɲ + nasal, carro -> ʁ, chave -> ʃ).
        let ipa = g2p_pure_rust("Bom dia Brasil! Filho, manhã, carro e chave.", "pt-BR");
        assert!(ipa.contains('ʤ'), "expected palatalized d in '{ipa}'");
        assert!(ipa.contains('w'), "expected vocalized final l in '{ipa}'");
        assert!(ipa.contains('ʎ'), "expected lh -> ʎ in '{ipa}'");
        assert!(ipa.contains('ɲ'), "expected nh -> ɲ in '{ipa}'");
        assert!(ipa.contains('ʁ'), "expected rr -> ʁ in '{ipa}'");
        assert!(ipa.contains('ʃ'), "expected ch -> ʃ in '{ipa}'");
        assert!(ipa.contains('\u{0303}'), "expected nasal tilde in '{ipa}'");

        let tokens = tokenize_text("Olá Brasil, tudo bem? 2026!", "pt-BR");
        assert_eq!(tokens.first(), Some(&0));
        assert_eq!(tokens.last(), Some(&0));
        assert!(tokens.len() > 10);
        assert!(
            tokens
                .iter()
                .all(|&t| (0..KOKORO_VOCAB_SIZE as i64).contains(&t))
        );
    }

    #[test]
    fn en_us_pure_rust_g2p_and_chunking_clamp_to_510_phonemes() {
        let ipa = g2p_pure_rust("Hello world! Voice synthesis is ready in 2026.", "en-US");
        assert!(ipa.contains("həˈloʊ"), "expected hello IPA in '{ipa}'");
        assert!(ipa.contains("wɝld"), "expected world IPA in '{ipa}'");
        assert!(ipa.contains('θ'), "expected synthesis /θ/ in '{ipa}'");

        let long_text = "Hello world, testing long Kokoro synthesis chunking. ".repeat(40);
        let single = tokenize_text(&long_text, "en-US");
        assert_eq!(single.first(), Some(&0));
        assert_eq!(single.last(), Some(&0));
        assert!(single.len() <= MAX_PHONEME_TOKENS + 2);

        let chunks = tokenize_chunks(&long_text, "en-US");
        assert!(
            chunks.len() >= 2,
            "expected multiple chunks, got {}",
            chunks.len()
        );
        for chunk in &chunks {
            assert_eq!(chunk.first(), Some(&0));
            assert_eq!(chunk.last(), Some(&0));
            assert!(chunk.len() >= 3);
            assert!(chunk.len() <= MAX_PHONEME_TOKENS + 2);
        }
    }

    #[test]
    fn infers_languages_from_kokoro_voice_prefixes() {
        assert_eq!(infer_language_from_voice_id("pm_alex"), "pt-BR");
        assert_eq!(infer_language_from_voice_id("pf_dora"), "pt-BR");
        assert_eq!(infer_language_from_voice_id("af_heart"), "en-US");
        assert_eq!(infer_language_from_voice_id("bf_emma"), "en-GB");
        assert_eq!(infer_language_from_voice_id("ef_dora"), "es");
        assert_eq!(infer_language_from_voice_id("ff_siwis"), "fr");
        assert_eq!(infer_language_from_voice_id("hf_alpha"), "hi");
        assert_eq!(infer_language_from_voice_id("if_sara"), "it");
        assert_eq!(infer_language_from_voice_id("jf_alpha"), "ja");
        assert_eq!(infer_language_from_voice_id("zf_xiaobei"), "zh");
    }
}
