mod en_us;
mod pt_br;
mod voice_bank;

use std::time::Duration;

use crate::adapters::driven::tts_common::try_espeak_ng;
use crate::domain::audio::split_sentences_clean;

#[cfg(test)]
pub(crate) use voice_bank::test_helpers;
pub use voice_bank::{
    MAX_VOICE_BANK_ENTRIES, MAX_VOICE_ENTRY_BYTES, MAX_VOICE_NPY_ELEMENTS, STYLE_DIM, VoiceBank,
    base_voices_from_names, infer_language_from_voice_id, list_voice_names_from_npz, parse_npy_f32,
};

/// Maximum number of phoneme tokens per Kokoro-82M v1.0 inference pass
/// (excluding the leading and trailing `0` pad tokens, yielding at most 512 total tokens).
pub const MAX_PHONEME_TOKENS: usize = 510;

/// Total size of the Kokoro-82M v1.0 token vocabulary (`0..=177`).
pub const KOKORO_VOCAB_SIZE: usize = 178;

const ESPEAK_TIMEOUT: Duration = Duration::from_secs(5);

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

fn match_ipa_multi(rest: &str) -> Option<(char, &str)> {
    match rest.as_bytes().first().copied()? {
        b't' => rest
            .strip_prefix("t\u{0361}ʃ")
            .or_else(|| rest.strip_prefix("tʃ"))
            .map(|a| ('ʧ', a))
            .or_else(|| rest.strip_prefix("t\u{0361}s").map(|a| ('ʦ', a)))
            .or_else(|| rest.strip_prefix("t\u{0361}ɕ").map(|a| ('ʨ', a))),
        b'd' => rest
            .strip_prefix("d\u{0361}ʒ")
            .or_else(|| rest.strip_prefix("dʒ"))
            .map(|a| ('ʤ', a))
            .or_else(|| rest.strip_prefix("d\u{0361}z").map(|a| ('ʣ', a)))
            .or_else(|| rest.strip_prefix("d\u{0361}ʑ").map(|a| ('ʥ', a))),
        b'.' => rest.strip_prefix("...").map(|a| ('…', a)),
        b'-' => rest.strip_prefix("--").map(|a| ('—', a)),
        _ => None,
    }
}

/// Normalizes an IPA string (from `espeak-ng` or pure-Rust G2P) into Kokoro v1.0 symbol form
/// in a single pass.
pub fn normalize_ipa(ipa: &str) -> String {
    let mut out = String::with_capacity(ipa.len());
    let mut last_was_space = false;
    let mut rest = ipa;

    while !rest.is_empty() {
        if let Some((sym, after)) = match_ipa_multi(rest) {
            out.push(sym);
            last_was_space = false;
            rest = after;
            continue;
        }

        let mut chars = rest.chars();
        let Some(ch) = chars.next() else {
            break;
        };
        rest = chars.as_str();

        match ch {
            '\u{0361}' | '\u{035C}' => {}
            'ã' | 'ẽ' | 'ĩ' | 'õ' | 'ũ' => {
                let base = match ch {
                    'ã' => 'ɐ',
                    'ẽ' => 'e',
                    'ĩ' => 'i',
                    'õ' => 'o',
                    _ => 'u',
                };
                out.push(base);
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

fn normalized_ipa_to_token_ids(normalized_ipa: &str) -> Vec<i64> {
    normalized_ipa
        .chars()
        .filter_map(char_to_token_id)
        .collect()
}

/// Maps an IPA string into raw Kokoro v1.0 token IDs (without leading/trailing `0` pad tokens).
pub fn ipa_to_token_ids(ipa: &str) -> Vec<i64> {
    let normalized = normalize_ipa(ipa);
    normalized_ipa_to_token_ids(&normalized)
}

/// Converts text into a single Kokoro v1.0 padded token sequence `[0, ...ids..., 0]`,
/// clamping the inner phoneme span to at most [`MAX_PHONEME_TOKENS`] (510).
#[cfg(test)]
pub fn tokenize_text(text: &str, language: &str) -> Vec<i64> {
    let ipa = text_to_ipa(text, language);
    let mut ids = normalized_ipa_to_token_ids(&ipa);
    if ids.len() > MAX_PHONEME_TOKENS {
        ids.truncate(MAX_PHONEME_TOKENS);
    }
    wrap_padded(&ids)
}

/// Converts arbitrary-length text into one or more Kokoro v1.0 padded token chunks
/// `[0, ...ids..., 0]`, where every chunk contains `1..=510` phoneme tokens.
pub fn tokenize_chunks(text: &str, language: &str) -> Vec<Vec<i64>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let sentences = split_sentences_clean(trimmed);
    let space_id = char_to_token_id(' ').unwrap_or(16);
    let mut chunks: Vec<Vec<i64>> = Vec::new();
    let mut current: Vec<i64> = Vec::new();

    for sentence in sentences {
        let ipa = text_to_ipa(&sentence, language);
        let ids = normalized_ipa_to_token_ids(&ipa);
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

/// Converts text into normalized Kokoro IPA using `espeak-ng -q --ipa` when installed on `PATH`,
/// falling back seamlessly to the built-in pure-Rust G2P engine.
pub fn text_to_ipa(text: &str, language: &str) -> String {
    let espeak_voice = espeak_voice_for_language(language);
    if let Some(ipa) = try_espeak_ng(espeak_voice, text, ESPEAK_TIMEOUT)
        && !ipa.trim().is_empty()
    {
        return normalize_ipa(&ipa);
    }
    normalize_ipa(&g2p_pure_rust_raw(text, language))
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

/// Pure-Rust grapheme-to-phoneme (G2P) converter producing normalized Kokoro-compatible IPA strings.
///
/// Supports Brazilian Portuguese (`pt-BR` / `pt`) and American English (`en-US` / `en`).
pub fn g2p_pure_rust(text: &str, language: &str) -> String {
    normalize_ipa(&g2p_pure_rust_raw(text, language))
}

fn g2p_pure_rust_raw(text: &str, language: &str) -> String {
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
                pt_br::number_to_words_pt(&digits)
            } else {
                en_us::number_to_words_en(&digits)
            };
            let ipa = if is_pt {
                pt_br::g2p_sentence_words_pt(&spoken)
            } else {
                en_us::g2p_sentence_words_en(&spoken)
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
                pt_br::g2p_word_pt(&word)
            } else {
                en_us::g2p_word_en(&word)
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
                    pt_br::g2p_sentence_words_pt("por cento")
                } else {
                    en_us::g2p_sentence_words_en("percent")
                };
                append_spaced(&mut out, &pct);
            }
            _ => {}
        }
    }

    out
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

#[cfg(test)]
mod tests {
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
    fn normalize_ipa_transforms_affricates_nasals_and_punctuation_in_one_pass() {
        assert_eq!(
            normalize_ipa(
                "  t\u{0361}ʃ  d\u{0361}ʒ tʃ dʒ t\u{0361}s d\u{0361}z t\u{0361}ɕ d\u{0361}ʑ ... -- – «gã»  "
            ),
            "ʧ ʤ ʧ ʤ ʦ ʣ ʨ ʥ … — — “ɡɐ\u{0303}”"
        );
    }

    #[test]
    fn pt_br_pure_rust_g2p_applies_brazilian_phonology() {
        // Palatalization (dia -> ʤiɐ, noite -> nojʧi), final l-vocalization (Brasil -> bɾaˈziw),
        // digraphs (filho -> ʎ, manhã -> ɲ + nasal, carro -> ʁ, chave -> ʃ),
        // and syllable-onset stress placement (casa -> ˈkazɐ, filho -> ˈfiʎu).
        let ipa = g2p_pure_rust(
            "Bom dia Brasil! Casa, filho, manhã, carro e chave.",
            "pt-BR",
        );
        assert!(ipa.contains("ˈkazɐ"), "expected onset stress in '{ipa}'");
        assert!(ipa.contains("ˈfiʎu"), "expected onset stress in '{ipa}'");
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
        let ipa = g2p_pure_rust(
            "Hello world! Voice synthesis on bridge, judge, edge in 2026.",
            "en-US",
        );
        assert!(ipa.contains("həˈloʊ"), "expected hello IPA in '{ipa}'");
        assert!(ipa.contains("wɝld"), "expected world IPA in '{ipa}'");
        assert!(ipa.contains('θ'), "expected synthesis /θ/ in '{ipa}'");
        assert!(ipa.contains("ˈbɹɪʤ"), "expected bridge /ʤ/ in '{ipa}'");
        assert!(ipa.contains("ˈʤʌʤ"), "expected judge /ʤ/ in '{ipa}'");
        assert!(ipa.contains("ˈɛʤ"), "expected edge /ʤ/ in '{ipa}'");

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
}
