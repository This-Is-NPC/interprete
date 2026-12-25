// Brazilian Portuguese (pt-BR) phonological G2P and number verbalization.

pub(super) fn g2p_sentence_words_pt(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(g2p_word_pt)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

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

/// Finds the character index where the stressed syllable's onset begins so IPA primary stress `ˈ`
/// precedes the syllable onset consonants rather than splitting onset and nucleus.
fn pt_stress_onset_index(chars: &[char], stressed_idx: usize) -> usize {
    // Handle `qu`/`gu`/`qü`/`gü` onset immediately preceding the stressed vowel:
    // the loop consumes `q`/`g` together with `u`/`ü`, so stress belongs before `q`/`g`.
    if stressed_idx >= 2
        && matches!(chars[stressed_idx - 1], 'u' | 'ü')
        && matches!(chars[stressed_idx - 2], 'q' | 'g')
    {
        let qg_idx = stressed_idx - 2;
        if chars[..qg_idx].iter().all(|&c| !is_pt_vowel(c)) {
            return 0;
        }
        return qg_idx;
    }

    let mut c_start = stressed_idx;
    while c_start > 0 && !is_pt_vowel(chars[c_start - 1]) {
        c_start -= 1;
    }

    // Word-initial consonant cluster (or stressed vowel at index 0) belongs to the onset.
    if c_start == 0 {
        return 0;
    }

    let cluster_len = stressed_idx - c_start;
    if cluster_len == 0 {
        return stressed_idx;
    }
    if cluster_len == 1 {
        return c_start;
    }

    // Medial cluster of 2+ consonants: keep inseparable digraphs and Portuguese muta-cum-liquida
    // complex onsets together; otherwise only the final consonant starts the stressed syllable.
    let c1 = chars[stressed_idx - 2];
    let c2 = chars[stressed_idx - 1];
    let next_is_front = is_pt_front_vowel(chars[stressed_idx]);
    let is_two_char_onset = matches!(
        (c1, c2),
        ('l' | 'n' | 'c', 'h')
            | ('r' | 'p' | 'b' | 't' | 'd' | 'c' | 'g' | 'f' | 'v', 'r')
            | ('s', 's' | 'ç')
            | ('p' | 'b' | 'c' | 'g' | 'f', 'l')
    ) || (matches!((c1, c2), ('s' | 'x', 'c')) && next_is_front);

    if is_two_char_onset {
        stressed_idx - 2
    } else {
        stressed_idx - 1
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn g2p_word_pt(raw_word: &str) -> String {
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
    let stress_onset_idx = stressed_idx.map(|idx| pt_stress_onset_index(&chars, idx));

    let mut out = String::with_capacity(len * 2);
    let mut i = 0;

    while i < len {
        let ch = chars[i];
        let prev = i.checked_sub(1).and_then(|p| chars.get(p)).copied();
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if stress_onset_idx == Some(i) {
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

pub(super) fn number_to_words_pt(digits: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_primary_stress_before_syllable_onset() {
        assert_eq!(g2p_word_pt("casa"), "ˈkazɐ");
        assert_eq!(g2p_word_pt("filho"), "ˈfiʎu");
        assert_eq!(g2p_word_pt("porta"), "ˈpoʁtɐ");
        assert_eq!(g2p_word_pt("prato"), "ˈpɾatu");
        assert_eq!(g2p_word_pt("chave"), "ˈʃavi");
        assert_eq!(g2p_word_pt("carro"), "ˈkaʁu");
        assert_eq!(g2p_word_pt("manhã"), "mɐ\u{0303}ˈɲɐ\u{0303}");
        assert_eq!(g2p_word_pt("estrela"), "esˈtɾelɐ");
        assert_eq!(g2p_word_pt("esquina"), "esˈkinɐ");
        assert_eq!(g2p_word_pt("computador"), "ko\u{0303}putaˈdoʁ");
        assert_eq!(g2p_word_pt("saída"), "saˈidɐ");
    }
}
