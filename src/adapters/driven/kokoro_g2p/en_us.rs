// American English (en-US) lexicon, orthographic G2P, and number verbalization.

pub(super) fn g2p_sentence_words_en(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(g2p_word_en)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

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

const fn is_en_vowel(ch: u8) -> bool {
    matches!(ch, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

#[allow(clippy::too_many_lines)]
pub(super) fn g2p_word_en(raw_word: &str) -> String {
    let lower = raw_word.to_ascii_lowercase();
    if lower.is_empty() {
        return String::new();
    }
    if let Some(hit) = en_us_lexicon(&lower) {
        return hit.to_string();
    }

    // Handle simple plural/possessive stems present in lexicon.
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

    let word: String = lower.chars().filter(char::is_ascii_alphabetic).collect();
    if word.is_empty() {
        return String::new();
    }
    let bytes = word.as_bytes();

    // Detect silent final 'e' ("magic e") for words like "make", "note", "line",
    // while excluding word-final "-dge" ("bridge", "judge", "edge") so the "dge" cluster matches.
    let has_magic_e = bytes.len() >= 3
        && bytes[bytes.len() - 1] == b'e'
        && !is_en_vowel(bytes[bytes.len() - 2])
        && bytes[bytes.len() - 2] != b'l'
        && !word.ends_with("dge")
        && bytes[..bytes.len() - 2].iter().any(|&c| is_en_vowel(c));
    let effective_len = if has_magic_e {
        bytes.len() - 1
    } else {
        bytes.len()
    };

    let mut out = String::with_capacity(bytes.len() * 2);
    if bytes.len() >= 3 {
        out.push('ˈ');
    }

    let mut i = 0;
    while i < effective_len {
        let rest = &word[i..effective_len];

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
        if rest.starts_with("igh") {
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
        if rest == "le" && i >= 2 && !is_en_vowel(bytes[i - 1]) {
            out.push_str("əl");
            break;
        }

        let ch = bytes[i];
        let next = bytes.get(i + 1).copied();

        // Silent onset pairs.
        if i == 0 && ch == b'k' && next == Some(b'n') {
            out.push('n');
            i += 2;
            continue;
        }
        if i == 0 && ch == b'w' && next == Some(b'r') {
            out.push('ɹ');
            i += 2;
            continue;
        }

        // Digraphs.
        match (ch, next) {
            (b'c', Some(b'h')) => {
                out.push('ʧ');
                i += 2;
                continue;
            }
            (b's', Some(b'h')) => {
                out.push('ʃ');
                i += 2;
                continue;
            }
            (b't', Some(b'h')) => {
                out.push('θ');
                i += 2;
                continue;
            }
            (b'p', Some(b'h')) => {
                out.push('f');
                i += 2;
                continue;
            }
            (b'w', Some(b'h')) => {
                out.push('w');
                i += 2;
                continue;
            }
            (b'c', Some(b'k')) => {
                out.push('k');
                i += 2;
                continue;
            }
            (b'n', Some(b'g')) => {
                out.push('ŋ');
                i += 2;
                continue;
            }
            (b'q', Some(b'u')) => {
                out.push_str("kw");
                i += 2;
                continue;
            }
            (b'g', Some(b'h')) => {
                if i == 0 {
                    out.push('ɡ');
                }
                i += 2;
                continue;
            }
            // Vowel digraphs & r-colored vowels.
            (b'e', Some(b'e' | b'a')) | (b'i', Some(b'e')) => {
                out.push_str("iː");
                i += 2;
                continue;
            }
            (b'o', Some(b'o')) => {
                out.push_str("uː");
                i += 2;
                continue;
            }
            (b'a', Some(b'i' | b'y')) => {
                out.push_str("eɪ");
                i += 2;
                continue;
            }
            (b'o', Some(b'i' | b'y')) => {
                out.push_str("ɔɪ");
                i += 2;
                continue;
            }
            (b'o', Some(b'u' | b'w')) => {
                out.push_str("aʊ");
                i += 2;
                continue;
            }
            (b'a', Some(b'u' | b'w')) => {
                out.push_str("ɔː");
                i += 2;
                continue;
            }
            (b'o', Some(b'a')) => {
                out.push_str("oʊ");
                i += 2;
                continue;
            }
            (b'e', Some(b'u' | b'w')) => {
                out.push_str("juː");
                i += 2;
                continue;
            }
            (b'a', Some(b'r')) => {
                out.push_str("ɑɹ");
                i += 2;
                continue;
            }
            (b'e' | b'i' | b'u', Some(b'r')) => {
                out.push(if i + 2 == effective_len { 'ɚ' } else { 'ɝ' });
                i += 2;
                continue;
            }
            (b'o', Some(b'r')) => {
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
            b'a' => out.push_str(if is_magic_e_vowel { "eɪ" } else { "æ" }),
            b'e' => out.push_str(if is_magic_e_vowel { "iː" } else { "ɛ" }),
            b'i' => out.push_str(if is_magic_e_vowel { "aɪ" } else { "ɪ" }),
            b'o' => out.push_str(if is_magic_e_vowel { "oʊ" } else { "ɑ" }),
            b'u' => out.push_str(if is_magic_e_vowel { "juː" } else { "ʌ" }),
            b'y' => {
                if i == 0 {
                    out.push('j');
                } else if i + 1 == effective_len {
                    out.push('i');
                } else {
                    out.push('ɪ');
                }
            }
            b'c' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push('s');
                } else {
                    out.push('k');
                }
            }
            b'g' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push('ʤ');
                } else {
                    out.push('ɡ');
                }
            }
            b'j' => out.push('ʤ'),
            b'r' => out.push('ɹ'),
            b'x' => out.push_str("ks"),
            b'q' => out.push('k'),
            b'b' | b'd' | b'f' | b'h' | b'k' | b'l' | b'm' | b'n' | b'p' | b's' | b't' | b'v'
            | b'w' | b'z' => {
                out.push(char::from(ch));
            }
            _ => {}
        }

        i += 1;
    }

    out
}

pub(super) fn number_to_words_en(digits: &str) -> String {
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
mod tests {
    use super::*;

    #[test]
    fn word_final_dge_emits_affricate_instead_of_hard_g() {
        assert_eq!(g2p_word_en("bridge"), "ˈbɹɪʤ");
        assert_eq!(g2p_word_en("judge"), "ˈʤʌʤ");
        assert_eq!(g2p_word_en("edge"), "ˈɛʤ");
        // Regular magic-e words with soft g still keep vowel lengthening and /ʤ/.
        assert_eq!(g2p_word_en("cage"), "ˈkeɪʤ");
        assert_eq!(g2p_word_en("note"), "ˈnoʊt");
    }
}
