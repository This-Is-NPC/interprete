use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek};
use std::path::Path;

use zip::ZipArchive;

use crate::adapters::driven::npy;
use crate::domain::error::DomainError;
use crate::domain::voice::{BaseVoiceInfo, TtsEngineKind};

/// Embedding dimensionality of each Kokoro-82M v1.0 voice style vector.
pub const STYLE_DIM: usize = 256;

/// Maximum number of entries allowed in a Kokoro `.npz` voice bank archive.
pub const MAX_VOICE_BANK_ENTRIES: usize = 512;

/// Maximum decompressed byte size allowed for a single `.npy` entry inside a voice bank archive.
pub const MAX_VOICE_ENTRY_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum number of `f32` elements allowed in a single Kokoro voice `.npy` tensor.
pub const MAX_VOICE_NPY_ELEMENTS: usize = (MAX_VOICE_ENTRY_BYTES as usize) / 4;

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

        if archive.len() > MAX_VOICE_BANK_ENTRIES {
            return Err(DomainError::Integrity(format!(
                "Kokoro voice bank archive has {} entries, exceeding maximum of {MAX_VOICE_BANK_ENTRIES}",
                archive.len()
            )));
        }

        let mut voices = HashMap::new();
        for idx in 0..archive.len() {
            let entry = archive.by_index(idx).map_err(|err| {
                DomainError::Integrity(format!("failed to read .npz entry #{idx}: {err}"))
            })?;
            let raw_name = entry.name().to_string();
            let Some(stem) = extract_voice_stem(&raw_name) else {
                continue;
            };
            let stem = stem.to_string();

            if entry.size() > MAX_VOICE_ENTRY_BYTES {
                return Err(DomainError::Integrity(format!(
                    "Kokoro voice entry '{raw_name}' exceeds maximum size of {MAX_VOICE_ENTRY_BYTES} bytes"
                )));
            }

            let mut buf = Vec::new();
            let mut limited = entry.take(MAX_VOICE_ENTRY_BYTES + 1);
            limited.read_to_end(&mut buf).map_err(|err| {
                DomainError::Integrity(format!(
                    "failed to decompress .npy entry '{raw_name}': {err}"
                ))
            })?;
            if buf.len() as u64 > MAX_VOICE_ENTRY_BYTES {
                return Err(DomainError::Integrity(format!(
                    "Kokoro voice entry '{raw_name}' decompressed size exceeds limit of {MAX_VOICE_ENTRY_BYTES} bytes"
                )));
            }

            let weights = parse_npy_f32(&buf).map_err(|err| {
                DomainError::Integrity(format!("invalid .npy voice tensor '{raw_name}': {err}"))
            })?;
            voices.insert(stem, weights);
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
        base_voices_from_names(self.voice_names())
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

/// Lists sorted Kokoro voice names from a `.npz` archive by reading only the ZIP central
/// directory (`ZipArchive::file_names()`), performing zero entry decompression.
pub fn list_voice_names_from_npz(path: &Path) -> Result<Vec<String>, DomainError> {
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
    list_voice_names_from_reader(file)
}

fn list_voice_names_from_reader<R: Read + Seek>(reader: R) -> Result<Vec<String>, DomainError> {
    let archive = ZipArchive::new(reader)
        .map_err(|err| DomainError::Integrity(format!("invalid Kokoro .npz zip archive: {err}")))?;

    if archive.len() > MAX_VOICE_BANK_ENTRIES {
        return Err(DomainError::Integrity(format!(
            "Kokoro voice bank archive has {} entries, exceeding maximum of {MAX_VOICE_BANK_ENTRIES}",
            archive.len()
        )));
    }

    let mut names: Vec<String> = archive
        .file_names()
        .filter_map(extract_voice_stem)
        .map(ToOwned::to_owned)
        .collect();
    names.sort();
    names.dedup();

    if names.is_empty() {
        return Err(DomainError::Integrity(
            "Kokoro voice bank archive contains no .npy voice entries".into(),
        ));
    }

    Ok(names)
}

fn extract_voice_stem(raw_name: &str) -> Option<&str> {
    let stem = raw_name
        .rsplit(['/', '\\'])
        .next()
        .and_then(|file| file.strip_suffix(".npy"))?;
    (!stem.is_empty()).then_some(stem)
}

/// Builds `BaseVoiceInfo` descriptors from sorted Kokoro voice identifiers.
pub fn base_voices_from_names(names: Vec<String>) -> Vec<BaseVoiceInfo> {
    names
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
/// or `[256]` into a contiguous finite `Vec<f32>` with stride `256`.
pub fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, DomainError> {
    let array = npy::parse_npy_f32(bytes, MAX_VOICE_NPY_ELEMENTS)?;
    match array.shape.as_slice() {
        [n, 1, dim] | [n, dim] if *dim == STYLE_DIM && *n > 0 => Ok(array.data),
        [dim] if *dim == STYLE_DIM => Ok(array.data),
        _ => Err(DomainError::Integrity(format!(
            "unexpected Kokoro voice tensor shape {:?}, expected [N, 1, {STYLE_DIM}] or [N, {STYLE_DIM}]",
            array.shape
        ))),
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
    /// `base + r as f32` in slot `0` and `1.0` in slot `1`.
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
    use std::io::{Cursor, Write};

    use tempfile::tempdir;
    use zip::CompressionMethod;
    use zip::write::SimpleFileOptions;

    use super::test_helpers::{build_npy_f32, build_npz, synthetic_voice_rows};
    use super::*;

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
    fn rejects_invalid_npy_shape_dtype_and_non_finite_floats() {
        let bad_shape = build_npy_f32(&[2, 128], &vec![0.0_f32; 256], false);
        assert!(parse_npy_f32(&bad_shape).is_err());

        let bad_magic = b"NOTNUMPY00000000";
        assert!(parse_npy_f32(bad_magic).is_err());

        let mut with_nan = vec![0.1_f32; STYLE_DIM];
        with_nan[17] = f32::NAN;
        let nan_npy = build_npy_f32(&[1, STYLE_DIM], &with_nan, false);
        assert!(matches!(
            parse_npy_f32(&nan_npy),
            Err(DomainError::Integrity(_))
        ));

        let mut with_inf = vec![0.1_f32; STYLE_DIM];
        with_inf[3] = f32::INFINITY;
        let inf_npy = build_npy_f32(&[1, STYLE_DIM], &with_inf, false);
        assert!(matches!(
            parse_npy_f32(&inf_npy),
            Err(DomainError::Integrity(_))
        ));
    }

    #[test]
    fn list_voice_names_from_npz_reads_directory_without_decompressing_payloads() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("voices.bin");

        // Write corrupt non-NPY payloads and mixed '/' and '\' separators; listing reads only
        // the ZIP central directory and must succeed without decompressing any payload.
        let cursor = Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        writer
            .start_file("voices/pm_alex.npy", opts)
            .expect("start unix entry");
        writer
            .write_all(b"corrupt-not-npy-payload")
            .expect("write corrupt");

        writer
            .start_file("subdir\\af_heart.npy", opts)
            .expect("start windows entry");
        // Highly compressible oversized payload (> MAX_VOICE_ENTRY_BYTES) that would fail
        // decompression in VoiceBank::from_file, proving zero decompression during listing.
        let zero_chunk = vec![0_u8; 64 * 1024];
        let chunks = (MAX_VOICE_ENTRY_BYTES as usize / zero_chunk.len()) + 2;
        for _ in 0..chunks {
            writer.write_all(&zero_chunk).expect("write zeros");
        }

        writer
            .start_file("README.txt", opts)
            .expect("start non-npy entry");
        writer.write_all(b"ignored").expect("write readme");

        let zip_bytes = writer.finish().expect("finish zip").into_inner();
        std::fs::write(&path, &zip_bytes).expect("write voices.bin");

        let names = list_voice_names_from_npz(&path).expect("zero-decompression listing");
        assert_eq!(names, vec!["af_heart", "pm_alex"]);

        // Confirm full VoiceBank loading rejects the oversized entry.
        let err = VoiceBank::from_file(&path).expect_err("oversized entry must fail full load");
        assert!(matches!(err, DomainError::Integrity(_)));
    }

    #[test]
    fn voice_bank_enforces_entry_count_and_decompressed_size_caps() {
        // Exceeding MAX_VOICE_BANK_ENTRIES is rejected.
        let cursor = Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        for idx in 0..=MAX_VOICE_BANK_ENTRIES {
            writer
                .start_file(format!("v{idx}.npy"), opts)
                .expect("start entry");
            writer.write_all(&[]).expect("write empty");
        }
        let too_many_bytes = writer.finish().expect("finish zip").into_inner();
        let err = VoiceBank::from_bytes(&too_many_bytes).expect_err("too many entries must fail");
        assert!(matches!(err, DomainError::Integrity(_)));

        // Decompressed payload exceeding MAX_VOICE_ENTRY_BYTES (deflate zip bomb) is rejected.
        let bomb_cursor = Cursor::new(Vec::new());
        let mut bomb_writer = zip::ZipWriter::new(bomb_cursor);
        let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        bomb_writer
            .start_file("pm_bomb.npy", deflated)
            .expect("start bomb entry");
        let block = vec![0_u8; 1024 * 1024];
        for _ in 0..17 {
            bomb_writer.write_all(&block).expect("write bomb block");
        }
        let bomb_bytes = bomb_writer.finish().expect("finish bomb").into_inner();
        let err = VoiceBank::from_bytes(&bomb_bytes).expect_err("oversized entry must fail");
        assert!(matches!(err, DomainError::Integrity(_)));
    }

    #[test]
    fn voice_bank_normalizes_windows_and_unix_separators() {
        let alex = synthetic_voice_rows(2, 1.0);
        let dora = synthetic_voice_rows(2, 2.0);
        let bytes = build_npz(&[
            ("nested/dir/pm_alex", &[2, STYLE_DIM], alex, false),
            ("nested\\win\\pf_dora", &[2, STYLE_DIM], dora, false),
        ]);
        let bank = VoiceBank::from_bytes(&bytes).expect("parse mixed separators");
        assert_eq!(bank.voice_names(), vec!["pf_dora", "pm_alex"]);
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
