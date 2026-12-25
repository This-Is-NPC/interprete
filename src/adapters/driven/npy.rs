use crate::domain::error::DomainError;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Parsed `NumPy` `.npy` float32 tensor with validated finite elements.
#[derive(Debug, Clone, PartialEq)]
pub struct NpyF32Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Parses a `NumPy` `.npy` (v1.0/v2.0/v3.0) `float32` array without `unsafe`.
///
/// Enforces dtype (`<f4`, `>f4`, `=f4`, `f4`), strict Python tuple shape syntax,
/// C-order (allowing Fortran order only for 1D-effective arrays with at most one axis > 1),
/// `num_elements <= max_elements` with checked multiplication before allocation,
/// and finite-only float values.
pub fn parse_npy_f32(bytes: &[u8], max_elements: usize) -> Result<NpyF32Array, DomainError> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(DomainError::Integrity("invalid NPY magic header".into()));
    }

    let major = bytes[6];
    let minor = bytes[7];
    let (header_start, header_len) = match (major, minor) {
        (1, 0) => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10_usize, len)
        }
        (2 | 3, 0) => {
            if bytes.len() < 12 {
                return Err(DomainError::Integrity(
                    "truncated NPY v2/v3 header length".into(),
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12_usize, len)
        }
        _ => {
            return Err(DomainError::Integrity(format!(
                "unsupported NPY format version {major}.{minor}"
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
        "<f4" => true,
        ">f4" => false,
        "=f4" | "f4" => cfg!(target_endian = "little"),
        other => {
            return Err(DomainError::Integrity(format!(
                "unsupported NPY dtype '{other}', expected float32"
            )));
        }
    };

    let fortran_order = parse_npy_bool_field(header, "fortran_order")?;
    let shape = parse_npy_shape(header)?;
    if fortran_order && shape.iter().filter(|&&d| d > 1).count() > 1 {
        return Err(DomainError::Integrity(
            "Fortran-ordered multi-dimensional NPY arrays are not supported".into(),
        ));
    }

    let mut num_elements: usize = 1;
    for &dim in &shape {
        num_elements = num_elements
            .checked_mul(dim)
            .ok_or_else(|| DomainError::Integrity("NPY element count overflow".into()))?;
    }
    if num_elements > max_elements {
        return Err(DomainError::Integrity(format!(
            "NPY tensor has {num_elements} elements, exceeding maximum of {max_elements}"
        )));
    }

    let expected_bytes = num_elements
        .checked_mul(4)
        .ok_or_else(|| DomainError::Integrity("NPY byte length overflow".into()))?;
    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(DomainError::Integrity(format!(
            "NPY payload size mismatch: expected {expected_bytes} bytes, got {}",
            payload.len()
        )));
    }

    let mut data = Vec::with_capacity(num_elements);
    for &raw in payload.as_chunks::<4>().0 {
        let val = if little_endian {
            f32::from_le_bytes(raw)
        } else {
            f32::from_be_bytes(raw)
        };
        if !val.is_finite() {
            return Err(DomainError::Integrity(format!(
                "NPY tensor contains non-finite float value: {val}"
            )));
        }
        data.push(val);
    }

    Ok(NpyF32Array { shape, data })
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
    let is_boundary = |tail: &str| {
        tail.chars()
            .next()
            .is_none_or(|c| matches!(c, ',' | '}' | ' ' | '\t' | '\n' | '\r'))
    };
    if let Some(tail) = rest.strip_prefix("False")
        && is_boundary(tail)
    {
        Ok(false)
    } else if let Some(tail) = rest.strip_prefix("True")
        && is_boundary(tail)
    {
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

    // Allow at most one trailing comma (e.g. `(4,)` or `(1, 4,)`), rejecting empty slots like
    // `(1,,4)`, `(,4)`, `(,)`, or `(1, 4,,)`.
    let effective = inner.strip_suffix(',').map_or(inner, str::trim);
    if effective.is_empty() {
        return Err(DomainError::Integrity(format!(
            "malformed NPY shape tuple '({inner})'"
        )));
    }

    let mut dims = Vec::new();
    for part in effective.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err(DomainError::Integrity(format!(
                "malformed NPY shape tuple '({inner})'"
            )));
        }
        let dim = token.parse::<usize>().map_err(|err| {
            DomainError::Integrity(format!("invalid NPY shape dimension '{token}': {err}"))
        })?;
        dims.push(dim);
    }
    Ok(dims)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_npy(
        major: u8,
        minor: u8,
        descr: &str,
        fortran_order: bool,
        shape_literal: &str,
        values: &[f32],
        big_endian: bool,
    ) -> Vec<u8> {
        let fortran = if fortran_order { "True" } else { "False" };
        let mut header = format!(
            "{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': {shape_literal}, }}"
        );
        let prefix_len = if major == 1 { 10 } else { 12 };
        while !(prefix_len + header.len() + 1).is_multiple_of(64) {
            header.push(' ');
        }
        header.push('\n');

        let mut bytes = Vec::new();
        bytes.extend_from_slice(NPY_MAGIC);
        bytes.push(major);
        bytes.push(minor);
        if major == 1 {
            bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        } else {
            bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
        }
        bytes.extend_from_slice(header.as_bytes());
        for &v in values {
            if big_endian {
                bytes.extend_from_slice(&v.to_be_bytes());
            } else {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn parses_v1_v2_v3_and_dimensions() {
        let v1_1d = build_npy(1, 0, "<f4", false, "(4,)", &[1.0, -2.5, 3.25, 0.0], false);
        let arr = parse_npy_f32(&v1_1d, 16).expect("parse v1 1D");
        assert_eq!(arr.shape, vec![4]);
        assert_eq!(arr.data, vec![1.0, -2.5, 3.25, 0.0]);

        let v2_2d = build_npy(
            2,
            0,
            "<f4",
            false,
            "(2, 3)",
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            false,
        );
        let arr2 = parse_npy_f32(&v2_2d, 16).expect("parse v2 2D");
        assert_eq!(arr2.shape, vec![2, 3]);
        assert_eq!(arr2.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let v3_3d = build_npy(
            3,
            0,
            "<f4",
            false,
            "(1, 2, 2,)",
            &[0.5, 1.5, 2.5, 3.5],
            false,
        );
        let arr3 = parse_npy_f32(&v3_3d, 16).expect("parse v3 3D trailing comma");
        assert_eq!(arr3.shape, vec![1, 2, 2]);
        assert_eq!(arr3.data, vec![0.5, 1.5, 2.5, 3.5]);

        let scalar = build_npy(
            1,
            0,
            "=f4",
            false,
            "()",
            &[42.0],
            cfg!(target_endian = "big"),
        );
        let arr0 = parse_npy_f32(&scalar, 16).expect("parse 0D scalar");
        assert_eq!(arr0.shape, Vec::<usize>::new());
        assert_eq!(arr0.data, vec![42.0]);
    }

    #[test]
    fn parses_big_endian_and_native_endian_f4() {
        let be = build_npy(1, 0, ">f4", false, "(3,)", &[1.5, -0.25, 9.0], true);
        let parsed = parse_npy_f32(&be, 16).expect("parse big-endian");
        assert_eq!(parsed.shape, vec![3]);
        assert_eq!(parsed.data, vec![1.5, -0.25, 9.0]);

        let native = build_npy(
            1,
            0,
            "f4",
            false,
            "(2,)",
            &[7.0, -8.0],
            cfg!(target_endian = "big"),
        );
        let parsed_native = parse_npy_f32(&native, 16).expect("parse native f4");
        assert_eq!(parsed_native.data, vec![7.0, -8.0]);
    }

    #[test]
    fn handles_fortran_order_correctly() {
        // 1D-effective (at most one axis > 1) is accepted.
        let f_1d_eff = build_npy(1, 0, "<f4", true, "(1, 3, 1)", &[1.0, 2.0, 3.0], false);
        let parsed = parse_npy_f32(&f_1d_eff, 16).expect("1D-effective Fortran order allowed");
        assert_eq!(parsed.shape, vec![1, 3, 1]);
        assert_eq!(parsed.data, vec![1.0, 2.0, 3.0]);

        // True 2D Fortran array is rejected.
        let f_2d = build_npy(1, 0, "<f4", true, "(2, 2)", &[1.0, 2.0, 3.0, 4.0], false);
        let err = parse_npy_f32(&f_2d, 16).expect_err("2D Fortran order must fail");
        assert!(matches!(err, DomainError::Integrity(_)));
    }

    #[test]
    fn rejects_malformed_shape_tuples() {
        for bad_shape in ["(1,,4)", "(,4)", "(,)", "(1, 4,,)", "(-1, 4)"] {
            let npy = build_npy(1, 0, "<f4", false, bad_shape, &[1.0, 2.0, 3.0, 4.0], false);
            let err = parse_npy_f32(&npy, 16).expect_err("malformed shape must be rejected");
            assert!(
                matches!(err, DomainError::Integrity(_)),
                "expected Integrity error for shape {bad_shape}, got {err:?}"
            );
        }
    }

    #[test]
    fn rejects_non_finite_floats() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let npy = build_npy(1, 0, "<f4", false, "(2,)", &[1.0, bad], false);
            let err = parse_npy_f32(&npy, 16).expect_err("non-finite float must be rejected");
            assert!(matches!(err, DomainError::Integrity(_)));
        }
    }

    #[test]
    fn rejects_exceeding_max_elements_before_allocation() {
        // Claim 10_000_000 elements with zero payload bytes; max_elements check triggers first.
        let huge = build_npy(1, 0, "<f4", false, "(1000, 10000)", &[], false);
        let err = parse_npy_f32(&huge, 1_000).expect_err("must reject exceeding max_elements");
        assert!(
            matches!(err, DomainError::Integrity(ref msg) if msg.contains("exceeding maximum")),
            "unexpected error: {err:?}"
        );

        let exact = build_npy(1, 0, "<f4", false, "(4,)", &[1.0, 2.0, 3.0, 4.0], false);
        assert!(parse_npy_f32(&exact, 4).is_ok());
        assert!(parse_npy_f32(&exact, 3).is_err());
    }

    #[test]
    fn rejects_bad_magic_version_dtype_and_payload_mismatch() {
        assert!(matches!(
            parse_npy_f32(b"not-a-npy-file", 16),
            Err(DomainError::Integrity(_))
        ));

        let bad_ver = build_npy(4, 0, "<f4", false, "(1,)", &[1.0], false);
        assert!(matches!(
            parse_npy_f32(&bad_ver, 16),
            Err(DomainError::Integrity(_))
        ));

        let bad_dtype = build_npy(1, 0, "<f8", false, "(1,)", &[1.0, 2.0], false);
        assert!(matches!(
            parse_npy_f32(&bad_dtype, 16),
            Err(DomainError::Integrity(_))
        ));

        let truncated = build_npy(1, 0, "<f4", false, "(4,)", &[1.0, 2.0], false);
        assert!(matches!(
            parse_npy_f32(&truncated, 16),
            Err(DomainError::Integrity(_))
        ));
    }
}
