use std::collections::HashMap;

use ort::session::Session;
use ort::value::{DynValue, Outlet, Tensor, TensorElementType, ValueType};

use super::bundle::StateManifestEntry;
use crate::domain::error::DomainError;

pub(super) struct StateSlot {
    pub input_name: String,
    pub output_name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StateDtype {
    Float32,
    Float64,
    Bool,
    Int64,
    Int32,
    Uint8,
    Int8,
}

impl StateDtype {
    fn from_manifest_str(raw: &str, input_name: &str) -> Result<Self, DomainError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" | "float" => Ok(Self::Float32),
            "float64" | "f64" | "double" => Ok(Self::Float64),
            "bool" => Ok(Self::Bool),
            "int64" | "i64" => Ok(Self::Int64),
            "int32" | "i32" => Ok(Self::Int32),
            "uint8" | "u8" => Ok(Self::Uint8),
            "int8" | "i8" => Ok(Self::Int8),
            other => Err(DomainError::RuntimeUnavailable(format!(
                "unsupported state manifest dtype '{other}' for '{input_name}'"
            ))),
        }
    }

    fn from_ort_type(ty: TensorElementType, input_name: &str) -> Result<Self, DomainError> {
        match ty {
            TensorElementType::Float32 => Ok(Self::Float32),
            TensorElementType::Float64 => Ok(Self::Float64),
            TensorElementType::Bool => Ok(Self::Bool),
            TensorElementType::Int64 => Ok(Self::Int64),
            TensorElementType::Int32 => Ok(Self::Int32),
            TensorElementType::Uint8 => Ok(Self::Uint8),
            TensorElementType::Int8 => Ok(Self::Int8),
            other => Err(DomainError::RuntimeUnavailable(format!(
                "unsupported ONNX state tensor element type {other} for '{input_name}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StateFill {
    Zeros,
    Ones,
    Nan,
}

impl StateFill {
    fn from_manifest_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nan" => Self::Nan,
            "ones" => Self::Ones,
            _ => Self::Zeros,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum StateTensorData {
    Float32(Vec<usize>, Vec<f32>),
    Float64(Vec<usize>, Vec<f64>),
    Bool(Vec<usize>, Vec<bool>),
    Int64(Vec<usize>, Vec<i64>),
    Int32(Vec<usize>, Vec<i32>),
    Uint8(Vec<usize>, Vec<u8>),
    Int8(Vec<usize>, Vec<i8>),
}

pub(super) fn build_state_slots(
    inputs: &[Outlet],
    outputs: &[Outlet],
    primary_inputs: &[&str],
    primary_outputs: &[&str],
    manifest: &[StateManifestEntry],
) -> Result<Vec<StateSlot>, DomainError> {
    let state_inputs: Vec<&str> = inputs
        .iter()
        .map(Outlet::name)
        .filter(|name| !primary_inputs.contains(name))
        .collect();
    let state_outputs: Vec<&str> = outputs
        .iter()
        .map(Outlet::name)
        .filter(|name| !primary_outputs.contains(name))
        .collect();

    match_state_slots(&state_inputs, &state_outputs, manifest)
}

fn match_state_slots(
    state_inputs: &[&str],
    state_outputs: &[&str],
    manifest: &[StateManifestEntry],
) -> Result<Vec<StateSlot>, DomainError> {
    let manifest_outputs: HashMap<&str, &str> = manifest
        .iter()
        .filter(|entry| !entry.output_name.is_empty())
        .map(|entry| (entry.input_name.as_str(), entry.output_name.as_str()))
        .collect();

    let mut remaining_outputs: Vec<&str> = state_outputs.to_vec();
    let mut slots = Vec::with_capacity(state_inputs.len());

    for &in_name in state_inputs {
        let matched_idx = if let Some(&mapped_out) = manifest_outputs.get(in_name) {
            remaining_outputs.iter().position(|&out| out == mapped_out)
        } else {
            let candidates = [
                format!("out_{in_name}"),
                format!("{in_name}_out"),
                in_name.replacen("past_", "present_", 1),
                in_name.to_string(),
            ];
            candidates.iter().find_map(|cand| {
                remaining_outputs
                    .iter()
                    .position(|&out| out == cand.as_str())
            })
        };

        let out_idx = matched_idx.ok_or_else(|| {
            DomainError::Integrity(format!(
                "missing matching ONNX state output for input '{in_name}'"
            ))
        })?;
        let out_name = remaining_outputs.remove(out_idx).to_string();
        slots.push(StateSlot {
            input_name: in_name.to_string(),
            output_name: out_name,
        });
    }

    Ok(slots)
}

/// Allocates initial recurrent/KV state tensors in exact `slots` index order.
pub(super) fn allocate_initial_states(
    session: &Session,
    slots: &[StateSlot],
    manifest: &[StateManifestEntry],
) -> Result<Vec<DynValue>, DomainError> {
    let manifest_by_name: HashMap<&str, &StateManifestEntry> = manifest
        .iter()
        .map(|entry| (entry.input_name.as_str(), entry))
        .collect();

    let mut states = Vec::with_capacity(slots.len());
    for slot in slots {
        let initial = if let Some(entry) = manifest_by_name.get(slot.input_name.as_str()) {
            tensor_from_manifest_entry(entry)?
        } else {
            let outlet = session
                .inputs()
                .iter()
                .find(|o| o.name() == slot.input_name)
                .ok_or_else(|| {
                    DomainError::Internal(format!(
                        "state input '{}' not found in ONNX session",
                        slot.input_name
                    ))
                })?;
            zero_tensor_for_outlet(outlet)?
        };
        states.push(initial);
    }
    Ok(states)
}

fn build_state_tensor_data(
    input_name: &str,
    dtype: StateDtype,
    shape: Vec<usize>,
    fill: StateFill,
) -> Result<StateTensorData, DomainError> {
    let num_elements = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            DomainError::Integrity(format!(
                "ONNX state tensor shape overflow for '{input_name}': {shape:?}"
            ))
        })?;

    let data = match dtype {
        StateDtype::Float32 => {
            let val = match fill {
                StateFill::Nan => f32::NAN,
                StateFill::Ones => 1.0_f32,
                StateFill::Zeros => 0.0_f32,
            };
            StateTensorData::Float32(shape, vec![val; num_elements])
        }
        StateDtype::Float64 => {
            let val = match fill {
                StateFill::Nan => f64::NAN,
                StateFill::Ones => 1.0_f64,
                StateFill::Zeros => 0.0_f64,
            };
            StateTensorData::Float64(shape, vec![val; num_elements])
        }
        StateDtype::Bool => {
            StateTensorData::Bool(shape, vec![fill == StateFill::Ones; num_elements])
        }
        StateDtype::Int64 => StateTensorData::Int64(
            shape,
            vec![i64::from(fill == StateFill::Ones); num_elements],
        ),
        StateDtype::Int32 => StateTensorData::Int32(
            shape,
            vec![i32::from(fill == StateFill::Ones); num_elements],
        ),
        StateDtype::Uint8 => {
            StateTensorData::Uint8(shape, vec![u8::from(fill == StateFill::Ones); num_elements])
        }
        StateDtype::Int8 => {
            StateTensorData::Int8(shape, vec![i8::from(fill == StateFill::Ones); num_elements])
        }
    };
    Ok(data)
}

fn state_tensor_data_to_dyn_value(
    input_name: &str,
    data: StateTensorData,
) -> Result<DynValue, DomainError> {
    let map_err =
        |err: ort::Error| DomainError::Internal(format!("init ONNX state '{input_name}': {err}"));

    let tensor: DynValue = match data {
        StateTensorData::Float32(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        StateTensorData::Float64(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        StateTensorData::Bool(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        StateTensorData::Int64(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        StateTensorData::Int32(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        StateTensorData::Uint8(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
        StateTensorData::Int8(shape, vals) => Tensor::from_array((shape, vals))
            .map_err(map_err)?
            .into_dyn(),
    };
    Ok(tensor)
}

fn build_manifest_tensor_data(entry: &StateManifestEntry) -> Result<StateTensorData, DomainError> {
    let dtype = StateDtype::from_manifest_str(&entry.dtype, &entry.input_name)?;
    let fill = StateFill::from_manifest_str(&entry.fill);
    build_state_tensor_data(&entry.input_name, dtype, entry.shape.clone(), fill)
}

fn tensor_from_manifest_entry(entry: &StateManifestEntry) -> Result<DynValue, DomainError> {
    let data = build_manifest_tensor_data(entry)?;
    state_tensor_data_to_dyn_value(&entry.input_name, data)
}

fn resolve_outlet_concrete_shape(
    input_name: &str,
    shape: &[i64],
    dimension_symbols: &[String],
) -> Result<Vec<usize>, DomainError> {
    let mut concrete_shape = Vec::with_capacity(shape.len());
    for (axis, &dim) in shape.iter().enumerate() {
        if dim >= 0 {
            let dim_usize = usize::try_from(dim).map_err(|_| {
                DomainError::Integrity(format!(
                    "invalid ONNX state dimension {dim} for '{input_name}'"
                ))
            })?;
            concrete_shape.push(dim_usize);
        } else if dim == -1 {
            let sym = dimension_symbols
                .get(axis)
                .map_or("", String::as_str)
                .to_ascii_lowercase();
            let resolved = usize::from(sym.contains("batch") || sym == "b");
            concrete_shape.push(resolved);
        } else {
            return Err(DomainError::Integrity(format!(
                "invalid negative ONNX state dimension {dim} on axis {axis} for '{input_name}'"
            )));
        }
    }
    Ok(concrete_shape)
}

fn zero_tensor_for_outlet(outlet: &Outlet) -> Result<DynValue, DomainError> {
    let ValueType::Tensor {
        ty,
        shape,
        dimension_symbols,
    } = outlet.dtype()
    else {
        return Err(DomainError::RuntimeUnavailable(format!(
            "unsupported non-tensor ONNX state input '{}'",
            outlet.name()
        )));
    };

    let dtype = StateDtype::from_ort_type(*ty, outlet.name())?;
    let concrete_shape = resolve_outlet_concrete_shape(outlet.name(), shape, dimension_symbols)?;
    let data = build_state_tensor_data(outlet.name(), dtype, concrete_shape, StateFill::Zeros)?;
    state_tensor_data_to_dyn_value(outlet.name(), data)
}

/// Inspects `mimi_decoder` input 0 shape to distinguish `[1, D, T]` from `[1, T, D]`
/// and extracts any statically fixed chunk frame length.
pub(super) fn detect_mimi_decoder_layout(
    outlet: &Outlet,
    latent_dim: usize,
) -> (bool, Option<usize>) {
    let Some(shape) = outlet.dtype().tensor_shape() else {
        return (true, None);
    };
    detect_mimi_layout_from_shape(shape, latent_dim)
}

fn detect_mimi_layout_from_shape(shape: &[i64], latent_dim: usize) -> (bool, Option<usize>) {
    if shape.len() != 3 {
        return (true, None);
    }
    let dim1 = shape[1];
    let dim2 = shape[2];
    let expected = latent_dim as i64;

    if dim1 == expected {
        let fixed_t = usize::try_from(dim2).ok().filter(|&v| v > 0);
        (true, fixed_t)
    } else if dim2 == expected {
        let fixed_t = usize::try_from(dim1).ok().filter(|&v| v > 0);
        (false, fixed_t)
    } else {
        let fixed_t = usize::try_from(dim2).ok().filter(|&v| v > 0);
        (true, fixed_t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::driven::ort_runtime::OrtRuntime;

    #[test]
    fn tensor_from_manifest_entry_initializes_manifest_dtypes_and_fills() {
        let nan_entry = StateManifestEntry {
            input_name: "state_0".into(),
            output_name: "out_state_0".into(),
            dtype: "float32".into(),
            shape: vec![2, 1, 4],
            fill: "nan".into(),
        };
        match build_manifest_tensor_data(&nan_entry).unwrap() {
            StateTensorData::Float32(shape, data) => {
                assert_eq!(shape, vec![2, 1, 4]);
                assert_eq!(data.len(), 8);
                assert!(data.iter().all(|v| v.is_nan()));
            }
            other => panic!("expected Float32 NaN tensor, got {other:?}"),
        }

        let bool_ones_entry = StateManifestEntry {
            input_name: "state_0".into(),
            output_name: "out_state_0".into(),
            dtype: "bool".into(),
            shape: vec![1],
            fill: "ones".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&bool_ones_entry).unwrap(),
            StateTensorData::Bool(vec![1], vec![true])
        );

        let empty_entry = StateManifestEntry {
            input_name: "state_1".into(),
            output_name: "out_state_1".into(),
            dtype: "float32".into(),
            shape: vec![0],
            fill: "empty".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&empty_entry).unwrap(),
            StateTensorData::Float32(vec![0], Vec::new())
        );

        let empty_3d_entry = StateManifestEntry {
            input_name: "state_8".into(),
            output_name: "out_state_8".into(),
            dtype: "float32".into(),
            shape: vec![1, 128, 0],
            fill: "empty".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&empty_3d_entry).unwrap(),
            StateTensorData::Float32(vec![1, 128, 0], Vec::new())
        );

        let i64_zeros_entry = StateManifestEntry {
            input_name: "state_2".into(),
            output_name: "out_state_2".into(),
            dtype: "int64".into(),
            shape: vec![1],
            fill: "zeros".into(),
        };
        assert_eq!(
            build_manifest_tensor_data(&i64_zeros_entry).unwrap(),
            StateTensorData::Int64(vec![1], vec![0_i64])
        );

        // When ONNX Runtime dynamic library is present, also verify end-to-end ORT DynValue creation.
        if OrtRuntime::new(1, None).environment().is_ok() {
            let nan_tensor = tensor_from_manifest_entry(&nan_entry).unwrap();
            let (nan_shape, nan_data) = nan_tensor.try_extract_tensor::<f32>().unwrap();
            assert_eq!(&**nan_shape, &[2, 1, 4]);
            assert_eq!(nan_data.len(), 8);
            assert!(nan_data.iter().all(|v| v.is_nan()));

            let bool_tensor = tensor_from_manifest_entry(&bool_ones_entry).unwrap();
            let (bool_shape, bool_data) = bool_tensor.try_extract_tensor::<bool>().unwrap();
            assert_eq!(&**bool_shape, &[1]);
            assert_eq!(bool_data, &[true]);

            let empty_tensor = tensor_from_manifest_entry(&empty_entry).unwrap();
            let (empty_shape, empty_data) = empty_tensor.try_extract_tensor::<f32>().unwrap();
            assert_eq!(&**empty_shape, &[0]);
            assert_eq!(empty_data, &[0.0_f32; 0]);

            let empty_3d_tensor = tensor_from_manifest_entry(&empty_3d_entry).unwrap();
            let (empty_3d_shape, empty_3d_data) =
                empty_3d_tensor.try_extract_tensor::<f32>().unwrap();
            assert_eq!(&**empty_3d_shape, &[1, 128, 0]);
            assert_eq!(empty_3d_data, &[0.0_f32; 0]);

            let i64_tensor = tensor_from_manifest_entry(&i64_zeros_entry).unwrap();
            let (i64_shape, i64_data) = i64_tensor.try_extract_tensor::<i64>().unwrap();
            assert_eq!(&**i64_shape, &[1]);
            assert_eq!(i64_data, &[0_i64]);
        }
    }

    #[test]
    fn match_state_slots_rejects_unmatched_state_outputs() {
        // Valid matching by manifest and naming convention succeeds.
        let manifest = vec![StateManifestEntry {
            input_name: "kv_0".into(),
            output_name: "next_kv_0".into(),
            dtype: "float32".into(),
            shape: vec![1],
            fill: "zeros".into(),
        }];
        let slots = match_state_slots(
            &["kv_0", "past_key"],
            &["present_key", "next_kv_0"],
            &manifest,
        )
        .unwrap();
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].input_name, "kv_0");
        assert_eq!(slots[0].output_name, "next_kv_0");
        assert_eq!(slots[1].input_name, "past_key");
        assert_eq!(slots[1].output_name, "present_key");

        // Unmatched named state input must NOT fall back positionally to an unrelated output.
        let err = match_state_slots(&["state_alpha"], &["unrelated_beta"], &[])
            .err()
            .expect("unmatched state output must fail");
        assert!(matches!(err, DomainError::Integrity(_)));

        // Manifest entry naming a missing output must fail with Integrity even if another output exists.
        let err = match_state_slots(&["kv_0"], &["out_kv_0"], &manifest)
            .err()
            .expect("missing manifest output must fail");
        assert!(matches!(err, DomainError::Integrity(_)));
    }

    #[test]
    fn outlet_shape_and_mimi_layout_handle_edge_cases() {
        // Dynamic batch axis resolves to 1; unknown dynamic seq axis resolves to 0.
        let resolved = resolve_outlet_concrete_shape(
            "kv",
            &[2, -1, -1, 16],
            &[
                String::new(),
                "batch".into(),
                "past_seq".into(),
                String::new(),
            ],
        )
        .unwrap();
        assert_eq!(resolved, vec![2, 1, 0, 16]);

        // Invalid negative dimension (< -1) is rejected with Integrity.
        let err = resolve_outlet_concrete_shape("kv", &[1, -2, 8], &[]).unwrap_err();
        assert!(matches!(err, DomainError::Integrity(_)));

        // Shape overflow is caught with checked_mul.
        let overflow = build_state_tensor_data(
            "huge",
            StateDtype::Float32,
            vec![usize::MAX, 2],
            StateFill::Zeros,
        )
        .unwrap_err();
        assert!(matches!(overflow, DomainError::Integrity(_)));

        // detect_mimi_layout_from_shape preserves fixed_chunk_frames when dim1 == dim2 == latent_dim.
        assert_eq!(
            detect_mimi_layout_from_shape(&[1, 32, 32], 32),
            (true, Some(32))
        );
        assert_eq!(
            detect_mimi_layout_from_shape(&[1, 32, 15], 32),
            (true, Some(15))
        );
        assert_eq!(
            detect_mimi_layout_from_shape(&[1, 32, -1], 32),
            (true, None)
        );
        assert_eq!(
            detect_mimi_layout_from_shape(&[1, 15, 32], 32),
            (false, Some(15))
        );
        assert_eq!(
            detect_mimi_layout_from_shape(&[1, -1, 32], 32),
            (false, None)
        );
    }
}
