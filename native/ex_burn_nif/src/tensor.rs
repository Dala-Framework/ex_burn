//! Tensor resource types and conversion helpers.

use rustler::ResourceArc;
use std::panic::{RefUnwindSafe, UnwindSafe};

use burn::prelude::ElementConversion;
use burn::prelude::TensorData;
use burn::tensor::Tensor;

use crate::{device, B};

#[derive(Clone)]
pub enum BurnTensor {
    F32x1(Tensor<B, 1>),
    F32x2(Tensor<B, 2>),
    F32x3(Tensor<B, 3>),
    F32x4(Tensor<B, 4>),
}

pub struct TensorResource {
    pub tensor: BurnTensor,
    pub shape: Vec<usize>,
    pub dtype: String,
}

#[rustler::resource_impl]
impl rustler::Resource for TensorResource {}
impl RefUnwindSafe for TensorResource {}
impl UnwindSafe for TensorResource {}

pub fn tensor_to_bytes(t: &BurnTensor) -> (Vec<usize>, String, Vec<u8>) {
    match t {
        BurnTensor::F32x1(t) => {
            let dims: Vec<usize> = t.shape().dims::<1>().to_vec();
            let vals: Vec<f32> = t.to_data().into_vec().unwrap_or_default();
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (dims, "f32".into(), bytes)
        }
        BurnTensor::F32x2(t) => {
            let dims: Vec<usize> = t.shape().dims::<2>().to_vec();
            let vals: Vec<f32> = t.to_data().into_vec().unwrap_or_default();
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (dims, "f32".into(), bytes)
        }
        BurnTensor::F32x3(t) => {
            let dims: Vec<usize> = t.shape().dims::<3>().to_vec();
            let vals: Vec<f32> = t.to_data().into_vec().unwrap_or_default();
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (dims, "f32".into(), bytes)
        }
        BurnTensor::F32x4(t) => {
            let dims: Vec<usize> = t.shape().dims::<4>().to_vec();
            let vals: Vec<f32> = t.to_data().into_vec().unwrap_or_default();
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            (dims, "f32".into(), bytes)
        }
    }
}

pub fn make_f32_tensor(vals: &[f32], shape: &[usize]) -> BurnTensor {
    let dev = device();
    let rank = if shape.is_empty() { 1 } else { shape.len() };
    let padded: [usize; 4] = [
        *shape.first().unwrap_or(&1),
        *shape.get(1).unwrap_or(&1),
        *shape.get(2).unwrap_or(&1),
        *shape.get(3).unwrap_or(&1),
    ];
    let dims: Vec<usize> = padded[..rank].to_vec();
    let data = TensorData::new(vals.to_vec(), dims);
    match rank {
        1 => BurnTensor::F32x1(Tensor::<B, 1>::from_data(data, &dev).require_grad()),
        2 => BurnTensor::F32x2(Tensor::<B, 2>::from_data(data, &dev).require_grad()),
        3 => BurnTensor::F32x3(Tensor::<B, 3>::from_data(data, &dev).require_grad()),
        4 => BurnTensor::F32x4(Tensor::<B, 4>::from_data(data, &dev).require_grad()),
        _ => panic!("tensor_from_bytes: unsupported rank {}", rank),
    }
}

pub fn make_tensor_from_bytes(data: Vec<u8>, shape: Vec<usize>, dtype: String) -> BurnTensor {
    match dtype.as_str() {
        "f32" => {
            let vals: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            make_f32_tensor(&vals, &shape)
        }
        other => panic!("tensor_from_bytes: unsupported dtype {}", other),
    }
}

pub fn build_resource(t: BurnTensor, shape: Vec<usize>, dtype: String) -> ResourceArc<TensorResource> {
    ResourceArc::new(TensorResource {
        tensor: t,
        shape,
        dtype,
    })
}

pub fn wrap_tensor(t: BurnTensor) -> ResourceArc<TensorResource> {
    let shape = match &t {
        BurnTensor::F32x1(t) => t.shape().to_vec(),
        BurnTensor::F32x2(t) => t.shape().to_vec(),
        BurnTensor::F32x3(t) => t.shape().to_vec(),
        BurnTensor::F32x4(t) => t.shape().to_vec(),
    };
    build_resource(t, shape, "f32".into())
}
