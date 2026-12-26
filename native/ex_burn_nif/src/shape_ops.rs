use rustler::{Binary, ResourceArc};
use std::borrow::Cow;

use burn::prelude::ElementConversion;
use burn::prelude::TensorData;
use burn::tensor::Tensor;

use crate::{device, B, BurnTensor, TensorResource, build_resource, make_tensor_from_bytes, tensor_to_bytes, wrap_tensor};
// ── Shape Manipulation ────────────────────────────────────────────

#[rustler::nif]
fn nif_reshape_tensor(
    a: ResourceArc<TensorResource>,
    new_shape: Vec<usize>,
) -> ResourceArc<TensorResource> {
    let new_numel: usize = new_shape.iter().product::<usize>().max(1);
    let old_numel: usize = a.shape.iter().product();
    if new_numel != old_numel {
        panic!("reshape_tensor: cannot reshape {} elements into {:?}", old_numel, new_shape);
    }
    // Rank-0 (scalar) results are represented as a 1-element rank-1 tensor.
    let effective_shape: Vec<usize> = if new_shape.is_empty() {
        vec![1]
    } else {
        new_shape.clone()
    };
    let result = match (&a.tensor, effective_shape.as_slice()) {
        (BurnTensor::F32x1(t), [d1]) => BurnTensor::F32x1(t.clone().reshape([*d1])),
        (BurnTensor::F32x1(t), [d1, d2]) => BurnTensor::F32x2(t.clone().reshape([*d1, *d2])),
        (BurnTensor::F32x1(t), [d1, d2, d3]) => {
            BurnTensor::F32x3(t.clone().reshape([*d1, *d2, *d3]))
        }
        (BurnTensor::F32x1(t), [d1, d2, d3, d4]) => {
            BurnTensor::F32x4(t.clone().reshape([*d1, *d2, *d3, *d4]))
        }
        (BurnTensor::F32x2(t), [d1]) => BurnTensor::F32x1(t.clone().reshape([*d1])),
        (BurnTensor::F32x2(t), [d1, d2]) => BurnTensor::F32x2(t.clone().reshape([*d1, *d2])),
        _ => panic!("reshape_tensor: unsupported reshape from rank {} to rank {}", a.shape.len(), new_shape.len()),
    };
    wrap_tensor(result)
}

/// Broadcasts a tensor to `target_shape` following NumPy/Nx rules:
/// source dims are right-aligned, singleton dims are expanded.
fn broadcast_burn_tensor(tensor: &BurnTensor, target_shape: &[usize]) -> BurnTensor {
    let src_dims: Vec<usize> = match tensor {
        BurnTensor::F32x1(t) => t.shape().to_vec(),
        BurnTensor::F32x2(t) => t.shape().to_vec(),
        BurnTensor::F32x3(t) => t.shape().to_vec(),
        BurnTensor::F32x4(t) => t.shape().to_vec(),
    };
    if target_shape.len() < src_dims.len() {
        panic!(
            "broadcast: target rank {} is lower than source rank {}",
            target_shape.len(),
            src_dims.len()
        );
    }
    // Align trailing dimensions by prepending singleton axes, reshape to the
    // padded shape (element count unchanged), then expand.
    let mut padded = vec![1usize; target_shape.len() - src_dims.len()];
    padded.extend_from_slice(&src_dims);

    let reshaped: BurnTensor = match (tensor, padded.as_slice()) {
        (BurnTensor::F32x1(t), _) => BurnTensor::F32x1(t.clone()),
        (BurnTensor::F32x2(t), [d0, d1]) => BurnTensor::F32x2(t.clone().reshape([*d0, *d1])),
        (BurnTensor::F32x3(t), [d0, d1, d2]) => {
            BurnTensor::F32x3(t.clone().reshape([*d0, *d1, *d2]))
        }
        (BurnTensor::F32x4(t), [d0, d1, d2, d3]) => {
            BurnTensor::F32x4(t.clone().reshape([*d0, *d1, *d2, *d3]))
        }
        _ => panic!("broadcast_tensor: unsupported source/target rank combination (src rank {} -> target rank {})", src_dims.len(), target_shape.len()),
    };

    match (reshaped, target_shape) {
        (t @ BurnTensor::F32x1(_), [_d0]) => t,
        (BurnTensor::F32x1(t), [d0, d1]) => BurnTensor::F32x2(t.expand([*d0, *d1])),
        (BurnTensor::F32x2(t), [d0, d1]) => BurnTensor::F32x2(t.expand([*d0, *d1])),
        (BurnTensor::F32x2(t), [d0, d1, d2]) => BurnTensor::F32x3(t.expand([*d0, *d1, *d2])),
        (BurnTensor::F32x3(t), [d0, d1, d2]) => BurnTensor::F32x3(t.expand([*d0, *d1, *d2])),
        (BurnTensor::F32x3(t), [d0, d1, d2, d3]) => {
            BurnTensor::F32x4(t.expand([*d0, *d1, *d2, *d3]))
        }
        (BurnTensor::F32x4(t), [d0, d1, d2, d3]) => {
            BurnTensor::F32x4(t.expand([*d0, *d1, *d2, *d3]))
        }
        _ => panic!("broadcast_tensor: unsupported target rank {}", target_shape.len()),
    }
}

#[rustler::nif]
fn nif_broadcast_tensor(
    a: ResourceArc<TensorResource>,
    target_shape: Vec<usize>,
) -> ResourceArc<TensorResource> {
    wrap_tensor(broadcast_burn_tensor(&a.tensor, &target_shape))
}

#[rustler::nif]
fn nif_concat_tensor(
    a: ResourceArc<TensorResource>,
    b: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let total_len = a.shape[0] + b.shape[0];
    let dev = device();
    let mut all_vals: Vec<f32> = Vec::with_capacity(total_len);
    if let BurnTensor::F32x1(inner) = &a.tensor {
        let vals: Vec<f32> = inner.to_data().into_vec().unwrap_or_default();
        all_vals.extend(vals);
    }
    if let BurnTensor::F32x1(inner) = &b.tensor {
        let vals: Vec<f32> = inner.to_data().into_vec().unwrap_or_default();
        all_vals.extend(vals);
    }
    let result = BurnTensor::F32x1(Tensor::<B, 1>::from_floats(all_vals.as_slice(), &dev));
    wrap_tensor(result)
}

