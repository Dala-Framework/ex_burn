use rustler::{Binary, ResourceArc};
use std::borrow::Cow;

use burn::prelude::ElementConversion;
use burn::prelude::TensorData;
use burn::tensor::Tensor;

use crate::{device, B, BurnTensor, TensorResource, build_resource, make_tensor_from_bytes, tensor_to_bytes, wrap_tensor};
use burn::tensor::backend::AutodiffBackend;
// ── Neural Network Operations ─────────────────────────────────────

#[rustler::nif]
fn nif_softmax_tensor(a: ResourceArc<TensorResource>, dim: i64) -> ResourceArc<TensorResource> {
    let dim = if dim < 0 {
        a.shape.len().saturating_sub(1)
    } else {
        dim as usize
    };
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let max_val = t.clone().max();
            let shifted = t.clone() - max_val;
            let exp_vals = shifted.clone().exp();
            let sum_exp = exp_vals.clone().sum();
            BurnTensor::F32x1(exp_vals / sum_exp)
        }
        BurnTensor::F32x2(t) => {
            let max_val = t.clone().max_dim(dim);
            let shifted = t.clone() - max_val;
            let exp_vals = shifted.clone().exp();
            let sum_exp = exp_vals.clone().sum_dim(dim);
            BurnTensor::F32x2(exp_vals / sum_exp)
        }
        _ => panic!("softmax only supports f32 tensors"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_layer_norm_tensor(
    a: ResourceArc<TensorResource>,
    dim: i64,
    eps: f64,
) -> ResourceArc<TensorResource> {
    let eps = eps as f32;
    let result = match &a.tensor {
        BurnTensor::F32x2(t) => {
            let norm_dim = if dim < 0 {
                a.shape.len().saturating_sub(1)
            } else {
                dim as usize
            };
            let mean = t.clone().mean_dim(norm_dim);
            let shifted = t.clone() - mean;
            let var = shifted.clone().powf_scalar(2.0_f32).mean_dim(norm_dim);
            let normalized = shifted / (var + eps).sqrt();
            BurnTensor::F32x2(normalized)
        }
        BurnTensor::F32x1(t) => {
            let mean = t.clone().mean();
            let shifted = t.clone() - mean;
            let var = shifted.clone().powf_scalar(2.0_f32).mean();
            let normalized = shifted / (var + eps).sqrt();
            BurnTensor::F32x1(normalized)
        }
        _ => panic!("layer_norm only supports 1D/2D f32 tensors"),
    };
    wrap_tensor(result)
}


// ── Loss Functions ──────────────────────────────────────────────

#[rustler::nif]
fn nif_cross_entropy_loss(
    pred: ResourceArc<TensorResource>,
    target: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&pred.tensor, &target.tensor) {
        (BurnTensor::F32x2(logits), BurnTensor::F32x2(targets)) => {
            let max_val = logits.clone().max_dim(1);
            let shifted = logits.clone() - max_val;
            let exp_vals = shifted.clone().exp();
            let sum_exp = exp_vals.clone().sum_dim(1);
            let log_sum_exp = sum_exp.log();
            let log_probs = shifted - log_sum_exp;
            let batch_size = log_probs.shape().dims::<2>()[0];
            let nll = -(targets.clone() * log_probs).sum() / (batch_size as f32);
            let dev = device();
            BurnTensor::F32x1(Tensor::<B, 1>::from_floats(
                [nll.into_scalar().elem::<f32>()],
                &dev,
            ))
        }
        (BurnTensor::F32x1(logits), BurnTensor::F32x1(targets)) => {
            let max_val = logits.clone().max();
            let shifted = logits.clone() - max_val;
            let exp_vals = shifted.clone().exp();
            let sum_exp = exp_vals.clone().sum();
            let log_sum_exp = sum_exp.log();
            let log_probs = shifted - log_sum_exp;
            let nll = -(targets.clone() * log_probs).sum();
            let dev = device();
            BurnTensor::F32x1(Tensor::<B, 1>::from_floats(
                [nll.into_scalar().elem::<f32>()],
                &dev,
            ))
        }
        _ => panic!("cross_entropy_loss: unsupported tensor shapes"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_mse_loss(
    pred: ResourceArc<TensorResource>,
    target: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&pred.tensor, &target.tensor) {
        (BurnTensor::F32x1(p), BurnTensor::F32x1(t)) => {
            let diff = p.clone() - t.clone();
            let squared = diff.clone() * diff;
            let mse = squared.mean();
            let dev = device();
            BurnTensor::F32x1(Tensor::<B, 1>::from_floats(
                [mse.into_scalar().elem::<f32>()],
                &dev,
            ))
        }
        (BurnTensor::F32x2(p), BurnTensor::F32x2(t)) => {
            let diff = p.clone() - t.clone();
            let squared = diff.clone() * diff;
            let mse = squared.mean();
            let dev = device();
            BurnTensor::F32x1(Tensor::<B, 1>::from_floats(
                [mse.into_scalar().elem::<f32>()],
                &dev,
            ))
        }
        _ => panic!("mse_loss: unsupported tensor shapes"),
    };
    wrap_tensor(result)
}

// ── Regularization ──────────────────────────────────────────────

#[rustler::nif]
fn nif_dropout(tensor: ResourceArc<TensorResource>, prob: f64) -> ResourceArc<TensorResource> {
    let prob = prob as f32;
    let scale = 1.0 / (1.0 - prob);
    let dev = device();

    let result = match &tensor.tensor {
        BurnTensor::F32x2(t) => {
            let dims = t.shape().dims::<2>();
            let total = dims[0] * dims[1];
            let vals: Vec<f32> = (0..total)
                .map(|_| {
                    let r: f32 = rand::random();
                    if r > prob {
                        scale
                    } else {
                        0.0
                    }
                })
                .collect();
            let mask = Tensor::<B, 2>::from_data(TensorData::new(vals, dims.to_vec()), &device());
            BurnTensor::F32x2(t.clone() * mask)
        }
        BurnTensor::F32x1(t) => {
            let dims = t.shape().dims::<1>();
            let total = dims[0];
            let vals: Vec<f32> = (0..total)
                .map(|_| {
                    let r: f32 = rand::random();
                    if r > prob {
                        scale
                    } else {
                        0.0
                    }
                })
                .collect();
            let mask = Tensor::<B, 1>::from_floats(vals.as_slice(), &dev);
            BurnTensor::F32x1(t.clone() * mask)
        }
        _ => panic!("dropout: unsupported tensor type"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn debug_nif_count() -> i32 {
    rustler::codegen_runtime::inventory::iter::<rustler::Nif>().count() as i32
}
