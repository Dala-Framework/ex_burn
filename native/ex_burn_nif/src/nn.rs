use rustler::ResourceArc;

use burn::prelude::TensorData;
use burn::tensor::Tensor;

use crate::{device, BurnTensor, TensorResource, wrap_tensor};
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
            let batch_size = log_probs.dims()[0];
            let nll = -(targets.clone() * log_probs).sum() / (batch_size as f32);
            let dev = device();
            BurnTensor::F32x1(Tensor::<1>::from_floats(
                [nll.into_scalar::<f32>()],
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
            BurnTensor::F32x1(Tensor::<1>::from_floats(
                [nll.into_scalar::<f32>()],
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
            BurnTensor::F32x1(Tensor::<1>::from_floats(
                [mse.into_scalar::<f32>()],
                &dev,
            ))
        }
        (BurnTensor::F32x2(p), BurnTensor::F32x2(t)) => {
            let diff = p.clone() - t.clone();
            let squared = diff.clone() * diff;
            let mse = squared.mean();
            let dev = device();
            BurnTensor::F32x1(Tensor::<1>::from_floats(
                [mse.into_scalar::<f32>()],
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
            let mask = Tensor::<2>::from_data(TensorData::new(vals, dims.to_vec()), &device());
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
            let mask = Tensor::<1>::from_floats(vals.as_slice(), &dev);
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

// ── Extended Loss / Distance Ops (Burn 0.22.x scope A/B2.2) ─────

#[rustler::nif]
fn nif_cosine_similarity(a: ResourceArc<TensorResource>, b: ResourceArc<TensorResource>, dim: i64, eps: f64) -> ResourceArc<TensorResource> {
    let eps = eps as f32;
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => {
            let dim = if dim < 0 { 1usize } else { dim as usize };
            let dot = (t1.clone() * t2.clone()).sum_dim(dim);
            let n1 = t1.clone().powf_scalar(2.0).sum_dim(dim).sqrt();
            let n2 = t2.clone().powf_scalar(2.0).sum_dim(dim).sqrt();
            BurnTensor::F32x2(dot / (n1 * n2 + eps))
        }
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => {
            let dot = (t1.clone() * t2.clone()).sum();
            let n1 = t1.clone().powf_scalar(2.0).sum().sqrt();
            let n2 = t2.clone().powf_scalar(2.0).sum().sqrt();
            BurnTensor::F32x1(dot / (n1 * n2 + eps))
        }
        _ => panic!("cosine_similarity: unsupported tensor shapes"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_pairwise_distance(a: ResourceArc<TensorResource>, b: ResourceArc<TensorResource>, p: f64, eps: f64, keepdim: bool) -> ResourceArc<TensorResource> {
    let p = p as f32;
    let eps = eps as f32;
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => {
            let diff = (t1.clone() - t2.clone()).abs() + eps;
            let powered = diff.powf_scalar(p).sum_dim(1);
            let dist = powered.powf_scalar(1.0 / p);
            if keepdim {
                BurnTensor::F32x2(dist)
            } else {
                let batch = dist.dims()[0];
                BurnTensor::F32x1(dist.reshape([batch]))
            }
        }
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => {
            let diff = (t1.clone() - t2.clone()).abs() + eps;
            let dist = diff.powf_scalar(p).sum().powf_scalar(1.0 / p);
            BurnTensor::F32x1(dist)
        }
        _ => panic!("pairwise_distance: unsupported tensor shapes"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_triplet_margin_loss(anchor: ResourceArc<TensorResource>, positive: ResourceArc<TensorResource>, negative: ResourceArc<TensorResource>, margin: f64, p: f64, eps: f64) -> ResourceArc<TensorResource> {
    let margin = margin as f32;
    let p = p as f32;
    let eps = eps as f32;
    let result = match (&anchor.tensor, &positive.tensor, &negative.tensor) {
        (BurnTensor::F32x2(a), BurnTensor::F32x2(pos), BurnTensor::F32x2(neg)) => {
            let d_ap = ((a.clone() - pos.clone()).abs() + eps).powf_scalar(p).sum_dim(1).powf_scalar(1.0 / p);
            let d_an = ((a.clone() - neg.clone()).abs() + eps).powf_scalar(p).sum_dim(1).powf_scalar(1.0 / p);
            let loss = (d_ap - d_an + margin).clamp_min(0.0).mean();
            let dev = device();
            BurnTensor::F32x1(Tensor::<1>::from_floats([loss.into_scalar::<f32>()], &dev))
        }
        _ => panic!("triplet_margin_loss: unsupported tensor shapes"),
    };
    wrap_tensor(result)
}
