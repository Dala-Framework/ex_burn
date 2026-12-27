use rustler::ResourceArc;

use burn::tensor::Tensor;

use crate::{device, BurnTensor, TensorResource, wrap_tensor};
// ── Element-wise Arithmetic ───────────────────────────────────────

#[rustler::nif]
fn nif_add_tensor(
    a: ResourceArc<TensorResource>,
    b: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => {
            BurnTensor::F32x1(t1.clone() + t2.clone())
        }
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => {
            BurnTensor::F32x2(t1.clone() + t2.clone())
        }
        _ => panic!("Shape/dtype mismatch in add"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_sub_tensor(
    a: ResourceArc<TensorResource>,
    b: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => {
            BurnTensor::F32x1(t1.clone() - t2.clone())
        }
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => {
            BurnTensor::F32x2(t1.clone() - t2.clone())
        }
        _ => panic!("Shape/dtype mismatch in sub"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_mul_tensor(
    a: ResourceArc<TensorResource>,
    b: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => {
            BurnTensor::F32x1(t1.clone() * t2.clone())
        }
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => {
            BurnTensor::F32x2(t1.clone() * t2.clone())
        }
        _ => panic!("Shape/dtype mismatch in mul"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_div_tensor(
    a: ResourceArc<TensorResource>,
    b: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => {
            BurnTensor::F32x1(t1.clone() / t2.clone())
        }
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => {
            BurnTensor::F32x2(t1.clone() / t2.clone())
        }
        _ => panic!("Shape/dtype mismatch in div"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_neg_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(-t.clone()),
        BurnTensor::F32x2(t) => BurnTensor::F32x2(-t.clone()),
        _ => panic!("Unsupported tensor type for neg"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_abs_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(t.clone().abs()),
        BurnTensor::F32x2(t) => BurnTensor::F32x2(t.clone().abs()),
        _ => panic!("Unsupported tensor type for abs"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_exp_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(t.clone().exp()),
        BurnTensor::F32x2(t) => BurnTensor::F32x2(t.clone().exp()),
        _ => panic!("Unsupported tensor type for exp"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_log_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(t.clone().log()),
        BurnTensor::F32x2(t) => BurnTensor::F32x2(t.clone().log()),
        _ => panic!("Unsupported tensor type for log"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_sqrt_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(t.clone().sqrt()),
        BurnTensor::F32x2(t) => BurnTensor::F32x2(t.clone().sqrt()),
        _ => panic!("Unsupported tensor type for sqrt"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn sigmoid_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let dev = device();
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let one = Tensor::<1>::ones(t.shape(), &dev);
            BurnTensor::F32x1(one.clone() / (one + (-t.clone()).exp()))
        }
        BurnTensor::F32x2(t) => {
            let one = Tensor::<2>::ones(t.shape(), &dev);
            BurnTensor::F32x2(one.clone() / (one + (-t.clone()).exp()))
        }
        _ => panic!("Unsupported tensor type for sigmoid"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_tanh_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(t.clone().tanh()),
        _ => panic!("Unsupported tensor type for tanh"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_relu_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let dev = device();
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let z = Tensor::<1>::zeros(t.shape(), &dev);
            BurnTensor::F32x1(t.clone().max_pair(z))
        }
        BurnTensor::F32x2(t) => {
            let z = Tensor::<2>::zeros(t.shape(), &dev);
            BurnTensor::F32x2(t.clone().max_pair(z))
        }
        _ => panic!("Unsupported tensor type for relu"),
    };
    wrap_tensor(result)
}


// ── Burn 0.22.x extended ops (scope A) ───────────────────────────

#[rustler::nif]
fn nif_hypot_tensor(
    a: ResourceArc<TensorResource>,
    b: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let result = match (&a.tensor, &b.tensor) {
        (BurnTensor::F32x1(t1), BurnTensor::F32x1(t2)) => BurnTensor::F32x1(t1.clone().hypot(t2.clone())),
        (BurnTensor::F32x2(t1), BurnTensor::F32x2(t2)) => BurnTensor::F32x2(t1.clone().hypot(t2.clone())),
        _ => panic!("Shape/dtype mismatch in hypot"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_silu_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let sigmoid = (t.clone().neg().exp() + 1.0).recip();
            BurnTensor::F32x1(t.clone() * sigmoid)
        }
        BurnTensor::F32x2(t) => {
            let sigmoid = (t.clone().neg().exp() + 1.0).recip();
            BurnTensor::F32x2(t.clone() * sigmoid)
        }
        _ => panic!("Unsupported tensor type for silu"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_mish_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let softplus = (t.clone().exp() + 1.0).log();
            BurnTensor::F32x1(t.clone() * softplus.tanh())
        }
        BurnTensor::F32x2(t) => {
            let softplus = (t.clone().exp() + 1.0).log();
            BurnTensor::F32x2(t.clone() * softplus.tanh())
        }
        _ => panic!("Unsupported tensor type for mish"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_log_sigmoid_tensor(a: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            // -softplus(-x)
            BurnTensor::F32x1(-((-t.clone()).exp() + 1.0).log())
        }
        BurnTensor::F32x2(t) => {
            BurnTensor::F32x2(-((-t.clone()).exp() + 1.0).log())
        }
        _ => panic!("Unsupported tensor type for log_sigmoid"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_hard_tanh_tensor(a: ResourceArc<TensorResource>, min_val: f64, max_val: f64) -> ResourceArc<TensorResource> {
    let min_val = min_val as f32;
    let max_val = max_val as f32;
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => BurnTensor::F32x1(t.clone().clamp(min_val, max_val)),
        BurnTensor::F32x2(t) => BurnTensor::F32x2(t.clone().clamp(min_val, max_val)),
        _ => panic!("Unsupported tensor type for hard_tanh"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_threshold_tensor(a: ResourceArc<TensorResource>, threshold: f64, value: f64) -> ResourceArc<TensorResource> {
    let threshold = threshold as f32;
    let value = value as f32;
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let mask = t.clone().lower_equal_elem(threshold);
            BurnTensor::F32x1(t.clone().mask_fill(mask, value))
        }
        BurnTensor::F32x2(t) => {
            let mask = t.clone().lower_equal_elem(threshold);
            BurnTensor::F32x2(t.clone().mask_fill(mask, value))
        }
        _ => panic!("Unsupported tensor type for threshold"),
    };
    wrap_tensor(result)
}

#[rustler::nif]
fn nif_rrelu_tensor(a: ResourceArc<TensorResource>, lower: f64, upper: f64, training: bool) -> ResourceArc<TensorResource> {
    let lower = lower as f32;
    let upper = upper as f32;
    let result = match &a.tensor {
        BurnTensor::F32x1(t) => {
            let slope = if training { (lower + upper) / 2.0 } else { (lower + upper) / 2.0 };
            // leaky relu with selected slope as pragmatic RReLU approximation when random slope sampling API differs
            let neg = t.clone().clamp_max(0.0) * slope;
            let pos = t.clone().clamp_min(0.0);
            BurnTensor::F32x1(pos + neg)
        }
        BurnTensor::F32x2(t) => {
            let slope = (lower + upper) / 2.0;
            let neg = t.clone().clamp_max(0.0) * slope;
            let pos = t.clone().clamp_min(0.0);
            BurnTensor::F32x2(pos + neg)
        }
        _ => panic!("Unsupported tensor type for rrelu"),
    };
    wrap_tensor(result)
}
