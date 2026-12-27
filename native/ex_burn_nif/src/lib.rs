//! # ExBurn NIF
//!
//! Rust NIF bridge between Elixir and the Burn deep learning framework.
//! Supports multiple backends:
//!   - **CUDA** (NVIDIA GPUs) — via `burn/cuda` feature
//!   - **Metal** (Apple GPUs) — via `burn/metal` feature
//!   - **Vulkan** (Android/Linux/Windows) — via `burn/vulkan` feature
//!   - **NdArray** (CPU fallback) — always available
//!
//! Backend selection is compile-time via Cargo features. Runtime device
//! selection uses Burn 0.22 device APIs.

use std::sync::OnceLock;

use burn::tensor::Device;

mod tensor;
pub(crate) use tensor::{
    build_resource, make_tensor_from_bytes, tensor_to_bytes, wrap_tensor,
    BurnTensor, TensorResource,
};

// ── Device ────────────────────────────────────────────────────────

/// Returns the default device for the compiled backend, with autodiff enabled.
pub(crate) fn device() -> Device {
    base_device().autodiff()
}

/// Returns the default device for the compiled backend (without forcing autodiff).
pub(crate) fn base_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        return Device::cuda(0);
    }
    #[cfg(feature = "metal")]
    {
        return Device::metal(0);
    }
    #[cfg(feature = "vulkan")]
    {
        return Device::vulkan(0);
    }
    #[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
    {
        Device::default()
    }
}

// ── GPU availability cache ────────────────────────────────────────

static GPU_AVAILABLE: OnceLock<bool> = OnceLock::new();

fn gpu_available_cached() -> bool {
    *GPU_AVAILABLE.get_or_init(probe_gpu_available)
}

fn probe_gpu_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        let result = std::panic::catch_unwind(|| {
            let dev = Device::cuda(0);
            let t: Tensor<1> = Tensor::from_floats([0.0f32], &dev);
            let _ = t.to_data();
            true
        });
        result.unwrap_or(false)
    }
    #[cfg(feature = "metal")]
    {
        let result = std::panic::catch_unwind(|| {
            let dev = Device::metal(0);
            let t: Tensor<1> = Tensor::from_floats([0.0f32], &dev);
            let _ = t.to_data();
            true
        });
        result.unwrap_or(false)
    }
    #[cfg(feature = "vulkan")]
    {
        let result = std::panic::catch_unwind(|| {
            let dev = Device::vulkan(0);
            let t: Tensor<1> = Tensor::from_floats([0.0f32], &dev);
            let _ = t.to_data();
            true
        });
        result.unwrap_or(false)
    }
    #[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
    {
        false
    }
}

// ═══════════════════════════════════════════════════════════════════
// NIF Functions
// ═══════════════════════════════════════════════════════════════════

mod creation;
mod elementwise;
mod reductions;
mod linalg;
mod shape_ops;
mod device_ops;
mod autodiff;
mod nn;

// Keep NIF names/signatures stable by re-exporting module functions.

rustler::init!("Elixir.ExBurn.Nif");
