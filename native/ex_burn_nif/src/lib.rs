//! # ExBurn NIF
//!
//! Rust NIF bridge between Elixir and the Burn deep learning framework.
//! Supports multiple backends:
//!   - **CUDA** (NVIDIA GPUs) — via `burn/cuda` feature
//!   - **Metal** (Apple GPUs) — via `burn/metal` feature
//!   - **Vulkan** (Android/Linux/Windows) — via `burn/vulkan` feature
//!   - **NdArray** (CPU fallback) — always available
//!
//! The backend is selected at compile time via Cargo features on the `burn` crate.
//! The default feature is `cuda`.  Build with `--features metal` or
//! `--features vulkan` to target other GPUs, or `--no-default-features`
//! for CPU-only (NdArray).

use rustler::Binary;
use rustler::ResourceArc;
use std::cell::RefCell;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::OnceLock;

use burn::prelude::ElementConversion;
use burn::prelude::TensorData;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::Tensor;
use burn_autodiff::Autodiff;

mod tensor;
pub(crate) use tensor::{BurnTensor, TensorResource, tensor_to_bytes, make_f32_tensor, make_tensor_from_bytes, build_resource, wrap_tensor};
#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
use burn_ndarray::NdArray;

// ── Backend selection ─────────────────────────────────────────────
//
// The active GPU backend is chosen at compile time via Cargo features.
// Each feature gate brings in the corresponding Burn backend and device
// types.  When no GPU feature is enabled we fall back to NdArray (CPU).

/// The concrete backend type used throughout this NIF.
///
/// With the `cuda` feature this is a CUDA GPU backend.
/// With `metal` it is a Metal GPU backend.
/// With `vulkan` it is a Vulkan GPU backend.
/// With no GPU feature it falls back to NdArray (CPU).
#[cfg(feature = "cuda")]
pub(crate) type GpuBackend = burn::backend::Cuda;

#[cfg(feature = "metal")]
pub(crate) type GpuBackend = burn::backend::Metal;

#[cfg(feature = "vulkan")]
pub(crate) type GpuBackend = burn::backend::Vulkan;

#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
pub(crate) type GpuBackend = NdArray;

/// Autodiff wrapper around the GPU backend.
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
pub(crate) type B = Autodiff<GpuBackend>;

/// Autodiff wrapper around NdArray (CPU fallback).
#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
pub(crate) type B = Autodiff<NdArray>;

// ── Device ────────────────────────────────────────────────────────
// The `BackendDevice` trait abstracts over the concrete device type
// for each backend.  Each backend cfg provides its own impl so the
// rest of the code can call `device()` uniformly.

/// Trait to obtain the default device for the active backend.
trait BackendDevice {
    type Device;
    fn device() -> Self::Device;
}

#[cfg(feature = "cuda")]
impl BackendDevice for GpuBackend {
    type Device = burn::backend::cuda::CudaDevice;
    fn device() -> Self::Device {
        burn::backend::cuda::CudaDevice::default()
    }
}

#[cfg(feature = "metal")]
impl BackendDevice for GpuBackend {
    type Device = burn::backend::metal::MetalDevice;
    fn device() -> Self::Device {
        burn::backend::metal::MetalDevice::default()
    }
}

#[cfg(feature = "vulkan")]
impl BackendDevice for GpuBackend {
    type Device = burn::backend::vulkan::VulkanDevice;
    fn device() -> Self::Device {
        burn::backend::vulkan::VulkanDevice::default()
    }
}

#[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
impl BackendDevice for NdArray {
    type Device = burn_ndarray::NdArrayDevice;
    fn device() -> Self::Device {
        burn_ndarray::NdArrayDevice::default()
    }
}

/// Returns the default device for the compiled backend.
pub(crate) fn device() -> <GpuBackend as BackendDevice>::Device {
    <GpuBackend as BackendDevice>::device()
}

// ── GPU availability cache ────────────────────────────────────────

static GPU_AVAILABLE: OnceLock<bool> = OnceLock::new();

fn gpu_available_cached() -> bool {
    *GPU_AVAILABLE.get_or_init(probe_gpu_available)
}

fn probe_gpu_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        // cudarc panics (rather than erroring) when libcuda is missing,
        // which would abort the NIF. Catch the panic and report no GPU.
        let result = std::panic::catch_unwind(|| {
            use burn::backend::cuda::CudaDevice;
            // Attempt to create a tiny tensor on the CUDA device.
            // If this succeeds, CUDA is available.
            let dev = CudaDevice::default();
            let t: Tensor<Autodiff<burn::backend::Cuda>, 1> = Tensor::from_floats([0.0f32], &dev);
            // Force evaluation by reading the data
            let _ = t.to_data();
            true
        });
        result.unwrap_or(false)
    }
    #[cfg(feature = "metal")]
    {
        // Metal initialization can panic on devices without a GPU or when
        // the framework is unavailable — catch and report no GPU.
        let result = std::panic::catch_unwind(|| {
            use burn::backend::metal::MetalDevice;
            let dev = MetalDevice::default();
            let t: Tensor<Autodiff<burn::backend::Metal>, 1> = Tensor::from_floats([0.0f32], &dev);
            let _ = t.to_data();
            true
        });
        result.unwrap_or(false)
    }
    #[cfg(feature = "vulkan")]
    {
        // Vulkan initialization can panic when no compatible device or
        // loader is present — catch and report no GPU.
        let result = std::panic::catch_unwind(|| {
            use burn::backend::vulkan::VulkanDevice;
            let dev = VulkanDevice::default();
            let t: Tensor<Autodiff<burn::backend::Vulkan>, 1> = Tensor::from_floats([0.0f32], &dev);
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
pub(crate) use creation::*;
pub(crate) use elementwise::*;
pub(crate) use reductions::*;
pub(crate) use linalg::*;
pub(crate) use shape_ops::*;
pub(crate) use device_ops::*;
pub(crate) use autodiff::*;
pub(crate) use nn::*;

// ═══════════════════════════════════════════════════════════════════
// NIF init
// ═══════════════════════════════════════════════════════════════════

rustler::init!("Elixir.ExBurn.Nif");
