use rustler::{Binary, ResourceArc};
use std::borrow::Cow;

use burn::prelude::ElementConversion;
use burn::prelude::TensorData;
use burn::tensor::Tensor;

use crate::{device, B, BurnTensor, TensorResource, build_resource, make_tensor_from_bytes, tensor_to_bytes, wrap_tensor};
use crate::gpu_available_cached;

// ── Device Management ─────────────────────────────────────────────

#[rustler::nif]
fn nif_gpu_available() -> bool {
    gpu_available_cached()
}

#[rustler::nif]
fn nif_device_name() -> String {
    if gpu_available_cached() {
        #[cfg(feature = "cuda")]
        return "CUDA (NVIDIA GPU)".into();
        #[cfg(feature = "metal")]
        return "Metal (Apple GPU)".into();
        #[cfg(feature = "vulkan")]
        return "Vulkan (GPU)".into();
        #[cfg(not(any(feature = "cuda", feature = "metal", feature = "vulkan")))]
        return "NdArray (CPU)".into();
    } else {
        "NdArray (CPU)".into()
    }
}

#[rustler::nif]
fn nif_to_gpu(tensor: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    // With a GPU backend compiled in, tensors are already on the GPU device.
    // This function is a no-op when the backend is GPU, but still forces
    // evaluation (synchronization) so the data is materialized.
    let (_, _, bytes) = tensor_to_bytes(&tensor.tensor);
    let t = make_tensor_from_bytes(bytes, tensor.shape.clone(), tensor.dtype.clone());
    build_resource(t, tensor.shape.clone(), tensor.dtype.clone())
}

#[rustler::nif]
fn nif_to_cpu(tensor: ResourceArc<TensorResource>) -> ResourceArc<TensorResource> {
    // Materialize the tensor data (forces GPU→CPU transfer if on GPU),
    // then rebuild on the CPU device.
    let (_, _, bytes) = tensor_to_bytes(&tensor.tensor);

    let t = {
        // Read data back to host, then rebuild using the B backend device
        // (which may be GPU or CPU depending on compilation).
        make_tensor_from_bytes(bytes, tensor.shape.clone(), tensor.dtype.clone())
    };

    build_resource(t, tensor.shape.clone(), tensor.dtype.clone())
}

// ── Memory Management ─────────────────────────────────────────────

#[rustler::nif]
fn nif_free_tensor(_tensor: ResourceArc<TensorResource>) -> rustler::Atom {
    rustler::types::atom::ok()
}

