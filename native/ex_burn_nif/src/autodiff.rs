use rustler::ResourceArc;
use burn::prelude::TensorData;
use burn::tensor::{Gradients, Tensor};
use crate::{device, wrap_tensor, BurnTensor, TensorResource};
use std::cell::RefCell;

thread_local! {
    static LAST_GRADIENTS: RefCell<Option<Gradients>> = const { RefCell::new(None) };
}

#[rustler::nif]
fn nif_backward_tensor(a: ResourceArc<TensorResource>) -> rustler::Atom {
    if let BurnTensor::F32x1(t) = &a.tensor {
        if a.shape.iter().product::<usize>() == 1 {
            let grads = t.clone().backward();
            LAST_GRADIENTS.with(|g| {
                *g.borrow_mut() = Some(grads);
            });
        }
    }
    rustler::types::atom::ok()
}

#[rustler::nif]
fn nif_grad_tensor(
    tensor: ResourceArc<TensorResource>,
    _var: ResourceArc<TensorResource>,
) -> ResourceArc<TensorResource> {
    let grad_tensor = LAST_GRADIENTS.with(|grads_cell| {
        let grads_ref = grads_cell.borrow();
        let grads = grads_ref.as_ref();

        match &tensor.tensor {
            BurnTensor::F32x1(t) => match grads {
                Some(g) => match t.grad(g) {
                    Some(grad) => {
                        let data = grad.to_data();
                        let vals: Vec<f32> = data.try_into_vec::<f32>().unwrap_or_default();
                        let dev = device();
                        BurnTensor::F32x1(Tensor::<1>::from_floats(vals.as_slice(), &dev))
                    }
                    None => {
                        let dev = device();
                        let n: usize = tensor.shape.iter().product();
                        BurnTensor::F32x1(Tensor::<1>::zeros([n], &dev))
                    }
                },
                None => {
                    let dev = device();
                    let n: usize = tensor.shape.iter().product();
                    BurnTensor::F32x1(Tensor::<1>::zeros([n], &dev))
                }
            },
            BurnTensor::F32x2(t) => match grads {
                Some(g) => match t.grad(g) {
                    Some(grad) => {
                        let data = grad.to_data();
                        let vals: Vec<f32> = data.try_into_vec::<f32>().unwrap_or_default();
                        let dev = device();
                        let dims = tensor.shape.clone();
                        BurnTensor::F32x2(Tensor::<2>::from_data(
                            TensorData::new(vals, dims),
                            &dev,
                        ))
                    }
                    None => {
                        let dev = device();
                        let [rows, cols]: [usize; 2] = tensor.shape.to_vec().try_into().unwrap();
                        BurnTensor::F32x2(Tensor::<2>::zeros([rows, cols], &dev))
                    }
                },
                None => {
                    let dev = device();
                    let [rows, cols]: [usize; 2] = tensor.shape.to_vec().try_into().unwrap();
                    BurnTensor::F32x2(Tensor::<2>::zeros([rows, cols], &dev))
                }
            },
            _ => panic!("grad_tensor only supports 1D/2D f32 tensors"),
        }
    });
    wrap_tensor(grad_tensor)
}
