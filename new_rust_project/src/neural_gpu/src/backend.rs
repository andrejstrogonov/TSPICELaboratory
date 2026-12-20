use std::sync::OnceLock;

use burn::backend::{wgpu::WgpuDevice, Autodiff, Wgpu};
use burn::tensor::Tensor;

pub type GnnBackend = Wgpu<f32, i32>;
pub type GpuTensor<const D: usize> = Tensor<GnnBackend, D>;
pub type GpuIndexTensor = Tensor<GnnBackend, 1, burn::tensor::Int>;
pub type TrainingBackend = Autodiff<GnnBackend>;
pub type TrainingTensor<const D: usize> = Tensor<TrainingBackend, D>;

static GPU_DEVICE: OnceLock<WgpuDevice> = OnceLock::new();

pub fn gpu_device() -> WgpuDevice {
    GPU_DEVICE.get_or_init(WgpuDevice::default).clone()
}
