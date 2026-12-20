//! Нативная Rust-реализация нейросетевых суррогатов TSPICE (порт `src/networks/`).
//!
//! Содержит три физических U-Net (`poisson`, `magnetostatic`, `carriers`):
//! генерацию детерминированной синтетики, прямой/обратный проход, обучение
//! (AdamW), инференс, warm start для физического решателя и сохранение
//! чекпоинтов в собственном бинарном формате. Никаких Python/PyTorch зависимостей
//! в рантайме нет.

use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use burn::tensor::module::{conv2d as burn_conv2d, conv_transpose2d, max_pool2d};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::TensorData;
use crate::backend::{gpu_device, GpuTensor, TrainingBackend, TrainingTensor};

// ============================================================================
// Описание моделей
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurrogateKind {
    Poisson,
    Magnetostatic,
    Carriers,
}

impl SurrogateKind {
    pub const ALL: [SurrogateKind; 3] = [
        SurrogateKind::Poisson,
        SurrogateKind::Magnetostatic,
        SurrogateKind::Carriers,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            SurrogateKind::Poisson => "poisson",
            SurrogateKind::Magnetostatic => "magnetostatic",
            SurrogateKind::Carriers => "carriers",
        }
    }

    pub fn from_str_id(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "poisson" => Some(SurrogateKind::Poisson),
            "magnetostatic" => Some(SurrogateKind::Magnetostatic),
            "carriers" => Some(SurrogateKind::Carriers),
            _ => None,
        }
    }

    pub fn spec(&self) -> ModelSpec {
        match self {
            SurrogateKind::Poisson => ModelSpec {
                kind: *self,
                name: "poisson",
                in_channels: 3,
                out_channels: 1,
                input_names: &["eps_norm", "psi_boundary", "boundary_mask"],
                output_names: &["potential_V"],
                description: "Электростатический потенциал с переменным диэлектриком",
            },
            SurrogateKind::Magnetostatic => ModelSpec {
                kind: *self,
                name: "magnetostatic",
                in_channels: 3,
                out_channels: 1,
                input_names: &["conductor", "psi_boundary", "J_z"],
                output_names: &["Az_norm"],
                description: "Магнитный векторный потенциал Az (скалярное приближение)",
            },
            SurrogateKind::Carriers => ModelSpec {
                kind: *self,
                name: "carriers",
                in_channels: 4,
                out_channels: 2,
                input_names: &["N_D_log", "N_A_log", "psi", "semiconductor_mask"],
                output_names: &["log10_n_div8", "log10_p_div8"],
                description: "Концентрации электронов и дырок (log10 / 8)",
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub kind: SurrogateKind,
    pub name: &'static str,
    pub in_channels: usize,
    pub out_channels: usize,
    pub input_names: &'static [&'static str],
    pub output_names: &'static [&'static str],
    pub description: &'static str,
}

pub fn model_spec(name: &str) -> Option<ModelSpec> {
    SurrogateKind::from_str_id(name).map(|k| k.spec())
}

pub fn all_model_specs() -> Vec<ModelSpec> {
    SurrogateKind::ALL.iter().map(|k| k.spec()).collect()
}

// ============================================================================
// Тензор NCHW
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor4 {
    pub n: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Tensor4 {
    pub fn zeros(n: usize, c: usize, h: usize, w: usize) -> Self {
        Self {
            n,
            c,
            h,
            w,
            data: vec![0.0; n * c * h * w],
        }
    }

    pub fn from_vec(data: Vec<f32>, n: usize, c: usize, h: usize, w: usize) -> Result<Self, String> {
        if data.len() != n * c * h * w {
            return Err(format!(
                "Tensor4: ожидалось {} элементов (N={}, C={}, H={}, W={}), получено {}",
                n * c * h * w,
                n,
                c,
                h,
                w,
                data.len()
            ));
        }
        Ok(Self { n, c, h, w, data })
    }

    pub fn shape(&self) -> [usize; 4] {
        [self.n, self.c, self.h, self.w]
    }

    #[inline]
    pub fn idx(&self, ni: usize, c: usize, y: usize, x: usize) -> usize {
        ((ni * self.c + c) * self.h + y) * self.w + x
    }

    #[inline]
    pub fn get(&self, ni: usize, c: usize, y: usize, x: usize) -> f32 {
        self.data[self.idx(ni, c, y, x)]
    }

    #[inline]
    pub fn set(&mut self, ni: usize, c: usize, y: usize, x: usize, value: f32) {
        let idx = self.idx(ni, c, y, x);
        self.data[idx] = value;
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn map(&self, mut f: impl FnMut(f32) -> f32) -> Self {
        Self {
            data: self.data.iter().map(|&v| f(v)).collect(),
            ..self.clone()
        }
    }

    pub fn slice_sample(&self, start: usize, count: usize) -> Self {
        let per_sample = self.c * self.h * self.w;
        let begin = start * per_sample;
        let end = (start + count).min(self.n) * per_sample;
        Self {
            n: count.min(self.n - start),
            c: self.c,
            h: self.h,
            w: self.w,
            data: self.data[begin..end].to_vec(),
        }
    }

    pub fn channel_stats(&self) -> Vec<(f32, f32, f32)> {
        let mut stats = Vec::with_capacity(self.c);
        let spatial = self.n * self.h * self.w;
        for c in 0..self.c {
            let mut sum = 0.0f64;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for ni in 0..self.n {
                for y in 0..self.h {
                    for x in 0..self.w {
                        let v = self.get(ni, c, y, x);
                        sum += v as f64;
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }
            }
            stats.push((
                if spatial > 0 { (sum / spatial as f64) as f32 } else { 0.0 },
                min_v,
                max_v,
            ));
        }
        stats
    }
}

// ============================================================================
// Детерминированный ГПСЧ (без внешних зависимостей)
// ============================================================================

#[derive(Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1,
        }
    }

    fn next_u32(&mut self) -> u32 {
        // xorshift64*
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D)) >> 32) as u32
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u32() as f64) / (u32::MAX as f64 + 1.0)
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    fn range_usize(&mut self, low: usize, high: usize) -> usize {
        if high <= low {
            return low;
        }
        low + (self.next_u32() as usize) % (high - low)
    }

}

// ============================================================================
// Слои: Conv2d, BatchNorm2d, SiLU, MaxPool2d, ConvTranspose2d
// ============================================================================

#[derive(Clone, Debug)]
struct Conv2d {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    padding: usize,
    use_bias: bool,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv2d {
    fn new(in_c: usize, out_c: usize, k: usize, stride: usize, padding: usize, use_bias: bool, rng: &mut Rng) -> Self {
        let fan_in = (in_c * k * k) as f32;
        let bound = (6.0 / fan_in.max(1.0)).sqrt();
        let count = out_c * in_c * k * k;
        let weight = (0..count).map(|_| rng.uniform(-bound as f64, bound as f64) as f32).collect();
        Self {
            in_c,
            out_c,
            k,
            stride,
            padding,
            use_bias,
            weight,
            bias: vec![0.0; out_c],
        }
    }

    fn push_weights(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.weight);
        out.extend_from_slice(&self.bias);
    }

    fn load_weights(&mut self, data: &[f32], cursor: &mut usize) -> Result<(), String> {
        for target in [&mut self.weight, &mut self.bias] {
            let end = *cursor + target.len();
            if end > data.len() {
                return Err("Чекпоинт U-Net обрезан (Conv2d)".to_string());
            }
            target.copy_from_slice(&data[*cursor..end]);
            *cursor = end;
        }
        Ok(())
    }

    fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }
}

#[derive(Clone, Debug)]
struct Bn2d {
    c: usize,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
}

impl Bn2d {
    fn new(c: usize) -> Self {
        Self {
            c,
            gamma: vec![1.0; c],
            beta: vec![0.0; c],
            running_mean: vec![0.0; c],
            running_var: vec![1.0; c],
        }
    }

    fn push_weights(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.gamma);
        out.extend_from_slice(&self.beta);
        out.extend_from_slice(&self.running_mean);
        out.extend_from_slice(&self.running_var);
    }

    fn load_weights(&mut self, data: &[f32], cursor: &mut usize) -> Result<(), String> {
        for target in [
            &mut self.gamma,
            &mut self.beta,
            &mut self.running_mean,
            &mut self.running_var,
        ] {
            let end = *cursor + target.len();
            if end > data.len() {
                return Err("Чекпоинт U-Net обрезан (BatchNorm2d)".to_string());
            }
            target.copy_from_slice(&data[*cursor..end]);
            *cursor = end;
        }
        Ok(())
    }

    fn param_count(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }
}

#[derive(Clone, Debug)]
struct ConvBlock {
    conv1: Conv2d,
    bn1: Bn2d,
    conv2: Conv2d,
    bn2: Bn2d,
}

impl ConvBlock {
    fn new(in_c: usize, out_c: usize, rng: &mut Rng) -> Self {
        Self {
            conv1: Conv2d::new(in_c, out_c, 3, 1, 1, false, rng),
            bn1: Bn2d::new(out_c),
            conv2: Conv2d::new(out_c, out_c, 3, 1, 1, false, rng),
            bn2: Bn2d::new(out_c),
        }
    }

    fn push_weights(&self, out: &mut Vec<f32>) {
        self.conv1.push_weights(out);
        self.bn1.push_weights(out);
        self.conv2.push_weights(out);
        self.bn2.push_weights(out);
    }

    fn load_weights(&mut self, data: &[f32], cursor: &mut usize) -> Result<(), String> {
        self.conv1.load_weights(data, cursor)?;
        self.bn1.load_weights(data, cursor)?;
        self.conv2.load_weights(data, cursor)?;
        self.bn2.load_weights(data, cursor)?;
        Ok(())
    }

    fn param_count(&self) -> usize {
        self.conv1.param_count()
            + self.bn1.param_count()
            + self.conv2.param_count()
            + self.bn2.param_count()
    }
}

#[derive(Clone, Debug)]
struct ConvTranspose2d {
    out_c: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl ConvTranspose2d {
    fn new(in_c: usize, out_c: usize, rng: &mut Rng) -> Self {
        let fan_in = (in_c * 4) as f32;
        let bound = (6.0 / fan_in.max(1.0)).sqrt();
        let count = in_c * out_c * 4;
        let weight = (0..count).map(|_| rng.uniform(-bound as f64, bound as f64) as f32).collect();
        Self {
            out_c,
            weight,
            bias: vec![0.0; out_c],
        }
    }

    fn push_weights(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.weight);
        out.extend_from_slice(&self.bias);
    }

    fn load_weights(&mut self, data: &[f32], cursor: &mut usize) -> Result<(), String> {
        for target in [&mut self.weight, &mut self.bias] {
            let end = *cursor + target.len();
            if end > data.len() {
                return Err("Чекпоинт U-Net обрезан (ConvTranspose2d)".to_string());
            }
            target.copy_from_slice(&data[*cursor..end]);
            *cursor = end;
        }
        Ok(())
    }

    fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }
}

// ============================================================================
// U-Net
// ============================================================================

#[derive(Clone, Debug)]
pub struct UnetModel {
    kind: SurrogateKind,
    in_channels: usize,
    out_channels: usize,
    base_channels: usize,
    enc1: ConvBlock,
    enc2: ConvBlock,
    bottleneck: ConvBlock,
    up2: ConvTranspose2d,
    dec2: ConvBlock,
    up1: ConvTranspose2d,
    dec1: ConvBlock,
    head: Conv2d,
}

fn gpu_parameter<const D: usize>(
    values: &[f32],
    shape: [usize; D],
    device: &burn::backend::wgpu::WgpuDevice,
    trainable: bool,
) -> TrainingTensor<D> {
    let tensor = TrainingTensor::from_data(TensorData::new(values.to_vec(), shape), device);
    if trainable {
        tensor.require_grad()
    } else {
        tensor
    }
}

struct GpuConv2d {
    weight: TrainingTensor<4>,
    bias: Option<TrainingTensor<1>>,
    first_moment_weight: Option<GpuTensor<4>>,
    second_moment_weight: Option<GpuTensor<4>>,
    first_moment_bias: Option<GpuTensor<1>>,
    second_moment_bias: Option<GpuTensor<1>>,
    stride: usize,
    padding: usize,
}

impl GpuConv2d {
    fn from_layer(
        layer: &Conv2d,
        device: &burn::backend::wgpu::WgpuDevice,
        trainable: bool,
    ) -> Self {
        Self {
            weight: gpu_parameter(
                &layer.weight,
                [layer.out_c, layer.in_c, layer.k, layer.k],
                device,
                trainable,
            ),
            bias: layer.use_bias.then(|| {
                gpu_parameter(&layer.bias, [layer.out_c], device, trainable)
            }),
            first_moment_weight: None,
            second_moment_weight: None,
            first_moment_bias: None,
            second_moment_bias: None,
            stride: layer.stride,
            padding: layer.padding,
        }
    }
}

struct GpuBatchNorm {
    gamma: TrainingTensor<4>,
    beta: TrainingTensor<4>,
    first_moment_gamma: Option<GpuTensor<4>>,
    second_moment_gamma: Option<GpuTensor<4>>,
    first_moment_beta: Option<GpuTensor<4>>,
    second_moment_beta: Option<GpuTensor<4>>,
    running_mean: GpuTensor<4>,
    running_var: GpuTensor<4>,
}

impl GpuBatchNorm {
    fn from_layer(
        layer: &Bn2d,
        device: &burn::backend::wgpu::WgpuDevice,
        trainable: bool,
    ) -> Self {
        Self {
            gamma: gpu_parameter(
                &layer.gamma,
                [1, layer.c, 1, 1],
                device,
                trainable,
            ),
            beta: gpu_parameter(
                &layer.beta,
                [1, layer.c, 1, 1],
                device,
                trainable,
            ),
            first_moment_gamma: None,
            second_moment_gamma: None,
            first_moment_beta: None,
            second_moment_beta: None,
            running_mean: GpuTensor::from_data(
                TensorData::new(layer.running_mean.clone(), [1, layer.c, 1, 1]),
                device,
            ),
            running_var: GpuTensor::from_data(
                TensorData::new(layer.running_var.clone(), [1, layer.c, 1, 1]),
                device,
            ),
        }
    }
}

struct GpuConvBlock {
    conv1: GpuConv2d,
    bn1: GpuBatchNorm,
    conv2: GpuConv2d,
    bn2: GpuBatchNorm,
}

impl GpuConvBlock {
    fn from_layer(
        layer: &ConvBlock,
        device: &burn::backend::wgpu::WgpuDevice,
        trainable: bool,
    ) -> Self {
        Self {
            conv1: GpuConv2d::from_layer(&layer.conv1, device, trainable),
            bn1: GpuBatchNorm::from_layer(&layer.bn1, device, trainable),
            conv2: GpuConv2d::from_layer(&layer.conv2, device, trainable),
            bn2: GpuBatchNorm::from_layer(&layer.bn2, device, trainable),
        }
    }
}

struct GpuConvTranspose2d {
    weight: TrainingTensor<4>,
    bias: TrainingTensor<1>,
    first_moment_weight: Option<GpuTensor<4>>,
    second_moment_weight: Option<GpuTensor<4>>,
    first_moment_bias: Option<GpuTensor<1>>,
    second_moment_bias: Option<GpuTensor<1>>,
}

impl GpuConvTranspose2d {
    fn from_layer(
        layer: &ConvTranspose2d,
        in_channels: usize,
        device: &burn::backend::wgpu::WgpuDevice,
        trainable: bool,
    ) -> Self {
        Self {
            weight: gpu_parameter(
                &layer.weight,
                [in_channels, layer.out_c, 2, 2],
                device,
                trainable,
            ),
            bias: gpu_parameter(&layer.bias, [layer.out_c], device, trainable),
            first_moment_weight: None,
            second_moment_weight: None,
            first_moment_bias: None,
            second_moment_bias: None,
        }
    }
}

struct GpuUnetParams {
    enc1: GpuConvBlock,
    enc2: GpuConvBlock,
    bottleneck: GpuConvBlock,
    up2: GpuConvTranspose2d,
    dec2: GpuConvBlock,
    up1: GpuConvTranspose2d,
    dec1: GpuConvBlock,
    head: GpuConv2d,
}

impl GpuUnetParams {
    fn from_model(
        model: &UnetModel,
        device: &burn::backend::wgpu::WgpuDevice,
        trainable: bool,
    ) -> Self {
        let c1 = model.base_channels;
        let c2 = c1 * 2;
        let c3 = c1 * 4;
        Self {
            enc1: GpuConvBlock::from_layer(&model.enc1, device, trainable),
            enc2: GpuConvBlock::from_layer(&model.enc2, device, trainable),
            bottleneck: GpuConvBlock::from_layer(&model.bottleneck, device, trainable),
            up2: GpuConvTranspose2d::from_layer(&model.up2, c3, device, trainable),
            dec2: GpuConvBlock::from_layer(&model.dec2, device, trainable),
            up1: GpuConvTranspose2d::from_layer(&model.up1, c2, device, trainable),
            dec1: GpuConvBlock::from_layer(&model.dec1, device, trainable),
            head: GpuConv2d::from_layer(&model.head, device, trainable),
        }
    }

    fn gradient_clip_scale(
        &self,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
        max_norm: f32,
        device: &burn::backend::wgpu::WgpuDevice,
    ) -> Result<f32, String> {
        if max_norm <= 0.0 {
            return Ok(1.0);
        }
        let total = GpuTensor::<1>::zeros([1], device);
        let total = self.enc1.add_gradient_norm_sq(total, grads)?;
        let total = self.enc2.add_gradient_norm_sq(total, grads)?;
        let total = self.bottleneck.add_gradient_norm_sq(total, grads)?;
        let total = self.up2.add_gradient_norm_sq(total, grads)?;
        let total = self.dec2.add_gradient_norm_sq(total, grads)?;
        let total = self.up1.add_gradient_norm_sq(total, grads)?;
        let total = self.dec1.add_gradient_norm_sq(total, grads)?;
        let total = self.head.add_gradient_norm_sq(total, grads)?;
        let norm_sq = total
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| format!("U-Net GPU gradient norm readback failed: {error}"))?
            .first()
            .copied()
            .ok_or_else(|| "U-Net GPU gradient norm tensor was empty".to_string())?;
        if !norm_sq.is_finite() || norm_sq < 0.0 {
            return Err(format!("U-Net GPU gradient norm is invalid: {norm_sq}"));
        }
        let norm = norm_sq.sqrt();
        Ok(if norm > max_norm {
            max_norm / norm
        } else {
            1.0
        })
    }

    fn update(
        &mut self,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
        lr: f32,
        weight_decay: f32,
        step: usize,
        grad_clip: f32,
        device: &burn::backend::wgpu::WgpuDevice,
    ) -> Result<(), String> {
        let clip_scale = self.gradient_clip_scale(grads, grad_clip, device)?;
        self.enc1
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.enc2
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.bottleneck
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.up2
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.dec2
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.up1
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.dec1
            .adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.head
            .adam_step(grads, clip_scale, lr, weight_decay, step)
    }

    fn sync_to_model(&self, model: &mut UnetModel) -> Result<(), String> {
        self.enc1.sync_to_layer(&mut model.enc1)?;
        self.enc2.sync_to_layer(&mut model.enc2)?;
        self.bottleneck.sync_to_layer(&mut model.bottleneck)?;
        self.up2.sync_to_layer(&mut model.up2)?;
        self.dec2.sync_to_layer(&mut model.dec2)?;
        self.up1.sync_to_layer(&mut model.up1)?;
        self.dec1.sync_to_layer(&mut model.dec1)?;
        self.head.sync_to_layer(&mut model.head)
    }
}

fn gpu_silu(input: TrainingTensor<4>) -> TrainingTensor<4> {
    input.clone() * ((-input).exp() + 1.0).recip()
}

fn gpu_conv(
    input: TrainingTensor<4>,
    layer: &GpuConv2d,
) -> TrainingTensor<4> {
    burn_conv2d(
        input,
        layer.weight.clone(),
        layer.bias.clone(),
        ConvOptions::new(
            [layer.stride, layer.stride],
            [layer.padding, layer.padding],
            [1, 1],
            1,
        ),
    )
}

fn gpu_batch_norm(
    input: TrainingTensor<4>,
    layer: &mut GpuBatchNorm,
    training: bool,
) -> Result<TrainingTensor<4>, String> {
    let (mean, variance) = if training {
        let mean = input
            .clone()
            .mean_dim(0)
            .mean_dim(2)
            .mean_dim(3);
        let centered = input.clone() - mean.clone();
        let variance = (centered.clone() * centered)
            .mean_dim(0)
            .mean_dim(2)
            .mean_dim(3);

        let dims = input.dims();
        let count = dims[0] * dims[2] * dims[3];
        let correction = if count > 1 {
            count as f32 / (count - 1) as f32
        } else {
            1.0
        };
        layer.running_mean =
            layer.running_mean.clone() * 0.9 + mean.clone().inner() * 0.1;
        layer.running_var =
            layer.running_var.clone() * 0.9 + variance.clone().inner() * (0.1 * correction);
        (mean, variance)
    } else {
        (
            TrainingTensor::from_inner(layer.running_mean.clone()),
            TrainingTensor::from_inner(layer.running_var.clone()),
        )
    };

    let normalized = (input - mean) / (variance + 1e-5).sqrt();
    Ok(normalized * layer.gamma.clone() + layer.beta.clone())
}

fn gpu_conv_block(
    input: TrainingTensor<4>,
    block: &mut GpuConvBlock,
    training: bool,
) -> Result<TrainingTensor<4>, String> {
    let x = gpu_conv(input, &block.conv1);
    let x = gpu_silu(gpu_batch_norm(x, &mut block.bn1, training)?);
    let x = gpu_conv(x, &block.conv2);
    gpu_batch_norm(x, &mut block.bn2, training).map(gpu_silu)
}

fn gpu_deconv(
    input: TrainingTensor<4>,
    layer: &GpuConvTranspose2d,
) -> TrainingTensor<4> {
    conv_transpose2d(
        input,
        layer.weight.clone(),
        Some(layer.bias.clone()),
        ConvTransposeOptions::new([2, 2], [0, 0], [0, 0], [1, 1], 1),
    )
}

fn gpu_unet_forward(
    input: TrainingTensor<4>,
    params: &mut GpuUnetParams,
    training: bool,
) -> Result<TrainingTensor<4>, String> {
    let e1 = gpu_conv_block(input, &mut params.enc1, training)?;
    let p1 = max_pool2d(e1.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false);
    let e2 = gpu_conv_block(p1, &mut params.enc2, training)?;
    let p2 = max_pool2d(e2.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false);
    let bottleneck = gpu_conv_block(p2, &mut params.bottleneck, training)?;
    let up2 = gpu_deconv(bottleneck, &params.up2);
    let dec2_input = TrainingTensor::cat(vec![up2, e2], 1);
    let dec2 = gpu_conv_block(dec2_input, &mut params.dec2, training)?;
    let up1 = gpu_deconv(dec2, &params.up1);
    let dec1_input = TrainingTensor::cat(vec![up1, e1], 1);
    let dec1 = gpu_conv_block(dec1_input, &mut params.dec1, training)?;
    Ok(gpu_conv(dec1, &params.head))
}

fn tensor_gradient<const D: usize>(
    tensor: &TrainingTensor<D>,
    grads: &<TrainingBackend as AutodiffBackend>::Gradients,
    name: &str,
) -> Result<GpuTensor<D>, String> {
    tensor
        .grad(grads)
        .ok_or_else(|| format!("U-Net GPU gradient missing for {name}"))?
}

fn add_gradient_norm_sq<const D: usize>(
    total: GpuTensor<1>,
    tensor: &TrainingTensor<D>,
    grads: &<TrainingBackend as AutodiffBackend>::Gradients,
) -> Result<GpuTensor<1>, String> {
    let gradient = tensor_gradient(tensor, grads, "global norm")?;
    Ok(total + (gradient.clone() * gradient).sum())
}

fn gpu_adam_update<const D: usize>(
    parameter: &mut TrainingTensor<D>,
    gradient: GpuTensor<D>,
    first_moment: &mut Option<GpuTensor<D>>,
    second_moment: &mut Option<GpuTensor<D>>,
    clip_scale: f32,
    lr: f32,
    weight_decay: f32,
    step: usize,
) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPSILON: f32 = 1e-8;

    let gradient = gradient * clip_scale;
    let first = first_moment
        .take()
        .unwrap_or_else(|| gradient.zeros_like());
    let second = second_moment
        .take()
        .unwrap_or_else(|| gradient.zeros_like());
    let first = first * BETA1 + gradient.clone() * (1.0 - BETA1);
    let second = second * BETA2 + gradient.clone() * gradient * (1.0 - BETA2);
    let first_hat = first.clone() / (1.0 - BETA1.powf(step as f32));
    let second_hat = second.clone() / (1.0 - BETA2.powf(step as f32));
    let updated = parameter.clone().inner() * (1.0 - lr * weight_decay)
        - first_hat / (second_hat.sqrt() + EPSILON) * lr;

    *parameter = TrainingTensor::from_inner(updated).require_grad();
    *first_moment = Some(first);
    *second_moment = Some(second);
}

fn gpu_tensor_to_vec<const D: usize>(tensor: GpuTensor<D>, name: &str) -> Result<Vec<f32>, String> {
    tensor
        .into_data()
        .to_vec::<f32>()
        .map_err(|error| format!("U-Net GPU parameter readback failed for {name}: {error}"))
}

impl GpuConv2d {
    fn add_gradient_norm_sq(
        &self,
        mut total: GpuTensor<1>,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
    ) -> Result<GpuTensor<1>, String> {
        total = add_gradient_norm_sq(total, &self.weight, grads)?;
        if let Some(bias) = &self.bias {
            total = add_gradient_norm_sq(total, bias, grads)?;
        }
        Ok(total)
    }

    fn adam_step(
        &mut self,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
        clip_scale: f32,
        lr: f32,
        weight_decay: f32,
        step: usize,
    ) -> Result<(), String> {
        let weight_grad = tensor_gradient(&self.weight, grads, "conv weights")?;
        gpu_adam_update(
            &mut self.weight,
            weight_grad,
            &mut self.first_moment_weight,
            &mut self.second_moment_weight,
            clip_scale,
            lr,
            weight_decay,
            step,
        );
        if let (Some(bias), Some(first), Some(second)) = (
            &mut self.bias,
            &mut self.first_moment_bias,
            &mut self.second_moment_bias,
        ) {
            let bias_grad = tensor_gradient(bias, grads, "conv bias")?;
            gpu_adam_update(
                bias,
                bias_grad,
                first,
                second,
                clip_scale,
                lr,
                weight_decay,
                step,
            );
        } else if let Some(bias) = &mut self.bias {
            let bias_grad = tensor_gradient(bias, grads, "conv bias")?;
            gpu_adam_update(
                bias,
                bias_grad,
                &mut self.first_moment_bias,
                &mut self.second_moment_bias,
                clip_scale,
                lr,
                weight_decay,
                step,
            );
        }
        Ok(())
    }

    fn sync_to_layer(&self, layer: &mut Conv2d) -> Result<(), String> {
        layer
            .weight
            .copy_from_slice(&gpu_tensor_to_vec(self.weight.clone().inner(), "conv weights")?);
        if let Some(bias) = &self.bias {
            layer
                .bias
                .copy_from_slice(&gpu_tensor_to_vec(bias.clone().inner(), "conv bias")?);
        }
        Ok(())
    }
}

impl GpuBatchNorm {
    fn add_gradient_norm_sq(
        &self,
        total: GpuTensor<1>,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
    ) -> Result<GpuTensor<1>, String> {
        let total = add_gradient_norm_sq(total, &self.gamma, grads)?;
        add_gradient_norm_sq(total, &self.beta, grads)
    }

    fn adam_step(
        &mut self,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
        clip_scale: f32,
        lr: f32,
        weight_decay: f32,
        step: usize,
    ) -> Result<(), String> {
        let gamma_grad = tensor_gradient(&self.gamma, grads, "batch norm gamma")?;
        gpu_adam_update(
            &mut self.gamma,
            gamma_grad,
            &mut self.first_moment_gamma,
            &mut self.second_moment_gamma,
            clip_scale,
            lr,
            weight_decay,
            step,
        );
        let beta_grad = tensor_gradient(&self.beta, grads, "batch norm beta")?;
        gpu_adam_update(
            &mut self.beta,
            beta_grad,
            &mut self.first_moment_beta,
            &mut self.second_moment_beta,
            clip_scale,
            lr,
            weight_decay,
            step,
        );
        Ok(())
    }

    fn sync_to_layer(&self, layer: &mut Bn2d) -> Result<(), String> {
        layer.gamma.copy_from_slice(&gpu_tensor_to_vec(
            self.gamma.clone().inner(),
            "batch norm gamma",
        )?);
        layer.beta.copy_from_slice(&gpu_tensor_to_vec(
            self.beta.clone().inner(),
            "batch norm beta",
        )?);
        layer.running_mean.copy_from_slice(&gpu_tensor_to_vec(
            self.running_mean.clone(),
            "batch norm running mean",
        )?);
        layer.running_var.copy_from_slice(&gpu_tensor_to_vec(
            self.running_var.clone(),
            "batch norm running variance",
        )?);
        Ok(())
    }
}

impl GpuConvBlock {
    fn add_gradient_norm_sq(
        &self,
        total: GpuTensor<1>,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
    ) -> Result<GpuTensor<1>, String> {
        let total = self.conv1.add_gradient_norm_sq(total, grads)?;
        let total = self.bn1.add_gradient_norm_sq(total, grads)?;
        let total = self.conv2.add_gradient_norm_sq(total, grads)?;
        self.bn2.add_gradient_norm_sq(total, grads)
    }

    fn adam_step(
        &mut self,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
        clip_scale: f32,
        lr: f32,
        weight_decay: f32,
        step: usize,
    ) -> Result<(), String> {
        self.conv1.adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.bn1.adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.conv2.adam_step(grads, clip_scale, lr, weight_decay, step)?;
        self.bn2.adam_step(grads, clip_scale, lr, weight_decay, step)
    }

    fn sync_to_layer(&self, layer: &mut ConvBlock) -> Result<(), String> {
        self.conv1.sync_to_layer(&mut layer.conv1)?;
        self.bn1.sync_to_layer(&mut layer.bn1)?;
        self.conv2.sync_to_layer(&mut layer.conv2)?;
        self.bn2.sync_to_layer(&mut layer.bn2)
    }
}

impl GpuConvTranspose2d {
    fn add_gradient_norm_sq(
        &self,
        total: GpuTensor<1>,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
    ) -> Result<GpuTensor<1>, String> {
        let total = add_gradient_norm_sq(total, &self.weight, grads)?;
        add_gradient_norm_sq(total, &self.bias, grads)
    }

    fn adam_step(
        &mut self,
        grads: &<TrainingBackend as AutodiffBackend>::Gradients,
        clip_scale: f32,
        lr: f32,
        weight_decay: f32,
        step: usize,
    ) -> Result<(), String> {
        let weight_grad = tensor_gradient(&self.weight, grads, "transpose conv weights")?;
        gpu_adam_update(
            &mut self.weight,
            weight_grad,
            &mut self.first_moment_weight,
            &mut self.second_moment_weight,
            clip_scale,
            lr,
            weight_decay,
            step,
        );
        let bias_grad = tensor_gradient(&self.bias, grads, "transpose conv bias")?;
        gpu_adam_update(
            &mut self.bias,
            bias_grad,
            &mut self.first_moment_bias,
            &mut self.second_moment_bias,
            clip_scale,
            lr,
            weight_decay,
            step,
        );
        Ok(())
    }

    fn sync_to_layer(&self, layer: &mut ConvTranspose2d) -> Result<(), String> {
        layer.weight.copy_from_slice(&gpu_tensor_to_vec(
            self.weight.clone().inner(),
            "transpose conv weights",
        )?);
        layer.bias.copy_from_slice(&gpu_tensor_to_vec(
            self.bias.clone().inner(),
            "transpose conv bias",
        )?);
        Ok(())
    }
}

impl UnetModel {
    pub fn new(kind: SurrogateKind) -> Self {
        Self::with_channels(kind, 16, 0x5EED_2026)
    }

    pub fn with_channels(kind: SurrogateKind, base_channels: usize, seed: u64) -> Self {
        let spec = kind.spec();
        let base = base_channels.max(1);
        let mut rng = Rng::new(seed ^ (kind.as_str().len() as u64) << 17);
        let c1 = base;
        let c2 = base * 2;
        let c3 = base * 4;
        Self {
            kind,
            in_channels: spec.in_channels,
            out_channels: spec.out_channels,
            base_channels: base,
            enc1: ConvBlock::new(spec.in_channels, c1, &mut rng),
            enc2: ConvBlock::new(c1, c2, &mut rng),
            bottleneck: ConvBlock::new(c2, c3, &mut rng),
            up2: ConvTranspose2d::new(c3, c2, &mut rng),
            dec2: ConvBlock::new(c2 * 2, c2, &mut rng),
            up1: ConvTranspose2d::new(c2, c1, &mut rng),
            dec1: ConvBlock::new(c1 * 2, c1, &mut rng),
            head: Conv2d::new(c1, spec.out_channels, 1, 1, 0, true, &mut rng),
        }
    }

    pub fn kind(&self) -> SurrogateKind {
        self.kind
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn base_channels(&self) -> usize {
        self.base_channels
    }

    pub fn backend_label(&self) -> String {
        "Burn/WGPU U-Net (autodiff training)".to_string()
    }

    pub fn parameter_count(&self) -> usize {
        self.enc1.param_count()
            + self.enc2.param_count()
            + self.bottleneck.param_count()
            + self.up2.param_count()
            + self.dec2.param_count()
            + self.up1.param_count()
            + self.dec1.param_count()
            + self.head.param_count()
    }

    fn validate_input(&self, input: &Tensor4) -> Result<(), String> {
        if input.c != self.in_channels {
            return Err(format!(
                "U-Net '{}': ожидалось {} входных каналов, получено {}",
                self.kind.as_str(),
                self.in_channels,
                input.c
            ));
        }
        if input.h % 4 != 0 || input.w % 4 != 0 {
            return Err(format!(
                "U-Net: H и W должны быть кратны 4 (получено {}x{})",
                input.h, input.w
            ));
        }
        Ok(())
    }

    pub fn forward_eval(&self, input: &Tensor4) -> Result<Tensor4, String> {
        self.validate_input(input)?;
        let device = gpu_device();
        let mut params = GpuUnetParams::from_model(self, &device, false);
        let input_gpu = TrainingTensor::from_data(
            TensorData::new(
                input.data.clone(),
                [input.n, input.c, input.h, input.w],
            ),
            &device,
        );
        let output = gpu_unet_forward(input_gpu, &mut params, false, &device)?;
        let [n, channels, height, width] = output.dims();
        let output = output
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| format!("U-Net GPU output readback failed: {error}"))?;
        Tensor4::from_vec(output, n, channels, height, width)
    }

    pub fn predict(&self, input: &Tensor4) -> Result<Tensor4, String> {
        self.forward_eval(input)
    }

    fn zero_grad(&mut self) {
        self.enc1.zero_grad();
        self.enc2.zero_grad();
        self.bottleneck.zero_grad();
        self.up2.zero_grad();
        self.dec2.zero_grad();
        self.up1.zero_grad();
        self.dec1.zero_grad();
        self.head.zero_grad();
    }

    fn apply_optimizer(&mut self, lr: f32, weight_decay: f32, step: usize) {
        let beta1_pow = 0.9f32.powi(step as i32);
        let beta2_pow = 0.999f32.powi(step as i32);
        self.enc1.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.enc2.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.bottleneck.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.up2.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.dec2.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.up1.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.dec1.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
        self.head.adam_step(lr, weight_decay, beta1_pow, beta2_pow);
    }

    fn clip_gradients(&mut self, max_norm: f32) {
        if max_norm <= 0.0 {
            return;
        }
        let norm_sq = self.enc1.grad_norm_sq()
            + self.enc2.grad_norm_sq()
            + self.bottleneck.grad_norm_sq()
            + self.up2.grad_norm_sq()
            + self.dec2.grad_norm_sq()
            + self.up1.grad_norm_sq()
            + self.dec1.grad_norm_sq()
            + self.head.grad_norm_sq();
        let norm = norm_sq.sqrt() as f32;
        if norm > max_norm {
            let factor = max_norm / norm;
            self.enc1.scale_grads(factor);
            self.enc2.scale_grads(factor);
            self.bottleneck.scale_grads(factor);
            self.up2.scale_grads(factor);
            self.dec2.scale_grads(factor);
            self.up1.scale_grads(factor);
            self.dec1.scale_grads(factor);
            self.head.scale_grads(factor);
        }
    }

    pub fn push_weights(&self, out: &mut Vec<f32>) {
        self.enc1.push_weights(out);
        self.enc2.push_weights(out);
        self.bottleneck.push_weights(out);
        self.up2.push_weights(out);
        self.dec2.push_weights(out);
        self.up1.push_weights(out);
        self.dec1.push_weights(out);
        self.head.push_weights(out);
    }

    pub fn weights(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.parameter_count());
        self.push_weights(&mut out);
        out
    }

    pub fn load_weights(&mut self, data: &[f32]) -> Result<(), String> {
        let stored = self.weights().len();
        if data.len() != stored {
            return Err(format!(
                "U-Net: ожидалось {} весов, получено {}",
                stored,
                data.len()
            ));
        }
        let mut cursor = 0usize;
        self.enc1.load_weights(data, &mut cursor)?;
        self.enc2.load_weights(data, &mut cursor)?;
        self.bottleneck.load_weights(data, &mut cursor)?;
        self.up2.load_weights(data, &mut cursor)?;
        self.dec2.load_weights(data, &mut cursor)?;
        self.up1.load_weights(data, &mut cursor)?;
        self.dec1.load_weights(data, &mut cursor)?;
        self.head.load_weights(data, &mut cursor)?;
        if cursor != data.len() {
            return Err("U-Net: лишние данные в чекпоинте".to_string());
        }
        Ok(())
    }
}

// ============================================================================
// Синтетические данные
// ============================================================================

#[derive(Clone, Debug)]
pub struct FieldDataset {
    pub kind: SurrogateKind,
    pub inputs: Tensor4,
    pub targets: Tensor4,
}

impl FieldDataset {
    pub fn samples(&self) -> usize {
        self.inputs.n
    }

    pub fn grid_size(&self) -> (usize, usize) {
        (self.inputs.h, self.inputs.w)
    }
}

fn solve_2d_variable_eps_fd(
    eps_rel: &[f32],
    psi_bc: &[f32],
    bc_mask: &[f32],
    rhs: Option<&[f32]>,
    size: usize,
    iters: usize,
) -> Vec<f32> {
    let mut psi = psi_bc.to_vec();
    let zeros = vec![0.0f32; size * size];
    let rhs = rhs.unwrap_or(&zeros);
    let omega = 1.65f32;
    // Гаусс-Зейдель с верхней релаксацией (SOR): обновление на месте.
    for _ in 0..iters {
        for i in 1..size - 1 {
            for j in 1..size - 1 {
                let idx = i * size + j;
                if bc_mask[idx] >= 0.5 {
                    continue;
                }
                let center = eps_rel[idx];
                let eps_e = 0.5 * (center + eps_rel[idx + 1]);
                let eps_w = 0.5 * (center + eps_rel[idx - 1]);
                let eps_n = 0.5 * (center + eps_rel[idx - size]);
                let eps_s = 0.5 * (center + eps_rel[idx + size]);
                let denom = (eps_e + eps_w + eps_n + eps_s).max(1e-8);
                let psi_new = (eps_e * psi[idx + 1]
                    + eps_w * psi[idx - 1]
                    + eps_n * psi[idx - size]
                    + eps_s * psi[idx + size]
                    + rhs[idx])
                    / denom;
                psi[idx] = (1.0 - omega) * psi[idx] + omega * psi_new;
            }
        }
    }
    psi
}

/// Детерминированная синтетическая пара (input [C_in,H,W], target [C_out,H,W]).
pub fn create_test_example(
    kind: SurrogateKind,
    size: usize,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if size < 16 || size % 4 != 0 {
        return Err("Размер сетки size должен быть >= 16 и кратен 4.".to_string());
    }
    let spec = kind.spec();
    let mut rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    let n = size;
    let mut input = vec![0.0f32; spec.in_channels * n * n];
    let mut target = vec![0.0f32; spec.out_channels * n * n];

    match kind {
        SurrogateKind::Poisson => {
            let mut eps_rel = vec![11.7f32; n * n];
            let low = (n / 10).max(3);
            let high = (n / 4).max(5);
            let ox_depth = rng.range_usize(low, high).max(1).min(n - 1);
            let choices = [3.9f32, 9.0, 22.0];
            let ox_eps = choices[rng.range_usize(0, choices.len())];
            for r in 0..ox_depth {
                for c in 0..n {
                    eps_rel[r * n + c] = ox_eps;
                }
            }
            let mut bc_mask = vec![0.0f32; n * n];
            let mut psi_bc = vec![0.0f32; n * n];
            // Нижняя граница — подложка (0 В)
            for c in 0..n {
                bc_mask[(n - 1) * n + c] = 1.0;
            }
            // Исток/сток у поверхности
            let sd_width = (n / 5).max(3).min(n / 2 - 1).max(1);
            let v_drain = rng.uniform(0.05, 1.2) as f32;
            let rows_sd = (ox_depth + 2).min(n);
            for r in 0..rows_sd {
                for c in 0..sd_width {
                    bc_mask[r * n + c] = 1.0;
                    psi_bc[r * n + c] = 0.0;
                }
                for c in (n - sd_width)..n {
                    bc_mask[r * n + c] = 1.0;
                    psi_bc[r * n + c] = v_drain;
                }
            }
            // Затвор сверху по центру
            let v_gate = rng.uniform(-0.5, 1.5) as f32;
            let g_start = (sd_width + 1).min(n);
            let g_end = n.saturating_sub(sd_width + 1);
            if g_end > g_start {
                for c in g_start..g_end {
                    bc_mask[c] = 1.0;
                    psi_bc[c] = v_gate;
                }
            }
            let psi = solve_2d_variable_eps_fd(&eps_rel, &psi_bc, &bc_mask, None, n, 350);
            for i in 0..(n * n) {
                input[i] = eps_rel[i] / 11.7;
                input[n * n + i] = psi_bc[i];
                input[2 * n * n + i] = bc_mask[i];
                target[i] = psi[i];
            }
        }
        SurrogateKind::Magnetostatic => {
            let mut conductor = vec![0.0f32; n * n];
            let mut bc_mask = vec![0.0f32; n * n];
            let psi_bc = vec![0.0f32; n * n];
            for c in 0..n {
                bc_mask[c] = 1.0;
                bc_mask[(n - 1) * n + c] = 1.0;
            }
            for r in 0..n {
                bc_mask[r * n] = 1.0;
                bc_mask[r * n + n - 1] = 1.0;
            }
            let cx = rng.range_usize(n / 4, 3 * n / 4);
            let cz = rng.range_usize(n / 4, 3 * n / 4);
            let upper = (n / 6).max(4);
            let rx = rng.range_usize(2, upper).max(1);
            let rz = rng.range_usize(2, upper).max(1);
            let r0 = cz.saturating_sub(rz).max(1);
            let r1 = (cz + rz).min(n - 1);
            let c0 = cx.saturating_sub(rx).max(1);
            let c1 = (cx + rx).min(n - 1);
            for r in r0..r1 {
                for c in c0..c1 {
                    conductor[r * n + c] = 1.0;
                }
            }
            let jz_val = rng.uniform(-1.0, 1.0) as f32;
            let mut jz = vec![0.0f32; n * n];
            let mut rhs = vec![0.0f32; n * n];
            for i in 0..(n * n) {
                jz[i] = conductor[i] * jz_val;
                rhs[i] = jz[i] * 0.05;
            }
            let mu_rel = vec![1.0f32; n * n];
            let az = solve_2d_variable_eps_fd(&mu_rel, &psi_bc, &bc_mask, Some(&rhs), n, 300);
            let max_abs = az.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())).max(1e-6);
            for i in 0..(n * n) {
                input[i] = conductor[i];
                input[n * n + i] = psi_bc[i];
                input[2 * n * n + i] = jz[i];
                target[i] = az[i] / max_abs;
            }
        }
        SurrogateKind::Carriers => {
            let mut semiconductor = vec![1.0f32; n * n];
            let low = (n / 12).max(2);
            let high = (n / 5).max(4);
            let ox_depth = rng.range_usize(low, high).max(1).min(n - 1);
            for r in 0..ox_depth {
                for c in 0..n {
                    semiconductor[r * n + c] = 0.0;
                }
            }
            let mut nd_exp = vec![10.0f32; n * n];
            let na_base = rng.uniform(15.0, 18.0) as f32;
            let mut na_exp = vec![na_base; n * n];
            let sd_width = (n / 5).max(3).min(n / 2 - 1).max(1);
            let sd_depth = (ox_depth + 4).max(n / 3).min(n);
            let nd_sd = rng.uniform(19.0, 20.5) as f32;
            for r in ox_depth..sd_depth {
                for c in 0..sd_width {
                    nd_exp[r * n + c] = nd_sd;
                    na_exp[r * n + c] = 10.0;
                }
                for c in (n - sd_width)..n {
                    nd_exp[r * n + c] = nd_sd;
                    na_exp[r * n + c] = 10.0;
                }
            }
            for i in 0..(n * n) {
                nd_exp[i] *= semiconductor[i];
                na_exp[i] *= semiconductor[i];
            }
            let v_gate = rng.uniform(-0.3, 1.2) as f32;
            let v_drain = rng.uniform(0.0, 1.0) as f32;
            let vt = 0.02585f32;
            let ni = 1.0e10f32;
            for r in 0..n {
                let zz = 1.0 - r as f32 / (n - 1) as f32;
                for c in 0..n {
                    let xx = c as f32 / (n - 1) as f32;
                    let semi = semiconductor[r * n + c];
                    let psi = (v_gate * zz * zz + v_drain * xx * 0.4) * semi;
                    let nd = if semi > 0.5 { 10.0f32.powf(nd_exp[r * n + c]) } else { 0.0 };
                    let na = if semi > 0.5 { 10.0f32.powf(na_exp[r * n + c]) } else { 0.0 };
                    let net = nd - na;
                    let arg = (psi / vt).clamp(-25.0, 30.0);
                    let n_eq = if semi > 0.5 {
                        net.max(ni) * (arg * 0.35).exp()
                    } else {
                        1.0e8
                    };
                    let n_clip = n_eq.clamp(1.0e8, 1.0e21);
                    let p_clip = if semi > 0.5 {
                        ((ni * ni) / n_clip).clamp(1.0e8, 1.0e21)
                    } else {
                        1.0e8
                    };
                    let log_n = if semi > 0.5 { n_clip.log10() / 8.0 } else { 1.0 };
                    let log_p = if semi > 0.5 { p_clip.log10() / 8.0 } else { 1.0 };
                    let i = r * n + c;
                    input[i] = nd_exp[i] / 20.0;
                    input[n * n + i] = na_exp[i] / 20.0;
                    input[2 * n * n + i] = psi;
                    input[3 * n * n + i] = semi;
                    target[i] = log_n;
                    target[n * n + i] = log_p;
                }
            }
        }
    }
    Ok((input, target))
}

pub fn generate_test_examples(
    kind: SurrogateKind,
    num_samples: usize,
    grid_size: usize,
    base_seed: u64,
) -> Result<FieldDataset, String> {
    if num_samples == 0 {
        return Err("Количество примеров должно быть больше 0".to_string());
    }
    let spec = kind.spec();
    let per_in = spec.in_channels * grid_size * grid_size;
    let per_out = spec.out_channels * grid_size * grid_size;
    let mut inputs = Vec::with_capacity(num_samples * per_in);
    let mut targets = Vec::with_capacity(num_samples * per_out);
    for idx in 0..num_samples {
        let (inp, tgt) = create_test_example(kind, grid_size, base_seed + idx as u64)?;
        inputs.extend_from_slice(&inp);
        targets.extend_from_slice(&tgt);
    }
    Ok(FieldDataset {
        kind,
        inputs: Tensor4::from_vec(inputs, num_samples, spec.in_channels, grid_size, grid_size)?,
        targets: Tensor4::from_vec(targets, num_samples, spec.out_channels, grid_size, grid_size)?,
    })
}

// ============================================================================
// Обучение и оценка
// ============================================================================

#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 2,
            batch_size: 2,
            lr: 1e-3,
            weight_decay: 1e-4,
            grad_clip: 1.0,
            seed: 0x5EED_2026,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingReport {
    pub kind: String,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub samples: usize,
    pub grid_size: usize,
    pub parameter_count: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub epoch_losses: Vec<f64>,
    pub elapsed_ms: u128,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub mse: f64,
    pub rmse: f64,
    pub mae: f64,
    pub max_abs: f64,
    pub samples: usize,
}

pub fn evaluate(model: &UnetModel, dataset: &FieldDataset) -> Result<EvalMetrics, String> {
    if dataset.kind != model.kind {
        return Err(format!(
            "Датасет '{}' не соответствует модели '{}'",
            dataset.kind.as_str(),
            model.kind.as_str()
        ));
    }
    let pred = model.forward_eval(&dataset.inputs)?;
    if pred.data.len() != dataset.targets.data.len() {
        return Err("Размер выхода модели не совпадает с целевыми данными".to_string());
    }
    let mut sum_sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&p, &t) in pred.data.iter().zip(dataset.targets.data.iter()) {
        let d = (p - t) as f64;
        sum_sq += d * d;
        sum_abs += d.abs();
        if d.abs() > max_abs {
            max_abs = d.abs();
        }
    }
    let n = pred.data.len().max(1) as f64;
    Ok(EvalMetrics {
        mse: sum_sq / n,
        rmse: (sum_sq / n).sqrt(),
        mae: sum_abs / n,
        max_abs,
        samples: dataset.samples(),
    })
}

fn gpu_train_batch(
    model: &mut UnetModel,
    inputs: &Tensor4,
    targets: &Tensor4,
) -> Result<f64, String> {
    let device = gpu_device();
    let mut params = GpuUnetParams::from_model(model, &device, true);
    let input = TrainingTensor::from_data(
        TensorData::new(
            inputs.data.clone(),
            [inputs.n, inputs.c, inputs.h, inputs.w],
        ),
        &device,
    );
    let target = TrainingTensor::from_data(
        TensorData::new(
            targets.data.clone(),
            [targets.n, targets.c, targets.h, targets.w],
        ),
        &device,
    );
    let prediction = gpu_unet_forward(input, &mut params, true, &device)?;
    let difference = prediction - target;
    let loss = (difference.clone() * difference).mean();
    let loss_value = loss
        .clone()
        .into_data()
        .to_vec::<f32>()
        .map_err(|error| format!("U-Net GPU loss readback failed: {error}"))?
        .first()
        .copied()
        .ok_or_else(|| "U-Net GPU loss tensor was empty".to_string())? as f64;
    let grads = loss.backward();
    params.apply_gradients(model, &grads)?;
    params.apply_running_stats(model);
    Ok(loss_value)
}

/// Обучает U-Net для указанного физического суррогата (AdamW, MSE).
pub fn train_model(
    dataset: &FieldDataset,
    config: &TrainingConfig,
) -> Result<(UnetModel, TrainingReport), String> {
    if dataset.samples() == 0 {
        return Err("Пустой датасет".to_string());
    }
    let spec = dataset.kind.spec();
    if dataset.inputs.c != spec.in_channels || dataset.targets.c != spec.out_channels {
        return Err("Каналы датасета не соответствуют спецификации модели".to_string());
    }
    let started = Instant::now();
    let mut model = UnetModel::with_channels(dataset.kind, 16, config.seed);
    let param_count = model.parameter_count();
    let samples = dataset.samples();
    let batch_size = config.batch_size.max(1).min(samples);
    let epochs = config.epochs;

    let mut final_loss = 0.0f64;
    let mut epoch_losses = Vec::with_capacity(epochs);

    let mut step = 0usize;
    let mut order: Vec<usize> = (0..samples).collect();
    let mut shuffle_rng = Rng::new(config.seed ^ 0xABCD_1234);

    for _epoch in 0..epochs {
        // Детерминированная перестановка индексов.
        for i in (1..order.len()).rev() {
            let j = shuffle_rng.range_usize(0, i + 1);
            order.swap(i, j);
        }
        let mut epoch_loss = 0.0f64;
        let mut processed = 0usize;
        for chunk in order.chunks(batch_size) {
            let batch_len = chunk.len();
            let mut batch_inputs = Tensor4::zeros(batch_len, spec.in_channels, dataset.inputs.h, dataset.inputs.w);
            let mut batch_targets = Tensor4::zeros(batch_len, spec.out_channels, dataset.targets.h, dataset.targets.w);
            let in_stride = spec.in_channels * dataset.inputs.h * dataset.inputs.w;
            let out_stride = spec.out_channels * dataset.targets.h * dataset.targets.w;
            for (pos, &sample_idx) in chunk.iter().enumerate() {
                let ib = sample_idx * in_stride;
                batch_inputs.data[pos * in_stride..(pos + 1) * in_stride]
                    .copy_from_slice(&dataset.inputs.data[ib..ib + in_stride]);
                let tb = sample_idx * out_stride;
                batch_targets.data[pos * out_stride..(pos + 1) * out_stride]
                    .copy_from_slice(&dataset.targets.data[tb..tb + out_stride]);
            }
            model.zero_grad();
            let loss = gpu_train_batch(&mut model, &batch_inputs, &batch_targets)?;
            epoch_loss += loss * batch_len as f64;
            processed += batch_len;
            model.clip_gradients(config.grad_clip);
            step += 1;
            model.apply_optimizer(config.lr, config.weight_decay, step);
        }
        final_loss = epoch_loss / processed.max(1) as f64;
        epoch_losses.push(final_loss);
    }

    let initial_loss = if epochs == 0 {
        final_loss = evaluate(&model, dataset)?.mse;
        final_loss
    } else {
        epoch_losses.first().copied().unwrap_or(final_loss)
    };

    let report = TrainingReport {
        kind: dataset.kind.as_str().to_string(),
        epochs,
        batch_size,
        lr: config.lr,
        samples,
        grid_size: dataset.inputs.h,
        parameter_count: param_count,
        initial_loss,
        final_loss,
        epoch_losses,
        elapsed_ms: started.elapsed().as_millis(),
        backend: model.backend_label(),
    };
    Ok((model, report))
}

// ============================================================================
// Чекпоинты
// ============================================================================

const CKPT_MAGIC: &[u8; 8] = b"TSPUNET1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub kind: String,
    pub in_channels: usize,
    pub out_channels: usize,
    pub base_channels: usize,
    #[serde(default)]
    pub train_loss: Option<f64>,
    #[serde(default)]
    pub epochs: Option<usize>,
    #[serde(default)]
    pub training_samples: Option<usize>,
    #[serde(default)]
    pub grid_size: Option<usize>,
}

impl CheckpointMetadata {
    pub fn from_report(model: &UnetModel, report: &TrainingReport) -> Self {
        Self {
            kind: model.kind.as_str().to_string(),
            in_channels: model.in_channels,
            out_channels: model.out_channels,
            base_channels: model.base_channels,
            train_loss: Some(report.final_loss),
            epochs: Some(report.epochs),
            training_samples: Some(report.samples),
            grid_size: Some(report.grid_size),
        }
    }
}

pub fn save_checkpoint(
    model: &UnetModel,
    metadata: &CheckpointMetadata,
    path: impl AsRef<Path>,
) -> Result<(), String> {
    let weights = model.weights();
    let mut meta = metadata.clone();
    meta.kind = model.kind.as_str().to_string();
    meta.in_channels = model.in_channels;
    meta.out_channels = model.out_channels;
    meta.base_channels = model.base_channels;
    let header = serde_json::to_vec(&meta).map_err(|e| format!("Ошибка сериализации метаданных: {}", e))?;
    let mut bytes = Vec::with_capacity(8 + 4 + header.len() + weights.len() * 4);
    bytes.extend_from_slice(CKPT_MAGIC);
    bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&header);
    for w in &weights {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Не удалось создать каталог: {}", e))?;
        }
    }
    fs::write(path.as_ref(), &bytes).map_err(|e| format!("Не удалось сохранить чекпоинт: {}", e))
}

pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<(UnetModel, CheckpointMetadata), String> {
    let bytes = fs::read(path.as_ref()).map_err(|e| format!("Не удалось прочитать чекпоинт: {}", e))?;
    if bytes.len() < 12 || &bytes[0..8] != CKPT_MAGIC {
        return Err("Неверный формат чекпоинта (ожидался TSPUNET1)".to_string());
    }
    let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let header_end = 12usize.checked_add(header_len).ok_or("Переполнение размера заголовка")?;
    if header_end > bytes.len() {
        return Err("Чекпоинт обрезан (заголовок)".to_string());
    }
    let metadata: CheckpointMetadata =
        serde_json::from_slice(&bytes[12..header_end]).map_err(|e| format!("Ошибка разбора заголовка: {}", e))?;
    let kind = SurrogateKind::from_str_id(&metadata.kind)
        .ok_or_else(|| format!("Неизвестный тип модели '{}'", metadata.kind))?;
    let spec = kind.spec();
    if metadata.in_channels != spec.in_channels || metadata.out_channels != spec.out_channels {
        return Err(format!(
            "Каналы чекпоинта ({},{}) не совпадают со спецификацией '{}' ({},{})",
            metadata.in_channels,
            metadata.out_channels,
            kind.as_str(),
            spec.in_channels,
            spec.out_channels
        ));
    }
    let mut model = UnetModel::with_channels(kind, metadata.base_channels.max(1), 0);
    let expected_count = model.weights().len();
    let expected_bytes = expected_count * 4;
    let payload = &bytes[header_end..];
    if payload.len() != expected_bytes {
        return Err(format!(
            "Размер весов чекпоинта {} байт, ожидалось {} байт",
            payload.len(),
            expected_bytes
        ));
    }
    let mut weights = Vec::with_capacity(expected_count);
    for chunk in payload.chunks_exact(4) {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !value.is_finite() {
            return Err("Чекпоинт содержит нечисловые веса".to_string());
        }
        weights.push(value);
    }
    model.load_weights(&weights)?;
    Ok((model, metadata))
}

// ============================================================================
// Warm start в физический решатель
// ============================================================================

#[derive(Debug, Clone)]
pub struct WarmStartParams {
    pub tox_nm: f64,
    pub body_thickness_nm: f64,
    pub eps_ox: f64,
    pub eps_si: f64,
    pub nd_cm3: f64,
    pub na_cm3: f64,
    pub jz_norm: f64,
}

impl Default for WarmStartParams {
    fn default() -> Self {
        Self {
            tox_nm: 2.0,
            body_thickness_nm: 20.0,
            eps_ox: 3.9,
            eps_si: 11.7,
            nd_cm3: 1.0e20,
            na_cm3: 1.0e17,
            jz_norm: 0.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WarmStartFields {
    pub kind: SurrogateKind,
    pub values: Vec<f64>,
    /// Форма [C_out, nx, ny, nz].
    pub shape: [usize; 4],
    pub backend: String,
}

impl WarmStartFields {
    pub fn get(&self, channel: usize, ix: usize, iy: usize, iz: usize) -> f64 {
        let [_, nx, ny, nz] = self.shape;
        self.values[((channel * nx + ix) * ny + iy) * nz + iz]
    }

    pub fn min_max(&self, channel: usize) -> (f64, f64) {
        let [c, nx, ny, nz] = self.shape;
        if channel >= c {
            return (0.0, 0.0);
        }
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let v = self.get(channel, ix, iy, iz);
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
        }
        (min_v, max_v)
    }
}

fn pad_to_multiple4(input: &Tensor4) -> (Tensor4, usize, usize) {
    let pad_h = (4 - input.h % 4) % 4;
    let pad_w = (4 - input.w % 4) % 4;
    if pad_h == 0 && pad_w == 0 {
        return (input.clone(), 0, 0);
    }
    let nh = input.h + pad_h;
    let nw = input.w + pad_w;
    let mut out = Tensor4::zeros(input.n, input.c, nh, nw);
    for ni in 0..input.n {
        for c in 0..input.c {
            for y in 0..nh {
                let sy = y.min(input.h - 1);
                for x in 0..nw {
                    let sx = x.min(input.w - 1);
                    out.set(ni, c, y, x, input.get(ni, c, sy, sx));
                }
            }
        }
    }
    (out, pad_h, pad_w)
}

/// Формирует 3D начальное приближение [C_out, nx, ny, nz] для физического решателя.
pub fn predict_field_warm_start(
    model: &UnetModel,
    mesh_axes: (&[f64], &[f64], &[f64]),
    params: &WarmStartParams,
    vg: f64,
    vd: f64,
    psi_2d_hint: Option<&[f32]>,
) -> Result<WarmStartFields, String> {
    let (x_axis, y_axis, z_axis) = mesh_axes;
    let nx = x_axis.len();
    let ny = y_axis.len();
    let nz = z_axis.len();
    if nx == 0 || ny == 0 || nz == 0 {
        return Err("Warm start: пустые оси сетки".to_string());
    }
    let spec = model.kind.spec();
    let tox_nm = params.tox_nm;
    let t_si_nm = params.body_thickness_nm;
    let eps_ox = params.eps_ox;
    let eps_si = params.eps_si;
    let nd_cm3 = params.nd_cm3;
    let na_cm3 = params.na_cm3;

    let z_min = *z_axis.first().unwrap_or(&0.0);
    let z_max = *z_axis.last().unwrap_or(&0.0);
    let z_span = (z_max - z_min).max(1e-12);
    let ox_frac = (tox_nm / (tox_nm + t_si_nm).max(1e-6)).clamp(0.05, 0.45);
    let sd_cells = (nx / 5).max(2).min(nx.saturating_sub(1).max(1));
    let ox_cells = ((ox_frac * nz as f64).round() as usize).max(1).min(nz);

    let mut slice = Tensor4::zeros(1, spec.in_channels, nx, nz);

    match model.kind {
        SurrogateKind::Poisson => {
            for ix in 0..nx {
                for iz in 0..nz {
                    let eps = if iz < ox_cells { eps_ox } else { eps_si };
                    slice.set(0, 0, ix, iz, (eps / 11.7) as f32);
                }
            }
            // Подложка снизу (z = max) -> 0 В
            for ix in 0..nx {
                slice.set(0, 1, ix, nz - 1, 0.0);
                slice.set(0, 2, ix, nz - 1, 1.0);
            }
            let top_cols = (ox_cells + 2).min(nz);
            // Исток слева (x = 0..sd_cells) -> 0 В
            for ix in 0..sd_cells.min(nx) {
                for iz in 0..top_cols {
                    slice.set(0, 1, ix, iz, 0.0);
                    slice.set(0, 2, ix, iz, 1.0);
                }
            }
            // Сток справа (x = nx-sd_cells..nx) -> Vd
            let drain_start = nx.saturating_sub(sd_cells);
            for ix in drain_start..nx {
                for iz in 0..top_cols {
                    slice.set(0, 1, ix, iz, vd as f32);
                    slice.set(0, 2, ix, iz, 1.0);
                }
            }
            // Затвор сверху по центру (z = 0) -> Vg
            let gate_end = nx.saturating_sub(sd_cells);
            if gate_end > sd_cells {
                for ix in sd_cells..gate_end {
                    slice.set(0, 1, ix, 0, vg as f32);
                    slice.set(0, 2, ix, 0, 1.0);
                }
            }
        }
        SurrogateKind::Carriers => {
            let log_nd = (nd_cm3.max(1.0e10)).log10() as f32;
            let log_na = (na_cm3.max(1.0e10)).log10() as f32;
            let sd_depth = (ox_cells + (nz / 3).max(3)).min(nz);
            for ix in 0..nx {
                for iz in 0..nz {
                    let semi = if iz < ox_cells { 0.0f32 } else { 1.0f32 };
                    slice.set(0, 3, ix, iz, semi);
                }
            }
            for ix in 0..nx {
                for iz in 0..nz {
                    let semi = slice.get(0, 3, ix, iz);
                    let mut nd = 10.0f32; // log10(1e10)
                    let mut na = log_na;
                    let is_sd = (ix < sd_cells || ix >= nx.saturating_sub(sd_cells))
                        && iz >= ox_cells
                        && iz < sd_depth;
                    if is_sd {
                        nd = log_nd;
                        na = 10.0;
                    }
                    slice.set(0, 0, ix, iz, (nd / 20.0) * semi);
                    slice.set(0, 1, ix, iz, (na / 20.0) * semi);
                }
            }
            let has_hint = psi_2d_hint
                .map(|h| h.len() == nx * nz)
                .unwrap_or(false);
            for ix in 0..nx {
                let x_lin = if nx > 1 { ix as f32 / (nx - 1) as f32 } else { 0.0 };
                for iz in 0..nz {
                    let semi = slice.get(0, 3, ix, iz);
                    let psi = if has_hint {
                        psi_2d_hint.unwrap()[ix * nz + iz]
                    } else {
                        let z_norm = (z_axis[iz] - z_min) / z_span;
                        let z_lin = 1.0 - z_norm as f32;
                        ((vg as f32) * z_lin * z_lin + (vd as f32) * x_lin * 0.4) * semi
                    };
                    slice.set(0, 2, ix, iz, psi);
                }
            }
        }
        SurrogateKind::Magnetostatic => {
            let col_end = (ox_cells + 2).max(nz / 2).min(nz);
            let row_end = nx.saturating_sub(sd_cells);
            if row_end > sd_cells {
                for ix in sd_cells..row_end {
                    for iz in ox_cells.min(nz)..col_end {
                        slice.set(0, 0, ix, iz, 1.0);
                        slice.set(0, 2, ix, iz, params.jz_norm as f32);
                    }
                }
            }
        }
    }

    let (padded, pad_h, pad_w) = pad_to_multiple4(&slice);
    let pred = model.forward_eval(&padded)?;
    let out_c = spec.out_channels;
    let mut values = vec![0.0f64; out_c * nx * ny * nz];
    for c in 0..out_c {
        for ix in 0..nx {
            for iz in 0..nz {
                let raw = pred.get(0, c, ix, iz) as f64;
                let value = if model.kind == SurrogateKind::Carriers {
                    10.0f64.powf(raw * 8.0).clamp(1.0e8, 1.0e21)
                } else {
                    raw
                };
                for iy in 0..ny {
                    values[((c * nx + ix) * ny + iy) * nz + iz] = value;
                }
            }
        }
    }
    let _ = (pad_h, pad_w);
    Ok(WarmStartFields {
        kind: model.kind,
        values,
        shape: [out_c, nx, ny, nz],
        backend: model.backend_label(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_specs_match_python_layout() {
        let poisson = model_spec("poisson").unwrap();
        assert_eq!((poisson.in_channels, poisson.out_channels), (3, 1));
        let magneto = SurrogateKind::Magnetostatic.spec();
        assert_eq!((magneto.in_channels, magneto.out_channels), (3, 1));
        let carriers = SurrogateKind::Carriers.spec();
        assert_eq!((carriers.in_channels, carriers.out_channels), (4, 2));
        assert_eq!(all_model_specs().len(), 3);
    }

    #[test]
    fn synthetic_examples_are_deterministic_and_finite() {
        for kind in SurrogateKind::ALL {
            let (a, at) = create_test_example(kind, 16, 7).unwrap();
            let (b, bt) = create_test_example(kind, 16, 7).unwrap();
            assert_eq!(a, b);
            assert_eq!(at, bt);
            assert!(a.iter().all(|v| v.is_finite()), "input non-finite for {:?}", kind);
            assert!(at.iter().all(|v| v.is_finite()), "target non-finite for {:?}", kind);
        }
        let dataset = generate_test_examples(SurrogateKind::Carriers, 2, 16, 42).unwrap();
        assert_eq!(dataset.samples(), 2);
        assert_eq!(dataset.inputs.shape(), [2, 4, 16, 16]);
        assert_eq!(dataset.targets.shape(), [2, 2, 16, 16]);
    }

    #[test]
    fn gpu_forward_shapes_and_values_are_finite() {
        for kind in SurrogateKind::ALL {
            let model = UnetModel::with_channels(kind, 4, 3);
            let spec = kind.spec();
            let input = Tensor4::zeros(1, spec.in_channels, 16, 16);
            let out = model.forward_eval(&input).unwrap();
            assert_eq!(out.shape(), [1, spec.out_channels, 16, 16]);
            assert!(out.data.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn checkpoint_roundtrip_preserves_predictions() {
        let kind = SurrogateKind::Poisson;
        let mut model = UnetModel::with_channels(kind, 4, 11);
        // Немного меняем BN running-статистику, чтобы проверить её сериализацию.
        model.enc1.bn1.running_mean[0] = 0.25;
        model.enc1.bn1.running_var[0] = 1.75;
        let ds = generate_test_examples(kind, 1, 16, 1).unwrap();
        let before = model.predict(&ds.inputs).unwrap();
        let dir = std::env::temp_dir().join(format!("tspice_unet_test_{}", std::process::id()));
        let path = dir.join("poisson.ckpt");
        let meta = CheckpointMetadata {
            kind: kind.as_str().to_string(),
            in_channels: 3,
            out_channels: 1,
            base_channels: 4,
            train_loss: Some(0.5),
            epochs: Some(1),
            training_samples: Some(1),
            grid_size: Some(16),
        };
        save_checkpoint(&model, &meta, &path).unwrap();
        let (loaded, loaded_meta) = load_checkpoint(&path).unwrap();
        assert_eq!(loaded.kind(), kind);
        assert_eq!(loaded_meta.base_channels, 4);
        let after = loaded.predict(&ds.inputs).unwrap();
        for (a, b) in before.data.iter().zip(after.data.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn training_reduces_loss_and_tracks_held_out_metrics() {
        let kind = SurrogateKind::Magnetostatic;
        let train = generate_test_examples(kind, 2, 16, 11).unwrap();
        let held_out = generate_test_examples(kind, 1, 16, 101).unwrap();
        let config = TrainingConfig {
            epochs: 6,
            batch_size: 2,
            lr: 5e-3,
            weight_decay: 1e-4,
            grad_clip: 1.0,
            seed: 17,
        };
        let initial_model = UnetModel::with_channels(kind, 16, config.seed);
        let initial_head = initial_model.head.weight.clone();
        let (model, report) = train_model(&train, &config).unwrap();
        assert_eq!(report.epochs, 6);
        assert_eq!(report.epoch_losses.len(), 6);
        assert_eq!(report.backend, "Burn/WGPU U-Net (autodiff training)");
        assert!(report.final_loss.is_finite());
        assert!(report.initial_loss.is_finite());
        assert!(
            report.final_loss < report.initial_loss,
            "initial={} final={} epochs={:?}",
            report.initial_loss,
            report.final_loss,
            report.epoch_losses
        );
        assert!(model
            .head
            .weight
            .iter()
            .zip(initial_head)
            .any(|(&trained, initial)| trained != initial));
        let metrics = evaluate(&model, &held_out).unwrap();
        assert!(metrics.mse.is_finite() && metrics.mse >= 0.0);
        assert_eq!(metrics.samples, 1);
    }

    #[test]
    fn warm_start_produces_3d_fields_for_all_models() {
        let axes = (
            [0.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            [0.0, 5.0, 10.0, 15.0],
            [0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        );
        for kind in SurrogateKind::ALL {
            let model = UnetModel::with_channels(kind, 4, 2);
            let fields = predict_field_warm_start(
                &model,
                (&axes.0, &axes.1, &axes.2),
                &WarmStartParams::default(),
                0.8,
                0.5,
                None,
            )
            .unwrap();
            let out_c = kind.spec().out_channels;
            assert_eq!(fields.shape, [out_c, 6, 4, 6]);
            assert!(fields.values.iter().all(|v| v.is_finite()));
            assert!(fields.backend.contains("WGPU"));
            let (mn, mx) = fields.min_max(0);
            assert!(mn <= mx);
        }
    }
}