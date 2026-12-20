//! Нативная Rust-реализация графовой нейросети (GNN) TSPICE (порт
//! `src/networks/neural_physics_gnn.py`): графовое кодирование меша,
//! message-passing блоки с SiLU/tanh и LayerNorm, узловой/интегральный
//! декодеры, PINN-функция потерь, гейты качества ВАХ, вычисление якобиана
//! конечными разностями и warm start.

use burn::backend::wgpu::WgpuDevice;
use burn::tensor::{IndexingUpdateOp, TensorData};
use serde_json::{json, Value};
use std::sync::OnceLock;

use crate::backend::{GpuIndexTensor, GpuTensor};

// ============================================================================
// Справочники и константы
// ============================================================================

pub const MATERIAL_TYPES: [&str; 5] = [
    "channel_body",
    "gate_oxide",
    "buried_oxide",
    "barrier",
    "metal_contact",
];

pub const BOUNDARY_TYPES: [&str; 4] = ["interior", "dirichlet", "robin_gate", "neumann"];

pub const DEVICE_FAMILIES: [&str; 10] = [
    "planar_mosfet",
    "fd_soi",
    "finfet",
    "gaa_nanosheet",
    "gaa_nanowire",
    "tfet",
    "hemt",
    "memristor",
    "memtransistor",
    "cad_custom",
];

pub const Q_ELECTRON: f64 = 1.602_176_634e-19;
pub const EPS_0: f64 = 8.854_187_812_8e-12;
pub const K_B: f64 = 1.380_649e-23;

pub const NODE_FEATURE_DIM: usize = 18;
pub const EDGE_FEATURE_DIM: usize = 2;
pub const GLOBAL_FEATURE_DIM: usize = 5 + DEVICE_FAMILIES.len();

// ============================================================================
// Рабочая точка
// ============================================================================

#[derive(Debug, Clone)]
pub struct OperatingPoint {
    pub vg: f64,
    pub vd: f64,
    pub vb: f64,
    pub temperature_k: f64,
    pub device_family: String,
    pub vdd_scale: f64,
}

impl Default for OperatingPoint {
    fn default() -> Self {
        Self {
            vg: 0.8,
            vd: 0.5,
            vb: 0.0,
            temperature_k: 300.0,
            device_family: "planar_mosfet".to_string(),
            vdd_scale: 1.2,
        }
    }
}

impl OperatingPoint {
    /// Глобальный вектор u: [Vg, Vd, Vb, T_norm, is_sat, one-hot family(10)].
    pub fn to_vec(&self) -> Vec<f32> {
        let vdd = self.vdd_scale.abs().max(1e-3);
        let is_sat = if self.vd.abs() >= (self.vg.abs() - 0.35).max(0.1) {
            1.0
        } else {
            0.0
        };
        let mut out = vec![
            (self.vg / vdd) as f32,
            (self.vd / vdd) as f32,
            (self.vb / vdd) as f32,
            ((self.temperature_k - 300.0) / 100.0) as f32,
            is_sat,
        ];
        for family in DEVICE_FAMILIES {
            out.push(if self.device_family == family { 1.0 } else { 0.0 });
        }
        out
    }
}

// ============================================================================
// Граф меша
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct GraphTargets {
    pub psi: Vec<f64>,
    pub n: Vec<f64>,
    pub p: Vec<f64>,
    pub temperature_k: Option<Vec<f64>>,
    pub integrals: Option<[f64; 4]>,
}

#[derive(Debug, Clone)]
pub struct GraphData {
    pub x: Vec<f32>,
    pub node_dim: usize,
    pub edge_index: Vec<[usize; 2]>,
    pub edge_attr: Vec<f32>,
    pub edge_dim: usize,
    pub pos: Vec<[f32; 3]>,
    pub eps_r: Vec<f32>,
    pub net_doping: Vec<f32>,
    pub node_volume: Vec<f32>,
    pub bc_mask: Vec<f32>,
    pub bc_potential: Vec<f32>,
    pub u: Vec<f32>,
    pub target_node: Option<Vec<f32>>,
    pub target_integral: Option<[f32; 4]>,
}

impl GraphData {
    pub fn num_nodes(&self) -> usize {
        if self.node_dim == 0 {
            0
        } else {
            self.x.len() / self.node_dim
        }
    }

    pub fn num_edges(&self) -> usize {
        self.edge_index.len()
    }

    #[inline]
    pub fn edge_attr_at(&self, edge: usize) -> &[f32] {
        let base = edge * self.edge_dim;
        &self.edge_attr[base..base + self.edge_dim]
    }

    pub fn with_operating_point(&self, op: &OperatingPoint) -> Self {
        let mut copy = self.clone();
        copy.u = op.to_vec();
        copy
    }
}

pub struct GraphMeshEncoder {
    pub k_neighbors: usize,
}

impl Default for GraphMeshEncoder {
    fn default() -> Self {
        Self { k_neighbors: 8 }
    }
}

impl GraphMeshEncoder {
    pub fn new(k_neighbors: usize) -> Self {
        Self {
            k_neighbors: k_neighbors.max(1),
        }
    }

    /// Кодирует облако узлов/тетраэдральную сетку в граф `GraphData`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        coords: &[[f64; 3]],
        materials: &[&str],
        eps_r: &[f64],
        mobility: &[f64],
        nd_plus: &[f64],
        na_minus: &[f64],
        boundary_types: &[&str],
        contact_potentials: &[f64],
        op_point: &OperatingPoint,
        tetrahedra: Option<&[[usize; 4]]>,
        node_volumes: Option<&[f64]>,
        targets: Option<GraphTargets>,
    ) -> Result<GraphData, String> {
        let n = coords.len();
        if n == 0 {
            return Err("Пустой набор узлов сетки для графового кодирования.".to_string());
        }
        for (name, len) in [
            ("materials", materials.len()),
            ("eps_r", eps_r.len()),
            ("mobility", mobility.len()),
            ("nd_plus", nd_plus.len()),
            ("na_minus", na_minus.len()),
            ("boundary_types", boundary_types.len()),
            ("contact_potentials", contact_potentials.len()),
        ] {
            if len != n {
                return Err(format!(
                    "GraphMeshEncoder: длина '{}' ({}) не совпадает с числом узлов {}",
                    name, len, n
                ));
            }
        }

        // 1. Нормированные координаты
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for p in coords {
            for d in 0..3 {
                cmin[d] = cmin[d].min(p[d]);
                cmax[d] = cmax[d].max(p[d]);
            }
        }
        let span = [
            (cmax[0] - cmin[0]).max(1e-12),
            (cmax[1] - cmin[1]).max(1e-12),
            (cmax[2] - cmin[2]).max(1e-12),
        ];

        let mat_index = |name: &str| MATERIAL_TYPES.iter().position(|&m| m == name).unwrap_or(0);
        let bc_index = |name: &str| BOUNDARY_TYPES.iter().position(|&b| b == name).unwrap_or(0);
        let vdd = op_point.vdd_scale.abs().max(1e-3);

        let mut x = vec![0.0f32; n * NODE_FEATURE_DIM];
        let mut bc_mask = vec![0.0f32; n * BOUNDARY_TYPES.len()];
        let mut bc_potential = vec![0.0f32; n];
        for i in 0..n {
            let row = &mut x[i * NODE_FEATURE_DIM..(i + 1) * NODE_FEATURE_DIM];
            for d in 0..3 {
                row[d] = ((coords[i][d] - cmin[d]) / span[d]) as f32;
            }
            let m = mat_index(materials[i]);
            row[3 + m] = 1.0;
            row[8] = (eps_r[i] / 25.0) as f32;
            row[9] = ((mobility[i].max(1e-3)).log10() / 4.0) as f32;
            row[10] = ((nd_plus[i].max(1.0)).log10() / 22.0) as f32;
            row[11] = ((na_minus[i].max(1.0)).log10() / 22.0) as f32;
            let b = bc_index(boundary_types[i]);
            row[12 + b] = 1.0;
            row[16] = (contact_potentials[i] / vdd) as f32;
            row[17] = 0.0;
            bc_mask[i * BOUNDARY_TYPES.len() + b] = 1.0;
            bc_potential[i] = contact_potentials[i] as f32;
        }

        // 2. Рёбра (из тетраэдров или k-NN), дедупликация
        let mut edge_set = std::collections::BTreeSet::<(usize, usize)>::new();
        if let Some(tets) = tetrahedra {
            if !tets.is_empty() {
                const LOCAL_EDGES: [(usize, usize); 6] =
                    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
                for tet in tets {
                    for idx in tet {
                        if *idx >= n {
                            return Err(format!(
                                "Тетраэдр содержит индекс {} при числе узлов {}",
                                idx, n
                            ));
                        }
                    }
                    for (a, b) in LOCAL_EDGES {
                        edge_set.insert((tet[a], tet[b]));
                        edge_set.insert((tet[b], tet[a]));
                    }
                }
            }
        }
        if edge_set.is_empty() && n > 1 {
            let k_eff = self.k_neighbors.min(n - 1).max(1);
            for i in 0..n {
                let mut dists: Vec<(f64, usize)> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| {
                        let dx = coords[i][0] - coords[j][0];
                        let dy = coords[i][1] - coords[j][1];
                        let dz = coords[i][2] - coords[j][2];
                        ((dx * dx + dy * dy + dz * dz).sqrt(), j)
                    })
                    .collect();
                dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                for &(_, j) in dists.iter().take(k_eff) {
                    edge_set.insert((i, j));
                    edge_set.insert((j, i));
                }
            }
        }
        let edge_index: Vec<[usize; 2]> = edge_set.into_iter().map(|(a, b)| [a, b]).collect();
        let e_count = edge_index.len();
        let mut edge_attr = vec![0.0f32; e_count * EDGE_FEATURE_DIM];
        let mut distances = Vec::with_capacity(e_count);
        for (e, [src, dst]) in edge_index.iter().enumerate() {
            let dx = coords[*dst][0] - coords[*src][0];
            let dy = coords[*dst][1] - coords[*src][1];
            let dz = coords[*dst][2] - coords[*src][2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            distances.push(dist);
            let eps_ij = 0.5 * (eps_r[*src] + eps_r[*dst]) * EPS_0;
            let conductance = eps_ij * dist; // eps_ij * A_ij / d_ij, A_ij = d^2
            edge_attr[e * EDGE_FEATURE_DIM] = 0.0; // заполним после нормировки
            edge_attr[e * EDGE_FEATURE_DIM + 1] =
                ((conductance.max(1e-30)).log10() / 20.0) as f32;
        }
        let dist_max = distances.iter().fold(0.0f64, |acc, &d| acc.max(d)).max(1e-12);
        for (e, dist) in distances.iter().enumerate() {
            edge_attr[e * EDGE_FEATURE_DIM] = (dist / dist_max) as f32;
        }

        // 3. Объёмы контрольных объёмов
        let default_volume = if distances.is_empty() {
            1e-9f64
        } else {
            median(&mut distances.clone()).max(1e-9).powi(3)
        };
        let node_volume: Vec<f32> = match node_volumes {
            Some(vols) => {
                if vols.len() != n {
                    return Err(
                        "GraphMeshEncoder: длина node_volumes не совпадает с числом узлов"
                            .to_string(),
                    );
                }
                vols.iter().map(|&v| v as f32).collect()
            }
            None => vec![default_volume as f32; n],
        };

        // 4. Таргеты
        let mut target_node = None;
        let mut target_integral = None;
        if let Some(t) = targets {
            if t.psi.len() != n || t.n.len() != n || t.p.len() != n {
                return Err("GraphMeshEncoder: таргеты должны иметь длину num_nodes".to_string());
            }
            let mut y_node = vec![0.0f32; n * 4];
            for i in 0..n {
                let temp = t
                    .temperature_k
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(op_point.temperature_k);
                y_node[i * 4] = t.psi[i] as f32;
                y_node[i * 4 + 1] = t.n[i].max(1.0).log10() as f32;
                y_node[i * 4 + 2] = t.p[i].max(1.0).log10() as f32;
                y_node[i * 4 + 3] = temp as f32;
            }
            target_node = Some(y_node);
            target_integral = t.integrals.map(|v| v.map(|x| x as f32));
        }

        Ok(GraphData {
            x,
            node_dim: NODE_FEATURE_DIM,
            edge_index,
            edge_attr,
            edge_dim: EDGE_FEATURE_DIM,
            pos: coords.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
            eps_r: eps_r.iter().map(|&v| v as f32).collect(),
            net_doping: (0..n).map(|i| (nd_plus[i] - na_minus[i]) as f32).collect(),
            node_volume,
            bc_mask,
            bc_potential,
            u: op_point.to_vec(),
            target_node,
            target_integral,
        })
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

// ============================================================================
// Примитивы: Linear, LayerNorm, активации, ГПСЧ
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
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D)) >> 32) as u32
    }

    fn next_f64(&mut self) -> f64 {
        self.next_u32() as f64 / (u32::MAX as f64 + 1.0)
    }

    fn uniform(&mut self, low: f32, high: f32) -> f32 {
        (low as f64 + (high - low) as f64 * self.next_f64()) as f32
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn act_value(activation: Activation, x: f32) -> f32 {
    match activation {
        Activation::Silu => x * sigmoid(x),
        Activation::Tanh => x.tanh(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Silu,
    Tanh,
}

impl Activation {
    pub fn from_str_id(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "silu" => Some(Activation::Silu),
            "tanh" => Some(Activation::Tanh),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct Linear {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // [out_dim, in_dim]
    bias: Vec<f32>,   // [out_dim]
    gpu_params: OnceLock<(GpuTensor<2>, GpuTensor<2>)>,
}

impl Linear {
    fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let bound = (1.0 / in_dim.max(1) as f32).sqrt();
        let weight = (0..out_dim * in_dim)
            .map(|_| rng.uniform(-bound, bound))
            .collect();
        Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0; out_dim],
            gpu_params: OnceLock::new(),
        }
    }

    fn forward_one(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }

    /// Прямой проход для матрицы строк [n, in_dim].
    fn forward_batch(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * self.out_dim];
        for node in 0..n {
            let x_row = &x[node * self.in_dim..(node + 1) * self.in_dim];
            let out_row = &mut out[node * self.out_dim..(node + 1) * self.out_dim];
            self.forward_one(x_row, out_row);
        }
        out
    }

    fn param_count(&self) -> usize {
        self.weight.len() + self.bias.len()
    }
}

fn layer_norm_batch(
    x: &[f32],
    n: usize,
    dim: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for node in 0..n {
        let row = &x[node * dim..(node + 1) * dim];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for i in 0..dim {
            let norm = ((row[i] as f64 - mean) * inv) as f32;
            out[node * dim + i] = norm * gamma[i] + beta[i];
        }
    }
    out
}

fn dropout_batch(x: &mut [f32], rng: &mut Rng, p: f32) {
    if p <= 0.0 {
        return;
    }
    let keep = 1.0 - p.clamp(0.0, 0.99);
    let scale = 1.0 / keep;
    for v in x.iter_mut() {
        if rng.next_f64() < keep as f64 {
            *v *= scale;
        } else {
            *v = 0.0;
        }
    }
}

fn gpu_linear(
    layer: &Linear,
    input: GpuTensor<2>,
    device: &WgpuDevice,
) -> GpuTensor<2> {
    let (weights, bias) = layer.gpu_params.get_or_init(|| {
        let mut transposed = vec![0.0; layer.weight.len()];
        for out_idx in 0..layer.out_dim {
            for in_idx in 0..layer.in_dim {
                transposed[in_idx * layer.out_dim + out_idx] =
                    layer.weight[out_idx * layer.in_dim + in_idx];
            }
        }

        (
            GpuTensor::<2>::from_data(
                TensorData::new(transposed, [layer.in_dim, layer.out_dim]),
                device,
            ),
            GpuTensor::<2>::from_data(
                TensorData::new(layer.bias.clone(), [1, layer.out_dim]),
                device,
            ),
        )
    });
    input.matmul(weights.clone()) + bias.clone()
}

fn gpu_activation(input: GpuTensor<2>, activation: Activation) -> GpuTensor<2> {
    match activation {
        Activation::Silu => input.clone() * (1.0 / (1.0 + (-input).exp())),
        Activation::Tanh => input.tanh(),
    }
}

fn gpu_layer_norm(
    input: GpuTensor<2>,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    device: &WgpuDevice,
) -> GpuTensor<2> {
    let dim = gamma.len();
    let mean = input.clone().mean_dim(1);
    let centered = input - mean;
    let variance = (centered.clone() * centered.clone()).mean_dim(1);
    let normalized = centered / (variance + eps).sqrt();
    let gamma = GpuTensor::<2>::from_data(
        TensorData::new(gamma.to_vec(), [1, dim]),
        device,
    );
    let beta = GpuTensor::<2>::from_data(
        TensorData::new(beta.to_vec(), [1, dim]),
        device,
    );
    normalized * gamma + beta
}

fn gpu_dropout(
    input: GpuTensor<2>,
    rng: &mut Option<&mut Rng>,
    probability: f32,
    device: &WgpuDevice,
) -> GpuTensor<2> {
    let Some(rng) = rng.as_deref_mut() else {
        return input;
    };
    if probability <= 0.0 {
        return input;
    }

    let [rows, cols] = input.dims();
    let keep = 1.0 - probability.clamp(0.0, 0.99);
    let scale = 1.0 / keep;
    let mask = (0..rows * cols)
        .map(|_| {
            if rng.next_f64() < keep as f64 {
                scale
            } else {
                0.0
            }
        })
        .collect();
    input
        * GpuTensor::<2>::from_data(TensorData::new(mask, [rows, cols]), device)
}

// ============================================================================
// GNN: конфигурация и слои
// ============================================================================

#[derive(Debug, Clone)]
pub struct GnnConfig {
    pub node_in_dim: usize,
    pub edge_in_dim: usize,
    pub global_in_dim: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub dropout: f32,
    pub activation: Activation,
    pub seed: u64,
}

impl Default for GnnConfig {
    fn default() -> Self {
        Self {
            node_in_dim: NODE_FEATURE_DIM,
            edge_in_dim: EDGE_FEATURE_DIM,
            global_in_dim: GLOBAL_FEATURE_DIM,
            hidden_dim: 128,
            num_layers: 6,
            dropout: 0.05,
            activation: Activation::Silu,
            seed: 0x5EED_2026,
        }
    }
}

impl GnnConfig {
    /// Компактная конфигурация для интерактивного UI и быстрых тестов.
    pub fn compact() -> Self {
        Self {
            hidden_dim: 24,
            num_layers: 2,
            dropout: 0.0,
            ..Self::default()
        }
    }

    fn hidden_half(&self) -> usize {
        (self.hidden_dim / 2).max(1)
    }
}

#[derive(Clone)]
struct MpBlock {
    msg1: Linear,
    msg2: Linear,
    upd1: Linear,
    upd2: Linear,
    norm_gamma: Vec<f32>,
    norm_beta: Vec<f32>,
}

impl MpBlock {
    fn new(config: &GnnConfig, rng: &mut Rng) -> Self {
        let h = config.hidden_dim;
        Self {
            msg1: Linear::new(2 * h + config.edge_in_dim + config.global_in_dim, h, rng),
            msg2: Linear::new(h, h, rng),
            upd1: Linear::new(2 * h + config.global_in_dim, h, rng),
            upd2: Linear::new(h, h, rng),
            norm_gamma: vec![1.0; h],
            norm_beta: vec![0.0; h],
        }
    }

    fn param_count(&self) -> usize {
        self.msg1.param_count()
            + self.msg2.param_count()
            + self.upd1.param_count()
            + self.upd2.param_count()
            + self.norm_gamma.len()
            + self.norm_beta.len()
    }
}

#[derive(Debug, Clone)]
pub struct GnnOutput {
    /// [num_nodes, 4]: psi, log10(n), log10(p), T.
    pub node_fields: Vec<f32>,
    /// [Id, Qg, Qd, Qs].
    pub integrals: [f32; 4],
}

impl GnnOutput {
    pub fn num_nodes(&self) -> usize {
        self.node_fields.len() / 4
    }

    pub fn psi(&self, node: usize) -> f32 {
        self.node_fields[node * 4]
    }

    pub fn log_n(&self, node: usize) -> f32 {
        self.node_fields[node * 4 + 1]
    }

    pub fn log_p(&self, node: usize) -> f32 {
        self.node_fields[node * 4 + 2]
    }

    pub fn temperature(&self, node: usize) -> f32 {
        self.node_fields[node * 4 + 3]
    }
}

pub struct SemiconductorGnn {
    config: GnnConfig,
    node_encoder_1: Linear,
    node_encoder_2: Linear,
    encoder_norm_gamma: Vec<f32>,
    encoder_norm_beta: Vec<f32>,
    layers: Vec<MpBlock>,
    field_head_1: Linear,
    field_head_2: Linear,
    attn_1: Linear,
    attn_2: Linear,
    integral_1: Linear,
    integral_2: Linear,
    integral_3: Linear,
}

impl SemiconductorGnn {
    pub fn new(config: GnnConfig) -> Self {
        let mut rng = Rng::new(config.seed);
        let h = config.hidden_dim.max(4);
        let half = (h / 2).max(1);
        let mut cfg = config;
        cfg.hidden_dim = h;
        cfg.num_layers = cfg.num_layers.max(1);
        let node_encoder_1 = Linear::new(cfg.node_in_dim + cfg.global_in_dim, h, &mut rng);
        let node_encoder_2 = Linear::new(h, h, &mut rng);
        let encoder_norm_gamma = vec![1.0; h];
        let encoder_norm_beta = vec![0.0; h];
        let layers = (0..cfg.num_layers)
            .map(|_| MpBlock::new(&cfg, &mut rng))
            .collect();
        let field_head_1 = Linear::new(h, half, &mut rng);
        let field_head_2 = Linear::new(half, 4, &mut rng);
        let attn_1 = Linear::new(h, half, &mut rng);
        let attn_2 = Linear::new(half, 1, &mut rng);
        let integral_1 = Linear::new(2 * h + cfg.global_in_dim, h, &mut rng);
        let integral_2 = Linear::new(h, half, &mut rng);
        let integral_3 = Linear::new(half, 4, &mut rng);
        Self {
            config: cfg,
            node_encoder_1,
            node_encoder_2,
            encoder_norm_gamma,
            encoder_norm_beta,
            layers,
            field_head_1,
            field_head_2,
            attn_1,
            attn_2,
            integral_1,
            integral_2,
            integral_3,
        }
    }

    pub fn config(&self) -> &GnnConfig {
        &self.config
    }

    pub fn parameter_count(&self) -> usize {
        self.node_encoder_1.param_count()
            + self.node_encoder_2.param_count()
            + self.encoder_norm_gamma.len()
            + self.encoder_norm_beta.len()
            + self.layers.iter().map(MpBlock::param_count).sum::<usize>()
            + self.field_head_1.param_count()
            + self.field_head_2.param_count()
            + self.attn_1.param_count()
            + self.attn_2.param_count()
            + self.integral_1.param_count()
            + self.integral_2.param_count()
            + self.integral_3.param_count()
    }

    pub fn backend_label(&self) -> String {
        "Burn/WGPU GNN message-passing".to_string()
    }

    fn forward_internal(
        &self,
        data: &GraphData,
        mut dropout_rng: Option<&mut Rng>,
    ) -> Result<GnnOutput, String> {
        let n = data.num_nodes();
        if n == 0 {
            return Err("GNN: пустой граф".to_string());
        }
        if data.x.len() != n * data.node_dim {
            return Err("GNN: некорректная длина матрицы признаков узлов".to_string());
        }
        if data.node_dim != self.config.node_in_dim {
            return Err(format!(
                "GNN: ожидалось {} признаков узла, получено {}",
                self.config.node_in_dim, data.node_dim
            ));
        }
        if data.edge_dim != self.config.edge_in_dim {
            return Err(format!(
                "GNN: ожидалось {} признаков ребра, получено {}",
                self.config.edge_in_dim, data.edge_dim
            ));
        }
        if data.u.len() != self.config.global_in_dim {
            return Err(format!(
                "GNN: ожидалось {} глобальных признаков, получено {}",
                self.config.global_in_dim,
                data.u.len()
            ));
        }
        if data.edge_attr.len() != data.num_edges() * data.edge_dim {
            return Err(format!(
                "GNN: ожидалось {} признаков рёбер, получено {}",
                data.num_edges() * data.edge_dim,
                data.edge_attr.len()
            ));
        }
        for edge in &data.edge_index {
            if edge[0] >= n || edge[1] >= n {
                return Err(format!(
                    "GNN: ребро [{}, {}] выходит за пределы {} узлов",
                    edge[0], edge[1], n
                ));
            }
        }

        let device = crate::backend::gpu_device();
        let h_dim = self.config.hidden_dim;
        let global_dim = self.config.global_in_dim;
        let act = self.config.activation;
        let nodes = GpuTensor::<2>::from_data(
            TensorData::new(data.x.clone(), [n, data.node_dim]),
            &device,
        );
        let global = GpuTensor::<2>::from_data(
            TensorData::new(data.u.clone(), [1, global_dim]),
            &device,
        );
        let global_nodes = global.clone().repeat_dim(0, n);

        let mut h = gpu_linear(
            &self.node_encoder_1,
            GpuTensor::cat(vec![nodes, global_nodes.clone()], 1),
            &device,
        );
        h = gpu_activation(h, act);
        h = gpu_dropout(h, &mut dropout_rng, self.config.dropout, &device);
        h = gpu_layer_norm(
            h,
            &self.encoder_norm_gamma,
            &self.encoder_norm_beta,
            1e-5,
            &device,
        );
        h = gpu_activation(gpu_linear(&self.node_encoder_2, h, &device), act);

        for layer in &self.layers {
            let edge_count = data.num_edges();
            let aggregate = if edge_count == 0 {
                GpuTensor::<2>::zeros([n, h_dim], &device)
            } else {
                let src_indices = data
                    .edge_index
                    .iter()
                    .map(|edge| {
                        i32::try_from(edge[0])
                            .map_err(|_| "GNN source node index exceeds GPU index range".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let dst_indices = data
                    .edge_index
                    .iter()
                    .map(|edge| {
                        i32::try_from(edge[1])
                            .map_err(|_| "GNN destination node index exceeds GPU index range".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let src = GpuIndexTensor::from_data(
                    TensorData::new(src_indices, [edge_count]),
                    &device,
                );
                let dst = GpuIndexTensor::from_data(
                    TensorData::new(dst_indices, [edge_count]),
                    &device,
                );
                let edge_attr = GpuTensor::<2>::from_data(
                    TensorData::new(data.edge_attr.clone(), [edge_count, data.edge_dim]),
                    &device,
                );
                let global_edges = global.clone().repeat_dim(0, edge_count);
                let msg_input = GpuTensor::cat(
                    vec![
                        h.clone().select(0, src),
                        h.clone().select(0, dst.clone()),
                        edge_attr,
                        global_edges,
                    ],
                    1,
                );
                let messages = gpu_activation(
                    gpu_linear(
                        &layer.msg2,
                        gpu_activation(gpu_linear(&layer.msg1, msg_input, &device), act),
                        &device,
                    ),
                    act,
                );
                GpuTensor::<2>::zeros([n, h_dim], &device).select_assign(
                    0,
                    dst,
                    messages,
                    IndexingUpdateOp::Add,
                )
            };
            let aggregate = gpu_dropout(
                aggregate,
                &mut dropout_rng,
                self.config.dropout,
                &device,
            );
            let update_input =
                GpuTensor::cat(vec![h.clone(), aggregate, global_nodes.clone()], 1);
            let update = gpu_linear(
                &layer.upd2,
                gpu_activation(gpu_linear(&layer.upd1, update_input, &device), act),
                &device,
            );
            let update = gpu_dropout(update, &mut dropout_rng, self.config.dropout, &device);
            h = gpu_layer_norm(
                h + update,
                &layer.norm_gamma,
                &layer.norm_beta,
                1e-5,
                &device,
            );
        }

        let node_fields = gpu_linear(
            &self.field_head_2,
            gpu_activation(gpu_linear(&self.field_head_1, h.clone(), &device), act),
            &device,
        )
        .into_data()
        .to_vec::<f32>()
        .map_err(|error| format!("GNN GPU node-field readback failed: {error}"))?;

        let attention = gpu_linear(
            &self.attn_2,
            gpu_linear(&self.attn_1, h.clone(), &device).tanh(),
            &device,
        );
        let attention = ((-attention).exp() + 1.0).recip();
        let pooled_attention =
            (h.clone() * attention.clone()).sum_dim(0) / (attention.sum_dim(0) + 1e-8);
        let graph_repr = GpuTensor::cat(vec![pooled_attention, h.mean_dim(0), global], 1);
        let integral_hidden = gpu_activation(
            gpu_linear(&self.integral_1, graph_repr, &device),
            act,
        );
        let integral_hidden = gpu_activation(
            gpu_linear(&self.integral_2, integral_hidden, &device),
            act,
        );
        let integrals = gpu_linear(&self.integral_3, integral_hidden, &device)
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| format!("GNN GPU integral readback failed: {error}"))?;

        Ok(GnnOutput {
            node_fields,
            integrals: [integrals[0], integrals[1], integrals[2], integrals[3]],
        })
    }

    #[allow(dead_code)]
    fn forward_cpu(
        &self,
        data: &GraphData,
        mut dropout_rng: Option<&mut Rng>,
    ) -> Result<GnnOutput, String> {
        let n = data.num_nodes();
        if n == 0 {
            return Err("GNN: пустой граф".to_string());
        }
        if data.node_dim != self.config.node_in_dim {
            return Err(format!(
                "GNN: ожидалось {} признаков узла, получено {}",
                self.config.node_in_dim, data.node_dim
            ));
        }
        if data.edge_dim != self.config.edge_in_dim {
            return Err(format!(
                "GNN: ожидалось {} признаков ребра, получено {}",
                self.config.edge_in_dim, data.edge_dim
            ));
        }
        if data.u.len() != self.config.global_in_dim {
            return Err(format!(
                "GNN: ожидалось {} глобальных признаков, получено {}",
                self.config.global_in_dim,
                data.u.len()
            ));
        }
        for e in &data.edge_index {
            if e[0] >= n || e[1] >= n {
                return Err(format!(
                    "GNN: ребро [{}, {}] выходит за пределы {} узлов",
                    e[0], e[1], n
                ));
            }
        }
        let h_dim = self.config.hidden_dim;
        let global_dim = self.config.global_in_dim;
        let act = self.config.activation;

        // encoder: concat(x, u) -> Linear -> act -> LayerNorm -> Linear -> act
        let mut enc_in = vec![0.0f32; n * (self.config.node_in_dim + global_dim)];
        for node in 0..n {
            let dst = node * (self.config.node_in_dim + global_dim);
            enc_in[dst..dst + self.config.node_in_dim]
                .copy_from_slice(&data.x[node * self.config.node_in_dim..(node + 1) * self.config.node_in_dim]);
            enc_in[dst + self.config.node_in_dim..dst + self.config.node_in_dim + global_dim]
                .copy_from_slice(&data.u);
        }
        let mut h = self.node_encoder_1.forward_batch(&enc_in, n);
        for v in h.iter_mut() {
            *v = act_value(act, *v);
        }
        if let Some(rng) = dropout_rng.as_deref_mut() {
            dropout_batch(&mut h, rng, self.config.dropout);
        }
        h = layer_norm_batch(
            &h,
            n,
            h_dim,
            &self.encoder_norm_gamma,
            &self.encoder_norm_beta,
            1e-5,
        );
        h = self.node_encoder_2.forward_batch(&h, n);
        for v in h.iter_mut() {
            *v = act_value(act, *v);
        }

        // message passing layers
        let msg_in_dim = 2 * h_dim + self.config.edge_in_dim + global_dim;
        let upd_in_dim = 2 * h_dim + global_dim;
        for layer in &self.layers {
            let mut agg = vec![0.0f32; n * h_dim];
            let mut msg_in = vec![0.0f32; msg_in_dim];
            let mut msg_tmp = vec![0.0f32; h_dim];
            let mut msg_out = vec![0.0f32; h_dim];
            for (edge_idx, [src, dst]) in data.edge_index.iter().enumerate() {
                let mut cursor = 0;
                msg_in[cursor..cursor + h_dim]
                    .copy_from_slice(&h[src * h_dim..(src + 1) * h_dim]);
                cursor += h_dim;
                msg_in[cursor..cursor + h_dim]
                    .copy_from_slice(&h[dst * h_dim..(dst + 1) * h_dim]);
                cursor += h_dim;
                let attr = data.edge_attr_at(edge_idx);
                msg_in[cursor..cursor + self.config.edge_in_dim].copy_from_slice(attr);
                cursor += self.config.edge_in_dim;
                msg_in[cursor..cursor + global_dim].copy_from_slice(&data.u);
                layer.msg1.forward_one(&msg_in, &mut msg_tmp);
                for v in msg_tmp.iter_mut() {
                    *v = act_value(act, *v);
                }
                layer.msg2.forward_one(&msg_tmp, &mut msg_out);
                for v in msg_out.iter_mut() {
                    *v = act_value(act, *v);
                }
                for i in 0..h_dim {
                    agg[dst * h_dim + i] += msg_out[i];
                }
            }
            if let Some(rng) = dropout_rng.as_deref_mut() {
                dropout_batch(&mut agg, rng, self.config.dropout);
            }
            // update: norm(h + upd2(act(upd1(concat(h, agg, u)))))
            let mut upd_in = vec![0.0f32; upd_in_dim];
            let mut upd_tmp = vec![0.0f32; h_dim];
            let mut upd_out = vec![0.0f32; h_dim];
            let mut h_next = vec![0.0f32; n * h_dim];
            for node in 0..n {
                let mut cursor = 0;
                upd_in[cursor..cursor + h_dim]
                    .copy_from_slice(&h[node * h_dim..(node + 1) * h_dim]);
                cursor += h_dim;
                upd_in[cursor..cursor + h_dim]
                    .copy_from_slice(&agg[node * h_dim..(node + 1) * h_dim]);
                cursor += h_dim;
                upd_in[cursor..cursor + global_dim].copy_from_slice(&data.u);
                layer.upd1.forward_one(&upd_in, &mut upd_tmp);
                for v in upd_tmp.iter_mut() {
                    *v = act_value(act, *v);
                }
                layer.upd2.forward_one(&upd_tmp, &mut upd_out);
                if let Some(rng) = dropout_rng.as_deref_mut() {
                    dropout_batch(&mut upd_out, rng, self.config.dropout);
                }
                for i in 0..h_dim {
                    h_next[node * h_dim + i] = h[node * h_dim + i] + upd_out[i];
                }
            }
            h = layer_norm_batch(&h_next, n, h_dim, &layer.norm_gamma, &layer.norm_beta, 1e-5);
        }

        // node field head
        let mut node_fields = vec![0.0f32; n * 4];
        let half = self.config.hidden_half();
        let mut tmp_half = vec![0.0f32; half];
        for node in 0..n {
            let h_row = &h[node * h_dim..(node + 1) * h_dim];
            self.field_head_1.forward_one(h_row, &mut tmp_half);
            for v in tmp_half.iter_mut() {
                *v = act_value(act, *v);
            }
            let out_row = &mut node_fields[node * 4..(node + 1) * 4];
            self.field_head_2.forward_one(&tmp_half, out_row);
        }

        // attention pooling + mean pooling
        let mut sum_attn = vec![0.0f32; h_dim];
        let mut sum_weights = 0.0f32;
        let mut sum_mean = vec![0.0f32; h_dim];
        let mut attn_tmp = vec![0.0f32; half];
        let mut attn_logit = [0.0f32; 1];
        for node in 0..n {
            let h_row = &h[node * h_dim..(node + 1) * h_dim];
            self.attn_1.forward_one(h_row, &mut attn_tmp);
            for v in attn_tmp.iter_mut() {
                *v = v.tanh();
            }
            self.attn_2.forward_one(&attn_tmp, &mut attn_logit);
            let weight = sigmoid(attn_logit[0]);
            sum_weights += weight;
            for i in 0..h_dim {
                sum_attn[i] += h_row[i] * weight;
                sum_mean[i] += h_row[i];
            }
        }
        let denom = sum_weights + 1e-8;
        let inv_n = 1.0 / n as f32;
        let mut graph_repr = vec![0.0f32; 2 * h_dim + global_dim];
        for i in 0..h_dim {
            graph_repr[i] = sum_attn[i] / denom;
            graph_repr[h_dim + i] = sum_mean[i] * inv_n;
        }
        graph_repr[2 * h_dim..].copy_from_slice(&data.u);

        let mut int_h = self.integral_1.forward_batch(&graph_repr, 1);
        for v in int_h.iter_mut() {
            *v = act_value(act, *v);
        }
        let mut int_half = self.integral_2.forward_batch(&int_h, 1);
        for v in int_half.iter_mut() {
            *v = act_value(act, *v);
        }
        let integrals_vec = self.integral_3.forward_batch(&int_half, 1);
        let integrals = [
            *integrals_vec.first().unwrap_or(&0.0),
            *integrals_vec.get(1).unwrap_or(&0.0),
            *integrals_vec.get(2).unwrap_or(&0.0),
            *integrals_vec.get(3).unwrap_or(&0.0),
        ];
        let _ = &mut int_h;
        Ok(GnnOutput {
            node_fields,
            integrals,
        })
    }

    pub fn forward(&self, data: &GraphData) -> Result<GnnOutput, String> {
        self.forward_internal(data, None)
    }

    pub fn predict_with_uncertainty(
        &self,
        data: &GraphData,
        mc_samples: usize,
    ) -> Result<GnnUncertainty, String> {
        let samples = mc_samples.max(1);
        let base = self.forward(data)?;
        let mut fields_samples = Vec::with_capacity(samples);
        let mut integral_samples = Vec::with_capacity(samples);
        fields_samples.push(base.node_fields.clone());
        integral_samples.push(base.integrals);
        for s in 1..samples {
            let mut rng = Rng::new(self.config.seed ^ (s as u64).wrapping_mul(0x9E37_79B9));
            let out = self.forward_internal(data, Some(&mut rng))?;
            fields_samples.push(out.node_fields);
            integral_samples.push(out.integrals);
        }
        let nodes = base.num_nodes();
        let mut fields_mean = vec![0.0f32; nodes * 4];
        let mut fields_std = vec![0.0f32; nodes * 4];
        for node in 0..nodes {
            for f in 0..4 {
                let idx = node * 4 + f;
                let mean = fields_samples
                    .iter()
                    .map(|s| s[idx] as f64)
                    .sum::<f64>()
                    / samples as f64;
                let var = fields_samples
                    .iter()
                    .map(|s| {
                        let d = s[idx] as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / samples as f64;
                fields_mean[idx] = mean as f32;
                fields_std[idx] = var.sqrt() as f32;
            }
        }
        let mut integral_mean = [0.0f32; 4];
        let mut integral_std = [0.0f32; 4];
        let mut max_rel = 0.0f32;
        for i in 0..4 {
            let mean = integral_samples
                .iter()
                .map(|s| s[i] as f64)
                .sum::<f64>()
                / samples as f64;
            let var = integral_samples
                .iter()
                .map(|s| {
                    let d = s[i] as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / samples as f64;
            integral_mean[i] = mean as f32;
            integral_std[i] = var.sqrt() as f32;
            let rel = (integral_std[i] / (integral_mean[i].abs() + 1e-9)) as f64;
            if rel > max_rel as f64 {
                max_rel = rel as f32;
            }
        }
        Ok(GnnUncertainty {
            node_fields_mean: fields_mean,
            node_fields_std: fields_std,
            integral_mean,
            integral_std,
            relative_uncertainty: max_rel,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GnnUncertainty {
    pub node_fields_mean: Vec<f32>,
    pub node_fields_std: Vec<f32>,
    pub integral_mean: [f32; 4],
    pub integral_std: [f32; 4],
    pub relative_uncertainty: f32,
}

// ============================================================================
// PINN-функция потерь
// ============================================================================

#[derive(Debug, Clone)]
pub struct PhysicsInformedLoss {
    pub alpha_data: f64,
    pub beta_poisson: f64,
    pub gamma_continuity: f64,
    pub delta_bc: f64,
    pub zeta_charge: f64,
}

impl Default for PhysicsInformedLoss {
    fn default() -> Self {
        Self {
            alpha_data: 1.0,
            beta_poisson: 0.1,
            gamma_continuity: 0.05,
            delta_bc: 0.5,
            zeta_charge: 0.2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PinnLossReport {
    pub total: f64,
    pub l_data: f64,
    pub l_poisson: f64,
    pub l_continuity: f64,
    pub l_bc: f64,
    pub l_charge: f64,
}

impl PinnLossReport {
    pub fn to_json(&self) -> Value {
        json!({
            "total": self.total,
            "l_data": self.l_data,
            "l_poisson": self.l_poisson,
            "l_continuity": self.l_continuity,
            "l_bc": self.l_bc,
            "l_charge": self.l_charge,
        })
    }
}

impl PhysicsInformedLoss {
    pub fn evaluate(&self, pred: &GnnOutput, data: &GraphData) -> Result<PinnLossReport, String> {
        let n_nodes = data.num_nodes();
        if pred.num_nodes() != n_nodes {
            return Err("PINN: число узлов предсказания не совпадает с графом".to_string());
        }
        let mut psi = vec![0.0f64; n_nodes];
        let mut n_density = vec![0.0f64; n_nodes];
        let mut p_density = vec![0.0f64; n_nodes];
        for i in 0..n_nodes {
            psi[i] = pred.psi(i) as f64;
            let log_n = (pred.log_n(i) as f64).clamp(0.0, 24.0);
            let log_p = (pred.log_p(i) as f64).clamp(0.0, 24.0);
            n_density[i] = 10.0f64.powf(log_n);
            p_density[i] = 10.0f64.powf(log_p);
        }

        // 1. L_data
        let mut l_data = 0.0f64;
        if let Some(y_node) = &data.target_node {
            if y_node.len() == pred.node_fields.len() {
                let mut sum = 0.0f64;
                for (&p, &t) in pred.node_fields.iter().zip(y_node.iter()) {
                    let d = p as f64 - t as f64;
                    sum += d * d;
                }
                l_data += sum / pred.node_fields.len().max(1) as f64;
            }
        }
        if let Some(y_int) = data.target_integral.as_ref() {
            let t_int = pred.integrals;
            let mut sum = 0.0f64;
            for i in 0..4 {
                let d = t_int[i] as f64 - y_int[i] as f64;
                sum += d * d;
            }
            l_data += sum / 4.0;
        }

        // 2. L_poisson
        let mut div_flux = vec![0.0f64; n_nodes];
        for (e, [src, dst]) in data.edge_index.iter().enumerate() {
            let a = &data.pos[*dst];
            let b = &data.pos[*src];
            let dx = a[0] as f64 - b[0] as f64;
            let dy = a[1] as f64 - b[1] as f64;
            let dz = a[2] as f64 - b[2] as f64;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let eps_edge =
                0.5 * (data.eps_r[*src] as f64 + data.eps_r[*dst] as f64) * EPS_0;
            let flux = eps_edge * (psi[*dst] - psi[*src]) / (dist * dist);
            div_flux[*src] += flux;
            let _ = e;
        }
        let mut poisson_sq = 0.0f64;
        for i in 0..n_nodes {
            let rho = Q_ELECTRON * (p_density[i] - n_density[i] + data.net_doping[i] as f64);
            let res = (div_flux[i] + rho) * 1e-12;
            poisson_sq += res * res;
        }
        let l_poisson = poisson_sq / n_nodes as f64;

        // 3. L_continuity
        let ni = 1.0e10f64;
        let tau_srh = 1.0e-7f64;
        let c_auger = 1.0e-30f64;
        let mut cont_sq = 0.0f64;
        for i in 0..n_nodes {
            let nn = n_density[i];
            let pp = p_density[i];
            let np_minus = nn * pp - ni * ni;
            let r_srh = np_minus / (tau_srh * (nn + pp + 2.0 * ni));
            let r_auger = c_auger * (nn + pp) * np_minus;
            let recomb = (r_srh + r_auger) * 1e-22;
            cont_sq += recomb * recomb;
        }
        let l_continuity = cont_sq / n_nodes as f64;

        // 4. L_bc
        let mut bc_sq = 0.0f64;
        let mut bc_count = 0usize;
        for i in 0..n_nodes {
            let base = i * BOUNDARY_TYPES.len();
            if base + 1 < data.bc_mask.len() && data.bc_mask[base + 1] > 0.5 {
                let d = psi[i] - data.bc_potential[i] as f64;
                bc_sq += d * d;
                bc_count += 1;
            }
        }
        let l_bc = if bc_count > 0 {
            bc_sq / bc_count as f64
        } else {
            0.0
        };

        // 5. L_charge (сохранение заряда: Qg + Qd + Qs = 0)
        let q_sum = pred.integrals[1] as f64 + pred.integrals[2] as f64 + pred.integrals[3] as f64;
        let l_charge = (q_sum * 1e15).powi(2);

        let total = self.alpha_data * l_data
            + self.beta_poisson * l_poisson
            + self.gamma_continuity * l_continuity
            + self.delta_bc * l_bc
            + self.zeta_charge * l_charge;
        Ok(PinnLossReport {
            total,
            l_data,
            l_poisson,
            l_continuity,
            l_bc,
            l_charge,
        })
    }
}

// ============================================================================
// G5: якобиан, гейты качества
// ============================================================================

#[derive(Debug, Clone)]
pub struct IvJacobian {
    pub id: f64,
    pub qg: f64,
    pub gm: f64,
    pub gds: f64,
    pub gmb: f64,
    pub cgg: f64,
    pub cgd: f64,
}

impl IvJacobian {
    pub fn to_json(&self) -> Value {
        json!({
            "Id": self.id,
            "Qg": self.qg,
            "gm": self.gm,
            "gds": self.gds,
            "gmb": self.gmb,
            "Cgg": self.cgg,
            "Cgd": self.cgd,
        })
    }
}

/// Вычисляет Id, Qg, gm, gds, gmb, Cgg, Cgd конечными разностями по рабочей точке.
pub fn compute_iv_jacobian(
    model: &SemiconductorGnn,
    base_graph: &GraphData,
    vg: f64,
    vd: f64,
    vb: f64,
    temperature_k: f64,
    device_family: &str,
    vdd_scale: f64,
) -> Result<IvJacobian, String> {
    let op = |vg: f64, vd: f64, vb: f64| OperatingPoint {
        vg,
        vd,
        vb,
        temperature_k,
        device_family: device_family.to_string(),
        vdd_scale,
    };
    let center = model.forward(&base_graph.with_operating_point(&op(vg, vd, vb)))?;
    let eps = 1e-3;

    let id_p = model.forward(&base_graph.with_operating_point(&op(vg + eps, vd, vb)))?;
    let id_m = model.forward(&base_graph.with_operating_point(&op(vg - eps, vd, vb)))?;
    let gm = (id_p.integrals[0] as f64 - id_m.integrals[0] as f64) / (2.0 * eps);
    let cgg = (id_p.integrals[1] as f64 - id_m.integrals[1] as f64) / (2.0 * eps);

    let d_p = model.forward(&base_graph.with_operating_point(&op(vg, vd + eps, vb)))?;
    let d_m = model.forward(&base_graph.with_operating_point(&op(vg, vd - eps, vb)))?;
    let gds = (d_p.integrals[0] as f64 - d_m.integrals[0] as f64) / (2.0 * eps);
    let cgd = -(d_p.integrals[1] as f64 - d_m.integrals[1] as f64) / (2.0 * eps);

    let b_p = model.forward(&base_graph.with_operating_point(&op(vg, vd, vb + eps)))?;
    let b_m = model.forward(&base_graph.with_operating_point(&op(vg, vd, vb - eps)))?;
    let gmb = (b_p.integrals[0] as f64 - b_m.integrals[0] as f64) / (2.0 * eps);

    Ok(IvJacobian {
        id: center.integrals[0] as f64,
        qg: center.integrals[1] as f64,
        gm,
        gds,
        gmb,
        cgg,
        cgd,
    })
}

#[derive(Debug, Clone)]
pub struct QualityGateReport {
    pub passed: bool,
    pub is_monotonic: bool,
    pub max_second_derivative_jump: f64,
    pub spurious_extrema_count: usize,
    pub details: Vec<String>,
}

impl QualityGateReport {
    pub fn to_json(&self) -> Value {
        json!({
            "passed": self.passed,
            "is_monotonic": self.is_monotonic,
            "max_second_derivative_jump": self.max_second_derivative_jump,
            "spurious_extrema_count": self.spurious_extrema_count,
            "details": self.details,
        })
    }

    pub fn summary(&self) -> String {
        if self.passed {
            "Проверка ВАХ пройдена".to_string()
        } else {
            format!("Проверка ВАХ не пройдена: {}", self.details.join("; "))
        }
    }
}

fn gradient_1d(y: &[f64], x: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut g = vec![0.0f64; n];
    if n < 2 {
        return g;
    }
    let dx0 = x[1] - x[0];
    g[0] = if dx0.abs() > 1e-30 {
        (y[1] - y[0]) / dx0
    } else {
        0.0
    };
    for i in 1..n - 1 {
        let dx = x[i + 1] - x[i - 1];
        g[i] = if dx.abs() > 1e-30 {
            (y[i + 1] - y[i - 1]) / dx
        } else {
            0.0
        };
    }
    let dxn = x[n - 1] - x[n - 2];
    g[n - 1] = if dxn.abs() > 1e-30 {
        (y[n - 1] - y[n - 2]) / dxn
    } else {
        0.0
    };
    g
}

pub fn check_iv_quality_gates(
    vg_grid: &[f64],
    id_curve: &[f64],
    max_d2_jump_ratio: f64,
) -> QualityGateReport {
    let mut details = Vec::new();
    if vg_grid.len() < 5 || vg_grid.len() != id_curve.len() {
        return QualityGateReport {
            passed: false,
            is_monotonic: false,
            max_second_derivative_jump: f64::INFINITY,
            spurious_extrema_count: 0,
            details: vec!["Недостаточно точек для проверки ВАХ".to_string()],
        };
    }
    if id_curve.iter().any(|v| !v.is_finite()) {
        return QualityGateReport {
            passed: false,
            is_monotonic: false,
            max_second_derivative_jump: f64::INFINITY,
            spurious_extrema_count: 0,
            details: vec!["ВАХ содержит нечисловые значения".to_string()],
        };
    }
    let d1 = gradient_1d(id_curve, vg_grid);
    let is_monotonic = d1.iter().all(|&v| v >= -1e-12);
    if !is_monotonic {
        details.push(
            "Нарушена монотонность ВАХ (обнаружены участки отрицательной крутизны gm < 0)."
                .to_string(),
        );
    }
    let mut sign_changes = 0usize;
    let mut prev_sign = 0i32;
    for &v in &d1 {
        let s = if v > 0.0 {
            1
        } else if v < 0.0 {
            -1
        } else {
            0
        };
        if s != 0 {
            if prev_sign != 0 && s != prev_sign {
                sign_changes += 1;
            }
            prev_sign = s;
        }
    }
    if sign_changes > 0 {
        details.push(format!(
            "Обнаружены ложные локальные экстремумы ({}) — эффект Рунге.",
            sign_changes
        ));
    }
    // Вторая производная по трёхточечному шаблону; края приравниваем соседним,
    // чтобы односторонняя разность на границе не создавала ложный скачок C^2.
    let n = vg_grid.len();
    let mut d2 = vec![0.0f64; n];
    for i in 1..n - 1 {
        let h = 0.5 * (vg_grid[i + 1] - vg_grid[i - 1]);
        if h.abs() > 1e-30 {
            d2[i] = (id_curve[i + 1] - 2.0 * id_curve[i] + id_curve[i - 1]) / (h * h);
        }
    }
    if n >= 2 {
        d2[0] = d2[1];
        d2[n - 1] = d2[n - 2];
    }
    let jumps: Vec<f64> = d2
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .collect();
    let max_ratio = if jumps.is_empty() {
        0.0
    } else {
        let mut sorted = jumps.clone();
        let med = median(&mut sorted).abs();
        let d2_scale = d2.iter().fold(0.0f64, |a, &b| a.max(b.abs())).max(1e-12);
        let median_jump = med.max(1e-4 * d2_scale).max(1e-15);
        let max_jump = jumps.iter().fold(0.0f64, |a, &b| a.max(b));
        max_jump / median_jump
    };
    if max_ratio > max_d2_jump_ratio {
        details.push(format!(
            "Нарушена C^2-гладкость: скачок второй производной в {:.2} раз выше медианы.",
            max_ratio
        ));
    }
    let passed = is_monotonic && sign_changes == 0 && max_ratio <= max_d2_jump_ratio;
    QualityGateReport {
        passed,
        is_monotonic,
        max_second_derivative_jump: max_ratio,
        spurious_extrema_count: sign_changes,
        details,
    }
}

// ============================================================================
// G6: warm start
// ============================================================================

#[derive(Debug, Clone)]
pub struct GnnWarmStart {
    pub psi_0: Vec<f64>,
    pub n_0: Vec<f64>,
    pub p_0: Vec<f64>,
    pub temperature_0: Vec<f64>,
    pub id_est: f64,
    pub qg_est: f64,
    pub qd_est: f64,
    pub qs_est: f64,
}

impl GnnWarmStart {
    pub fn to_json(&self) -> Value {
        json!({
            "psi_0": self.psi_0,
            "n_0": self.n_0,
            "p_0": self.p_0,
            "temperature_0": self.temperature_0,
            "Id_est": self.id_est,
            "Qg_est": self.qg_est,
            "Qd_est": self.qd_est,
            "Qs_est": self.qs_est,
        })
    }
}

pub fn prepare_warm_start(
    model: &SemiconductorGnn,
    graph: &GraphData,
) -> Result<GnnWarmStart, String> {
    let out = model.forward(graph)?;
    let n = out.num_nodes();
    let mut psi_0 = Vec::with_capacity(n);
    let mut n_0 = Vec::with_capacity(n);
    let mut p_0 = Vec::with_capacity(n);
    let mut temperature_0 = Vec::with_capacity(n);
    for i in 0..n {
        psi_0.push(out.psi(i) as f64);
        n_0.push(10.0f64.powf((out.log_n(i) as f64).clamp(0.0, 24.0)));
        p_0.push(10.0f64.powf((out.log_p(i) as f64).clamp(0.0, 24.0)));
        temperature_0.push(out.temperature(i) as f64);
    }
    Ok(GnnWarmStart {
        psi_0,
        n_0,
        p_0,
        temperature_0,
        id_est: out.integrals[0] as f64,
        qg_est: out.integrals[1] as f64,
        qd_est: out.integrals[2] as f64,
        qs_est: out.integrals[3] as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_graph() -> GraphData {
        let coords = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let encoder = GraphMeshEncoder::new(2);
        let targets = GraphTargets {
            psi: vec![0.0, 0.2, 0.4, 0.6, 0.8],
            n: vec![1e16; 5],
            p: vec![1e10; 5],
            temperature_k: None,
            integrals: Some([1e-3, 1e-15, -0.5e-15, -0.5e-15]),
        };
        encoder
            .encode(
                &coords,
                &["channel_body", "gate_oxide", "metal_contact", "channel_body", "channel_body"],
                &[11.7, 3.9, 1.0, 11.7, 11.7],
                &[1000.0, 10.0, 1.0, 1000.0, 1000.0],
                &[1e18, 0.0, 0.0, 1e18, 1e18],
                &[0.0, 0.0, 0.0, 0.0, 0.0],
                &["interior", "interior", "dirichlet", "interior", "interior"],
                &[0.0, 0.0, 0.5, 0.0, 0.0],
                &OperatingPoint::default(),
                None,
                None,
                Some(targets),
            )
            .unwrap()
    }

    #[test]
    fn encoder_builds_expected_graph_layout() {
        let graph = sample_graph();
        assert_eq!(graph.num_nodes(), 5);
        assert_eq!(graph.node_dim, NODE_FEATURE_DIM);
        assert!(graph.num_edges() > 0);
        assert_eq!(graph.u.len(), GLOBAL_FEATURE_DIM);
        assert!(graph.target_node.is_some());
        assert_eq!(graph.edge_attr.len(), graph.num_edges() * EDGE_FEATURE_DIM);
        // Проверка one-hot материала/границы и нормировки координаты
        assert_eq!(graph.x[3], 1.0); // channel_body
        assert!(graph.eps_r[0] > 11.0);
        assert!((graph.bc_potential[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn gnn_forward_and_uncertainty_are_finite() {
        let graph = sample_graph();
        let model = SemiconductorGnn::new(GnnConfig::compact());
        let out = model.forward(&graph).unwrap();
        assert_eq!(out.node_fields.len(), graph.num_nodes() * 4);
        assert!(out.node_fields.iter().all(|v| v.is_finite()));
        assert!(out.integrals.iter().all(|v| v.is_finite()));
        let unc = model.predict_with_uncertainty(&graph, 3).unwrap();
        assert_eq!(unc.node_fields_mean.len(), graph.num_nodes() * 4);
        assert!(unc.node_fields_std.iter().all(|v| v.is_finite()));
        assert!(unc.relative_uncertainty.is_finite());
        assert!(model.parameter_count() > 0);
    }

    #[test]
    fn pinn_loss_returns_all_components() {
        let graph = sample_graph();
        let model = SemiconductorGnn::new(GnnConfig::compact());
        let out = model.forward(&graph).unwrap();
        let loss = PhysicsInformedLoss::default().evaluate(&out, &graph).unwrap();
        assert!(loss.total.is_finite());
        assert!(loss.l_data >= 0.0);
        assert!(loss.l_poisson >= 0.0);
        assert!(loss.l_continuity >= 0.0);
        assert!(loss.l_bc >= 0.0);
        assert!(loss.l_charge >= 0.0);
    }

    #[test]
    fn jacobian_and_warm_start_work() {
        let graph = sample_graph();
        let model = SemiconductorGnn::new(GnnConfig::compact());
        let jac = compute_iv_jacobian(
            &model,
            &graph,
            0.8,
            0.5,
            0.0,
            300.0,
            "planar_mosfet",
            1.2,
        )
        .unwrap();
        assert!(jac.id.is_finite() && jac.gm.is_finite() && jac.gds.is_finite());
        assert!(jac.cgg.is_finite() && jac.cgd.is_finite());
        let warm = prepare_warm_start(&model, &graph).unwrap();
        assert_eq!(warm.psi_0.len(), graph.num_nodes());
        assert!(warm.n_0.iter().all(|v| *v >= 1e0 && v.is_finite()));
        assert!(warm.p_0.iter().all(|v| *v >= 1e0 && v.is_finite()));
        assert!(warm.to_json().get("Id_est").is_some());
    }

    #[test]
    fn quality_gate_accepts_smooth_and_rejects_oscillating_curve() {
        let vg: Vec<f64> = (0..25).map(|i| i as f64 * 0.05).collect();
        let smooth: Vec<f64> = vg
            .iter()
            .map(|&v| 0.01 * v * v + 0.02 * v + 1e-3)
            .collect();
        let report = check_iv_quality_gates(&vg, &smooth, 5.0);
        assert!(report.is_monotonic);
        assert!(report.passed, "{:?}", report.details);

        let oscillating: Vec<f64> = vg
            .iter()
            .map(|&v| v + 0.15 * (12.0 * v).sin())
            .collect();
        let bad = check_iv_quality_gates(&vg, &oscillating, 2.0);
        assert!(!bad.passed);
        assert!(!bad.is_monotonic || bad.spurious_extrema_count > 0);
        let too_short = check_iv_quality_gates(&vg[..3], &[0.0, 1.0, 2.0], 5.0);
        assert!(!too_short.passed);
    }
}
