//! Кристаллическая решётка прибора: генерация узлов, дефекты и поле
//! деформации/энергии с расчётом на GPU (wgpu) и CPU-фолбэком.
//!
//! Снимок решётки сериализуется в Apache Parquet (см. `parquet`), что позволяет
//! визуализировать в UI не только узлы, но и колонки/страницы Parquet.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::gpu::{GpuRuntime, LatticeFieldParams as GpuLatticeParams};
use tspice_domain::domain::{DeviceKind, DomainError};
use tspice_domain::geometry::{geometry_for_kind, DeviceGeometry};
use tspice_domain::parquet::{read_parquet, write_parquet, ColumnData, ParquetTable};

pub const MAX_LATTICE_SITES: usize = 250_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatticeDefect {
    pub x_nm: f64,
    pub y_nm: f64,
    pub z_nm: f64,
    pub strength: f32,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatticeMetrics {
    pub total_sites: usize,
    pub defect_count: usize,
    pub vacancy_count: usize,
    pub interstitial_count: usize,
    pub mean_strain: f64,
    pub max_abs_strain: f64,
    pub mean_energy: f64,
    pub max_energy: f64,
    pub mean_nearest_defect_nm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatticeSnapshot {
    pub device_kind: String,
    pub material: String,
    pub structure: String,
    pub a_nm: f64,
    pub repeats: [usize; 3],
    pub temperature_k: f32,
    pub coords_nm: Vec<[f32; 3]>,
    pub strain_x: Vec<f32>,
    pub strain_y: Vec<f32>,
    pub defect_energy: Vec<f32>,
    pub nearest_defect_nm: Vec<f32>,
    pub site_type: Vec<i32>,
    pub defects: Vec<LatticeDefect>,
    pub backend: String,
    pub metrics: LatticeMetrics,
}

impl LatticeSnapshot {
    pub fn len(&self) -> usize {
        self.coords_nm.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coords_nm.is_empty()
    }

    pub fn selected_column(&self, name: &str) -> Option<Vec<f32>> {
        match name {
            "strain_x" => Some(self.strain_x.clone()),
            "strain_y" => Some(self.strain_y.clone()),
            "defect_energy" => Some(self.defect_energy.clone()),
            "nearest_defect_nm" => Some(self.nearest_defect_nm.clone()),
            "site_type" => Some(self.site_type.iter().map(|&v| v as f32).collect()),
            _ => None,
        }
    }

    pub fn recompute_metrics(&mut self) {
        let n = self.len();
        let mean_strain = if n > 0 {
            self.strain_y.iter().map(|&v| v as f64).sum::<f64>() / n as f64
        } else {
            0.0
        };
        let max_abs_strain = self
            .strain_y
            .iter()
            .map(|v| v.abs() as f64)
            .fold(0.0, f64::max);
        let mean_energy = if n > 0 {
            self.defect_energy.iter().map(|&v| v as f64).sum::<f64>() / n as f64
        } else {
            0.0
        };
        let max_energy = self
            .defect_energy
            .iter()
            .map(|&v| v as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let mean_nearest_defect_nm = if n > 0 {
            self.nearest_defect_nm
                .iter()
                .map(|&v| v as f64)
                .sum::<f64>()
                / n as f64
        } else {
            0.0
        };
        self.metrics = LatticeMetrics {
            total_sites: n,
            defect_count: self.defects.len(),
            vacancy_count: self.site_type.iter().filter(|&&t| t == 1).count(),
            interstitial_count: self.site_type.iter().filter(|&&t| t == 2).count(),
            mean_strain,
            max_abs_strain,
            mean_energy,
            max_energy: if max_energy.is_finite() {
                max_energy
            } else {
                0.0
            },
            mean_nearest_defect_nm,
        };
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatticeParams {
    pub repeats: [usize; 3],
    pub defect_density: f64,
    pub amplitude: f32,
    pub frequency: f32,
    pub defect_sigma: f32,
    pub temperature_k: f32,
    pub seed: u64,
}

impl Default for LatticeParams {
    fn default() -> Self {
        Self {
            repeats: [12, 6, 6],
            defect_density: 0.015,
            amplitude: 0.18,
            frequency: 2.7,
            defect_sigma: 0.45,
            temperature_k: 300.0,
            seed: 0x5eed_1234,
        }
    }
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn lcg_unit(state: &mut u64) -> f64 {
    ((lcg_next(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

/// CPU-эталон f32-ядра поля решётки (совпадает с WGSL-ядром `lattice-field`).
pub fn cpu_lattice_field(
    coords: &[[f32; 3]],
    defects: &[[f32; 4]],
    params: &GpuLatticeParams,
) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(coords.len());
    let sigma = params.defect_sigma.max(1e-4);
    let inv_two_sigma2 = 0.5 / (sigma * sigma);
    for p in coords {
        let base = (p[0] * params.frequency + params.temperature_k * 0.013).sin()
            * (p[1] * params.frequency).cos()
            * (p[2] * params.frequency + 0.35).sin();
        let mut strain = base * params.amplitude;
        let mut dmin = 1_000_000.0f32;
        for c in defects {
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            let dz = p[2] - c[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt();
            if r < dmin {
                dmin = r;
            }
            strain += c[3] * (-r2 * inv_two_sigma2).exp() * (1.0 + 0.15 * base);
        }
        let energy = 0.5 * strain * strain + 0.08 * base.abs() + params.temperature_k * 0.00012;
        out.push([base * params.amplitude, strain, energy, dmin]);
    }
    out
}

/// Построить геометрию решётки для семейства прибора и параметров.
pub fn generate_lattice_for_kind(
    kind: DeviceKind,
    params: &LatticeParams,
) -> Result<LatticeSnapshot, DomainError> {
    let geometry = geometry_for_kind(kind);
    generate_lattice(&geometry, params)
}

/// Сгенерировать снимок решётки по геометрии прибора.
pub fn generate_lattice(
    geometry: &DeviceGeometry,
    params: &LatticeParams,
) -> Result<LatticeSnapshot, DomainError> {
    geometry.validate()?;
    let basis = if geometry.lattice.basis.is_empty() {
        vec![[0.0, 0.0, 0.0]]
    } else {
        geometry.lattice.basis.clone()
    };
    let a_nm = geometry.lattice.a_nm();
    let c_nm = geometry.lattice.c_nm();
    let nx = params.repeats[0].max(1);
    let ny = params.repeats[1].max(1);
    let nz = params.repeats[2].max(1);
    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .and_then(|v| v.checked_mul(basis.len()))
        .ok_or_else(|| DomainError::Validation("lattice: переполнение размеров".into()))?;
    if total == 0 || total > MAX_LATTICE_SITES {
        return Err(DomainError::Validation(format!(
            "lattice: {} узлов выходит за допустимый диапазон 1..={}",
            total, MAX_LATTICE_SITES
        )));
    }
    let mut coords = Vec::with_capacity(total);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                for b in &basis {
                    coords.push([
                        ((ix as f64) + b[0]) as f32 * a_nm as f32,
                        ((iy as f64) + b[1]) as f32 * a_nm as f32,
                        ((iz as f64) + b[2]) as f32 * c_nm as f32,
                    ]);
                }
            }
        }
    }

    build_snapshot(
        geometry.kind.clone(),
        geometry.lattice.material.clone(),
        geometry.lattice.structure.clone(),
        a_nm,
        [nx, ny, nz],
        coords,
        params,
    )
}

/// Сгенерировать снимок решётки по произвольной кристаллической ячейке
/// (см. `crystal::cell`): векторы Браве + дробный базис.
pub fn generate_lattice_from_cell(
    spec: &super::cell::CellSpec,
    params: &LatticeParams,
) -> Result<LatticeSnapshot, DomainError> {
    if spec.a_angstrom <= 0.0 || spec.b_angstrom <= 0.0 || spec.c_angstrom <= 0.0 {
        return Err(DomainError::Validation(
            "lattice: постоянные ячейки должны быть > 0 Å".into(),
        ));
    }
    if !(0.0..=180.0).contains(&spec.gamma_deg) {
        return Err(DomainError::Validation(
            "lattice: угол γ ячейки должен быть в диапазоне 0..180°".into(),
        ));
    }
    let basis = if spec.basis.is_empty() {
        vec![[0.0, 0.0, 0.0]]
    } else {
        spec.basis.clone()
    };
    let nx = params.repeats[0].max(1);
    let ny = params.repeats[1].max(1);
    let nz = params.repeats[2].max(1);
    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .and_then(|v| v.checked_mul(basis.len()))
        .ok_or_else(|| DomainError::Validation("lattice: переполнение размеров".into()))?;
    if total == 0 || total > MAX_LATTICE_SITES {
        return Err(DomainError::Validation(format!(
            "lattice: {} узлов выходит за допустимый диапазон 1..={}",
            total, MAX_LATTICE_SITES
        )));
    }
    let [v1, v2, v3] = spec.lattice_vectors_nm();
    let mut coords = Vec::with_capacity(total);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                for b in &basis {
                    let fx = (ix as f64) + b[0];
                    let fy = (iy as f64) + b[1];
                    let fz = (iz as f64) + b[2];
                    coords.push([
                        (fx * v1[0] + fy * v2[0] + fz * v3[0]) as f32,
                        (fx * v1[1] + fy * v2[1] + fz * v3[1]) as f32,
                        (fx * v1[2] + fy * v2[2] + fz * v3[2]) as f32,
                    ]);
                }
            }
        }
    }
    build_snapshot(
        format!("material:{}", spec.material),
        spec.material.clone(),
        spec.kind.id().to_string(),
        spec.a_angstrom * 0.1,
        [nx, ny, nz],
        coords,
        params,
    )
}

/// Общая сборка снимка: дефекты, поля (GPU/CPU) и метрики по готовым координатам.
#[allow(clippy::too_many_arguments)]
fn build_snapshot(
    device_kind: String,
    material: String,
    structure: String,
    a_nm: f64,
    repeats: [usize; 3],
    coords: Vec<[f32; 3]>,
    params: &LatticeParams,
) -> Result<LatticeSnapshot, DomainError> {
    let total = coords.len();
    let nx = repeats[0];
    let ny = repeats[1];
    let nz = repeats[2];
    let mut site_type = vec![0i32; total];
    let mut defects = Vec::new();
    let defect_count = ((total as f64) * params.defect_density.clamp(0.0, 0.35)).round() as usize;
    let mut rng = params.seed ^ (total as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut used = vec![false; total];
    for i in 0..defect_count {
        let pick = (lcg_next(&mut rng) as usize) % total;
        if used[pick] {
            continue;
        }
        used[pick] = true;
        let (kind_id, kind_name, strength) = if i % 3 == 0 {
            (1, "vacancy", 1.0f32)
        } else if i % 3 == 1 {
            (2, "interstitial", -0.8f32)
        } else {
            (3, "antisite", 0.55f32)
        };
        site_type[pick] = kind_id;
        let p = coords[pick];
        let jitter = 0.05 * a_nm;
        defects.push(LatticeDefect {
            x_nm: p[0] as f64 + (lcg_unit(&mut rng) - 0.5) * jitter,
            y_nm: p[1] as f64 + (lcg_unit(&mut rng) - 0.5) * jitter,
            z_nm: p[2] as f64 + (lcg_unit(&mut rng) - 0.5) * jitter,
            strength,
            kind: kind_name.to_string(),
        });
    }

    let defects_flat: Vec<[f32; 4]> = defects
        .iter()
        .map(|d| [d.x_nm as f32, d.y_nm as f32, d.z_nm as f32, d.strength])
        .collect();
    let gpu_params = GpuLatticeParams {
        amplitude: params.amplitude,
        frequency: params.frequency,
        defect_sigma: params.defect_sigma,
        temperature_k: params.temperature_k,
    };
    let (field, backend) = if let Some(gpu) = GpuRuntime::global() {
        (
            gpu.lattice_field_f32(&coords, &defects_flat, &gpu_params),
            format!("GPU wgpu ({})", gpu.info().name),
        )
    } else {
        (
            cpu_lattice_field(&coords, &defects_flat, &gpu_params),
            "CPU (GPU недоступен)".to_string(),
        )
    };
    let mut strain_x = Vec::with_capacity(total);
    let mut strain_y = Vec::with_capacity(total);
    let mut defect_energy = Vec::with_capacity(total);
    let mut nearest_defect_nm = Vec::with_capacity(total);
    for v in &field {
        strain_x.push(v[0]);
        strain_y.push(v[1]);
        defect_energy.push(v[2]);
        nearest_defect_nm.push(v[3]);
    }

    let mut snapshot = LatticeSnapshot {
        device_kind,
        material,
        structure,
        a_nm,
        repeats: [nx, ny, nz],
        temperature_k: params.temperature_k,
        coords_nm: coords,
        strain_x,
        strain_y,
        defect_energy,
        nearest_defect_nm,
        site_type,
        defects,
        backend,
        metrics: LatticeMetrics {
            total_sites: total,
            defect_count: 0,
            vacancy_count: 0,
            interstitial_count: 0,
            mean_strain: 0.0,
            max_abs_strain: 0.0,
            mean_energy: 0.0,
            max_energy: 0.0,
            mean_nearest_defect_nm: 0.0,
        },
    };
    snapshot.recompute_metrics();
    Ok(snapshot)
}

/// Преобразовать снимок в таблицу Parquet (колонки — поля решётки).
pub fn snapshot_to_table(snapshot: &LatticeSnapshot) -> ParquetTable {
    let mut table = ParquetTable::new();
    let n = snapshot.len();
    table.add_f32("site_x", snapshot.coords_nm.iter().map(|p| p[0]).collect());
    table.add_f32("site_y", snapshot.coords_nm.iter().map(|p| p[1]).collect());
    table.add_f32("site_z", snapshot.coords_nm.iter().map(|p| p[2]).collect());
    table.add_f32("strain_x", snapshot.strain_x.clone());
    table.add_f32("strain_y", snapshot.strain_y.clone());
    table.add_f32("defect_energy", snapshot.defect_energy.clone());
    table.add_f32("nearest_defect_nm", snapshot.nearest_defect_nm.clone());
    table.add_i32("site_type", snapshot.site_type.clone());
    table.num_rows = n;
    table.set_metadata("tspice.device_kind", snapshot.device_kind.clone());
    table.set_metadata("tspice.material", snapshot.material.clone());
    table.set_metadata("tspice.structure", snapshot.structure.clone());
    table.set_metadata("tspice.lattice_a_nm", format!("{:.6}", snapshot.a_nm));
    table.set_metadata(
        "tspice.repeats",
        format!(
            "{}x{}x{}",
            snapshot.repeats[0], snapshot.repeats[1], snapshot.repeats[2]
        ),
    );
    table.set_metadata(
        "tspice.temperature_k",
        format!("{:.3}", snapshot.temperature_k),
    );
    table.set_metadata("tspice.backend", snapshot.backend.clone());
    table.set_metadata(
        "tspice.defects_json",
        serde_json::to_string(&snapshot.defects).unwrap_or_else(|_| "[]".into()),
    );
    table.set_metadata(
        "tspice.metrics_json",
        serde_json::to_string(&snapshot.metrics).unwrap_or_else(|_| "{}".into()),
    );
    table
}

/// Восстановить снимок решётки из таблицы Parquet.
pub fn table_to_snapshot(table: &ParquetTable) -> Result<LatticeSnapshot, DomainError> {
    let get_f32 = |name: &str| -> Result<Vec<f32>, DomainError> {
        let data = table
            .column(name)
            .ok_or_else(|| DomainError::Io(format!("parquet: нет колонки {name}")))?;
        match data {
            ColumnData::F32(v) => Ok(v.clone()),
            other => other
                .as_f64()
                .map(|v| v.into_iter().map(|x| x as f32).collect())
                .ok_or_else(|| DomainError::Io(format!("parquet: колонка {name} не числовая"))),
        }
    };
    let site_x = get_f32("site_x")?;
    let site_y = get_f32("site_y")?;
    let site_z = get_f32("site_z")?;
    let strain_x = get_f32("strain_x")?;
    let strain_y = get_f32("strain_y")?;
    let defect_energy = get_f32("defect_energy")?;
    let nearest_defect_nm = get_f32("nearest_defect_nm")?;
    let site_type = match table.column("site_type") {
        Some(ColumnData::I32(v)) => v.clone(),
        Some(other) => other
            .as_f64()
            .map(|v| v.into_iter().map(|x| x as i32).collect())
            .ok_or_else(|| DomainError::Io("parquet: site_type не числовая".into()))?,
        None => return Err(DomainError::Io("parquet: нет колонки site_type".into())),
    };
    let n = site_x.len();
    if site_y.len() != n
        || site_z.len() != n
        || strain_x.len() != n
        || strain_y.len() != n
        || defect_energy.len() != n
        || nearest_defect_nm.len() != n
        || site_type.len() != n
    {
        return Err(DomainError::Io(
            "parquet: колонки решётки имеют разную длину".into(),
        ));
    }
    let coords_nm = (0..n).map(|i| [site_x[i], site_y[i], site_z[i]]).collect();
    let metadata: BTreeMap<_, _> = table.metadata.clone();
    let device_kind = metadata
        .get("tspice.device_kind")
        .cloned()
        .unwrap_or_else(|| "unknown".into());
    let material = metadata
        .get("tspice.material")
        .cloned()
        .unwrap_or_else(|| "unknown".into());
    let structure = metadata
        .get("tspice.structure")
        .cloned()
        .unwrap_or_else(|| "unknown".into());
    let a_nm = metadata
        .get("tspice.lattice_a_nm")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.5431);
    let repeats = metadata
        .get("tspice.repeats")
        .and_then(|v| {
            let parts: Vec<&str> = v.split('x').collect();
            if parts.len() == 3 {
                Some([
                    parts[0].parse().ok()?,
                    parts[1].parse().ok()?,
                    parts[2].parse().ok()?,
                ])
            } else {
                None
            }
        })
        .unwrap_or([0, 0, 0]);
    let temperature_k = metadata
        .get("tspice.temperature_k")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(300.0);
    let defects: Vec<LatticeDefect> = metadata
        .get("tspice.defects_json")
        .and_then(|v| serde_json::from_str(v).ok())
        .unwrap_or_default();
    let mut snapshot = LatticeSnapshot {
        device_kind,
        material,
        structure,
        a_nm,
        repeats,
        temperature_k,
        coords_nm,
        strain_x,
        strain_y,
        defect_energy,
        nearest_defect_nm,
        site_type,
        defects,
        backend: metadata
            .get("tspice.backend")
            .cloned()
            .unwrap_or_else(|| "parquet".into()),
        metrics: LatticeMetrics {
            total_sites: n,
            defect_count: 0,
            vacancy_count: 0,
            interstitial_count: 0,
            mean_strain: 0.0,
            max_abs_strain: 0.0,
            mean_energy: 0.0,
            max_energy: 0.0,
            mean_nearest_defect_nm: 0.0,
        },
    };
    snapshot.recompute_metrics();
    Ok(snapshot)
}

/// Записать снимок решётки в Apache Parquet.
pub fn save_lattice_parquet(
    path: impl AsRef<Path>,
    snapshot: &LatticeSnapshot,
) -> Result<usize, DomainError> {
    let table = snapshot_to_table(snapshot);
    write_parquet(path, &table)
}

/// Прочитать снимок решётки из Apache Parquet.
pub fn load_lattice_parquet(path: impl AsRef<Path>) -> Result<LatticeSnapshot, DomainError> {
    let table = read_parquet(path)?;
    table_to_snapshot(&table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_lattice_for_every_device_kind() {
        for kind in DeviceKind::ALL {
            let params = LatticeParams {
                repeats: [2, 2, 2],
                ..Default::default()
            };
            let snap = generate_lattice_for_kind(kind, &params).expect("lattice");
            assert!(!snap.is_empty());
            assert_eq!(snap.device_kind, kind.as_str());
            assert_eq!(snap.strain_x.len(), snap.len());
            assert_eq!(snap.site_type.len(), snap.len());
            assert!(snap.metrics.max_energy >= 0.0);
            assert!(snap.metrics.defect_count <= snap.len());
        }
    }

    #[test]
    fn gpu_and_cpu_backends_are_consistent_when_gpu_present() {
        let snap = generate_lattice_for_kind(
            DeviceKind::Finfet,
            &LatticeParams {
                repeats: [4, 3, 3],
                ..Default::default()
            },
        )
        .unwrap();
        let defects: Vec<[f32; 4]> = snap
            .defects
            .iter()
            .map(|d| [d.x_nm as f32, d.y_nm as f32, d.z_nm as f32, d.strength])
            .collect();
        let p = GpuLatticeParams {
            amplitude: 0.18,
            frequency: 2.7,
            defect_sigma: 0.45,
            temperature_k: 300.0,
        };
        let cpu = cpu_lattice_field(&snap.coords_nm, &defects, &p);
        for (i, c) in cpu.iter().enumerate() {
            assert!((snap.strain_y[i] - c[1]).abs() < 1e-3);
        }
        if let Some(gpu) = GpuRuntime::global() {
            let g = gpu.lattice_field_f32(&snap.coords_nm, &defects, &p);
            for (a, b) in g.iter().zip(cpu.iter()) {
                assert!((a[2] - b[2]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn parquet_roundtrip_preserves_snapshot() {
        let snap = generate_lattice_for_kind(
            DeviceKind::GaaNanosheet,
            &LatticeParams {
                repeats: [3, 2, 2],
                defect_density: 0.05,
                ..Default::default()
            },
        )
        .unwrap();
        let path =
            std::env::temp_dir().join(format!("tspice_lattice_{}.parquet", std::process::id()));
        let bytes = save_lattice_parquet(&path, &snap).expect("save");
        assert!(bytes > 64);
        let loaded = load_lattice_parquet(&path).expect("load");
        assert_eq!(loaded.device_kind, snap.device_kind);
        assert_eq!(loaded.len(), snap.len());
        assert_eq!(loaded.site_type, snap.site_type);
        assert_eq!(loaded.defects.len(), snap.defects.len());
        for (a, b) in loaded.coords_nm.iter().zip(snap.coords_nm.iter()) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-4);
            }
        }
        assert!((loaded.metrics.mean_strain - snap.metrics.mean_strain).abs() < 1e-6);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_oversized_lattice() {
        let params = LatticeParams {
            repeats: [200, 200, 200],
            ..Default::default()
        };
        assert!(generate_lattice_for_kind(DeviceKind::PlanarMosfet, &params).is_err());
    }
}
