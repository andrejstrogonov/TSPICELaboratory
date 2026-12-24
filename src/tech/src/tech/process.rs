//! Модули расчёта технологического процесса:
//! - для уединённого элемента (`simulate_element`) — пошаговая физическая
//!   модель производства одного транзистора: Deal–Grove для окисления,
//!   LSS-пробег имплантации, диффузия при отжиге, thermal budget, геометрия;
//! - для всей пластины (`simulate_wafer`) — раскрой на кристаллы, карта
//!   годных/негодных кристаллов (CP-проверка), выход по Пуассону,
//!   равномерность оксида по зонам, длительность и thermal budget партии.

use serde_json::{json, Value};
use std::sync::OnceLock;

use tspice_domain::domain::{Device, DeviceKind};

use super::materials::Material;
use super::model::SubstratePreset;
use super::model::{Batch, Route, RouteStep, TechError};
use super::presets::default_substrate_presets;
use super::store::TechStore;

fn find_material<'a>(materials: &'a [Material], slug: &str) -> Option<&'a Material> {
    materials.iter().find(|m| m.slug == slug)
}

fn substrate_material(
    route: &Route,
    materials: &[Material],
    presets: &[SubstratePreset],
) -> Material {
    let slug = presets
        .iter()
        .find(|p| p.id == route.substrate_size_id)
        .map(|p| p.material_slug.as_str())
        .unwrap_or("si");
    if let Some(m) = find_material(materials, slug) {
        return m.clone();
    }
    let catalog = default_material_catalog();
    catalog
        .iter()
        .find(|m| m.slug == slug)
        .or_else(|| catalog.first())
        .cloned()
        .expect("каталог материалов пуст")
}

const KB_EV: f64 = 8.617_333e-5; // эВ/К

/// Базовый прибор по семейству маршрута и диаметру подложки.
pub(crate) fn base_device(
    route: &Route,
    batch: &Batch,
    materials: &[Material],
    presets: &[SubstratePreset],
) -> Device {
    let kind = DeviceKind::from_str_id(&route.device_kind).unwrap_or(DeviceKind::PlanarMosfet);
    let name = format!("{}_{}", sanitize_stem(&batch.lot), kind.as_str());
    let mut device = Device::new(name, kind);
    let substrate = substrate_material(route, materials, presets);
    if substrate.bandgap_ev > 0.0 {
        device.bandgap_ev = substrate.bandgap_ev;
    }
    if substrate.epsilon_r > 1.0 {
        device.epsilon_r = substrate.epsilon_r;
    }
    if substrate.electron_mobility_cm2_vs > 0.0 {
        device.electron_mobility_cm2_vs = substrate.electron_mobility_cm2_vs;
    }
    if substrate.hole_mobility_cm2_vs > 0.0 {
        device.hole_mobility_cm2_vs = substrate.hole_mobility_cm2_vs;
    }
    device
        .geometry
        .insert("substrate_material_id".into(), substrate.id as f64);
    device.geometry.insert(
        "substrate_thermal_k".into(),
        substrate.thermal_conductivity_w_mk,
    );
    device
        .geometry
        .insert("substrate_bandgap_ev".into(), substrate.bandgap_ev);

    // Меньшие подложки = более старые/крупные техпроцессы.
    let scale = (300.0 / batch.diameter_mm.max(10.0))
        .powf(0.5)
        .clamp(0.35, 4.0);
    let base_length_um = match kind {
        DeviceKind::PlanarMosfet => 0.5,
        DeviceKind::FdSoi => 0.05,
        DeviceKind::Finfet => 0.03,
        DeviceKind::GaaNanosheet => 0.016,
        DeviceKind::GaaNanowire => 0.014,
        DeviceKind::Tfet => 0.05,
        DeviceKind::Hemt => 0.1,
        DeviceKind::Memristor | DeviceKind::Memtransistor => 0.1,
        DeviceKind::CadCustom => 0.1,
    };
    device.length_um = (base_length_um * scale).clamp(0.005, 5.0);
    device.width_um = (1.0 * scale).clamp(0.05, 50.0);
    device.tox_nm = (1.2 * scale.sqrt()).clamp(0.4, 60.0);
    device.body_thickness_nm = (10.0 * scale).clamp(1.0, 500.0);
    device.doping_cm3 = (1e16 * scale.sqrt()).clamp(1e13, 1e21);
    device.nd_cm3 = device.doping_cm3;
    device.na_cm3 = 1e17 / scale.sqrt();
    if kind == DeviceKind::Finfet {
        device
            .geometry
            .insert("fin_width_nm".into(), (8.0 * scale).max(2.0));
        device
            .geometry
            .insert("fin_height_nm".into(), (40.0 * scale).max(5.0));
        device.geometry.insert("fin_count".into(), 2.0);
    }
    if kind == DeviceKind::GaaNanosheet {
        device
            .geometry
            .insert("sheet_thickness_nm".into(), (8.0 * scale).max(2.0));
        device
            .geometry
            .insert("sheet_width_nm".into(), (40.0 * scale).max(5.0));
        device.geometry.insert("sheet_count".into(), 3.0);
    }
    if kind == DeviceKind::GaaNanowire {
        device
            .geometry
            .insert("wire_diameter_nm".into(), (10.0 * scale).max(2.0));
        device.geometry.insert("wire_count".into(), 3.0);
    }
    if kind == DeviceKind::FdSoi {
        device.buried_oxide_nm = Some(25.0 * scale);
    }
    device.substrate_thickness_um = (batch.diameter_mm / 4.0).clamp(50.0, 925.0);
    device
}

pub(crate) fn sanitize_stem(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "transistor".into()
    } else {
        trimmed
    }
}

// ---------------------------------------------------------------------------
// Физические модели
// ---------------------------------------------------------------------------

/// Deal–Grove для термического окисления кремния (dry O2, <100>).
/// Возвращает итоговую толщину оксида в нм с учётом начальной (`x_initial_nm`).
pub fn deal_grove_oxide_nm(temperature_c: f64, minutes: f64, x_initial_nm: f64) -> f64 {
    let t_k = (temperature_c + 273.15).max(300.0);
    let t_hours = minutes.max(0.0) / 60.0;
    let b = 7.72e2 * (-1.23 / (KB_EV * t_k)).exp(); // мкм²/ч
    let b_over_a = 6.23e6 * (-2.00 / (KB_EV * t_k)).exp(); // мкм/ч
    if !b.is_finite() || !b_over_a.is_finite() || b_over_a <= 1e-12 {
        return x_initial_nm.max(0.4);
    }
    let a = b / b_over_a;
    let x_i_um = x_initial_nm.max(0.0) * 1e-3;
    let tau = (x_i_um * x_i_um + a * x_i_um) / b;
    let x_um = 0.5 * (-a + (a * a + 4.0 * b * (t_hours + tau)).max(0.0).sqrt());
    (x_um * 1e3).max(0.0)
}

/// LSS-пробег имплантации (универсальная оценка для Si):
/// проектная дальность Rp и страгглинг ΔRp в нм.
pub fn implant_range_nm(energy_kev: f64) -> (f64, f64) {
    let e = energy_kev.max(0.1);
    let rp = 40.0 * (e / 30.0).powf(0.75);
    (rp.clamp(1.0, 5000.0), (0.35 * rp).clamp(0.5, 2000.0))
}

/// Диффузионная длина за время отжига: D = D0·exp(-Ea/kT), L = sqrt(D·t).
pub fn anneal_diffusion_nm(temperature_c: f64, minutes: f64) -> f64 {
    let t_k = (temperature_c + 273.15).max(300.0);
    let d_cm2_s = 1.0 * (-3.5 / (KB_EV * t_k)).exp();
    let t_s = minutes.max(0.0) * 60.0;
    let length_cm = (d_cm2_s * t_s).sqrt();
    (length_cm * 1e7).max(0.0)
}

/// Термический бюджет шага в эквивалентных минутах при 1000 °C.
pub fn thermal_budget_min_1000c(temperature_c: f64, minutes: f64) -> f64 {
    if temperature_c < 300.0 || minutes <= 0.0 {
        return 0.0;
    }
    let t_k = temperature_c + 273.15;
    let t_ref = 1000.0 + 273.15;
    let factor = (-2.0 / KB_EV * (1.0 / t_k - 1.0 / t_ref)).exp();
    (minutes * factor).clamp(0.0, 1e6)
}

// ---------------------------------------------------------------------------
// Уединённый элемент (производство одного транзистора)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ImplantSummary {
    pub rp_nm: f64,
    pub straggle_nm: f64,
    pub dose_cm2: f64,
    pub energy_kev: f64,
    pub junction_depth_nm: f64,
}

#[derive(Debug, Clone)]
pub struct ElementStepReport {
    pub position: i64,
    pub name: String,
    pub kind: String,
    pub category: String,
    pub temperature_c: f64,
    pub duration_min: f64,
    pub effect_note: String,
    pub tox_nm: f64,
    pub length_um: f64,
    pub width_um: f64,
    pub doping_cm3: f64,
    pub substrate_thickness_um: f64,
    pub thermal_budget_min_1000c: f64,
}

impl ElementStepReport {
    fn to_json(&self) -> Value {
        json!({
            "position": self.position,
            "name": self.name,
            "kind": self.kind,
            "category": self.category,
            "temperature_c": self.temperature_c,
            "duration_min": self.duration_min,
            "effect": self.effect_note,
            "tox_nm": self.tox_nm,
            "length_um": self.length_um,
            "width_um": self.width_um,
            "doping_cm3": self.doping_cm3,
            "substrate_thickness_um": self.substrate_thickness_um,
            "thermal_budget_min_1000c": self.thermal_budget_min_1000c,
        })
    }
}

/// Итоговый отчёт производства одного (уединённого) элемента.
#[derive(Debug, Clone)]
pub struct ElementProcessReport {
    pub device_name: String,
    pub device_kind: String,
    pub route_name: String,
    pub lot: String,
    pub diameter_mm: f64,
    pub steps: Vec<ElementStepReport>,
    pub implant: Option<ImplantSummary>,
    pub junction_depth_nm: f64,
    pub total_thermal_budget_min_1000c: f64,
    pub final_tox_nm: f64,
    pub final_length_um: f64,
    pub final_width_um: f64,
    pub final_doping_cm3: f64,
    pub final_substrate_thickness_um: f64,
    pub notes: Vec<String>,
    pub device: Device,
}

impl ElementProcessReport {
    pub fn to_json(&self) -> Value {
        json!({
            "report": "element_process",
            "device_name": self.device_name,
            "device_kind": self.device_kind,
            "route_name": self.route_name,
            "lot": self.lot,
            "substrate_diameter_mm": self.diameter_mm,
            "steps": self.steps.iter().map(|s| s.to_json()).collect::<Vec<_>>(),
            "implant": self.implant.as_ref().map(|i| json!({
                "rp_nm": i.rp_nm,
                "straggle_nm": i.straggle_nm,
                "dose_cm2": i.dose_cm2,
                "energy_kev": i.energy_kev,
                "junction_depth_nm": i.junction_depth_nm,
            })),
            "junction_depth_nm": self.junction_depth_nm,
            "total_thermal_budget_min_1000c": self.total_thermal_budget_min_1000c,
            "final": {
                "tox_nm": self.final_tox_nm,
                "length_um": self.final_length_um,
                "width_um": self.final_width_um,
                "doping_cm3": self.final_doping_cm3,
                "substrate_thickness_um": self.final_substrate_thickness_um,
            },
            "notes": self.notes,
        })
    }
}

struct StepState {
    junction_depth_nm: f64,
    thermal_budget: f64,
    implant: Option<ImplantSummary>,
    notes: Vec<String>,
}

fn apply_physical_step(
    device: &mut Device,
    step: &RouteStep,
    state: &mut StepState,
    materials: &[Material],
) -> String {
    let op = &step.operation;
    let temp_factor = (op.temperature_c / 1000.0).clamp(0.02, 1.5);

    let mut note = match op.kind.as_str() {
        // 1. Подготовка пластин
        "cleaning" => {
            device.doping_cm3 = device.doping_cm3.max(1e14);
            "RCA-очистка: сняты органика и частицы".to_string()
        }
        "hf_dip" => {
            device.tox_nm = (device.tox_nm * 0.9).clamp(0.4, 200.0);
            format!(
                "HF dip: снят естественный оксид, Tox → {:.3} нм",
                device.tox_nm
            )
        }
        // 2. Термические процессы и осаждение
        "oxidation" => {
            let new_tox = deal_grove_oxide_nm(op.temperature_c, op.duration_min, device.tox_nm);
            device.tox_nm = new_tox.clamp(0.4, 200.0);
            format!(
                "Deal–Grove ({} °C, {} мин): Tox → {:.3} нм",
                op.temperature_c, op.duration_min, device.tox_nm
            )
        }
        "cvd" => {
            let growth = 1.0 + (op.duration_min / 150.0) * (0.5 + temp_factor);
            device.body_thickness_nm = (device.body_thickness_nm * growth).clamp(1.0, 500.0);
            device.epsilon_r_ox = (device.epsilon_r_ox * 1.02).clamp(3.9, 25.0);
            format!(
                "CVD/PECVD: диэлектрик, Tbody → {:.1} нм",
                device.body_thickness_nm
            )
        }
        "ald" => {
            let growth = 1.0 + (op.duration_min / 400.0);
            device.tox_nm = (device.tox_nm * growth).clamp(0.4, 200.0);
            device.epsilon_r_ox = (device.epsilon_r_ox * 1.08).clamp(3.9, 25.0);
            format!(
                "ALD: High-k слой, Tox → {:.3} нм, εr_ox → {:.2}",
                device.tox_nm, device.epsilon_r_ox
            )
        }
        "epitaxy" => {
            let growth = 1.0 + (op.duration_min / 300.0);
            device.body_thickness_nm = (device.body_thickness_nm * growth).clamp(1.0, 500.0);
            device.electron_mobility_cm2_vs =
                (device.electron_mobility_cm2_vs * 1.15).clamp(1.0, 5000.0);
            format!(
                "Эпитаксия Si/SiGe: напряжённый канал, μn → {:.1} см²/В·с",
                device.electron_mobility_cm2_vs
            )
        }
        "deposition" => {
            let growth = 1.0 + (op.duration_min / 120.0) * (0.5 + temp_factor);
            device.body_thickness_nm = (device.body_thickness_nm * growth).clamp(1.0, 500.0);
            device.epsilon_r_ox = (device.epsilon_r_ox * 1.02).clamp(3.9, 25.0);
            format!("Осаждение: Tbody → {:.1} нм", device.body_thickness_nm)
        }
        // 3. Фотолитография
        "hmds_coat" => "HMDS + фоторезист (spin coating)".to_string(),
        "soft_bake" => "Soft Bake: удалены растворители".to_string(),
        "exposure" => {
            device.length_um = (device.length_um * 0.97).clamp(0.005, 5.0);
            format!("Экспонирование DUV/EUV: CD → {:.4} мкм", device.length_um)
        }
        "peb" => "PEB: стабилизация химически усиленного резиста".to_string(),
        "development" => {
            device.length_um = (device.length_um * 0.99).clamp(0.005, 5.0);
            format!("Проявление: CD → {:.4} мкм", device.length_um)
        }
        "hard_bake" => "Hard Bake: маска укреплена".to_string(),
        "photolithography" => {
            device.length_um = (device.length_um * 0.98).clamp(0.005, 5.0);
            format!("Фотолитография: CD → {:.4} мкм", device.length_um)
        }
        // 4. Травление и удаление масок
        "rie" | "etch" => {
            let shrink = 1.0 - (op.duration_min / 200.0).clamp(0.0, 0.3);
            device.length_um = (device.length_um * shrink).clamp(0.005, 5.0);
            format!(
                "RIE (анизотропное травление): CD → {:.4} мкм",
                device.length_um
            )
        }
        "ale" => {
            device.length_um = (device.length_um * 0.98).clamp(0.005, 5.0);
            format!("ALE: послойное травление, CD → {:.4} мкм", device.length_um)
        }
        "wet_etch" => {
            device.length_um = (device.length_um * 0.97).clamp(0.005, 5.0);
            format!(
                "Wet Etch: изотропное травление, CD → {:.4} мкм",
                device.length_um
            )
        }
        "ashing" => "Ashing/Stripping: резист удалён в O2-плазме".to_string(),
        // 5. Легирование
        "implant" | "plad" => {
            let dose = op.dose_cm2.max(1e11);
            if op.kind == "implant" {
                let boost = (1.0 + dose.log10() - 11.0).clamp(0.2, 6.0);
                device.doping_cm3 = (device.doping_cm3 * boost).clamp(1e13, 1e21);
                let energy = op.energy_kev.max(0.1);
                device.body_thickness_nm = (device.body_thickness_nm
                    * (1.0 + (energy / 300.0).min(0.5)))
                .clamp(1.0, 500.0);
            } else {
                let boost = (1.0 + (dose.log10() - 11.0) * 0.5).clamp(0.2, 3.0);
                device.doping_cm3 = (device.doping_cm3 * boost).clamp(1e13, 1e21);
            }
            device.nd_cm3 = device.doping_cm3;
            let (rp_raw, drp_raw) = implant_range_nm(op.energy_kev);
            // Стопорящая способность материала: чем шире зона, тем меньше пробег.
            let stop = op
                .material
                .as_ref()
                .map(|m| (1.12 / m.bandgap_ev.max(0.3)).sqrt().clamp(0.4, 2.0))
                .unwrap_or(1.0);
            let (rp, drp) = (rp_raw * stop, drp_raw * stop);
            let xj = rp + 2.0 * drp;
            state.junction_depth_nm = state.junction_depth_nm.max(xj);
            state.implant = Some(ImplantSummary {
                rp_nm: rp,
                straggle_nm: drp,
                dose_cm2: op.dose_cm2,
                energy_kev: op.energy_kev,
                junction_depth_nm: state.junction_depth_nm,
            });
            format!(
                "Имплантация LSS: Rp={:.1} нм, ΔRp={:.1} нм, xj={:.1} нм, N → {:.2e} см⁻³",
                rp, drp, state.junction_depth_nm, device.doping_cm3
            )
        }
        // 6. Термический отжиг
        "rta" | "anneal" => {
            let diff_scale = op
                .material
                .as_ref()
                .map(|m| (m.bandgap_ev / 1.12).clamp(0.4, 3.0))
                .unwrap_or(1.0);
            let dx = anneal_diffusion_nm(op.temperature_c, op.duration_min) * diff_scale;
            state.junction_depth_nm += dx;
            let improve = 1.0 + 0.05 * temp_factor;
            device.electron_mobility_cm2_vs =
                (device.electron_mobility_cm2_vs * improve).clamp(1.0, 5000.0);
            device.hole_mobility_cm2_vs =
                (device.hole_mobility_cm2_vs * improve).clamp(1.0, 3000.0);
            device.temperature_k = 300.0;
            device.v_fb = (device.v_fb - 0.01).clamp(-1.0, 1.0);
            format!(
                "RTA: активация + диффузия Δxj={:.2} нм (xj={:.1} нм)",
                dx, state.junction_depth_nm
            )
        }
        "laser_anneal" => {
            let dx = 0.1 * anneal_diffusion_nm(op.temperature_c, op.duration_min);
            state.junction_depth_nm += dx;
            device.electron_mobility_cm2_vs =
                (device.electron_mobility_cm2_vs * 1.08).clamp(1.0, 5000.0);
            device.doping_cm3 = (device.doping_cm3 * 1.05).clamp(1e13, 1e21);
            device.nd_cm3 = device.doping_cm3;
            device.temperature_k = 300.0;
            format!(
                "Laser Spike Anneal: приповерхностная активация, Δxj={:.2} нм",
                dx
            )
        }
        // 7. Металлизация
        "pvd" => {
            device
                .geometry
                .insert("barrier_layer_nm".into(), 5.0 + op.duration_min * 0.25);
            "PVD: барьерный слой Ta/TaN/TiN + Cu seed".to_string()
        }
        "ecd" => {
            let r = (15.0 / (1.0 + op.duration_min / 100.0)).max(1.0);
            device.geometry.insert("contact_resistance_ohm".into(), r);
            format!("ECD Damascene: контакты Cu/Co, Rc ≈ {:.1} Ом", r)
        }
        "salicide" => {
            let r = 5.0 + temp_factor * 2.0;
            device.geometry.insert("silicide_resistance_ohm".into(), r);
            format!("Salicide NiSi/TiSi2: R_silicide ≈ {:.1} Ом", r)
        }
        "metallization" => {
            device
                .geometry
                .insert("contact_resistance_ohm".into(), 20.0 / temp_factor.max(0.1));
            "Металлизация контактов".to_string()
        }
        // 8. Планаризация
        "cmp" => {
            device
                .geometry
                .insert("cmp_uniformity_nm".into(), 5.0 * (1.0 + temp_factor));
            "CMP: планаризация поверхности".to_string()
        }
        // Сквозные
        "metrology" => {
            device.geometry.insert("metrology_cd_checked".into(), 1.0);
            "Метрология: CD / толщина / overlay проконтролированы".to_string()
        }
        "inspection" => {
            device
                .geometry
                .insert("inspection_defects_checked".into(), 1.0);
            "Инспекция дефектов выполнена".to_string()
        }
        "passivation" => {
            device
                .geometry
                .insert("passivation_nm".into(), 300.0 + op.duration_min * 5.0);
            "Пассивация Si3N4 и вскрытие площадок".to_string()
        }
        "etest" => {
            device.geometry.insert("etest_checked".into(), 1.0);
            "E-test: параметры проконтролированы".to_string()
        }
        // Back-end / Packaging
        "wafer_probe" => {
            device.geometry.insert("wafer_probe_cp".into(), 1.0);
            "CP (Wafer Probing): кристаллы проверены зондом".to_string()
        }
        "backgrinding" => {
            device.substrate_thickness_um =
                (device.substrate_thickness_um * 0.1).clamp(20.0, 925.0);
            format!(
                "Backgrinding: толщина подложки → {:.1} мкм",
                device.substrate_thickness_um
            )
        }
        "dicing" => {
            device.geometry.insert("diced".into(), 1.0);
            "Dicing: пластина разрезана на кристаллы".to_string()
        }
        "packaging" => {
            device.geometry.insert("packaged".into(), 1.0);
            "Корпусирование CoWoS/InFO/SoIC + финальный тест FT".to_string()
        }
        other => format!("Операция '{other}' без изменения параметров прибора"),
    };

    // Актуальные характеристики материала берём из каталога (их могли изменить в БД
    // после загрузки маршрута), иначе используем снимок из операции.
    let fresh = op.material.as_ref().and_then(|m| {
        materials
            .iter()
            .find(|x| x.id == m.id)
            .or_else(|| materials.iter().find(|x| x.slug == m.slug))
    });
    if let Some(mat) = fresh.or(op.material.as_ref()) {
        match op.kind.as_str() {
            "oxidation" | "cvd" | "ald" | "deposition" | "epitaxy" => {
                if mat.kind == "dielectric" {
                    device.epsilon_r_ox =
                        (0.5 * device.epsilon_r_ox + 0.5 * mat.epsilon_r).clamp(3.9, 25.0);
                }
                // Полупроводниковый слой, выращиваемый эпитаксией, задаёт канал прибора.
                if op.kind == "epitaxy" && mat.kind != "dielectric" && mat.kind != "conductor" {
                    if mat.bandgap_ev > 0.0 {
                        device.bandgap_ev = mat.bandgap_ev;
                    }
                    if mat.electron_mobility_cm2_vs > 0.0 {
                        device.electron_mobility_cm2_vs = mat.electron_mobility_cm2_vs;
                    }
                    if mat.hole_mobility_cm2_vs > 0.0 {
                        device.hole_mobility_cm2_vs = mat.hole_mobility_cm2_vs;
                    }
                    if mat.epsilon_r > 1.0 {
                        device.epsilon_r = mat.epsilon_r;
                    }
                }
                note.push_str(&format!(
                    " [{}: εr={:.1}, Eg={:.2} эВ, μn={:.0}] Материал операции: {}",
                    mat.slug, mat.epsilon_r, mat.bandgap_ev, mat.electron_mobility_cm2_vs, mat.name
                ));
            }
            _ => {
                note.push_str(&format!(" [материал операции: {}]", mat.name));
            }
        }
    }
    note
}

/// Справочный каталог материалов по умолчанию (из SQLite-сида).
pub fn default_material_catalog() -> Vec<Material> {
    static CATALOG: OnceLock<Vec<Material>> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            TechStore::in_memory()
                .and_then(|store| store.list_materials())
                .unwrap_or_default()
        })
        .clone()
}

pub fn simulate_element(
    route: &Route,
    batch: &Batch,
    steps: &[RouteStep],
) -> Result<ElementProcessReport, TechError> {
    let defaults = default_material_catalog();
    simulate_element_with_materials(route, batch, steps, &defaults)
}

/// Пошаговая физическая модель с учётом каталога материалов (из БД).
pub fn simulate_element_with_materials(
    route: &Route,
    batch: &Batch,
    steps: &[RouteStep],
    materials: &[Material],
) -> Result<ElementProcessReport, TechError> {
    simulate_element_with_presets(route, batch, steps, materials, &default_substrate_presets())
}

/// Пошаговая физическая модель с явными каталогами материалов и пресетов подложек.
pub fn simulate_element_with_presets(
    route: &Route,
    batch: &Batch,
    steps: &[RouteStep],
    materials: &[Material],
    presets: &[SubstratePreset],
) -> Result<ElementProcessReport, TechError> {
    if steps.is_empty() {
        return Err(TechError::Validation(
            "Маршрут не содержит технологических операций".into(),
        ));
    }
    let mut device = base_device(route, batch, materials, presets);
    device
        .validate()
        .map_err(|e| TechError::Artifact(format!("Базовый прибор невалиден: {e}")))?;

    let mut state = StepState {
        junction_depth_nm: 0.0,
        thermal_budget: 0.0,
        implant: None,
        notes: Vec::new(),
    };
    let mut step_reports = Vec::with_capacity(steps.len());

    for step in steps {
        let op = &step.operation;
        let effect = apply_physical_step(&mut device, step, &mut state, materials);
        let budget = thermal_budget_min_1000c(op.temperature_c, op.duration_min);
        state.thermal_budget += budget;
        state.notes.push(format!("{}: {}", op.name, effect));
        step_reports.push(ElementStepReport {
            position: step.position,
            name: op.name.clone(),
            kind: op.kind.clone(),
            category: op.category.clone(),
            temperature_c: op.temperature_c,
            duration_min: op.duration_min,
            effect_note: effect,
            tox_nm: device.tox_nm,
            length_um: device.length_um,
            width_um: device.width_um,
            doping_cm3: device.doping_cm3,
            substrate_thickness_um: device.substrate_thickness_um,
            thermal_budget_min_1000c: budget,
        });
    }

    device
        .validate()
        .map_err(|e| TechError::Artifact(format!("Прибор после маршрута невалиден: {e}")))?;

    Ok(ElementProcessReport {
        device_name: device.name.clone(),
        device_kind: device.kind.as_str().to_string(),
        route_name: route.name.clone(),
        lot: batch.lot.clone(),
        diameter_mm: batch.diameter_mm,
        steps: step_reports,
        implant: state.implant,
        junction_depth_nm: state.junction_depth_nm,
        total_thermal_budget_min_1000c: state.thermal_budget,
        final_tox_nm: device.tox_nm,
        final_length_um: device.length_um,
        final_width_um: device.width_um,
        final_doping_cm3: device.doping_cm3,
        final_substrate_thickness_um: device.substrate_thickness_um,
        notes: state.notes,
        device,
    })
}

// ---------------------------------------------------------------------------
// Вся пластина (wafer-level)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaferParams {
    pub die_width_mm: f64,
    pub die_height_mm: f64,
    pub edge_exclusion_mm: f64,
    pub defect_density_cm2: f64,
    /// Дополнительные потери времени на обработку/перемещение (доля).
    pub handling_overhead: f64,
}

impl Default for WaferParams {
    fn default() -> Self {
        Self {
            die_width_mm: 1.0,
            die_height_mm: 1.0,
            edge_exclusion_mm: 3.0,
            defect_density_cm2: 0.05,
            handling_overhead: 0.15,
        }
    }
}

impl WaferParams {
    /// Размер кристалла по финальным габаритам элемента.
    pub fn for_device(device: &Device, diameter_mm: f64) -> Self {
        let die_w = (device.width_um * 1e-3 * 10.0).max(0.2);
        let die_h = (device.length_um * 1e-3 * 20.0).max(0.2);
        Self {
            die_width_mm: die_w.min(diameter_mm / 4.0),
            die_height_mm: die_h.min(diameter_mm / 4.0),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct ZoneMetrics {
    pub label: String,
    pub radius_from_mm: f64,
    pub radius_to_mm: f64,
    pub mean_tox_nm: f64,
}

#[derive(Debug, Clone)]
pub struct WaferReport {
    pub diameter_mm: f64,
    pub usable_diameter_mm: f64,
    pub die_width_mm: f64,
    pub die_height_mm: f64,
    pub die_area_mm2: f64,
    pub dies_per_wafer: usize,
    pub area_utilization_pct: f64,
    pub wafer_count: i64,
    pub gross_dies_lot: i64,
    pub yield_pct: f64,
    pub poisson_yield_pct: f64,
    pub good_dies_per_wafer: usize,
    pub good_dies_lot: i64,
    pub failed_dies_lot: i64,
    pub map_good: usize,
    pub map_failed: usize,
    pub defect_count: usize,
    pub mean_tox_nm: f64,
    pub min_tox_nm: f64,
    pub max_tox_nm: f64,
    pub uniformity_pct: f64,
    pub zones: Vec<ZoneMetrics>,
    pub mask_layers: usize,
    pub per_wafer_time_min: f64,
    pub lot_time_hours: f64,
    pub thermal_budget_min_1000c: f64,
    pub map_lines: Vec<String>,
    pub element: ElementProcessReport,
}

impl WaferReport {
    pub fn to_json(&self) -> Value {
        json!({
            "report": "wafer_process",
            "diameter_mm": self.diameter_mm,
            "usable_diameter_mm": self.usable_diameter_mm,
            "die_width_mm": self.die_width_mm,
            "die_height_mm": self.die_height_mm,
            "die_area_mm2": self.die_area_mm2,
            "dies_per_wafer": self.dies_per_wafer,
            "area_utilization_pct": self.area_utilization_pct,
            "wafer_count": self.wafer_count,
            "gross_dies_lot": self.gross_dies_lot,
            "yield_pct": self.yield_pct,
            "poisson_yield_pct": self.poisson_yield_pct,
            "good_dies_per_wafer": self.good_dies_per_wafer,
            "good_dies_lot": self.good_dies_lot,
            "failed_dies_lot": self.failed_dies_lot,
            "map_good": self.map_good,
            "map_failed": self.map_failed,
            "defect_count": self.defect_count,
            "mean_tox_nm": self.mean_tox_nm,
            "min_tox_nm": self.min_tox_nm,
            "max_tox_nm": self.max_tox_nm,
            "uniformity_pct": self.uniformity_pct,
            "zones": self.zones.iter().map(|z| json!({
                "label": z.label,
                "radius_from_mm": z.radius_from_mm,
                "radius_to_mm": z.radius_to_mm,
                "mean_tox_nm": z.mean_tox_nm,
            })).collect::<Vec<_>>(),
            "mask_layers": self.mask_layers,
            "per_wafer_time_min": self.per_wafer_time_min,
            "lot_time_hours": self.lot_time_hours,
            "thermal_budget_min_1000c": self.thermal_budget_min_1000c,
            "map_lines": self.map_lines,
        })
    }
}

struct DieCell {
    cols: usize,
    rows: usize,
}

/// Детерминированный ГПСЧ (LCG) для карты дефектов.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Расчёт по всей пластине: раскрой, карта годных, выход, равномерность, время.
pub fn simulate_wafer(
    route: &Route,
    batch: &Batch,
    steps: &[RouteStep],
    params: &WaferParams,
) -> Result<WaferReport, TechError> {
    let defaults = default_material_catalog();
    simulate_wafer_with_materials(route, batch, steps, params, &defaults)
}

/// Расчёт по всей пластине с учётом каталога материалов (из БД).
pub fn simulate_wafer_with_materials(
    route: &Route,
    batch: &Batch,
    steps: &[RouteStep],
    params: &WaferParams,
    materials: &[Material],
) -> Result<WaferReport, TechError> {
    simulate_wafer_with_presets(
        route,
        batch,
        steps,
        params,
        materials,
        &default_substrate_presets(),
    )
}

/// Расчёт по всей пластине с явными каталогами материалов и пресетов подложек.
pub fn simulate_wafer_with_presets(
    route: &Route,
    batch: &Batch,
    steps: &[RouteStep],
    params: &WaferParams,
    materials: &[Material],
    presets: &[SubstratePreset],
) -> Result<WaferReport, TechError> {
    if !(params.die_width_mm > 0.0 && params.die_height_mm > 0.0) {
        return Err(TechError::Validation(
            "Размер кристалла должен быть положительным".into(),
        ));
    }
    if params.edge_exclusion_mm < 0.0 {
        return Err(TechError::Validation(
            "Edge exclusion не может быть отрицательным".into(),
        ));
    }
    if !(params.defect_density_cm2 >= 0.0) || !params.defect_density_cm2.is_finite() {
        return Err(TechError::Validation(
            "Плотность дефектов должна быть неотрицательной".into(),
        ));
    }

    let element = simulate_element_with_presets(route, batch, steps, materials, presets)?;

    let diameter_mm = batch.diameter_mm;
    let usable_diameter_mm = diameter_mm - 2.0 * params.edge_exclusion_mm;
    if usable_diameter_mm <= 0.0 {
        return Err(TechError::Validation(
            "Edge exclusion больше радиуса пластины".into(),
        ));
    }
    let radius = usable_diameter_mm / 2.0;
    let die_w = params.die_width_mm;
    let die_h = params.die_height_mm;

    let n_cols = (usable_diameter_mm / die_w).floor().max(1.0) as usize;
    let n_rows = (usable_diameter_mm / die_h).floor().max(1.0) as usize;
    let grid_w = n_cols as f64 * die_w;
    let grid_h = n_rows as f64 * die_h;

    let mut cells: Vec<DieCell> = Vec::new();
    for row in 0..n_rows {
        for col in 0..n_cols {
            let x0 = -grid_w / 2.0 + col as f64 * die_w;
            let y0 = -grid_h / 2.0 + row as f64 * die_h;
            let x1 = x0 + die_w;
            let y1 = y0 + die_h;
            let corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)];
            if corners
                .iter()
                .all(|(x, y)| (x * x + y * y).sqrt() <= radius + 1e-9)
            {
                cells.push(DieCell {
                    cols: col,
                    rows: row,
                });
            }
        }
    }
    let dies_per_wafer = cells.len();
    let die_area_mm2 = die_w * die_h;
    let usable_area_mm2 = std::f64::consts::PI * radius * radius;
    let area_utilization_pct = if usable_area_mm2 > 0.0 {
        (dies_per_wafer as f64 * die_area_mm2 / usable_area_mm2 * 100.0).min(100.0)
    } else {
        0.0
    };

    // Дефекты и карта годных (CP-проверка).
    let usable_area_cm2 = usable_area_mm2 / 100.0;
    let defect_count = ((params.defect_density_cm2 * usable_area_cm2).round() as usize).min(5000);
    let mut rng = Lcg(0x5EED_1234 ^ (dies_per_wafer as u64).wrapping_mul(2654435761));
    let mut defects: Vec<(f64, f64)> = Vec::with_capacity(defect_count);
    let mut guard = 0usize;
    while defects.len() < defect_count && guard < defect_count * 50 + 100 {
        guard += 1;
        let x = (rng.next_f64() * 2.0 - 1.0) * radius;
        let y = (rng.next_f64() * 2.0 - 1.0) * radius;
        if x * x + y * y <= radius * radius {
            defects.push((x, y));
        }
    }
    // Быстрый поиск кристалла по координате дефекта (сетка n_rows × n_cols).
    let mut cell_at: Vec<Option<usize>> = vec![None; n_cols * n_rows];
    for (idx, cell) in cells.iter().enumerate() {
        cell_at[cell.rows * n_cols + cell.cols] = Some(idx);
    }
    let mut failed_flags = vec![false; cells.len()];
    let defect_points: Vec<[f32; 2]> = defects.iter().map(|&(x, y)| [x as f32, y as f32]).collect();
    let (defect_grid, _backend) = tspice_physics::defects::classify_defects_for_wafer(
        &defect_points,
        n_cols as u32,
        n_rows as u32,
        die_w as f32,
        die_h as f32,
        grid_w as f32,
        grid_h as f32,
    );
    for (grid_idx, flag) in defect_grid.iter().enumerate() {
        if *flag > 0 && grid_idx < cell_at.len() {
            if let Some(cell_idx) = cell_at[grid_idx] {
                failed_flags[cell_idx] = true;
            }
        }
    }
    let map_failed = failed_flags.iter().filter(|f| **f).count();
    let map_good = dies_per_wafer.saturating_sub(map_failed);
    let yield_pct = if dies_per_wafer > 0 {
        map_good as f64 / dies_per_wafer as f64 * 100.0
    } else {
        0.0
    };
    let die_area_cm2 = die_area_mm2 / 100.0;
    let poisson_yield_pct = (-die_area_cm2 * params.defect_density_cm2).exp() * 100.0;

    // Радиальная равномерность толщины оксида по зонам.
    let nominal_tox = element.final_tox_nm;
    let edge_falloff = 0.03;
    let tox_at = |r: f64| nominal_tox * (1.0 - edge_falloff * (r / radius).powi(2));
    let mut zones = Vec::new();
    let zone_bounds = [
        ("Центр (0–33% R)", 0.0, radius / 3.0),
        ("Середина (33–66% R)", radius / 3.0, 2.0 * radius / 3.0),
        ("Край (66–100% R)", 2.0 * radius / 3.0, radius),
    ];
    let samples = 512usize;
    let mut mean_sum = 0.0;
    let mut min_tox = f64::INFINITY;
    let mut max_tox = 0.0_f64;
    for (label, r0, r1) in zone_bounds {
        let mut acc = 0.0;
        for k in 0..samples {
            let t = (k as f64 + 0.5) / samples as f64;
            let r = r0 + t * (r1 - r0);
            let v = tox_at(r);
            acc += v;
            mean_sum += v;
            min_tox = min_tox.min(v);
            max_tox = max_tox.max(v);
        }
        zones.push(ZoneMetrics {
            label: label.to_string(),
            radius_from_mm: r0,
            radius_to_mm: r1,
            mean_tox_nm: acc / samples as f64,
        });
    }
    let total_samples = samples * zone_bounds.len();
    let mean_tox_nm = mean_sum / total_samples as f64;
    let uniformity_pct = if mean_tox_nm > 0.0 {
        (max_tox - min_tox) / (2.0 * mean_tox_nm) * 100.0
    } else {
        0.0
    };

    // Карта кристаллов: 'G' годный, 'X' негодный, '.' вне рабочей зоны.
    // Крупные сетки агрегируются в блоки, чтобы карта оставалась читаемой.
    let render_step = ((n_cols.max(n_rows) as f64) / 110.0).ceil().max(1.0) as usize;
    let map_cols = (n_cols + render_step - 1) / render_step;
    let map_rows = (n_rows + render_step - 1) / render_step;
    let mut block_any = vec![false; map_cols * map_rows];
    let mut block_failed = vec![false; map_cols * map_rows];
    for (idx, cell) in cells.iter().enumerate() {
        let br = cell.rows / render_step;
        let bc = cell.cols / render_step;
        block_any[br * map_cols + bc] = true;
        if failed_flags[idx] {
            block_failed[br * map_cols + bc] = true;
        }
    }
    let mut map_lines = Vec::with_capacity(map_rows);
    for br in (0..map_rows).rev() {
        let mut line = String::with_capacity(map_cols);
        for bc in 0..map_cols {
            let k = br * map_cols + bc;
            line.push(if !block_any[k] {
                '.'
            } else if block_failed[k] {
                'X'
            } else {
                'G'
            });
        }
        map_lines.push(line);
    }

    let mask_layers = steps
        .iter()
        .filter(|s| s.operation.kind == "exposure" || s.operation.kind == "photolithography")
        .count();
    let per_wafer_time_min: f64 = steps.iter().map(|s| s.operation.duration_min).sum();
    let lot_time_hours =
        per_wafer_time_min * batch.wafer_count as f64 * (1.0 + params.handling_overhead.max(0.0))
            / 60.0;
    let gross_dies_lot = dies_per_wafer as i64 * batch.wafer_count;
    let good_dies_per_wafer = map_good;
    let good_dies_lot = good_dies_per_wafer as i64 * batch.wafer_count;
    let failed_dies_lot = (gross_dies_lot - good_dies_lot).max(0);

    Ok(WaferReport {
        diameter_mm,
        usable_diameter_mm,
        die_width_mm: die_w,
        die_height_mm: die_h,
        die_area_mm2,
        dies_per_wafer,
        area_utilization_pct,
        wafer_count: batch.wafer_count,
        gross_dies_lot,
        yield_pct,
        poisson_yield_pct,
        good_dies_per_wafer,
        good_dies_lot,
        failed_dies_lot,
        map_good,
        map_failed,
        defect_count: defects.len(),
        mean_tox_nm,
        min_tox_nm: if min_tox.is_finite() {
            min_tox
        } else {
            nominal_tox
        },
        max_tox_nm: max_tox,
        uniformity_pct,
        zones,
        mask_layers,
        per_wafer_time_min,
        lot_time_hours,
        thermal_budget_min_1000c: element.total_thermal_budget_min_1000c,
        map_lines,
        element,
    })
}
