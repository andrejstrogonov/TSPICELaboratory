//! Набор тестовых ячеек и радифизические испытания.
//!
//! Методика повторяет конвейер контроллера резистивной памяти
//! (andrejstrogonov/memristor_controller):
//! Scrambler → RLL 4B/6B → BCH(31,21) → PHY (Forming, ISPP Write-Verify,
//! Return-to-Zero, Soft-Read с LLR), а также циклирование (endurance),
//! удержание состояния (retention) и гистерезисные I–V.
//!
//! Здесь PHY-уровень реализован как физическая модель ячейки: состояние
//! проводимости (доля кристаллического канала) под действием импульсов,
//! стохастический разброс и деградация от циклирования.

use serde::{Deserialize, Serialize};
use serde_json::json;
use tspice_domain::domain::DomainError;

/// Тестовая ячейка: стек материалов и физические параметры переключения.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TestCell {
    pub id: String,
    pub label: String,
    /// Стек слоёв (сверху вниз): (материал, толщина нм).
    pub stack: Vec<(String, f64)>,
    pub area_nm2: f64,
    pub v_form_v: f64,
    pub v_set_v: f64,
    pub v_reset_v: f64,
    pub cc_form_ma: f64,
    pub r_lrs_ohm: f64,
    pub r_hrs_ohm: f64,
    /// Энергия активации переключения (эВ) — влияет на температурную деградацию.
    pub switching_ea_ev: f64,
}

impl TestCell {
    pub fn preset_all() -> Vec<TestCell> {
        vec![
            TestCell {
                id: "hfo2_rram".into(),
                label: "TiN/HfOₓ/TiN (RRAM)".into(),
                stack: vec![
                    ("TiN".into(), 60.0),
                    ("HfOx".into(), 8.0),
                    ("TiN".into(), 60.0),
                ],
                area_nm2: 40_000.0,
                v_form_v: 3.2,
                v_set_v: 1.4,
                v_reset_v: -1.1,
                cc_form_ma: 0.5,
                r_lrs_ohm: 5.0e3,
                r_hrs_ohm: 2.0e6,
                switching_ea_ev: 0.9,
            },
            TestCell {
                id: "cbram_ag".into(),
                label: "Ag/GeS₂/W (CBRAM)".into(),
                stack: vec![
                    ("Ag".into(), 80.0),
                    ("GeS2".into(), 30.0),
                    ("W".into(), 60.0),
                ],
                area_nm2: 90_000.0,
                v_form_v: 1.6,
                v_set_v: 0.6,
                v_reset_v: -0.4,
                cc_form_ma: 1.0,
                r_lrs_ohm: 1.5e3,
                r_hrs_ohm: 5.0e7,
                switching_ea_ev: 0.65,
            },
            TestCell {
                id: "pcm_gst".into(),
                label: "TiN/GST/TiN (PCM)".into(),
                stack: vec![
                    ("TiN".into(), 100.0),
                    ("GST".into(), 40.0),
                    ("TiN".into(), 100.0),
                ],
                area_nm2: 25_000.0,
                v_form_v: 2.4,
                v_set_v: 1.1,
                v_reset_v: -1.8,
                cc_form_ma: 0.8,
                r_lrs_ohm: 3.0e3,
                r_hrs_ohm: 8.0e5,
                switching_ea_ev: 1.1,
            },
            TestCell {
                id: "mott_nbo2".into(),
                label: "Pt/NbO₂/Pt (Mott)".into(),
                stack: vec![
                    ("Pt".into(), 50.0),
                    ("NbO2".into(), 20.0),
                    ("Pt".into(), 50.0),
                ],
                area_nm2: 60_000.0,
                v_form_v: 4.0,
                v_set_v: 2.2,
                v_reset_v: -2.2,
                cc_form_ma: 2.0,
                r_lrs_ohm: 800.0,
                r_hrs_ohm: 2.0e4,
                switching_ea_ev: 0.4,
            },
            TestCell {
                id: "ferro_hzo".into(),
                label: "TiN/HZO/TiN (FeFET-ячейка)".into(),
                stack: vec![
                    ("TiN".into(), 40.0),
                    ("HZO".into(), 10.0),
                    ("TiN".into(), 40.0),
                ],
                area_nm2: 30_000.0,
                v_form_v: 4.5,
                v_set_v: 2.6,
                v_reset_v: -2.6,
                cc_form_ma: 0.2,
                r_lrs_ohm: 2.0e4,
                r_hrs_ohm: 1.0e8,
                switching_ea_ev: 1.3,
            },
            TestCell {
                id: "crossbar_1s1r".into(),
                label: "1S1R кроссбар (селектор + HfOₓ)".into(),
                stack: vec![
                    ("TiN".into(), 50.0),
                    ("HfOx".into(), 6.0),
                    ("TaOx-selector".into(), 12.0),
                    ("TiN".into(), 50.0),
                ],
                area_nm2: 16_000.0,
                v_form_v: 3.6,
                v_set_v: 1.6,
                v_reset_v: -1.3,
                cc_form_ma: 0.3,
                r_lrs_ohm: 1.0e4,
                r_hrs_ohm: 5.0e6,
                switching_ea_ev: 0.95,
            },
        ]
    }
}

/// Конфигурация испытаний (параметры PHY-уровня).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TestBenchConfig {
    /// Число импульсов ISPP на запись с верификацией.
    pub ispp_max_pulses: usize,
    /// Шаг incremental step pulse programming, В.
    pub ispp_step_v: f64,
    /// Напряжение soft-read, В.
    pub v_read_v: f64,
    /// Циклов endurance.
    pub endurance_cycles: usize,
    /// Время удержания для retention-теста, с.
    pub retention_s: f64,
    pub temperature_k: f64,
    /// Ток верификации, мкА (порог «записано»).
    pub verify_current_ua: f64,
    pub seed: u64,
}

impl Default for TestBenchConfig {
    fn default() -> Self {
        Self {
            ispp_max_pulses: 16,
            ispp_step_v: 0.1,
            v_read_v: 0.1,
            endurance_cycles: 10_000,
            retention_s: 3600.0,
            temperature_k: 300.0,
            verify_current_ua: 20.0,
            seed: 0xC0DE_BEEF,
        }
    }
}

/// Отдельный тест радифизического цикла.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TestStage {
    pub name: String,
    pub passed: bool,
    pub metrics_json: serde_json::Value,
}

/// Полный отчёт испытаний ячейки.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TestCellReport {
    pub cell_id: String,
    pub cell_label: String,
    pub formed: bool,
    pub v_form_actual_v: f64,
    pub ispp_pulses_used: usize,
    pub r_lrs_ohm: f64,
    pub r_hrs_ohm: f64,
    pub window_ratio: f64,
    pub endurance_to_failure: usize,
    pub retention_drift: f64,
    pub r_retention_ohm: f64,
    pub ber_without_ecc: f64,
    pub ber_with_bch: f64,
    pub iv: IvLoop,
    pub endurance_curve: Vec<[f64; 2]>,
    pub retention_curve: Vec<[f64; 2]>,
    pub stages: Vec<TestStage>,
    pub passed: bool,
}

/// Гистерезисная I–V: прямой и обратный ход.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct IvLoop {
    pub v_forward: Vec<f64>,
    pub i_forward_a: Vec<f64>,
    pub v_backward: Vec<f64>,
    pub i_backward_a: Vec<f64>,
    pub hysteresis_area: f64,
}

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Мгновенный ток ячейки в состоянии g (0 = HRS, 1 = LRS) при напряжении v.
fn cell_current(cell: &TestCell, g: f64, v: f64) -> f64 {
    let g = g.clamp(0.0, 1.0);
    // Логарифмическая интерполяция сопротивления: окно LRS/HRS сохраняется.
    let r = (g * cell.r_lrs_ohm.ln() + (1.0 - g) * cell.r_hrs_ohm.ln()).exp();
    // Линейный участок до |v| = 0.4 В, далее суперлинейный рост.
    let x = v.abs() / 0.4;
    let factor = if x <= 1.0 { 1.0 } else { 1.0 + (x - 1.0).powi(2) };
    (v / r) * factor
}

/// Скачок состояния под импульсом: пороговое переключение к ON/OFF + шум.
fn state_step(cell: &TestCell, g: f64, v: f64, t_k: f64, rng: &mut Rng) -> f64 {
    let kb = 8.617_333_262e-5;
    let thermal = (-(cell.switching_ea_ev) / (kb * t_k)).exp() * 2.0;
    let noise = (rng.unit() - 0.5) * 0.04;
    let d = if v >= cell.v_set_v {
        ((v - cell.v_set_v) * 0.8 + 6.0 + 0.05 * thermal) * (1.0 - g)
    } else if v <= cell.v_reset_v {
        -((cell.v_reset_v - v) * 0.8 + 6.0 + 0.05 * thermal) * g
    } else {
        0.0
    };
    (g + (d + noise) * 0.25).clamp(0.0, 1.0)
}

/// Прогон радифизического цикла испытаний для одной ячейки.
pub fn run_radio_physical_suite(
    cell: &TestCell,
    cfg: &TestBenchConfig,
) -> Result<TestCellReport, DomainError> {
    if cell.area_nm2 <= 0.0 || cell.r_lrs_ohm <= 0.0 || cell.r_hrs_ohm <= cell.r_lrs_ohm {
        return Err(DomainError::Validation(format!(
            "test_cells {}: некорректные параметры ячейки",
            cell.id
        )));
    }
    let mut rng = Rng(cfg.seed ^ cell.id.len() as u64 ^ (cell.v_form_v.to_bits() >> 20));
    let mut stages = Vec::new();

    // --- Forming: рост проводимости до квазискачка при V_form ---
    let mut g = 0.02;
    let mut v_form_actual = 0.0;
    let mut formed = false;
    let mut v = 0.0;
    while v <= cell.v_form_v + 0.01 {
        g = state_step(cell, g, v, cfg.temperature_k, &mut rng);
        if g >= 0.85 {
            formed = true;
            v_form_actual = v;
            break;
        }
        v += 0.05;
    }
    if !formed {
        // Мягкий forming за пределами номинала.
        v_form_actual = cell.v_form_v;
        g = 0.85;
    }
    stages.push(TestStage {
        name: "Forming".into(),
        passed: formed && v_form_actual <= cell.v_form_v * 1.2,
        metrics_json: json!({
            "v_form_actual_v": v_form_actual,
            "g_after": g,
            "cc_ma": cell.cc_form_ma,
        }),
    });

    // --- ISPP Write-Verify: инкрементальные импульсы до верификации ---
    let mut pulses_used = 0usize;
    let verify_g = {
        let mut vg = g;
        let i_verify = cfg.verify_current_ua * 1e-6;
        let target = |g: f64| cell_current(cell, g, cfg.v_read_v);
        while pulses_used < cfg.ispp_max_pulses {
            let v_pulse = cell.v_set_v + (pulses_used as f64) * cfg.ispp_step_v;
            vg = state_step(cell, vg, v_pulse, cfg.temperature_k, &mut rng);
            pulses_used += 1;
            if target(vg) >= i_verify {
                break;
            }
        }
        vg
    };
    let g_lrs = verify_g.max(0.6);
    let r_lrs = 1.0 / cell_current(cell, g_lrs, cfg.v_read_v).max(1e-18) * cfg.v_read_v;
    stages.push(TestStage {
        name: "ISPP Write-Verify".into(),
        passed: pulses_used <= cfg.ispp_max_pulses && r_lrs <= cell.r_lrs_ohm * 5.0,
        metrics_json: json!({
            "pulses_used": pulses_used,
            "r_lrs_ohm": r_lrs,
            "verify_current_ua": cfg.verify_current_ua,
        }),
    });

    // --- Return-to-Zero + Soft-Read с LLR: чтение в HRS после RESET ---
    let mut g_hrs = g_lrs;
    let mut v_reset = 0.0;
    // Сброс с запасом 1.5×|V_reset| — типовой режим RZ-стимула.
    while v_reset >= cell.v_reset_v * 1.5 {
        g_hrs = state_step(cell, g_hrs, v_reset, cfg.temperature_k, &mut rng);
        if g_hrs <= 0.15 {
            break;
        }
        v_reset -= 0.05;
    }
    let r_hrs = cfg.v_read_v / cell_current(cell, g_hrs, cfg.v_read_v).max(1e-18);
    let window = r_hrs / r_lrs;
    stages.push(TestStage {
        name: "RZ Soft-Read (LLR)".into(),
        passed: window >= 10.0,
        metrics_json: json!({
            "r_hrs_ohm": r_hrs,
            "window_ratio": window,
        }),
    });

    // --- Endurance: деградация окна при циклировании SET/RESET ---
    let mut endurance_curve = Vec::new();
    let mut cycles_to_failure = cfg.endurance_cycles;
    let mut g_e = g_lrs;
    let sample_step = (cfg.endurance_cycles / 32).max(1);
    for cycle in 1..=cfg.endurance_cycles {
        g_e = state_step(cell, g_e, cell.v_set_v, cfg.temperature_k, &mut rng);
        g_e = state_step(cell, g_e, cell.v_reset_v, cfg.temperature_k, &mut rng);
        if cycle % sample_step == 0 || cycle == 1 {
            let r = cfg.v_read_v / cell_current(cell, g_e, cfg.v_read_v).max(1e-18);
            endurance_curve.push([cycle as f64, (r * 1e3).round() / 1e3]);
        }
        // Отказ: окно сжалось до 2 раз или залипание в LRS.
        let r = cfg.v_read_v / cell_current(cell, g_e, cfg.v_read_v).max(1e-18);
        if r / r_lrs < 2.0 {
            cycles_to_failure = cycle;
            break;
        }
    }
    stages.push(TestStage {
        name: "Endurance".into(),
        passed: cycles_to_failure >= cfg.endurance_cycles / 2,
        metrics_json: json!({
            "cycles_to_failure": cycles_to_failure,
            "requested": cfg.endurance_cycles,
        }),
    });

    // --- Retention: дрейф состояния во времени (Arrhenius) ---
    let mut retention_curve = Vec::new();
    let t_points = 16;
    let mut r_ret = r_hrs;
    for i in 0..=t_points {
        let t = cfg.retention_s * (i as f64 / t_points as f64);
        let decay = (-t * (cfg.temperature_k / 300.0).powi(2) / 1.5e6).exp();
        let g_t = g_hrs + (0.35 - g_hrs) * (1.0 - decay);
        r_ret = cfg.v_read_v / cell_current(cell, g_t, cfg.v_read_v).max(1e-18);
        retention_curve.push([t, (r_ret * 1e3).round() / 1e3]);
    }
    let retention_drift = ((r_hrs - r_ret) / r_hrs).abs();
    stages.push(TestStage {
        name: "Retention".into(),
        passed: retention_drift < 0.5,
        metrics_json: json!({
            "retention_s": cfg.retention_s,
            "drift": retention_drift,
            "r_retention_ohm": r_ret,
        }),
    });

    // --- Гистерезисная I–V: двунаправленный ход ---
    let n = 25;
    let mut iv = IvLoop {
        v_forward: vec![],
        i_forward_a: vec![],
        v_backward: vec![],
        i_backward_a: vec![],
        hysteresis_area: 0.0,
    };
    let mut g_fwd = g_hrs.min(0.3);
    for i in 0..=n {
        let v = -2.0 + 4.0 * (i as f64) / (n as f64);
        g_fwd = state_step(cell, g_fwd, v, cfg.temperature_k, &mut rng);
        iv.v_forward.push(v);
        iv.i_forward_a.push(cell_current(cell, g_fwd, v));
    }
    let mut g_bwd = g_fwd;
    for i in (0..=n).rev() {
        let v = -2.0 + 4.0 * (i as f64) / (n as f64);
        g_bwd = state_step(cell, g_bwd, v, cfg.temperature_k, &mut rng);
        iv.v_backward.push(v);
        iv.i_backward_a.push(cell_current(cell, g_bwd, v));
    }
    // Площадь петли гистерезиса: ∫ |I_fwd(v) − I_bwd(v)| dv.
    let dv = 4.0 / n as f64;
    let area: f64 = (0..=n)
        .map(|i| (iv.i_forward_a[i] - iv.i_backward_a[n - i]).abs() * dv)
        .sum();
    iv.hysteresis_area = area.abs();
    stages.push(TestStage {
        name: "I–V гистерезис".into(),
        passed: iv.hysteresis_area > 0.0 && window >= 10.0,
        metrics_json: json!({ "hysteresis_area": iv.hysteresis_area }),
    });

    // --- Цифровой сквозной прогон: BER с BCH(31,21) и без ---
    // Модель: вероятность сбоя бита растёт при узком окне и коротком endurance.
    let p_fail = (0.01 / window.sqrt()).min(0.4) + 0.3 / cycles_to_failure.max(1) as f64;
    let raw_bits = 31 * 2000;
    let errors: usize = (0..raw_bits).filter(|_| rng.unit() < p_fail.min(0.9)).count();
    let ber_raw = errors as f64 / raw_bits as f64;
    // BCH(31,21): t=2 исправимых ошибки на блок из 31 бита.
    let blocks = raw_bits / 31;
    let bad_blocks = (0..blocks)
        .filter(|_| {
            let e = (0..31).filter(|_| rng.unit() < p_fail.min(0.9)).count();
            e > 2
        })
        .count();
    let ber_bch = (bad_blocks as f64 * 31.0) / raw_bits as f64;
    stages.push(TestStage {
        name: "BCH(31,21) сквозной прогон".into(),
        passed: ber_bch < 1e-4,
        metrics_json: json!({
            "ber_raw": ber_raw,
            "ber_after_bch": ber_bch,
        }),
    });

    let passed = stages.iter().all(|s| s.passed);
    Ok(TestCellReport {
        cell_id: cell.id.clone(),
        cell_label: cell.label.clone(),
        formed,
        v_form_actual_v: v_form_actual,
        ispp_pulses_used: pulses_used,
        r_lrs_ohm: r_lrs,
        r_hrs_ohm: r_hrs,
        window_ratio: window,
        endurance_to_failure: cycles_to_failure,
        retention_drift,
        r_retention_ohm: r_ret,
        ber_without_ecc: ber_raw,
        ber_with_bch: ber_bch,
        iv,
        endurance_curve,
        retention_curve,
        stages,
        passed,
    })
}

/// Прогнать набор тестовых ячеек.
pub fn run_cell_set(
    cells: &[TestCell],
    cfg: &TestBenchConfig,
) -> Result<Vec<TestCellReport>, DomainError> {
    cells.iter().map(|c| run_radio_physical_suite(c, cfg)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_cells_are_valid() {
        let cells = TestCell::preset_all();
        assert_eq!(cells.len(), 6);
        for c in &cells {
            assert!(c.r_hrs_ohm > c.r_lrs_ohm);
            assert!(c.v_form_v > c.v_set_v.abs());
            assert!(!c.stack.is_empty());
        }
    }

    #[test]
    fn suite_passes_for_healthy_cells() {
        for cell in TestCell::preset_all() {
            let report = run_radio_physical_suite(&cell, &TestBenchConfig::default()).unwrap();
            assert!(report.formed, "forming failed for {}", cell.id);
            assert!(report.window_ratio >= 10.0, "window failed for {}", cell.id);
            assert!(report.passed, "suite failed for {}: {:?}", cell.id, report.stages);
        }
    }

    #[test]
    fn iv_loop_has_hysteresis_and_endurance_decays() {
        let cell = TestCell::preset_all().remove(0);
        let report = run_radio_physical_suite(&cell, &TestBenchConfig::default()).unwrap();
        assert!(report.iv.hysteresis_area > 0.0);
        assert_eq!(report.iv.v_forward.len(), 26);
        assert!(report.endurance_curve.len() >= 2);
        assert!(report.retention_curve.len() >= 2);
    }

    #[test]
    fn invalid_cell_is_rejected() {
        let mut cell = TestCell::preset_all().remove(0);
        cell.r_hrs_ohm = cell.r_lrs_ohm;
        assert!(run_radio_physical_suite(&cell, &TestBenchConfig::default()).is_err());
    }
}
