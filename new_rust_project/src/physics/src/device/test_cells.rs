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
    /// Число транзисторов доступа, включённых параллельно на один резистор.
    /// 0 — ячейка без транзистора (0T1R), 1 — классическая 1T1R и т.д.
    #[serde(default)]
    pub access_transistors: u8,
    /// Сопротивление открытого канала одного транзистора доступа, Ом.
    #[serde(default)]
    pub r_access_on_ohm: f64,
    /// Внешняя кастомная нагрузка, включённая последовательно с прибором, Ом.
    #[serde(default)]
    pub custom_load_ohm: f64,
    /// Ёмкость кастомной нагрузки, нФ (0 — без конденсатора).
    #[serde(default)]
    pub custom_load_cap_nf: f64,
    /// Индуктивность кастомной нагрузки, мкГн (0 — без катушки).
    #[serde(default)]
    pub custom_load_ind_uh: f64,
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
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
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
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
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
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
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
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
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
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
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
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
            },
            // --- Семейство nT1R: n транзисторов доступа на один HfOₓ-элемент ---
            // 0T1R — без транзистора; роль ограничителя тока играет кастомная
            // нагрузка (сопротивление линии/внешний резистор).
            TestCell {
                id: "cell_0t1r".into(),
                label: "0T1R (HfOₓ, без транзистора доступа)".into(),
                stack: vec![
                    ("TiN".into(), 40.0),
                    ("HfOx".into(), 6.0),
                    ("TiN".into(), 40.0),
                ],
                area_nm2: 20_000.0,
                v_form_v: 3.0,
                v_set_v: 1.2,
                v_reset_v: -1.0,
                cc_form_ma: 0.3,
                r_lrs_ohm: 2.0e3,
                r_hrs_ohm: 1.0e6,
                switching_ea_ev: 0.9,
                access_transistors: 0,
                r_access_on_ohm: 0.0,
                custom_load_ohm: 1.0e3,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
            },
            TestCell {
                id: "cell_2t1r".into(),
                label: "2T1R (два параллельных транзистора доступа)".into(),
                stack: vec![
                    ("TiN".into(), 40.0),
                    ("HfOx".into(), 6.0),
                    ("TiN".into(), 40.0),
                ],
                area_nm2: 20_000.0,
                v_form_v: 3.0,
                v_set_v: 1.2,
                v_reset_v: -1.0,
                cc_form_ma: 0.3,
                r_lrs_ohm: 2.0e3,
                r_hrs_ohm: 1.0e6,
                switching_ea_ev: 0.9,
                access_transistors: 2,
                r_access_on_ohm: 2.0e3,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
            },
            TestCell {
                id: "cell_4t1r".into(),
                label: "4T1R (четыре параллельных транзистора доступа)".into(),
                stack: vec![
                    ("TiN".into(), 40.0),
                    ("HfOx".into(), 6.0),
                    ("TiN".into(), 40.0),
                ],
                area_nm2: 20_000.0,
                v_form_v: 3.0,
                v_set_v: 1.2,
                v_reset_v: -1.0,
                cc_form_ma: 0.3,
                r_lrs_ohm: 2.0e3,
                r_hrs_ohm: 1.0e6,
                switching_ea_ev: 0.9,
                access_transistors: 4,
                r_access_on_ohm: 2.0e3,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
            },
            TestCell {
                id: "cell_8t1r".into(),
                label: "8T1R (восемь параллельных транзисторов доступа)".into(),
                stack: vec![
                    ("TiN".into(), 40.0),
                    ("HfOx".into(), 6.0),
                    ("TiN".into(), 40.0),
                ],
                area_nm2: 20_000.0,
                v_form_v: 3.0,
                v_set_v: 1.2,
                v_reset_v: -1.0,
                cc_form_ma: 0.3,
                r_lrs_ohm: 2.0e3,
                r_hrs_ohm: 1.0e6,
                switching_ea_ev: 0.9,
                access_transistors: 8,
                r_access_on_ohm: 2.0e3,
                custom_load_ohm: 0.0,
                custom_load_cap_nf: 0.0,
                custom_load_ind_uh: 0.0,
            },
        ]
    }

    /// Сопротивление параллельных транзисторов доступа, Ом (R_on / n).
    pub fn access_r_on_ohm(&self) -> f64 {
        if self.access_transistors == 0 {
            0.0
        } else {
            self.r_access_on_ohm.max(0.0) / self.access_transistors as f64
        }
    }

    /// Сопротивление цепи доступа, Ом: параллельные транзисторы
    /// (R_on / n) плюс активная часть кастомной нагрузки.
    pub fn series_load_ohm(&self) -> f64 {
        self.access_r_on_ohm() + self.custom_load_ohm.max(0.0)
    }

    /// Импеданс кастомной RLC-нагрузки на частоте `freq_hz`:
    /// (|Z|, Ом; фаза, градусы). Последовательные R (включая сопротивление
    /// доступа), L (мкГн) и C (нФ).
    pub fn load_impedance(&self, freq_hz: f64) -> (f64, f64) {
        let l = self.custom_load_ind_uh.max(0.0) * 1e-6;
        let c = self.custom_load_cap_nf.max(0.0) * 1e-9;
        let r = self.series_load_ohm();
        if freq_hz <= 0.0 {
            // Постоянный ток: конденсатор разрывает цепь.
            return (
                if c > 0.0 { f64::INFINITY } else { r },
                if c > 0.0 { -90.0 } else { 0.0 },
            );
        }
        let w = std::f64::consts::TAU * freq_hz;
        let z_l = w * l;
        let z_c = if c > 0.0 { 1.0 / (w * c) } else { 0.0 };
        let x = z_l - z_c;
        // Минимальный активный наклон для корректной фазы в чисто LC-цепи.
        let r_eff = r.max(1e-6);
        ((r * r + x * x).sqrt(), x.atan2(r_eff).to_degrees())
    }

    /// Предельный ток записи, мА: параллельные транзисторы складывают
    /// допустимый ток (n × базовый compliance).
    pub fn compliance_ma(&self) -> f64 {
        self.cc_form_ma * self.access_transistors.max(1) as f64
    }

    /// Сопротивление резистивного элемента при состоянии g (0 = HRS, 1 = LRS).
    fn element_resistance(&self, g: f64) -> f64 {
        let g = g.clamp(0.0, 1.0);
        (g * self.r_lrs_ohm.ln() + (1.0 - g) * self.r_hrs_ohm.ln()).exp()
    }

    /// Делитель напряжения: какое напряжение падает на элементе при
    /// напряжении драйвера `v_drive` и текущем состоянии `g`.
    fn element_voltage(&self, g: f64, v_drive: f64) -> f64 {
        let r = self.element_resistance(g);
        let load = self.series_load_ohm();
        let total = r + load;
        if total > 0.0 {
            v_drive * r / total
        } else {
            v_drive
        }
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
    /// Число транзисторов доступа (0 = без транзистора).
    #[serde(default)]
    pub access_transistors: u8,
    /// Полное последовательное сопротивление цепи доступа, Ом.
    #[serde(default)]
    pub series_load_ohm: f64,
    /// Предельный ток записи с учётом числа транзисторов, мА.
    #[serde(default)]
    pub compliance_ma: f64,
    pub ber_without_ecc: f64,
    pub ber_with_bch: f64,
    pub iv: IvLoop,
    pub endurance_curve: Vec<[f64; 2]>,
    pub retention_curve: Vec<[f64; 2]>,
    /// Реакция прибора на кастомную RLC-нагрузку (АЧХ + реактивная I–V).
    #[serde(default)]
    pub load_response: Option<LoadResponse>,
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

fn cell_current_impl(cell: &TestCell, g: f64, v: f64, clamp_compliance: bool) -> f64 {
    let g = g.clamp(0.0, 1.0);
    // Логарифмическая интерполяция сопротивления: окно LRS/HRS сохраняется.
    let r = cell.element_resistance(g);
    // Напряжение, реально падающее на элементе после делителя с нагрузкой.
    let v_elem = cell.element_voltage(g, v);
    // Линейный участок до |v| = 0.4 В, далее суперлинейный рост.
    let x = v_elem.abs() / 0.4;
    let factor = if x <= 1.0 { 1.0 } else { 1.0 + (x - 1.0).powi(2) };
    let i = (v_elem / r) * factor;
    if !clamp_compliance {
        return i;
    }
    // Предельный ток записи: параллельные транзисторы складывают ток.
    let i_comp = (cell.compliance_ma() * 1e-3).max(1e-15);
    i_comp * (i / i_comp).tanh()
}

/// Измерительный ток ячейки (soft-read, I–V): ограничением записи НЕ режется.
fn cell_current(cell: &TestCell, g: f64, v: f64) -> f64 {
    cell_current_impl(cell, g, v, false)
}

/// Ток в импульсе записи/forming: срезается compliance-ограничителем.
fn cell_current_write(cell: &TestCell, g: f64, v: f64) -> f64 {
    cell_current_impl(cell, g, v, true)
}

/// Скачок состояния под импульсом на элементе: пороговое переключение
/// к ON/OFF + шум. `v_element` — напряжение на резистивном элементе
/// (драйвер компенсирует падение на цепи доступа). `noise_scale` —
/// масштаб шума (для быстрых временных шагов масштабировать √dt).
fn state_step(
    cell: &TestCell,
    g: f64,
    v_element: f64,
    t_k: f64,
    rng: &mut Rng,
    noise_scale: f64,
) -> f64 {
    let kb = 8.617_333_262e-5;
    let thermal = (-(cell.switching_ea_ev) / (kb * t_k)).exp() * 2.0;
    let noise = (rng.unit() - 0.5) * 0.04 * noise_scale;
    let d = if v_element >= cell.v_set_v {
        ((v_element - cell.v_set_v) * 0.8 + 6.0 + 0.05 * thermal) * (1.0 - g)
    } else if v_element <= cell.v_reset_v {
        -((cell.v_reset_v - v_element) * 0.8 + 6.0 + 0.05 * thermal) * g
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
    // Разные сид-потоки для ячеек с одинаковой длиной id (0T1R/2T1R/4T1R/8T1R).
    let mut id_hash: u64 = 0x9E37_79B9_7F4A_7C15;
    for b in cell.id.as_bytes() {
        id_hash = id_hash.wrapping_mul(1099_511_628_211) ^ *b as u64;
    }
    let mut rng = Rng(cfg.seed ^ id_hash ^ (cell.v_form_v.to_bits() >> 20));
    let mut stages = Vec::new();

    // --- Forming: рост проводимости до квазискачка при V_form ---
    let mut g = 0.02;
    let mut v_form_actual = 0.0;
    let mut formed = false;
    let mut v = 0.0;
    while v <= cell.v_form_v + 0.01 {
        let v_elem = cell.element_voltage(g, v);
        g = state_step(cell, g, v_elem, cfg.temperature_k, &mut rng, 1.0);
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
    let mut i_write_ma = 0.0f64;
    let verify_g = {
        let mut vg = g;
        let i_verify = cfg.verify_current_ua * 1e-6;
        // Верификация — это soft-read, поэтому без среза по compliance.
        let target = |g: f64| cell_current(cell, g, cfg.v_read_v);
        while pulses_used < cfg.ispp_max_pulses {
            let v_pulse = cell.v_set_v + (pulses_used as f64) * cfg.ispp_step_v;
            vg = state_step(cell, vg, v_pulse, cfg.temperature_k, &mut rng, 1.0);
            i_write_ma = cell_current_write(cell, vg, v_pulse) * 1e3;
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
            "i_write_last_ma": i_write_ma,
        }),
    });

    // --- Return-to-Zero + Soft-Read с LLR: чтение в HRS после RESET ---
    let mut g_hrs = g_lrs;
    let mut v_reset = 0.0;
    // Сброс с запасом 1.5×|V_reset| — типовой режим RZ-стимула.
    while v_reset >= cell.v_reset_v * 1.5 {
        g_hrs = state_step(cell, g_hrs, v_reset, cfg.temperature_k, &mut rng, 1.0);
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

    // --- Нагрузка доступа: nT1R / кастомная нагрузка ---
    // Проверяем, что измеренный ток LRS укладывается в compliance прибора.
    let i_lrs_ma = cfg.v_read_v / r_lrs * 1e3;
    stages.push(TestStage {
        name: "Нагрузка доступа (nT1R)".into(),
        passed: cell.series_load_ohm() >= 0.0 && i_lrs_ma <= cell.compliance_ma() * 1.01,
        metrics_json: json!({
            "access_transistors": cell.access_transistors,
            "r_access_on_ohm": cell.r_access_on_ohm,
            "custom_load_ohm": cell.custom_load_ohm,
            "series_load_ohm": cell.series_load_ohm(),
            "compliance_ma": cell.compliance_ma(),
            "i_lrs_ma": i_lrs_ma,
        }),
    });

    // --- Endurance: деградация окна при циклировании SET/RESET ---
    let mut endurance_curve = Vec::new();
    let mut cycles_to_failure = cfg.endurance_cycles;
    let mut g_e = g_lrs;
    let sample_step = (cfg.endurance_cycles / 32).max(1);
    for cycle in 1..=cfg.endurance_cycles {
        g_e = state_step(cell, g_e, cell.v_set_v, cfg.temperature_k, &mut rng, 1.0);
        g_e = state_step(cell, g_e, cell.v_reset_v, cfg.temperature_k, &mut rng, 1.0);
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
        let v_elem = cell.element_voltage(g_fwd, v);
        g_fwd = state_step(cell, g_fwd, v_elem, cfg.temperature_k, &mut rng, 1.0);
        iv.v_forward.push(v);
        iv.i_forward_a.push(cell_current(cell, g_fwd, v));
    }
    let mut g_bwd = g_fwd;
    for i in (0..=n).rev() {
        let v = -2.0 + 4.0 * (i as f64) / (n as f64);
        let v_elem = cell.element_voltage(g_bwd, v);
        g_bwd = state_step(cell, g_bwd, v_elem, cfg.temperature_k, &mut rng, 1.0);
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
        access_transistors: cell.access_transistors,
        series_load_ohm: cell.series_load_ohm(),
        compliance_ma: cell.compliance_ma(),
        ber_without_ecc: ber_raw,
        ber_with_bch: ber_bch,
        iv,
        endurance_curve,
        retention_curve,
        load_response: Some(run_load_response(cell, cfg)),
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

/// Реакция прибора, подключённого через кастомную RLC-нагрузку:
/// амплитудно-частотная характеристика импеданса и I–V, снятая
/// развёрткой через этот фильтр (реактивная перестройка кривой).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoadResponse {
    pub freq_hz: Vec<f64>,
    pub z_mag_ohm: Vec<f64>,
    pub z_phase_deg: Vec<f64>,
    /// Напряжение драйвера в точках выборки (треугольная развёртка).
    pub iv_v: Vec<f64>,
    pub i_forward_a: Vec<f64>,
    pub i_backward_a: Vec<f64>,
    /// Частота резонанса последовательного контура, Гц (0 — нет LC).
    pub resonance_hz: f64,
    /// Эффективная постоянная времени нагрузки, с.
    pub tau_s: f64,
}

/// Быстрый расчёт реакции на RLC-нагрузку (без полного радифизического
/// цикла): вызывается из UI при каждом изменении R/C/L, поэтому должен
/// оставаться дёшевым (десятки тысяч шагов интегрирования).
pub fn run_load_response(cell: &TestCell, cfg: &TestBenchConfig) -> LoadResponse {
    let l = cell.custom_load_ind_uh.max(0.0) * 1e-6;
    let c = cell.custom_load_cap_nf.max(0.0) * 1e-9;
    let r_series = cell.series_load_ohm();

    // --- АЧХ импеданса: 1 кГц … 100 МГц, 12 точек на декаду ---
    let mut freq_hz = Vec::new();
    let mut z_mag_ohm = Vec::new();
    let mut z_phase_deg = Vec::new();
    for decade in 3..8 {
        for m in 0..12 {
            let f = 10f64.powi(decade) * 10f64.powf(m as f64 / 12.0);
            let (z, ph) = cell.load_impedance(f);
            freq_hz.push(f);
            z_mag_ohm.push(if z.is_finite() { z } else { 1e12 });
            z_phase_deg.push(ph);
        }
    }
    let resonance_hz = if l > 0.0 && c > 0.0 {
        1.0 / (std::f64::consts::TAU * (l * c).sqrt())
    } else {
        0.0
    };
    let tau_s = if c > 0.0 && r_series > 0.0 {
        r_series * c
    } else if l > 0.0 {
        l / (r_series + cell.r_lrs_ohm).max(1e-9)
    } else {
        0.0
    };

    let mut rng = Rng(
        cfg.seed
            ^ 0xB0A0_CAFE
            ^ (cell.custom_load_ohm.to_bits() >> 17)
            ^ (cell.custom_load_cap_nf.to_bits() >> 11)
            ^ (cell.custom_load_ind_uh.to_bits() >> 5),
    );
    let mut iv_v = Vec::new();
    let mut i_forward_a = Vec::new();
    let mut i_backward_a = Vec::new();

    if l <= 0.0 && c <= 0.0 {
        // Статический случай (только R): квазистатическая I–V развёртка.
        let n = 40;
        let mut g = 0.05f64;
        for i in 0..=n {
            let v = -2.0 + 4.0 * (i as f64) / (n as f64);
            let v_elem = cell.element_voltage(g, v);
            g = state_step(cell, g, v_elem, cfg.temperature_k, &mut rng, 1.0);
            iv_v.push(v);
            i_forward_a.push(cell_current(cell, g, v));
        }
        for i in (0..=n).rev() {
            let v = -2.0 + 4.0 * (i as f64) / (n as f64);
            let v_elem = cell.element_voltage(g, v);
            g = state_step(cell, g, v_elem, cfg.temperature_k, &mut rng, 1.0);
            i_backward_a.push(cell_current(cell, g, v));
        }
    } else {
        // Интегрирование последовательного контура R-L-C-память
        // полунеявным Эйлером: V(t) = q/C + L·di/dt + (R + R_mem(g))·i.
        // Развёртка на несколько постоянных времени нагрузки, чтобы
        // блокировка постоянного тока конденсатором была видна в хвосте.
        let steps_dir = 4000usize;
        let t_dir = 400e-6f64;
        let dt = t_dir / steps_dir as f64;
        let noise_scale = (dt / 2e-6).sqrt();
        // Минимальное активное сопротивление для численной устойчивости.
        let r_min = if r_series > 0.0 { r_series } else { 1.0 };
        let i_comp = (cell.compliance_ma() * 1e-3).max(1e-12);
        let mut g = 0.05f64;
        let mut q = 0f64;
        let mut cur = 0f64;
        for dir in 0..2 {
            for s in 0..=steps_dir {
                let tt = s as f64 * dt;
                let v_drv = if dir == 0 {
                    -2.0 + 4.0 * tt / t_dir
                } else {
                    2.0 - 4.0 * tt / t_dir
                };
                let v_cap = if c > 0.0 { q / c } else { 0.0 };
                let r_mem = cell.element_resistance(g);
                cur = if l > 0.0 {
                    (cur * (l / dt) + (v_drv - v_cap)) / (l / dt + r_min + r_mem)
                } else {
                    (v_drv - v_cap) / (r_min + r_mem)
                };
                // Транзисторный ограничитель тока в переходных процессах.
                cur = i_comp * (cur / i_comp).tanh();
                if c > 0.0 {
                    q += cur * dt;
                }
                let v_mem = r_mem * cur;
                g = state_step(cell, g, v_mem, cfg.temperature_k, &mut rng, noise_scale);
                if s % 100 == 0 {
                    if dir == 0 {
                        iv_v.push(v_drv);
                        i_forward_a.push(cur);
                    } else {
                        i_backward_a.push(cur);
                    }
                }
            }
        }
    }

    LoadResponse {
        freq_hz,
        z_mag_ohm,
        z_phase_deg,
        iv_v,
        i_forward_a,
        i_backward_a,
        resonance_hz,
        tau_s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_cells_are_valid() {
        let cells = TestCell::preset_all();
        assert_eq!(cells.len(), 10);
        for c in &cells {
            assert!(c.r_hrs_ohm > c.r_lrs_ohm);
            assert!(c.v_form_v > c.v_set_v.abs());
            assert!(!c.stack.is_empty());
        }
    }

    #[test]
    fn access_transistor_presets_scale_series_load() {
        let cells = TestCell::preset_all();
        let find = |id: &str| cells.iter().find(|c| c.id == id).unwrap();
        let t0 = find("cell_0t1r");
        let t2 = find("cell_2t1r");
        let t4 = find("cell_4t1r");
        let t8 = find("cell_8t1r");
        assert_eq!(t0.access_transistors, 0);
        assert!(t0.series_load_ohm() > 0.0);
        assert!(t8.series_load_ohm() < t4.series_load_ohm());
        assert!(t4.series_load_ohm() < t2.series_load_ohm());
        assert!(t8.compliance_ma() > t2.compliance_ma());
    }

    #[test]
    fn custom_load_raises_measured_lrs() {
        let mut cell = TestCell::preset_all()
            .into_iter()
            .find(|c| c.id == "cell_2t1r")
            .unwrap();
        let base = run_radio_physical_suite(&cell, &TestBenchConfig::default()).unwrap();
        cell.custom_load_ohm = 5.0e4;
        let loaded = run_radio_physical_suite(&cell, &TestBenchConfig::default()).unwrap();
        assert!(loaded.series_load_ohm > base.series_load_ohm);
        assert!(loaded.r_lrs_ohm > base.r_lrs_ohm);
    }

    #[test]
    fn iv_curves_are_not_clipped_flat() {
        // Измерительная I–V не должна срезаться compliance-ограничителем:
        // тангенс-плато никогда не превышает ток ограничителя, поэтому
        // пик прямого хода обязан быть больше I_compliance.
        for cell in TestCell::preset_all() {
            let report = run_radio_physical_suite(&cell, &TestBenchConfig::default()).unwrap();
            let peak = report
                .iv
                .i_forward_a
                .iter()
                .map(|i| i.abs())
                .fold(0.0f64, f64::max);
            // Клетки, порог переключения которых лежит внутри развёртки ±2 В,
            // обязаны показывать LRS-ток выше токоограничителя.
            if cell.v_set_v <= 2.0 {
                assert!(
                    peak > cell.compliance_ma() * 1e-3,
                    "IV clipped by compliance for {}: peak={peak}",
                    cell.id
                );
            }
            let mut bits: Vec<u64> = report
                .iv
                .i_forward_a
                .iter()
                .filter(|i| **i != 0.0)
                .map(|i| i.to_bits())
                .collect();
            bits.sort_unstable();
            bits.dedup();
            assert!(bits.len() > 20, "IV degenerate for {}", cell.id);
        }
    }

    fn cell_by_id(id: &str) -> TestCell {
        TestCell::preset_all()
            .into_iter()
            .find(|c| c.id == id)
            .unwrap()
    }

    #[test]
    fn capacitive_load_blocks_dc_current() {
        let mut cell = cell_by_id("cell_2t1r");
        cell.custom_load_cap_nf = 10.0;
        let resp = run_load_response(&cell, &TestBenchConfig::default());
        let peak = resp
            .i_forward_a
            .iter()
            .map(|i| i.abs())
            .fold(0.0f64, f64::max);
        let tail = resp.i_forward_a[resp.i_forward_a.len() - 3..]
            .iter()
            .map(|i| i.abs())
            .fold(0.0f64, f64::max);
        assert!(peak > 0.0);
        assert!(
            tail < 0.6 * peak,
            "capacitor did not block DC: tail={tail}, peak={peak}"
        );
        // На низких частотах ёмкость даёт больший импеданс, чем на высоких.
        let (z_lo, ph_lo) = cell.load_impedance(1e3);
        let (z_hi, _) = cell.load_impedance(1e8);
        assert!(z_lo > z_hi);
        assert!(ph_lo < -45.0);
    }

    #[test]
    fn inductor_capacitor_load_resonates() {
        let mut cell = cell_by_id("cell_8t1r");
        cell.custom_load_ind_uh = 10.0;
        cell.custom_load_cap_nf = 10.0;
        let resp = run_load_response(&cell, &TestBenchConfig::default());
        let expected = 1.0f64 / (std::f64::consts::TAU * (10e-6f64 * 10e-9f64).sqrt());
        assert!((resp.resonance_hz / expected - 1.0).abs() < 0.01);
        // Фаза на резонансе близка к нулю (активный режим контура).
        let idx = resp
            .freq_hz
            .iter()
            .enumerate()
            .min_by(|a, b| {
                (a.1 - expected)
                    .abs()
                    .partial_cmp(&(b.1 - expected).abs())
                    .unwrap()
            })
            .map(|(i, _)| i)
            .unwrap();
        assert!(resp.z_phase_deg[idx].abs() < 10.0);
        // Реактивная развёртка нетривиальна.
        assert_eq!(resp.i_forward_a.len(), 41);
        assert_eq!(resp.i_backward_a.len(), 41);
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
