//! Расчёт характеристик прибора по параметрам и рассчитанным кривым.
//!
//! Повторяет отчёт master-версии (Python `model.py`: extract_transfer_metrics,
//! extract_output_metrics, extract_cv): пороговое напряжение, подпороговый
//! наклон SS, Ion/Ioff, крутизна gm, Ron/gds, ёмкости Cgg/CGSO/CGDO для
//! MOS-семейств и R_on/R_off/V_set/V_reset/площадь гистерезиса для
//! мемристорных приборов. Непараметрические метрики берутся из ядра
//! [`tspice_solver::extraction::extract_curve_metrics`] (алгоритм A-5, шаг 5).

use std::collections::BTreeMap;

use tspice_solver::domain::{CurveResult, Device, DeviceKind};
use tspice_solver::engine;
use tspice_solver::extraction::{CvSweep, ExtractionInput, IvSweep};

/// Строка таблицы характеристик: (название, отформатированное значение).
pub type CharRow = (String, String);

/// Приставки СИ для compact-формата (русские обозначения).
const SI_PREFIXES: [(f64, &str); 12] = [
    (1e12, "Т"),
    (1e9, "Г"),
    (1e6, "М"),
    (1e3, "к"),
    (1.0, ""),
    (1e-3, "м"),
    (1e-6, "мк"),
    (1e-9, "н"),
    (1e-12, "п"),
    (1e-15, "ф"),
    (1e-18, "а"),
    (1e-21, "з"),
];

/// Форматирование величины в единицах СИ с русской приставкой: 2.5e-6 А -> "2.5 мкА".
pub fn fmt_si(value: f64, unit: &str) -> String {
    if !value.is_finite() {
        return "—".to_string();
    }
    if value == 0.0 {
        return if unit.is_empty() {
            "0".to_string()
        } else {
            format!("0 {unit}")
        };
    }
    let abs = value.abs();
    if abs >= 1e21 || abs < 1e-18 {
        return format!("{value:.3e} {unit}").trim().to_string();
    }
    let mut best: Option<(f64, &'static str)> = None;
    for &(factor, prefix) in SI_PREFIXES.iter() {
        let scaled = abs / factor;
        if (1.0..1000.0).contains(&scaled) {
            best = Some((factor, prefix));
            break;
        }
    }
    let (factor, prefix) = best.unwrap_or((1.0, ""));
    let scaled = value / factor;
    let mut mantissa = format!("{scaled:.3}");
    if mantissa.contains('.') {
        mantissa = mantissa
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string();
    }
    if unit.is_empty() {
        mantissa
    } else {
        format!("{mantissa} {prefix}{unit}")
    }
}

/// Безразмерная величина (отношения, коэффициенты).
fn fmt_ratio(value: f64) -> String {
    if !value.is_finite() {
        return "—".to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let abs = value.abs();
    if abs >= 1e4 || abs < 1e-3 {
        format!("{value:.3e}")
    } else {
        format!("{value:.3}")
    }
}

fn row(name: &str, value: String) -> CharRow {
    (name.to_string(), value)
}

/// Полная таблица характеристик для текущего прибора и рассчитанных кривых.
/// Статические (параметрические) строки выдаются для каждого семейства,
/// метрики по кривым — когда соответствующие расчёты выполнены.
pub fn compute_characteristics(
    device: &Device,
    plots: &[CurveResult],
    metrics: &BTreeMap<String, f64>,
) -> Vec<CharRow> {
    let mut rows = Vec::new();
    rows.extend(static_rows(device));
    if device.kind.is_memory() {
        rows.extend(memory_rows(device, plots, metrics));
    } else if device.kind.is_mos() || plots.iter().any(is_transfer_curve) {
        // TFET/HEMT/CAD получают метрики по кривым (S10 поведенческая ВАХ или
        // импортированные измерения), MOS — по кривым A-3 либо статически.
        rows.extend(mos_rows(device, plots));
    }
    rows
}

/// Статические характеристики из параметров прибора (доступны всегда).
fn static_rows(device: &Device) -> Vec<CharRow> {
    let k_boltzmann = 1.380_649e-23_f64;
    let q = 1.602_176_634e-19_f64;
    let eps0 = 8.854_187_812_8e-12_f64;
    let thermal_v = k_boltzmann * device.temperature_k / q;
    let cox = device.oxide_capacitance_per_area();
    let w_eff = device.effective_width_um();
    let mut rows = vec![
        row("Cox (оксид затвора)", fmt_si(cox, "Ф/м²")),
        row(
            "V_T = kT/q",
            format!("{:.2} мВ", thermal_v * 1e3),
        ),
        row("W_eff", format!("{w_eff:.4} мкм")),
        row(
            "W_eff / L",
            format!("{:.1}", w_eff / device.length_um.max(1e-9)),
        ),
    ];
    if device.doping_cm3 > 0.0 {
        let doping_m3 = device.doping_cm3 * 1e6;
        let debye = (eps0 * device.epsilon_r * thermal_v / (q * doping_m3)).sqrt();
        rows.push(row("λ_D (длина Дебая)", fmt_si(debye, "м")));
    }
    if device.kind.is_memory() {
        rows.push(row(
            "R_off / R_on (параметр)",
            fmt_ratio(device.high_resistance_ohm / device.low_resistance_ohm.max(1e-9)),
        ));
    }
    rows
}

/// Идёт ли кривая как развёртка Id–Vg (включая Id–Vg мемтранзистора).
fn is_transfer_curve(curve: &CurveResult) -> bool {
    curve.kind == "idvg" || curve.kind == "memory_idvg"
}

fn is_output_curve(curve: &CurveResult) -> bool {
    curve.kind == "idvd"
}

fn is_cv_curve(curve: &CurveResult) -> bool {
    curve.kind == "cv_cgg"
}

/// Разбирает смещение из метки кривой вида "... Vd = 0.05 V)" / "... Vg = 0.8 V)".
fn parse_bias(label: &str, key: &str, default_v: f64) -> f64 {
    if let Some(pos) = label.find(key) {
        let tail = &label[pos + key.len()..];
        let number: String = tail
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
            .collect();
        if let Ok(v) = number.parse::<f64>() {
            if v.is_finite() {
                return v;
            }
        }
    }
    default_v
}

/// Характеристики MOS-семейств по рассчитанным кривым (A-5, шаг 5).
fn mos_rows(device: &Device, plots: &[CurveResult]) -> Vec<CharRow> {
    let transfers: Vec<&CurveResult> = plots.iter().filter(|c| is_transfer_curve(c)).collect();
    if transfers.is_empty() {
        return Vec::new();
    }
    let id_vg_graphs: Vec<IvSweep> = transfers
        .iter()
        .map(|c| IvSweep {
            v: c.x.clone(),
            i: c.y.clone(),
            bias_v: parse_bias(&c.label, "Vd = ", 0.05),
            instance_length_um: Some(device.length_um),
            instance_width_um: Some(device.width_um),
        })
        .collect();
    let id_vd_graphs: Vec<IvSweep> = plots
        .iter()
        .filter(|c| is_output_curve(c))
        .map(|c| IvSweep {
            v: c.x.clone(),
            i: c.y.clone(),
            bias_v: parse_bias(&c.label, "Vg = ", 1.0),
            instance_length_um: Some(device.length_um),
            instance_width_um: Some(device.width_um),
        })
        .collect();
    let cv_graphs: Vec<CvSweep> = plots
        .iter()
        .filter(|c| is_cv_curve(c))
        .map(|c| CvSweep {
            vg: c.x.clone(),
            cgg_f: c.y.clone(),
        })
        .collect();

    let input = ExtractionInput {
        id_vg_graphs,
        id_vd_graphs,
        cv_graphs,
        ..Default::default()
    };
    let params = engine::device_extraction_params(device);
    let m = tspice_solver::extraction::extract_curve_metrics(&params, &input);

    let mut rows = Vec::new();
    if let Some(v) = m.vth_constant_current_v {
        rows.push(row("VTH (Id = 1e-7·W/L)", fmt_si(v, "В")));
    }
    if let Some(ss) = m.ss_mv_dec {
        rows.push(row("SS (подпороговый наклон)", format!("{ss:.1} мВ/дек")));
    }
    if let Some(v) = m.ion_a {
        rows.push(row("Ion (макс. Id)", fmt_si(v, "А")));
    }
    if let Some(v) = m.ioff_a {
        rows.push(row("Ioff (мин. Id)", fmt_si(v, "А")));
    }
    if let Some(v) = m.ion_ioff_ratio {
        rows.push(row("Ion / Ioff", fmt_ratio(v)));
    }
    if let Some(gm) = m.gm_max_s {
        rows.push(row("gm_max", fmt_si(gm, "С")));
        let vd_lin = parse_bias(&transfers[0].label, "Vd = ", 0.05).max(1e-3);
        let cox = device.oxide_capacitance_per_area();
        let w_m = device.effective_width_um() * 1e-6;
        let l_m = device.length_um * 1e-6;
        let mu_gm = gm * l_m / (w_m * cox * vd_lin);
        rows.push(row(
            "μ (из gm)",
            format!("{:.1} см²/(В·с)", mu_gm * 1e4),
        ));
        if let Some(ion) = m.ion_a.filter(|i| *i > 0.0) {
            rows.push(row("gm / Ion", format!("{:.1} В⁻¹", gm / ion)));
        }
    }
    if let Some(ron) = m.ron_ohm {
        rows.push(row("Ron (Vd→0)", fmt_si(ron, "Ом")));
        let cox = device.oxide_capacitance_per_area();
        let vd_lin = parse_bias(&transfers[0].label, "Vd = ", 0.05).max(1e-3);
        let mu_ron = (device.length_um / device.effective_width_um().max(1e-9))
            / (cox * ron * vd_lin);
        rows.push(row(
            "μ (из Ron)",
            format!("{:.1} см²/(В·с)", mu_ron * 1e-4),
        ));
    }
    if let Some(gds) = m.gds_s.filter(|g| g.abs() > 1e-18) {
        rows.push(row("gds (насыщение)", fmt_si(gds, "См")));
        rows.push(row("ro = 1/gds", fmt_si(1.0 / gds.abs(), "Ом")));
    }
    if let Some(cgg) = m.cgg_mean_f {
        rows.push(row("Cgg (средн.)", fmt_si(cgg, "Ф")));
    }
    if let Some(v) = m.cgso_f_m {
        rows.push(row("CGSO", fmt_si(v, "Ф/м")));
    }
    if let Some(v) = m.cgdo_f_m {
        rows.push(row("CGDO", fmt_si(v, "Ф/м")));
    }
    rows
}

/// Напряжения переключения V_set / V_reset по петле гистерезиса I–V:
/// пересечение точкой |R| = sqrt(R_on·R_off) на положительной (set) и
/// отрицательной (reset) ветвях.
fn switching_voltages(v: &[f64], i: &[f64]) -> (Option<f64>, Option<f64>) {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for (idx, &curr) in i.iter().enumerate().take(v.len()) {
        let vv = v[idx];
        if curr.abs() > 1e-15 && vv.abs() > 1e-9 {
            pts.push((vv, (vv / curr).abs()));
        }
    }
    if pts.len() < 4 {
        return (None, None);
    }
    let v_max = pts.iter().fold(0.0_f64, |acc, (vv, _)| acc.max(vv.abs()));
    let mut r_on = f64::INFINITY;
    let mut r_off = 0.0_f64;
    for (vv, r) in &pts {
        if vv.abs() > 0.2 * v_max {
            r_on = r_on.min(*r);
            r_off = r_off.max(*r);
        }
    }
    if r_off <= r_on || r_on <= 0.0 {
        return (None, None);
    }
    let r_star = (r_on * r_off).sqrt();
    let mut set_crossings: Vec<f64> = Vec::new();
    let mut reset_crossings: Vec<f64> = Vec::new();
    for pair in pts.windows(2) {
        let (v0, r0) = pair[0];
        let (v1, r1) = pair[1];
        let d0 = r0 - r_star;
        let d1 = r1 - r_star;
        if (d0 < 0.0) != (d1 < 0.0) {
            let t = d0 / (d0 - d1);
            let vc = v0 + t * (v1 - v0);
            if vc > 0.0 {
                set_crossings.push(vc);
            } else if vc < 0.0 {
                reset_crossings.push(vc);
            }
        }
    }
    let mean = |xs: &[f64]| -> Option<f64> {
        if xs.is_empty() {
            None
        } else {
            Some(xs.iter().sum::<f64>() / xs.len() as f64)
        }
    };
    (mean(&set_crossings), mean(&reset_crossings))
}

fn push_metric(rows: &mut Vec<CharRow>, metrics: &BTreeMap<String, f64>, key: &str, name: &str, unit: &str) {
    if let Some(v) = metrics.get(key) {
        let formatted = if unit.is_empty() {
            fmt_ratio(*v)
        } else {
            fmt_si(*v, unit)
        };
        rows.push(row(name, formatted));
    }
}

/// Характеристики мемристорных приборов (state-ODE, алгоритм A-4).
fn memory_rows(
    device: &Device,
    plots: &[CurveResult],
    metrics: &BTreeMap<String, f64>,
) -> Vec<CharRow> {
    let mut rows = Vec::new();
    if device.kind == DeviceKind::Memristor {
        push_metric(
            &mut rows,
            metrics,
            "MEMRISTOR_R_ON_OHM",
            "R_on (LRS)",
            "Ом",
        );
        push_metric(
            &mut rows,
            metrics,
            "MEMRISTOR_R_OFF_OHM",
            "R_off (HRS)",
            "Ом",
        );
        push_metric(
            &mut rows,
            metrics,
            "MEMRISTOR_ON_OFF_RATIO",
            "R_off / R_on",
            "",
        );
        push_metric(
            &mut rows,
            metrics,
            "MEMRISTOR_HYSTERESIS_AREA_A_V",
            "Площадь гистерезиса",
            "А·В",
        );
        push_metric(&mut rows, metrics, "MEMRISTOR_I_MAX_A", "I_max", "А");
    } else {
        push_metric(&mut rows, metrics, "MEMTRANSISTOR_ION_A", "Ion", "А");
        push_metric(&mut rows, metrics, "MEMTRANSISTOR_IOFF_A", "Ioff", "А");
        push_metric(
            &mut rows,
            metrics,
            "MEMTRANSISTOR_ON_OFF_RATIO",
            "Ion / Ioff",
            "",
        );
        push_metric(&mut rows, metrics, "RETENTION_TIME_S", "τ удержания", "с");
    }
    push_metric(
        &mut rows,
        metrics,
        "MEMORY_STATE_SWING",
        "Размах состояния Δx",
        "",
    );

    // V_set / V_reset из первой петли I–V (memristor) либо из Id–Vg (memtransistor)
    if let Some(iv) = plots.iter().find(|c| c.kind == "memristor_iv") {
        let (v_set, v_reset) = switching_voltages(&iv.x, &iv.y);
        if let Some(v) = v_set {
            rows.push(row("V_set (переключение)", fmt_si(v, "В")));
        }
        if let Some(v) = v_reset {
            rows.push(row("V_reset (переключение)", fmt_si(v, "В")));
        }
    }
    // Для мемтранзистора передаточная Id–Vg даёт VTH/SS/gm тем же алгоритмом.
    if device.kind == DeviceKind::Memtransistor
        && plots.iter().any(is_transfer_curve)
    {
        rows.extend(mos_rows(device, plots));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use tspice_solver::domain::DeviceKind;

    fn linear(start: f64, end: f64, n: usize) -> Vec<f64> {
        if n <= 1 {
            return vec![start];
        }
        (0..n)
            .map(|i| start + (end - start) * i as f64 / (n - 1) as f64)
            .collect()
    }

    #[test]
    fn fmt_si_applies_russian_prefixes() {
        assert_eq!(fmt_si(2.5e-6, "А"), "2.5 мкА");
        assert_eq!(fmt_si(1.2e3, "Ом"), "1.2 кОм");
        assert_eq!(fmt_si(0.45, "В"), "450 мВ");
        assert_eq!(fmt_si(1.0e-12, "Ф"), "1 пФ");
        assert_eq!(fmt_si(0.24, "В"), "240 мВ");
        assert!(!fmt_si(f64::NAN, "А").is_empty());
    }

    #[test]
    fn static_rows_present_for_every_family() {
        for kind in DeviceKind::ALL {
            let device = Device::new("d", kind);
            let rows = compute_characteristics(&device, &[], &BTreeMap::new());
            let names: Vec<&str> = rows.iter().map(|(n, _)| n.as_str()).collect();
            assert!(
                names.contains(&"Cox (оксид затвора)"),
                "{kind}: {names:?}"
            );
            assert!(names.contains(&"V_T = kT/q"), "{kind}: {names:?}");
            assert!(names.contains(&"W_eff"), "{kind}: {names:?}");
        }
    }

    #[test]
    fn mos_transfer_characteristics_match_synthetic_curve() {
        let mut device = Device::new("nmos", DeviceKind::PlanarMosfet);
        device.width_um = 10.0;
        device.length_um = 1.0;
        device.tox_nm = 10.0;
        // Идеальная подпороговая экспонента: Id = 1e-10 · 10^(Vg/0.06)
        let vg = linear(-0.2, 0.5, 71);
        let id: Vec<f64> = vg
            .iter()
            .map(|&v| 1e-10 * 10f64.powf(v / 0.06))
            .collect();
        let curve = CurveResult {
            kind: "idvg".into(),
            label: "Id–Vg (linear, Vd = 0.05 V)".into(),
            x_name: "Vg".into(),
            y_name: "Id".into(),
            x: vg,
            y: id,
        };
        let rows = compute_characteristics(&device, &[curve], &BTreeMap::new());
        let get = |name: &str| -> Option<&String> {
            rows.iter().find(|(n, _)| n == name).map(|(_, v)| v)
        };
        let ss: f64 = get("SS (подпороговый наклон)")
            .expect("SS")
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .expect("SS number");
        assert!((ss - 60.0).abs() < 6.0, "SS={ss}");
        assert!(get("Ion / Ioff").is_some());
        assert!(get("gm_max").is_some());
        // VTH на токе 1e-7·W/L = 1e-6 А -> Vg = 0.06·log10(1e-6/1e-10) = 0.24 В
        let vth_text = get("VTH (Id = 1e-7·W/L)").expect("VTH").clone();
        let mut parts = vth_text.split(' ');
        let vth_num: f64 = parts.next().unwrap().parse().expect("VTH number");
        let vth = match parts.next().unwrap_or("В") {
            "мВ" => vth_num * 1e-3,
            _ => vth_num,
        };
        assert!((vth - 0.24).abs() < 0.02, "VTH={vth} ({vth_text})");
    }

    #[test]
    fn memristor_switching_voltages_from_hysteresis_loop() {
        // Петля: на положительной ветви R переключается 1e4→100 Ом около +0.3 В,
        // на отрицательной — обратно около -0.35 В.
        let v = linear(-1.0, 1.0, 401);
        let i: Vec<f64> = v
            .iter()
            .map(|&vv| {
                let r = if vv >= 0.3 { 100.0 } else if vv <= -0.35 { 100.0 } else { 1e4 };
                vv / r
            })
            .collect();
        let (set, reset) = switching_voltages(&v, &i);
        let set = set.expect("V_set");
        let reset = reset.expect("V_reset");
        assert!((set - 0.3).abs() < 0.02, "set={set}");
        assert!((reset + 0.35).abs() < 0.02, "reset={reset}");
    }

    #[test]
    fn memristor_rows_include_solver_summary_metrics() {
        let device = Device::new("mrs", DeviceKind::Memristor);
        let mut metrics = BTreeMap::new();
        metrics.insert("MEMRISTOR_R_ON_OHM".into(), 120.0);
        metrics.insert("MEMRISTOR_ON_OFF_RATIO".into(), 850.0);
        let rows = compute_characteristics(&device, &[], &metrics);
        let names: Vec<&str> = rows.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"R_on (LRS)"), "{names:?}");
        assert!(names.contains(&"R_off / R_on"), "{names:?}");
    }
}
