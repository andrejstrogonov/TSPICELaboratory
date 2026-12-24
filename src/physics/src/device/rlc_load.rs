//! Кастомная RLC-нагрузка произвольного прибора (однополюсник на выводе).
//!
//! Общий механизм для всех семейств приборов: нагрузка включается
//! последовательно с прибором, заданным статической характеристикой
//! `i(v)` (снятой кривой). При изменении R/L/C кривые реакции
//! перестраиваются мгновенно: АЧХ импеданса считается аналитически,
//! реактивная I–V — интегрированием последовательного контура
//! `V(t) = q/C + L·di/dt + R·i + v_прибора(i)`.

use serde::{Deserialize, Serialize};

/// Кастомная нагрузка: последовательные R [Ом], C [нФ], L [мкГн].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RlcLoad {
    pub r_ohm: f64,
    pub cap_nf: f64,
    pub ind_uh: f64,
}

impl Default for RlcLoad {
    fn default() -> Self {
        Self {
            r_ohm: 0.0,
            cap_nf: 0.0,
            ind_uh: 0.0,
        }
    }
}

impl RlcLoad {
    pub fn is_static(&self) -> bool {
        self.cap_nf.max(0.0) <= 0.0 && self.ind_uh.max(0.0) <= 0.0
    }

    /// Импеданс нагрузки на частоте `freq_hz`: (|Z|, Ом; фаза, град),
    /// с учётом дополнительного последовательного сопротивления `r_series`
    /// (сопротивление цепи прибора/доступа).
    pub fn impedance(&self, freq_hz: f64, r_series: f64) -> (f64, f64) {
        let l = self.ind_uh.max(0.0) * 1e-6;
        let c = self.cap_nf.max(0.0) * 1e-9;
        let r = self.r_ohm.max(0.0) + r_series.max(0.0);
        if freq_hz <= 0.0 {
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

    /// Частота резонанса последовательного контура, Гц (0 — нет LC).
    pub fn resonance_hz(&self) -> f64 {
        let l = self.ind_uh.max(0.0) * 1e-6;
        let c = self.cap_nf.max(0.0) * 1e-9;
        if l > 0.0 && c > 0.0 {
            1.0 / (std::f64::consts::TAU * (l * c).sqrt())
        } else {
            0.0
        }
    }

    /// Эффективная постоянная времени контура, с.
    pub fn tau_s(&self, r_series: f64) -> f64 {
        let l = self.ind_uh.max(0.0) * 1e-6;
        let c = self.cap_nf.max(0.0) * 1e-9;
        let r = self.r_ohm.max(0.0) + r_series.max(0.0);
        if c > 0.0 && r > 0.0 {
            r * c
        } else if l > 0.0 {
            l / r.max(1e-9)
        } else {
            0.0
        }
    }
}

/// Частотная характеристика нагрузки (АЧХ импеданса).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadSpectrum {
    pub freq_hz: Vec<f64>,
    pub z_mag_ohm: Vec<f64>,
    pub z_phase_deg: Vec<f64>,
    pub resonance_hz: f64,
    pub tau_s: f64,
}

/// АЧХ: 1 кГц … 100 МГц, 12 точек на декаду.
pub fn load_spectrum(load: &RlcLoad, r_series: f64) -> LoadSpectrum {
    let mut freq_hz = Vec::new();
    let mut z_mag_ohm = Vec::new();
    let mut z_phase_deg = Vec::new();
    for decade in 3..8 {
        for m in 0..12 {
            let f = 10f64.powi(decade) * 10f64.powf(m as f64 / 12.0);
            let (z, ph) = load.impedance(f, r_series);
            freq_hz.push(f);
            z_mag_ohm.push(if z.is_finite() { z } else { 1e12 });
            z_phase_deg.push(ph);
        }
    }
    LoadSpectrum {
        freq_hz,
        z_mag_ohm,
        z_phase_deg,
        resonance_hz: load.resonance_hz(),
        tau_s: load.tau_s(r_series),
    }
}

/// Реактивная I–V: треугольная развёртка напряжения драйвера через
/// RLC-нагрузку; ток — отклик прибора со статической характеристикой.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ReactiveSweep {
    /// Напряжение драйвера в точках выборки (прямой ход, по возрастанию).
    pub v_drive: Vec<f64>,
    pub i_forward_a: Vec<f64>,
    /// Обратный ход: ток записан во времени (от v_max к v_min).
    pub i_backward_a: Vec<f64>,
}

/// Линейная интерполяция характеристики с фиксацией краёв вне диапазона.
/// `xs` монотонна (возрастающая или убывающая).
pub fn interp_clamped(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() || xs.len() != ys.len() {
        return 0.0;
    }
    let n = xs.len();
    if n == 1 {
        return ys[0];
    }
    let desc = xs[0] > xs[n - 1];
    let (x_lo, y_lo, x_hi, y_hi) = if desc {
        (xs[n - 1], ys[n - 1], xs[0], ys[0])
    } else {
        (xs[0], ys[0], xs[n - 1], ys[n - 1])
    };
    if x <= x_lo {
        return y_lo;
    }
    if x >= x_hi {
        return y_hi;
    }
    let (mut lo, mut hi) = (0usize, n - 1);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let go_up = if desc { x > xs[mid] } else { x < xs[mid] };
        if go_up {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let span = xs[hi] - xs[lo];
    let t = if span.abs() > 1e-300 {
        (x - xs[lo]) / span
    } else {
        0.0
    };
    ys[lo] + t * (ys[hi] - ys[lo])
}

/// Напряжение на приборе и ток при последовательном R: нагрузочная прямая
/// `v + r·i(v) = e` (бинарный поиск корня непрерывной характеристики).
fn solve_load_line(xs: &[f64], ys: &[f64], r: f64, i_max: f64, e: f64) -> (f64, f64) {
    if r <= 0.0 {
        return (e, interp_clamped(xs, ys, e));
    }
    let f = |v: f64| v + r * interp_clamped(xs, ys, v) - e;
    let span = 1.0 + r * i_max + e.abs();
    let mut lo = e - span;
    let mut hi = e + span;
    // Гарантированная смена знака: |r·i(v)| ≤ r·i_max при |v−e| ≤ span.
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let v_d = 0.5 * (lo + hi);
    (v_d, interp_clamped(xs, ys, v_d))
}

/// Развёртка прибора (характеристика `ys = i(xs)`) через RLC-нагрузку.
/// Чистая R — нагрузочная прямая; с L или C — интегрирование контура
/// полунеявным Эйлером с бисекцией узла (устойчиво при любых R/L/C).
pub fn reactive_sweep_curve(xs: &[f64], ys: &[f64], load: &RlcLoad, v_min: f64, v_max: f64) -> ReactiveSweep {
    let mut out = ReactiveSweep::default();
    if xs.len() < 2 || v_max <= v_min {
        return out;
    }
    let i_max = ys.iter().fold(0.0f64, |acc, y| acc.max(y.abs()));

    if load.is_static() {
        // Статический случай: мгновенная нагрузочная прямая, оба хода.
        let n = 40;
        for dir in 0..2 {
            for s in 0..=n {
                let frac = s as f64 / n as f64;
                let v_drv = if dir == 0 {
                    v_min + (v_max - v_min) * frac
                } else {
                    v_max - (v_max - v_min) * frac
                };
                let (_, i) = solve_load_line(xs, ys, load.r_ohm.max(0.0), i_max, v_drv);
                if dir == 0 {
                    out.v_drive.push(v_drv);
                    out.i_forward_a.push(i);
                } else {
                    out.i_backward_a.push(i);
                }
            }
        }
        return out;
    }

    let r = load.r_ohm.max(0.0);
    let l = load.ind_uh.max(0.0) * 1e-6;
    let c = load.cap_nf.max(0.0) * 1e-9;
    let steps_dir = 4000usize;
    let t_dir = 400e-6f64;
    let dt = t_dir / steps_dir as f64;
    let k = l / dt + r;
    let mut q = 0f64;
    let mut i_prev = 0f64;
    for dir in 0..2 {
        for s in 0..=steps_dir {
            let tt = s as f64 * dt;
            let v_drv = if dir == 0 {
                v_min + (v_max - v_min) * tt / t_dir
            } else {
                v_max - (v_max - v_min) * tt / t_dir
            };
            let v_cap = if c > 0.0 { q / c } else { 0.0 };
            let e = v_drv - v_cap + (l / dt) * i_prev;
            let (_, i) = solve_load_line(xs, ys, k, i_max, e);
            if c > 0.0 {
                q += i * dt;
            }
            i_prev = i;
            if s % 100 == 0 {
                if dir == 0 {
                    out.v_drive.push(v_drv);
                    out.i_forward_a.push(i);
                } else {
                    out.i_backward_a.push(i);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resistive_device(r_dev: f64) -> (Vec<f64>, Vec<f64>) {
        let xs: Vec<f64> = (0..=40).map(|i| 2.0 * i as f64 / 40.0).collect();
        let ys: Vec<f64> = xs.iter().map(|v| v / r_dev).collect();
        (xs, ys)
    }

    #[test]
    fn resistive_load_gives_load_line() {
        let (xs, ys) = resistive_device(1e3);
        let load = RlcLoad {
            r_ohm: 4e3,
            ..Default::default()
        };
        let sweep = reactive_sweep_curve(&xs, &ys, &load, 0.0, 2.0);
        // При i=v/Rdev нагрузочная прямая даёт i = V/(Rdev+R) точно.
        let idx = sweep.v_drive.len() - 1;
        let expected = 2.0 / 5e3;
        assert!(
            (sweep.i_forward_a[idx] - expected).abs() / expected < 1e-3,
            "load line mismatch: {}",
            sweep.i_forward_a[idx]
        );
    }

    #[test]
    fn capacitor_blocks_dc_tail() {
        let xs: Vec<f64> = (0..=40).map(|i| -2.0 + 4.0 * i as f64 / 40.0).collect();
        let ys: Vec<f64> = xs.iter().map(|v| v / 1e3).collect();
        let load = RlcLoad {
            cap_nf: 100.0,
            ..Default::default()
        };
        let sweep = reactive_sweep_curve(&xs, &ys, &load, -2.0, 2.0);
        let peak = sweep.i_forward_a.iter().fold(0.0f64, |a, i| a.max(i.abs()));
        let tail = sweep.i_forward_a[sweep.i_forward_a.len() - 3..]
            .iter()
            .fold(0.0f64, |a, i| a.max(i.abs()));
        assert!(peak > 0.0);
        assert!(tail < 0.6 * peak, "capacitor did not block DC: tail={tail}, peak={peak}");
    }

    #[test]
    fn inductor_limits_current_slew() {
        let (xs, ys) = resistive_device(1e3);
        // τ = L/R = 1 Гн/1 кОм = 1 мс ≫ 400 мкс развёртки: ток не успевает
        // дойти до установившегося 2 В/1 кОм и растёт как (1/L)∫V dt.
        let load = RlcLoad {
            ind_uh: 1.0e6,
            ..Default::default()
        };
        let sweep = reactive_sweep_curve(&xs, &ys, &load, 0.0, 2.0);
        let end = *sweep.i_forward_a.last().unwrap();
        let steady = 2.0 / 1e3;
        assert!(end > 0.0);
        assert!(end < 0.5 * steady, "inductor did not limit slew: end={end}");
    }

    #[test]
    fn no_load_reproduces_device_curve() {
        let (xs, ys) = resistive_device(1e3);
        let load = RlcLoad::default();
        let sweep = reactive_sweep_curve(&xs, &ys, &load, 0.0, 2.0);
        for (v, i) in sweep.v_drive.iter().zip(sweep.i_forward_a.iter()) {
            assert!((i - v / 1e3).abs() * 1e3 / (v / 1e3).max(1e-12) < 0.02, "v={v}");
        }
    }

    #[test]
    fn spectrum_shows_resonance_and_capacitive_phase() {
        let cap = RlcLoad {
            r_ohm: 100.0,
            cap_nf: 10.0,
            ind_uh: 0.0,
        };
        let sp = load_spectrum(&cap, 0.0);
        assert_eq!(sp.freq_hz.len(), 60);
        let (z_lo, ph_lo) = cap.impedance(1e3, 100.0);
        let (z_hi, _) = cap.impedance(1e8, 100.0);
        assert!(z_lo > z_hi);
        assert!(ph_lo < -45.0);
        let lc = RlcLoad {
            r_ohm: 100.0,
            cap_nf: 10.0,
            ind_uh: 10.0,
        };
        let f0 = 1.0f64 / (std::f64::consts::TAU * (10e-6f64 * 10e-9f64).sqrt());
        assert!((lc.resonance_hz() / f0 - 1.0).abs() < 0.01);
        let (z_res, ph_res) = lc.impedance(f0, 100.0);
        assert!((z_res - 200.0).abs() < 2.0, "at resonance Z≈R: {z_res}");
        assert!(ph_res.abs() < 5.0);
    }

    #[test]
    fn interp_handles_descending_and_clamps() {
        let xs = [2.0, 1.0, 0.0];
        let ys = [4.0, 2.0, 0.0];
        assert!((interp_clamped(&xs, &ys, 1.5) - 3.0).abs() < 1e-12);
        assert!((interp_clamped(&xs, &ys, 5.0) - 4.0).abs() < 1e-12);
        assert!((interp_clamped(&xs, &ys, -3.0)).abs() < 1e-12);
    }
}
