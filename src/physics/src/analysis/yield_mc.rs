//! Монте-Карло оценка выхода годных (die yield) по модели killer-дефектов.
//!
//! Модель объединяет два источника разброса:
//! 1. межпластинный (lot-to-lot) логнормальный разброс плотности killer-дефектов
//!    `D_eff = D0 · exp(σ·Z − σ²/2)`, `Z ~ N(0, 1)`;
//! 2. пуассоновское распределение числа killer-дефектов на кристалле
//!    `K ~ Poisson(D_eff · A_crit)`, где `A_crit` — критическая площадь прибора.
//!
//! Кристалл считается годным при `K = 0`. Комбинация логнормали и пуассона даёт
//! отрицательно-биномиальное (кластерное) распределение, характерное для
//! реальных пластин, и корректно воспроизводит «хвост» пластин с низким выходом.
//!
//! Реализация детерминирована: для каждого семейства/подложки используется
//! собственный поток SplitMix64, инициализированный от `YieldMcConfig::seed`,
//! поэтому результаты воспроизводимы при одинаковой конфигурации.

use std::time::Instant;
use tspice_domain::domain::DeviceKind;

/// Описание подложки (пластины) для статистики выхода годных.
#[derive(Debug, Clone)]
pub struct SubstrateSpec {
    /// Человекочитаемое имя подложки (например, «Si (100), p-тип»).
    pub label: String,
    /// Диаметр пластины, мм.
    pub diameter_mm: f64,
    /// Базовая плотность killer-дефектов D0, см⁻².
    pub killer_defect_density_cm2: f64,
    /// Межпластинный логнормальный разброс плотности дефектов (σ).
    pub inter_lot_sigma: f64,
}

impl SubstrateSpec {
    fn new(label: &str, diameter_mm: f64, killer_defect_density_cm2: f64, inter_lot_sigma: f64) -> Self {
        Self {
            label: label.to_string(),
            diameter_mm,
            killer_defect_density_cm2,
            inter_lot_sigma,
        }
    }
}

/// Стандартный набор подложек для сквозного прогона Монте-Карло.
pub fn default_substrate_specs() -> Vec<SubstrateSpec> {
    vec![
        SubstrateSpec::new("Si (100), p-тип", 300.0, 0.08, 0.30),
        SubstrateSpec::new("Si (111), p-тип", 200.0, 0.12, 0.32),
        SubstrateSpec::new("SOI (100 нм BOX)", 300.0, 0.18, 0.35),
        SubstrateSpec::new("SiC 4H, n-тип", 150.0, 0.55, 0.38),
        SubstrateSpec::new("GaAs (100)", 150.0, 0.65, 0.40),
        SubstrateSpec::new("InP (100)", 100.0, 0.75, 0.42),
        SubstrateSpec::new("GaN/AlGaN на Si", 200.0, 0.95, 0.45),
        SubstrateSpec::new("Сапфир (Al2O3)", 150.0, 0.70, 0.40),
        SubstrateSpec::new("Плавленый кварц", 200.0, 1.10, 0.48),
    ]
}

/// Конфигурация прогона Монте-Карло.
#[derive(Debug, Clone)]
pub struct YieldMcConfig {
    /// Число кристаллов каждого семейства на каждой подложке.
    pub dies_per_kind: usize,
    /// Начальное состояние ГПСЧ (для воспроизводимости).
    pub seed: u64,
    /// Число кристаллов в «партии» между пересэмплированием плотности дефектов.
    pub dies_per_lot: usize,
    /// Множитель критической площади прибора.
    pub area_scale: f64,
    /// Число гистограммных карманов по числу killer-дефектов на кристалл.
    pub histogram_bins: usize,
}

impl Default for YieldMcConfig {
    fn default() -> Self {
        Self {
            dies_per_kind: 1_000_000,
            seed: 0x7F4A_7C15_9E37_79B9,
            dies_per_lot: 2_000,
            area_scale: 1.0,
            histogram_bins: 24,
        }
    }
}

/// Результат по одной паре «семейство прибора × подложка».
#[derive(Debug, Clone)]
pub struct SubstrateYield {
    /// Имя подложки.
    pub substrate_label: String,
    /// Критическая площадь прибора, см².
    pub critical_area_cm2: f64,
    /// Число смоделированных кристаллов.
    pub dies: u64,
    /// Число забракованных кристаллов.
    pub failed: u64,
    /// Доля годных кристаллов (`0..=1`).
    pub yield_frac: f64,
    /// Среднее число killer-дефектов на кристалл.
    pub mean_killer_defects: f64,
    /// Гистограмма числа killer-дефектов на кристалл (последний карман — переполнение).
    pub killer_histogram: Vec<u64>,
}

/// Результат по одному семейству приборов.
#[derive(Debug, Clone)]
pub struct KindYield {
    /// Человекочитаемое имя семейства.
    pub device_label: String,
    /// Идентификатор семейства (`DeviceKind::as_str`).
    pub device_id: &'static str,
    /// Результаты по подложкам.
    pub substrates: Vec<SubstrateYield>,
}

/// Сводка прогона Монте-Карло.
#[derive(Debug, Clone)]
pub struct YieldMcSummary {
    /// Число кристаллов каждого семейства на каждой подложке.
    pub dies_per_kind: usize,
    /// Всего смоделированных кристаллов.
    pub total_simulated: u64,
    /// Время прогона, мс.
    pub elapsed_ms: u64,
    /// Описание вычислительного бекенда.
    pub backend: String,
    /// Результаты по семействам.
    pub kinds: Vec<KindYield>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        radius * angle.cos()
    }

    fn poisson(&mut self, lambda: f64) -> u64 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 30.0 {
            let threshold = (-lambda).exp();
            let mut product = 1.0;
            let mut count = 0u64;
            loop {
                count += 1;
                product *= self.uniform();
                if product <= threshold {
                    return count - 1;
                }
            }
        }
        (lambda + lambda.sqrt() * self.normal())
            .round()
            .max(0.0)
            .min(u64::MAX as f64) as u64
    }
}

/// Критическая площадь прибора, см².
fn critical_area_cm2(kind: DeviceKind) -> f64 {
    match kind {
        DeviceKind::PlanarMosfet => 0.020,
        DeviceKind::FdSoi => 0.014,
        DeviceKind::Finfet => 0.010,
        DeviceKind::GaaNanosheet => 0.008,
        DeviceKind::GaaNanowire => 0.006,
        DeviceKind::Tfet => 0.012,
        DeviceKind::Hemt => 0.022,
        DeviceKind::Memristor => 0.004,
        DeviceKind::Memtransistor => 0.005,
        DeviceKind::CadCustom => 0.010,
    }
}

/// Относительная чувствительность семейства к killer-дефектам.
fn defect_sensitivity(kind: DeviceKind) -> f64 {
    match kind {
        DeviceKind::PlanarMosfet => 1.0,
        DeviceKind::FdSoi => 1.05,
        DeviceKind::Finfet => 1.20,
        DeviceKind::GaaNanosheet => 1.30,
        DeviceKind::GaaNanowire => 1.35,
        DeviceKind::Tfet => 1.15,
        DeviceKind::Hemt => 1.25,
        DeviceKind::Memristor => 1.60,
        DeviceKind::Memtransistor => 1.70,
        DeviceKind::CadCustom => 1.10,
    }
}

/// Человекочитаемое имя семейства приборов.
fn device_label(kind: DeviceKind) -> &'static str {
    match kind {
        DeviceKind::PlanarMosfet => "Планарный bulk MOSFET",
        DeviceKind::FdSoi => "FD-SOI",
        DeviceKind::Finfet => "FinFET",
        DeviceKind::GaaNanosheet => "GAA nanosheet",
        DeviceKind::GaaNanowire => "GAA nanowire",
        DeviceKind::Tfet => "TFET",
        DeviceKind::Hemt => "HEMT (AlGaN/GaN)",
        DeviceKind::Memristor => "Мемристор",
        DeviceKind::Memtransistor => "Мемтранзистор",
        DeviceKind::CadCustom => "CAD custom",
    }
}

fn mix_seed(seed: u64, kind_index: usize, substrate_index: usize) -> u64 {
    let mut hash = seed ^ (kind_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash ^= (substrate_index as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    SplitMix64::new(hash).next_u64()
}

/// Однопоточный прогон Монте-Карло выхода годных.
///
/// `kinds` — семейства приборов, `substrates` — набор подложек,
/// `config` — параметры модели. Возвращает сводку с детализацией
/// по каждому семейству и каждой подложке.
pub fn simulate_yield_monte_carlo(
    kinds: &[DeviceKind],
    substrates: &[SubstrateSpec],
    config: &YieldMcConfig,
) -> YieldMcSummary {
    let start = Instant::now();
    let dies_per_kind = config.dies_per_kind;
    let histogram_bins = config.histogram_bins.max(1);
    let dies_per_lot = config.dies_per_lot.max(1);
    let area_scale = if config.area_scale.is_finite() && config.area_scale > 0.0 {
        config.area_scale
    } else {
        1.0
    };

    let mut kind_results = Vec::with_capacity(kinds.len());
    let mut total_simulated = 0u64;

    for (kind_index, &kind) in kinds.iter().enumerate() {
        let area = critical_area_cm2(kind) * area_scale;
        let sensitivity = defect_sensitivity(kind);
        let mut substrate_results = Vec::with_capacity(substrates.len());

        for (substrate_index, substrate) in substrates.iter().enumerate() {
            let mut rng = SplitMix64::new(mix_seed(config.seed, kind_index, substrate_index));
            let base_density = substrate.killer_defect_density_cm2.max(0.0);
            let sigma = substrate.inter_lot_sigma.max(0.0);
            let mut histogram = vec![0u64; histogram_bins];
            let mut failed = 0u64;
            let mut total_defects = 0u64;
            let mut lot_remaining = 0usize;
            let mut lot_lambda = 0.0;

            for _ in 0..dies_per_kind {
                if lot_remaining == 0 {
                    // Межпластинный логнормальный разброс с сохранением среднего D0.
                    let lot_density = if sigma > 0.0 {
                        base_density * (sigma * rng.normal() - 0.5 * sigma * sigma).exp()
                    } else {
                        base_density
                    };
                    lot_lambda = (lot_density * area * sensitivity).max(0.0);
                    lot_remaining = dies_per_lot;
                }
                lot_remaining -= 1;

                let killers = rng.poisson(lot_lambda);
                total_defects += killers;
                let bin = (killers as usize).min(histogram_bins - 1);
                histogram[bin] += 1;
                if killers > 0 {
                    failed += 1;
                }
            }

            let dies = dies_per_kind as u64;
            total_simulated += dies;
            let pass = dies.saturating_sub(failed);
            let yield_frac = if dies > 0 {
                pass as f64 / dies as f64
            } else {
                0.0
            };
            let mean_killer_defects = if dies > 0 {
                total_defects as f64 / dies as f64
            } else {
                0.0
            };

            substrate_results.push(SubstrateYield {
                substrate_label: substrate.label.clone(),
                critical_area_cm2: area,
                dies,
                failed,
                yield_frac,
                mean_killer_defects,
                killer_histogram: histogram,
            });
        }

        kind_results.push(KindYield {
            device_label: device_label(kind).to_string(),
            device_id: kind.as_str(),
            substrates: substrate_results,
        });
    }

    YieldMcSummary {
        dies_per_kind,
        total_simulated,
        elapsed_ms: start.elapsed().as_millis() as u64,
        backend: "CPU · Poisson–lognormal (SplitMix64)".to_string(),
        kinds: kind_results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> YieldMcConfig {
        YieldMcConfig {
            dies_per_kind: 5_000,
            ..YieldMcConfig::default()
        }
    }

    #[test]
    fn summary_covers_all_pairs() {
        let kinds = [DeviceKind::PlanarMosfet, DeviceKind::Memristor];
        let substrates = default_substrate_specs();
        let summary = simulate_yield_monte_carlo(&kinds, &substrates, &small_config());

        assert_eq!(summary.kinds.len(), kinds.len());
        assert_eq!(summary.dies_per_kind, 5_000);
        assert_eq!(
            summary.total_simulated,
            (kinds.len() * substrates.len() * 5_000) as u64
        );
        for kind in &summary.kinds {
            assert_eq!(kind.substrates.len(), substrates.len());
            for substrate in &kind.substrates {
                assert_eq!(substrate.dies, 5_000);
                assert!(substrate.failed <= substrate.dies);
                let expected = (substrate.dies - substrate.failed) as f64 / substrate.dies as f64;
                assert!((substrate.yield_frac - expected).abs() < 1e-12);
                assert_eq!(substrate.killer_histogram.iter().sum::<u64>(), substrate.dies);
            }
        }
    }

    #[test]
    fn results_are_reproducible() {
        let kinds = [DeviceKind::Finfet];
        let substrates = default_substrate_specs();
        let config = small_config();
        let first = simulate_yield_monte_carlo(&kinds, &substrates, &config);
        let second = simulate_yield_monte_carlo(&kinds, &substrates, &config);

        for (a, b) in first.kinds[0].substrates.iter().zip(&second.kinds[0].substrates) {
            assert_eq!(a.failed, b.failed);
            assert_eq!(a.killer_histogram, b.killer_histogram);
        }
    }

    #[test]
    fn clean_process_has_high_yield() {
        let substrates = [SubstrateSpec::new("Идеальная Si", 300.0, 0.0, 0.0)];
        let config = small_config();
        let summary = simulate_yield_monte_carlo(&[DeviceKind::PlanarMosfet], &substrates, &config);
        let substrate = &summary.kinds[0].substrates[0];
        assert_eq!(substrate.failed, 0);
        assert!((substrate.yield_frac - 1.0).abs() < f64::EPSILON);
    }
}
