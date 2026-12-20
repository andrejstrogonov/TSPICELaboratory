//! Управляющий модуль выбора вычислительного маршрута по анализу оборудования.
//!
//! Модуль принимает отчёт `system_scan::SystemScanReport` и формирует
//! рекомендации: какие расчёты TSPICE запускать на GPU (wgpu f32/f64), а какие —
//! на CPU. Отдельно распознаются NVIDIA RTX 30 (Ampere, compute capability 8.6)
//! и RTX 40 (Ada, compute capability 8.9), в том числе по данным `nvidia-smi`.
//! Рекомендации не заменяют фактическую проверку возможностей: если адаптер не
//! поддерживает `shader-f64`, FP64-расчёты честно направляются на CPU.

use serde_json::{json, Value};

use crate::gpu::GpuAdapterInfo;
use crate::system_scan::SystemScanReport;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvidiaGeneration {
    /// NVIDIA RTX 30 (Ampere, compute capability 8.6).
    AmpereRtx30,
    /// NVIDIA RTX 40 (Ada Lovelace, compute capability 8.9).
    AdaRtx40,
    /// Прочая NVIDIA (например, GTX 16/RTX 20 или профессиональная серия).
    Other,
}

impl NvidiaGeneration {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AmpereRtx30 => "rtx30_ampere",
            Self::AdaRtx40 => "rtx40_ada",
            Self::Other => "nvidia_other",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::AmpereRtx30 => "NVIDIA RTX 30 (Ampere)",
            Self::AdaRtx40 => "NVIDIA RTX 40 (Ada)",
            Self::Other => "NVIDIA (прочая серия)",
        }
    }

    pub fn series(&self) -> Option<u32> {
        match self {
            Self::AmpereRtx30 => Some(30),
            Self::AdaRtx40 => Some(40),
            Self::Other => None,
        }
    }

    pub fn compute_capability_hint(&self) -> Option<&'static str> {
        match self {
            Self::AmpereRtx30 => Some("8.6"),
            Self::AdaRtx40 => Some("8.9"),
            Self::Other => None,
        }
    }
}

/// Распознавание поколения NVIDIA по имени адаптера и/или compute capability.
pub fn classify_nvidia_generation(
    name: &str,
    compute_capability: Option<&str>,
) -> Option<NvidiaGeneration> {
    if let Some(cc) = compute_capability {
        let cc = cc.trim();
        if cc.starts_with("8.9") {
            return Some(NvidiaGeneration::AdaRtx40);
        }
        if cc.starts_with("8.6") {
            return Some(NvidiaGeneration::AmpereRtx30);
        }
        if cc.starts_with("8.") || cc.starts_with("7.") || cc.starts_with("9.") || cc.starts_with("6.") {
            return Some(NvidiaGeneration::Other);
        }
    }
    let lower = name.to_ascii_lowercase();
    if lower.contains("rtx 40") || lower.contains("rtx40") || lower.contains("ada") {
        return Some(NvidiaGeneration::AdaRtx40);
    }
    if lower.contains("rtx 30") || lower.contains("rtx30") || lower.contains("ampere") {
        return Some(NvidiaGeneration::AmpereRtx30);
    }
    if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("quadro") || lower.contains("tesla") {
        return Some(NvidiaGeneration::Other);
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalculationKind {
    FemThermal,
    FemElectrostatics,
    ReducedPde,
    QuantumPoisson,
    MemoryOde,
    LatticeField,
    DefectMap,
    NeuralUnet,
    NeuralGnn,
}

impl CalculationKind {
    pub const ALL: [CalculationKind; 9] = [
        CalculationKind::FemThermal,
        CalculationKind::FemElectrostatics,
        CalculationKind::ReducedPde,
        CalculationKind::QuantumPoisson,
        CalculationKind::MemoryOde,
        CalculationKind::LatticeField,
        CalculationKind::DefectMap,
        CalculationKind::NeuralUnet,
        CalculationKind::NeuralGnn,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FemThermal => "fem_thermal",
            Self::FemElectrostatics => "fem_electrostatics",
            Self::ReducedPde => "reduced_pde_characteristics",
            Self::QuantumPoisson => "quantum_poisson",
            Self::MemoryOde => "memory_state_ode",
            Self::LatticeField => "lattice_field",
            Self::DefectMap => "defect_map",
            Self::NeuralUnet => "neural_unet",
            Self::NeuralGnn => "neural_gnn",
        }
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::FemThermal => "Температурное поле (FEM, FP64)",
            Self::FemElectrostatics => "Электростатика и ёмкость (FEM, FP64)",
            Self::ReducedPde => "Характеристики Id–Vg / Id–Vd (reduced PDE)",
            Self::QuantumPoisson => "Самосогласованный Quantum-Poisson (FP64)",
            Self::MemoryOde => "Петли памяти (state-ODE)",
            Self::LatticeField => "Поле кристаллической решётки (f32)",
            Self::DefectMap => "Карта и классификация дефектов (f32)",
            Self::NeuralUnet => "U-Net суррогат полей (Rust native)",
            Self::NeuralGnn => "GNN / PINN суррогат (Rust native)",
        }
    }

    pub fn requires_fp64(&self) -> bool {
        matches!(
            self,
            Self::FemThermal | Self::FemElectrostatics | Self::QuantumPoisson
        )
    }

    pub fn supports_gpu_path(&self) -> bool {
        matches!(
            self,
            Self::FemThermal
                | Self::FemElectrostatics
                | Self::QuantumPoisson
                | Self::LatticeField
                | Self::DefectMap
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecommendedBackend {
    /// wgpu compute с FP64 (`shader-f64`): FEM, Quantum-Poisson.
    GpuWgpuFp64,
    /// wgpu compute с FP32: решётка, дефекты, классификация кристаллов.
    GpuWgpuFp32,
    /// Нативный Rust-решатель на CPU.
    CpuRust,
    /// CPU-фолбэк для GPU-задачи при отсутствии подходящих возможностей.
    CpuFallback,
}

impl RecommendedBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GpuWgpuFp64 => "gpu_wgpu_fp64",
            Self::GpuWgpuFp32 => "gpu_wgpu_fp32",
            Self::CpuRust => "cpu_rust",
            Self::CpuFallback => "cpu_fallback",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::GpuWgpuFp64 => "GPU wgpu FP64",
            Self::GpuWgpuFp32 => "GPU wgpu FP32",
            Self::CpuRust => "CPU Rust",
            Self::CpuFallback => "CPU fallback",
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::GpuWgpuFp64 | Self::GpuWgpuFp32)
    }
}

#[derive(Debug, Clone, Default)]
pub struct HardwareAssessment {
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub cpu_usage_percent: Option<f64>,
    pub ram_total_gb: f64,
    pub ram_available_gb: f64,
    pub ram_utilization_percent: f64,
    /// Активный для wgpu адаптер (именно его использует GpuRuntime::global()).
    pub active_gpu_name: Option<String>,
    pub active_gpu_backend: Option<String>,
    pub active_gpu_device_type: Option<String>,
    pub active_gpu_vram_gb: f64,
    pub active_gpu_fp64: bool,
    pub gpu_runtime_ready: bool,
    pub rtx30: bool,
    pub rtx40: bool,
    pub nvidia_generation: Option<NvidiaGeneration>,
    pub nvidia_series: Option<u32>,
    pub compute_capability: Option<String>,
    pub driver_version: Option<String>,
    pub cuda_runtime_present: bool,
    pub cuda_initialized: bool,
    pub cuda_device_count: usize,
    pub detected_nvidia_names: Vec<String>,
}

impl HardwareAssessment {
    pub fn to_json(&self) -> Value {
        json!({
            "cpu_brand": self.cpu_brand,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "cpu_usage_percent": self.cpu_usage_percent,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "ram_utilization_percent": self.ram_utilization_percent,
            "active_gpu_name": self.active_gpu_name,
            "active_gpu_backend": self.active_gpu_backend,
            "active_gpu_device_type": self.active_gpu_device_type,
            "active_gpu_vram_gb": self.active_gpu_vram_gb,
            "active_gpu_fp64": self.active_gpu_fp64,
            "gpu_runtime_ready": self.gpu_runtime_ready,
            "rtx30": self.rtx30,
            "rtx40": self.rtx40,
            "nvidia_generation": self.nvidia_generation.map(|g| g.as_str()),
            "nvidia_generation_label": self.nvidia_generation.map(|g| g.label()),
            "nvidia_series": self.nvidia_series,
            "compute_capability": self.compute_capability,
            "driver_version": self.driver_version,
            "cuda_runtime_present": self.cuda_runtime_present,
            "cuda_initialized": self.cuda_initialized,
            "cuda_device_count": self.cuda_device_count,
            "detected_nvidia_names": self.detected_nvidia_names,
        })
    }

    pub fn gpu_label(&self) -> String {
        match (&self.active_gpu_name, self.nvidia_generation) {
            (Some(name), Some(generation)) => format!("{name} · {}", generation.label()),
            (Some(name), None) => name.clone(),
            (None, Some(generation)) => format!("{} (обнаружена, но wgpu-адаптер не активен)", generation.label()),
            (None, None) => "GPU не обнаружена".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CalculationRecommendation {
    pub calculation: CalculationKind,
    pub title: String,
    pub backend: RecommendedBackend,
    pub use_gpu: bool,
    pub requires_fp64: bool,
    pub estimated_vram_mb: u64,
    pub estimated_speedup_factor: Option<f64>,
    pub reason: String,
    pub fallback: String,
}

impl CalculationRecommendation {
    pub fn to_json(&self) -> Value {
        json!({
            "calculation": self.calculation.as_str(),
            "title": self.title,
            "backend": self.backend.as_str(),
            "backend_label": self.backend.label(),
            "use_gpu": self.use_gpu,
            "requires_fp64": self.requires_fp64,
            "estimated_vram_mb": self.estimated_vram_mb,
            "estimated_speedup_factor": self.estimated_speedup_factor,
            "reason": self.reason,
            "fallback": self.fallback,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ComputeControlReport {
    pub assessment: HardwareAssessment,
    pub profile: String,
    pub recommendations: Vec<CalculationRecommendation>,
    pub warnings: Vec<String>,
}

impl ComputeControlReport {
    pub fn recommendation(&self, kind: CalculationKind) -> Option<&CalculationRecommendation> {
        self.recommendations.iter().find(|r| r.calculation == kind)
    }

    pub fn should_use_gpu(&self, kind: CalculationKind) -> bool {
        self.recommendation(kind).map(|r| r.use_gpu).unwrap_or(false)
    }

    pub fn recommended_backend(&self, kind: CalculationKind) -> Option<RecommendedBackend> {
        self.recommendation(kind).map(|r| r.backend)
    }

    pub fn gpu_calculations(&self) -> Vec<CalculationKind> {
        self.recommendations
            .iter()
            .filter(|r| r.use_gpu)
            .map(|r| r.calculation)
            .collect()
    }

    pub fn cpu_calculations(&self) -> Vec<CalculationKind> {
        self.recommendations
            .iter()
            .filter(|r| !r.use_gpu)
            .map(|r| r.calculation)
            .collect()
    }

    pub fn profile_label(&self) -> &'static str {
        match self.profile.as_str() {
            "gpu_first_fp64_f32" => "GPU-first: FP64 на GPU для FEM/Quantum + FP32 на GPU для решётки/дефектов",
            "gpu_fp32_cpu_fp64" => "Гибрид: FP32 на GPU, FP64-расчёты на CPU",
            "gpu_fp32_only" => "GPU только для f32-задач, остальное на CPU",
            _ => "CPU-only: все расчёты на CPU",
        }
    }

    pub fn summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Профиль: {}\nОборудование: CPU {} ({} физ. / {} лог. ядер), ОЗУ {:.2} ГБ (свободно {:.2} ГБ)\nGPU: {}\n",
            self.profile_label(),
            self.assessment.cpu_brand,
            self.assessment.physical_cores,
            self.assessment.logical_cores,
            self.assessment.ram_total_gb,
            self.assessment.ram_available_gb,
            self.assessment.gpu_label()
        ));
        if let Some(cc) = &self.assessment.compute_capability {
            out.push_str(&format!(
                "NVIDIA compute capability: {} · драйвер: {} · FP64 wgpu: {}\n",
                cc,
                self.assessment.driver_version.as_deref().unwrap_or("н/д"),
                if self.assessment.active_gpu_fp64 { "да" } else { "нет" }
            ));
        }
        out.push_str("Рекомендации:\n");
        for rec in &self.recommendations {
            out.push_str(&format!(
                "- {}: {}{}\n  {}\n",
                rec.title,
                rec.backend.label(),
                rec.estimated_speedup_factor
                    .map(|s| format!(" (~{:.1}× к CPU)", s))
                    .unwrap_or_default(),
                rec.reason
            ));
        }
        for warning in &self.warnings {
            out.push_str(&format!("Предупреждение: {}\n", warning));
        }
        out
    }

    pub fn to_json(&self) -> Value {
        json!({
            "profile": self.profile,
            "profile_label": self.profile_label(),
            "assessment": self.assessment.to_json(),
            "recommendations": self.recommendations.iter().map(CalculationRecommendation::to_json).collect::<Vec<_>>(),
            "warnings": self.warnings,
            "summary": self.summary(),
        })
    }

    pub fn to_json_string(&self) -> String {
        serde_json::to_string_pretty(&self.to_json()).unwrap_or_else(|_| "{}".to_string())
    }
}

#[derive(Debug, Clone)]
struct NvidiaSmiGpu {
    name: String,
    memory_mib: Option<u64>,
    driver_version: Option<String>,
    compute_capability: Option<String>,
}

fn parse_nvidia_smi_gpus(lines: &[String]) -> Vec<NvidiaSmiGpu> {
    lines
        .iter()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.is_empty() || parts[0].is_empty() {
                return None;
            }
            let name = parts[0].to_string();
            let memory_mib = parts.get(1).and_then(|field| {
                field
                    .split_whitespace()
                    .next()
                    .and_then(|token| token.parse::<u64>().ok())
            });
            let driver_version = parts
                .get(2)
                .map(|s| s.to_string())
                .filter(|s| !s.is_empty() && *s != "[N/A]");
            let compute_capability = parts
                .get(3)
                .map(|s| s.to_string())
                .filter(|s| !s.is_empty() && *s != "[N/A]");
            Some(NvidiaSmiGpu {
                name,
                memory_mib,
                driver_version,
                compute_capability,
            })
        })
        .collect()
}

fn is_nvidia_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("rtx")
        || lower.contains("quadro")
        || lower.contains("tesla")
}

fn assess_hardware(report: &SystemScanReport) -> HardwareAssessment {
    let active_gpu: Option<&GpuAdapterInfo> = report
        .gpus
        .iter()
        .find(|g| g.active)
        .map(|g| &g.info);
    let smi_gpus = parse_nvidia_smi_gpus(&report.cuda.nvidia_smi_gpus);
    let mut detected_nvidia_names: Vec<String> = smi_gpus.iter().map(|g| g.name.clone()).collect();
    for gpu in &report.gpus {
        if is_nvidia_name(&gpu.info.name) && !detected_nvidia_names.contains(&gpu.info.name) {
            detected_nvidia_names.push(gpu.info.name.clone());
        }
    }
    for device in &report.cuda.devices {
        if !detected_nvidia_names.contains(device) {
            detected_nvidia_names.push(device.clone());
        }
    }

    let smi_match = active_gpu.and_then(|gpu| {
        smi_gpus.iter().find(|s| {
            let a = gpu.name.to_ascii_lowercase();
            let b = s.name.to_ascii_lowercase();
            a == b || a.contains(&b) || b.contains(&a)
        })
    });
    let smi_fallback = smi_match.or_else(|| smi_gpus.first());

    let generation = active_gpu
        .and_then(|gpu| {
            let lower = gpu.name.to_ascii_lowercase();
            if gpu.is_rtx40 || gpu.is_rtx30 || lower.contains("nvidia") || lower.contains("rtx") {
                let cc = smi_match.and_then(|s| s.compute_capability.as_deref());
                classify_nvidia_generation(&gpu.name, cc)
            } else {
                None
            }
        })
        .or_else(|| {
            smi_fallback.and_then(|smi| {
                classify_nvidia_generation(&smi.name, smi.compute_capability.as_deref())
            })
        })
        .or_else(|| {
            report
                .gpus
                .iter()
                .map(|g| &g.info)
                .filter(|g| is_nvidia_name(&g.name) || g.is_rtx30 || g.is_rtx40)
                .find_map(|gpu| classify_nvidia_generation(&gpu.name, None))
        });

    let compute_capability = smi_match
        .and_then(|s| s.compute_capability.clone())
        .or_else(|| smi_fallback.and_then(|s| s.compute_capability.clone()))
        .or_else(|| generation.and_then(|g| g.compute_capability_hint().map(str::to_string)));
    let nvidia_series = active_gpu
        .and_then(|gpu| gpu.nvidia_series())
        .or_else(|| generation.and_then(|g| g.series()));
    let rtx40 = generation == Some(NvidiaGeneration::AdaRtx40) || active_gpu.map(|g| g.is_rtx40).unwrap_or(false);
    let rtx30 = generation == Some(NvidiaGeneration::AmpereRtx30)
        || active_gpu.map(|g| g.is_rtx30).unwrap_or(false)
        || nvidia_series == Some(30);
    let driver_version = smi_fallback
        .and_then(|s| s.driver_version.clone())
        .or_else(|| report.cuda.driver_version.clone());
    let active_vram_bytes = active_gpu
        .map(|g| g.vram_bytes)
        .filter(|&bytes| bytes > 0)
        .or_else(|| {
            smi_match
                .and_then(|s| s.memory_mib)
                .map(|mib| mib * 1024 * 1024)
        })
        .unwrap_or(0);

    HardwareAssessment {
        cpu_brand: report.cpu.brand.clone(),
        physical_cores: report.cpu.physical_cores,
        logical_cores: report.cpu.logical_cores,
        cpu_usage_percent: report.cpu.usage_percent,
        ram_total_gb: report.memory.total_gb(),
        ram_available_gb: report.memory.available_gb(),
        ram_utilization_percent: report.memory.utilization_percent,
        active_gpu_name: active_gpu.map(|g| g.name.clone()),
        active_gpu_backend: active_gpu.map(|g| g.backend.clone()),
        active_gpu_device_type: active_gpu.map(|g| g.device_type.clone()),
        active_gpu_vram_gb: active_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        active_gpu_fp64: active_gpu.map(|g| g.supports_f64).unwrap_or(false),
        gpu_runtime_ready: active_gpu.is_some(),
        rtx30,
        rtx40,
        nvidia_generation: generation,
        nvidia_series,
        compute_capability,
        driver_version,
        cuda_runtime_present: report.cuda.runtime_present,
        cuda_initialized: report.cuda.initialized,
        cuda_device_count: if report.cuda.device_count > 0 {
            report.cuda.device_count
        } else {
            smi_gpus.len()
        },
        detected_nvidia_names,
    }
}

fn gpu_speedup_factor(assessment: &HardwareAssessment, requires_fp64: bool) -> f64 {
    if !assessment.gpu_runtime_ready {
        return 1.0;
    }
    match (assessment.nvidia_generation, requires_fp64) {
        (Some(NvidiaGeneration::AdaRtx40), false) => 10.0,
        (Some(NvidiaGeneration::AdaRtx40), true) => 2.5,
        (Some(NvidiaGeneration::AmpereRtx30), false) => 7.0,
        (Some(NvidiaGeneration::AmpereRtx30), true) => 1.8,
        (_, false) => 3.0,
        (_, true) => 1.2,
    }
}

fn gpu_series_note(assessment: &HardwareAssessment) -> String {
    match assessment.nvidia_generation {
        Some(NvidiaGeneration::AdaRtx40) => {
            "NVIDIA RTX 40 (Ada) поддерживается: f32-ядра используют GPU, FP64-ядра wgpu доступны при shader-f64".to_string()
        }
        Some(NvidiaGeneration::AmpereRtx30) => {
            "NVIDIA RTX 30 (Ampere) поддерживается: f32-ядра используют GPU, FP64-ядра wgpu доступны при shader-f64".to_string()
        }
        Some(NvidiaGeneration::Other) => "Обнаружена NVIDIA вне серий 30/40: доступность ядер проверяется по shader-f64".to_string(),
        None => "NVIDIA 30/40 не обнаружена".to_string(),
    }
}

fn make_recommendation(
    kind: CalculationKind,
    backend: RecommendedBackend,
    use_gpu: bool,
    requires_fp64: bool,
    estimated_vram_mb: u64,
    estimated_speedup_factor: Option<f64>,
    reason: String,
    fallback: String,
) -> CalculationRecommendation {
    CalculationRecommendation {
        calculation: kind,
        title: kind.title().to_string(),
        backend,
        use_gpu,
        requires_fp64,
        estimated_vram_mb,
        estimated_speedup_factor,
        reason,
        fallback,
    }
}

fn build_recommendations(
    assessment: &HardwareAssessment,
    warnings: &mut Vec<String>,
) -> Vec<CalculationRecommendation> {
    let gpu_ready = assessment.gpu_runtime_ready;
    let vram_ok_f32 = gpu_ready && assessment.active_gpu_vram_gb >= 0.4;
    let fp64_capable = gpu_ready && assessment.active_gpu_fp64 && assessment.active_gpu_vram_gb >= 0.75;
    let gpu_name = assessment
        .active_gpu_name
        .as_deref()
        .unwrap_or("GPU");
    let series_note = gpu_series_note(assessment);
    let gpu_label = assessment.gpu_label();

    if gpu_ready && !assessment.active_gpu_fp64 {
        warnings.push(format!(
            "{gpu_name}: shader-f64 недоступен — FEM/Quantum-Poisson пойдут на CPU; f32-задачи (решётка/дефекты) останутся на GPU."
        ));
    }
    if !gpu_ready && !assessment.detected_nvidia_names.is_empty() {
        warnings.push(format!(
            "NVIDIA GPU ({}) обнаружена, но wgpu-адаптер не активен: проверьте драйвер/DirectX 12/Vulkan; расчёты пойдут на CPU.",
            assessment.detected_nvidia_names.join(", ")
        ));
    }
    if !gpu_ready && assessment.detected_nvidia_names.is_empty() {
        warnings.push("Дискретная GPU не обнаружена: все расчёты выполняются на CPU.".to_string());
    }
    if assessment.ram_total_gb < 8.0 {
        warnings.push(format!(
            "Мало ОЗУ ({:.1} ГБ): уменьшите сетки FEM/Quantum и размеры датасетов нейросетей.",
            assessment.ram_total_gb
        ));
    } else if assessment.ram_utilization_percent >= 90.0 {
        warnings.push(format!(
            "ОЗУ занято на {:.1}%: закройте лишние приложения перед крупными расчётами.",
            assessment.ram_utilization_percent
        ));
    }
    if gpu_ready && assessment.active_gpu_vram_gb < 4.0 {
        warnings.push(format!(
            "{gpu_name}: VRAM {:.1} ГБ — для крупных 3D-сеток может потребоваться CPU-фолбэк.",
            assessment.active_gpu_vram_gb
        ));
    }

    let mut recs = Vec::with_capacity(CalculationKind::ALL.len());

    for (kind, vram_mb, cpu_reason) in [
        (
            CalculationKind::FemThermal,
            512u64,
            "Тепловой FEM (CG по разреженной матрице) требует FP64; на CPU используется Rust CG",
        ),
        (
            CalculationKind::FemElectrostatics,
            512u64,
            "Электростатический FEM (CG) требует FP64; на CPU используется Rust CG",
        ),
        (
            CalculationKind::QuantumPoisson,
            256u64,
            "Quantum-Poisson (самосогласованный Newton-CG) требует FP64; на CPU используется Rust Newton-CG",
        ),
    ] {
        if fp64_capable {
            recs.push(make_recommendation(
                kind,
                RecommendedBackend::GpuWgpuFp64,
                true,
                true,
                vram_mb,
                Some(gpu_speedup_factor(assessment, true)),
                format!(
                    "{gpu_label}: адаптер {} поддерживает shader-f64 и имеет {:.1} ГБ VRAM — используйте GPU wgpu FP64. {}",
                    assessment.active_gpu_backend.as_deref().unwrap_or("wgpu"),
                    assessment.active_gpu_vram_gb,
                    series_note
                ),
                "CPU Rust (CG/Newton) при OOM или недоступности GPU (NFR-REL-03)".to_string(),
            ));
        } else {
            let why = if gpu_ready {
                format!(
                    "{gpu_label}: GPU активна, но shader-f64 недоступен или VRAM < 0.75 ГБ — FP64-расчёт на CPU. {}",
                    series_note
                )
            } else {
                format!("{cpu_reason}. {}", series_note)
            };
            recs.push(make_recommendation(
                kind,
                RecommendedBackend::CpuFallback,
                false,
                true,
                vram_mb,
                None,
                why,
                "GPU wgpu FP64 после появления адаптера с shader-f64".to_string(),
            ));
        }
    }

    for (kind, vram_mb) in [
        (CalculationKind::LatticeField, 64u64),
        (CalculationKind::DefectMap, 32u64),
    ] {
        if vram_ok_f32 {
            recs.push(make_recommendation(
                kind,
                RecommendedBackend::GpuWgpuFp32,
                true,
                false,
                vram_mb,
                Some(gpu_speedup_factor(assessment, false)),
                format!(
                    "{gpu_label}: GPU wgpu f32-ядро, {:.1} ГБ VRAM достаточно для сетки/карты дефектов. {}",
                    assessment.active_gpu_vram_gb, series_note
                ),
                "CPU Rust f32 при недоступности GPU".to_string(),
            ));
        } else {
            recs.push(make_recommendation(
                kind,
                RecommendedBackend::CpuFallback,
                false,
                false,
                vram_mb,
                None,
                format!("GPU wgpu f32 недоступна или VRAM < 0.4 ГБ — расчёт на CPU. {}", series_note),
                "GPU wgpu f32 при появлении адаптера".to_string(),
            ));
        }
    }

    for (kind, reason) in [
        (
            CalculationKind::ReducedPde,
            "Reduced-order PDE (Newton + прогонка Томаса) в текущей реализации — CPU Rust; GPU для этой задачи не подключён. Для GPU-ускорения используйте FEM/Quantum/решётку.",
        ),
        (
            CalculationKind::MemoryOde,
            "State-ODE мемристора/мемтранзистора — последовательное интегрирование на CPU Rust; GPU не задействуется.",
        ),
        (
            CalculationKind::NeuralUnet,
            "Нативный Rust U-Net (CPU, без Python/PyTorch) — обучение и инференс на CPU; GPU-бэкенд для этой реализации не подключён.",
        ),
        (
            CalculationKind::NeuralGnn,
            "Нативный Rust GNN/PINN (CPU) — кодирование графа, forward и PINN-лоссы на CPU; GPU-бэкенд не подключён.",
        ),
    ] {
        recs.push(make_recommendation(
            kind,
            RecommendedBackend::CpuRust,
            false,
            false,
            0,
            None,
            reason.to_string(),
            "Запуск на CPU (единственный реализованный путь)".to_string(),
        ));
    }

    recs.sort_by_key(|r| {
        CalculationKind::ALL
            .iter()
            .position(|k| *k == r.calculation)
            .unwrap_or(usize::MAX)
    });
    recs
}

/// Строит управляющий отчёт и рекомендации по результатам сканирования ПК.
pub fn build_compute_control(report: &SystemScanReport) -> ComputeControlReport {
    let assessment = assess_hardware(report);
    let mut warnings = Vec::new();
    let recommendations = build_recommendations(&assessment, &mut warnings);
    let profile = if assessment.gpu_runtime_ready
        && assessment.active_gpu_fp64
        && assessment.active_gpu_vram_gb >= 0.75
    {
        "gpu_first_fp64_f32"
    } else if assessment.gpu_runtime_ready && assessment.active_gpu_vram_gb >= 0.4 {
        "gpu_fp32_cpu_fp64"
    } else {
        "cpu_only"
    }
    .to_string();
    ComputeControlReport {
        assessment,
        profile,
        recommendations,
        warnings,
    }
}

/// Удобный вход: сканирует систему и сразу возвращает управляющие рекомендации.
pub fn control_for_system() -> ComputeControlReport {
    build_compute_control(&crate::system_scan::scan_system())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuAdapterInfo;
    use crate::system_scan::{CpuInfo, CudaStatus, GpuScanEntry, MemoryInfo, SystemScanReport};

    fn base_report() -> SystemScanReport {
        SystemScanReport {
            timestamp_unix_s: 0,
            hostname: "test-host".to_string(),
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            cpu: CpuInfo {
                brand: "AMD Ryzen 9 7950X".to_string(),
                vendor: "AuthenticAMD".to_string(),
                architecture: "x86_64".to_string(),
                physical_cores: 16,
                logical_cores: 32,
                base_frequency_mhz: Some(4500),
                usage_percent: Some(12.0),
            },
            memory: MemoryInfo {
                total_bytes: 64 * 1024 * 1024 * 1024,
                available_bytes: 48 * 1024 * 1024 * 1024,
                used_bytes: 16 * 1024 * 1024 * 1024,
                utilization_percent: 25.0,
                pagefile_total_bytes: 16 * 1024 * 1024 * 1024,
                pagefile_available_bytes: 12 * 1024 * 1024 * 1024,
            },
            gpus: Vec::new(),
            cuda: CudaStatus::default(),
            warnings: Vec::new(),
        }
    }

    fn gpu_entry(name: &str, vram_gb: u64, fp64: bool, rtx30: bool, rtx40: bool) -> GpuScanEntry {
        GpuScanEntry {
            info: GpuAdapterInfo {
                name: name.to_string(),
                backend: "Dx12".to_string(),
                device_type: "DiscreteGpu".to_string(),
                vendor: 0x10de,
                device: 0x2684,
                vram_bytes: vram_gb * 1024 * 1024 * 1024,
                supports_f64: fp64,
                is_rtx40: rtx40,
                is_rtx30: rtx30,
            },
            active: true,
            cuda_capable: true,
        }
    }

    #[test]
    fn classifies_rtx30_and_rtx40_by_name_and_compute_cap() {
        assert_eq!(
            classify_nvidia_generation("NVIDIA GeForce RTX 4070 Ti SUPER", Some("8.9")),
            Some(NvidiaGeneration::AdaRtx40)
        );
        assert_eq!(
            classify_nvidia_generation("NVIDIA GeForce RTX 3060", Some("8.6")),
            Some(NvidiaGeneration::AmpereRtx30)
        );
        assert_eq!(
            classify_nvidia_generation("NVIDIA GeForce RTX 3070 Ti", None),
            Some(NvidiaGeneration::AmpereRtx30)
        );
        assert_eq!(
            classify_nvidia_generation("NVIDIA GeForce RTX 4090", None),
            Some(NvidiaGeneration::AdaRtx40)
        );
        assert_eq!(
            classify_nvidia_generation("Intel UHD Graphics 770", None),
            None
        );
    }

    #[test]
    fn rtx40_with_fp64_gets_gpu_first_profile() {
        let mut report = base_report();
        report.gpus.push(gpu_entry(
            "NVIDIA GeForce RTX 4070 Ti SUPER",
            16,
            true,
            false,
            true,
        ));
        report.cuda.runtime_present = true;
        report.cuda.initialized = true;
        report.cuda.device_count = 1;
        report.cuda.nvidia_smi_gpus = vec![
            "NVIDIA GeForce RTX 4070 Ti SUPER, 16376 MiB, 550.54, 8.9".to_string(),
        ];
        let control = build_compute_control(&report);
        assert_eq!(control.profile, "gpu_first_fp64_f32");
        assert_eq!(control.assessment.nvidia_generation, Some(NvidiaGeneration::AdaRtx40));
        assert_eq!(control.assessment.nvidia_series, Some(40));
        assert_eq!(control.assessment.compute_capability.as_deref(), Some("8.9"));
        assert!(control.assessment.rtx40);
        assert!(!control.assessment.rtx30);
        for kind in [
            CalculationKind::FemThermal,
            CalculationKind::FemElectrostatics,
            CalculationKind::QuantumPoisson,
            CalculationKind::LatticeField,
            CalculationKind::DefectMap,
        ] {
            assert!(control.should_use_gpu(kind), "{kind:?} should use GPU");
        }
        for kind in [
            CalculationKind::ReducedPde,
            CalculationKind::MemoryOde,
            CalculationKind::NeuralUnet,
            CalculationKind::NeuralGnn,
        ] {
            assert!(!control.should_use_gpu(kind), "{kind:?} should use CPU");
        }
        let json = control.to_json_string();
        assert!(json.contains("gpu_wgpu_fp64"));
        assert!(json.contains("rtx40_ada"));
    }

    #[test]
    fn rtx30_without_fp64_uses_gpu_for_f32_and_cpu_for_fp64() {
        let mut report = base_report();
        report.gpus.push(gpu_entry(
            "NVIDIA GeForce RTX 3060",
            12,
            false,
            true,
            false,
        ));
        report.cuda.runtime_present = true;
        report.cuda.initialized = true;
        report.cuda.device_count = 1;
        report.cuda.nvidia_smi_gpus = vec![
            "NVIDIA GeForce RTX 3060, 12288 MiB, 560.94, 8.6".to_string(),
        ];
        let control = build_compute_control(&report);
        assert_eq!(control.profile, "gpu_fp32_cpu_fp64");
        assert_eq!(
            control.assessment.nvidia_generation,
            Some(NvidiaGeneration::AmpereRtx30)
        );
        assert_eq!(control.assessment.nvidia_series, Some(30));
        assert!(control.assessment.rtx30);
        assert!(!control.assessment.rtx40);
        assert_eq!(
            control.recommended_backend(CalculationKind::FemThermal),
            Some(RecommendedBackend::CpuFallback)
        );
        assert_eq!(
            control.recommended_backend(CalculationKind::QuantumPoisson),
            Some(RecommendedBackend::CpuFallback)
        );
        assert_eq!(
            control.recommended_backend(CalculationKind::LatticeField),
            Some(RecommendedBackend::GpuWgpuFp32)
        );
        assert_eq!(
            control.recommended_backend(CalculationKind::DefectMap),
            Some(RecommendedBackend::GpuWgpuFp32)
        );
        assert!(control
            .warnings
            .iter()
            .any(|w| w.contains("shader-f64")));
    }

    #[test]
    fn cpu_only_recommends_cpu_for_all_calculations() {
        let report = base_report();
        let control = build_compute_control(&report);
        assert_eq!(control.profile, "cpu_only");
        assert!(control.gpu_calculations().is_empty());
        assert_eq!(
            control.cpu_calculations().len(),
            CalculationKind::ALL.len()
        );
        assert!(control
            .warnings
            .iter()
            .any(|w| w.contains("Дискретная GPU не обнаружена")));
        assert!(control.summary().contains("CPU-only"));
    }
}
