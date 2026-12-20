//! Полное сканирование компьютера: процессор, память, GPU и доступность CUDA.
//!
//! Модуль не тянет внешних системных крейтов: на Windows используются прямые
//! вызовы WinAPI (kernel32/advapi32) и динамическая загрузка `nvcuda.dll`,
//! на Unix — `/proc` и `nvidia-smi`. GPU перечисляются через wgpu-адаптеры.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::gpu::{GpuAdapterInfo, GpuRuntime};

#[derive(Debug, Clone)]
pub struct CpuInfo {
    pub brand: String,
    pub vendor: String,
    pub architecture: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub base_frequency_mhz: Option<u32>,
    pub usage_percent: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    pub utilization_percent: f64,
    pub pagefile_total_bytes: u64,
    pub pagefile_available_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct GpuScanEntry {
    pub info: GpuAdapterInfo,
    pub active: bool,
    pub cuda_capable: bool,
}

#[derive(Debug, Clone, Default)]
pub struct CudaStatus {
    pub runtime_present: bool,
    pub initialized: bool,
    pub device_count: usize,
    pub driver_version: Option<String>,
    pub devices: Vec<String>,
    pub nvidia_smi_available: bool,
    pub nvidia_smi_gpus: Vec<String>,
    pub toolkit_path: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SystemScanReport {
    pub timestamp_unix_s: u64,
    pub hostname: String,
    pub os: String,
    pub arch: String,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub gpus: Vec<GpuScanEntry>,
    pub cuda: CudaStatus,
    pub warnings: Vec<String>,
}

impl CpuInfo {
    pub fn to_json(&self) -> Value {
        json!({
            "brand": self.brand,
            "vendor": self.vendor,
            "architecture": self.architecture,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "base_frequency_mhz": self.base_frequency_mhz,
            "usage_percent": self.usage_percent,
        })
    }
}

impl MemoryInfo {
    pub fn total_gb(&self) -> f64 {
        self.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn available_gb(&self) -> f64 {
        self.available_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn used_gb(&self) -> f64 {
        self.used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "total_bytes": self.total_bytes,
            "available_bytes": self.available_bytes,
            "used_bytes": self.used_bytes,
            "total_gb": self.total_gb(),
            "used_gb": self.used_gb(),
            "available_gb": self.available_gb(),
            "utilization_percent": self.utilization_percent,
            "pagefile_total_bytes": self.pagefile_total_bytes,
            "pagefile_available_bytes": self.pagefile_available_bytes,
        })
    }
}

impl GpuScanEntry {
    pub fn to_json(&self) -> Value {
        let mut value = self.info.to_json();
        if let Value::Object(map) = &mut value {
            map.insert("active".to_string(), json!(self.active));
            map.insert("cuda_capable".to_string(), json!(self.cuda_capable));
        }
        value
    }
}

impl CudaStatus {
    pub fn to_json(&self) -> Value {
        json!({
            "runtime_present": self.runtime_present,
            "initialized": self.initialized,
            "device_count": self.device_count,
            "driver_version": self.driver_version,
            "devices": self.devices,
            "nvidia_smi_available": self.nvidia_smi_available,
            "nvidia_smi_gpus": self.nvidia_smi_gpus,
            "toolkit_path": self.toolkit_path,
            "error": self.error,
        })
    }
}

impl SystemScanReport {
    pub fn to_json(&self) -> Value {
        json!({
            "timestamp_unix_s": self.timestamp_unix_s,
            "hostname": self.hostname,
            "os": self.os,
            "arch": self.arch,
            "cpu": self.cpu.to_json(),
            "memory": self.memory.to_json(),
            "gpus": self.gpus.iter().map(GpuScanEntry::to_json).collect::<Vec<_>>(),
            "cuda": self.cuda.to_json(),
            "warnings": self.warnings,
        })
    }

    pub fn to_json_string(&self) -> String {
        serde_json::to_string_pretty(&self.to_json()).unwrap_or_else(|_| "{}".to_string())
    }

    /// Краткий текстовый отчёт для консоли/логов.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Хост: {} ({}-{})\n",
            self.hostname, self.os, self.arch
        ));
        out.push_str(&format!(
            "CPU: {} [{}] — {} физ. / {} лог. ядер, {} МГц, загрузка {}\n",
            self.cpu.brand,
            self.cpu.architecture,
            self.cpu.physical_cores,
            self.cpu.logical_cores,
            self.cpu
                .base_frequency_mhz
                .map(|v| v.to_string())
                .unwrap_or_else(|| "н/д".to_string()),
            self.cpu
                .usage_percent
                .map(|v| format!("{:.1}%", v))
                .unwrap_or_else(|| "н/д".to_string())
        ));
        out.push_str(&format!(
            "Память: {:.2} ГБ всего, {:.2} ГБ занято, {:.2} ГБ свободно ({:.1}%)\n",
            self.memory.total_gb(),
            self.memory.used_gb(),
            self.memory.available_gb(),
            self.memory.utilization_percent
        ));
        if self.gpus.is_empty() {
            out.push_str("GPU: адаптеры wgpu не найдены\n");
        } else {
            for gpu in &self.gpus {
                out.push_str(&format!(
                    "GPU: {}{}{}{}\n",
                    gpu.info.summary(),
                    if gpu.active { " [активна]" } else { "" },
                    if gpu.info.is_rtx40 {
                        " [RTX 40]"
                    } else if gpu.info.is_rtx30 {
                        " [RTX 30]"
                    } else {
                        ""
                    },
                    if gpu.cuda_capable { " [CUDA]" } else { "" }
                ));
            }
        }
        out.push_str(&format!(
            "CUDA: runtime={}, инициализация={}, устройств={}, драйвер={}, nvidia-smi={}{}\n",
            if self.cuda.runtime_present {
                "да"
            } else {
                "нет"
            },
            if self.cuda.initialized {
                "да"
            } else {
                "нет"
            },
            self.cuda.device_count,
            self.cuda.driver_version.as_deref().unwrap_or("н/д"),
            if self.cuda.nvidia_smi_available {
                "да"
            } else {
                "нет"
            },
            self.cuda
                .error
                .as_ref()
                .map(|e| format!(", ошибка: {}", e))
                .unwrap_or_default()
        ));
        for warning in &self.warnings {
            out.push_str(&format!("Предупреждение: {}\n", warning));
        }
        out
    }
}

/// Выполняет полное сканирование компьютера.
pub fn scan_system() -> SystemScanReport {
    let mut warnings = Vec::new();
    let (cpu, mem_warnings) = scan_cpu_and_memory();
    warnings.extend(mem_warnings);
    let gpus = scan_gpus();
    if gpus.is_empty() {
        warnings.push("wgpu не обнаружил ни одного графического адаптера".to_string());
    }
    let cuda = scan_cuda();
    if cuda.runtime_present && !cuda.initialized {
        warnings.push("Библиотека nvcuda.dll найдена, но cuInit не выполнился".to_string());
    }
    let timestamp_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "unknown".to_string());
    SystemScanReport {
        timestamp_unix_s,
        hostname,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu,
        memory: scan_memory(),
        gpus,
        cuda,
        warnings,
    }
}

fn scan_gpus() -> Vec<GpuScanEntry> {
    let active = GpuRuntime::global().map(|g| g.info().clone());
    GpuAdapterInfo::scan_adapters()
        .into_iter()
        .map(|info| {
            let is_active = active
                .as_ref()
                .map(|a| {
                    a.name == info.name && a.backend == info.backend && a.device == info.device
                })
                .unwrap_or(false);
            let lower = info.name.to_ascii_lowercase();
            GpuScanEntry {
                cuda_capable: lower.contains("nvidia")
                    || lower.contains("geforce")
                    || lower.contains("quadro")
                    || lower.contains("tesla"),
                info,
                active: is_active,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Windows-реализация сканирования CPU/памяти/CUDA
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod platform {
    use super::{CpuInfo, CudaStatus, MemoryInfo};
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::time::Duration;

    fn wide(s: &str) -> Vec<u16> {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetLogicalProcessorInformation(buffer: *mut c_void, return_length: *mut u32) -> i32;
        fn GetActiveProcessorCount(group_number: u16) -> u32;
        fn GetSystemTimes(
            idle_time: *mut FileTime,
            kernel_time: *mut FileTime,
            user_time: *mut FileTime,
        ) -> i32;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    fn file_time_u64(ft: FileTime) -> u64 {
        ((ft.high as u64) << 32) | ft.low as u64
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            hkey: *mut c_void,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: *mut c_void,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(hkey: *mut c_void) -> i32;
    }

    const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;
    const KEY_READ: u32 = 0x2001_9;
    const REG_SZ: u32 = 1;
    const REG_DWORD: u32 = 4;

    fn registry_string(subkey: &str, value: &str) -> Option<String> {
        let subkey_w = wide(subkey);
        let value_w = wide(value);
        let mut hkey: *mut c_void = std::ptr::null_mut();
        unsafe {
            let rc = RegOpenKeyExW(
                HKEY_LOCAL_MACHINE as *mut c_void,
                subkey_w.as_ptr(),
                0,
                KEY_READ,
                &mut hkey,
            );
            if rc != 0 {
                return None;
            }
            let mut ty = 0u32;
            let mut size = 0u32;
            let rc = RegQueryValueExW(
                hkey,
                value_w.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                std::ptr::null_mut(),
                &mut size,
            );
            if rc != 0 || size == 0 || !(ty == REG_SZ || ty == REG_DWORD) {
                RegCloseKey(hkey);
                return None;
            }
            let mut buf = vec![0u8; size as usize];
            let mut ty2 = 0u32;
            let rc = RegQueryValueExW(
                hkey,
                value_w.as_ptr(),
                std::ptr::null_mut(),
                &mut ty2,
                buf.as_mut_ptr(),
                &mut size,
            );
            RegCloseKey(hkey);
            if rc != 0 {
                return None;
            }
            let size = size as usize;
            if ty2 == REG_DWORD {
                if size >= 4 {
                    let value = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]);
                    return Some(value.to_string());
                }
                return None;
            }
            let words = (size / 2).min(buf.len() / 2);
            let mut u16s = Vec::with_capacity(words);
            for i in 0..words {
                let w = u16::from_ne_bytes([buf[i * 2], buf[i * 2 + 1]]);
                if w == 0 {
                    break;
                }
                u16s.push(w);
            }
            Some(String::from_utf16_lossy(&u16s))
        }
    }

    fn registry_dword(subkey: &str, value: &str) -> Option<u32> {
        let subkey_w = wide(subkey);
        let value_w = wide(value);
        let mut hkey: *mut c_void = std::ptr::null_mut();
        unsafe {
            let rc = RegOpenKeyExW(
                HKEY_LOCAL_MACHINE as *mut c_void,
                subkey_w.as_ptr(),
                0,
                KEY_READ,
                &mut hkey,
            );
            if rc != 0 {
                return None;
            }
            let mut value_u32 = 0u32;
            let mut size = 4u32;
            let mut ty = 0u32;
            let rc = RegQueryValueExW(
                hkey,
                value_w.as_ptr(),
                std::ptr::null_mut(),
                &mut ty,
                &mut value_u32 as *mut u32 as *mut u8,
                &mut size,
            );
            RegCloseKey(hkey);
            if rc == 0 && ty == REG_DWORD {
                Some(value_u32)
            } else {
                None
            }
        }
    }

    pub(super) fn cpu_info() -> CpuInfo {
        let brand = registry_string(
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            "ProcessorNameString",
        )
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown x86_64 CPU".to_string());
        let vendor = registry_string(
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            "VendorIdentifier",
        )
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown".to_string());
        let base_frequency_mhz =
            registry_dword(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "~MHz");
        let logical_cores = unsafe {
            let count = GetActiveProcessorCount(0xFFFF);
            if count > 0 {
                count as usize
            } else {
                0
            }
        };
        let logical_cores = if logical_cores > 0 {
            logical_cores
        } else {
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
        };
        let physical_cores = unsafe { physical_core_count() }.unwrap_or(logical_cores);
        let usage_percent = unsafe { sample_cpu_usage() };
        CpuInfo {
            brand,
            vendor,
            architecture: std::env::consts::ARCH.to_string(),
            physical_cores,
            logical_cores,
            base_frequency_mhz,
            usage_percent,
        }
    }

    unsafe fn physical_core_count() -> Option<usize> {
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION: usize + u32 + pad + union(16) = 32 байта на x64.
        const ENTRY_SIZE: usize = 32;
        let mut len: u32 = 0;
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len);
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u64; (len as usize + 7) / 8];
        if GetLogicalProcessorInformation(buf.as_mut_ptr() as *mut c_void, &mut len) == 0 {
            return None;
        }
        let count = (len as usize) / ENTRY_SIZE;
        let mut cores = 0usize;
        for i in 0..count {
            let base = i * ENTRY_SIZE;
            let rel_ptr = &buf[0] as *const u64 as *const u8;
            let relationship = std::ptr::read_unaligned(rel_ptr.add(base + 8) as *const u32);
            if relationship == 0 {
                cores += 1;
            }
        }
        if cores > 0 {
            Some(cores)
        } else {
            None
        }
    }

    unsafe fn sample_cpu_usage() -> Option<f64> {
        fn totals() -> Option<(u64, u64, u64)> {
            let mut idle = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
            if ok == 0 {
                return None;
            }
            Some((
                file_time_u64(idle),
                file_time_u64(kernel),
                file_time_u64(user),
            ))
        }
        let (i0, k0, u0) = totals()?;
        std::thread::sleep(Duration::from_millis(120));
        let (i1, k1, u1) = totals()?;
        let idle = i1.saturating_sub(i0);
        let kernel = k1.saturating_sub(k0);
        let user = u1.saturating_sub(u0);
        let total = kernel + user;
        if total == 0 {
            return None;
        }
        let busy = total.saturating_sub(idle) as f64;
        Some((busy / total as f64 * 100.0).clamp(0.0, 100.0))
    }

    pub(super) fn memory_info() -> MemoryInfo {
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok == 0 {
            return MemoryInfo {
                total_bytes: 0,
                available_bytes: 0,
                used_bytes: 0,
                utilization_percent: 0.0,
                pagefile_total_bytes: 0,
                pagefile_available_bytes: 0,
            };
        }
        let total = status.ull_total_phys;
        let avail = status.ull_avail_phys;
        let used = total.saturating_sub(avail);
        let util = if total > 0 {
            used as f64 / total as f64 * 100.0
        } else {
            0.0
        };
        MemoryInfo {
            total_bytes: total,
            available_bytes: avail,
            used_bytes: used,
            utilization_percent: util,
            pagefile_total_bytes: status.ull_total_page_file,
            pagefile_available_bytes: status.ull_avail_page_file,
        }
    }

    pub(super) fn cuda_status() -> CudaStatus {
        let mut status = CudaStatus::default();
        status.toolkit_path = std::env::var("CUDA_PATH").ok().filter(|s| !s.is_empty());
        let nvidia_smi = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader",
            ])
            .output();
        if let Ok(output) = nvidia_smi {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                let lines: Vec<String> = text
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                if !lines.is_empty() {
                    status.nvidia_smi_available = true;
                    status.nvidia_smi_gpus = lines;
                }
            }
        }

        let dll = std::env::var("WINDIR")
            .map(|w| format!("{}\\System32\\nvcuda.dll", w))
            .unwrap_or_else(|_| "nvcuda.dll".to_string());
        let dll_w = wide(&dll);
        unsafe {
            let handle = LoadLibraryW(dll_w.as_ptr());
            if handle.is_null() {
                // Попробуем имя без пути (поиск в PATH/System32).
                let fallback = LoadLibraryW(wide("nvcuda.dll").as_ptr());
                if fallback.is_null() {
                    status.error = Some("nvcuda.dll не найдена".to_string());
                    return status;
                }
                return init_cuda_library(fallback, status, &dll);
            }
            init_cuda_library(handle, status, &dll)
        }
    }

    unsafe fn init_cuda_library(
        handle: *mut c_void,
        mut status: CudaStatus,
        dll: &str,
    ) -> CudaStatus {
        status.runtime_present = true;
        let cu_init: Option<extern "system" fn(u32) -> i32> =
            std::mem::transmute(GetProcAddress(handle, b"cuInit\0".as_ptr()));
        let cu_device_get_count: Option<extern "system" fn(*mut i32) -> i32> =
            std::mem::transmute(GetProcAddress(handle, b"cuDeviceGetCount\0".as_ptr()));
        let cu_driver_get_version: Option<extern "system" fn(*mut i32) -> i32> =
            std::mem::transmute(GetProcAddress(handle, b"cuDriverGetVersion\0".as_ptr()));
        let cu_device_get_name: Option<extern "system" fn(*mut u8, i32, i32) -> i32> =
            std::mem::transmute(GetProcAddress(handle, b"cuDeviceGetName\0".as_ptr()));
        if cu_init.is_none() || cu_device_get_count.is_none() {
            status.error = Some(format!(
                "{}: отсутствуют символы cuInit/cuDeviceGetCount",
                dll
            ));
            FreeLibrary(handle);
            return status;
        }
        let rc = cu_init.unwrap()(0);
        if rc != 0 {
            status.error = Some(format!("cuInit вернул код {}", rc));
        } else {
            status.initialized = true;
            if let Some(get_version) = cu_driver_get_version {
                let mut version = 0i32;
                if get_version(&mut version) == 0 && version > 0 {
                    status.driver_version =
                        Some(format!("{}.{}", version / 1000, (version % 1000) / 10));
                }
            }
            let mut count = 0i32;
            if cu_device_get_count.unwrap()(&mut count) == 0 && count >= 0 {
                status.device_count = count as usize;
                if let Some(get_name) = cu_device_get_name {
                    for dev in 0..count {
                        let mut buf = [0u8; 256];
                        if get_name(buf.as_mut_ptr(), buf.len() as i32, dev) == 0 {
                            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                            status
                                .devices
                                .push(String::from_utf8_lossy(&buf[..end]).trim().to_string());
                        }
                    }
                }
            } else {
                status.error = Some("cuDeviceGetCount завершился ошибкой".to_string());
            }
        }
        FreeLibrary(handle);
        status
    }
}

#[cfg(not(windows))]
mod platform {
    use super::{CpuInfo, CudaStatus, MemoryInfo};

    fn read_to_string(path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }

    pub(super) fn cpu_info() -> CpuInfo {
        let cpuinfo = read_to_string("/proc/cpuinfo").unwrap_or_default();
        let mut brand = None;
        let mut vendor = None;
        let mut freq = None;
        for line in cpuinfo.lines() {
            let mut parts = line.splitn(2, ':');
            let key = parts.next().unwrap_or("").trim();
            let value = parts.next().unwrap_or("").trim();
            if key == "model name" && brand.is_none() {
                brand = Some(value.to_string());
            } else if key == "vendor_id" && vendor.is_none() {
                vendor = Some(value.to_string());
            } else if key == "cpu MHz" && freq.is_none() {
                freq = value.parse::<f64>().ok().map(|v| v.round() as u32);
            }
        }
        let logical_cores = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let physical_cores = cpuinfo
            .lines()
            .filter(|l| l.starts_with("core id"))
            .count()
            .max(1);
        let usage_percent = read_cpu_usage();
        CpuInfo {
            brand: brand.unwrap_or_else(|| "Unknown CPU".to_string()),
            vendor: vendor.unwrap_or_else(|| "Unknown".to_string()),
            architecture: std::env::consts::ARCH.to_string(),
            physical_cores: physical_cores.min(logical_cores).max(1),
            logical_cores,
            base_frequency_mhz: freq,
            usage_percent,
        }
    }

    fn read_cpu_usage() -> Option<f64> {
        fn sample() -> Option<(u64, u64)> {
            let stat = std::fs::read_to_string("/proc/stat").ok()?;
            let line = stat.lines().next()?;
            let values: Vec<u64> = line
                .split_whitespace()
                .skip(1)
                .filter_map(|v| v.parse().ok())
                .collect();
            if values.len() < 4 {
                return None;
            }
            let idle = values[3] + values.get(4).copied().unwrap_or(0);
            let total: u64 = values.iter().sum();
            Some((idle, total))
        }
        let (i0, t0) = sample()?;
        std::thread::sleep(std::time::Duration::from_millis(120));
        let (i1, t1) = sample()?;
        let dt = t1.saturating_sub(t0);
        if dt == 0 {
            return None;
        }
        let di = i1.saturating_sub(i0);
        Some(((dt.saturating_sub(di)) as f64 / dt as f64 * 100.0).clamp(0.0, 100.0))
    }

    pub(super) fn memory_info() -> MemoryInfo {
        let meminfo = read_to_string("/proc/meminfo").unwrap_or_default();
        let mut total = 0u64;
        let mut avail = 0u64;
        let mut swap_total = 0u64;
        let mut swap_free = 0u64;
        for line in meminfo.lines() {
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap_or("");
            let kb: u64 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            match key {
                "MemTotal:" => total = kb * 1024,
                "MemAvailable:" => avail = kb * 1024,
                "SwapTotal:" => swap_total = kb * 1024,
                "SwapFree:" => swap_free = kb * 1024,
                _ => {}
            }
        }
        let used = total.saturating_sub(avail);
        MemoryInfo {
            total_bytes: total,
            available_bytes: avail,
            used_bytes: used,
            utilization_percent: if total > 0 {
                used as f64 / total as f64 * 100.0
            } else {
                0.0
            },
            pagefile_total_bytes: swap_total,
            pagefile_available_bytes: swap_free,
        }
    }

    pub(super) fn cuda_status() -> CudaStatus {
        let mut status = CudaStatus::default();
        status.toolkit_path = std::env::var("CUDA_PATH").ok().filter(|s| !s.is_empty());
        status.runtime_present = [
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/libcuda.so.1",
            "/usr/local/cuda/lib64/libcuda.so",
        ]
        .iter()
        .any(|p| std::path::Path::new(p).exists());
        if let Ok(output) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader",
            ])
            .output()
        {
            if output.status.success() {
                let lines: Vec<String> = String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                if !lines.is_empty() {
                    status.nvidia_smi_available = true;
                    status.nvidia_smi_gpus = lines;
                    status.device_count = status.nvidia_smi_gpus.len();
                }
            }
        }
        if !status.runtime_present && !status.nvidia_smi_available {
            status.error = Some("libcuda.so.1 не найдена, nvidia-smi недоступен".to_string());
        }
        status
    }
}

use platform::{cpu_info, cuda_status, memory_info};

fn scan_cpu_and_memory() -> (CpuInfo, Vec<String>) {
    let cpu = cpu_info();
    let mut warnings = Vec::new();
    if cpu.brand.to_ascii_lowercase().contains("unknown") {
        warnings.push("Не удалось определить модель процессора".to_string());
    }
    (cpu, warnings)
}

fn scan_memory() -> MemoryInfo {
    memory_info()
}

fn scan_cuda() -> CudaStatus {
    cuda_status()
}

// Неиспользуемый импорт-заглушка для не-Windows сборок не нужен: Duration
// используется только в Windows-модуле (через его собственный импорт).
#[allow(dead_code)]
fn _keep_duration_import() -> Duration {
    Duration::from_millis(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_reports_positive_resources() {
        let report = scan_system();
        assert!(report.cpu.logical_cores >= 1);
        assert!(report.cpu.physical_cores >= 1);
        assert!(report.memory.total_bytes > 0);
        assert!(report.memory.used_bytes <= report.memory.total_bytes);
        assert!(
            report.memory.utilization_percent >= 0.0 && report.memory.utilization_percent <= 100.0
        );
        assert!(!report.hostname.is_empty());
        assert!(report.to_json().get("cpu").is_some());
        assert!(report.summary().contains("CPU:"));
    }

    #[test]
    fn scan_json_is_well_formed() {
        let report = scan_system();
        let json = report.to_json();
        assert!(json["cuda"]["runtime_present"].is_boolean());
        assert!(json["gpus"].is_array());
        let parsed: Value = serde_json::from_str(&report.to_json_string()).unwrap();
        assert_eq!(parsed["os"], std::env::consts::OS);
    }
}
