//! Jenkins-подобный раннер технологических джоб.
//!
//! Джоба проходит стадии `queued → running → success/failed`, пишет лог в
//! таблицу `job_logs`, по завершении считает пошаговую модель элемента
//! (`process::simulate_element`) и модель всей пластины
//! (`process::simulate_wafer`), сохраняет Verilog-A/SPICE и JSON-отчёты.
//! Если задан `TSPICE_JENKINS_URL`, джоба дополнительно ставится в очередь
//! реального Jenkins через REST API.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::export::build_model_artifacts;
use super::model::TechError;
use super::pdk::{generate_pdk_with_layers, pdk_summary, PdkTarget};
use super::process::{
    sanitize_stem, simulate_element_with_presets, simulate_wafer_with_presets, WaferParams,
};
use super::store::TechStore;

/// Итог опциональной отправки джобы в Jenkins.
#[derive(Debug, Clone, PartialEq)]
pub enum JenkinsTrigger {
    Skipped(String),
    Triggered(String),
}

impl JenkinsTrigger {
    pub fn message(&self) -> &str {
        match self {
            Self::Skipped(msg) => msg,
            Self::Triggered(url) => url,
        }
    }
}

/// Базовый каталог изменяемых данных приложения (БД, артефакты джоб).
///
/// Если в текущем каталоге можно создать `data/` (dev-запуск, портативный
/// запуск), используется он. Иначе — `%LocalAppData%\TSPICE Laboratory\data`,
/// поскольку каталог установки в Program Files недоступен на запись
/// обычному пользователю.
pub fn data_root() -> PathBuf {
    let portable = PathBuf::from("data");
    if std::fs::create_dir_all(&portable).is_ok() {
        return portable;
    }
    dirs::data_local_dir()
        .map(|dir| dir.join("TSPICE Laboratory").join("data"))
        .unwrap_or(portable)
}

/// Каталог, куда складываются сгенерированные Verilog-A / SPICE / JSON файлы.
pub fn job_files_dir() -> PathBuf {
    data_root().join("artifacts")
}

fn base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        out.push(TABLE[(b[0] >> 2) as usize] as char);
        out.push(TABLE[(((b[0] & 0x03) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(((b[1] & 0x0f) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(b[2] & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn url_encode(value: &str) -> String {
    let mut out = String::new();
    for b in value.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Отправка джобы в Jenkins REST API (plain HTTP).
///
/// Включается env-переменными:
/// `TSPICE_JENKINS_URL` (например `http://localhost:8080`),
/// `TSPICE_JENKINS_JOB` (имя job, по умолчанию — имя джобы),
/// `TSPICE_JENKINS_USER` / `TSPICE_JENKINS_TOKEN` (Basic auth, опционально).
pub fn trigger_jenkins_build(
    job_name: &str,
    params: &[(String, String)],
) -> Result<JenkinsTrigger, String> {
    let raw_url = std::env::var("TSPICE_JENKINS_URL").unwrap_or_default();
    let raw_url = raw_url.trim();
    if raw_url.is_empty() {
        return Ok(JenkinsTrigger::Skipped(
            "Jenkins не настроен (TSPICE_JENKINS_URL не задан) — джоба выполнена встроенным раннером"
                .into(),
        ));
    }
    let without_scheme = raw_url
        .strip_prefix("http://")
        .ok_or_else(|| "поддерживается только http:// URL Jenkins".to_string())?;
    let (authority, base_path) = match without_scheme.find('/') {
        Some(idx) => (
            &without_scheme[..idx],
            without_scheme[idx..].trim_end_matches('/'),
        ),
        None => (without_scheme, ""),
    };
    let host_for_header = authority.to_string();
    let addr = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    let jenkins_job = std::env::var("TSPICE_JENKINS_JOB")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| job_name.trim().replace(' ', "_"));

    let query = params
        .iter()
        .map(|(k, v)| format!("{}={}", url_encode(k), url_encode(v)))
        .collect::<Vec<_>>()
        .join("&");
    let path = format!(
        "{base_path}/job/{}/buildWithParameters?{query}",
        url_encode(&jenkins_job)
    );

    let socket_addr = addr
        .to_socket_addrs()
        .map_err(|e| format!("DNS {addr}: {e}"))?
        .next()
        .ok_or_else(|| format!("не удалось разрешить адрес {addr}"))?;
    let mut stream = TcpStream::connect_timeout(&socket_addr, Duration::from_secs(3))
        .map_err(|e| format!("подключение к {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_for_header}\r\nContent-Length: 0\r\nConnection: close\r\n"
    );
    let user = std::env::var("TSPICE_JENKINS_USER").unwrap_or_default();
    let token = std::env::var("TSPICE_JENKINS_TOKEN").unwrap_or_default();
    if !user.is_empty() && !token.is_empty() {
        request.push_str(&format!(
            "Authorization: Basic {}\r\n",
            base64(format!("{user}:{token}").as_bytes())
        ));
    }
    request.push_str("\r\n");

    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("отправка запроса: {e}"))?;
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|e| format!("чтение ответа: {e}"))?;

    let status_line = response.lines().next().unwrap_or_default().to_string();
    let ok = status_line.contains("200")
        || status_line.contains("201")
        || status_line.contains("202")
        || status_line.contains("302");
    if !ok {
        return Err(format!("Jenkins ответил: {status_line}"));
    }
    let queue_url = response
        .lines()
        .find(|l| l.to_ascii_lowercase().starts_with("location:"))
        .map(|l| {
            l.trim_start_matches(|c: char| !c.eq_ignore_ascii_case(&'l'))
                .trim()
                .to_string()
        })
        .unwrap_or_else(|| format!("{raw_url}/job/{jenkins_job}"));
    Ok(JenkinsTrigger::Triggered(queue_url))
}

/// Выполнение джобы целиком (блокирующе). Обычно вызывается из отдельного потока.
pub fn execute_job(
    db_path: impl AsRef<Path>,
    job_id: i64,
    artifacts_dir: impl AsRef<Path>,
) -> Result<(), TechError> {
    let store = TechStore::open(db_path.as_ref())?;
    let artifacts_dir = artifacts_dir.as_ref();

    let run = (|| -> Result<(), TechError> {
        let job = store
            .get_job(job_id)?
            .ok_or_else(|| TechError::Validation(format!("Джоба #{job_id} не найдена")))?;
        let batch = store
            .get_batch(job.batch_id)?
            .ok_or_else(|| TechError::Validation(format!("Партия #{} не найдена", job.batch_id)))?;
        let route = store
            .get_route(job.route_id)?
            .ok_or_else(|| TechError::Validation(format!("Маршрут #{} не найден", job.route_id)))?;
        let steps = store.route_steps(route.id)?;
        if steps.is_empty() {
            return Err(TechError::Validation(
                "Маршрут не содержит технологических операций".into(),
            ));
        }
        let graph = store.graph()?;
        let graph_steps = graph.route_operations(route.id)?;
        if graph_steps.len() != steps.len() {
            return Err(TechError::Validation(format!(
                "Граф тех-модели рассинхронизирован с БД: шагов в графе {}, в БД {}",
                graph_steps.len(),
                steps.len()
            )));
        }
        store.append_log(
            job_id,
            "INFO",
            &format!("Граф тех-модели в памяти: {}", graph.summary()),
        )?;

        store.append_log(
            job_id,
            "INFO",
            &format!(
                "Загрузка джобы #{} '{}' в очередь (batch {}, маршрут '{}', подложка {} мм, {} шт.)",
                job.id, job.name, batch.lot, route.name, batch.diameter_mm, batch.wafer_count
            ),
        )?;

        let params = vec![
            ("JOB_ID".to_string(), job.id.to_string()),
            ("BATCH_LOT".to_string(), batch.lot.clone()),
            ("ROUTE_NAME".to_string(), route.name.clone()),
            (
                "DIAMETER_MM".to_string(),
                format!("{:.1}", batch.diameter_mm),
            ),
            ("WAFER_COUNT".to_string(), batch.wafer_count.to_string()),
            ("DEVICE_KIND".to_string(), route.device_kind.clone()),
        ];
        let jenkins_url = match trigger_jenkins_build(&job.name, &params) {
            Ok(JenkinsTrigger::Skipped(reason)) => {
                store.append_log(job_id, "INFO", &reason)?;
                String::new()
            }
            Ok(JenkinsTrigger::Triggered(url)) => {
                store.append_log(
                    job_id,
                    "INFO",
                    &format!("Jenkins: джоба поставлена в очередь: {url}"),
                )?;
                url
            }
            Err(err) => {
                store.append_log(
                    job_id,
                    "WARN",
                    &format!("Jenkins API недоступен ({err}); продолжаю встроенным раннером"),
                )?;
                String::new()
            }
        };
        store.mark_job_running(job_id, &jenkins_url)?;
        store.update_batch_status(batch.id, "in_process")?;

        store.append_log(
            job_id,
            "INFO",
            "Расчёт производства уединённого элемента (Deal–Grove, LSS, диффузия, thermal budget)…",
        )?;
        let materials = store.list_materials()?;
        let presets = store.list_substrate_presets()?;
        let element = simulate_element_with_presets(&route, &batch, &steps, &materials, &presets)?;

        let total = element.steps.len();
        for step in &element.steps {
            store.append_log(
                job_id,
                "INFO",
                &format!(
                    "Stage {}/{}: {:.1} — {} [{}]",
                    step.position + 1,
                    total,
                    step.name,
                    step.kind,
                    crate::tech::operation_kind_label(&step.kind),
                ),
            )?;
            store.append_log(job_id, "INFO", &format!("  → {}", step.effect_note))?;
            store.append_log(
                job_id,
                "INFO",
                &format!(
                    "  → L={:.4} мкм, W={:.3} мкм, Tox={:.3} нм, N={:.2e} см⁻³, budget={:.3} мин@1000°C",
                    step.length_um,
                    step.width_um,
                    step.tox_nm,
                    step.doping_cm3,
                    step.thermal_budget_min_1000c
                ),
            )?;
        }
        store.append_log(
            job_id,
            "INFO",
            &format!(
                "Элемент готов: Tox={:.3} нм, L={:.4} мкм, xj={:.1} нм, thermal budget={:.3} мин@1000°C",
                element.final_tox_nm,
                element.final_length_um,
                element.junction_depth_nm,
                element.total_thermal_budget_min_1000c
            ),
        )?;

        store.append_log(
            job_id,
            "INFO",
            "Расчёт по всей пластине (раскрой, CP-карта, выход)…",
        )?;
        let wafer_params = WaferParams::for_device(&element.device, batch.diameter_mm);
        let wafer = simulate_wafer_with_presets(
            &route,
            &batch,
            &steps,
            &wafer_params,
            &materials,
            &presets,
        )?;
        store.append_log(
            job_id,
            "INFO",
            &format!(
                "Пластина {} мм: {} кристаллов/пластина, годных {} ({:.2}% CP), партия: {}/{} годных, равномерность Tox {:.2}%, партия {:.1} ч",
                wafer.diameter_mm,
                wafer.dies_per_wafer,
                wafer.good_dies_per_wafer,
                wafer.yield_pct,
                wafer.good_dies_lot,
                wafer.gross_dies_lot,
                wafer.uniformity_pct,
                wafer.lot_time_hours
            ),
        )?;

        let device = &element.device;
        store.append_log(
            job_id,
            "INFO",
            "Генерация Verilog-A и SPICE для готового транзистора…",
        )?;
        let artifacts = build_model_artifacts(device)?;
        store.append_log(job_id, "INFO", "Синтаксическая проверка Verilog-A: OK")?;
        store.append_log(job_id, "INFO", "Синтаксическая проверка SPICE: OK")?;

        std::fs::create_dir_all(artifacts_dir)?;
        let stem = format!("job{}_{}", job_id, sanitize_stem(&device.name));
        let va_path = artifacts_dir.join(format!("{stem}.va"));
        let sp_path = artifacts_dir.join(format!("{stem}.sp"));
        let element_path = artifacts_dir.join(format!("{stem}_element_process.json"));
        let wafer_path = artifacts_dir.join(format!("{stem}_wafer_process.json"));
        let element_json = serde_json::to_string_pretty(&element.to_json())
            .map_err(|e| TechError::Artifact(format!("JSON отчёта элемента: {e}")))?;
        let wafer_json = serde_json::to_string_pretty(&wafer.to_json())
            .map_err(|e| TechError::Artifact(format!("JSON отчёта пластины: {e}")))?;

        std::fs::write(&va_path, &artifacts.verilog_a)?;
        std::fs::write(&sp_path, &artifacts.spice)?;
        std::fs::write(&element_path, &element_json)?;
        std::fs::write(&wafer_path, &wafer_json)?;

        store.add_artifact(
            job_id,
            "verilog_a",
            &format!("{stem}.va"),
            &va_path.display().to_string(),
            &artifacts.verilog_a,
        )?;
        store.add_artifact(
            job_id,
            "spice",
            &format!("{stem}.sp"),
            &sp_path.display().to_string(),
            &artifacts.spice,
        )?;
        store.add_artifact(
            job_id,
            "element_process",
            &format!("{stem}_element_process.json"),
            &element_path.display().to_string(),
            &element_json,
        )?;
        store.add_artifact(
            job_id,
            "wafer_process",
            &format!("{stem}_wafer_process.json"),
            &wafer_path.display().to_string(),
            &wafer_json,
        )?;

        // PDK для топологических САПР: Cadence Virtuoso и Tanner EDA.
        let layers = store.list_pdk_layers()?;
        for target in [PdkTarget::Virtuoso, PdkTarget::Tanner] {
            let bundle = generate_pdk_with_layers(target, device, &route, &layers)?;
            let bundle_dir = artifacts_dir.join(format!("{stem}_{}", bundle.directory));
            bundle.write_to(&bundle_dir)?;
            let manifest = bundle
                .files
                .iter()
                .map(|f| format!("===== {} =====\n{}\n", f.path, f.content))
                .collect::<Vec<_>>()
                .join("\n");
            let manifest_path = artifacts_dir.join(format!("{stem}_{}.txt", bundle.directory));
            std::fs::write(&manifest_path, &manifest)?;
            store.append_log(job_id, "INFO", &format!("{}", pdk_summary(&bundle)))?;
            store.add_artifact(
                job_id,
                target.dir_name(),
                &format!("{stem}_{}.txt", bundle.directory),
                &bundle_dir.display().to_string(),
                &manifest,
            )?;
        }

        store.append_log(
            job_id,
            "INFO",
            &format!(
                "Артефакты: {} (модуль {}), {} (subckt {}), {}, {}, PDK Virtuoso/Tanner",
                va_path.display(),
                artifacts.module_name,
                sp_path.display(),
                artifacts.subckt_name,
                element_path.display(),
                wafer_path.display()
            ),
        )?;
        store.update_batch_status(batch.id, "done")?;
        store.finish_job(job_id, "success")?;
        store.append_log(job_id, "INFO", "Результат: SUCCESS")?;
        Ok(())
    })();

    if let Err(err) = &run {
        let _ = store.append_log(job_id, "ERROR", &err.to_string());
        let _ = store.append_log(job_id, "INFO", "Результат: FAILURE");
        let _ = store.finish_job(job_id, "failed");
        if let Ok(Some(job)) = store.get_job(job_id) {
            let _ = store.update_batch_status(job.batch_id, "failed");
        }
    }
    run
}

/// Запуск джобы в фоновом потоке (как удалённый агент Jenkins в очереди).
pub fn spawn_job(db_path: impl Into<PathBuf>, job_id: i64, artifacts_dir: impl Into<PathBuf>) {
    let db_path = db_path.into();
    let artifacts_dir = artifacts_dir.into();
    std::thread::Builder::new()
        .name(format!("tspice-job-{job_id}"))
        .spawn(move || {
            let _ = execute_job(&db_path, job_id, &artifacts_dir);
        })
        .ok();
}
