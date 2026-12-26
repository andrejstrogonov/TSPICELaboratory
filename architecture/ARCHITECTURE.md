# TSPICE Laboratory — действующая архитектура

Документ описывает **фактически реализованную** архитектуру репозитория: нативное
Rust-приложение с GUI на `egui/eframe`, вычислительным ядром из workspace-крейтов,
локальной SQLite-базой и экспортом артефактов. Предыдущие версии описания
(PyQt6 + FastAPI + Django) больше не соответствуют коду.

Источник истины — исходники в `src/` и `Cargo.toml`. Диаграммы PlantUML лежат в
[`diagrams/`](diagrams/README.md) и перечислены в разделе [10](#10-индекс-диаграмм).

---

## 1. Назначение и границы системы

TSPICE Laboratory — автономная настольная лаборатория для:

- конфигурирования 10 семейств полупроводниковых приборов и их геометрий;
- расчёта характеристик (Id–Vg, Id–Vd, C–V), электрических и тепловых полей;
- самосогласованного Quantum-Poisson расчёта заряда носителей;
- state-ODE моделирования мемристора/мемтранзистора;
- экстракции компактных моделей (BSIM4/LEVEL 72/поведенческие `.subckt`);
- технологического контура: операции, маршруты, партии, джобы, PDK, материалы;
- генерации кристаллической решётки и Parquet-снимков, карт дефектов;
- нейросетевых суррогатов (U-Net и GNN) для warm start;
- публикационного экспорта кривых и полей.

**Границы:** приложение не является сервером и не содержит REST API. Все вычисления
выполняются в процессе приложения на CPU или через `wgpu`. Внешние EDA-инструменты
(OpenVAF, ngspice, Micro-Cap) не вызываются автоматически: в ядре есть trait-контракты
верификации (`physics::verification`), но адаптеры к внешним исполняемым файлам должен
подключить вызывающий код.

---

## 2. Технологический стек и архитектурные принципы

| Слой | Технология | Где |
|---|---|---|
| GUI | Rust, `eframe`/`egui` 0.27, `egui_plot` | `src/main.rs`, `src/ui` |
| Вычислительное ядро | Rust (f64/f32), собственные решатели | `src/physics`, `src/power_solver` |
| GPU-вычисления | `wgpu` 0.19 (DX12/Vulkan), WGSL-шейдеры | `src/physics/src/gpu`, `shaders/` |
| Нейросети | Rust, `burn` 0.20 (autodiff + wgpu) | `src/neural_gpu` |
| Домен и IO | Rust, `serde`, собственный Parquet | `src/domain` |
| Технологический контур | Rust + `rusqlite` (bundled SQLite) | `src/tech` |
| Экспорт | Rust, собственные SVG/PDF/EPS/растр-энкодеры | `src/export` |
| Пакетирование | Inno Setup, Docker (`Dockerfile.ci`) | `installer.iss`, CI |

Принципы:

1. **Единая доменная модель.** Все решатели принимают `domain::Device`; конвертеры
   `Device → параметры решателя` сосредоточены в фасаде `engine` (`src/power_solver/src/engine.rs`).
2. **Фасад вместо дублирования.** UI и Python-мост вызывают только `tspice_solver::engine`
   и публичные реэкспорты, а не внутренние модули напрямую.
3. **Автономность.** Геометрии (`geometries/*.json`) и шейдеры встроены в бинарник через
   `include_str!`; SQLite собирается с `bundled`; Python/PyTorch в рантайме не нужны.
4. **Честный backend.** Если `wgpu`-адаптер не даёт `shader-f64` или не хватает ресурсов,
   решатели с CPU-fallback уходят на CPU, а фактический backend возвращается в результате
   и показывается в UI (исключение — `|E|` в UI-наборе Quantum-Poisson, см. §7.1).
5. **Воспроизводимость.** Входные параметры, backend, метрики и артефакты сохраняются в
   SQLite и файловом каталоге данных.

---

## 3. Контекст (C4 L1)

Диаграмма: [`diagrams/01_context.puml`](diagrams/01_context.puml).

Акторы и внешние системы:

- **Инженер-исследователь** — задаёт прибор, геометрию, рабочую точку, запускает расчёты.
- **QA-инженер** — прогоняет тесты, проверяет артефакты и воспроизводимость.
- **Файлы пользователя** — CSV/Silvaco-подобные логи, STL (binary/ASCII), JSON-параметры.
- **Jenkins + Nexus** — опциональный CI/CD и хранение артефактов (`Jenkinsfile`, `docker-compose.yaml`).
- **NVIDIA GPU / любой wgpu-адаптер** — ускорение полей, решётки, дефектов и нейросетей.
- **Целевые EDA** — получают сгенерированные `.va`, `.subckt`, `.model`, PDK-файлы как файлы,
  но не вызываются из приложения.

---

## 4. Контейнеры (C4 L2)

Диаграмма: [`diagrams/02_containers.puml`](diagrams/02_containers.puml).

В поставке один исполняемый файл `tspice_laboratory.exe`, внутри которого статически
собраны все крейты. Логические контейнеры:

| Контейнер | Крейт | Ответственность |
|---|---|---|
| GUI | `tspice_ui` | вкладки, формы, графики, фоновые задачи, экспорт |
| Вычислительный фасад | `tspice_solver` (`src/power_solver`) | `engine`, маршрутизация алгоритмов, Python-мост (feature) |
| Доменная модель | `tspice_domain` | `Device`, `DeviceKind`, `CurveResult`, `FieldResult`, геометрии, CSV/STL/JSON, Parquet |
| Физика | `tspice_physics` | FEM, Quantum-Poisson, reduced PDE, память, дефекты, решётка, TCAD, GPU, экспорт полей |
| Нейросети | `tspice_neural_gpu` | U-Net (3 сети), GNN, PINN-loss, warm start, quality gates |
| Технологический контур | `tspice_tech` | SQLite, операции/маршруты/партии/джобы, PDK, материалы, process-симуляция |
| Экспорт | `tspice_export` | SVG/PDF/EPS/PNG/TIFF/BMP/PPM/JPEG, графики и карты полей |
| Хранилище | файл SQLite + каталоги данных | `data/tspice_lab.sqlite`, `data/artifacts`, Parquet, чекпоинты |

Файловая модель данных:

```text
<рабочий каталог>/data/            # если каталог доступен на запись
  tspice_lab.sqlite                # технологический контур
  artifacts/                       # Verilog-A, SPICE, JSON
  pdk/route<ID>/                   # сгенерированный PDK
  lattice_<family>.parquet         # снимки решётки
  neural_models/*.bin              # чекпоинты U-Net
%LocalAppData%\TSPICE Laboratory\data\   # fallback, если data/ недоступен
```

Каталог данных выбирает `tech::runner::data_root()`: сначала `./data`, иначе
`%LocalAppData%\TSPICE Laboratory\data`.

---

## 5. Карта workspace-крейтов и зависимости

Диаграмма компонентов: [`diagrams/03_components_solver.puml`](diagrams/03_components_solver.puml),
UI: [`diagrams/04_components_ui.puml`](diagrams/04_components_ui.puml).

```text
tspice_laboratory (bin)
└── tspice_ui
    ├── tspice_solver
    │   ├── tspice_domain
    │   ├── tspice_physics ── tspice_domain
    │   ├── tspice_neural_gpu (burn/wgpu)
    │   └── tspice_tech ── tspice_domain, tspice_physics
    └── tspice_export
```

Правила зависимостей:

- `tspice_domain` не зависит ни от чего, кроме `serde`.
- `tspice_physics` зависит только от домена; GPU-код изолирован в `physics::gpu`.
- `tspice_neural_gpu` не зависит от физики и домена (чистые тензоры/графы).
- `tspice_tech` использует домен и физику для process-симуляции и артефактов.
- `tspice_solver` — единственный фасад, который знает все крейты и конвертирует `Device`.
- `tspice_ui` не обращается к `physics`/`tech` напрямую (только через реэкспорты
  `tspice_solver`), кроме собственных модулей `characteristics`, `export_ui`, `volume_view`.

Опциональные фичи:

| Фича | Что включает | Назначение |
|---|---|---|
| `gpu-volume` | `eframe/wgpu`, `egui-wgpu`, `wgpu` | объёмный ray marching полей в UI |
| `python` (`tspice_solver`) | `pyo3`, `ndarray`, `numpy` | Python-мост `PyDevice`, сборка `cdylib` |
| `onnx` | `python` + `ort` | резерв для ONNX-инференса |

По умолчанию собирается автономный rlib без Python и ONNX.

---

## 6. Доменная модель

Диаграмма: [`diagrams/05_domain_classes.puml`](diagrams/05_domain_classes.puml).

`src/domain/src/domain.rs`:

- `DeviceKind` — 10 семейств: `planar_mosfet`, `fd_soi`, `finfet`, `gaa_nanosheet`,
  `gaa_nanowire`, `tfet`, `hemt`, `memristor`, `memtransistor`, `cad_custom`.
  Группы: `is_mos`, `is_memory`, `supports_quantum`, `exports_bsim4`.
- `Device` — единая структура параметров: диэлектрики, подвижности, ширина запрещённой зоны,
  легирование, `tox`, `W/L`, толщина тела/подложки, температура, `geometry: HashMap<String, f64>`,
  параметры памяти, эффективные массы, теплопроводность, `buried_oxide_nm`.
- `SweepConfig` — диапазоны/точки Vg, Vd, канала, узлов Poisson, флаг GPU.
- `CurveResult` — `kind`, `label`, `x/y`, имена осей.
- `FieldResult` — значения, форма `[nx,ny,nz]`, backend, metrics, описание.
- `DomainError` — `Validation` / `Unsupported` / `Io` и т.п.

Геометрии: `src/domain/src/geometry.rs` + `geometries/*.json`, встроенные через
`include_str!`. `DeviceGeometry` содержит решётку (`LatticeSpec`), bounding box, слои
(`GeometryLayer`) и параметры. `geometry_for_kind()` и `all_geometries()` — публичный каталог.

---

## 7. Вычислительное ядро и алгоритмы

Фасад `engine` (`src/power_solver/src/engine.rs`) маршрутизирует задачи:

| Алгоритм | Публичная функция фасада | Модуль |
|---|---|---|
| A-1 тепловой FEM | `solve_steady_thermal` | `physics::fem` |
| A-1 электрика/Лаплас + Био–Савар | `solve_quasistatic_electric_field` | `physics::fem` |
| A-2 Quantum-Poisson (заряд) | `solve_quantum_charge_distribution` | `physics::quantum::quantum_poisson` |
| A-2 поля (φ, n, \|E\|) | `solve_quantum_fields` | `physics::quantum::quantum_poisson` |
| A-3 reduced-order PDE | `solve_pde_characteristics` | `physics::analysis::reduced_pde` |
| A-4 state-ODE памяти | `solve_memory_characteristics` | `physics::device::memory_state` |
| A-4 поля переноса памяти | `solve_memory_transport_fields` | `physics::device::memory_transport` |
| S10 поведенческая ВАХ TFET/HEMT | `solve_behavioral_characteristics` | `gradient_comparison` |
| A-5 экстракция | `extract_compact_model`, `measurement_to_idvg_sweeps` | `physics::analysis::extraction` |
| A-6 Verilog-A памяти | `generate_memory_verilog_a` | `physics::analysis::verification` |

Дополнительно:

- `physics::runtime::hybrid_runtime` — диспетчер маршрута «семейство → алгоритм/backend».
- `physics::runtime::compute_control` — оценка CPU/GPU и планирование Quantum-Poisson.
- `physics::runtime::system_scan` — снимок CPU/памяти/GPU для UI.
- `physics::material::{defects, defect_stochastic, material_models}` — дефекты и материалы.
- `physics::crystal::{cell, lattice}` — кристаллические ячейки и решётка.
- `physics::process/*` — имплантация, диффузия/отжиг, окисление Deal–Grove, топография Level-Set,
  механика/стресс, перенос процесса в прибор.
- `physics::tcad/*` — device-independent FVM-задача, линейный решатель, MNA, траектории.
- `physics::{negf, memory_transport, rlc_load, test_cells, yield_mc}` — NEGF-каркас,
  транспорт памяти, RLC-нагрузка, тест-ячейки, Monte-Carlo выхода годных.
- `physics::field_render`, `volume_render` — CPU/GPU-визуализация полей.
- `power_solver::tcad_ml` — кодирование TCAD-состояния в граф для GNN и warm start.

Алгоритмические диаграммы: [`diagrams/08_algorithm_fem.puml`](diagrams/08_algorithm_fem.puml),
[`09_algorithm_quantum_poisson.puml`](diagrams/09_algorithm_quantum_poisson.puml),
[`10_algorithm_reduced_pde.puml`](diagrams/10_algorithm_reduced_pde.puml),
[`11_algorithm_memory_state.puml`](diagrams/11_algorithm_memory_state.puml),
[`12_algorithm_extraction_verification.puml`](diagrams/12_algorithm_extraction_verification.puml),
[`13_algorithm_neural_unet.puml`](diagrams/13_algorithm_neural_unet.puml),
[`14_algorithm_gnn.puml`](diagrams/14_algorithm_gnn.puml),
[`15_algorithm_hybrid_runtime.puml`](diagrams/15_algorithm_hybrid_runtime.puml).

### 7.1. Backend-политика

- `GpuRuntime` (`physics::gpu`) инициализирует `wgpu`-адаптер и WGSL-шейдеры.
- f32-ядра (решётка, дефекты, визуализация) работают на любом адаптере.
- f64-ядра (FEM matvec/CG, Quantum-Poisson) требуют `shader-f64`; иначе CPU.
- Нейросети (`burn`) используют wgpu-адаптер; при недоступности — CPU backend `burn`.
- `solve_quantum_fields` вычисляет `|E|` через f32-ядро wgpu; без адаптера UI-набор полей
  недоступен, но `solve_quantum_charge_distribution` считает заряд на CPU.
- `ComputeControlReport` выбирает профиль GPU-first / гибрид / CPU-only и схему Quantum-Poisson
  (2D/3D, размер сетки) по фактическим ресурсам.

---

## 8. GUI (egui/eframe)

Диаграммы: [`diagrams/18_ui_tabs.puml`](diagrams/18_ui_tabs.puml),
[`diagrams/04_components_ui.puml`](diagrams/04_components_ui.puml).

Точка входа `src/main.rs` создаёт `TspiceWorkbenchApp` (`src/ui/src/app.rs`). Вкладки:

1. **Лаборатория** — параметры прибора, запуск характеристик/FEM/Quantum, 3D-поля,
   RLC-нагрузка, характеристики, метрики, графики, экспорт, импорт CSV.
2. **Операции** — CRUD технологических операций (SQLite).
3. **Маршруты** — CRUD маршрутов по подложкам Si 25–450 мм и не-Si.
4. **Партии** — CRUD партий и запуск джоб.
5. **Джобы** — очередь, статусы, логи, артефакты, опциональный Jenkins-триггер.
6. **Расчёт пластины / элемента** — пошаговая process-симуляция и сводка по пластине.
7. **Материалы** — каталог материалов.
8. **PDK** — генерация пакета PDK под цели Virtuoso/Tanner/ngspice и др.
9. **Слои PDK** — CRUD слоёв (GDS, datatype, толщина, ε, sheet R, C).
10. **Пресеты подложек** — каталог подложек.
11. **Решётка / Parquet** — генерация решётки, GPU/CPU, запись/чтение Parquet, визуализация.
12. **Дефекты** — карты дефектов, Аррениус-тренды, выход годных.
13. **Сканер ПК** — CPU/память/GPU, рекомендации compute-control, GPU-самотест.
14. **Нейросети (Rust)** — генерация данных, обучение, инференс, чекпоинты, warm start, GNN-демо.
15. **Тест-ячейки** — наборы тестовых структур, RLC-отклик, сохранение прогонов в SQLite.

Фоновая модель: длительные расчёты выполняются в `std::thread`, результат приходит через
`std::sync::mpsc` (`BgJob`, `BgOutcome`, `spawn_bg`, `poll_bg`). UI не блокируется и
периодически опрашивает канал. Это замена прежних `QThread`.

Модули UI:

- `characteristics.rs` — таблица характеристик по семейству и кривым (SI-форматирование).
- `export_ui.rs` — экспорт графиков/полей/трассировки во все форматы `tspice_export`.
- `volume_view.rs` — опциональный wgpu volume ray marching (`gpu-volume`), иначе плоские сечения.

---

## 9. Технологический контур, данные и развёртывание

### 9.1. SQLite и технологический контур

Диаграммы: [`diagrams/06_data_sqlite.puml`](diagrams/06_data_sqlite.puml),
[`diagrams/16_tech_process_flow.puml`](diagrams/16_tech_process_flow.puml).

`tspice_tech::store::TechStore` создаёт схему и seed-данные:

- `materials` — 29 материалов (`src/sql/materials_seed.sql`).
- `operations` — операции с категориями (`OPERATION_CATEGORIES`, 37 видов).
- `routes` / `route_steps` — маршруты и шаги.
- `batches` — партии.
- `jobs` / `job_logs` / `artifacts` — джобы, логи, файлы.
- `substrate_presets` — лестница Si 25–450 мм и не-Si подложки.
- `pdk_layers` — слои GDS/datatype/цвет/толщина/ε/sheet R/C.
- `test_cell_runs`, `defect_reports`, калибровки материалов.

Справочные SQL (`src/sql/*.sql`) задают `device_labels`, `geometry_fields`, `axis_labels`,
`characteristic_specs`, `characteristic_requirements`, `metric_labels`, selected output.

### 9.2. Process-симуляция и PDK

`tspice_tech::process` реализует имплантацию (range), диффузию/отжиг, Deal–Grove окисление,
термобюджет, топографию и сводки по пластине. `tspice_tech::pdk` генерирует пакет файлов
(techfile/display/SKILL/corners/testbench/слои и т.п.) под `PdkTarget`.
`tspice_tech::export` формирует Verilog-A, SPICE `.subckt`/`.model`, JSON-отчёты и валидирует текст.
UI-вкладка **PDK** записывает пакет в `data/pdk/route<ID>` (относительно рабочего каталога).
`runner::execute_job` проходит стадии `queued → running → success/failed`, пишет лог,
считает модели элемента и пластины, сохраняет артефакты и (опционально) ставит джобу в Jenkins
по `TSPICE_JENKINS_URL`.

### 9.3. Форматы данных

Диаграмма решётки: [`diagrams/07_data_lattice_parquet.puml`](diagrams/07_data_lattice_parquet.puml).

- **CSV/текст** — импорт измерений с псевдонимами колонок (`io::load_measurement`), лимит STL.
- **STL** — binary/ASCII, лимит 2 000 000 треугольников и 256 МБ.
- **JSON** — параметры CAD-прибора, отчёты, конфигурации.
- **Parquet** — собственная минимальная реализация (PLAIN, UNCOMPRESSED, один row group),
  хранение решётки и полей; `parquet_file_info` для инспекции.
- **Чекпоинты U-Net** — собственный бинарный формат (`neural::save_checkpoint/load_checkpoint`).
- **Экспорт** — SVG/PDF/EPS (вектор) и PNG/TIFF/BMP/PPM/JPEG (растр с dpi).

### 9.4. Сборка и развёртывание

- `cargo build --release` → `target/release/tspice_laboratory.exe`.
- `installer.iss` (Inno Setup) → `dist_installer/TSPICE_Laboratory_Setup_0.1.0.exe`.
- `Dockerfile.ci` упаковывает release-бинарник в Debian + Xvfb (headless smoke-тест).
- `Jenkinsfile`: fmt → clippy → test (GPU-aware skip) → build → Docker image → smoke →
  deploy локального контейнера → публикация в Nexus (опционально).
- `docker-compose.yaml`: Jenkins, Nexus, Prometheus/Grafana/Loki/Tempo/Alloy. Старые
  web-* сервисы (Django/Neo4j) оставлены в compose, но **не относятся** к текущему приложению.

Диаграмма: [`diagrams/17_deployment.puml`](diagrams/17_deployment.puml).

---

## 10. Индекс диаграмм

| Файл | Содержание |
|---|---|
| `01_context.puml` | системный контекст и внешние системы |
| `02_containers.puml` | контейнеры/крейты и хранилища |
| `03_components_solver.puml` | компоненты вычислительного ядра |
| `04_components_ui.puml` | компоненты GUI |
| `05_domain_classes.puml` | доменные классы |
| `06_data_sqlite.puml` | схема SQLite и связи |
| `07_data_lattice_parquet.puml` | решётка → Parquet → дефекты |
| `08_algorithm_fem.puml` | A-1 FEM |
| `09_algorithm_quantum_poisson.puml` | A-2 Quantum-Poisson |
| `10_algorithm_reduced_pde.puml` | A-3 reduced PDE |
| `11_algorithm_memory_state.puml` | A-4 state-ODE памяти |
| `12_algorithm_extraction_verification.puml` | A-5/A-6 экстракция и верификация |
| `13_algorithm_neural_unet.puml` | A-7 U-Net |
| `14_algorithm_gnn.puml` | A-8 GNN/PINN |
| `15_algorithm_hybrid_runtime.puml` | A-9 маршрутизация и compute-control |
| `16_tech_process_flow.puml` | технологический маршрут → джоба → PDK |
| `17_deployment.puml` | CI/CD и развёртывание |
| `18_ui_tabs.puml` | вкладки и потоки UI |

---

## 11. Ограничения и осознанные упрощения

- FEM-электрика — квазистатическое уравнение Лапласа без подвижного заряда; тепловая задача —
  стационарная, источник `P = Vds·Id`, Дирихле на внешних гранях.
- Quantum-Poisson — самосогласованная эффективномассовая модель без уравнений непрерывности,
  impact ionization, рекомбинации и многозонности.
- Reduced-order PDE — 1D Poisson + gradual-channel; не промышленный TCAD.
- TFET/HEMT — поведенческая B-source модель и curve metrics, не BTBT/ASM-HEMT физика.
- Мемристор/мемтранзистор — феноменологические state-ODE (Biolek/релаксация), не калиброванный материал.
- CAD STL задаёт отображение поля и параметрический прибор, но не расчётную сетку FEM;
  UI-диалог импорта CAD в текущей сборке не подключён (доступен API `domain::io`).
- GNN/U-Net — суррогаты и warm start; физическую точность определяет детерминированный решатель.
- Верификация EDA реализована как trait-API; готовые адаптеры к OpenVAF/ngspice/Micro-Cap
  в репозиторий не включены.
- `Dockerfile`/`web-*` в compose — исторические артефакты другого контура, не часть настольного приложения.

---

## 12. Трассировка требований → реализация

| Требование | Реализация |
|---|---|
| FR-UI-01..06 | `src/ui/src/app.rs` (формы, вкладки, 3D, графики, телеметрия `system_scan`) |
| FR-IO-01..05 | `domain::io`, `domain::geometry`, `tech::export`, `export_ui` |
| FR-CORE-01..05 | `physics::fem`, `physics::gpu`, `runtime::compute_control` |
| FR-EXT-01..07 | `physics::analysis::{extraction, verification}`, `engine::extract_compact_model` |
| FR-EXT-08..10 | `engine::solve_steady_thermal`, `solve_quasistatic_electric_field` |
| FR-PDK/TNR | `tech::pdk`, `tech::layers`, `TechStore` |
| FR-FLOW/CKP | `tech::runner`, `tech::process`, SQLite `jobs/job_logs/artifacts` |
| NFR-REL-03 (OOM) | `GpuRuntime` и CPU-fallback в решателях |
| NFR-PERF-03 (warm start) | `neural::{predict_field_warm_start}`, `neural_gnn::{prepare_warm_start}` |
| NFR-REL-04 | held-out метрики в `neural::{EvalMetrics, TrainingReport}` |

---

## 13. Сборка, тесты и проверка

```powershell
cargo run --release
cargo test --workspace
cargo test --workspace --features gpu-volume
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

Тестовая пирамида описана в [`../documentation/TESTING_PYRAMID.md`](../documentation/TESTING_PYRAMID.md):
unit-тесты крейтов, интеграционные тесты публичного API (`tests/*.rs`) и E2E-сценарии
«прибор → геометрия → решётка → Parquet → дефекты → расчёт». GPU-тесты автоматически
деградируют до CPU при отсутствии адаптера.

---

## 14. Лицензия

Проект распространяется по лицензии **MIT** ([`../LICENSE`](../LICENSE)). Гарантии и
ответственность ограничены условиями MIT; публичная модель поддержки/SLA не
предоставляется. Вопросы и методика исправления — [`FAQ.md`](../FAQ.md).
