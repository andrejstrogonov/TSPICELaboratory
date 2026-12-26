# TSPICE Laboratory — Enterprise-архитектура (действующая)

Документ описывает текущую систему в терминах бизнес-возможностей, слоёв, домена,
данных, алгоритмов и эксплуатации. Он согласован с кодом Rust-workspace и заменяет
предыдущую версию (PyQt6 + FastAPI + Django + Neo4j).

Связанные документы: [`ARCHITECTURE.md`](ARCHITECTURE.md),
[`../README.md`](../README.md), [`../INSTALL.md`](../INSTALL.md),
[`../USAGE.md`](../USAGE.md), [`../HELP.md`](../HELP.md).

---

## 1. Enterprise-карта слоёв

| Слой | Ответственность | Реализация |
|---|---|---|
| Presentation | формы, графики, 3D-поля, очередь джоб, экспорт | `tspice_ui` (`eframe/egui`) |
| Application / orchestration | маршрутизация расчётов, фоновые задачи, выбор backend | `tspice_solver::engine`, `physics::runtime`, `ui::app` |
| Domain | приборы, геометрии, кривые, поля, инварианты | `tspice_domain` |
| Compute | FEM, Quantum-Poisson, reduced PDE, память, дефекты, TCAD | `tspice_physics` |
| AI / surrogate | U-Net, GNN, PINN, warm start, quality gates | `tspice_neural_gpu` |
| Technology / PDK | операции, маршруты, партии, джобы, материалы, PDK | `tspice_tech` |
| Data | SQLite, Parquet, JSON, CSV/STL, чекпоинты | `rusqlite`, `tspice_domain` |
| Export | вектор/растр, отчёты, карты полей | `tspice_export` |
| Platform / delivery | сборка, Docker, Jenkins, Nexus, установщик | `Cargo`, `Dockerfile.ci`, `Jenkinsfile`, `installer.iss` |

Ключевое архитектурное решение: **суррогат выдаёт только стартовое приближение**, а
физическую точность результата определяет детерминированный решатель (FEM/PDE/ODE).
Деградация нейросети влияет на скорость сходимости, но не на корректность итогового
расчёта, если включены quality gates и повторный физический расчёт.

```text
Инженер → GUI → engine → { FEM | Quantum-Poisson | Reduced PDE | Memory ODE | Behavioral }
                         ↘ U-Net/GNN warm start
                         ↘ tech::runner → process-модель → PDK/Verilog-A/SPICE
                         ↘ SQLite + artifacts + Parquet
```

---

## 2. Бизнес-возможности

| ID | Возможность | Реализующие элементы |
|---|---|---|
| CAP-1 | Конфигурирование 10 семейств приборов | `domain::DeviceKind`, `domain::Device`, `domain::geometry` |
| CAP-2 | Импорт измерений и CAD | `domain::io::{load_measurement, load_stl, load_cad_device_model}` (CSV — в UI диагностически; STL/JSON — API) |
| CAP-3 | Физические расчёты | `engine::{solve_pde_characteristics, solve_steady_thermal, solve_quasistatic_electric_field, solve_quantum_*}`, `solve_behavioral_characteristics` |
| CAP-4 | Память и нейроморфные приборы | `physics::memory_state`, `physics::memory_transport` |
| CAP-5 | Экстракция компактных моделей | `physics::extraction`, `engine::extract_compact_model` |
| CAP-6 | Генерация Verilog-A/SPICE/PDK | `physics::verification`, `tech::export`, `tech::pdk` |
| CAP-7 | Технологический контур | `tech::store`, `tech::process`, `tech::runner` |
| CAP-8 | Решётка, дефекты, выход годных | `physics::lattice`, `physics::defects`, `physics::yield_mc` |
| CAP-9 | Нейросетевые суррогаты | `neural`, `neural_gnn`, `power_solver::tcad_ml` |
| CAP-10 | Публикационный экспорт | `tspice_export`, `ui::export_ui` |
| CAP-11 | Диагностика ресурсов | `physics::system_scan`, `physics::compute_control`, `GpuRuntime` |
| CAP-12 | Артефакты и воспроизводимость | SQLite `jobs/job_logs/artifacts`, `data/artifacts`, Parquet |

---

## 3. Домен

### 3.1. Семейства приборов

| Семейство | Ключевые параметры | Основной маршрут | Экспорт |
|---|---|---|---|
| Planar MOSFET | `W`, `L`, `Tox`, легирование, `ε` | A-3 reduced PDE, A-1 FEM, A-2 | BSIM4 `.model` |
| FD-SOI | `body_thickness_nm`, `buried_oxide_nm` | A-3 + геом. поправка BOX | BSIM4 (совместимость) |
| FinFET | `fin_width/height/count/pitch` | A-3, A-2, FEM | LEVEL 72 / `.subckt` |
| GAA nanosheet | `sheet_width/thickness/count/pitch` | A-3, A-2, FEM | LEVEL 72 / `.subckt` |
| GAA nanowire | `wire_diameter_nm`, `wire_count` | A-3, A-2, FEM | LEVEL 72 / `.subckt` |
| TFET | `tunnel_length_nm`, `channel_thickness_nm`, doping | S10 поведенческая B-source | поведенческий `.subckt` + JSON |
| HEMT | `barrier_thickness_nm`, `sheet_density_cm2`, mobility, access R | S10 поведенческая B-source | поведенческий `.subckt` + JSON |
| Мемристор | `active_layer_nm`, `R_on/R_off`, `V_set/V_reset`, `Ea`, `initial_state` | A-4 state-ODE + поля переноса | Verilog-A |
| Мемтранзистор | те же + `state_relaxation_ms`, `gate_coupling` | A-4 state-ODE | Verilog-A |
| CAD-транзистор | STL + JSON-параметры | параметрический прибор, field mapping | JSON + поведенческий `.subckt` |

### 3.2. Инварианты (`Device` / `DeviceGeometry`)

- физические величины конечны и положительны;
- счётчики `fin_count`, `sheet_count`, `wire_count` — целые;
- `fin_pitch_nm ≥ fin_width_nm`, `sheet_pitch_nm ≥ sheet_thickness_nm`;
- память: `R_on < R_off`, `V_set > 0`, `V_reset < 0`, `initial_state ∈ [0, 1]`;
- геометрия: непустые `kind/title`, положительная постоянная решётки, слои без разрывов.

### 3.3. Метрики

Метрики сосредоточены в `tspice_ui::characteristics` и
`physics::extraction::{extract_curve_metrics, ...}`:

- подключение: `ION`, `IOFF`, `ION/IOFF`, `VTH_CONSTANT_CURRENT_V`;
- передача: `GM_MAX_S`, `SS_MV_DEC`, `VTH0`, `U0`, `NFACTOR`;
- выход: `RON_OHM`, `GDS_S`, `IDS_MAX`, `VBR_KNEE_V`;
- ёмкости: `CGG`, `CGSO`, `CGDO`, `CGS/CGD/CGB_MEAN_F`;
- ВЧ: `FT_HZ`, `FMAX_HZ`, `H21_MAX`, `MASON_U_MAX`;
- переключение: `TON_10_90_S`, `TOFF_90_10_S`, `QG_C`;
- BJT: `BETA_MAX`, `IC_MAX_A`, `IB_MAX_A`;
- тепло: `TMAX_K`, `DELTA_TMAX_K`, `RTH_K_W`;
- память: `R_ON/R_OFF`, `V_SET/V_RESET`, площадь/ширина петли;
- качество: `MSE`, `RMSE`, `MAE`, `Max |err|`, quality gates GNN.

---

## 4. Данные и нормализация

Диаграммы: [`diagrams/06_data_sqlite.puml`](diagrams/06_data_sqlite.puml),
[`diagrams/07_data_lattice_parquet.puml`](diagrams/07_data_lattice_parquet.puml).

| Уровень | Содержимое | Реализация |
|---|---|---|
| D0 · справочники | `device_labels`, `geometry_fields`, `axis_labels`, `characteristic_specs`, `characteristic_requirements`, `metric_labels`, `selected_output_characteristics` | `src/sql/*.sql` |
| D1 · операционные данные | `materials`, `operations`, `routes/route_steps`, `batches`, `jobs/job_logs/artifacts`, `substrate_presets`, `pdk_layers`, `test_cell_runs`, `defect_reports`, калибровки | `tech::store::TechStore` |
| D2 · вычислительные артефакты | Parquet-решётки, чекпоинты U-Net, экспорт, PDK-файлы | `data/`, `domain::parquet`, `neural` |

Где хранится:

- SQLite: `data/tspice_lab.sqlite` или `%LocalAppData%\TSPICE Laboratory\data\tspice_lab.sqlite`.
- Артефакты джоб: `<data_root>/artifacts`.
- Parquet: путь задаётся в UI (`data/lattice_<family>.parquet` по умолчанию).
- Чекпоинты: путь задаётся в UI (`data/neural_models/*.bin`).

---

## 5. Алгоритмы и верификация

| № | Алгоритм | Реализация | Диаграмма |
|---|---|---|---|
| A-1 | 3D тетраэдральный FEM (тепло, Лаплас, Био–Савар) | `physics::fem` | `08_algorithm_fem.puml` |
| A-2 | Quantum-Poisson 2D/3D, подзоны Шрёдингера, Fermi–Dirac | `physics::quantum::quantum_poisson` | `09_algorithm_quantum_poisson.puml` |
| A-3 | Reduced-order 1D Poisson + gradual channel | `physics::analysis::reduced_pde` | `10_algorithm_reduced_pde.puml` |
| A-4 | State-ODE памяти (Biolek/релаксация) + hopping/вакансии | `memory_state`, `memory_transport` | `11_algorithm_memory_state.puml` |
| A-5 | Экстракция BSIM4/CMG/поведенческая + curve metrics | `physics::extraction` | `12_algorithm_extraction_verification.puml` |
| A-6 | Верификация loopback/hysteresis/netlist (trait API) и Verilog-A | `physics::verification` | `12_algorithm_extraction_verification.puml` |
| A-7 | U-Net суррогаты (poisson, magnetostatic, carriers) | `neural` | `13_algorithm_neural_unet.puml` |
| A-8 | GNN/PINN, якобиан, quality gates, warm start | `neural_gnn` | `14_algorithm_gnn.puml` |
| A-9 | Гибридная маршрутизация и compute-control | `runtime::hybrid_runtime`, `compute_control` | `15_algorithm_hybrid_runtime.puml` |
| A-10 | Стратегии производных (численные/AD/символьные/нейро) | `gradient_comparison` | `15_algorithm_hybrid_runtime.puml` |
| S10 | Поведенческая ВАХ TFET/HEMT (B-source) | `engine::solve_behavioral_characteristics` | `12_algorithm_extraction_verification.puml` |

### 5.1. Верификация

`physics::verification` содержит:

- `VerificationPipeline` с бюджетом времени и этапами;
- trait-контракты `OpenVafCompiler`, `NgspiceRunner`, `MicroCapRunner`;
- генератор Verilog-A для мемристора/мемтранзистора;
- адаптацию карты `LEVEL=54 → LEVEL=14` для Micro-Cap;
- валидатор гистерезиса (площадь, форма «восьмёрки», отклонение).

**Статус:** вычислительная логика и генерация текста реализованы; адаптеры,
запускающие внешние `openvaf`/`ngspice`/Micro-Cap, в репозиторий не входят и
подключаются потребителем.

### 5.2. Нейросетевые суррогаты

- U-Net: 3 независимые сети (Poisson, магнитостатика `Az`, концентрации носителей),
  обучение `burn` (autodiff + wgpu), AdamW, held-out метрики, чекпоинты.
- GNN: графовое кодирование меша, message passing, PINN-loss, интегральный readout,
  малосигнальный якобиан, quality gates по монотонности и `C²`-непрерывности.
- Warm start: поля/начальные векторы для физического решателя; при нарушении гейта
  выполняется прямой физический расчёт.

---

## 6. Технологический контур и PDK

Диаграмма: [`diagrams/16_tech_process_flow.puml`](diagrams/16_tech_process_flow.puml).

```text
материал/подложка → операция → маршрут → партия → джоба
   → process-модель элемента и пластины
   → curve metrics / экстракция
   → Verilog-A / SPICE / JSON
   → PDK-пакет (Virtuoso/Tanner/ngspice/…)
   → артефакты + SQLite-журнал
```

- `tech::process` — имплантация, диффузия/отжиг, окисление Deal–Grove, термобюджет,
  топография Level-Set, механика, перенос процесса в прибор.
- `tech::pdk` — целевые пакеты PDK, слои, techfile/display/SKILL/corners/testbench.
- `tech::export` — Verilog-A, `.subckt`, `.model`, JSON, валидация синтаксиса.
- `tech::runner` — статусы джоб, логи, артефакты, опциональный Jenkins REST-триггер
  (`TSPICE_JENKINS_URL`, `TSPICE_JENKINS_JOB`, `TSPICE_JENKINS_USER/TOKEN`).

QC-статусы джоб: `queued`, `running`, `success`, `failed`. Блокировка экспорта
реализуется на уровне UI/раннера по статусу джобы и наличию артефактов.

---

## 7. Эксплуатация, качество и CI/CD

| Аспект | Реализация |
|---|---|
| Сборка | `cargo build --release --workspace` |
| Установка | `installer.iss` (Inno Setup), `dist_installer/` |
| Headless-контейнер | `Dockerfile.ci` + Xvfb |
| CI | `Jenkinsfile`: fmt, clippy, test, build, Docker, smoke, deploy, Nexus |
| Мониторинг | `docker-compose.yaml`: Prometheus, Grafana, Loki, Tempo, Alloy |
| Артефакты | Nexus (`NEXUS_ENABLED=true`) |
| Тесты | unit + integration + E2E, GPU-aware skip |
| Диагностика | вкладка «Сканер ПК», `system_scan`, `compute_control` |

Нефункциональные свойства:

- автономность и холодный старт без сетевых служб;
- CPU-fallback при отсутствии `shader-f64`/GPU;
- воспроизводимость через сохранение параметров, логов и артефактов;
- масштабирование сетки ограничено ресурсами и настройками UI.

---

## 8. Риски и ограничения

| Риск/ограничение | Митигация/статус |
|---|---|
| Упрощённая физика (Лаплас, reduced PDE) | явно указано в UI и документации; для проектных выводов нужна калибровка |
| Нейросеть может дать физически неверный результат | quality gates + детерминированный решатель, суррогат только warm start |
| Внешние EDA не вызываются | trait-API готов, адаптеры подключаются отдельно |
| CAD STL не является расчётной сеткой | поле переносится по габаритам; FEM считается на параметрической области |
| Устаревшие `Dockerfile`/`web-*` в compose | не используются настольным приложением; помечены в документации |
| GPU-различия | фактический backend всегда возвращается в результате и показывается в UI |

---

## 9. Трассировка требований

| Требование | Элемент |
|---|---|
| FR-UI-01..06 | `tspice_ui::app`, `system_scan`, `export_ui` |
| FR-IO-01..05 | `domain::io`, `domain::geometry`, `tech::export` |
| FR-CORE-01..05 | `physics::fem`, `physics::gpu`, `runtime::compute_control` |
| FR-EXT-01..07 | `physics::extraction`, `physics::verification`, `engine` |
| FR-EXT-08..10 | `engine::{solve_steady_thermal, solve_quasistatic_electric_field}` |
| FR-PDK/TNR | `tech::pdk`, `tech::layers`, `TechStore` |
| FR-FLOW/CKP | `tech::runner`, `tech::process`, SQLite |
| NFR-REL-03 | CPU-fallback в решателях и `GpuRuntime` |
| NFR-PERF-03 | `neural`/`neural_gnn` warm start |
| NFR-REL-04 | held-out `EvalMetrics`, `TrainingReport` |

Полная матрица требований — [`../documentation/REQUIREMENTS.md`](../documentation/REQUIREMENTS.md)
и [`../documentation/REQUIREMENTS_ALGORITHMS.md`](../documentation/REQUIREMENTS_ALGORITHMS.md).
