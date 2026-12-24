# Пирамида тестирования TSPICE Laboratory

Тестирование организовано по трём уровням: быстрые модульные тесты, интеграционные
тесты публичного API ядра и сквозные E2E-сценарии. Все тесты работают офлайн и не требуют
Python, ngspice или OpenVAF; GPU-пути проверяются при наличии адаптера и автоматически
деградируют до CPU-fallback.

## Уровень 1 — модульные тесты (ядро и UI)

Запуск:

```bash
cargo test --offline -p tspice_solver --lib
cargo test --offline -p tspice_ui --lib
```

Покрытие (`tspice_solver`, 60 тестов):

- `gpu` — доступность wgpu-адаптера, совпадение GPU/CPU ядер поля решётки, плотности
  дефектов, FP64 CSR matvec и 5/7-точечного шаблона; CG на GPU против CPU.
- `lattice` — генерация решётки для всех семейств, ограничение размера, GPU/CPU
  эквивалентность, обратимость Parquet-снимка.
- `parquet` — кодирование/декодирование всех типов колонок и KeyValue-метаданных,
  статистика колонок, отклонение повреждённых файлов.
- `geometry` — валидность и сериализация всех 10 геометрий, наличие файлов в репозитории.
- `defects` — аррениусовские тренды, модели выхода годных, плотность дислокаций,
  термобюджет, GPU/CPU карта дефектов, классификация дефектов по пластине.
- `system_scan` — тесты положительных ресурсов CPU/памяти и корректности JSON.
- `compute_control` — рекомендации вычислительного маршрута: распознавание NVIDIA
  RTX 30 (Ampere, 8.6) и RTX 40 (Ada, 8.9), профили GPU-first/FP32-гибрид/CPU-only,
  согласованность FP64-рекомендаций с shader-f64 и JSON/сводка; автоматический
  планировщик Quantum-Poisson (2D/3D по семейству, сетка под бюджет ОЗУ, порог узлов
  для GPU RTX 30/40, CPU-фолбэк без shader-f64).
- `neural` — U-Net на Rust: соответствие спецификаций Python-схеме, детерминизм
  синтетики, формы forward/backward, проверка градиента конечной разностью,
  обучение с падением loss и held-out метриками, чекпоинты, 3D warm start.
- `neural_gnn` — графовый кодировщик, forward и MC-неопределённость, компоненты
  PINN-лосса, якобиан и warm start, гейт качества ВАХ.
- `verification`, `quantum_poisson`, `memory_state`, `hybrid_runtime`,
  `gradient_comparison` — существующие модули ядра.

Покрытие (`tspice_ui`, 8 тестов): значения по умолчанию (GPU включён, дефекты, решётка,
сканер ПК, нейросети), цветовая шкала визуализации, сквозные действия UI
«сгенерировать решётку → записать Parquet → прочитать Parquet → карта дефектов по
решётке → расчёт дефектов → карта дефектов», действия сканирования ПК, генерации,
обучения, инференса U-Net и GNN-демо, автоматический выбор схемы и успешный расчёт
Quantum-Poisson в лаборатории на CPU для малой сетки, обработка ошибок при отсутствии
предпосылок.

## Уровень 2 — интеграционные тесты (public API ядра)

Запуск:

```bash
cargo test --offline -p tspice_laboratory --test geometry_catalog_tests \
  --test lattice_parquet_pipeline_tests --test defects_pipeline_tests \
  --test system_scan_neural_pipeline_tests --test tspice_solver_tests
```

- `tests/geometry_catalog_tests.rs` (5) — все 10 семейств: валидация, поиск по kind/id,
  JSON, применение к `Device`, запись/чтение каталога на диск.
- `tests/lattice_parquet_pipeline_tests.rs` (3) — для каждого семейства решётка →
  Apache Parquet → решётка с сохранением колонок, метаданных и метрик; детерминизм;
  отклонение повреждённого файла.
- `tests/defects_pipeline_tests.rs` (4) — расчёт дефектов для всех семейств, физические
  тренды, пространственные карты (случайная и по снимку решётки), backend GPU/CPU.
- `tests/system_scan_neural_pipeline_tests.rs` (4) — сканирование ресурсов и JSON,
  рекомендации управляющего модуля по оборудованию, полный цикл Rust U-Net
  (датасет → обучение → held-out оценка → чекпоинт → warm start), GNN-конвейер
  (граф → forward → PINN → якобиан → warm start → гейт ВАХ).
- `tests/tspice_solver_tests.rs` (22) — существующие интеграционные тесты конвейера
  A-0..A-6 (PDE, память, FEM, quantum, технологические модели, SQLite).

## Уровень 3 — E2E-сценарии

Запуск:

```bash
cargo test --offline -p tspice_laboratory --test e2e_pipeline_tests
```

- `e2e_geometry_lattice_parquet_defects_for_planar_mosfet` — прибор → геометрия →
  решётка (GPU при наличии) → Parquet (запись/чтение/метаданные) → отчёт и карта дефектов
  → электрический PDE-расчёт с включённым GPU-флагом.
- `e2e_memory_family_pipeline_with_gpu_stress` — memristor: геометрия, решётка, дефекты,
  ODE-петля гистерезиса.
- `e2e_every_family_has_geometry_and_defect_baseline` — дымовой прогон по всем 10 семействам.

## Полный прогон

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --offline --workspace
```

Ожидаемый результат: 109 тестов, 0 ошибок (60 unit `tspice_solver` + 8 unit `tspice_ui` +
22 интеграционных существующих + 5 geometry + 3 lattice/Parquet + 4 defects +
4 system_scan/neural/control + 3 E2E).
