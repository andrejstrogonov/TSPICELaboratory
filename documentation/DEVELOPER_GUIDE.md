# TSPICE Laboratory — руководство разработчика

Практическое руководство по коду, сборке, тестам и типовым изменениям.
Системные требования — [`../SYSTEM_REQUIREMENTS.md`](../SYSTEM_REQUIREMENTS.md),
установка — [`../INSTALL.md`](../INSTALL.md), архитектура —
[`../architecture/ARCHITECTURE.md`](../architecture/ARCHITECTURE.md), Q&A — [`../FAQ.md`](../FAQ.md).

---

## 1. Что прочитать сначала

1. [`../architecture/ARCHITECTURE.md`](../architecture/ARCHITECTURE.md) — крейты, алгоритмы, данные.
2. [`../architecture/ENTERPRISE_ARCHITECTURE.md`](../architecture/ENTERPRISE_ARCHITECTURE.md) — слои и ограничения.
3. [`../architecture/diagrams/README.md`](../architecture/diagrams/README.md) — C4/ER/алгоритмы.
4. [`TESTING_PYRAMID.md`](TESTING_PYRAMID.md) — уровни тестов.

---

## 2. Подготовка

```powershell
git clone <repo>
cd TSPICELaboratory
rustup toolchain install stable-x86_64-pc-windows-msvc
rustup default stable-x86_64-pc-windows-msvc
cargo build --workspace
cargo test --workspace
```

Linux-пакеты для GUI/egui — в [`../INSTALL.md`](../INSTALL.md).
Windows: Visual Studio Build Tools с компонентом «Desktop development with C++».

---

## 3. Карта репозитория

| Путь | Назначение |
|---|---|
| `../src/main.rs` | точка входа GUI (`eframe`) |
| `../src/ui/src/app.rs` | основное окно, вкладки, фоновые задачи |
| `../src/ui/src/characteristics.rs` | таблица характеристик и SI-форматирование |
| `../src/ui/src/export_ui.rs` | UI экспорта графиков/полей |
| `../src/ui/src/volume_view.rs` | wgpu volume ray marching (feature) |
| `../src/power_solver/src/engine.rs` | фасад `Device → решатели` |
| `../src/domain/src/domain.rs` | `Device`, `DeviceKind`, `CurveResult`, `FieldResult` |
| `../src/domain/src/geometry.rs` | каталог геометрий `geometries/*.json` |
| `../src/physics/src/fem.rs` | тепловой/электрический FEM |
| `../src/physics/src/quantum` | Quantum-Poisson, NEGF |
| `../src/physics/src/analysis` | reduced PDE, extraction, verification, yield |
| `../src/physics/src/device` | память, RLC, тест-ячейки |
| `../src/physics/src/process` | имплантация, диффузия, топография, стресс |
| `../src/physics/src/tcad` | FVM-задача, MNA, траектории |
| `../src/physics/src/gpu` | wgpu compute и WGSL-шейдеры |
| `../src/neural_gpu/src` | U-Net, GNN, PINN, warm start |
| `../src/tech/src/tech` | SQLite, process, PDK, runner |
| `../src/export/src` | SVG/PDF/EPS/растр |
| `../src/sql` | seed-скрипты справочников |
| `../tests` | интеграционные/E2E-тесты |
| `../installer.iss`, `Dockerfile.ci`, `Jenkinsfile` | упаковка/CI |

---

## 4. Команды

```powershell
cargo run --release
cargo run --release --features gpu-volume
cargo test --workspace
cargo test --workspace --features gpu-volume
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

Установщик:

```powershell
cargo build --release
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss
```

---

## 5. Типовые задачи

### 5.1. Добавить семейство прибора

1. `DeviceKind` и `DEVICE_TYPES` в `../src/domain/src/domain.rs`.
2. Геометрия `geometries/<kind>.json` + `include_str!` и `geometry_for_kind` в
   `../src/domain/src/geometry.rs`.
3. Маппинги в `../src/power_solver/src/engine.rs` (`to_*`, `*_family`).
4. Профиль кнопок/подписей в `../src/ui/src/app.rs` (`device_run_profile`).
5. Справочники: `../src/sql/device-labels.sql`, `geometry_fields.sql`, при необходимости
   `characteristic_specs.sql` и метрики.
6. Тесты: `../tests/geometry_catalog_tests.rs`, `tests/e2e_pipeline_tests.rs`,
   unit-тесты домена.
7. Документация: `../README.md`, `architecture/ARCHITECTURE.md`, диаграммы.

### 5.2. Добавить решатель/алгоритм

1. Модуль в `src/physics/src/...` (чистая математика, `Result`, без паник).
2. Реэкспорт в `../src/physics/src/lib.rs` и `src/power_solver/src/lib.rs`.
3. Функция-фасад в `engine.rs` (конвертация `Device`, единый результат).
4. Кнопка/вкладка и фоновый запуск в `app.rs`.
5. Unit-тесты (аналитические пределы, сходимость, GPU/CPU), интеграционный тест.
6. Описание в архитектуре и требованиях.

### 5.3. Добавить таблицу/справочник SQLite

1. Схема и seed — `../src/tech/src/tech/store.rs`, `src/sql/*.sql`.
2. Типы — `../src/tech/src/tech/model.rs`.
3. CRUD/запросы — `store.rs`.
4. UI — соответствующая вкладка `app.rs`.
5. Совместимость: `CREATE TABLE IF NOT EXISTS` + `INSERT OR IGNORE`.
6. Тест на существование таблицы/идемпотентность (`../tests/sql_liveness_tests.rs`).

### 5.4. Добавить формат экспорта

1. `src/export/src/<format>.rs` + `ExportFormat`.
2. `export_scene`/`export_figure`/`export_field` в `../src/export/src/lib.rs`.
3. UI-селектор в `../src/ui/src/export_ui.rs`.
4. Тест на сигнатуру/валидность файла.

---

## 6. Соглашения

- Доменная модель — только `domain::Device`; не дублировать параметры по решателям.
- UI вызывает `tspice_solver::engine` и реэкспорты, а не внутренности `physics`/`tech`.
- Ошибки — через `DomainError`/`TechError`, не `panic!` в библиотеках.
- Единицы: публичный `Device` — инженерные (нм, мкм, см⁻³); внутри решателей — SI,
  конвертация в `engine.rs`/модулях; проверяйте согласованность.
- f64 — для физики, f32 — для GPU-визуализации/решётки; не смешивайте без причины.
- Добавляйте тесты на новое поведение; GPU-тесты должны иметь CPU-skip/fallback.
- Не логируйте секреты; не добавляйте токены Jenkins/Nexus в репозиторий.
- Лицензия MIT; сторонние ассеты — с совместимой лицензией и указанием.

---

## 7. Отладка

- `RUST_BACKTRACE=1` для паник.
- Проверяйте `last_backend`/`metrics` в UI.
- Сброс БД: удалить `tspice_lab.sqlite` в data-каталоге.
- GPU: «Сканер ПК», `shader-f64`, обновление драйверов.
- Headless: `xvfb-run -a` (см. `Dockerfile.ci`).
- Для точечной диагностики используйте `cargo test --workspace -- --nocapture`.

---

## 8. Перед PR

- `cargo fmt`, `cargo clippy`, `cargo test --workspace`.
- Обновлены README/архитектура/FAQ, если поведение изменилось.
- Новые файлы/ассеты имеют лицензионную совместимость.
- Нет секретов и больших бинарников в диффе.

---

## 9. Ссылки

- [`../README.md`](../README.md) — обзор.
- [`../SYSTEM_REQUIREMENTS.md`](../SYSTEM_REQUIREMENTS.md) — требования.
- [`../INSTALL.md`](../INSTALL.md) — установка/сборка.
- [`../USAGE.md`](../USAGE.md) — сценарии.
- [`../HELP.md`](../HELP.md) — интерфейс.
- [`../FAQ.md`](../FAQ.md) — Q&A и методика исправления.
- [`../COMPETITORS.md`](../COMPETITORS.md) — конкуренты.
- [`LICENSE`](../LICENSE) — MIT.
