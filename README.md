# TSPICE Laboratory

Нативная настольная лаборатория для моделирования полупроводниковых приборов,
технологических маршрутов и генерации PDK. Реализована на **Rust** (GUI `egui/eframe`,
вычислительное ядро — workspace-крейты), работает автономно на Windows/Linux без
Python, PyTorch и сетевых сервисов в рантайме.

> Предыдущие версии README описывали Python/PyQt6-прототип. Актуальный код — Rust:
> `src/main.rs`, `src/ui`, `src/power_solver`, `src/physics`, `src/domain`, `src/tech`,
> `src/neural_gpu`, `src/export`.

## Возможности

### Лаборатория приборов

- 10 семейств: Planar MOSFET, FD-SOI, FinFET, GAA nanosheet, GAA nanowire, TFET, HEMT,
  мемристор, мемтранзистор, CAD-транзистор.
- Расчёт характеристик:
  - MOS: Id–Vg, Id–Vd, Cgg–Vg (reduced-order 1D Poisson + gradual channel, A-3);
  - TFET/HEMT: поведенческая B-source ВАХ (S10) и curve metrics;
  - память: rate-dependent I–V и R–time петли (state-ODE, A-4), поля hopping/вакансий.
- Тепловой FEM (A-1): `T(x,y,z)`, `Tmax`, `ΔT`, `Rth`.
- Квазистатическая электрика (A-1): уравнение Лапласа, `|E|`, геометрическая ёмкость,
  энергия, аналитическая карта `|B|` по Био–Савару.
- Quantum-Poisson (A-2): самосогласованный 2D/3D расчёт с эффективномассовыми
  подзонами Шрёдингера, Fermi–Dirac и Robin-условиями затвора; карты `n`, `φ`, `|E|`.
  UI-набор полей требует wgpu-адаптер; плотность заряда доступна через API и на CPU.
- Метрики: `VTH0`, `SS`, `gm`, `ION/IOFF`, `RON`, `gds`, `Cgg/CGSO/CGDO`,
  `Tmax/ΔT/Rth`, `R_on/R_off`, `V_set/V_reset`, площадь петли.
- RLC-нагрузка прибора: АЧХ импеданса и реактивная I–V.
- 3D-поля: цветные сечения, вращение/масштаб, опциональный wgpu volume ray marching.
- Экспорт: SVG, PDF, EPS, PNG, TIFF, BMP, PPM, JPEG (графики, карты полей, трассировка).
- Чтение CSV/Silvaco-подобных `.log` (диагностический импорт в UI) и API-импорт
  STL (binary/ASCII) / JSON-параметров CAD.

### Технологический контур

- Операции (37 видов, 10 категорий) и маршруты по подложкам Si 25–450 мм и не-Si.
- Партии, джобы со статусами `queued/running/success/failed`, логи и артефакты.
- Process-модель: имплантация, диффузия/отжиг, окисление Deal–Grove, термобюджет,
  топография Level-Set, механика/стресс, перенос процесса в прибор.
- Генерация PDK для Virtuoso/Tanner/ngspice/Qucs.
- Verilog-A, SPICE `.model/.subckt`, JSON-отчёты; опциональный REST-триггер Jenkins.

### Решётка, дефекты, нейросети

- Кристаллическая решётка (каталог Браве), запись/чтение Apache Parquet.
- Карты дефектов, Аррениус-тренды, оценка выхода годных.
- U-Net-суррогаты (Poisson, магнитостатика `Az`, носители) на `burn/wgpu`.
- GNN/PINN: графовое кодирование меша, message passing, якобиан, quality gates,
  warm start для физических решателей.
- Сканер ПК: CPU/RAM/GPU, рекомендации `compute_control`, GPU-самотест.

## Архитектура

- Обзор: [`architecture/ARCHITECTURE.md`](architecture/ARCHITECTURE.md)
- Enterprise-вид: [`architecture/ENTERPRISE_ARCHITECTURE.md`](architecture/ENTERPRISE_ARCHITECTURE.md)
- Диаграммы: [`architecture/diagrams/README.md`](architecture/diagrams/README.md)
- Конкуренты и позиционирование: [`documentation/COMPETITORS.md`](documentation/COMPETITORS.md)
- Вопросы и исправление проблем: [`FAQ.md`](FAQ.md)
- Системные требования: [`SYSTEM_REQUIREMENTS.md`](SYSTEM_REQUIREMENTS.md)
- Руководства: [`DEVELOPER_GUIDE.md`](DEVELOPER_GUIDE.md),
  [`PHYSICIST_GUIDE.md`](PHYSICIST_GUIDE.md), [`ENGINEER_GUIDE.md`](ENGINEER_GUIDE.md)
- Требования: [`documentation/REQUIREMENTS.md`](documentation/REQUIREMENTS.md),
  [`documentation/REQUIREMENTS_ALGORITHMS.md`](documentation/REQUIREMENTS_ALGORITHMS.md)

Крейты:

```text
tspice_laboratory (bin)
└── tspice_ui
    ├── tspice_solver (фасад engine)
    │   ├── tspice_domain
    │   ├── tspice_physics
    │   ├── tspice_neural_gpu
    │   └── tspice_tech
    └── tspice_export
```

## Установка и запуск

Подробно: [`INSTALL.md`](INSTALL.md). Кратко:

### Готовый установщик (Windows)

1. Соберите приложение: `cargo build --release`.
2. Соберите установщик: `ISCC.exe installer.iss` (Inno Setup 6).
3. Запустите `dist_installer/TSPICE_Laboratory_Setup_0.1.0.exe`.

### Из исходников

Нужен Rust (stable) и C++ build tools (MSVC на Windows, GCC/Clang на Linux).

```powershell
cargo run --release
```

Сборка только бинарника:

```powershell
cargo build --release --workspace
.\target\release\tspice_laboratory.exe
```

С объёмным GPU-рендерингом (wgpu):

```powershell
cargo run --release --features gpu-volume
```

### Требования

- Windows 10/11 x64 или Linux x64;
- видеокарта с DX12/Vulkan — опционально (иначе CPU-fallback);
- для f64-ускорения нужен адаптер с `shader-f64`;
- ~1 ГБ диска под сборку и данные.

## Использование

Пошаговые сценарии: [`USAGE.md`](USAGE.md). Справка по интерфейсу: [`HELP.md`](HELP.md).

Типовой сценарий:

1. Вкладка **Лаборатория**: выберите семейство, задайте `W/L/Tox/ε/μ/легирование`,
   рабочую точку `Vg/Vd/Id`.
2. Нажмите кнопку характеристик (для MOS — A-3 PDE, для памяти — A-4, для TFET/HEMT — S10).
3. Изучите графики, таблицу характеристик, поля и метрики; экспортируйте результат.
4. Для экстракции рассчитайте кривые Id–Vg и нажмите кнопку экстракции/Verilog-A.
5. Вкладки **Операции → Маршруты → Партии → Джобы** задают технологический маршрут
   и генерируют артефакты/PDK.
6. Вкладки **Решётка**, **Дефекты**, **Нейросети**, **Сканер ПК** — дополнительные
   расчёты и диагностика.

## Данные и артефакты

Каталог данных выбирается автоматически: `./data`, если он доступен на запись, иначе
`%LocalAppData%\TSPICE Laboratory\data` (Windows) или локальный data-каталог пользователя.

```text
data/
  tspice_lab.sqlite
  artifacts/                 # Verilog-A, SPICE, JSON
  pdk/route<ID>/             # сгенерированный PDK из вкладки «PDK»
  lattice_<family>.parquet
  neural_models/*.bin
exports/                     # публикационные файлы (по умолчанию)
```

Учебные данные: [`data/examples`](data/examples/README.md). Все примеры синтетические
и предназначены только для проверки конвейера, а не для оценки реальной технологии.

## Форматы

- **CSV / `.log`** — заголовок обязателен; поддерживаются `,`, `;`, табуляция и пробелы;
  распознаются `Vg/Vd/Id/Vbe/Vce/Ic/Ib/Cgg/Frequency/H21/time/...`.
- **STL** — binary/ASCII через `domain::io::load_stl`, до 2 000 000 треугольников и 256 МБ;
  UI-диалог импорта CAD в текущей сборке не подключён.
- **JSON** — параметры CAD-прибора (`load_cad_device_model`) и отчёты.
- **Parquet** — плоские таблицы (F64/F32/I64/I32) с KeyValue-метаданными.
- **Экспорт** — векторные SVG/PDF/EPS и растровые PNG/TIFF/BMP/PPM/JPEG.

## Тесты и качество

```powershell
cargo test --workspace
cargo test --workspace --features gpu-volume
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

Пирамида тестирования: [`documentation/TESTING_PYRAMID.md`](documentation/TESTING_PYRAMID.md).
GPU-тесты автоматически пропускаются или деградируют до CPU при отсутствии адаптера.

## CI/CD и развёртывание

- `Jenkinsfile` — fmt, clippy, test, release build, Docker image, smoke, deploy, Nexus.
- `Dockerfile.ci` — headless-образ release-бинарника (Xvfb).
- `docker-compose.yaml` — Jenkins, Nexus, Prometheus/Grafana/Loki/Tempo/Alloy.
- `installer.iss` — Windows-установщик Inno Setup.

Исторические `Dockerfile` и `web-*`-сервисы в compose относятся к прежнему
Python/Django-контуру и не используются настольным приложением.

## Ограничения

- FEM-электрика — линейное уравнение Лапласа без подвижного заряда; тепловая задача стационарная.
- Quantum-Poisson — reduced-order модель без уравнений непрерывности, impact ionization,
  рекомбинации и многозонности.
- TFET/HEMT — поведенческая модель и curve metrics, не BTBT/ASM-HEMT.
- Мемристор/мемтранзистор — феноменологические state-ODE, не калиброванный материал.
- CAD STL не является расчётной сеткой FEM; API переносит поле по габаритам, но UI-импорт
  CAD пока не подключён.
- U-Net/GNN — суррогаты и warm start; физическую точность определяет детерминированный решатель.
- Верификация EDA реализована как trait-API; адаптеры к OpenVAF/ngspice/Micro-Cap не включены.

Для проектных выводов нужны калибровка материалов и граничных условий, проверка сеточной
сходимости и сравнение с измерениями или верифицированным TCAD.

## Лицензия

Проект распространяется по лицензии **MIT**. Полный текст — [`LICENSE`](LICENSE).
Гарантии и ответственность ограничены условиями MIT; публичная модель поддержки/SLA
не предоставляется.
