# Установка и сборка TSPICE Laboratory

Приложение — нативное Rust-приложение. Python, PyTorch, Django и Neo4j для работы
**не требуются**. Все расчёты выполняются в процессе приложения на CPU или через `wgpu`.
Системные требования — [`SYSTEM_REQUIREMENTS.md`](SYSTEM_REQUIREMENTS.md).

Содержание: [готовый установщик](#1-готовый-установщик-windows),
[сборка из исходников](#2-сборка-из-исходников),
[GPU](#3-gpu-и-объёмный-рендеринг), [Docker/CI](#4-docker-и-ci),
[данные](#5-каталоги-данных), [диагностика](#6-диагностика-сборки).

---

## 1. Готовый установщик (Windows)

### 1.1. Если установщик уже собран

Файл `dist_installer/TSPICE_Laboratory_Setup_0.1.0.exe` устанавливает приложение в
`Program Files\TSPICE Laboratory` (или в профиль пользователя при установке без прав
администратора).

1. Запустите установщик.
2. Выберите каталог и язык (English/Русский).
3. При необходимости отметьте «Создать ярлык на рабочем столе».
4. После установки запустите **TSPICE Laboratory**.

Установщик создаёт записываемый каталог данных
`%LocalAppData%\TSPICE Laboratory\data` и копирует учебные примеры в
`<install>\examples`.

### 1.2. Сборка установщика

Требования:

- Windows 10/11 x64;
- [Rust](https://rustup.rs/) (stable, toolchain `stable-x86_64-pc-windows-msvc`);
- Visual Studio Build Tools с компонентом **Desktop development with C++** (MSVC linker);
- [Inno Setup 6](https://jrsoftware.org/isinfo.php).

```powershell
cargo build --release
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss
```

Результат: `dist_installer\TSPICE_Laboratory_Setup_0.1.0.exe`.

`installer.iss` ожидает:

- `target\release\tspice_laboratory.exe`;
- каталог `data\examples`.

Все геометрии, шейдеры, SQL seed и шрифты встроены в бинарник, поэтому отдельных DLL
и ресурсов не требуется.

---

## 2. Сборка из исходников

### 2.1. Windows

```powershell
rustup toolchain install stable-x86_64-pc-windows-msvc
rustup default stable-x86_64-pc-windows-msvc
cargo build --release --workspace
.\target\release\tspice_laboratory.exe
```

Если линковка не находит `link.exe`, установите Visual Studio Build Tools и перезапустите
терминал. Альтернатива — toolchain GNU, но MSVC рекомендуется для `wgpu`/`eframe`.

### 2.2. Linux

Пакеты для GUI/egui (Debian/Ubuntu):

```bash
sudo apt-get update
sudo apt-get install -y build-essential pkg-config \
  libxcb1 libxkbcommon0 libx11-6 libxcursor1 libxi6 libxrandr2 \
  libxinerama1 libxxf86vm1 libxcb-shape0 libxcb-xfixes0 \
  libgl1 libegl1 libgles2 libdrm2 libexpat1 \
  libasound2 libpulse0 libwayland-client0
cargo build --release --workspace
./target/release/tspice_laboratory
```

Для headless-среды используйте `xvfb-run -a ./target/release/tspice_laboratory`.

### 2.3. Запуск без сборки release

```powershell
cargo run
```

Первый запуск скачивает зависимости и собирает workspace; это может занять несколько минут.

### 2.4. Проверка

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

GPU-тесты автоматически пропускаются или деградируют до CPU, если адаптер недоступен.

### 2.5. Опциональные фичи

| Фича | Команда | Назначение |
|---|---|---|
| `gpu-volume` | `cargo run --release --features gpu-volume` | wgpu volume ray marching полей |
| `python` | `cargo build -p tspice_solver --features python` | PyO3-мост `PyDevice` (cdylib) |
| `onnx` | `cargo build -p tspice_solver --features onnx` | резерв ONNX Runtime |

Опциональные фичи не нужны для обычной работы GUI.

---

## 3. GPU и объёмный рендеринг

- f32-ядра (решётка, дефекты, визуализация) работают на любом `wgpu`-адаптере
  (DX12 на Windows, Vulkan на Linux).
- f64-ядра (FEM matvec/CG, Quantum-Poisson) требуют расширения `shader-f64`.
  Если его нет, соответствующий расчёт автоматически идёт на CPU; фактический backend виден в результатах.
- UI-набор Quantum-Poisson (`n`, `φ`, `|E|`) требует любой wgpu-адаптер для расчёта `|E|`.
  Без адаптера доступен API `solve_quantum_charge_distribution` на CPU.
- Нейросети (`burn`) используют wgpu-адаптер, иначе CPU backend.
- Для объёмного рендера собирайте с `--features gpu-volume`.

Проверка адаптера: вкладка **Сканер ПК** → раздел GPU, либо кнопка «Сканировать заново».
Драйверы NVIDIA/AMD/Intel должны поддерживать DX12/Vulkan.

---

## 4. Docker и CI

### 4.1. Runtime-образ

`Dockerfile.ci` упаковывает уже собранный бинарник:

```bash
cargo build --release
docker build -f Dockerfile.ci -t tspice-laboratory:local .
docker run --rm tspice-laboratory:local
```

В контейнере GUI работает под `xvfb-run`; порт 9100 зарезервирован под будущий
health/metrics.

### 4.2. Jenkins

`Jenkinsfile` выполняет:

1. checkout;
2. проверку toolchain;
3. `cargo fmt --check`;
4. `cargo clippy`;
5. `cargo test` (с GPU-aware skip);
6. `cargo build --release --workspace`;
7. сборку Docker-образа;
8. smoke-тест контейнера;
9. локальный deploy `tspice-lab-prod`;
10. публикацию в Nexus при `NEXUS_ENABLED=true`.

### 4.3. Инфраструктура

`docker-compose.yaml` поднимает Jenkins, Nexus, Prometheus, Grafana, Loki, Tempo и Alloy:

```bash
docker compose up -d
```

Порты: Jenkins `8084`, Nexus `8081`, Grafana `3000`, Prometheus `9091`.

Исторические сервисы `web-dev/web-test/web-predprod/web-prod` и `Dockerfile`
относятся к прежнему Python/Django-контуру и не используются настольным приложением.

---

## 5. Каталоги данных

Приложение выбирает записываемый каталог:

1. `./data`, если его можно создать/писать;
2. иначе `%LocalAppData%\TSPICE Laboratory\data` (Windows) или локальный data-каталог.

Содержимое:

```text
data/
  tspice_lab.sqlite          # операции, маршруты, партии, джобы, материалы, PDK, отчёты
  artifacts/                 # Verilog-A, SPICE, JSON
  pdk/route<ID>/             # сгенерированный PDK
  lattice_<family>.parquet   # снимки решётки
  neural_models/*.bin        # чекпоинты U-Net
exports/                     # экспорт графиков/полей (по умолчанию)
```

Сброс: закройте приложение и удалите `tspice_lab.sqlite` (и `artifacts/`, если нужно).
Схема и seed-данные создадутся заново при следующем запуске.

---

## 6. Диагностика сборки

| Проблема | Решение |
|---|---|
| `link.exe not found` | установите MSVC Build Tools, перезапустите терминал |
| `failed to load libxkbcommon` (Linux) | установите пакеты из раздела 2.2 |
| Долгая первая сборка | нормально: компилируются `wgpu`, `burn`, `egui` |
| `error: linker cc not found` | установите `build-essential`/`pkg-config` |
| Нет GPU-расчётов | проверьте DX12/Vulkan и `shader-f64`; используйте CPU |
| Установщик не создаётся | проверьте путь к `ISCC.exe` и наличие `target\release\tspice_laboratory.exe` |
| Приложение не пишет в `data` | используется fallback в LocalAppData — это ожидаемо |

Дополнительно: [`HELP.md`](HELP.md), [`USAGE.md`](USAGE.md), [`FAQ.md`](FAQ.md),
[`SYSTEM_REQUIREMENTS.md`](SYSTEM_REQUIREMENTS.md), [`documentation/DEVELOPER_GUIDE.md`](documentation/DEVELOPER_GUIDE.md),
[`PHYSICIST_GUIDE.md`](PHYSICIST_GUIDE.md), [`ENGINEER_GUIDE.md`](ENGINEER_GUIDE.md),
[`COMPETITORS.md`](COMPETITORS.md), [`README.md`](README.md).
Лицензия — [`LICENSE`](LICENSE) (MIT).
