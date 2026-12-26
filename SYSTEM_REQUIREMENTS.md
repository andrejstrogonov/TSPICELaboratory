# Системные требования TSPICE Laboratory

Документ описывает требования для трёх сценариев: работа с готовым приложением,
разработка/сборка и тяжёлые расчёты (поля, Quantum-Poisson, нейросети).

Связанные документы: [`INSTALL.md`](INSTALL.md), [`documentation/DEVELOPER_GUIDE.md`](documentation/DEVELOPER_GUIDE.md),
[`PHYSICIST_GUIDE.md`](PHYSICIST_GUIDE.md), [`ENGINEER_GUIDE.md`](ENGINEER_GUIDE.md),
[`FAQ.md`](FAQ.md), [`README.md`](README.md).

---

## 1. Кратко

| Сценарий | Минимум | Рекомендуется |
|---|---|---|
| Запуск готового приложения | 4 ядра, 8 ГБ RAM, 2 ГБ диска | 8+ ядер, 16 ГБ RAM, SSD, GPU с DX12/Vulkan |
| Сборка из исходников | 4 ядра, 8 ГБ RAM, 10 ГБ диска | 8+ ядер, 16–32 ГБ RAM, NVMe |
| Тяжёлые 3D/Quantum/нейросети | 16 ГБ RAM, 6 ГБ VRAM | 32+ ГБ RAM, 12–24 ГБ VRAM, RTX 30/40 |
| CI/Docker | 8 ГБ RAM, 20 ГБ диска | 16 ГБ RAM, GPU-агент для GPU-тестов |

Python, PyTorch, Django и Neo4j **не требуются** для работы приложения.

---

## 2. Поддерживаемые ОС

| ОС | Статус | Примечание |
|---|---|---|
| Windows 10 x64 | поддерживается | рекомендуется Windows 10 21H2+ |
| Windows 11 x64 | поддерживается | основной сценарий установщика |
| Linux x64 (Debian/Ubuntu) | поддерживается | нужны GUI-библиотеки X11/Wayland |
| macOS | не тестировался | сборка возможна, но не гарантируется |
| Windows ARM / Linux ARM | не тестировался | могут потребоваться другие зависимости |

32-битные системы не поддерживаются: приложение и wgpu/eframe рассчитаны на x64.

---

## 3. Аппаратные требования

### 3.1. Приложение (пользователь)

Минимум:

- 4 логических ядра CPU;
- 8 ГБ RAM;
- 2 ГБ свободного диска (плюс место под данные/артефакты);
- OpenGL 3.3+ или DX12/Vulkan для GUI;
- разрешение 1280×800.

Рекомендуется:

- 8+ ядер CPU;
- 16 ГБ RAM (32 ГБ для больших сеток);
- SSD/NVMe;
- GPU с DX12/Vulkan и 8+ ГБ VRAM;
- разрешение 1920×1080+.

### 3.2. GPU

- f32-ядра (решётка, дефекты, визуализация, `|E|`) работают на любом wgpu-адаптере.
- f64-ядра (FEM matvec/CG, Quantum-Poisson) ускоряются только при поддержке `shader-f64`.
  Если расширения нет — CPU-fallback (медленнее).
- UI-набор Quantum-Poisson (`n`, `φ`, `|E|`) требует wgpu-адаптер для `|E|`.
- Нейросети (`burn`) используют wgpu-адаптер; при отсутствии — CPU backend.
- CUDA не обязательна; CUDA-специфичных зависимостей в рантайме нет.
- Для обучения U-Net рекомендуется GPU с 8+ ГБ VRAM; на CPU обучение возможно, но медленное.
- Объёмный рендер (`--features gpu-volume`) требует wgpu.

### 3.3. Диск и данные

- Установка: ~200–400 МБ.
- Сборка `target/`: 5–10 ГБ (первый release-build).
- Рабочие данные: SQLite, Parquet, чекпоинты, PDK и артефакты — зависят от задачи;
  планируйте 5–20 ГБ для активной работы.
- Чекпоинты U-Net и Parquet-решётки могут занимать сотни МБ.

### 3.4. Сеть

- Приложение работает офлайн.
- Jenkins/Nexus/мониторинг — опционально, по `docker-compose.yaml`.
- Для `cargo build` нужен доступ к crates.io (или локальный registry/кэш).

---

## 4. Программные требования

### 4.1. Для пользователя

См. [`ENGINEER_GUIDE.md`](ENGINEER_GUIDE.md).

- Windows: установщик `dist_installer/TSPICE_Laboratory_Setup_0.1.0.exe`.
- Linux: собранный бинарник `tspice_laboratory` и GUI-библиотеки.
- Для проверки сгенерированных моделей — внешний SPICE (ngspice/Xyce/LTspice/Spectre).
- Для PDK/DRC/LVS — целевая EDA (Virtuoso/Tanner), не входит в поставку.

### 4.2. Для разработчика

См. [`documentation/DEVELOPER_GUIDE.md`](documentation/DEVELOPER_GUIDE.md).

- Git.
- Rust stable (edition 2021), `rustup`.
- Windows: Visual Studio Build Tools с «Desktop development with C++» (MSVC linker).
- Linux: `build-essential`, `pkg-config` и GUI-пакеты (см. [`INSTALL.md`](INSTALL.md)).
- Inno Setup 6 — только для Windows-установщика.
- Docker + WSL2 (Windows) — опционально для CI/контейнера.
- Java + PlantUML — опционально для рендера диаграмм.
- Python — не требуется; опционально для анализа экспортированных данных.

### 4.3. Для физика-теоретика/математика

См. [`PHYSICIST_GUIDE.md`](PHYSICIST_GUIDE.md).

- Компилятор Rust и возможность запускать тесты (`cargo test`).
- Python/NumPy/SciPy — опционально для внешней проверки и построения графиков.
- Понимание численных методов (FEM/FVM, CG/Newton, ODE, Монте-Карло).
- Для сравнения с эталоном — измерения, DEVSIM или commercial-TCAD.

### 4.4. Для инженера-микроэлектронщика

См. [`ENGINEER_GUIDE.md`](ENGINEER_GUIDE.md).

- Понимание ВАХ/ВФХ, метрик `VTH/SS/gm/Ion/Ioff/Ron/gds/Cgg`.
- Доступ к измерениям (CSV) и/или эталонному TCAD.
- Внешний SPICE для проверки моделей.
- Для PDK — целевая EDA.

---

## 5. Ограничения среды

- Приложение не является сервером; нет REST API и многопользовательского режима.
- Нет HPC/MPI; размер задач ограничен RAM/VRAM.
- Нет встроенного SPICE-симулятора и адаптеров OpenVAF/ngspice/Micro-Cap.
- Нет foundry-сертифицированных PDK, DRC/LVS и sign-off.
- На headless-машинах без wgpu-адаптера UI-поля Quantum (`|E|`) недоступны;
  заряд можно считать через API на CPU.

---

## 6. Проверка соответствия

```powershell
cargo --version
rustc --version
cargo metadata --no-deps --format-version 1 | Out-Null
cargo test --workspace
```

В приложении: вкладка **Сканер ПК** показывает CPU/RAM/GPU и рекомендации
`compute_control`. Для GPU-проверки используйте **Тест U-Net + PINN на GPU**.
