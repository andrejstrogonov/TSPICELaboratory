# Учебные данные

Все файлы в этом каталоге **синтетические** и предназначены только для проверки
форматов, парсера и сценариев интерфейса. Это не измерения реального прибора и не
откалиброванные TCAD-данные.

## Состав

| Файл | Тип | Назначение |
|---|---|---|
| `idvg_vd_005.csv` | Id–Vg | передаточная кривая при `Vd = 0.05 В` |
| `idvg_vd_080.csv` | Id–Vg | передаточная кривая при `Vd = 0.8 В` |
| `idvd_vg_080.csv` | Id–Vd | выходная кривая при `Vg = 0.8 В` |
| `cv_sweep.csv` | C–V | учебная оценка `Cgg/CGSO/CGDO` |
| `fd_soi_idvg.csv` | Id–Vg | FD-SOI |
| `finfet_idvg.csv` | Id–Vg | FinFET |
| `gaa_nanosheet_idvg.csv` | Id–Vg | GAA nanosheet |
| `gaa_nanowire_idvg.csv` | Id–Vg | GAA nanowire |
| `tfet_idvg.csv` | Id–Vg | TFET |
| `hemt_idvg.csv` | Id–Vg | HEMT |
| `silvaco_idvg.log` | Id–Vg | Silvaco-подобный табличный лог |
| `silvaco_igvg.log` | Ig–Vg | ток затвора |
| `silvaco_cv.log` | C–V | ёмкость |
| `bjt_gummel.log` | Gummel | BJT |
| `ac_gains.log` | AC | `H21`/`U`/S/Y/Z-параметры |
| `transient_switching.log` | Transient | переключение |
| `gate_charge.log` | Gate charge | `Qg = ∫Ig dt` |
| `example_transistor_channel.stl` | STL | простой ASCII-канал для API `load_stl` |
| `example_transistor_channel.json` | JSON | параметры CAD-примера для API |

## Форматы и единицы

- напряжение — В;
- ток — А;
- ёмкость — Ф;
- время — с;
- частота — Гц;
- заголовок обязателен; разделители `,`, `;`, табуляция или пробелы.

Распознаются псевдонимы колонок: `Vgs→vg`, `Vds→vd`, `Ids→id`, `Cgg/capacitance→cgg`,
`Frequency→freq`, `time/t→time`, `Ig→ig`.

## Как использовать

В текущей сборке UI:

1. Откройте вкладку **Лаборатория**.
2. В блоке «Данные измерений» укажите путь к файлу.
3. Нажмите **Импорт CSV** — приложение прочитает файл и покажет тип кривой и число точек.

Импорт является диагностическим: внешняя кривая не добавляется в набор графиков.
Для расчётов используются кривые, построенные решателями (A-3/S10/A-4).

STL и JSON-параметры CAD доступны через API домена:
`tspice_solver::load_stl` и `tspice_solver::load_cad_device_model`. UI-диалог импорта
CAD в текущей сборке не подключён.

## Ожидаемые метрики

Для учебных MOS-кривых заложены `VTH0 ≈ 0.42 В`, `U0 ≈ 320 см²/(В·с)`,
`NFACTOR ≈ 1.45`, `tox = 5 нм`, `L = 0.18 мкм`, `T = 300 К`. Совпадение оценок
экстрактора с этими значениями подтверждает работоспособность конвейера, но не
физическую точность модели.
