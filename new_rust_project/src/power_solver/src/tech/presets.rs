//! Пресеты подложек (хранятся в SQLite), операции и маршруты по умолчанию.

use super::model::SubstratePreset;

use std::sync::OnceLock;

use super::store::TechStore;

fn default_catalog() -> &'static [SubstratePreset] {
    static CATALOG: OnceLock<Vec<SubstratePreset>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        TechStore::in_memory()
            .and_then(|store| store.list_substrate_presets())
            .unwrap_or_default()
    })
}

/// Полный справочник пресетов подложек по умолчанию (из SQLite-сида).
pub fn default_substrate_presets() -> Vec<SubstratePreset> {
    default_catalog().to_vec()
}

/// Лестница кремниевых подложек 25–450 мм.
pub fn substrate_presets() -> Vec<SubstratePreset> {
    default_catalog()
        .iter()
        .filter(|p| p.is_silicon)
        .cloned()
        .collect()
}

/// Не кремниевые подложки (SiC, GaAs, InP, сапфир, кварц, алмаз).
pub fn non_silicon_substrates() -> Vec<SubstratePreset> {
    default_catalog()
        .iter()
        .filter(|p| !p.is_silicon)
        .cloned()
        .collect()
}

pub fn substrate_preset(id: &str) -> Option<SubstratePreset> {
    default_catalog().iter().find(|p| p.id == id).cloned()
}

/// Шаблон технологической операции для первичного заполнения БД.
pub struct SeedOperation {
    pub name: &'static str,
    pub category: &'static str,
    pub kind: &'static str,
    pub temperature_c: f64,
    pub duration_min: f64,
    pub dose_cm2: f64,
    pub energy_kev: f64,
    pub notes: &'static str,
}

/// Стандартный производственный цикл кремниевой фабрики:
/// подготовка пластин → термические процессы/осаждение → фотолитография →
/// травление → легирование → отжиг → металлизация → планаризация →
/// сквозная метрология/инспекция → back-end (CP, backgrinding, dicing, упаковка).
pub fn default_operations() -> Vec<SeedOperation> {
    vec![
        // 1. Подготовка пластин
        SeedOperation {
            name: "Химико-механическая очистка (RCA Clean)",
            category: "wafer_prep",
            kind: "cleaning",
            temperature_c: 75.0,
            duration_min: 20.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "SC-1 / SC-2 / Piranha: органика, частицы, следы металлов перед критическим этапом",
        },
        SeedOperation {
            name: "Снятие естественного оксида (HF dip)",
            category: "wafer_prep",
            kind: "hf_dip",
            temperature_c: 25.0,
            duration_min: 2.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Травление тончайшей плёнки SiO2 в парах/растворе HF до атомарно чистого кремния",
        },
        // 2. Термические процессы и осаждение диэлектриков
        SeedOperation {
            name: "Термическое окисление (SiO2, dry O2)",
            category: "thermal_deposition",
            kind: "oxidation",
            temperature_c: 950.0,
            duration_min: 35.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Сверхчистый SiO2 в печах при высокой температуре",
        },
        SeedOperation {
            name: "Осаждение CVD / PECVD / LPCVD (Si3N4, SiO2, low-k)",
            category: "thermal_deposition",
            kind: "cvd",
            temperature_c: 400.0,
            duration_min: 30.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Химическая реакция газов на поверхности пластины",
        },
        SeedOperation {
            name: "Осаждение ALD (High-k HfO2, барьер)",
            category: "thermal_deposition",
            kind: "ald",
            temperature_c: 250.0,
            duration_min: 40.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Послойное выращивание плёнок толщиной в один атомный слой",
        },
        SeedOperation {
            name: "Эпитаксиальное выращивание Si/SiGe",
            category: "thermal_deposition",
            kind: "epitaxy",
            temperature_c: 700.0,
            duration_min: 60.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Напряжённый канал (рост подвижности) и S/D для FinFET и GAAFET",
        },
        // 3. Фотолитография
        SeedOperation {
            name: "Нанесение HMDS и фоторезиста (Spin Coating)",
            category: "photolithography",
            kind: "hmds_coat",
            temperature_c: 90.0,
            duration_min: 10.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Адгезионный слой HMDS + равномерное центрифугирование резиста",
        },
        SeedOperation {
            name: "Предварительная сушка (Soft Bake)",
            category: "photolithography",
            kind: "soft_bake",
            temperature_c: 110.0,
            duration_min: 2.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Удаление растворителей из резиста",
        },
        SeedOperation {
            name: "Экспонирование (DUV 193 нм / EUV 13.5 нм)",
            category: "photolithography",
            kind: "exposure",
            temperature_c: 25.0,
            duration_min: 1.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Иммерсионный DUV-сканер или EUV для критических слоёв",
        },
        SeedOperation {
            name: "Постэкспозиционная термообработка (PEB)",
            category: "photolithography",
            kind: "peb",
            temperature_c: 120.0,
            duration_min: 2.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Стабилизация химических реакций в засвеченных областях (CAR)",
        },
        SeedOperation {
            name: "Проявление (Development)",
            category: "photolithography",
            kind: "development",
            temperature_c: 25.0,
            duration_min: 2.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Вымывание засвеченных (позитив) или незасвеченных (негатив) участков",
        },
        SeedOperation {
            name: "Дубление (Hard Bake)",
            category: "photolithography",
            kind: "hard_bake",
            temperature_c: 130.0,
            duration_min: 3.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Термическое укрепление оставшейся маски перед травлением",
        },
        // 4. Травление и удаление масок
        SeedOperation {
            name: "Сухое плазменное травление (RIE)",
            category: "etch_strip",
            kind: "rie",
            temperature_c: 40.0,
            duration_min: 8.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Анизотропное вытравливание канавок, затворов и via в плазме",
        },
        SeedOperation {
            name: "Атомно-слоевое травление (ALE)",
            category: "etch_strip",
            kind: "ale",
            temperature_c: 35.0,
            duration_min: 6.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Удаление материала с точностью до одного атомного слоя",
        },
        SeedOperation {
            name: "Мокрое химическое травление (Wet Etch)",
            category: "etch_strip",
            kind: "wet_etch",
            temperature_c: 30.0,
            duration_min: 5.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Изотропное удаление слоёв в жидких реактивах с высокой селективностью",
        },
        SeedOperation {
            name: "Снятие фоторезиста (Ashing / Stripping)",
            category: "etch_strip",
            kind: "ashing",
            temperature_c: 60.0,
            duration_min: 10.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Выжигание остатков полимерной маски в кислородной плазме + отмывка",
        },
        // 5. Легирование
        SeedOperation {
            name: "Ионная имплантация B / P / As",
            category: "doping",
            kind: "implant",
            temperature_c: 25.0,
            duration_min: 12.0,
            dose_cm2: 5.0e15,
            energy_kev: 30.0,
            notes: "Бор (p-тип), фосфор/мышьяк (n-тип); self-aligned S/D и LDD",
        },
        SeedOperation {
            name: "Плазменное легирование (PLAD)",
            category: "doping",
            kind: "plad",
            temperature_c: 25.0,
            duration_min: 4.0,
            dose_cm2: 1.0e15,
            energy_kev: 2.0,
            notes: "Сверхмелкое легирование рёбер FinFET и нанолистов GAA",
        },
        // 6. Термический отжиг
        SeedOperation {
            name: "Быстрый термический отжиг (RTA / Spike Anneal)",
            category: "anneal",
            kind: "rta",
            temperature_c: 1020.0,
            duration_min: 1.5,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Активация примесей и залечивание дефектов решётки после имплантации",
        },
        SeedOperation {
            name: "Лазерный отжиг (Laser Spike Anneal)",
            category: "anneal",
            kind: "laser_anneal",
            temperature_c: 1200.0,
            duration_min: 0.01,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Микросекундный нагрев приповерхностного слоя, подавление диффузии примесей",
        },
        // 7. Металлизация
        SeedOperation {
            name: "PVD / магнетронное распыление (Ta/TaN/TiN + Cu seed)",
            category: "metallization",
            kind: "pvd",
            temperature_c: 250.0,
            duration_min: 20.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Барьерные и затравочные слои для Damascene",
        },
        SeedOperation {
            name: "Электрохимическое осаждение (ECD / гальваника)",
            category: "metallization",
            kind: "ecd",
            temperature_c: 25.0,
            duration_min: 45.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Заполнение медью/кобальтом траншей и контактов, Damascene / Dual-Damascene",
        },
        SeedOperation {
            name: "Силицидирование (Salicide NiSi / TiSi2)",
            category: "metallization",
            kind: "salicide",
            temperature_c: 450.0,
            duration_min: 5.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Снижение контактного сопротивления S/D и затвора",
        },
        // 8. Планаризация
        SeedOperation {
            name: "Химико-механическая полировка (CMP)",
            category: "planarization",
            kind: "cmp",
            temperature_c: 25.0,
            duration_min: 10.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Выравнивание поверхности slurry + полировальник, нанометровая плоскостность под литографию",
        },
        // Сквозные операции и пассивация
        SeedOperation {
            name: "Метрология (CD-SEM, эллипсометрия, Overlay)",
            category: "metrology_inspection",
            kind: "metrology",
            temperature_c: 25.0,
            duration_min: 5.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Критические размеры, толщина плёнок, точность совмещения слоёв",
        },
        SeedOperation {
            name: "Инспекция дефектов (оптика / электронно-лучевое сканирование)",
            category: "metrology_inspection",
            kind: "inspection",
            temperature_c: 25.0,
            duration_min: 5.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Поиск микрочастиц, замыканий и разрывов",
        },
        SeedOperation {
            name: "Пассивация Si3N4 и вскрытие контактных площадок",
            category: "thermal_deposition",
            kind: "passivation",
            temperature_c: 350.0,
            duration_min: 20.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "PECVD Si3N4, pad opening",
        },
        SeedOperation {
            name: "Электрический контроль параметров (E-test)",
            category: "metrology_inspection",
            kind: "etest",
            temperature_c: 25.0,
            duration_min: 5.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Замер Vth, Ion, Ioff, RDS(on) на тестовых структурах",
        },
        // Back-end / Packaging
        SeedOperation {
            name: "Тестирование на пластине (Wafer Probing / CP)",
            category: "back_end",
            kind: "wafer_probe",
            temperature_c: 25.0,
            duration_min: 30.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Проверка каждого кристалла зондовой станцией и отбраковка неисправных",
        },
        SeedOperation {
            name: "Утонение пластины (Backgrinding)",
            category: "back_end",
            kind: "backgrinding",
            temperature_c: 25.0,
            duration_min: 15.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Шлифовка обратной стороны кремниевой подложки до десятков микрометров",
        },
        SeedOperation {
            name: "Резка пластины на кристаллы (Dicing)",
            category: "back_end",
            kind: "dicing",
            temperature_c: 25.0,
            duration_min: 20.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Разделение пластины алмазным диском, лазером или плазмой",
        },
        SeedOperation {
            name: "Корпусирование (CoWoS / InFO / SoIC) и финальный тест (FT)",
            category: "back_end",
            kind: "packaging",
            temperature_c: 180.0,
            duration_min: 120.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Разварка выводов, Flip-Chip, 2.5D/3D-интеграция и финальное тестирование",
        },
        // Обобщённые операции для остальных семейств (FD-SOI, TFET, HEMT, мемристоры, CAD)
        SeedOperation {
            name: "Осаждение (общее, материалы под семейство)",
            category: "thermal_deposition",
            kind: "deposition",
            temperature_c: 400.0,
            duration_min: 30.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Осаждение слоя с выбором материала под тип прибора (III-V, оксид, золь-гель), duration_min задаёт рост",
        },
        SeedOperation {
            name: "Фотолитография (общая)",
            category: "photolithography",
            kind: "photolithography",
            temperature_c: 25.0,
            duration_min: 20.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Полный литографический цикл одним шагом, duration_min задаёт уход CD",
        },
        SeedOperation {
            name: "Травление (общее)",
            category: "etch_strip",
            kind: "etch",
            temperature_c: 25.0,
            duration_min: 40.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Травление без уточнения механизма; CD уменьшается тем сильнее, чем длиннее шаг",
        },
        SeedOperation {
            name: "Отжиг (общий)",
            category: "anneal",
            kind: "anneal",
            temperature_c: 900.0,
            duration_min: 30.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Термообработка с активацией примесей и диффузией по Аррениусу",
        },
        SeedOperation {
            name: "Металлизация (общая)",
            category: "metallization",
            kind: "metallization",
            temperature_c: 250.0,
            duration_min: 40.0,
            dose_cm2: 0.0,
            energy_kev: 0.0,
            notes: "Формирование контактов и межсоединений под конкретное семейство",
        },
    ]
}

/// Шаблон дополнительного маршрута для семейств, не привязанных к типоразмеру подложки.
pub struct SeedRoute {
    pub name: &'static str,
    pub substrate_size_id: &'static str,
    pub device_kind: &'static str,
    pub wafer_count: i64,
    pub description: &'static str,
}

/// Маршруты для всех 10 семейств приборов из ТЗ.
pub fn extra_device_routes() -> &'static [SeedRoute] {
    &[
        SeedRoute {
            name: "Маршрут FD-SOI (4″ Si + BOX)",
            substrate_size_id: "si100",
            device_kind: "fd_soi",
            wafer_count: 25,
            description: "Кремний на изоляторе: 100 мм, 0.35 мкм FD-SOI",
        },
        SeedRoute {
            name: "Маршрут TFET (12″ Si)",
            substrate_size_id: "si300",
            device_kind: "tfet",
            wafer_count: 25,
            description: "Туннельный полевой транзистор на 300 мм пластине",
        },
        SeedRoute {
            name: "Маршрут HEMT (6″ Si III-V)",
            substrate_size_id: "si150",
            device_kind: "hemt",
            wafer_count: 25,
            description: "HEMT на гетероструктуре GaN/AlGaN на 150 мм подложке",
        },
        SeedRoute {
            name: "Маршрут мемристора (2″ Si)",
            substrate_size_id: "si50",
            device_kind: "memristor",
            wafer_count: 25,
            description: "Мемристор MIM с активным золь-гель слоем на 50 мм пластине",
        },
        SeedRoute {
            name: "Маршрут мемтранзистора (4″ Si)",
            substrate_size_id: "si100",
            device_kind: "memtransistor",
            wafer_count: 25,
            description: "Мемтранзистор с релаксацией состояния на 100 мм пластине",
        },
        SeedRoute {
            name: "Маршрут CAD-прибора (12″ Si)",
            substrate_size_id: "si300",
            device_kind: "cad_custom",
            wafer_count: 25,
            description: "Пользовательская 3D-структура из импортированного STL на 300 мм пластине",
        },
    ]
}

/// Шаг рецепта не кремниевого маршрута (с привязкой к материалу из каталога).
pub struct RecipeStep {
    pub name: &'static str,
    pub category: &'static str,
    pub kind: &'static str,
    pub temperature_c: f64,
    pub duration_min: f64,
    pub dose_cm2: f64,
    pub energy_kev: f64,
    pub material_slug: &'static str,
    pub notes: &'static str,
}

/// Готовый рецепт маршрута под конкретную технологию (SiC, GaN, GaAs, InP, ...).
pub struct ProcessRecipe {
    pub name: &'static str,
    pub substrate_size_id: &'static str,
    pub device_kind: &'static str,
    pub wafer_count: i64,
    pub description: &'static str,
    pub steps: Vec<RecipeStep>,
}

const fn rs(
    name: &'static str,
    category: &'static str,
    kind: &'static str,
    temperature_c: f64,
    duration_min: f64,
    dose_cm2: f64,
    energy_kev: f64,
    material_slug: &'static str,
    notes: &'static str,
) -> RecipeStep {
    RecipeStep {
        name,
        category,
        kind,
        temperature_c,
        duration_min,
        dose_cm2,
        energy_kev,
        material_slug,
        notes,
    }
}

/// Известные в индустрии не кремниевые технологические маршруты.
pub fn process_recipes() -> Vec<ProcessRecipe> {
    vec![
        ProcessRecipe {
            name: "Маршрут 4H-SiC power MOSFET (6″ SiC)",
            substrate_size_id: "sic150",
            device_kind: "planar_mosfet",
            wafer_count: 25,
            description: "Карбид кремния 4H-SiC: эпитаксия, имплантация, активация 1650 °C, затворное окисление, Ni-контакты (аналог технологии Wolfspeed/Cree)",
            steps: vec![
                rs("SiC: RCA-очистка подложки 4H-SiC", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "sic_4h", "Удаление органики и металлов с SiC"),
                rs("SiC: эпитаксия 4H-SiC (CVD, 1550 °C)", "thermal_deposition", "epitaxy", 1550.0, 60.0, 0.0, 0.0, "sic_4h", "Дрейфовый слой n- 4H-SiC (10 мкм)"),
                rs("SiC: жертвенное окисление (1100 °C, dry O2)", "thermal_deposition", "oxidation", 1100.0, 40.0, 0.0, 0.0, "sio2", "Жертвенный SiO2 для снятия повреждённого слоя"),
                rs("SiC: HF dip жертвенного оксида", "wafer_prep", "hf_dip", 25.0, 5.0, 0.0, 0.0, "sio2", "Снятие жертвенного оксида"),
                rs("SiC: имплантация Al (p-well) 30 кэВ", "doping", "implant", 25.0, 10.0, 2.0e13, 30.0, "sic_4h", "Формирование p-body алюминием"),
                rs("SiC: имплантация N (n+ source) 40 кэВ", "doping", "implant", 25.0, 10.0, 8.0e14, 40.0, "sic_4h", "Сильнолегированный исток N"),
                rs("SiC: высокотемпературный отжиг активации (1650 °C, Ar)", "anneal", "anneal", 1650.0, 15.0, 0.0, 0.0, "sic_4h", "Активация примесей в SiC при 1650 °C"),
                rs("SiC: термическое окисление затвора (1200 °C, dry O2)", "thermal_deposition", "oxidation", 1200.0, 120.0, 0.0, 0.0, "sio2", "Затворный SiO2 ~50 нм"),
                rs("SiC: NO-отжиг границы SiC/SiO2 (1200 °C)", "anneal", "anneal", 1200.0, 30.0, 0.0, 0.0, "sio2", "Снижение плотности интерфейсных состояний в NO"),
                rs("SiC: осаждение поли-Si затвора (CVD 620 °C)", "thermal_deposition", "cvd", 620.0, 45.0, 0.0, 0.0, "si", "Поликремниевый затвор"),
                rs("SiC: фотолитография затвора", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска затвора"),
                rs("SiC: RIE затвора (SF6/O2)", "etch_strip", "rie", 25.0, 10.0, 0.0, 0.0, "si", "Анизотропное травление поли-Si"),
                rs("SiC: ALD Al2O3 пассивация (250 °C)", "thermal_deposition", "ald", 250.0, 30.0, 0.0, 0.0, "al2o3", "Пассивация Al2O3"),
                rs("SiC: PECVD Si3N4 пассивация (350 °C)", "thermal_deposition", "cvd", 350.0, 20.0, 0.0, 0.0, "si3n4", "Межслойный Si3N4"),
                rs("SiC: омические контакты Ni/Ti/Ni + RTA 950 °C", "metallization", "salicide", 950.0, 2.0, 0.0, 0.0, "ni_sic", "Силицидирование Ni на SiC"),
                rs("SiC: PVD Ti/Al металлизация", "metallization", "pvd", 250.0, 30.0, 0.0, 0.0, "al", "Силовая металлизация"),
                rs("SiC: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка кристаллов"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут GaN-on-SiC RF HEMT (4″ SiC)",
            substrate_size_id: "gansic100",
            device_kind: "hemt",
            wafer_count: 25,
            description: "MOCVD AlN/GaN/AlGaN на 4H-SiC: mesa-isolation, омические Ti/Al/Ni/Au 850 °C, Ni/Au затвор, SiN пассивация (аналог Qorvo/Wolfspeed GaN RF)",
            steps: vec![
                rs("GaN-SiC: очистка подложки SiC", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "sic_4h", "Подготовка SiC подложки"),
                rs("GaN-SiC: MOCVD AlN нуклеация (1100 °C)", "thermal_deposition", "epitaxy", 1100.0, 30.0, 0.0, 0.0, "algan", "Нуклеационный слой AlN"),
                rs("GaN-SiC: MOCVD GaN канал (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 90.0, 0.0, 0.0, "gan", "Буфер/канал GaN 1.5 мкм"),
                rs("GaN-SiC: MOCVD AlGaN барьер (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 30.0, 0.0, 0.0, "algan", "Барьер Al0.25Ga0.75N 25 нм"),
                rs("GaN-SiC: ALD Al2O3 пассивация (250 °C)", "thermal_deposition", "ald", 250.0, 25.0, 0.0, 0.0, "al2o3", "Пассивация поверхности"),
                rs("GaN-SiC: фотолитография омических окон", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска исток/сток"),
                rs("GaN-SiC: RIE mesa-isolation (Cl2/BCl3)", "etch_strip", "rie", 25.0, 5.0, 0.0, 0.0, "gan", "Меза-изоляция"),
                rs("GaN-SiC: PVD Ti/Al/Ni/Au омические контакты", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "tial_ni_au", "Омические контакты Ti/Al/Ni/Au"),
                rs("GaN-SiC: RTA омических контактов (850 °C, N2)", "anneal", "anneal", 850.0, 1.0, 0.0, 0.0, "tial_ni_au", "Сплавление омических контактов"),
                rs("GaN-SiC: PVD Ni/Au затвор (T-затвор)", "metallization", "pvd", 250.0, 20.0, 0.0, 0.0, "tin", "Затвор Шоттки Ni/Au"),
                rs("GaN-SiC: PECVD SiN пассивация (300 °C)", "thermal_deposition", "cvd", 300.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация SiN"),
                rs("GaN-SiC: утонение SiC Backgrinding", "back_end", "backgrinding", 25.0, 20.0, 0.0, 0.0, "sic_4h", "Шлифовка SiC до 100 мкм"),
                rs("GaN-SiC: Dicing", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "sic_4h", "Резка пластины"),
                rs("GaN-SiC: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка и финальный тест"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут GaN-on-Si power HEMT (8″ Si)",
            substrate_size_id: "gansi200",
            device_kind: "hemt",
            wafer_count: 25,
            description: "GaN-on-Si (111) 200 мм: MOCVD AlN/AlGaN буфер, GaN канал, Ti/Al омические контакты, SiN пассивация (аналог Infineon CoolGaN / EPC)",
            steps: vec![
                rs("GaN-Si: RCA-очистка Si (111)", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "si", "Подготовка Si(111)"),
                rs("GaN-Si: MOCVD AlN/AlGaN буфер (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 60.0, 0.0, 0.0, "algan", "Компенсированный буфер AlGaN"),
                rs("GaN-Si: MOCVD GaN канал (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 90.0, 0.0, 0.0, "gan", "Канал GaN"),
                rs("GaN-Si: MOCVD AlGaN барьер (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 30.0, 0.0, 0.0, "algan", "Барьер AlGaN"),
                rs("GaN-Si: фотолитография", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска"),
                rs("GaN-Si: RIE mesa (Cl2/BCl3)", "etch_strip", "rie", 25.0, 5.0, 0.0, 0.0, "gan", "Меза-изоляция"),
                rs("GaN-Si: PVD Ti/Al/Ni/Au омические", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "tial_ni_au", "Омические контакты"),
                rs("GaN-Si: RTA 850 °C омических", "anneal", "anneal", 850.0, 1.0, 0.0, 0.0, "tial_ni_au", "Оплавление контактов"),
                rs("GaN-Si: PECVD Si3N4 пассивация (350 °C)", "thermal_deposition", "cvd", 350.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация"),
                rs("GaN-Si: PVD затвор Ni/Au", "metallization", "pvd", 250.0, 20.0, 0.0, 0.0, "tin", "Затвор"),
                rs("GaN-Si: CMP финишная планаризация", "planarization", "cmp", 25.0, 20.0, 0.0, 0.0, "si3n4", "Планаризация"),
                rs("GaN-Si: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка кристаллов"),
                rs("GaN-Si: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "si", "Резка"),
                rs("GaN-Si: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут GaAs RF pHEMT/MESFET (4″ GaAs)",
            substrate_size_id: "gaas100",
            device_kind: "hemt",
            wafer_count: 25,
            description: "GaAs LEC: MBE/MOCVD AlGaAs/GaAs, ионная изоляция, AuGe/Ni/Au омические 420 °C, затвор Ti/Pt/Au, SiN пассивация",
            steps: vec![
                rs("GaAs: очистка подложки GaAs", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "gaas", "Подготовка GaAs"),
                rs("GaAs: MBE эпитаксия AlGaAs/GaAs (600 °C)", "thermal_deposition", "epitaxy", 600.0, 60.0, 0.0, 0.0, "gaas", "Гетероструктура pHEMT"),
                rs("GaAs: имплантация изоляции (H/He, 50 кэВ)", "doping", "implant", 25.0, 5.0, 1.0e13, 50.0, "gaas", "Ионная изоляция mesa"),
                rs("GaAs: фотолитография омических", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска исток/сток"),
                rs("GaAs: RIE травление окна", "etch_strip", "rie", 25.0, 5.0, 0.0, 0.0, "gaas", "Вскрытие n+ слоя"),
                rs("GaAs: PVD AuGe/Ni/Au омические", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "nige_au", "Омические контакты AuGe/Ni/Au"),
                rs("GaAs: RTA омических (420 °C)", "anneal", "anneal", 420.0, 5.0, 0.0, 0.0, "nige_au", "Сплавление контактов"),
                rs("GaAs: фотолитография затвора", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска затвора 0.1 мкм"),
                rs("GaAs: PVD Ti/Pt/Au затвор", "metallization", "pvd", 250.0, 20.0, 0.0, 0.0, "al", "Затвор Шоттки Ti/Pt/Au"),
                rs("GaAs: PECVD Si3N4 пассивация (300 °C)", "thermal_deposition", "cvd", 300.0, 20.0, 0.0, 0.0, "si3n4", "Защита поверхности"),
                rs("GaAs: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка кристаллов"),
                rs("GaAs: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "gaas", "Резка"),
                rs("GaAs: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут InP HBT/фотоника (4″ InP)",
            substrate_size_id: "inp100",
            device_kind: "hemt",
            wafer_count: 25,
            description: "InP HBT: MOCVD InP коллектор / InGaAs база / InP эмиттер, имплантация Be, меза wet etch, Ti/Pt/Au контакты",
            steps: vec![
                rs("InP: очистка подложки InP", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "inp", "Подготовка InP"),
                rs("InP: MOCVD коллектор InP (650 °C)", "thermal_deposition", "epitaxy", 650.0, 60.0, 0.0, 0.0, "inp", "Коллектор n-InP"),
                rs("InP: MOCVD база InGaAs (600 °C)", "thermal_deposition", "epitaxy", 600.0, 45.0, 0.0, 0.0, "inge_as", "База p-InGaAs"),
                rs("InP: MOCVD эмиттер InP (650 °C)", "thermal_deposition", "epitaxy", 650.0, 45.0, 0.0, 0.0, "inp", "Эмиттер n-InP"),
                rs("InP: имплантация Be (база, 40 кэВ)", "doping", "implant", 25.0, 5.0, 1.0e14, 40.0, "inp", "Легирование базы"),
                rs("InP: RTA активация (600 °C)", "anneal", "anneal", 600.0, 5.0, 0.0, 0.0, "inp", "Активация примесей"),
                rs("InP: фотолитография эмиттера", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска эмиттера"),
                rs("InP: Wet Etch меза (HCl/H3PO4)", "etch_strip", "wet_etch", 25.0, 10.0, 0.0, 0.0, "inp", "Формирование меза-структуры"),
                rs("InP: PVD Ti/Pt/Au контакты", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "al", "Контакты p- и n-областей"),
                rs("InP: PECVD Si3N4 пассивация (250 °C)", "thermal_deposition", "cvd", 250.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация"),
                rs("InP: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка кристаллов"),
                rs("InP: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "inp", "Резка"),
                rs("InP: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут Ge-on-Si фотодетектор (8″ Si)",
            substrate_size_id: "gainsi200",
            device_kind: "cad_custom",
            wafer_count: 25,
            description: "Интегрированный Ge-on-Si фотодетектор: Si буфер, селективная эпитаксия Ge 400 °C, имплантация B, RTA, меза, Al-контакты",
            steps: vec![
                rs("GeSi: RCA-очистка Si", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "si", "Очистка"),
                rs("GeSi: HF dip", "wafer_prep", "hf_dip", 25.0, 5.0, 0.0, 0.0, "sio2", "Снятие оксида"),
                rs("GeSi: эпитаксия Si буфера (800 °C)", "thermal_deposition", "epitaxy", 800.0, 30.0, 0.0, 0.0, "si", "Буфер Si"),
                rs("GeSi: эпитаксия Ge (400 °C, UHV-CVD)", "thermal_deposition", "epitaxy", 400.0, 60.0, 0.0, 0.0, "ge", "Абсорбирующий слой Ge"),
                rs("GeSi: имплантация B (p+, 20 кэВ)", "doping", "implant", 25.0, 5.0, 2.0e14, 20.0, "ge", "p+ контакт Ge"),
                rs("GeSi: RTA активация (700 °C)", "anneal", "anneal", 700.0, 1.0, 0.0, 0.0, "ge", "Активация"),
                rs("GeSi: фотолитография меза", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска меза"),
                rs("GeSi: RIE меза Ge", "etch_strip", "rie", 25.0, 5.0, 0.0, 0.0, "ge", "Формирование меза"),
                rs("GeSi: PVD Al контакты", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "al", "Контакты Al"),
                rs("GeSi: PECVD Si3N4 пассивация (300 °C)", "thermal_deposition", "cvd", 300.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация"),
                rs("GeSi: CMP планаризация", "planarization", "cmp", 25.0, 20.0, 0.0, 0.0, "si3n4", "Финишная планаризация"),
                rs("GeSi: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка"),
                rs("GeSi: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "si", "Резка"),
                rs("GeSi: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут GaN LED на сапфире (2″)",
            substrate_size_id: "sapphire50",
            device_kind: "cad_custom",
            wafer_count: 25,
            description: "Светодиодная гетероструктура AlN/GaN/InGaN MQW/p-GaN на сапфире, активация p-GaN, меза, ITO, Cr/Au пады (аналог Nichia)",
            steps: vec![
                rs("LED: очистка сапфира", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "sapphire", "Подготовка сапфира"),
                rs("LED: MOCVD AlN/GaN буфер (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 30.0, 0.0, 0.0, "algan", "Нуклеация"),
                rs("LED: MOCVD n-GaN (1050 °C)", "thermal_deposition", "epitaxy", 1050.0, 90.0, 0.0, 0.0, "gan", "n-GaN"),
                rs("LED: MOCVD InGaN/GaN MQW (750 °C)", "thermal_deposition", "epitaxy", 750.0, 60.0, 0.0, 0.0, "gan", "Квантовые ямы"),
                rs("LED: MOCVD p-GaN (950 °C)", "thermal_deposition", "epitaxy", 950.0, 45.0, 0.0, 0.0, "gan", "p-GaN"),
                rs("LED: активация p-GaN (700 °C, N2)", "anneal", "anneal", 700.0, 15.0, 0.0, 0.0, "gan", "Активация Mg"),
                rs("LED: фотолитография меза", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска меза"),
                rs("LED: RIE меза до n-GaN", "etch_strip", "rie", 25.0, 10.0, 0.0, 0.0, "gan", "Стравливание до n-GaN"),
                rs("LED: PVD ITO + Cr/Au пады", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "al", "Прозрачный электрод и пады"),
                rs("LED: PECVD Si3N4 пассивация (300 °C)", "thermal_deposition", "cvd", 300.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация"),
                rs("LED: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка кристаллов"),
                rs("LED: Backgrinding сапфира", "back_end", "backgrinding", 25.0, 20.0, 0.0, 0.0, "sapphire", "Утонение сапфира"),
                rs("LED: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "sapphire", "Резка"),
                rs("LED: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут стеклянного интерпозера / MEMS (4″ кварц)",
            substrate_size_id: "glass100",
            device_kind: "cad_custom",
            wafer_count: 25,
            description: "Плавленый кварц: травление TSV/каналов в HF, PVD Ti/Cu, ECD Cu RDL, CMP, пассивация — низкотемпературный цикл (≤250 °C)",
            steps: vec![
                rs("Стекло: очистка кварцевой пластины", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "fused_silica", "Очистка кварца"),
                rs("Стекло: фотолитография TSV/каналов", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска"),
                rs("Стекло: Wet Etch в HF (TSV)", "etch_strip", "wet_etch", 25.0, 40.0, 0.0, 0.0, "fused_silica", "Изотропное травление кварца"),
                rs("Стекло: Ashing резиста", "etch_strip", "ashing", 25.0, 10.0, 0.0, 0.0, "photoresist", "Удаление маски"),
                rs("Стекло: PVD Ti/Cu барьер/затравка", "metallization", "pvd", 250.0, 30.0, 0.0, 0.0, "cu", "Барьер Ti и seed Cu"),
                rs("Стекло: ECD гальваника Cu (TSV fill)", "metallization", "ecd", 25.0, 60.0, 0.0, 0.0, "cu", "Заполнение TSV медью"),
                rs("Стекло: CMP меди", "planarization", "cmp", 25.0, 30.0, 0.0, 0.0, "cu", "Удаление избытка Cu"),
                rs("Стекло: фотолитография RDL", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска RDL"),
                rs("Стекло: ECD Cu RDL", "metallization", "ecd", 25.0, 45.0, 0.0, 0.0, "cu", "Медные линии RDL"),
                rs("Стекло: PECVD Si3N4 пассивация (250 °C)", "thermal_deposition", "cvd", 250.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация"),
                rs("Стекло: Wet Etch вскрытия падов", "etch_strip", "wet_etch", 25.0, 10.0, 0.0, 0.0, "si3n4", "Вскрытие контактных площадок"),
                rs("Стекло: ECD Ni/Au пады", "metallization", "ecd", 25.0, 20.0, 0.0, 0.0, "al", "Финальные пады"),
                rs("Стекло: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка"),
                rs("Стекло: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "fused_silica", "Резка"),
                rs("Стекло: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
        ProcessRecipe {
            name: "Маршрут CVD-алмазного прибора (1″ proto)",
            substrate_size_id: "diamond25",
            device_kind: "cad_custom",
            wafer_count: 10,
            description: "Алмаз: MPCVD эпитаксия, имплантация B, отжиг 1450 °C, O2-плазма травление, Ti/Pt/Au контакты (лабораторный прототип)",
            steps: vec![
                rs("Алмаз: очистка подложки", "wafer_prep", "cleaning", 25.0, 15.0, 0.0, 0.0, "diamond", "Кислотная очистка алмаза"),
                rs("Алмаз: MPCVD эпитаксия слоя (900 °C)", "thermal_deposition", "epitaxy", 900.0, 120.0, 0.0, 0.0, "diamond", "Рост CVD-алмаза"),
                rs("Алмаз: имплантация B (60 кэВ)", "doping", "implant", 25.0, 10.0, 1.0e14, 60.0, "diamond", "p-легирование бором"),
                rs("Алмаз: отжиг активации (1450 °C, H2)", "anneal", "anneal", 1450.0, 10.0, 0.0, 0.0, "diamond", "Активация бора"),
                rs("Алмаз: фотолитография", "photolithography", "photolithography", 25.0, 20.0, 0.0, 0.0, "photoresist", "Маска"),
                rs("Алмаз: RIE O2-плазма", "etch_strip", "rie", 25.0, 15.0, 0.0, 0.0, "diamond", "Травление алмаза"),
                rs("Алмаз: PVD Ti/Pt/Au контакты", "metallization", "pvd", 250.0, 25.0, 0.0, 0.0, "al", "Контакты"),
                rs("Алмаз: PECVD Si3N4 пассивация (300 °C)", "thermal_deposition", "cvd", 300.0, 20.0, 0.0, 0.0, "si3n4", "Пассивация"),
                rs("Алмаз: Wafer probing (CP)", "back_end", "wafer_probe", 25.0, 30.0, 0.0, 0.0, "photoresist", "Проверка"),
                rs("Алмаз: Dicing + Packaging", "back_end", "dicing", 25.0, 20.0, 0.0, 0.0, "diamond", "Резка"),
                rs("Алмаз: Корпусирование + FT", "back_end", "packaging", 180.0, 120.0, 0.0, 0.0, "al", "Упаковка"),
            ],
        },
    ]
}
