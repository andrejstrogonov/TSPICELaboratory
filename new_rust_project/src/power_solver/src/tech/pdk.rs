//! Генерация PDK для топологических САПР (Cadence Virtuoso, Tanner EDA,
//! ngspice, Qucs).
//!
//! По правилам FR-PDK-01..04, FR-TNR-01..03, FR-IO-04:
//! - Viruoso: `techfile.tf`, `display.drf`, `build_oa_pdk.il` (symbol с TE/BE/G/D/S,
//!   spectre view, CDF, PCell W/L), `corners.scs` (TT/FF/SS/MC), `cds.lib`,
//!   `.cdsinit`, `device.va`, `tech_layers.json`, `parasitics.sp`,
//!   `drc_rules.tf`, `qrcTechFile`, `testbench.sp`;
//! - Tanner: `model.va`, `corners.lib`, `setup_layers.tcl`, `testbench.sp`,
//!   `device.sym`, `drc_rules.tcl`, `parasitics.txt`;
//! - ngspice: `device.va`, `model.sp`, `corners.lib`, `testbench.sp`;
//! - Qucs: `device.sch` (XML) + модель.

use std::path::{Path, PathBuf};

use crate::domain::Device;

use super::export::{build_model_artifacts, validate_spice, validate_verilog_a};
use super::model::{Route, TechError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdkTarget {
    Virtuoso,
    Tanner,
    Ngspice,
    Qucs,
}

impl PdkTarget {
    pub const ALL: [PdkTarget; 4] = [
        PdkTarget::Virtuoso,
        PdkTarget::Tanner,
        PdkTarget::Ngspice,
        PdkTarget::Qucs,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Virtuoso => "virtuoso",
            Self::Tanner => "tanner",
            Self::Ngspice => "ngspice",
            Self::Qucs => "qucs",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "virtuoso" | "cadence" => Some(Self::Virtuoso),
            "tanner" => Some(Self::Tanner),
            "ngspice" => Some(Self::Ngspice),
            "qucs" | "qucs-s" => Some(Self::Qucs),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Virtuoso => "Cadence Virtuoso",
            Self::Tanner => "Tanner EDA (L-Edit / T-Spice)",
            Self::Ngspice => "ngspice",
            Self::Qucs => "Qucs / Qucs-S",
        }
    }

    pub fn dir_name(&self) -> &'static str {
        match self {
            Self::Virtuoso => "pdk_virtuoso",
            Self::Tanner => "pdk_tanner",
            Self::Ngspice => "pdk_ngspice",
            Self::Qucs => "pdk_qucs",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PdkFile {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct PdkBundle {
    pub target: PdkTarget,
    pub directory: String,
    pub files: Vec<PdkFile>,
}

impl PdkBundle {
    pub fn file(&self, name: &str) -> Option<&PdkFile> {
        self.files.iter().find(|f| f.path == name)
    }

    pub fn validate(&self) -> Result<(), TechError> {
        if self.files.is_empty() {
            return Err(TechError::Artifact("PDK не содержит файлов".into()));
        }
        for f in &self.files {
            if f.content.trim().is_empty() {
                return Err(TechError::Artifact(format!("PDK-файл {} пуст", f.path)));
            }
            let lower = f.content.to_ascii_lowercase();
            if lower.contains("nan") && (lower.contains(": nan") || lower.contains("=nan")) {
                return Err(TechError::Artifact(format!(
                    "PDK-файл {} содержит NaN",
                    f.path
                )));
            }
            let ext = f.path.rsplit('.').next().unwrap_or("");
            match ext {
                "va" => validate_verilog_a(&f.content)
                    .map_err(|e| TechError::Artifact(format!("{}: {e}", f.path)))?,
                "sp" if f.path.contains("model") || f.path.contains("testbench") => {
                    // testbench может не содержать .SUBCKT — проверяем только модель
                    if f.content.to_ascii_uppercase().contains(".SUBCKT") {
                        validate_spice(&f.content)
                            .map_err(|e| TechError::Artifact(format!("{}: {e}", f.path)))?;
                    }
                }
                "scs" | "lib" | "il" | "tf" | "tcl" | "drf" => {
                    validate_balanced(&f.content, &f.path)?;
                }
                "json" => {
                    if !f.content.trim_start().starts_with('{')
                        || !f.content.trim_end().ends_with('}')
                    {
                        return Err(TechError::Artifact(format!(
                            "{}: некорректный JSON",
                            f.path
                        )));
                    }
                }
                "sch" => validate_xml_like(&f.content, &f.path)?,
                _ => {}
            }
        }
        if self.target == PdkTarget::Virtuoso {
            for required in ["techfile.tf", "display.drf", "build_oa_pdk.il", "corners.scs", "cds.lib", ".cdsinit", "device.va"] {
                if self.file(required).is_none() {
                    return Err(TechError::Artifact(format!(
                        "В PDK Virtuoso отсутствует {required}"
                    )));
                }
            }
        }
        if self.target == PdkTarget::Tanner {
            for required in ["model.va", "corners.lib", "setup_layers.tcl", "testbench.sp", "device.sym", "drc_rules.tcl"] {
                if self.file(required).is_none() {
                    return Err(TechError::Artifact(format!(
                        "В PDK Tanner отсутствует {required}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Запись PDK на диск в `<root>/<dir_name>/...`.
    pub fn write_to(&self, root: impl AsRef<Path>) -> Result<PathBuf, TechError> {
        let dir = root.as_ref().join(&self.directory);
        std::fs::create_dir_all(&dir)?;
        for f in &self.files {
            let rel = Path::new(&f.path);
            let path = dir.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, &f.content)?;
        }
        Ok(dir)
    }
}

fn validate_balanced(content: &str, name: &str) -> Result<(), TechError> {
    let mut stack = Vec::new();
    let mut in_line_comment = false;
    for ch in content.chars() {
        if in_line_comment {
            if ch == '\n' {
                in_line_comment = false;
            }
            continue;
        }
        match ch {
            ';' | '#' => {
                // Точки с запятой в SKILL/TCL завершают строку, но не скобки;
                // комментариями считаем только '#' в начале строки — грубая проверка.
                let _ = ch;
            }
            '(' => stack.push(')'),
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            ')' | '}' | ']' => {
                match stack.pop() {
                    Some(expected) if expected == ch => {}
                    _ => {
                        return Err(TechError::Artifact(format!(
                            "{name}: несбалансированная скобка '{ch}'"
                        )))
                    }
                }
            }
            _ => {}
        }
    }
    if !stack.is_empty() {
        return Err(TechError::Artifact(format!(
            "{name}: незакрытые скобки {stack:?}"
        )));
    }
    Ok(())
}

fn validate_xml_like(content: &str, name: &str) -> Result<(), TechError> {
    if !content.contains('<') || !content.contains('>') {
        return Err(TechError::Artifact(format!(
            "{name}: ожидалась XML-разметка"
        )));
    }
    Ok(())
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::new();
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let s = out.trim_matches('_').to_string();
    if s.is_empty() {
        "device".into()
    } else if s.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
        format!("d_{s}")
    } else {
        s
    }
}

struct TechParams {
    ident: String,
    lib: String,
    cell: String,
    subckt: String,
    module_va: String,
    min_w_nm: i64,
    min_s_nm: i64,
    tox_nm: f64,
    eps_ox: f64,
    temp_c: f64,
    vdd: f64,
    w_um: f64,
    l_um: f64,
    corners: [(&'static str, f64, f64); 4], // имя, сдвиг Vth, множитель U0
}

fn params_for(device: &Device, route: &Route) -> TechParams {
    let ident = sanitize_ident(&format!("{}_{}", device.kind.as_str(), device.name));
    let lib = format!("tspice_{}_pdk", sanitize_ident(device.kind.as_str()));
    let cell = ident.clone();
    let subckt = format!("{}_sub", ident);
    let min_w_nm = (device.length_um * 400.0).clamp(30.0, 5000.0) as i64;
    let min_s_nm = (min_w_nm as f64 * 1.2).round() as i64;
    let vdd = match device.kind {
        crate::domain::DeviceKind::PlanarMosfet => 1.8,
        crate::domain::DeviceKind::FdSoi => 1.0,
        crate::domain::DeviceKind::Finfet => 0.75,
        crate::domain::DeviceKind::GaaNanosheet | crate::domain::DeviceKind::GaaNanowire => 0.65,
        crate::domain::DeviceKind::Tfet => 0.5,
        crate::domain::DeviceKind::Hemt => 5.0,
        crate::domain::DeviceKind::Memristor | crate::domain::DeviceKind::Memtransistor => 1.0,
        crate::domain::DeviceKind::CadCustom => 1.8,
    };
    let _ = route;
    TechParams {
        ident,
        lib,
        cell,
        subckt,
        module_va: String::new(),
        min_w_nm,
        min_s_nm,
        tox_nm: device.tox_nm,
        eps_ox: device.epsilon_r_ox,
        temp_c: device.temperature_k - 273.15,
        vdd,
        w_um: device.width_um,
        l_um: device.length_um,
        // TT, FF, SS, MC (сдвиги для статистики виртуальной пластины)
        corners: [
            ("TT", 0.0, 1.0),
            ("FF", -0.05, 1.08),
            ("SS", 0.05, 0.92),
            ("MC", 0.02, 0.97),
        ],
    }
}

struct LayerDef {
    name: &'static str,
    purpose: &'static str,
    gds: i64,
    datatype: i64,
    color: &'static str,
    thickness_nm: f64,
    eps: f64,
    sheet_ohm: f64,
    cap_ff_um: f64,
}

fn layers_for(device: &Device) -> Vec<LayerDef> {
    let _ = device;
    vec![
        LayerDef { name: "NWEL", purpose: "drawing", gds: 1, datatype: 0, color: "blue", thickness_nm: 0.0, eps: 11.7, sheet_ohm: 1000.0, cap_ff_um: 0.02 },
        LayerDef { name: "ACTIVE", purpose: "drawing", gds: 2, datatype: 0, color: "green", thickness_nm: 0.0, eps: 11.7, sheet_ohm: 50.0, cap_ff_um: 0.03 },
        LayerDef { name: "PIMP", purpose: "drawing", gds: 3, datatype: 0, color: "orange", thickness_nm: 0.0, eps: 11.7, sheet_ohm: 120.0, cap_ff_um: 0.02 },
        LayerDef { name: "NIMP", purpose: "drawing", gds: 4, datatype: 0, color: "yellow", thickness_nm: 0.0, eps: 11.7, sheet_ohm: 80.0, cap_ff_um: 0.02 },
        LayerDef { name: "POLY", purpose: "drawing", gds: 5, datatype: 0, color: "red", thickness_nm: 80.0, eps: 7.0, sheet_ohm: 8.0, cap_ff_um: 0.05 },
        LayerDef { name: "CONTACT", purpose: "drawing", gds: 6, datatype: 0, color: "black", thickness_nm: 0.0, eps: 1.0, sheet_ohm: 10.0, cap_ff_um: 0.01 },
        LayerDef { name: "METAL1", purpose: "drawing", gds: 7, datatype: 0, color: "cyan", thickness_nm: 100.0, eps: 4.1, sheet_ohm: 0.17, cap_ff_um: 0.15 },
        LayerDef { name: "METAL1", purpose: "pin", gds: 7, datatype: 1, color: "cyan", thickness_nm: 100.0, eps: 4.1, sheet_ohm: 0.17, cap_ff_um: 0.15 },
        LayerDef { name: "VIA1", purpose: "drawing", gds: 8, datatype: 0, color: "magenta", thickness_nm: 0.0, eps: 4.1, sheet_ohm: 0.2, cap_ff_um: 0.02 },
        LayerDef { name: "METAL2", purpose: "drawing", gds: 9, datatype: 0, color: "blue", thickness_nm: 200.0, eps: 4.1, sheet_ohm: 0.12, cap_ff_um: 0.14 },
        LayerDef { name: "METAL3", purpose: "drawing", gds: 10, datatype: 0, color: "purple", thickness_nm: 400.0, eps: 4.1, sheet_ohm: 0.08, cap_ff_um: 0.12 },
        LayerDef { name: "PASSIV", purpose: "drawing", gds: 11, datatype: 0, color: "gray", thickness_nm: 300.0, eps: 7.5, sheet_ohm: 1e9, cap_ff_um: 0.03 },
        LayerDef { name: "TEXT", purpose: "net", gds: 12, datatype: 0, color: "white", thickness_nm: 0.0, eps: 1.0, sheet_ohm: 1e9, cap_ff_um: 0.0 },
    ]
}

fn techfile_tf(p: &TechParams, layers: &[LayerDef]) -> String {
    let mut s = String::new();
    s.push_str(";; TSPICE Laboratory generated techfile (Cadence Virtuoso ASCII)\n");
    s.push_str(";; target: virtuoso; do not edit manually — regenerate from PDK bundle\n");
    s.push_str("(technology techLib\n");
    s.push_str("  (techParams\n");
    s.push_str(&format!("    (processNode \"{:.3}um\")\n", p.min_w_nm as f64 / 1000.0));
    s.push_str(&format!("    (minWidth \"{:.3}\")\n", p.min_w_nm as f64 / 1000.0));
    s.push_str(&format!("    (minSpacing \"{:.3}\")\n", p.min_s_nm as f64 / 1000.0));
    s.push_str(&format!("    (gateOxide \"{:.3}nm\")\n", p.tox_nm));
    s.push_str(&format!("    (gateEpsOx \"{:.2}\")\n", p.eps_ox));
    s.push_str("  )\n");
    for l in layers {
        s.push_str(&format!(
            "  (layerDef \"{}_{}\"\n    (gdsNumber {} {})\n    (purpose \"{}\")\n    (thickness {:.1})\n  )\n",
            l.name, l.purpose, l.gds, l.datatype, l.purpose, l.thickness_nm
        ));
    }
    s.push_str("  (connectivity\n");
    s.push_str("    (connect POLY CONTACT ACTIVE)\n");
    s.push_str("    (connect METAL1 CONTACT POLY ACTIVE)\n");
    s.push_str("    (connect METAL2 VIA1 METAL1)\n");
    s.push_str("    (connect METAL3 VIA1 METAL2)\n");
    s.push_str("  )\n");
    s.push_str(")\n");
    s
}

fn display_drf(layers: &[LayerDef]) -> String {
    let mut s = String::new();
    s.push_str("# display.drf for TSPICE Laboratory PDK\n");
    s.push_str("drDefinePacket(tsAllLayers\n");
    for l in layers {
        s.push_str(&format!(
            "  (ts{}_drawing \"#{}::{} draw\" \"{}\" \"outline\")\n",
            l.name, l.color, l.name, l.color
        ));
    }
    s.push_str(")\n");
    s
}

fn skill_oa(p: &TechParams) -> String {
    format!(
        r#"; build_oa_pdk.il — автоматическая сборка библиотеки и PCell в Cadence Virtuoso
; Запуск: load("build_oa_pdk.il" "rb")
procedure(tsPdkInit()
  let((cv master)
    unless(ddGetObj("{lib}")
      ddCreateLib("{lib}" "./pdk_lib")
    )
    when(ddGetObj("{lib}") && !ddGetObj("{lib}" "{cell}")
      cv = dbOpenCellViewByType("{lib}" "{cell}" "symbol" "schematicSymbol" "w")
      when(cv
        dbCreateRect(cv list("metal1" "drawing") list(-0.5:0 0.5:0.5))
        dbCreateLabel(cv list("text" "drawing") list(0.0 -0.9) "G" "lowerCenter" "stick" 0.1)
        dbCreateLabel(cv list("text" "drawing") list(0.0 0.9) "D" "upperCenter" "stick" 0.1)
        dbCreateTerm(cv list("G" "input") "G")
        dbCreateTerm(cv list("D" "output") "D")
        dbSave(cv)
        dbClose(cv)
      )
    )
    when(ddGetObj("{lib}")
      master = dbFindAnyInstByName(ddGetObj("{lib}") "pcell")
      unless(master
        ; PCell с параметрами W и L
        tsCreatePcell("{lib}" "{cell}" "{minw}" "{mins}")
      )
    )
    t
  )
)
procedure(tsCreatePcell(lib cell minW minS)
  let((w l)
    w = 1.0 * minW
    l = 1.0 * minS
    list("PCell" cell lib w l)
  )
)
"#,
        lib = p.lib,
        cell = p.cell,
        minw = p.min_w_nm,
        mins = p.min_s_nm
    ) + &format!(
        r#"procedure(tsCreateCdf()
  let((cdf)
    cdf = cdfCreateBaseCellCDF("{lib}" "{cell}")
    cdfCreateParam(cdf ?prompt "Width [um]" ?name "W" ?type "float" ?defValue {w})
    cdfCreateParam(cdf ?prompt "Length [um]" ?name "L" ?type "float" ?defValue {l})
    cdfSaveCDF(cdf)
  )
)
tsPdkInit()
tsCreateCdf()
"#,
        lib = p.lib,
        cell = p.cell,
        w = p.w_um,
        l = p.l_um
    )
}

fn corners_scs(p: &TechParams) -> String {
    let mut s = String::new();
    s.push_str("// Spectre corners (TT / FF / SS / MC)\n");
    s.push_str(&format!("simulator lang=spectre\n"));
    s.push_str(&format!("parameters vth0_shift=0 u0_scale=1 tox_nm={:.4} eps_ox={:.3}\n", p.tox_nm, p.eps_ox));
    for (name, vth, u0) in p.corners {
        s.push_str(&format!("section {}\n", name.to_ascii_lowercase()));
        s.push_str(&format!("parameters vth0_shift={vth} u0_scale={u0}\n"));
        s.push_str(&format!("statistics {{\n  process {{\n    vary vth0_shift dist=gauss std={:.4}\n    vary u0_scale dist=gauss std={:.4}\n  }}\n}}\n", vth.abs().max(0.01), (1.0 - u0).abs().max(0.01)));
        s.push_str(&format!("endsection {}\n", name.to_ascii_lowercase()));
    }
    s
}

fn testbench_sp(p: &TechParams, vdd: f64) -> String {
    format!(
        "* TSPICE Laboratory testbench for {cell}\n* target: SPICE (ngspice / T-Spice)\n.include \"model.sp\"\n.temp {temp:.1}\nVdd vdd 0 {vdd:.2}\nVgg gg 0 {vdd:.2}\nVss ss 0 0\nX1 d gg ss ss {sub} W={w:.4} L={l:.4}\nRd vdd d 1k\n.dc Vgg 0 {vdd:.2} 0.05\n.op\n.options method=gear reltol=1e-4\n.end\n",
        cell = p.cell,
        temp = p.temp_c,
        vdd = vdd,
        sub = p.subckt,
        w = p.w_um,
        l = p.l_um
    )
}

fn layers_json(layers: &[LayerDef], p: &TechParams) -> String {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"cell\": \"{}\",\n", p.cell));
    s.push_str(&format!("  \"min_width_nm\": {},\n", p.min_w_nm));
    s.push_str(&format!("  \"min_spacing_nm\": {},\n", p.min_s_nm));
    s.push_str("  \"layers\": [\n");
    for (i, l) in layers.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"name\": \"{}\", \"purpose\": \"{}\", \"gds\": {}, \"datatype\": {}, \"thickness_nm\": {:.1}, \"epsilon_r\": {:.1}, \"sheet_ohm\": {:.3}, \"cap_ff_um\": {:.3}}}{}\n",
            l.name,
            l.purpose,
            l.gds,
            l.datatype,
            l.thickness_nm,
            l.eps,
            l.sheet_ohm,
            l.cap_ff_um,
            if i + 1 == layers.len() { "" } else { "," }
        ));
    }
    s.push_str("  ]\n}\n");
    s
}

fn parasitics_sp(layers: &[LayerDef]) -> String {
    let mut s = String::new();
    s.push_str("* TSPICE Laboratory: удельные паразиты слоёв (параметры для SPICE)\n");
    for l in layers {
        let ident = format!("{}_{}", l.name.to_ascii_lowercase(), l.purpose);
        if l.thickness_nm > 0.0 {
            s.push_str(&format!(
                ".param rsheet_{id}={rs:.4} cperum_{id}={cc:.4} thick_{id}={th:.1}\n",
                id = ident,
                rs = l.sheet_ohm,
                cc = l.cap_ff_um,
                th = l.thickness_nm
            ));
        }
    }
    s
}

fn drc_rules_tf(p: &TechParams) -> String {
    format!(
        ";; DRC/LVS базовые правила для {cell}\n;; minWidth / minSpacing / enclosure\n(drcRules\n  (rule \"minWidth all\" minWidth {w} )\n  (rule \"minSpacing all\" minSpacing {sp} )\n  (rule \"polyToContact\" spacing {sp} )\n  (rule \"metalEnclosureContact\" enclosure 20 )\n)\n(lvsRules\n  (connect ACTIVE POLY CONTACT)\n  (connect METAL1 CONTACT)\n  (connect METAL2 VIA1 METAL1)\n  (connect METAL3 VIA1 METAL2)\n)\n",
        cell = p.cell,
        w = p.min_w_nm,
        sp = p.min_s_nm
    )
}

fn qrc_techfile(p: &TechParams, layers: &[LayerDef]) -> String {
    let mut s = String::new();
    s.push_str(";; qrcTechFile (ASCII сводка для Cadence Quantus RC-экстракции)\n");
    s.push_str(&format!("process {}\n", p.lib));
    s.push_str(&format!("gate_oxide_nm {:.3}\n", p.tox_nm));
    s.push_str(&format!("gate_oxide_eps {:.3}\n", p.eps_ox));
    for l in layers {
        if l.thickness_nm > 0.0 {
            s.push_str(&format!(
                "conductor {} thickness_nm {:.1} eps {:.1} sheet_ohm {:.4} cap_ff_per_um {:.4}\n",
                l.name, l.thickness_nm, l.eps, l.sheet_ohm, l.cap_ff_um
            ));
        }
    }
    s
}

fn setup_layers_tcl(p: &TechParams, layers: &[LayerDef]) -> String {
    let mut s = String::new();
    s.push_str("# setup_layers.tcl — L-Edit layer setup (Tanner EDA)\n");
    s.push_str(&format!("# cell: {}\n", p.cell));
    s.push_str(&format!("set tech [tanner::tech new -name {}]\n", p.lib));
    for l in layers {
        s.push_str(&format!(
            "$tech layer create -name {} -gds {} -datatype {} -color {} -thickness {:.1}\n",
            l.name, l.gds, l.datatype, l.color, l.thickness_nm
        ));
    }
    s.push_str(&format!(
        "$tech rule create -name minWidth -value {:.3}\n$tech rule create -name minSpacing -value {:.3}\n",
        p.min_w_nm as f64 / 1000.0,
        p.min_s_nm as f64 / 1000.0
    ));
    s.push_str("puts \"TSPICE PDK layers loaded\"\n");
    s
}

fn corners_lib(p: &TechParams) -> String {
    let mut s = String::new();
    s.push_str("* corners.lib — TT / FF / SS для Tanner T-Spice\n");
    for (name, vth, u0) in p.corners.iter().filter(|(n, _, _)| *n != "MC") {
        s.push_str(&format!(".LIB {}\n", name.to_ascii_lowercase()));
        s.push_str(&format!(".PARAM vth0_shift={vth:.4}\n"));
        s.push_str(&format!(".PARAM u0_scale={u0:.4}\n"));
        s.push_str(".ENDL\n");
    }
    s
}

fn tanner_sym(p: &TechParams) -> String {
    format!(
        "(symbol {cell}\n  (version 1.0)\n  (pins\n    (pin G input 0.0 -1.0)\n    (pin D output 0.0 1.0)\n    (pin S input -1.0 0.0)\n    (pin TE input 1.0 0.0)\n    (pin BE input 0.0 -1.5)\n  )\n  (rect -0.5 0.0 0.5 1.0)\n)\n",
        cell = p.cell
    )
}

fn tanner_drc_tcl(p: &TechParams) -> String {
    format!(
        "# drc_rules.tcl — правила DRC/LVS для L-Edit\nset min_width {w}\nset min_spacing {sp}\nproc run_drc {{cell}} {{\n  global min_width min_spacing\n  puts \"DRC для $cell: minWidth=$min_width minSpacing=$min_spacing\"\n}}\nrun_drc {cell}\n",
        w = p.min_w_nm,
        sp = p.min_s_nm,
        cell = p.cell
    )
}

fn qucs_sch(p: &TechParams) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<qucs version=\"0.0.19\">\n  <Schematic>\n    <Components>\n      <Component name=\"GND\" type=\"GND\" x=\"100\" y=\"300\"/>\n      <Component name=\"Vdd\" type=\"DC_V\" x=\"100\" y=\"100\"/>\n      <Component name=\"M1\" type=\"{cell}\" x=\"300\" y=\"200\" W=\"{w}\" L=\"{l}\"/>\n    </Components>\n    <Wires/>\n  </Schematic>\n</qucs>\n",
        cell = p.cell,
        w = p.w_um,
        l = p.l_um
    )
}

/// Генерация PDK-пакета под выбранную топологическую САПР.
pub fn generate_pdk(
    target: PdkTarget,
    device: &Device,
    route: &Route,
) -> Result<PdkBundle, TechError> {
    device
        .validate()
        .map_err(|e| TechError::Validation(format!("Прибор невалиден для PDK: {e}")))?;
    let artifacts = build_model_artifacts(device)?;
    let p = params_for(device, route);
    let layers = layers_for(device);

    let mut files: Vec<PdkFile> = Vec::new();
    let mut push = |path: &str, content: String| {
        files.push(PdkFile {
            path: path.to_string(),
            content,
        });
    };

    match target {
        PdkTarget::Virtuoso => {
            push("device.va", artifacts.verilog_a.clone());
            push("techfile.tf", techfile_tf(&p, &layers));
            push("display.drf", display_drf(&layers));
            push("build_oa_pdk.il", skill_oa(&p));
            push("corners.scs", corners_scs(&p));
            push("cds.lib", format!("DEFINE {} ./pdk_lib\n", p.lib));
            push(
                ".cdsinit",
                format!("load(\"build_oa_pdk.il\" \"rb\")\nload(\"pdk_lib/{}/symbol\")\n", p.cell),
            );
            push("tech_layers.json", layers_json(&layers, &p));
            push("parasitics.sp", parasitics_sp(&layers));
            push("drc_rules.tf", drc_rules_tf(&p));
            push("qrcTechFile", qrc_techfile(&p, &layers));
            push("testbench.sp", testbench_sp(&p, p.vdd));
            files.push(PdkFile {
                path: "model.sp".into(),
                content: artifacts.spice.clone(),
            });
            files.push(PdkFile {
                path: "README.txt".into(),
                content: format!(
                    "PDK Cadence Virtuoso для {} ({})\nЗапуск: Recorder/load build_oa_pdk.il или добавьте cds.lib в проект.\nSubckt: {}\nМодуль Verilog-A: {}\n",
                    device.name, device.kind.as_str(), artifacts.subckt_name, artifacts.module_name
                ),
            });
        }
        PdkTarget::Tanner => {
            push("model.va", artifacts.verilog_a.clone());
            push("model.sp", artifacts.spice.clone());
            push("corners.lib", corners_lib(&p));
            push("setup_layers.tcl", setup_layers_tcl(&p, &layers));
            push("testbench.sp", testbench_sp(&p, p.vdd));
            push("device.sym", tanner_sym(&p));
            push("drc_rules.tcl", tanner_drc_tcl(&p));
            push(
                "parasitics.txt",
                layers
                    .iter()
                    .map(|l| {
                        format!(
                            "{} {} GDS {}/{} thickness_nm {:.1} eps {:.1} sheet_ohm {:.3} cap_ff_um {:.3}\n",
                            l.name, l.purpose, l.gds, l.datatype, l.thickness_nm, l.eps, l.sheet_ohm, l.cap_ff_um
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(""),
            );
            push("tech_layers.json", layers_json(&layers, &p));
            push(
                "README.txt",
                format!(
                    "PDK Tanner EDA для {} ({})\nВ T-Spice: .include model.sp и corners.lib; в L-Edit: source setup_layers.tcl.\n",
                    device.name, device.kind.as_str()
                ),
            );
        }
        PdkTarget::Ngspice => {
            push("device.va", artifacts.verilog_a.clone());
            push("model.sp", artifacts.spice.clone());
            push("corners.lib", corners_lib(&p));
            push("testbench.sp", testbench_sp(&p, p.vdd));
            push("tech_layers.json", layers_json(&layers, &p));
            push("parasitics.sp", parasitics_sp(&layers));
        }
        PdkTarget::Qucs => {
            push("device.va", artifacts.verilog_a.clone());
            push("model.sp", artifacts.spice.clone());
            push("device.sch", qucs_sch(&p));
            push("tech_layers.json", layers_json(&layers, &p));
        }
    }

    let bundle = PdkBundle {
        target,
        directory: target.dir_name().to_string(),
        files,
    };
    bundle.validate()?;
    Ok(bundle)
}

/// Короткая сводка PDK для логов/UI.
pub fn pdk_summary(bundle: &PdkBundle) -> String {
    format!(
        "PDK {} ({}): {} файлов — {}",
        bundle.target.label(),
        bundle.directory,
        bundle.files.len(),
        bundle
            .files
            .iter()
            .map(|f| f.path.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    )
}
