//! Генерация и синтаксическая проверка Verilog-A и SPICE для готовых транзисторов.
//!
//! Все семейства приборов получают пару артефактов: поведенческий Verilog-A
//! модуль и SPICE `.SUBCKT`. Для мемристивных приборов Verilog-A берётся из
//! `verification::generate_memory_verilog_a_for_device` (A-6), SPICE — поведенческий subckt.

use super::model::TechError;
use tspice_domain::domain::{Device, DeviceKind, BOLTZMANN, ELECTRON_CHARGE, EPSILON_0};

#[derive(Debug, Clone, PartialEq)]
pub struct ModelArtifacts {
    pub module_name: String,
    pub subckt_name: String,
    pub verilog_a: String,
    pub spice: String,
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    let mut ident = if trimmed.is_empty() {
        "tspice_device".to_string()
    } else {
        trimmed
    };
    if ident
        .chars()
        .next()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(true)
    {
        ident = format!("d_{ident}");
    }
    ident
}

fn num(value: f64, what: &str) -> Result<String, TechError> {
    if !value.is_finite() {
        return Err(TechError::Artifact(format!(
            "{what}: нечисловое или бесконечное значение ({value})"
        )));
    }
    Ok(format!("{value:.6e}"))
}

/// Физические производные параметры для генераторов.
struct DerivedParams {
    w_m: f64,
    l_m: f64,
    tox_m: f64,
    vth: f64,
    u0_cm2_vs: f64,
    beta0: f64,
    cox: f64,
    lambda: f64,
    ileak: f64,
    r_mid: f64,
}

fn derive(device: &Device) -> Result<DerivedParams, TechError> {
    device
        .validate()
        .map_err(|e| TechError::Artifact(format!("Прибор не прошёл валидацию: {e}")))?;
    let w_m = device.width_um * 1e-6;
    let l_m = device.length_um * 1e-6;
    let tox_m = device.tox_nm * 1e-9;
    let cox = EPSILON_0 * device.epsilon_r_ox / tox_m;
    let mu_si = device.electron_mobility_cm2_vs * 1e-4;
    let beta0 = (w_m / l_m) * mu_si * cox;

    let vt = BOLTZMANN * device.temperature_k / ELECTRON_CHARGE;
    let n_m3 = (device.doping_cm3 * 1e6).max(1.0);
    let ni_m3 = (device.ni_cm3 * 1e6).max(1.0);
    let phi_f = vt * (n_m3 / ni_m3).max(1.0).ln();
    let qb =
        (2.0 * ELECTRON_CHARGE * EPSILON_0 * device.epsilon_r * n_m3 * (2.0 * phi_f).max(1e-6))
            .sqrt();
    let vth_raw = device.v_fb + 2.0 * phi_f + qb / cox;
    let vth = if vth_raw.is_finite() {
        vth_raw.clamp(0.01, 2.0)
    } else {
        0.4
    };

    let lambda = 0.05 / (l_m * 1e6).max(0.01).min(10.0);
    let ileak = 1.0e-13_f64.max(beta0 * 1.0e-7);
    let r_mid = (device.low_resistance_ohm * device.high_resistance_ohm)
        .max(1e-12)
        .sqrt();

    for (name, value) in [
        ("w_m", w_m),
        ("l_m", l_m),
        ("tox_m", tox_m),
        ("cox", cox),
        ("beta0", beta0),
        ("lambda", lambda),
        ("ileak", ileak),
        ("r_mid", r_mid),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(TechError::Artifact(format!(
                "Производный параметр {name} некорректен ({value})"
            )));
        }
    }

    Ok(DerivedParams {
        w_m,
        l_m,
        tox_m,
        vth,
        u0_cm2_vs: device.electron_mobility_cm2_vs,
        beta0,
        cox,
        lambda,
        ileak,
        r_mid,
    })
}

fn is_mos_like(kind: DeviceKind) -> bool {
    matches!(
        kind,
        DeviceKind::PlanarMosfet
            | DeviceKind::FdSoi
            | DeviceKind::Finfet
            | DeviceKind::GaaNanosheet
            | DeviceKind::GaaNanowire
    )
}

fn va_body_block(kind: DeviceKind) -> &'static str {
    match kind {
        DeviceKind::Tfet => {
            r#"        // TFET: межзонное туннелирование p-i-n перехода (поведенческая оценка)
        vth = VTH0;
        vov = vgs - vth;
        ids = 0.0;
        isub = 0.0;
        if ((vov > -0.30) && (vov < 1.50)) begin
            ids = BETA0 * limexp(vov / 0.06) * (1.0 - limexp(-vds / 0.10));
        end
        if (ids < 0.0) begin
            ids = 0.0;
        end
        I(d, s) <+ ids;
        I(g, s) <+ ILEAK * vgs;
        I(b, s) <+ ILEAK * vbs;"#
        }
        DeviceKind::Hemt => {
            r#"        // HEMT: проводимость 2DEG (квадратичный закон с насыщением)
        vth = VTH0 - 0.05 * vbs;
        vov = vgs - vth;
        ids = 0.0;
        isub = 0.0;
        if (vov > 0.0) begin
            ids = BETA0 * vov * vov * (1.0 + LAMBDA * vds) * tanh(vds / 0.05);
        end
        I(d, s) <+ ids;
        I(g, s) <+ ILEAK * vgs;
        I(b, s) <+ ILEAK * vbs;"#
        }
        _ => {
            r#"        // MOSFET / FinFET / GAA / CAD: плавный переход подпороговая–надпороговая область
        vth = VTH0 - 0.10 * vbs;
        vov = vgs - vth;
        ids = 0.0;
        isub = 0.0;
        if (vov > 0.0) begin
            ids = BETA0 * vov * vov / (1.0 + 0.05 * vov) * (1.0 + LAMBDA * vds);
        end
        if ((vov <= 0.0) && (vov > -0.30)) begin
            isub = ILEAK * (W / L) * limexp(vov / 0.026);
        end
        if (vds < 0.0) begin
            ids = -ids;
        end
        I(d, s) <+ ids + isub;
        I(g, s) <+ ILEAK * vgs;
        I(b, s) <+ ILEAK * vbs;"#
        }
    }
}

/// Поведенческий Verilog-A модуль для не-мемристивного прибора.
pub fn generate_verilog_a(device: &Device, module_name: &str) -> Result<String, TechError> {
    let p = derive(device)?;
    let module = sanitize_ident(module_name);
    let w = num(p.w_m, "W")?;
    let l = num(p.l_m, "L")?;
    let tox = num(p.tox_m, "TOX")?;
    let vth = num(p.vth, "VTH0")?;
    let beta = num(p.beta0, "BETA0")?;
    let lambda = num(p.lambda, "LAMBDA")?;
    let ileak = num(p.ileak, "ILEAK")?;
    let tref = num(device.temperature_k, "TREF")?;
    let body = va_body_block(device.kind);
    let kind = device.kind.as_str();

    Ok(format!(
        r#"`include "constants.vams"
`include "disciplines.vams"

// TSPICE Laboratory · готовый транзистор из технологического маршрута
// Прибор: {device_name}
// Семейство: {kind}
module {module}(d, g, s, b);
    inout d, g, s, b;
    electrical d, g, s, b;

    parameter real W = {w};
    parameter real L = {l};
    parameter real TOX = {tox};
    parameter real VTH0 = {vth};
    parameter real BETA0 = {beta};
    parameter real LAMBDA = {lambda};
    parameter real ILEAK = {ileak};
    parameter real TREF = {tref};

    real vgs, vds, vbs, vth, vov, ids, isub;

    analog begin
        vgs = V(g, s);
        vds = V(d, s);
        vbs = V(b, s);
{body}
    end
endmodule
"#,
        device_name = device.name.replace('\n', " "),
        kind = kind,
        module = module,
        w = w,
        l = l,
        tox = tox,
        vth = vth,
        beta = beta,
        lambda = lambda,
        ileak = ileak,
        tref = tref,
        body = body,
    ))
}

/// SPICE `.SUBCKT` для не-мемристивного прибора.
pub fn generate_spice_subckt(device: &Device, subckt_name: &str) -> Result<String, TechError> {
    let p = derive(device)?;
    let sub = sanitize_ident(subckt_name);
    let kind = device.kind.as_str();
    let vth = num(p.vth, "VTH0")?;
    let beta = num(p.beta0, "BETA0")?;
    let lambda = num(p.lambda, "LAMBDA")?;
    let ileak = num(p.ileak, "ILEAK")?;

    if is_mos_like(device.kind) {
        let level = match device.kind {
            DeviceKind::PlanarMosfet | DeviceKind::FdSoi => 54,
            _ => 72,
        };
        let w = num(p.w_m, "W")?;
        let l = num(p.l_m, "L")?;
        let tox = num(p.tox_m, "TOXE")?;
        let u0 = num(p.u0_cm2_vs, "U0")?;
        let xj = num(1.5e-7, "XJ")?;
        let vsat = num(1.2e5, "VSAT")?;
        let cox = num(p.cox, "COX")?;
        return Ok(format!(
            r#"* TSPICE Laboratory · готовый транзистор (SPICE subcircuit)
* Прибор: {device_name}
* Семейство: {kind}, модель LEVEL={level}
.SUBCKT {sub} d g s b
M1 d g s b {sub}_core W={w} L={l}
.MODEL {sub}_core NMOS (LEVEL={level}, VERSION=4.8,
+ TOXE={tox}, TOXP={tox}, XJ={xj}, COX={cox},
+ VTH0={vth}, U0={u0}, VSAT={vsat}, NFACTOR=1.2, K1=0.4,
+ UTE=-1.5, KT1=-0.11, LAMBDA={lambda})
.ENDS {sub}
"#,
            device_name = device.name.replace('\n', " "),
            kind = kind,
            level = level,
            sub = sub,
            w = w,
            l = l,
            tox = tox,
            xj = xj,
            cox = cox,
            vth = vth,
            u0 = u0,
            vsat = vsat,
            lambda = lambda,
        ));
    }

    Ok(format!(
        r#"* TSPICE Laboratory · готовый транзистор (поведенческий SPICE subcircuit)
* Прибор: {device_name}
* Семейство: {kind}
.SUBCKT {sub} d g s b
.PARAM BETA0={beta} VTH0={vth} LAMBDA={lambda} GL={ileak}
Bds d s I = BETA0 * (V(g,s) - VTH0) * V(d,s) * (1.0 + LAMBDA * V(d,s)) + {ileak}
Bgs g s I = GL * V(g,s)
Bbs b s I = GL * V(b,s) + 0.0 * V(d,s)
.ENDS {sub}
"#,
        device_name = device.name.replace('\n', " "),
        kind = kind,
        sub = sub,
        beta = beta,
        vth = vth,
        lambda = lambda,
        ileak = ileak,
    ))
}

/// SPICE `.SUBCKT` для мемристивных приборов.
pub fn generate_memory_spice_subckt(
    device: &Device,
    subckt_name: &str,
) -> Result<String, TechError> {
    let p = derive(device)?;
    let sub = sanitize_ident(subckt_name);
    let ron = num(device.low_resistance_ohm, "RON")?;
    let roff = num(device.high_resistance_ohm, "ROFF")?;
    let rmid = num(p.r_mid, "R_MID")?;
    let vth = num(p.vth, "VTH0")?;
    let beta = num(p.beta0, "BETA0")?;
    let ileak = num(p.ileak, "GL")?;

    if device.kind == DeviceKind::Memtransistor {
        return Ok(format!(
            r#"* TSPICE Laboratory · готовый мемтранзистор (поведенческий SPICE subcircuit)
* Прибор: {device_name}
.SUBCKT {sub} d g s
.PARAM BETA0={beta} VTH0={vth} GL={ileak} RON={ron} ROFF={roff}
Bds d s I = BETA0 * (V(g,s) - VTH0) * V(d,s)
Bgs g s I = GL * V(g,s)
.ENDS {sub}
"#,
            device_name = device.name.replace('\n', " "),
            sub = sub,
            beta = beta,
            vth = vth,
            ileak = ileak,
            ron = ron,
            roff = roff,
        ));
    }

    Ok(format!(
        r#"* TSPICE Laboratory · готовый мемристор (поведенческий SPICE subcircuit)
* Прибор: {device_name}
.SUBCKT {sub} d s
.PARAM RON={ron} ROFF={roff} RMID={rmid}
Raccess d x RMID
Rchannel x s RMID
.ENDS {sub}
"#,
        device_name = device.name.replace('\n', " "),
        sub = sub,
        ron = ron,
        roff = roff,
        rmid = rmid,
    ))
}

/// Полная пара артефактов Verilog-A + SPICE для прибора.
pub fn build_model_artifacts(device: &Device) -> Result<ModelArtifacts, TechError> {
    let base = sanitize_ident(&device.name);
    let va_module = format!("{base}_va");
    let spice_sub = format!("{base}_sub");

    let verilog_a = if device.kind.is_memory() {
        tspice_physics::verification::generate_memory_verilog_a_for_device(device)
            .map_err(|e| TechError::Artifact(e.to_string()))?
    } else {
        generate_verilog_a(device, &va_module)?
    };
    validate_verilog_a(&verilog_a)?;

    let spice = if device.kind.is_memory() {
        generate_memory_spice_subckt(device, &spice_sub)?
    } else {
        generate_spice_subckt(device, &spice_sub)?
    };
    validate_spice(&spice)?;

    Ok(ModelArtifacts {
        module_name: va_module,
        subckt_name: spice_sub,
        verilog_a,
        spice,
    })
}

fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut in_line = false;
    let mut in_block = false;
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        if in_line {
            if c == '\n' {
                in_line = false;
                out.push('\n');
            }
            continue;
        }
        if in_block {
            if c == '*' && chars.peek() == Some(&'/') {
                chars.next();
                in_block = false;
            }
            continue;
        }
        if c == '/' && chars.peek() == Some(&'/') {
            chars.next();
            in_line = true;
            continue;
        }
        if c == '/' && chars.peek() == Some(&'*') {
            chars.next();
            in_block = true;
            continue;
        }
        out.push(c);
    }
    out
}

fn tokens(source: &str) -> Vec<String> {
    source
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect()
}

fn check_balanced_parens(source: &str, kind: &str) -> Result<(), TechError> {
    let mut depth = 0i32;
    for c in source.chars() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return Err(TechError::Artifact(format!(
                        "{kind}: лишняя закрывающая скобка"
                    )));
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(TechError::Artifact(format!(
            "{kind}: несбалансированные скобки (глубина {depth})"
        )));
    }
    Ok(())
}

fn check_no_bad_literals(source: &str, kind: &str) -> Result<(), TechError> {
    let toks = tokens(source);
    for bad in ["NaN", "nan", "inf", "Inf", "INF"] {
        if toks.iter().any(|t| t == bad) {
            return Err(TechError::Artifact(format!(
                "{kind}: недопустимое числовое значение '{bad}'"
            )));
        }
    }
    for bad in ["${", "TODO", "ILEAK_NOTE"] {
        if source.contains(bad) {
            return Err(TechError::Artifact(format!(
                "{kind}: недопустимый фрагмент '{bad}'"
            )));
        }
    }
    Ok(())
}

/// Синтаксическая проверка сгенерированного Verilog-A.
pub fn validate_verilog_a(source: &str) -> Result<(), TechError> {
    if source.trim().is_empty() {
        return Err(TechError::Artifact("Verilog-A: пустой текст".into()));
    }
    let clean = strip_comments(source);
    check_balanced_parens(&clean, "Verilog-A")?;
    check_no_bad_literals(&clean, "Verilog-A")?;

    let toks = tokens(&clean);
    let count = |kw: &str| toks.iter().filter(|t| t.as_str() == kw).count();
    if count("module") == 0 || count("module") != count("endmodule") {
        return Err(TechError::Artifact(format!(
            "Verilog-A: module={} endmodule={} (должны совпадать и быть > 0)",
            count("module"),
            count("endmodule")
        )));
    }
    if count("begin") != count("end") {
        return Err(TechError::Artifact(format!(
            "Verilog-A: begin={} end={} (должны совпадать)",
            count("begin"),
            count("end")
        )));
    }
    if count("analog") == 0 {
        return Err(TechError::Artifact(
            "Verilog-A: отсутствует analog block".into(),
        ));
    }
    if !clean.contains("disciplines.vams") {
        return Err(TechError::Artifact(
            "Verilog-A: не подключён `include \"disciplines.vams\"".into(),
        ));
    }
    Ok(())
}

/// Синтаксическая проверка сгенерированного SPICE subcircuit-файла.
pub fn validate_spice(source: &str) -> Result<(), TechError> {
    if source.trim().is_empty() {
        return Err(TechError::Artifact("SPICE: пустой текст".into()));
    }
    let clean = strip_comments(source);
    check_balanced_parens(&clean, "SPICE")?;
    check_no_bad_literals(&clean, "SPICE")?;

    let lines: Vec<&str> = clean
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('*'))
        .collect();
    if lines.is_empty() {
        return Err(TechError::Artifact("SPICE: нет исполняемых строк".into()));
    }
    if !lines[0].to_uppercase().starts_with(".SUBCKT") {
        return Err(TechError::Artifact(format!(
            "SPICE: файл должен начинаться с .SUBCKT, а не '{}'",
            lines[0]
        )));
    }
    let subckt = lines
        .iter()
        .filter(|l| l.to_uppercase().starts_with(".SUBCKT"))
        .count();
    let ends = lines
        .iter()
        .filter(|l| l.to_uppercase().starts_with(".ENDS"))
        .count();
    if subckt == 0 || subckt != ends {
        return Err(TechError::Artifact(format!(
            "SPICE: .SUBCKT={subckt}, .ENDS={ends} (должны совпадать)"
        )));
    }
    if lines.iter().any(|l| l.contains('{') || l.contains('}')) {
        return Err(TechError::Artifact(
            "SPICE: фигурные скобки в тексте не допускаются".into(),
        ));
    }
    for line in &lines {
        let upper = line.to_uppercase();
        if upper.starts_with(".MODEL") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(TechError::Artifact(format!(
                    "SPICE: некорректный .MODEL (нужны имя и тип): {line}"
                )));
            }
        }
    }
    Ok(())
}
