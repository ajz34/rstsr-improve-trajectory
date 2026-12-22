//! RSTSR CUDA/HIP half of the vecdot / reduction / bandwidth-roof harness.
//!
//! The case matrices live in `cases/` at the task root and are shared with the
//! PyTorch harness (`bench_py/`).  See `bench_py/common.py` for the layout
//! recipes, byte accounting, deterministic data and the timing protocol; this
//! crate mirrors them and adds a `--checksum` mode for cross-library value
//! validation.
//!
//! Usage:
//!   bench --section vecdot|reduction|roofs|all --out results/foo.csv \
//!         [--checksum results/foo.checksum.csv] [--cases-dir cases] \
//!         [--dtype f64,f32] [--time 0.01] [--repeat 3] [--trials 3] \
//!         [--warmup 4] [--filter a,b] [--device 1] [--preflight-min 350]
//!
//! `--checksum-only` skips preflight and timing and writes only the checksum
//! rows for vecdot/reduction (used by `scripts/quick_check.py`).
//!
//! Environment overrides (CLI flags win): BENCH_TIME, BENCH_REPEAT,
//! BENCH_TRIALS, BENCH_WARMUP, BENCH_MAX_ITER, BENCH_DTYPE, BENCH_CASES,
//! BENCH_CASES_DIR, BENCH_DEVICE, BENCH_PREFLIGHT_MIN.

mod runner;
mod spec;

use std::path::PathBuf;
use std::process::exit;

use rstsr::prelude::*;
use spec::DType;

fn usage() {
    eprintln!(
        "usage: bench --section vecdot|reduction|roofs|all [--out PATH] [--checksum PATH]\n\
         \x20            [--cases-dir DIR] [--dtype f64,f32] [--time SEC] [--repeat N]\n\
         \x20            [--trials N] [--warmup N] [--filter a,b] [--device ORDINAL]\n\
         \x20            [--preflight-min GBPS] [--checksum-only]"
    );
}

struct Raw {
    section: Option<String>,
    out: Option<String>,
    checksum: Option<String>,
    cases_dir: Option<String>,
    dtype: Option<String>,
    time: Option<String>,
    repeat: Option<String>,
    trials: Option<String>,
    warmup: Option<String>,
    filter: Option<String>,
    device: Option<String>,
    preflight_min: Option<String>,
    checksum_only: bool,
}

fn pick(cli: Option<String>, env: &str, default: &str) -> String {
    if let Some(v) = cli {
        return v;
    }
    match std::env::var(env) {
        Ok(v) if !v.is_empty() => v,
        _ => default.to_string(),
    }
}

fn parse_opt<T: std::str::FromStr>(val: &str, what: &str) -> T {
    match val.parse::<T>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("bad value for {what}: {val}");
            exit(2);
        }
    }
}

fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut raw = Raw {
        section: None,
        out: None,
        checksum: None,
        cases_dir: None,
        dtype: None,
        time: None,
        repeat: None,
        trials: None,
        warmup: None,
        filter: None,
        device: None,
        preflight_min: None,
        checksum_only: false,
    };
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut take = |name: &str| -> String {
            i += 1;
            if i >= argv.len() {
                eprintln!("missing value for {name}");
                exit(2);
            }
            argv[i].clone()
        };
        match a {
            "--help" | "-h" => {
                usage();
                exit(0);
            }
            "--section" => raw.section = Some(take("--section")),
            "--out" => raw.out = Some(take("--out")),
            "--checksum" => raw.checksum = Some(take("--checksum")),
            "--cases-dir" => raw.cases_dir = Some(take("--cases-dir")),
            "--dtype" => raw.dtype = Some(take("--dtype")),
            "--time" => raw.time = Some(take("--time")),
            "--repeat" => raw.repeat = Some(take("--repeat")),
            "--trials" => raw.trials = Some(take("--trials")),
            "--warmup" => raw.warmup = Some(take("--warmup")),
            "--filter" => raw.filter = Some(take("--filter")),
            "--device" => raw.device = Some(take("--device")),
            "--preflight-min" => raw.preflight_min = Some(take("--preflight-min")),
            "--checksum-only" => raw.checksum_only = true,
            other if other.starts_with("--") => {
                eprintln!("unknown flag {other}");
                usage();
                exit(2);
            }
            other => {
                if raw.section.is_some() {
                    eprintln!("unexpected argument {other}");
                    usage();
                    exit(2);
                }
                raw.section = Some(other.to_string());
            }
        }
        i += 1;
    }

    let section = raw.section.unwrap_or_else(|| "all".to_string());
    if !matches!(section.as_str(), "vecdot" | "reduction" | "roofs" | "all") {
        eprintln!("bad section {section}");
        usage();
        exit(2);
    }
    if raw.checksum_only && raw.checksum.is_none() {
        eprintln!("--checksum-only requires --checksum PATH");
        exit(2);
    }
    if raw.checksum_only && section == "roofs" {
        eprintln!("--checksum-only does not apply to the roofs section");
        exit(2);
    }
    let out = raw.out.unwrap_or_else(|| "-".to_string());
    let cases_dir = pick(raw.cases_dir, "BENCH_CASES_DIR", "cases");
    let dtype_text = pick(raw.dtype, "BENCH_DTYPE", "f64,f32");
    let mut dtypes = Vec::new();
    for part in dtype_text.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        match DType::parse(p) {
            Some(d) => dtypes.push(d),
            None => return Err(format!("bad dtype {p:?}")),
        }
    }
    if dtypes.is_empty() {
        return Err("no dtypes selected".to_string());
    }
    let dev_text = pick(raw.device, "BENCH_DEVICE", "0");
    let device: usize = parse_opt(dev_text.trim_start_matches("cuda:"), "--device");
    let cfg = runner::Cfg {
        time: parse_opt(&pick(raw.time, "BENCH_TIME", "0.01"), "--time"),
        repeat: parse_opt(&pick(raw.repeat, "BENCH_REPEAT", "3"), "--repeat"),
        trials: parse_opt(&pick(raw.trials, "BENCH_TRIALS", "3"), "--trials"),
        warmup: parse_opt(&pick(raw.warmup, "BENCH_WARMUP", "4"), "--warmup"),
        max_iter: parse_opt(&pick(None, "BENCH_MAX_ITER", "20000"), "BENCH_MAX_ITER"),
        dtypes,
        device,
        cases_dir: PathBuf::from(cases_dir),
        filter: pick(raw.filter, "BENCH_CASES", ""),
        preflight_min: parse_opt(
            &pick(raw.preflight_min, "BENCH_PREFLIGHT_MIN", "350"),
            "--preflight-min",
        ),
        checksum_only: raw.checksum_only,
    };

    if !runner::is_available() {
        return Err(format!("{} is not available", runner::BACKEND));
    }
    let mut dev = runner::Dev::new(cfg.device);
    dev.set_default_order(RowMajor);
    eprintln!("# rstsr-{} device ordinal {}, dtype={:?}", runner::BACKEND, cfg.device, cfg.dtypes);
    if section != "roofs" && !cfg.checksum_only {
        runner::preflight(&dev, cfg.preflight_min)?;
    }

    let mut w = runner::Writer::new(&out)?;
    let mut ck: Option<runner::CkWriter> = match &raw.checksum {
        Some(p) => Some(runner::CkWriter::new(p)?),
        None => None,
    };

    if section == "vecdot" || section == "all" {
        let cases = spec::parse_vecdot(&cfg.cases_dir.join("vecdot.cases"))?;
        for dt in &cfg.dtypes {
            match dt {
                DType::F64 => runner::d_f64::run_vecdot(&dev, &cfg, &cases, &mut w, &mut ck)?,
                DType::F32 => runner::d_f32::run_vecdot(&dev, &cfg, &cases, &mut w, &mut ck)?,
            }
        }
    }
    if section == "reduction" || section == "all" {
        let (layouts, ops) = spec::parse_reduction(
            &cfg.cases_dir.join("reduction_layouts.cases"),
            &cfg.cases_dir.join("reduction_ops.txt"),
        )?;
        for dt in &cfg.dtypes {
            match dt {
                DType::F64 => {
                    runner::d_f64::run_reduction(&dev, &cfg, &layouts, &ops, &mut w, &mut ck)?
                }
                DType::F32 => {
                    runner::d_f32::run_reduction(&dev, &cfg, &layouts, &ops, &mut w, &mut ck)?
                }
            }
        }
    }
    if (section == "roofs" || section == "all") && !cfg.checksum_only {
        let cases = spec::parse_roofs(&cfg.cases_dir.join("roofs.cases"))?;
        for dt in &cfg.dtypes {
            match dt {
                DType::F64 => runner::d_f64::run_roofs(&dev, &cfg, &cases, &mut w)?,
                DType::F32 => runner::d_f32::run_roofs(&dev, &cfg, &cases, &mut w)?,
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("bench: error: {e}");
        exit(1);
    }
}
