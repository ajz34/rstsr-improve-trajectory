//! CUDA `lstsq` numerical probe.
//!
//! Modes:
//! - `--gate-a` / `--gate-b` / `--p1` (default): route-neutral P1 probe
//!   (Gate A mandatory normal-range/edge cells; Gate B subnormal diagnostics).
//! - `--legacy` / `--scaled`: historical pre-P1 numerical probe evidence.

mod legacy;
mod p1;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |flag: &str| args.iter().any(|a| a == flag);

    if has("--legacy") {
        if let Err(e) = legacy::run_legacy(false) {
            eprintln!("ERROR legacy probe: {e}");
            std::process::exit(1);
        }
        return;
    }
    if has("--scaled") {
        if let Err(e) = legacy::run_legacy(true) {
            eprintln!("ERROR scaled probe: {e}");
            std::process::exit(1);
        }
        return;
    }

    let mode = if has("--gate-a") {
        "gate-a"
    } else if has("--gate-b") {
        "gate-b"
    } else if has("--negative-control") {
        "negative-control"
    } else {
        "all"
    };

    match p1::run(mode) {
        Ok(true) => {},
        Ok(false) => std::process::exit(2),
        Err(e) => {
            eprintln!("ERROR p1 {mode}: {e}");
            std::process::exit(1);
        },
    }
}
