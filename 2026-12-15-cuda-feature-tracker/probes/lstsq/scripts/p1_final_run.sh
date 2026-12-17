#!/usr/bin/env bash
# Final P1 Gate A / Gate B / default-mode / negative-control / CPU-GELSD runs.
# Writes only under the task logs directory (default: logs/f32-p1-review-fix)
# and the probe's ignored target/. Exits nonzero on any Gate A failure, build
# failure, or probe-command error; expected Gate B diagnostic FAIL cells do not
# fail the script because Gate B exits 0 and is accounted separately.
set -uo pipefail

PROBE="$(cd "$(dirname "$0")/.." && pwd)"
TRAJ="/scratch/rstsr_pack/rstsr-improve-trajectory"
TASK="$TRAJ/2026-12-15-cuda-feature-tracker"
# Clean main checkout at the pinned commit; rstsr-wt-a now carries the
# in-progress tracked implementation and must stay disjoint from this probe.
RSTSR="${P1_RSTSR_CHECKOUT:-/scratch/rstsr_pack/rstsr}"
LOCK="/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/cuda-hardware.lock"
LOGS="${P1_LOG_DIR:-/scratch/rstsr_pack/local-runs/automated-workflow/2026-12-15-cuda-feature-tracker/logs/f32-p1-review-fix}"
BIN="${P1_BIN:-$PROBE/target/debug/cuda-lstsq-numeric-probe}"
EXPECTED_RSTSR="${P1_EXPECTED_RSTSR_COMMIT:-3be5e4e095237fb44b789d3ed0d3520e3e025f1b}"

export RSTSR_DEV=1
export CARGO_TARGET_DIR="$PROBE/target"
export RUST_BACKTRACE=1
export P1_DATE_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
export P1_HOST="$(hostname)"
export P1_RSTSR_COMMIT="$(git -C "$RSTSR" rev-parse HEAD)"
export P1_RSTSR_STATUS="$(git -C "$RSTSR" status --porcelain)"
export P1_RSTSR_CHECKOUT="$RSTSR"
export P1_PROBE_BASE="$(git -C "$TRAJ" rev-parse 847c5b6b)"
export P1_PROBE_TREE="probes/lstsq@$(git -C "$TRAJ" rev-parse HEAD)+uncommitted-P1-review-fix (tracked probe base $(git -C "$TRAJ" rev-parse 847c5b6b))"
export P1_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) (sm_120)"
export P1_DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
NVCC_LINE="$(nvcc --version | tail -1)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)"
export P1_TOOLKIT="CUDA ${CUDA_VER:-unknown} (${NVCC_LINE})"
export P1_RUSTC="$(rustc --version)"
export P1_CARGO="$(cargo --version)"
export P1_LOG_DIR="$LOGS"
export P1_BIN="$BIN"

# Evidence must target the exact clean rstsr source used by the P1 probe.
if [ "$P1_RSTSR_COMMIT" != "$EXPECTED_RSTSR" ] || [ -n "$P1_RSTSR_STATUS" ]; then
    echo "ERROR: rstsr checkout $RSTSR is not clean at expected commit $EXPECTED_RSTSR" >&2
    echo "  actual_commit=$P1_RSTSR_COMMIT status=[$P1_RSTSR_STATUS]" >&2
    exit 1
fi

mkdir -p "$LOGS"

PROBE_CODE_SHA="$(cd "$TRAJ" && {
    find "$TASK/probes/lstsq/src" "$TASK/probes/lstsq/scripts" -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum
    sha256sum "$TASK/probes/lstsq/Cargo.toml"
} | sha256sum | cut -d' ' -f1)"
PROBE_CODE_FILES="$(cd "$TRAJ" && {
    find "$TASK/probes/lstsq/src" "$TASK/probes/lstsq/scripts" -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print
    echo "$TASK/probes/lstsq/Cargo.toml"
} | wc -l | tr -d ' ')"
export P1_PROBE_CODE_SHA="$PROBE_CODE_SHA"

CMD_FILE="$LOGS/final-commands.txt"
{
    echo "P1 final run (review-fix corrected evidence)"
    echo "started_utc=$P1_DATE_UTC"
    echo "host=$P1_HOST"
    echo "probe=$PROBE"
    echo "probe_code_sha256=$P1_PROBE_CODE_SHA"
    echo "probe_code_files=$PROBE_CODE_FILES"
    echo "probe_code_hash_scope=probes/lstsq/{src,scripts,Cargo.toml}, excluding __pycache__/*.pyc; README/summary are documentation updated after the run"
    echo "bin=$BIN"
    echo "logs=$LOGS"
    echo "rstsr_checkout=$P1_RSTSR_CHECKOUT"
    echo "rstsr_commit=$P1_RSTSR_COMMIT"
    echo "rstsr_expected_commit=$EXPECTED_RSTSR"
    echo "rstsr_status_porcelain=[$P1_RSTSR_STATUS]"
    echo "rstsr_source_note=clean main checkout at 3be5e4e0; original P1 run used rstsr-wt-a clean at the same commit; rstsr-wt-a is now left untouched for the separate tracked implementation"
    echo "probe_base_commit=$P1_PROBE_BASE"
    echo "probe_tree=$P1_PROBE_TREE"
    echo "probe_status_porcelain=[$(git -C "$TRAJ" status --porcelain -- "$TASK/probes/lstsq" | tr '\n' ';')]"
    echo "gpu=$P1_GPU"
    echo "driver=$P1_DRIVER"
    echo "toolkit=$P1_TOOLKIT"
    echo "rustc=$P1_RUSTC"
    echo "cargo=$P1_CARGO"
    echo "lock=$LOCK"
    echo
} > "$CMD_FILE"

# Exact run environment, sourced by the logged commands.
{
    echo "export RSTSR_DEV=1"
    echo "export CARGO_TARGET_DIR='$CARGO_TARGET_DIR'"
    echo "export RUST_BACKTRACE=1"
    echo "export P1_DATE_UTC='$P1_DATE_UTC'"
    echo "export P1_HOST='$P1_HOST'"
    echo "export P1_RSTSR_COMMIT='$P1_RSTSR_COMMIT'"
    echo "export P1_RSTSR_CHECKOUT='$P1_RSTSR_CHECKOUT'"
    echo "export P1_PROBE_BASE='$P1_PROBE_BASE'"
    echo "export P1_PROBE_TREE='$P1_PROBE_TREE'"
    echo "export P1_PROBE_CODE_SHA='$P1_PROBE_CODE_SHA'"
    echo "export P1_GPU='$P1_GPU'"
    echo "export P1_DRIVER='$P1_DRIVER'"
    echo "export P1_TOOLKIT='$P1_TOOLKIT'"
    echo "export P1_RUSTC='$P1_RUSTC'"
    echo "export P1_CARGO='$P1_CARGO'"
    echo "export P1_LOG_DIR='$P1_LOG_DIR'"
    echo "export P1_BIN='$P1_BIN'"
} > "$LOGS/run-env.sh"

# 0. Build.
echo "\$ cd $PROBE && RSTSR_DEV=1 CARGO_TARGET_DIR=$CARGO_TARGET_DIR RUST_BACKTRACE=1 cargo build" >> "$CMD_FILE"
( cd "$PROBE" && cargo build ) > "$LOGS/build.log" 2>&1
BUILD_EXIT=$?
echo "build_exit=$BUILD_EXIT (log: $LOGS/build.log)" >> "$CMD_FILE"
if [ "$BUILD_EXIT" -ne 0 ]; then
    echo "BUILD FAILED; see $LOGS/build.log" >&2
    exit 1
fi

run_locked() {
    local name="$1"; shift
    local out="$LOGS/$name.log"
    echo "\$ flock -x $LOCK -c 'source $LOGS/run-env.sh; cd $PROBE; $BIN $*' > $out 2>&1" >> "$CMD_FILE"
    ( cd "$PROBE" && flock -x "$LOCK" bash -c 'source "$1"; shift; "$P1_BIN" "$@"' _ "$LOGS/run-env.sh" "$@" ) > "$out" 2>&1
    local code=$?
    echo "exit=$code" >> "$CMD_FILE"
    return $code
}

# 1. Gate A (mandatory; must exit 0 and show fail=0).
run_locked gate-a --gate-a
GATE_A_EXIT=$?
GATE_A_LINE="$(grep -E '^SUMMARY GATE-A ' "$LOGS/gate-a.log" | tail -1)"
GATE_A_PASSES="$(grep -c '^PASS ' "$LOGS/gate-a.log" || true)"
GATE_A_FAILS="$(grep -c '^FAIL ' "$LOGS/gate-a.log" || true)"
GATE_A_LEDGER="$(grep -c '^LEDGER ' "$LOGS/gate-a.log" || true)"
echo "gate_a=$GATE_A_LINE exit=$GATE_A_EXIT executable_pass=$GATE_A_PASSES fail_lines=$GATE_A_FAILS ledger_rows=$GATE_A_LEDGER executable_plus_ledger=$((GATE_A_PASSES + GATE_A_LEDGER))" >> "$CMD_FILE"
echo >> "$CMD_FILE"

# 2. Gate B (diagnostic; must exit 0, but its expected FAIL cells never gate).
run_locked gate-b --gate-b
GATE_B_EXIT=$?
echo "gate_b_exit=$GATE_B_EXIT pattern_matrix=[$(grep -E '^NOTE PATTERN B-matrix ' "$LOGS/gate-b.log")] pattern_vector=[$(grep -E '^NOTE PATTERN B-vector-diag ' "$LOGS/gate-b.log")]" >> "$CMD_FILE"
echo >> "$CMD_FILE"

# 3. Default/--p1 combined mode: separate reports, exit determined by Gate A.
run_locked default-mode --p1
DEFAULT_EXIT=$?
echo "default_mode_exit=$DEFAULT_EXIT gate_a=[$(grep -E '^SUMMARY GATE-A ' "$LOGS/default-mode.log" | tail -1)] gate_b=[$(grep -E '^SUMMARY GATE-B-DIAGNOSTIC ' "$LOGS/default-mode.log" | tail -1)]" >> "$CMD_FILE"
echo >> "$CMD_FILE"

# 4. Negative control (host-only; env header now included in the log).
run_locked negative-control --negative-control
NEG_EXIT=$?
echo "negative_control_exit=$NEG_EXIT rows=$(grep -c '^\(f32\|f64\|c32\|c64\) ' "$LOGS/negative-control.log" || true)" >> "$CMD_FILE"
echo >> "$CMD_FILE"

# 5. CPU GELSD diagnostic (CPU-only; no lock needed once the GPU runs are done).
echo "\$ cd $PROBE && python3 scripts/p1_near_consistent_cpu.py data/p1-near-consistent.tsv > $LOGS/cpu-gelsd-diagnostic.log 2>&1" >> "$CMD_FILE"
( cd "$PROBE" && python3 scripts/p1_near_consistent_cpu.py data/p1-near-consistent.tsv ) > "$LOGS/cpu-gelsd-diagnostic.log" 2>&1
CPU_EXIT=$?
echo "cpu_gelsd_exit=$CPU_EXIT fixture_rows=$(grep -c '^\(f32\|f64\|c32\|c64\)' "$LOGS/cpu-gelsd-diagnostic.log" || true) worst=$(grep -o 'worst_cpu64_vs_oracle_bound_ratio=[0-9.eE+-]*' "$LOGS/cpu-gelsd-diagnostic.log" | tail -1)" >> "$CMD_FILE"

# Gate A failure propagation: nonzero exit or any non-zero fail count fails.
OVERALL=0
if [ "$GATE_A_EXIT" -ne 0 ] || ! grep -qE '^SUMMARY GATE-A pass=[0-9]+ fail=0$' "$LOGS/gate-a.log"; then
    echo "GATE A FAILURE: exit=$GATE_A_EXIT summary=[$GATE_A_LINE] fail_lines=$GATE_A_FAILS" >&2
    OVERALL=1
fi
if [ "$GATE_A_PASSES" -eq 0 ] || [ "$GATE_A_FAILS" -ne 0 ]; then
    echo "GATE A COUNT FAILURE: executable_pass=$GATE_A_PASSES fail_lines=$GATE_A_FAILS" >&2
    OVERALL=1
fi
# Probe-command errors propagate; expected Gate B diagnostic FAILs exit 0.
for pair in "gate_b:$GATE_B_EXIT" "default_mode:$DEFAULT_EXIT" "negative_control:$NEG_EXIT" "cpu_gelsd:$CPU_EXIT"; do
    name="${pair%%:*}"
    code="${pair##*:}"
    if [ "$code" -ne 0 ]; then
        echo "COMMAND FAILURE: $name exit=$code" >&2
        OVERALL=1
    fi
done

echo "overall_exit=$OVERALL" >> "$CMD_FILE"
echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$CMD_FILE"

echo "=== final run results ==="
cat "$CMD_FILE"
echo "=== exits: gate_a=$GATE_A_EXIT gate_b=$GATE_B_EXIT default_mode=$DEFAULT_EXIT negative_control=$NEG_EXIT cpu_gelsd=$CPU_EXIT build=$BUILD_EXIT overall=$OVERALL ==="
exit "$OVERALL"
