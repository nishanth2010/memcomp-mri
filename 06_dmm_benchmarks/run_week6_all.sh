#!/usr/bin/env bash
# Week 6 in one go: DMM benchmark on hard instances (CPU only, no MRI data needed).
# Uses all CPU cores but one. Expected: several hours to a day, depending on the machine.
#
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 06_dmm_benchmarks/run_week6_all.sh > week6_run.log 2>&1 &
#   tail -f week6_run.log
set -euo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
EXTRA_KSAT="${EXTRA_KSAT:-}"
EXTRA_TUNE="${EXTRA_TUNE:-}"
EXTRA_RUN="${EXTRA_RUN:-}"
cd "$MEMWORK"
LOG=logs/week6; mkdir -p "$LOG"
step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $* ==="; }
trap 'echo; echo "FAILED at $(date "+%H:%M:%S") (line $LINENO). Send week6_run.log and the newest file in $LOG/."' ERR
for d in 03_selection_qubo 06_dmm_benchmarks; do [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }; done

step "1. Reference check: DMM on satisfiable random 3-SAT"
$PY 06_dmm_benchmarks/bench_dmm.py ksat $EXTRA_KSAT 2>&1 | tee "$LOG/10_ksat.log"

step "2. Tune the DMM per family on training instances"
$PY 06_dmm_benchmarks/bench_dmm.py tune $EXTRA_TUNE 2>&1 | tee "$LOG/20_tune.log"

step "3. Test instances: DMM vs SA, tabu, greedy (all families and sizes)"
$PY 06_dmm_benchmarks/bench_dmm.py run $EXTRA_RUN > "$LOG/30_run.log" 2>&1
tail -3 "$LOG/30_run.log"

step "4. Report"
$PY 06_dmm_benchmarks/bench_dmm.py report 2>&1 | tee "$LOG/40_report.log"

step "5. Pack"
rm -f week6_results.tar.gz
tar czf week6_results.tar.gz dmm_benchmark/*.csv dmm_benchmark/*.md dmm_benchmark/*.json dmm_benchmark/tune "$LOG"
ls -lh week6_results.tar.gz
echo; echo "ALL DONE at $(date '+%Y-%m-%d %H:%M:%S'). Results packed in $MEMWORK/week6_results.tar.gz."
