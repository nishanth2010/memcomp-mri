#!/usr/bin/env bash
# Week 5 in one go: accuracy-cost frontier (l3 sweep) with tabu and the greedy swap baseline.
# CPU only, uses the week-4 hold-out models in runs_holdout/. About 5-15 minutes in total.
#
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 05_selection_cost_sweep/run_week5_all.sh > week5_run.log 2>&1 &
#   tail -f week5_run.log
set -euo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
SEEDS="${SEEDS:-0 1 2}"
ARCHS="${ARCHS:-mobilenet_v3_small resnet18}"
KS="${KS:-2 4 8 16}"
L3S="${L3S:-0 0.1 0.3 1 3}"
EXTRA="${EXTRA:-}"
cd "$MEMWORK"
LOG=logs/week5; mkdir -p "$LOG"
step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $* ==="; }
trap 'echo; echo "FAILED at $(date "+%H:%M:%S") (line $LINENO). Send week5_run.log and the newest file in $LOG/."' ERR

step "0. Checks"
for d in 02_split_baselines 03_selection_qubo 04_selection_holdout 05_selection_cost_sweep runs_holdout; do
  [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }
done

step "1. Cost sweep (l3 = $L3S; K = $KS)"
for s in $SEEDS; do for m in $ARCHS; do
  echo "  $m seed $s"
  $PY 05_selection_cost_sweep/cost_sweep.py --arch "$m" --seed "$s" --K $KS --l3 $L3S $EXTRA > "$LOG/10_sweep_${m}_seed${s}.log" 2>&1
done; done

step "2. Summary"
$PY 05_selection_cost_sweep/summarize_sweep.py --sweep cost_sweep --out cost_sweep_results > "$LOG/20_summary.log" 2>&1
tail -4 "$LOG/20_summary.log"

step "3. Pack the files to upload"
rm -f week5_results.tar.gz
tar czf week5_results.tar.gz cost_sweep_results "$LOG"
ls -lh week5_results.tar.gz
echo; echo "ALL DONE at $(date '+%Y-%m-%d %H:%M:%S'). Results packed in $MEMWORK/week5_results.tar.gz."
