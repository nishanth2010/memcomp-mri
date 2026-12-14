#!/usr/bin/env bash
# Weeks 7, 8 and 9 at the same time, in two lanes that do not compete:
#   CPU lane: week 7 = DMM step-scaling study (long, all cores but a few) + low-bit precision sweep
#   GPU lane: week 8 = quantisation-aware training, then week 9 = last-stage pruning + fine-tuning
# The GPU lane keeps a few CPU cores for its data loading; the CPU lane gets the rest, one thread
# per process. Expected: GPU lane about 3 to 5 h, CPU lane several hours (the SK-256 runs are longest).
#
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 07_models_qat_pruning/run_weeks7_9.sh > weeks7_9_run.log 2>&1 &
#   tail -f weeks7_9_run.log               (Ctrl+C stops watching, not the run)
#
# Safe to restart: finished QAT configs and pruned models are skipped. Detail in logs/weeks7_9/.
set -uo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
SEEDS="${SEEDS:-0 1 2}"
GPU_CORES="${GPU_CORES:-6}"                # cores left for the GPU lane (data loading)
SCALING_EXTRA="${SCALING_EXTRA:-}"         # e.g. "--checkpoints 5000 20000 --seeds 1" for a quick test
LOWBIT_EXTRA="${LOWBIT_EXTRA:-}"
QAT_EXTRA="${QAT_EXTRA:-}"                 # e.g. "--epochs 1"
PRUNE_EXTRA="${PRUNE_EXTRA:-}"

cd "$MEMWORK"
LOG=logs/weeks7_9
mkdir -p "$LOG"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
for d in 02_split_baselines 03_selection_qubo 04_selection_holdout 05_selection_cost_sweep 06_dmm_benchmarks 07_models_qat_pruning cache audit_out_v2 runs_holdout; do
  [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }
done
NPROC=$(nproc)
CPU_JOBS=$(( NPROC > GPU_CORES + 2 ? NPROC - GPU_CORES - 1 : 1 ))
echo "=== $(stamp)  start: $NPROC cores -> $CPU_JOBS DMM processes + 1 low-bit process; GPU lane keeps $GPU_CORES ==="
$PY -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"
[ -f dmm_benchmark/tuned_params.json ] && echo "Week-6 tuned DMM parameters found." \
  || echo "NOTE: dmm_benchmark/tuned_params.json not found; the scaling study uses the week-4 parameters."

cpu_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  echo "[CPU] $(stamp) week 7: low-bit sweep started"
  ( $PY 07_models_qat_pruning/lowbit_sweep.py $LOWBIT_EXTRA > "$LOG/71_lowbit.log" 2>&1 \
      && echo "[CPU] $(stamp) low-bit sweep finished" || echo "[CPU] $(stamp) low-bit sweep FAILED, see $LOG/71_lowbit.log" ) &
  local lb=$!
  echo "[CPU] $(stamp) week 7: DMM step-scaling started (progress: tail -f $LOG/70_scaling.log)"
  if $PY 07_models_qat_pruning/dmm_scaling.py --jobs "$CPU_JOBS" $SCALING_EXTRA > "$LOG/70_scaling.log" 2>&1; then
    echo "[CPU] $(stamp) DMM step-scaling finished"
  else
    echo "[CPU] $(stamp) DMM step-scaling FAILED, see $LOG/70_scaling.log"; wait $lb; return 1
  fi
  wait $lb
}

gpu_lane() {
  export OMP_NUM_THREADS=2
  local sd; sd=$(echo $SEEDS)
  echo "[GPU] $(stamp) week 8: QAT started (progress: tail -f $LOG/80_qat.log)"
  if ! $PY 07_models_qat_pruning/qat_train.py --seeds $sd $QAT_EXTRA > "$LOG/80_qat.log" 2>&1; then
    echo "[GPU] $(stamp) QAT FAILED, see $LOG/80_qat.log (continuing with week 9)"
  else
    echo "[GPU] $(stamp) QAT finished"
  fi
  echo "[GPU] $(stamp) week 9: pruning + fine-tuning started (progress: tail -f $LOG/90_prune.log)"
  if ! $PY 07_models_qat_pruning/prune_ft.py --seeds $sd $PRUNE_EXTRA > "$LOG/90_prune.log" 2>&1; then
    echo "[GPU] $(stamp) pruning FAILED, see $LOG/90_prune.log"; return 1
  fi
  echo "[GPU] $(stamp) pruning finished"
}

cpu_lane & CPU_PID=$!
gpu_lane & GPU_PID=$!
wait $CPU_PID; CPU_RC=$?
wait $GPU_PID; GPU_RC=$?

echo; echo "=== $(stamp)  reports ==="
for r in lowbit_sweep/report.md dmm_scaling/report.md runs_qat/report.md runs_pruned/report.md; do
  [ -f "$r" ] && { echo "--- $r"; cat "$r"; } || echo "--- $r missing"
done

echo; echo "=== $(stamp)  pack ==="
rm -f weeks7_9_results.tar.gz
tar czf weeks7_9_results.tar.gz --ignore-failed-read "$LOG" lowbit_sweep dmm_scaling \
    $(ls runs_qat/report.md runs_qat/all_results.csv runs_pruned/report.md runs_pruned/all_results.csv 2>/dev/null) \
    $(find runs_qat runs_pruned -name 'metrics.json' -o -name 'results.csv' -o -name 'train_log.csv' 2>/dev/null)
ls -lh weeks7_9_results.tar.gz
if [ $CPU_RC -eq 0 ] && [ $GPU_RC -eq 0 ]; then
  echo; echo "ALL DONE at $(stamp). Results packed in $MEMWORK/weeks7_9_results.tar.gz."
else
  echo; echo "Finished with errors at $(stamp) (CPU lane $CPU_RC, GPU lane $GPU_RC). weeks7_9_results.tar.gz was packed anyway; the logs are inside."
fi
