#!/usr/bin/env bash
# Weeks 10, 11 and 12 at the same time, in lanes that do not compete for CPU or GPU:
#   GPU lane        week 10: MobileNetV3 quantiser fix (layer sensitivity + QAT with new activation ranges)
#   DMM lane (CPU)  week 10: DMM diagnostic and controls, then week 11: fixed-point DMM golden model
#   Selection lane  week 10: mixed-precision QUBO with 1-3 bit options, then week 12: GA/PSO + ablations
#   Final stage     week 11: integer K->32->3 MLP (needs the GPU and selection lanes), then week 12: statistics
# Expected on a 16-core machine with a GPU: about 2 to 3 hours.
#
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 08_fixed_point_dmm_mlp/run_weeks10_12.sh > weeks10_12_run.log 2>&1 &
#   tail -f weeks10_12_run.log             (Ctrl+C stops watching, not the run)
#
# Safe to restart: finished models and configs are skipped. Detail in logs/weeks10_12/.
set -uo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
SEEDS="${SEEDS:-0 1 2}"
GPU_CORES="${GPU_CORES:-6}"        # cores left for the GPU lane's data loading
SEL_JOBS="${SEL_JOBS:-3}"          # processes for the selection lane
MLP_JOBS="${MLP_JOBS:-6}"          # processes for the final MLP stage
DIAG_EXTRA="${DIAG_EXTRA:-}"; FIXED_EXTRA="${FIXED_EXTRA:-}"; SWEEP_EXTRA="${SWEEP_EXTRA:-}"
W12_EXTRA="${W12_EXTRA:-}"; QAT_EXTRA="${QAT_EXTRA:-}"; MLP_EXTRA="${MLP_EXTRA:-}"; STATS_EXTRA="${STATS_EXTRA:-}"

cd "$MEMWORK"
LOG=logs/weeks10_12
mkdir -p "$LOG"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
for d in 02_split_baselines 03_selection_qubo 04_selection_holdout 05_selection_cost_sweep 06_dmm_benchmarks 07_models_qat_pruning 08_fixed_point_dmm_mlp \
         cache audit_out_v2 runs_holdout; do
  [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }
done
NPROC=$(nproc)
DMM_JOBS=$(( NPROC > GPU_CORES + SEL_JOBS + 1 ? NPROC - GPU_CORES - SEL_JOBS : 1 ))
echo "=== $(stamp)  start: $NPROC cores -> DMM lane $DMM_JOBS, selection lane $SEL_JOBS, GPU lane keeps $GPU_CORES ==="
$PY -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"
[ -d runs_qat ] && echo "Week-8 QAT models found (used by the MLP stage)." || echo "NOTE: runs_qat/ not found; the MLP stage uses FP32 and week-10 embeddings only."
SD=$(echo $SEEDS)

run() {  # name logfile command...
  local name=$1 log=$2; shift 2
  echo "[$(stamp)] $name started (progress: tail -f $LOG/$log)"
  if "$@" > "$LOG/$log" 2>&1; then echo "[$(stamp)] $name finished"; else echo "[$(stamp)] $name FAILED, see $LOG/$log"; return 1; fi
}

gpu_lane() {
  export OMP_NUM_THREADS=2
  run "GPU   week 10 quantiser fix" 10_qat_v2.log $PY 08_fixed_point_dmm_mlp/qat_v2.py --seeds $SD $QAT_EXTRA
}
dmm_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  local rc=0
  run "DMM   week 10 diagnostic + controls" 10_dmm_diag.log $PY 08_fixed_point_dmm_mlp/dmm_diag.py --jobs "$DMM_JOBS" $DIAG_EXTRA || rc=1
  run "DMM   week 11 fixed-point golden model" 11_dmm_fixed.log $PY 08_fixed_point_dmm_mlp/dmm_fixed.py --jobs "$DMM_JOBS" $FIXED_EXTRA || rc=1
  return $rc
}
sel_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  local rc=0
  run "SEL   week 10 mixed-precision sweep" 10_mp_sweep.log $PY 08_fixed_point_dmm_mlp/mp_sweep.py --seeds $SD --jobs "$SEL_JOBS" $SWEEP_EXTRA || rc=1
  run "SEL   week 12 GA/PSO + ablations" 12_sel_week12.log $PY 08_fixed_point_dmm_mlp/sel_week12.py --seeds $SD --jobs "$SEL_JOBS" $W12_EXTRA || rc=1
  return $rc
}

gpu_lane & GPU_PID=$!
dmm_lane & DMM_PID=$!
sel_lane & SEL_PID=$!
wait $GPU_PID; GPU_RC=$?
wait $SEL_PID; SEL_RC=$?
(
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  run "FINAL week 11 integer MLP" 11_mlp_fixed.log $PY 08_fixed_point_dmm_mlp/mlp_fixed.py --seeds $SD --jobs "$MLP_JOBS" $MLP_EXTRA \
    && run "FINAL week 12 statistics" 12_stats.log $PY 08_fixed_point_dmm_mlp/stats.py $STATS_EXTRA
); FIN_RC=$?
wait $DMM_PID; DMM_RC=$?

echo; echo "=== $(stamp)  reports ==="
for r in dmm_diag/report.md dmm_fixed/report.md runs_qat_v2/report.md mp_sweep/report.md mlp_fixed/report.md \
         sel_week12/report.md stats/report.md; do
  [ -f "$r" ] && { echo "--- $r"; cat "$r"; } || echo "--- $r missing"
done

echo; echo "=== $(stamp)  pack ==="
rm -f weeks10_12_results.tar.gz
tar czf weeks10_12_results.tar.gz --ignore-failed-read "$LOG" dmm_diag dmm_fixed stats \
    $(ls runs_qat_v2/report.md runs_qat_v2/all_results.csv runs_qat_v2/sensitivity.csv mp_sweep/report.md mp_sweep/all_results.csv \
         mlp_fixed/report.md mlp_fixed/all_results.csv sel_week12/report.md sel_week12/all_results.csv 2>/dev/null)
ls -lh weeks10_12_results.tar.gz
if [ $GPU_RC -eq 0 ] && [ $DMM_RC -eq 0 ] && [ $SEL_RC -eq 0 ] && [ $FIN_RC -eq 0 ]; then
  echo; echo "ALL DONE at $(stamp). Results packed in $MEMWORK/weeks10_12_results.tar.gz."
else
  echo; echo "Finished with errors at $(stamp) (GPU $GPU_RC, DMM $DMM_RC, selection $SEL_RC, final $FIN_RC)."
  echo "weeks10_12_results.tar.gz was packed anyway; the logs are inside."
fi
