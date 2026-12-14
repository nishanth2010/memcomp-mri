#!/usr/bin/env bash
# Weeks 16, 17 and 18: experiments E7-E10 on the real MRI selection QUBOs, an RTL spot check on one of
# them, and the consolidated E1-E12 table with the paper figures. Two lanes, no GPU:
#   CPU lane   selection_hw.py: tabu, greedy, SA, simulated bifurcation, Gurobi (if licensed), GA, PSO,
#              DMM float (2 variants) and the DMM RTL integer model (2 variants), every hold-out model,
#              fp32 and W4A4-QAT embeddings, K = 4, 8, 16; every mask scored with the integer MLP
#   RTL lane   one real selection instance (192 variables, about 37k clauses) through rtl/dmm_core.v in
#              cocotb, bit for bit against the integer model
#   Final      e_table.py: E1-E12 table + accuracy-cost frontier + solver figure
# Expected on a 16-core machine: about 2 to 2.5 hours.
#
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 10_selection_hw_etable/run_weeks16_18.sh > weeks16_18_run.log 2>&1 &
#   tail -f weeks16_18_run.log             (Ctrl+C stops watching, not the run)
#
# Optional, for the exact solver in E7: a free academic Gurobi licence (pip install gurobipy, then
# grbgetkey <key>). The pip package's built-in licence is too small for these QUBOs and is skipped.
# Safe to restart: finished models are skipped. Detail in logs/weeks16_18/.
set -uo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
RTL_CORES="${RTL_CORES:-2}"
SEL_EXTRA="${SEL_EXTRA:-}"; TABLE_EXTRA="${TABLE_EXTRA:-}"

cd "$MEMWORK"
LOG=logs/weeks16_18
mkdir -p "$LOG"
ABSLOG="$MEMWORK/$LOG"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
for d in 02_split_baselines 03_selection_qubo 04_selection_holdout 05_selection_cost_sweep 06_dmm_benchmarks 07_models_qat_pruning 08_fixed_point_dmm_mlp \
         09_rtl_reference_cores 10_selection_hw_etable cache runs_holdout mlp_fixed; do
  [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }
done
NPROC=$(nproc)
SEL_JOBS=$(( NPROC > RTL_CORES + 1 ? NPROC - RTL_CORES - 1 : 1 ))
echo "=== $(stamp)  start: $NPROC cores -> selection lane $SEL_JOBS processes, RTL lane keeps $RTL_CORES ==="
[ -d runs_qat ] || echo "NOTE: runs_qat/ not found; only fp32 embeddings are used."
RTL_OK=1
command -v iverilog > /dev/null && $PY -c "import cocotb" 2> /dev/null && command -v cocotb-config > /dev/null || {
  echo "Icarus Verilog or cocotb missing: RTL spot check skipped (see weeks 13-15 setup)."; RTL_OK=0; }
$PY -c "import matplotlib" 2> /dev/null || echo "NOTE: matplotlib missing (pip install matplotlib): figures will be skipped."

run() {  # name logfile command...
  local name=$1 log=$2; shift 2
  echo "[$(stamp)] $name started (progress: tail -f $LOG/$log)"
  if "$@" > "$ABSLOG/$log" 2>&1; then echo "[$(stamp)] $name finished"; else echo "[$(stamp)] $name FAILED, see $LOG/$log"; return 1; fi
}

sel_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  run "CPU   E7-E10 selection solvers" 16_selection_hw.log $PY 10_selection_hw_etable/selection_hw.py --jobs "$SEL_JOBS" $SEL_EXTRA
}
rtl_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  [ $RTL_OK -eq 1 ] || return 2
  local TB="$MEMWORK/10_selection_hw_etable/tb"
  run "RTL   dump one real selection instance" 17_dump_case.log \
      $PY 10_selection_hw_etable/selection_hw.py --dump-rtl-case "$TB/sel_case.npz" || return 1
  ( cd "$TB" && rm -rf sim_build_dmm_sel && run "RTL   dmm_core.v on the selection instance (cocotb)" 17_tb_dmm_sel.log \
      env DMM_SEL_CASE="$TB/sel_case.npz" DMM_SEL_RESULTS="$TB/dmm_sel_rtl_results.json" make -f Makefile.dmm_sel )
}

sel_lane & SEL_PID=$!
rtl_lane; RTL_RC=$?
wait $SEL_PID; SEL_RC=$?
run "FINAL E1-E12 table and figures" 18_e_table.log $PY 10_selection_hw_etable/e_table.py $TABLE_EXTRA; TAB_RC=$?
[ -d runs_qat ] && $PY 10_selection_hw_etable/e_table.py --source qat_w4a4 --out e_table_qat_w4a4 $TABLE_EXTRA > "$ABSLOG/18_e_table_qat.log" 2>&1

echo; echo "=== $(stamp)  results ==="
for r in selection_hw/report.md e_table/e_table.md e_table_qat_w4a4/e_table.md; do
  [ -f "$r" ] && { echo "--- $r"; cat "$r"; } || echo "--- $r missing"
done
[ -f 10_selection_hw_etable/tb/dmm_sel_rtl_results.json ] && { echo "--- RTL spot check"; cat 10_selection_hw_etable/tb/dmm_sel_rtl_results.json; }
grep -h "TESTS=" "$ABSLOG/17_tb_dmm_sel.log" 2> /dev/null

echo; echo "=== $(stamp)  pack ==="
rm -f weeks16_18_results.tar.gz
tar czf weeks16_18_results.tar.gz --ignore-failed-read "$LOG" e_table \
    $(ls -d e_table_qat_w4a4 selection_hw/report.md selection_hw/all_results.csv 10_selection_hw_etable/tb/dmm_sel_rtl_results.json 2> /dev/null) \
    $(find selection_hw \( -name preds.npz -o -name results.csv \) 2> /dev/null)
ls -lh weeks16_18_results.tar.gz
if [ $SEL_RC -eq 0 ] && [ $RTL_RC -eq 0 ] && [ $TAB_RC -eq 0 ]; then
  echo; echo "ALL DONE at $(stamp). Results packed in $MEMWORK/weeks16_18_results.tar.gz."
else
  echo; echo "Finished with errors at $(stamp) (selection $SEL_RC, RTL $RTL_RC, table $TAB_RC; RTL 2 = simulator missing)."
  echo "weeks16_18_results.tar.gz was packed anyway; the logs are inside."
fi
