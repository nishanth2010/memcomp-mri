#!/usr/bin/env bash
# Weeks 13, 14 and 15 at the same time, in two lanes that do not compete for CPU:
#   DMM lane (CPU, most cores)   final DMM round: 6 variants chosen per family on training seeds,
#                                scored on test seeds 0-9, chosen variant also on the integer RTL model
#   RTL lane (1-2 cores)         MLP test vectors, cocotb bit-exact tests of both cores (Icarus Verilog),
#                                mutation check, and Vivado out-of-context synthesis if vivado is on PATH
# Expected on a 16-core machine: about 2 to 3 hours (the DMM lane); the RTL lane takes about 30 minutes.
# No GPU needed.
#
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 09_rtl_reference_cores/run_weeks13_15.sh > weeks13_15_run.log 2>&1 &
#   tail -f weeks13_15_run.log             (Ctrl+C stops watching, not the run)
#
# Simulator setup, once (the script checks and tells you what is missing):
#   pip install cocotb==1.9.2
#   conda install -c conda-forge iverilog      (or: sudo apt install iverilog)
#
# Safe to restart: finished DMM runs are skipped. Detail in logs/weeks13_15/.
set -uo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
RTL_CORES="${RTL_CORES:-2}"        # cores left for the RTL lane
DMM_EXTRA="${DMM_EXTRA:-}"; VEC_EXTRA="${VEC_EXTRA:-}"
VIVADO_PART="${VIVADO_PART:-xc7z020clg400-1}"; VIVADO_CLK_NS="${VIVADO_CLK_NS:-10}"

cd "$MEMWORK"
LOG=logs/weeks13_15
mkdir -p "$LOG"
ABSLOG="$MEMWORK/$LOG"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
for d in 02_split_baselines 03_selection_qubo 04_selection_holdout 05_selection_cost_sweep 06_dmm_benchmarks 07_models_qat_pruning 08_fixed_point_dmm_mlp \
         09_rtl_reference_cores cache dmm_benchmark runs_holdout; do
  [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }
done
NPROC=$(nproc)
DMM_JOBS=$(( NPROC > RTL_CORES + 1 ? NPROC - RTL_CORES - 1 : 1 ))
echo "=== $(stamp)  start: $NPROC cores -> DMM lane $DMM_JOBS processes, RTL lane keeps $RTL_CORES ==="

# ---- toolchain check -------------------------------------------------------------------------
RTL_OK=1
if command -v iverilog > /dev/null; then
  echo "Icarus Verilog: $(iverilog -V 2>&1 | head -1)"
  IVMAJ=$(iverilog -V 2>&1 | head -1 | sed -n 's/.*version \([0-9]*\).*/\1/p')
  [ -n "$IVMAJ" ] && [ "$IVMAJ" -lt 11 ] && { echo "  Icarus $IVMAJ is too old (need 11 or newer): conda install -c conda-forge iverilog"; RTL_OK=0; }
else
  echo "MISSING Icarus Verilog:  conda install -c conda-forge iverilog   (or: sudo apt install iverilog)"; RTL_OK=0
fi
if $PY -c "import cocotb; print('cocotb', cocotb.__version__)" 2> /dev/null && command -v cocotb-config > /dev/null; then :; else
  echo "MISSING cocotb:  pip install cocotb==1.9.2"; RTL_OK=0
fi
command -v make > /dev/null || { echo "MISSING make:  sudo apt install make"; RTL_OK=0; }
if command -v vivado > /dev/null; then echo "Vivado found: synthesis reports will be made"; HAVE_VIVADO=1
else echo "Vivado not on PATH: synthesis skipped (source <Vivado>/settings64.sh first to include it)"; HAVE_VIVADO=0; fi
[ $RTL_OK -eq 1 ] || echo "RTL lane will be SKIPPED; the DMM lane still runs. Install the missing tools and rerun (finished DMM runs are kept)."

run() {  # name logfile command...
  local name=$1 log=$2; shift 2
  echo "[$(stamp)] $name started (progress: tail -f $LOG/$log)"
  if "$@" > "$ABSLOG/$log" 2>&1; then echo "[$(stamp)] $name finished"; else echo "[$(stamp)] $name FAILED, see $LOG/$log"; return 1; fi
}

dmm_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  run "DMM   final round (train choice, test, RTL model)" 13_dmm_final.log \
      $PY 09_rtl_reference_cores/dmm_final.py --jobs "$DMM_JOBS" $DMM_EXTRA
}
rtl_lane() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PY
  [ $RTL_OK -eq 1 ] || return 2
  local rc=0 TB="$MEMWORK/09_rtl_reference_cores/tb"
  run "RTL   MLP test vectors" 13_make_vectors.log $PY 09_rtl_reference_cores/make_vectors.py $VEC_EXTRA || return 1
  ( cd "$TB" && rm -rf sim_build_mlp sim_build_dmm results.xml
    run "RTL   MLP cocotb (all recorded images + 10k random + saturation)" 14_tb_mlp.log \
        env MLP_RESULTS="$TB/mlp_rtl_results.json" make -f Makefile.mlp ) || rc=1
  ( cd "$TB" && run "RTL   DMM cocotb (30 random + corner cases + sg3d_6)" 14_tb_dmm.log \
        env DMM_RESULTS="$TB/dmm_rtl_results.json" make -f Makefile.dmm ) || rc=1
  ( cd "$TB" && run "RTL   mutation check (7 injected bugs must be caught)" 14_mutation.log bash mutation_check.sh ) || rc=1
  grep -h "Mutants caught" "$ABSLOG/14_mutation.log" 2> /dev/null
  if [ $HAVE_VIVADO -eq 1 ]; then
    run "RTL   Vivado out-of-context synthesis ($VIVADO_PART, $VIVADO_CLK_NS ns)" 15_vivado.log \
        vivado -mode batch -nojournal -nolog -source 09_rtl_reference_cores/synth/synth_ooc.tcl \
        -tclargs "$VIVADO_PART" "$VIVADO_CLK_NS" || rc=1
  fi
  return $rc
}

dmm_lane & DMM_PID=$!
rtl_lane; RTL_RC=$?
wait $DMM_PID; DMM_RC=$?

echo; echo "=== $(stamp)  results ==="
[ -f dmm_final/report.md ] && { echo "--- dmm_final/report.md"; cat dmm_final/report.md; } || echo "--- dmm_final/report.md missing"
for f in 09_rtl_reference_cores/tb/mlp_rtl_results.json 09_rtl_reference_cores/tb/dmm_rtl_results.json; do
  [ -f "$f" ] || { echo "--- $f missing"; continue; }
  echo "--- $f"
  $PY - "$f" << 'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
if "cases" in r:
    print(f"DMM core, x_l fraction bits {r['xf']}: {r['passed']} of {r['total']} instances bit-exact")
    for c in r["cases"]:
        print(f"  {c['case']:>16}  n={c['n']:<4} clauses={c['clauses']:<5} {'bit-exact' if c['bit_exact'] else 'MISMATCH ' + str(c['errors'][:1])}"
              f"  k seen {c['k_values']}  x_l at cap {c['xl_at_cap']}")
else:
    for k, v in r.items():
        print(f"  {k}: {v}")
EOF
done
for f in $LOG/14_tb_mlp.log $LOG/14_tb_dmm.log; do [ -f "$f" ] && grep -E "saturation:|TESTS=" "$f"; done
[ -d synth_reports ] && for f in synth_reports/*_utilization.rpt; do
  echo "--- $f"; grep -E "Slice LUTs|Slice Registers|Register as Flip Flop|DSPs|Block RAM Tile" "$f" | head -6; done
[ -d synth_reports ] && grep -H -A3 "WNS(ns)" synth_reports/*_timing.rpt | head -12

echo; echo "=== $(stamp)  pack ==="
rm -f weeks13_15_results.tar.gz
tar czf weeks13_15_results.tar.gz --ignore-failed-read "$LOG" dmm_final \
    $(ls 09_rtl_reference_cores/tb/mlp_rtl_results.json 09_rtl_reference_cores/tb/dmm_rtl_results.json \
2> /dev/null) $( [ -d synth_reports ] && echo synth_reports )
ls -lh weeks13_15_results.tar.gz
if [ $DMM_RC -eq 0 ] && [ $RTL_RC -eq 0 ]; then
  echo; echo "ALL DONE at $(stamp). Results packed in $MEMWORK/weeks13_15_results.tar.gz."
else
  echo; echo "Finished with errors at $(stamp) (DMM $DMM_RC, RTL $RTL_RC; RTL 2 = simulator tools missing)."
  echo "weeks13_15_results.tar.gz was packed anyway; the logs are inside."
fi
