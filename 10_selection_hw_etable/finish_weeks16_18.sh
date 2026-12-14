#!/usr/bin/env bash
# Finishes a weeks 16-18 run that stopped early: re-runs only the models without results (the RTL spot
# check is not repeated), rebuilds the tables and packs weeks16_18_results_v2.tar.gz with every per-model result.
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 10_selection_hw_etable/finish_weeks16_18.sh > weeks16_18_finish.log 2>&1 &
set -uo pipefail
MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
cd "$MEMWORK"
LOG=logs/weeks16_18
mkdir -p "$LOG"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[$(date '+%F %T')] selection_hw.py (finished models are skipped)"
$PY 10_selection_hw_etable/selection_hw.py --jobs "${SEL_JOBS:-4}" ${SEL_EXTRA:-} > "$LOG/16_selection_hw_finish.log" 2>&1; RC=$?
tail -3 "$LOG/16_selection_hw_finish.log"
echo "[$(date '+%F %T')] tables"
$PY 10_selection_hw_etable/e_table.py > "$LOG/18_e_table.log" 2>&1
[ -d runs_qat ] && $PY 10_selection_hw_etable/e_table.py --source qat_w4a4 --out e_table_qat_w4a4 > "$LOG/18_e_table_qat.log" 2>&1
rm -f weeks16_18_results_v2.tar.gz
tar czf weeks16_18_results_v2.tar.gz --ignore-failed-read "$LOG" e_table \
    $(ls -d e_table_qat_w4a4 selection_hw/report.md selection_hw/all_results.csv 10_selection_hw_etable/tb/dmm_sel_rtl_results.json 2> /dev/null) \
    $(find selection_hw \( -name preds.npz -o -name results.csv \) 2> /dev/null)
ls -lh weeks16_18_results_v2.tar.gz
echo "[$(date '+%F %T')] done (selection exit code $RC). Upload $MEMWORK/weeks16_18_results_v2.tar.gz."
