#!/usr/bin/env bash
# Week 4, everything in one go: hold-out CNNs, selection, DMM tuning, tuned selection, summaries.
#
# Start it like this (in the terminal where your usual Python/conda environment is active):
#   cd <repo>          (the repository root is also the working folder)
#   nohup bash 04_selection_holdout/run_week4_all.sh > week4_run.log 2>&1 &
#   tail -f week4_run.log          (Ctrl+C stops watching, not the run)
#
# Safe to restart: finished training folds are skipped. Each step's detail goes to logs/week4/.
# Order: the jobs everything else depends on run first, and the DMM tuning (CPU) runs at the
# same time as the remaining CNN training (GPU). Expected total: about 2 h until tuning ends,
# then a few hours of tuned selection (CPU).
set -euo pipefail

MEMWORK="${MEMWORK:-$(pwd)}"
PY="${PY:-python}"
SEEDS="${SEEDS:-0 1 2}"
ARCHS="${ARCHS:-mobilenet_v3_small resnet18}"
KS="${KS:-1 2 3 4 8 16}"
TUNE_K="${TUNE_K:-2 4 8 16}"
TUNE_TRIALS="${TUNE_TRIALS:-60}"
TRAIN_EXTRA="${TRAIN_EXTRA:-}"     # e.g. "--epochs 2" for a quick test
SEL_EXTRA="${SEL_EXTRA:-}"
TUNE_EXTRA="${TUNE_EXTRA:-}"
MANIFEST="audit_out_v2/split_manifest.csv"

cd "$MEMWORK"
LOG=logs/week4
mkdir -p "$LOG"
step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $* ==="; }
trap 'echo; echo "FAILED at $(date "+%H:%M:%S") (line $LINENO). See the last log in $LOG/."' ERR

step "0. Checks"
for d in 02_split_baselines 03_selection_qubo 04_selection_holdout cache audit_out_v2; do
  [ -e "$d" ] || { echo "Missing $MEMWORK/$d"; exit 1; }
done
$PY -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"
$PY 03_selection_qubo/test_qubo.py > "$LOG/00_test_qubo.log" 2>&1
tail -1 "$LOG/00_test_qubo.log"

FIRST_SEED="${SEEDS%% *}"
train() {  # $1 = seed
  for m in $ARCHS; do
    echo "  training $m seed $1"
    $PY 04_selection_holdout/train_holdout.py --cache cache --manifest "$MANIFEST" --arch "$m" --seed "$1" $TRAIN_EXTRA \
        > "$LOG/10_train_${m}_seed$1.log" 2>&1
    grep -E "test macro-F1|skipping" "$LOG/10_train_${m}_seed$1.log" || true
  done
}

step "1. Train the hold-out CNNs for seed $FIRST_SEED (GPU)"
train "$FIRST_SEED"

step "2. Selection on seed $FIRST_SEED with the default DMM (gives the instances for tuning)"
for m in $ARCHS; do
  $PY 04_selection_holdout/run_selection.py --arch "$m" --seed "$FIRST_SEED" --K $KS --out selection_holdout $SEL_EXTRA \
      > "$LOG/20_select_default_${m}.log" 2>&1
  grep -E "^  K=|DMM energy gap|reference" "$LOG/20_select_default_${m}.log" || true
done
$PY 03_selection_qubo/summarize_selection.py --sel selection_holdout --out selection_holdout_results > "$LOG/21_summary_default.log" 2>&1

step "3. DMM tuning on the CPU, while the other seeds train on the GPU at the same time"
$PY 04_selection_holdout/dmm_tune.py --sel selection_holdout --K $TUNE_K --trials "$TUNE_TRIALS" $TUNE_EXTRA \
    > "$LOG/30_dmm_tune.log" 2>&1 &
TUNE_PID=$!
for s in $SEEDS; do [ "$s" = "$FIRST_SEED" ] || train "$s"; done
echo "  training finished; waiting for the DMM tuning (progress: tail -f $LOG/30_dmm_tune.log)"
wait "$TUNE_PID"
tail -5 "$LOG/30_dmm_tune.log"

step "4. Selection with the tuned DMM, all seeds, models and folds"
for s in $SEEDS; do for m in $ARCHS; do
  echo "  selecting $m seed $s"
  $PY 04_selection_holdout/run_selection.py --arch "$m" --seed "$s" --K $KS --dmm-params dmm_tuning/best_params.json \
      --out selection_tuned $SEL_EXTRA > "$LOG/40_select_tuned_${m}_seed${s}.log" 2>&1
done; done
$PY 03_selection_qubo/summarize_selection.py --sel selection_tuned --out selection_tuned_results > "$LOG/41_summary_tuned.log" 2>&1

step "5. Pack the files to upload"
rm -f week4_results.tar.gz
tar czf week4_results.tar.gz selection_holdout_results selection_tuned_results dmm_tuning "$LOG" \
    runs_holdout/*/seed*/outer*/metrics.json
ls -lh week4_results.tar.gz
echo
echo "ALL DONE at $(date '+%Y-%m-%d %H:%M:%S'). Results packed in $MEMWORK/week4_results.tar.gz."
