#!/usr/bin/env bash
# Weeks 22-29, GPU workstation: everything from the Q1 strategy that does not need a board.
# Run from the repository root. Stages (each can be run alone; finished parts are skipped on a re-run):
#   fetch   download the external sets into external_raw/        (bash 13_external_validation_bench/run.sh fetch)
#   bench   x86 CPU / GPU latency, power and energy baselines    (run while the machine is otherwise idle)
#   ext     every external_raw/*.zip: prepare -> screen vs Figshare -> E12a + E12b
#   char    DMM characterisation: accuracy-to-solution, time-to-target, trap and scaling figures
#   pack    q1_gpu_results.tar.gz to upload
#   all     bench, ext, char, pack (in this order)
#   dpu25   OPTIONAL: re-quantise and compile the DPU model with Vitis AI 2.5 (for the DPU-PYNQ runtime)
set -u
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
J="${JOBS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}"
mkdir -p logs/weeks22_29
log() { echo "$(date '+%F %T') $*"; }
need() { [ -e "$1" ] || { log "missing $1 - $2"; return 1; }; }

stage_fetch() { bash "$S/ext_fetch.sh"; }

stage_bench() {
  [ -f bench/bench_x86_gpu.json ] && { log "bench: done already"; return; }
  log "bench: x86 / GPU baselines"
  python "$S/bench_x86_gpu.py" 2>&1 | tee logs/weeks22_29/bench.log
}

stage_ext() {
  local n=0
  for z in external_raw/*.zip external_raw/*/; do
    [ -e "$z" ] || continue
    name="$(basename "${z%.zip}")"; name="${name%/}"
    n=$((n+1))
    log "ext: $name"
    [ -f "external/$name/index.csv" ] || python "$S/ext_prepare.py" --name "$name" --input "${z%/}" \
        2>&1 | tee "logs/weeks22_29/prepare_$name.log" || continue
    [ -f "external/$name/screen.csv" ] || python "$S/ext_screen.py" --name "$name" \
        2>&1 | tee "logs/weeks22_29/screen_$name.log" || continue
    python "$S/ext_eval.py" --name "$name" --jobs "$J" 2>&1 | tee "logs/weeks22_29/eval_$name.log"
  done
  [ $n -gt 0 ] || log "ext: nothing in external_raw/ (run: bash 13_external_validation_bench/run.sh fetch)"
}

stage_char() {
  mkdir -p characterisation
  if [ -f selection_hw/all_results.csv ]; then
    python "$S/char_solution.py" --e12b external/*/e12b.csv 2>&1 | tee logs/weeks22_29/char_solution.log
  else
    log "char: selection_hw/all_results.csv not found (weeks 16-18 results) - accuracy-to-solution skipped"
  fi
  python "$S/char_trap.py" 2>&1 | tee logs/weeks22_29/char_trap.log
  python "$S/char_ttt.py" --jobs "$J" 2>&1 | tee logs/weeks22_29/char_ttt.log
}

stage_pack() {
  tar czf q1_gpu_results.tar.gz --exclude='*.npy' --exclude='*/emb/*' --exclude='*/_work/*' \
      bench characterisation logs/weeks22_29 $(ls -d external/* 2>/dev/null) 2>/dev/null
  log "pack: q1_gpu_results.tar.gz ($(du -h q1_gpu_results.tar.gz | cut -f1)) - upload this file"
}

stage_dpu25() {
  free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  [ "$free_gb" -ge 25 ] || { log "dpu25: only ${free_gb} GB free, need 25 GB for the Vitis AI 2.5 image"; return 1; }
  need vitis_ai_work/inputs_224.npy "run weeks 19-21 first" || return 1
  W=vitis_ai_work_vai25; mkdir -p $W
  for f in inputs_224.npy model.pt sel_embeddings.npz prep_info.json; do [ -e $W/$f ] || ln -s ../vitis_ai_work/$f $W/$f; done
  VAI_IMAGE=docker.io/xilinx/vitis-ai-cpu:2.5 WORK=$W bash 11_fpga_parallel_core/vitis_ai/run_vitis_ai.sh 2>&1 | tee logs/weeks22_29/dpu25.log
  tar czf dpu25_results.tar.gz logs/weeks22_29/dpu25.log $W/quantize_report.json $W/compiled_*.log $W/compiled/*/meta.json 2>/dev/null
  log "dpu25: upload dpu25_results.tar.gz"
}

case "${1:-all}" in
  fetch) stage_fetch ;; bench) stage_bench ;; ext) stage_ext ;; char) stage_char ;; pack) stage_pack ;; dpu25) stage_dpu25 ;;
  all) log "start (jobs $J)"; stage_bench; stage_ext; stage_char; stage_pack; log "all done" ;;
  *) echo "usage: bash 13_external_validation_bench/run.sh fetch|bench|ext|char|pack|all|dpu25"; exit 1 ;;
esac
