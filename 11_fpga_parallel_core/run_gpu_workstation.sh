#!/usr/bin/env bash
# GPU WORKSTATION ONLY (Ubuntu, <repo>). No Vivado here; Vivado work: 11_fpga_parallel_core/run_vivado.sh
# on the Vivado 2023 machine. This finishes what is pending on the workstation:
#   1. network inputs (prep_inputs.py)                                   ~1 min
#   2. Vitis AI 3.5 in podman/docker: INT8 quantisation of ResNet-18 +    20-60 min (+ first image pull, ~10 GB)
#      DPU compile for KV260 and ZCU104 (vai_c_xir)
#   3. board bundle with the INT8 embeddings (export_board_data.py)       ~1 min
#   4. emulated board run on the INT8 bundle (P = 32 and 64)              ~1 min
#   5. packs gpu_ws_results.tar.gz (upload) and the CNN part of the board kits
# Run from the repository root:
#   nohup bash 11_fpga_parallel_core/run_gpu_workstation.sh > logs/weeks19_21/gpu_ws.log 2>&1 &
# The cocotb tests already passed on 2026-11-29 and are not rerun.
set -u
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-runs_holdout/resnet18/seed0/outer0}"
mkdir -p logs/weeks19_21
echo "$(date) GPU workstation part; model $MODEL"
python "$W/prep_inputs.py" --model "$MODEL" --out vitis_ai_work || exit 1
VAI_OK=0
if command -v docker > /dev/null || command -v podman > /dev/null; then
  bash "$W/vitis_ai/run_vitis_ai.sh" && VAI_OK=1
else
  echo "neither docker nor podman found: install podman (sudo apt install podman) and rerun"
fi
if [ "$VAI_OK" = 1 ] && [ -f vitis_ai_work/q_embeddings.npz ]; then
  python "$W/export_board_data.py" --work vitis_ai_work --train-on int8 --out board_bundle || exit 1
else
  echo "Vitis AI step did not finish: bundle stays on fp32 embeddings"
  python "$W/export_board_data.py" --work vitis_ai_work --train-on fp32 --out board_bundle || exit 1
fi
for P in 32 64; do
  python "$W/board/run_board.py" --bundle board_bundle/board_bundle.npz --emulate --P $P --xf 22 --out "board_emulated_P$P"
done
# CNN half of the board kits (the overlay half comes from the Vivado machine)
for b in kv260 zcu104; do
  K="board_kit_$b"; mkdir -p "$K"
  cp "$W"/board/*.py "$W"/board/run_on_board.sh board_bundle/board_bundle.npz board_bundle/bundle_info.json "$K"/
  cp vitis_ai_work/compiled/$b/memcomp_r18.xmodel "$K"/ 2>/dev/null && echo "$K: xmodel added"
done
tar czf gpu_ws_results.tar.gz logs/weeks19_21/gpu_ws.log vitis_ai_work/quantize_report.json vitis_ai_work/prep_info.json \
    vitis_ai_work/compiled/*/meta.json vitis_ai_work/compiled/*/md5sum.txt board_bundle/bundle_info.json \
    board_emulated_P*/board_report.md board_emulated_P*/board_results.json 2>/dev/null
echo "$(date) done -> upload gpu_ws_results.tar.gz"
