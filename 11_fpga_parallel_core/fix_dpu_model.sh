#!/usr/bin/env bash
# GPU WORKSTATION ONLY. Re-exports and re-compiles the DPU model at batch size 1.
# Why: the first compile used a model recorded at batch size 16, so vai_c_xir put every convolution on
# the ARM CPU (21 subgraphs, only 8 small ones on the DPU). This reuses the existing calibration and the
# INT8 embeddings / board bundle (they are not affected), so it only takes ~5-10 min:
#   1. test-mode quantizer, one forward pass at batch 1, export EmbedNet_int.xmodel
#   2. vai_c_xir for KV260 and ZCU104, then a check that the backbone is ONE DPU subgraph with no
#      convolution on the CPU
#   3. copies the new .xmodel into board_kit_kv260/ and board_kit_zcu104/, packs dpu_fix_results.tar.gz
# Run from the repository root:
#   nohup bash 11_fpga_parallel_core/fix_dpu_model.sh > logs/weeks19_21/dpu_fix.log 2>&1 &
set -u
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK=vitis_ai_work
echo "$(date) DPU model re-export at batch size 1"
[ -d "$WORK/quantized" ] || { echo "no calibration in $WORK/quantized: run run_gpu_workstation.sh"; exit 1; }
if command -v podman > /dev/null; then podman unshare chown -R 0:0 "$WORK" 2>/dev/null || true; fi
mkdir -p "$WORK/compiled_batch16_old"
mv "$WORK"/compiled/* "$WORK/compiled_batch16_old/" 2>/dev/null
rm -f "$WORK"/quantized/EmbedNet_int.xmodel "$WORK"/compiled_*.log
df -h "$WORK" | tail -1
VAI_STEP=export bash "$W/vitis_ai/run_vitis_ai.sh"; rc=$?
for b in kv260 zcu104; do
  if [ -f "$WORK/compiled/$b/memcomp_r18.xmodel" ] && [ -d "board_kit_$b" ]; then
    cp "$WORK/compiled/$b/memcomp_r18.xmodel" "board_kit_$b/" && echo "board_kit_$b: new xmodel copied"
  fi
done
tar czf dpu_fix_results.tar.gz logs/weeks19_21/dpu_fix.log "$WORK"/compiled_*.log "$WORK"/compiled/*/meta.json \
    "$WORK"/compiled/*/md5sum.txt 2>/dev/null
[ $rc = 0 ] && echo "$(date) done: DPU model OK -> upload dpu_fix_results.tar.gz" \
            || echo "$(date) DPU model check FAILED (exit $rc) -> upload dpu_fix_results.tar.gz"
