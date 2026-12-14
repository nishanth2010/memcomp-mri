#!/usr/bin/env bash
# Vitis AI step (CNN -> DPU): INT8 quantisation in the Vitis AI 3.5 PyTorch docker, then vai_c_xir for the
# DPUCZDX8G of the KV260 and ZCU104 (the DPU of the PYNQ-DPU overlays).
#   bash 11_fpga_parallel_core/vitis_ai/run_vitis_ai.sh            (from the repository root; needs docker + the image)
# Image: docker pull docker.io/xilinx/vitis-ai-pytorch-cpu:latest   (3.5; CPU is enough: ~20-40 min)
# Override: VAI_IMAGE=..., ARCH_KV260=/path/arch.json, ARCH_ZCU104=/path/arch.json (inside the container)
# Inputs: vitis_ai_work/ from prep_inputs.py. Outputs: vitis_ai_work/q_embeddings.npz, quantize_report.json,
#         vitis_ai_work/compiled/<board>/memcomp_r18.xmodel (+ meta.json, md5sum.txt)
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG="${VAI_IMAGE:-docker.io/xilinx/vitis-ai-pytorch-cpu:latest}"   # fully qualified (podman needs it)
WORK="${WORK:-vitis_ai_work}"
A_KV="${ARCH_KV260:-/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json}"
A_ZU="${ARCH_ZCU104:-/opt/vitis_ai/compiler/arch/DPUCZDX8G/ZCU104/arch.json}"
[ -f "$WORK/inputs_224.npy" ] || { echo "run prep_inputs.py first ($WORK/inputs_224.npy missing)"; exit 1; }
ENG="${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}"   # podman first if both exist
[ -n "$ENG" ] || { echo "neither docker nor podman found"; exit 1; }
VAI_STEP="${VAI_STEP:-all}"     # all = quantise + compile; emb-only = re-create q_embeddings.npz only
REL_HERE="$(realpath --relative-to="$PWD" "$HERE")"
# podman (often installed as "docker") maps the user with --userns=keep-id; real docker with -u
if [ "$(basename "$ENG")" = podman ] || "$ENG" --version 2>&1 | grep -qi podman; then USEROPT="--userns=keep-id"; else USEROPT="-u $(id -u):$(id -g)"; fi
"$ENG" image inspect "$IMG" > /dev/null 2>&1 || "$ENG" pull "$IMG" || { echo "cannot pull $IMG"; exit 1; }
"$ENG" run --rm $USEROPT -e HOME=/tmp -v "$PWD":/workspace -w /workspace "$IMG" bash -lc "
  set -e
  source /opt/vitis_ai/conda/etc/profile.d/conda.sh && conda activate vitis-ai-pytorch
  if [ \"$VAI_STEP\" = emb-only ]; then python $REL_HERE/quantize_r18.py --work $WORK --emb-only; exit 0; fi
  if [ \"$VAI_STEP\" = export ]; then python $REL_HERE/quantize_r18.py --work $WORK --export-only;
  else python $REL_HERE/quantize_r18.py --work $WORK; fi
  for b in KV260:$A_KV ZCU104:$A_ZU; do
    name=\${b%%:*}; arch=\${b#*:}
    if [ -f \"\$arch\" ]; then
      vai_c_xir -x $WORK/quantized/EmbedNet_int.xmodel -a \"\$arch\" -o $WORK/compiled/\${name,,} -n memcomp_r18 \
        2>&1 | tee $WORK/compiled_\${name,,}.log
    else
      echo \"arch.json for \$name not found at \$arch (set ARCH_\$name)\"
    fi
  done
"
# rootless podman: give files created in the container back to the host user
if [ "$(basename "$ENG")" = podman ] || "$ENG" --version 2>&1 | grep -qi podman; then
  podman unshare chown -R 0:0 "$WORK" 2>/dev/null || true
fi
[ "$VAI_STEP" = emb-only ] && exit 0
ls -l "$WORK"/compiled/*/memcomp_r18.xmodel
# the whole backbone must be ONE DPU subgraph (pynq_dpu runs a single DPU subgraph)
ok=1
for f in "$WORK"/compiled_*.log; do
  line="$(grep -h "DPU subgraph number" "$f" | tail -1 || true)"
  echo "$(basename "$f" .log): $line"
  n="$(echo "$line" | sed -n 's/.*DPU subgraph number \([0-9]*\).*/\1/p')"
  cpu_conv="$(grep -c "conv2d-fix} has been assigned to CPU" "$f" || true)"
  [ "$n" = 1 ] && [ "$cpu_conv" = 0 ] || { echo "  NOT OK: $n DPU subgraphs, $cpu_conv conv layers on the CPU"; ok=0; }
done
[ "$ok" = 1 ] && echo "DPU model check: OK (one DPU subgraph, all conv layers on the DPU)" || { echo "DPU model check FAILED"; exit 2; }
