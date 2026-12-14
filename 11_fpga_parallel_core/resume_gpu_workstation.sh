#!/usr/bin/env bash
# GPU WORKSTATION ONLY. Resumes run_gpu_workstation.sh after the Vitis AI compile (the .xmodel files are kept,
# nothing is compiled again):
#   1. checks vitis_ai_work/q_embeddings.npz (INT8 embeddings); if it is missing or damaged, re-creates only
#      that file in the Vitis AI container from the existing calibration (~10-20 min, no calibration, no compile)
#   2. board bundle on the INT8 embeddings, emulated board run, CNN half of the board kits, gpu_ws_results.tar.gz
# Run from the repository root:
#   nohup bash 11_fpga_parallel_core/resume_gpu_workstation.sh > logs/weeks19_21/gpu_ws_resume.log 2>&1 &
set -u
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK=vitis_ai_work
mkdir -p logs/weeks19_21
echo "$(date) resume after the Vitis AI compile"
ls -l "$WORK"/compiled/*/memcomp_r18.xmodel || { echo "no compiled xmodel: run run_gpu_workstation.sh instead"; exit 1; }

# rootless podman can leave container-owned files: hand them back to this user first
if command -v podman > /dev/null; then podman unshare chown -R 0:0 "$WORK" 2>/dev/null || true; fi

check_q() {
  python - "$WORK/q_embeddings.npz" <<'PY'
import sys, zipfile, numpy as np
p = sys.argv[1]
try:
    if not zipfile.is_zipfile(p):
        raise ValueError("not a zip file")
    z = np.load(p, allow_pickle=True)
    shapes = {k: z[k].shape for k in ("train_emb", "holdout_emb", "test_emb")}
    assert all(np.isfinite(z[k]).all() for k in shapes)
    print(f"q_embeddings.npz OK: {shapes}")
except Exception as e:  # noqa: BLE001
    print(f"q_embeddings.npz NOT usable: {type(e).__name__}: {e}")
    sys.exit(1)
PY
}
echo "--- state of $WORK/q_embeddings.npz:"
ls -ln "$WORK"/q_embeddings*.npz 2>&1
df -h "$WORK" | tail -1
if ! check_q; then
  rm -f "$WORK/q_embeddings.npz" "$WORK/q_embeddings.tmp.npz" 2>/dev/null
  echo "re-creating the INT8 embeddings in the Vitis AI container (no compile)"
  VAI_STEP=emb-only bash "$W/vitis_ai/run_vitis_ai.sh" || { echo "embedding step failed"; exit 1; }
  check_q || { echo "q_embeddings.npz still not usable: send me this log"; exit 1; }
fi

python "$W/export_board_data.py" --work "$WORK" --train-on int8 --out board_bundle || exit 1
for P in 32 64; do
  python "$W/board/run_board.py" --bundle board_bundle/board_bundle.npz --emulate --P $P --xf 22 --out "board_emulated_P$P"
done
for b in kv260 zcu104; do
  K="board_kit_$b"; mkdir -p "$K"
  cp "$W"/board/*.py "$W"/board/run_on_board.sh board_bundle/board_bundle.npz board_bundle/bundle_info.json "$K"/
  cp "$WORK"/compiled/$b/memcomp_r18.xmodel "$K"/ && echo "$K: xmodel added"
done
tar czf gpu_ws_results.tar.gz logs/weeks19_21/gpu_ws*.log "$WORK"/quantize_report.json "$WORK"/prep_info.json \
    "$WORK"/compiled/*/meta.json "$WORK"/compiled/*/md5sum.txt board_bundle/bundle_info.json \
    board_emulated_P*/board_report.md board_emulated_P*/board_results.json 2>/dev/null
echo "$(date) done -> upload gpu_ws_results.tar.gz"
