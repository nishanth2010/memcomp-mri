#!/usr/bin/env bash
# GPU WORKSTATION (computation only, nothing touches the board or Vivado). From the repository root:
#   bash 12_board_pynq_z2/gpu_ws/make_z2_kit.sh
# Makes board_kit_z2/ (and board_kit_z2.tar.gz): pool-32 DMM instance (96 variables) + MLP pipelines + test data for the PYNQ-Z2,
# the board scripts, and the two Vivado files. The board is connected to this machine (guide v2, stage 7).
set -u
cd "$(dirname "$0")/../.."
K=12_board_pynq_z2; W=11_fpga_parallel_core
[ -f vitis_ai_work/prep_info.json ] || { echo "vitis_ai_work/ missing: run from the repository root (weeks 19-21 GPU part must be done)"; exit 1; }
[ -d "$W/board" ] || { echo "$W/board missing"; exit 1; }
cp "$K/gpu_ws/export_board_data_z2.py" "$W/"
TRAIN=int8; [ -f vitis_ai_work/q_embeddings.npz ] || TRAIN=fp32
python "$W/export_board_data_z2.py" --work vitis_ai_work --train-on $TRAIN --dmm-pool 32 --P 4 8 --xf 22 --out board_bundle_z2 || exit 1
rm -rf board_kit_z2 && mkdir -p board_kit_z2/vivado_z2
cp board_bundle_z2/board_bundle.npz board_bundle_z2/bundle_info.json board_kit_z2/
cp "$W"/board/*.py board_kit_z2/
cp "$K"/board/* board_kit_z2/
cp "$K"/vivado/* board_kit_z2/vivado_z2/
python - <<'PY'
import json
m = json.load(open("board_kit_z2/bundle_info.json"))["dmm"]
print(f"DMM instance: pool {m.get('pool')}, n = {m['n']} variables, {m['M']} clauses")
for P, gmax in (("4", 4096), ("8", 2048)):
    s = m["schedules"].get(P)
    if s:
        ok = "OK" if s["G"] <= gmax else "TOO BIG for this overlay"
        print(f"  P={P}: G = {s['G']} groups (overlay GMAX {gmax}: {ok}), {s['cycles_per_step']} cycles/step")
if m["n"] > 128:
    print("  WARNING: n > NMAX 128")
PY
tar czf board_kit_z2.tar.gz board_kit_z2
ls -lh board_kit_z2.tar.gz
echo "Next: guide stage 6 (Vivado PC build), then stage 7 (copy board_kit_z2 to the board)."
