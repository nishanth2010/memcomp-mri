#!/usr/bin/env bash
# PYNQ-Z2 (PYNQ v3.1.1 image), inside board_kit_z2:
#   sudo -E bash run_on_z2.sh          correctness + timing run: MLP core and DMM core vs the golden models (2-5 min)
# No DPU on Zynq-7000: the CNN embeddings come from the bundle (Vitis AI INT8 simulation of the same model).
set -eu
cd "$(dirname "$0")"
[ -f /etc/profile.d/pynq_venv.sh ] && source /etc/profile.d/pynq_venv.sh
for f in memcomp.bit memcomp.hwh build_info.txt board_bundle.npz bundle_info.json run_board.py cores.py; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
grep -E "dmm_generics|pl_clk_mhz|wns_ns" build_info.txt
python3 run_board.py --bundle board_bundle.npz --overlay memcomp.bit --skip-dpu --out board_results_z2 "$@" 2>&1 | tee board_run.log
cp board_run.log build_info.txt board_results_z2/
tar czf board_results_z2.tar.gz board_results_z2 $(ls -d power_z2 2>/dev/null)
echo "Bring back board_results_z2.tar.gz"
