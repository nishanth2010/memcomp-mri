#!/usr/bin/env bash
# On the board (PYNQ 3 image, KV260 or ZCU104), inside the unpacked board kit:
#   sudo -E bash run_on_board.sh            (full run: DPU -> MLP core -> DMM core, about 5-10 min)
#   sudo -E bash run_on_board.sh --skip-dpu (only our overlay; INT8-simulated embeddings from the bundle)
# Needs: dpu.bit/dpu.hwh/dpu.xclbin of pynq-dpu next to this script (see RUN_WEEKS19_21.md),
#        memcomp.bit/memcomp.hwh/build_info.txt (our overlay), memcomp_r18.xmodel, board_bundle.npz, bundle_info.json
set -eu
cd "$(dirname "$0")"
[ -f /etc/profile.d/pynq_venv.sh ] && source /etc/profile.d/pynq_venv.sh
[ -f /etc/profile.d/xrt_setup.sh ] && source /etc/profile.d/xrt_setup.sh
for f in memcomp.bit memcomp.hwh board_bundle.npz bundle_info.json; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
python3 run_board.py --bundle board_bundle.npz --overlay memcomp.bit --dpu-bit dpu.bit --xmodel memcomp_r18.xmodel \
        --out board_results "$@" 2>&1 | tee board_run.log
cp board_run.log board_results/
tar czf board_results.tar.gz board_results
echo "Upload board_results.tar.gz"
