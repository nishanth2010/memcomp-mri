#!/usr/bin/env bash
# GPU WORKSTATION. After the Vivado machine's run: put its overlays into the board kits (nothing is rebuilt).
#   1. unpack vivado_results.tar.gz / .zip from the Vivado machine into <repo>/  (gives overlays/<board>/)
#   2. bash 11_fpga_parallel_core/add_overlays_to_kits.sh
# Result: board_kit_<board>.tar.gz with bundle + scripts + DPU model + memcomp.bit/.hwh/build_info.txt
set -u
for b in kv260 zcu104; do
  K="board_kit_$b"
  [ -d "$K" ] || { echo "$K missing: run the GPU workstation part first"; continue; }
  if [ -f "overlays/$b/memcomp.bit" ] && [ -f "overlays/$b/memcomp.hwh" ]; then
    cp "overlays/$b/memcomp.bit" "overlays/$b/memcomp.hwh" "overlays/$b/build_info.txt" "$K"/
    grep -E "wns_ns|pl_clk_mhz|dmm_generics" "overlays/$b/build_info.txt" | sed "s/^/$b: /"
  else
    echo "$b: no overlay in overlays/$b (not built on the Vivado machine)"; continue
  fi
  missing=""
  for f in memcomp.bit memcomp.hwh board_bundle.npz bundle_info.json memcomp_r18.xmodel run_board.py cores.py; do
    [ -f "$K/$f" ] || missing="$missing $f"
  done
  tar czf "$K.tar.gz" "$K"
  echo "$K.tar.gz ready$([ -n "$missing" ] && echo " (MISSING:$missing)")"
done
