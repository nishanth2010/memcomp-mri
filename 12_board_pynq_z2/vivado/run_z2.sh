#!/usr/bin/env bash
# Vivado machine (Linux, Vivado 2023.2 or 2024.2 with Zynq-7000 devices), from the repository root:
#   bash 12_board_pynq_z2/vivado/run_z2.sh check     is the XC7Z020 (Zynq-7000) installed?
#   bash 12_board_pynq_z2/vivado/run_z2.sh a [MHz]   overlay A: DMM P=4, NMAX=128, GMAX=4096 + MLP (default 40 MHz = paper result)
#   bash 12_board_pynq_z2/vivado/run_z2.sh b [MHz]   overlay B: DMM P=8, NMAX=128, GMAX=2048 + MLP (not built: P=4 already uses 88.7% of the XC7Z020 LUTs)
# Result: overlays/z2_P4 or overlays/z2_P8 and z2_results.tar.gz (reports + overlays, for upload)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
TCL="$HERE/build_overlay_z2.tcl"; [ -f "$TCL" ] || TCL="$HERE/vivado/build_overlay_z2.tcl"
if ! command -v vivado > /dev/null; then
  S64="${VIVADO_SETTINGS:-$(ls -d /tools/Xilinx/Vivado/*/settings64.sh /opt/Xilinx/Vivado/*/settings64.sh 2>/dev/null | sort -V | tail -1)}"
  [ -n "$S64" ] && source "$S64"
fi
command -v vivado > /dev/null || { echo "vivado not found"; exit 1; }
[ -f "$TCL" ] || { echo "build_overlay_z2.tcl not found next to run_z2.sh"; exit 1; }
MHZ="${2:-40}"
case "${1:-a}" in
  check)
    echo 'puts "XC7Z020 parts installed: [llength [get_parts -quiet xc7z020clg400-1]]  (1 = OK, 0 = add Zynq-7000)"' > /tmp/z2chk.tcl
    vivado -mode batch -nojournal -nolog -source /tmp/z2chk.tcl | grep XC7Z020
    exit 0 ;;
  a) TAG=z2_P4; GEN="P=4 NMAX=128 GMAX=4096 XF=22" ;;
  b) TAG=z2_P8; GEN="P=8 NMAX=128 GMAX=2048 XF=22" ;;
  *) echo "usage: bash run_z2.sh check|a|b [MHz]"; exit 1 ;;
esac
echo "$(date '+%F %T') start $TAG at $MHZ MHz ($GEN)" | tee -a z2_run_log.txt
vivado -mode batch -nojournal -nolog -source "$TCL" -tclargs $TAG $MHZ $GEN 2>&1 | tee -a z2_console.log
if [ -f overlays/$TAG/build_info.txt ]; then
  echo "$(date '+%F %T') done $TAG: $(grep wns_ns overlays/$TAG/build_info.txt)" | tee -a z2_run_log.txt
else
  echo "$(date '+%F %T') FAILED $TAG (see z2_console.log)" | tee -a z2_run_log.txt
fi
tar czf z2_results.tar.gz z2_run_log.txt z2_console.log $(ls -d overlays/z2_P4 overlays/z2_P8 2>/dev/null)
echo "Done. Bring back z2_results.tar.gz"
