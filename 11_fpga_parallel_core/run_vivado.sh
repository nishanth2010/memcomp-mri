#!/usr/bin/env bash
# Linux: bash run_vivado.sh [check|sweep|overlays|all] [clock_MHz]       (from this folder)
# Sources Vivado's settings64.sh if vivado is not on PATH (or set VIVADO_SETTINGS=/path/settings64.sh).
set -u
cd "$(dirname "$0")"
if ! command -v vivado > /dev/null; then
  S64="${VIVADO_SETTINGS:-$(ls -d /tools/Xilinx/Vivado/*/settings64.sh /opt/Xilinx/Vivado/*/settings64.sh \
         "$HOME"/Xilinx/Vivado/*/settings64.sh /tools/Xilinx/*/Vivado/settings64.sh 2>/dev/null | sort -V | tail -1)}"
  [ -n "$S64" ] && source "$S64"
fi
command -v vivado > /dev/null || { echo "vivado not found: source <Vivado>/settings64.sh first"; exit 1; }
vivado -mode batch -nojournal -nolog -source vivado/run_all.tcl -tclargs "${1:-all}" "${2:-100}" 2>&1 | tee -a vivado_console.log
command -v python3 > /dev/null && python3 vivado/summarise_vivado.py vivado_reports > /dev/null
tar czf vivado_results.tar.gz vivado_check.txt vivado_run_log.txt vivado_console.log vivado_reports \
    $(ls -d overlays/kv260 overlays/zcu104 2>/dev/null) 2>/dev/null
echo "Done. Bring back vivado_results.tar.gz"
