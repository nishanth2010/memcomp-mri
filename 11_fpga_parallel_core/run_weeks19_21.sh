#!/usr/bin/env bash
# Weeks 19-21: FPGA package (KV260 / ZCU104). Run from the the repository root folder:
#   nohup bash 11_fpga_parallel_core/run_weeks19_21.sh > logs/weeks19_21/launcher.log 2>&1 &
# Three lanes in parallel; each skips what its tools do not have (and says so in its log):
#   sim    : cocotb + Icarus bit-exact tests of the parallel DMM core (P = 8 full, P = 32 and 64 on a real
#            selection instance), the AXI-Lite wrappers and the board drivers          (~1-2 h, 1 core each)
#   vivado : out-of-context sweep (area / timing / power, 8 configs) + PYNQ overlays for KV260 and ZCU104
#            (needs vivado on PATH; ~4-8 h, VIV_JOBS parallel Vivado processes, ~10-16 GB RAM each)
#   cnn    : network inputs -> Vitis AI INT8 quantisation + DPU compile (needs docker and the Vitis AI 3.5
#            image) -> board bundle -> emulated board run (checks the board script before the board)
# Then: board_kit_<board>/ folders to copy to the board, and weeks19_21_results.tar.gz to upload.
# Settings (environment): MODEL (default runs_holdout/resnet18/seed0/outer0), VIV_JOBS (2), CLK_MHZ (100),
#   SKIP_SIM=1 / SKIP_VIVADO=1 / SKIP_CNN=1
set -u
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-runs_holdout/resnet18/seed0/outer0}"
VIV_JOBS="${VIV_JOBS:-2}"
CLK_MHZ="${CLK_MHZ:-100}"
L=logs/weeks19_21
mkdir -p "$L"
LA="$(pwd)/$L"
ARCH="$(basename "$(dirname "$(dirname "$MODEL")")")"
SEED="$(basename "$(dirname "$MODEL")")"; SEED="${SEED#seed}"
echo "$(date) weeks 19-21 start; model $MODEL"

lane_sim() {
  set +e
  python "$W/../10_selection_hw_etable/selection_hw.py" --dump-rtl-case "$W/sel_case.npz" --archs "$ARCH" --seeds "$SEED"
  cd "$W/tb"
  DMM_PAR_RESULTS="$LA/dmm_par_P8.json" make -f Makefile.dmm_par P=8 > "$LA/sim_dmm_par_P8.log" 2>&1
  for P in 32 64; do
    DMM_PAR_SEL_CASE="$W/sel_case.npz" DMM_N_RANDOM=4 DMM_PAR_RESULTS="$LA/dmm_par_P$P.json" \
      make -f Makefile.dmm_par P=$P > "$LA/sim_dmm_par_P$P.log" 2>&1
  done
  make -f Makefile.axil_mlp > "$LA/sim_axil_mlp.log" 2>&1
  make -f Makefile.axil_dmm > "$LA/sim_axil_dmm.log" 2>&1
  for t in dmm_par_axil quant_mlp_axil; do make -f Makefile.drivers TOPLEVEL=$t > "$LA/sim_drivers_$t.log" 2>&1; done
  cd - > /dev/null
  grep -hE "BIT-EXACT|MISMATCH|mismatches|TESTS=" "$L"/sim_*.log > "$L/sim_summary.txt"
  echo "$(date) sim lane done"
}

lane_vivado() {
  echo "Vivado builds run separately: bash 11_fpga_parallel_core/run_vivado.sh (see docs/HARDWARE.md); skipped here"; return
  set +e
  if ! command -v vivado > /dev/null; then          # installed but not on PATH: use the newest settings64.sh found
    S64="${VIVADO_SETTINGS:-$(ls -d /tools/Xilinx/Vivado/*/settings64.sh /opt/Xilinx/Vivado/*/settings64.sh \
           "$HOME"/Xilinx/Vivado/*/settings64.sh /tools/Xilinx/*/Vivado/settings64.sh /opt/Xilinx/*/Vivado/settings64.sh 2>/dev/null | sort -V | tail -1)}"
    [ -n "$S64" ] && echo "using $S64" && source "$S64"
  fi
  if ! command -v vivado > /dev/null; then echo "vivado not on PATH: Vivado lane skipped"; return; fi
  vivado -version | head -1
  bash "$W/vivado/synth_sweep.sh" "$VIV_JOBS"
  JOBS=8 vivado -mode batch -nojournal -nolog -source "$W/vivado/build_overlay.tcl" -tclargs kv260 "$CLK_MHZ" > "$L/overlay_kv260.log" 2>&1 &
  JOBS=8 vivado -mode batch -nojournal -nolog -source "$W/vivado/build_overlay.tcl" -tclargs zcu104 "$CLK_MHZ" > "$L/overlay_zcu104.log" 2>&1 &
  wait
  ls -l overlays/*/memcomp.bit
  echo "$(date) vivado lane done"
}

lane_cnn() {
  set +e
  python "$W/prep_inputs.py" --model "$MODEL" --out vitis_ai_work || return
  if command -v docker > /dev/null; then
    bash "$W/vitis_ai/run_vitis_ai.sh" || echo "Vitis AI step failed (see above); bundle uses fp32 embeddings"
  else
    echo "docker not found: Vitis AI step skipped (bundle uses fp32 embeddings; the DPU model must be built later)"
  fi
  python "$W/export_board_data.py" --work vitis_ai_work --out board_bundle || return
  for P in 32 64; do
    python "$W/board/run_board.py" --bundle board_bundle/board_bundle.npz --emulate --P $P --xf 22 --out "board_emulated_P$P"
  done
  echo "$(date) cnn lane done"
}

[ "${SKIP_SIM:-0}" = 1 ] || lane_sim > "$L/lane_sim.log" 2>&1 &
[ "${SKIP_VIVADO:-0}" = 1 ] || lane_vivado > "$L/lane_vivado.log" 2>&1 &
[ "${SKIP_CNN:-0}" = 1 ] || lane_cnn > "$L/lane_cnn.log" 2>&1 &
wait

# board kits: everything the board needs, one folder per board
for b in kv260 zcu104; do
  K="board_kit_$b"
  rm -rf "$K"; mkdir -p "$K"
  cp "$W"/board/*.py "$W"/board/run_on_board.sh "$K"/
  cp board_bundle/board_bundle.npz board_bundle/bundle_info.json "$K"/ 2>/dev/null
  cp overlays/$b/memcomp.bit overlays/$b/memcomp.hwh overlays/$b/build_info.txt "$K"/ 2>/dev/null
  cp vitis_ai_work/compiled/$b/memcomp_r18.xmodel "$K"/ 2>/dev/null
  tar czf "$K.tar.gz" "$K"
  echo "$K: $(ls "$K" | tr '\n' ' ')"
done

tar czf weeks19_21_results.tar.gz "$L" vivado_reports overlays/*/build_info.txt overlays/*/*.rpt \
    vitis_ai_work/quantize_report.json vitis_ai_work/prep_info.json board_bundle/bundle_info.json \
    board_emulated_P*/board_report.md board_emulated_P*/board_results.json 2>/dev/null
echo "$(date) done -> weeks19_21_results.tar.gz (upload), board_kit_<board>.tar.gz (copy to the board)"
