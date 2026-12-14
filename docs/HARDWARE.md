# Hardware flow

## Cores
* `09_rtl_reference_cores/rtl/dmm_core.v`: reference DMM core (register arrays, 1 clause per clock,
  about 3N + 2M cycles per step). Gate-2 bit-exactness reference only.
* `11_fpga_parallel_core/rtl/dmm_par.v` + `lane_ram.v`: P-lane parallel DMM core. Lane l is bank l. The
  host (`dmm_par_host.py`) schedules the clauses into G groups.
  Cycles per step = 3*ceil(N/P) + 2G + k + 7 (+ G + 4 on check steps).
  State is 16-bit, and the long-term memory x_l is Q10.22 (32-bit) by default. Q10.6 truncates most x_l
  increments to zero.
* `quant_mlp.v`: integer K -> 32 -> 3 MLP. Both cores sit behind `axil_bridge.v` (AXI4-Lite). The register
  map is in `board/cores.py`.

All cores are bit-exact against the Python integer models (`dmm_int.py`, `mlp_int.py`) in cocotb, and on
the board.

## Overlays

| Target | Script | Configuration | Clock | Status |
|---|---|---|---|---|
| PYNQ-Z2 (XC7Z020) | `12_board_pynq_z2/vivado/run_z2.sh a 40` | P = 4, NMAX = 128, GMAX = 4096, XF = 22; DMM @ 0x43C00000, MLP @ 0x43C10000 | 40 MHz (50 MHz fails timing) | **built and run on the board** |
| KV260 (XCK26) | `11_fpga_parallel_core/run_vivado.sh overlays 75` | P = 32, NMAX = 256, GMAX = 2048, cw + x_l in URAM; DMM @ 0xA0000000, MLP @ 0xA0010000 | 75 MHz requested, 71.43 MHz actual | post-route only |
| ZCU104 (XCZU7EV) | same | P = 64, NMAX = 512, GMAX = 1024, BRAM | 75 MHz | post-route only |

In `build_overlay.tcl`, the MLP is assigned at 0xA0010000 before `assign_bd_address`. This avoids the
BD 41-70 address overlap. A pool-64 instance (n = 192) does not fit the XC7Z020, so the Z2 uses a pool-32
instance (n = 96, 9,216 clauses, G = 2304 at P = 4).

## Board run (PYNQ-Z2)
1. Workstation: `bash 12_board_pynq_z2/gpu_ws/make_z2_kit.sh` makes `board_kit_z2/`. It needs
   `vitis_ai_work/` from `11_fpga_parallel_core/run_gpu_workstation.sh`.
2. Vivado: `bash 12_board_pynq_z2/vivado/run_z2.sh a 40` makes `overlays/z2_P4/memcomp.bit`, `.hwh` and
   `build_info.txt`. Copy these three files into `board_kit_z2/`.
3. Copy `board_kit_z2/` to the board (`scp -r`). On the board: `sudo -E bash run_on_z2.sh`. It writes
   `board_results_z2.tar.gz` with `board_report.md`.
4. Optional power: put a USB power meter in the board's 5 V supply and run `z2_power_loop.py` for each mode
   (`idle`, `dmm_core`, `dmm_arm`, `mlp_core`, `mlp_arm`, 3 runs each). Then run `--summary`.

The Z2 has no DPU, so the board run uses `--skip-dpu`. The CNN embeddings come from the bundle, which
holds the Vitis AI INT8 simulation of the same ResNet-18.

## KV260 / ZCU104 kits (not used for the paper's board results)
`run_gpu_workstation.sh` -> `fix_dpu_model.sh` -> `run_vivado.sh all 75` -> unpack the Vivado results in the
repository root -> `add_overlays_to_kits.sh` -> `board_kit_<board>.tar.gz`. On the board:
`sudo -E bash run_on_board.sh` (needs the pynq-dpu overlay files). This flow was emulated bit-exactly
(`board/run_board.py --emulate`) but was not run on a physical board.
