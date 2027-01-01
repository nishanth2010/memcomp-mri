# MEMCOMP-MRI: a fixed-point digital memcomputing core for low-bit channel selection in FPGA brain-tumour MRI classification

Code for the manuscript *"A Fixed-Point Digital Memcomputing Core for Redundancy-Aware, Low-Bit-Channel Selection in FPGA-Based Brain-Tumor MRI Classification"* (submitted to IEEE Transactions on Biomedical
Circuits and Systems).

The pipeline:

1. A CNN backbone (ResNet-18 or MobileNetV3-Small) embeds a T1-weighted contrast-enhanced MRI slice.
2. A QUBO picks K embedding channels and a bit width for each one. The QUBO scores relevance, redundancy
   and hardware cost.
3. A digital memcomputing machine (DMM) solves the QUBO. The DMM runs in floating point, as a bit-exact
   integer model and as a P-lane parallel RTL core.
4. A small integer MLP (K -> 32 -> 3) classifies glioma, meningioma or pituitary tumour from the selected
   low-bit channels.

All evaluation is patient-grouped (5 outer folds, with a selection hold-out fold inside each one) on the
Figshare brain-tumour set (Cheng et al., 2015). External validation uses screened public Mendeley sets.
The hardware results come from the PYNQ-Z2 (XC7Z020) board. KV260 and ZCU104 appear as Vivado post-route
implementation results only.

> **MRI data and weights are not in this repository.** See [Data](#data) and [Release assets](#release-assets).

---

## Repository layout

The folders are numbered in the order of the pipeline. Each one is self-contained and is run **from the
repository root**. The repository root is also the working folder: caches, models and results are written
next to the code folders, and `.gitignore` keeps them out of git.

| Stage | Folder | What it does | Paper |
|---|---|---|---|
| Data / audit | [`01_data_audit`](01_data_audit) | Integrity audit of the Figshare set, patient IDs, near-duplicate search, first patient-grouped split | Sec. Dataset & Protocol |
| Data / split, models | [`02_split_baselines`](02_split_baselines) | Image cache, strict duplicate check, **frozen v2 patient split** (209 groups), FP32 CNN baselines | E1, E2 |
| Selection | [`03_selection_qubo`](03_selection_qubo) | QUBO / Ising / MAX-2-SAT formulation (exhaustively unit-tested), SA, tabu and DMM solvers | Method (QUBO) |
| Selection | [`04_selection_holdout`](04_selection_holdout) | Hold-out CNNs (one per outer fold), selection on the hold-out fold, DMM tuning | E4, E5, E7 |
| Selection | [`05_selection_cost_sweep`](05_selection_cost_sweep) | Hardware-cost weight sweep, greedy swap baseline | E11 (first frontier) |
| DMM | [`06_dmm_benchmarks`](06_dmm_benchmarks) | DMM on standard hard instances (3-SAT, spin glass, SK, MAX-2-SAT) | Supp. DMM characterisation |
| Models | [`07_models_qat_pruning`](07_models_qat_pruning) | Whole-CNN QAT, low-bit sweep, L1-norm / QUBO pruning + fine-tune, DMM step scaling | QAT rows, E6 |
| Fixed point | [`08_fixed_point_dmm_mlp`](08_fixed_point_dmm_mlp) | Fixed-point DMM and integer MLP golden models, mixed-precision sweep, statistics | E3, E11, stats |
| RTL | [`09_rtl_reference_cores`](09_rtl_reference_cores) | Reference DMM and MLP Verilog cores, cocotb bit-exact tests, mutation check, final DMM round | Gate 2, DMM variants |
| Selection on HW model | [`10_selection_hw_etable`](10_selection_hw_etable) | E7-E10 on the real MRI QUBOs (tabu, greedy, SA, dSB, GA, PSO, DMM float / integer RTL model), E1-E12 table | E7-E10, Table E |
| FPGA | [`11_fpga_parallel_core`](11_fpga_parallel_core) | P-lane parallel DMM core, AXI4-Lite wrappers, cocotb tests, Vivado OOC sweep + KV260/ZCU104 overlays, Vitis AI INT8 flow, PYNQ host drivers | Hardware architecture, implementation table |
| Board | [`12_board_pynq_z2`](12_board_pynq_z2) | PYNQ-Z2 overlay (P = 4, 40 MHz), board kit, on-board run, USB-meter power loop | Board results |
| Benchmarks / validation | [`13_external_validation_bench`](13_external_validation_bench) | E12 external validation (fetch, prepare, screen, evaluate), DMM characterisation (accuracy-to-solution, time-to-target, trap), x86 CPU/GPU latency and energy | E12, characterisation, platform comparison |
| Literature | [`14_bibliometrics`](14_bibliometrics) | Scopus queries, VOSviewer thesaurus, bibliometric maps | Supp. bibliometric analysis |
| Paper figures | [`15_paper_figures`](15_paper_figures) | Schematic and summary figures (system overview, datapath, design flow, block design, utilisation, characterisation, E12 re-selection) | Fig. 1, supp. figures |
| Frozen split | [`split`](split) | The v2 patient-grouped split manifest, SHA-256 and duplicate-check report | Sec. Dataset & Protocol |
| Reference outputs | [`results`](results) | Board report and Vivado reports behind the paper's hardware numbers | Hardware tables |

Each numbered folder has a launcher (`run_*.sh`) or a short usage block at the top of each script. Folders
import modules from earlier folders through `_paths.py`. Keep the folder names unchanged. Some script
comments and log folders still use the project's internal phase names ("week 4", `logs/weeks16_18`). The
folder numbers above give the order.

---

## Environment

| Part | Tested with |
|---|---|
| Python | 3.10-3.13 (Ubuntu 22.04/24.04, Miniconda). `pip install -r requirements.txt` |
| GPU training | PyTorch >= 2.5 + torchvision >= 0.20 with CUDA (one RTX-class GPU). About 1 min per 20-epoch model |
| RTL simulation | Icarus Verilog 12 + cocotb 1.9.2 (`pip install -r requirements-rtl.txt`, `conda install -c conda-forge iverilog`) |
| Vivado | 2023.2 (KV260 / ZCU104 overlays, Linux) and 2024.2 (PYNQ-Z2 overlay, Zynq-7000 devices) |
| Vitis AI | 3.5 Docker image (INT8 quantisation of ResNet-18, DPU compile). 2.5 is optional (`13_.../run.sh dpu25`) |
| Board | TUL PYNQ-Z2 (XC7Z020-1CLG400C), PYNQ v3.1.1 image |
| Optional | Gurobi (academic licence) for the exact E7 reference. Skipped if no licence |

See [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for the details.

---

## Data

* **Figshare brain-tumour set** (Cheng et al., 2015; 3,064 T1-CE slices, 233 patients). Download the
  dataset archive (`1512427.zip`) from figshare and put it in the repository root.
* **External sets for E12** (Mendeley Data): `bdneuro` (zwr4ntf94j) and `pmram` (m7w55sw88b). `mc1200`
  (82mtzd8x72) is fetched but dropped after screening. `brisc` (c7dj4pwhcv) is optional.
  `bash 13_external_validation_bench/run.sh fetch` tries to download them. If that fails, use the Mendeley
  "Download All" button and save each archive as `external_raw/<name>.zip`.

---

## Reproduction pipeline

Run every command from the repository root. The times are for one 16-core workstation with one GPU.

### 1. Data audit and frozen split (Sec. Dataset & Protocol)
```bash
python 01_data_audit/audit_figshare.py --input 1512427.zip --out audit_out
python 02_split_baselines/prepare_cache.py --input 1512427.zip --manifest audit_out/split_manifest.csv --out cache
python 02_split_baselines/verify_duplicates.py --cache cache --audit audit_out --out audit_out_v2
sha256sum audit_out_v2/split_manifest.csv
# expected: 65e24932b56b600d9a88fb74d271cc14afd18b3965092604984926bdeeaa52f7  (209 patient groups)
```
The v2 rule merges 18 glioma MR record numbers that are split by letter suffix into one patient each. It
merges a cross-patient image pair only if SSIM >= 0.95 and tumour-mask Dice >= 0.80.

### 2. CNN baselines (E1, E2)
```bash
python 02_split_baselines/train_cnn.py --cache cache --manifest audit_out_v2/split_manifest.csv --arch resnet18 --seed 0 --outer-folds 0
python 02_split_baselines/train_cnn.py --cache cache --manifest audit_out_v2/split_manifest.csv --arch mobilenet_v3_small --seed 0 --outer-folds 0
python 02_split_baselines/summarize.py --runs runs --out results_baselines
```

### 3. Hold-out models and QUBO selection (E4, E5, E7)
```bash
python 03_selection_qubo/test_qubo.py                  # exhaustive unit tests, about 1 min
nohup bash 04_selection_holdout/run_week4_all.sh > week4_run.log 2>&1 &
```
This trains one CNN per outer fold (3 training folds, fold f+1 as the selection hold-out). It then runs
selection for K = 1, 2, 3, 4, 8, 16, tunes the DMM and summarises.

### 4. Cost sweep, DMM benchmarks, QAT and pruning, fixed point (E3, E6, E11)
```bash
bash 05_selection_cost_sweep/run_week5_all.sh
bash 06_dmm_benchmarks/run_week6_all.sh
bash 07_models_qat_pruning/run_weeks7_9.sh            # QAT (GPU), low-bit sweep, pruning + fine-tune (E6)
bash 08_fixed_point_dmm_mlp/run_weeks10_12.sh         # fixed-point DMM, integer MLP (E3), mixed precision (E11)
```

### 5. RTL reference cores and final DMM round (Gate 2)
```bash
bash 09_rtl_reference_cores/run_weeks13_15.sh         # DMM lane (CPU, 2-3 h on 16 cores) + RTL lane (cocotb)
```
This checks `dmm_core.v` and `quant_mlp.v` bit-exactly against `dmm_int.py` and `mlp_int.py`. The mutation
check must catch 7 of 7 mutants.

### 6. Selection on the hardware model and the E table (E7-E10)
```bash
nohup bash 10_selection_hw_etable/run_weeks16_18.sh > weeks16_18_run.log 2>&1 &   # about 10 h
python 10_selection_hw_etable/e_table.py                                           # E1-E12 table + frontier/solver figures
```

### 7. FPGA: parallel DMM core, overlays, INT8 CNN
```bash
# simulation (cocotb, about 1-2 h)
SKIP_VIVADO=1 SKIP_CNN=1 bash 11_fpga_parallel_core/run_weeks19_21.sh
# INT8 ResNet-18 with Vitis AI 3.5 (Docker/Podman), board bundle, emulated board run
bash 11_fpga_parallel_core/run_gpu_workstation.sh
bash 11_fpga_parallel_core/fix_dpu_model.sh            # batch-1 re-export, so the backbone is one DPU subgraph
# Vivado (Linux): OOC sweep (8 configurations) + KV260 / ZCU104 overlays
bash 11_fpga_parallel_core/run_vivado.sh all 75
```
`run_vivado.sh` writes `overlays/` and `vivado_reports/` into the current folder. The paper's
implementation results are the 75 MHz overlays (KV260 P = 32, NMAX = 256, URAM; ZCU104 P = 64, NMAX = 512).
See [`results/`](results).

### 8. PYNQ-Z2 board run (board results)
```bash
bash 12_board_pynq_z2/gpu_ws/make_z2_kit.sh            # pool-32 instance (n = 96), bundle, board kit
bash 12_board_pynq_z2/vivado/run_z2.sh a 40            # Vivado 2024.2: P = 4, NMAX = 128, GMAX = 4096 at 40 MHz
# copy overlays/z2_P4/memcomp.{bit,hwh} and build_info.txt into board_kit_z2/, copy the kit to the board, then on the board:
sudo -E bash run_on_z2.sh                              # MLP + DMM cores vs golden models, timing
sudo -E python3 z2_power_loop.py --mode dmm_core --run 1   # optional: power with an inline USB meter (modes in the script)
```
The Z2 has no DPU, so the CNN embeddings come from the bundle (Vitis AI INT8 simulation of the same
model). See [`docs/HARDWARE.md`](docs/HARDWARE.md).

### 9. External validation, DMM characterisation and platform baselines (E12)
```bash
bash 13_external_validation_bench/run.sh fetch
bash 13_external_validation_bench/run.sh ext           # prepare -> screen vs all Figshare images -> E12a/E12b
python 13_external_validation_bench/rescreen.py bdneuro pmram   # final, stricter screen used in the paper
python 13_external_validation_bench/ext_eval.py --name bdneuro --jobs 12
python 13_external_validation_bench/ext_eval.py --name pmram   --jobs 12
bash 13_external_validation_bench/run.sh char          # accuracy-to-solution, time-to-target, trap figures
bash 13_external_validation_bench/run.sh bench         # x86 CPU (RAPL) and GPU latency/energy; run on an idle machine
```

### 10. Bibliometrics and figures
```bash
python 14_bibliometrics/biblio.py scopus_csv           # Scopus CSV exports (queries in scopus_queries.txt)
python 14_bibliometrics/biblio_extra.py biblio_out
MEMCOMP_RESULTS=. FIG_OUT=figures_out python 15_paper_figures/hd_fig1.py   # likewise the other figure scripts
```

---

## Headline numbers to check against

| Item | Value |
|---|---|
| Frozen split | 233 patients -> 209 groups, SHA-256 `65e24932...eeaa52f7` |
| RTL vs golden models | bit-exact (MLP on 3,064 recorded + 10,002 random vectors; DMM 35/35 cases; P = 8-64 parallel core) |
| PYNQ-Z2, P = 4, 40 MHz (WNS +0.273 ns) | MLP and DMM bit-exact on board; DMM 118.4 us/step core vs 48.7 ms/step on the ARM Cortex-A9 (about 411x); MLP 980 us/image core+AXI vs 17,970 us numpy; F1 0.9504 (tabu128) / 0.9265 (dmm32) |
| Z2 utilisation | LUT 47,186 / 53,200 (88.7 %), BRAM36 46, DSP 95, Vivado power 2.0 W |
| KV260 / ZCU104 (post-route, 75 MHz) | timing met (WNS +0.393 / +0.003 ns); KV260 actual PL clock 71.43 MHz |

---

## Release assets

The folder [`release_files`](release_files) holds the hardware files behind the paper's results. They are
also part of the Zenodo archive of release `v1.0`:

* `overlay_pynq_z2_P4_40MHz.zip`: the PYNQ-Z2 overlay used on the board (`memcomp.bit`, `.hwh`, `.xsa`, `build_info.txt`)
* `board_results_pynq_z2_P4_40MHz.tar.gz`: the on-board run (report, JSON results, log, board embeddings)
* `overlay_kv260_75MHz_postroute.zip`, `overlay_zcu104_75MHz_postroute.zip`: post-route overlays (not run on a board)

The frozen patient split used in the paper is [`split/split_manifest.csv`](split/split_manifest.csv), with its
SHA-256 and the duplicate-check report. It lists image numbers, patient IDs, labels and folds of the public
Figshare set, and holds no image data.

The repository does not include the trained weights, the Vitis AI `.xmodel` or the Z2
board bundle (`board_bundle.npz`). You can regenerate them from the public data:

* **Split (optional):** steps 1-2 above also rebuild the manifest from the Figshare files, byte for byte.
* **Weights:** the training scripts are seeded (seeds 0-2, 5 outer folds). Retrained weights reproduce
  the reported metrics within run-to-run GPU nondeterminism, but they are not bit-identical.
* **`.xmodel` and board bundle:** `11_fpga_parallel_core/run_gpu_workstation.sh` and
  `12_board_pynq_z2/gpu_ws/make_z2_kit.sh` rebuild them from the retrained ResNet-18
  (seed 0, outer fold 0).

## License

Code: MIT (see [`LICENSE`](LICENSE)). The datasets keep their own licences. The Vivado reports and the
AMD/Xilinx initialisation files inside the `.xsa` archives keep their own notices.

## Citation

See [`CITATION.cff`](CITATION.cff). Full citation details of the paper will be added after review.
