# Environment

## Python (data, models, selection, analysis)
```bash
conda create -n memcomp python=3.11 -y && conda activate memcomp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA build
pip install -r requirements.txt
```
Training needs one CUDA GPU. Everything after the CNNs (QUBO, DMM, integer models, characterisation) runs
on the CPU. Most launchers take `JOBS` / `--jobs` for the number of parallel processes.

CPU energy in `13_external_validation_bench/bench_x86_gpu.py` uses Intel RAPL. To make it readable:
`sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`. Run the benchmark on an otherwise idle
machine.

## RTL simulation
```bash
pip install -r requirements-rtl.txt
conda install -c conda-forge iverilog     # or: sudo apt install iverilog   (Icarus Verilog 12)
cd 11_fpga_parallel_core/tb && make -f Makefile.dmm_par P=8     # about 30 s, prints BIT-EXACT per case
```

## Vivado
* KV260 / ZCU104 overlays and the OOC sweep: Vivado 2023.2 (Linux; on Windows use WSL2 Ubuntu 22.04 with
  >= 24 GB RAM). Windows-native Vivado 2023.2 crashed in `opt_design` on our machine.
* PYNQ-Z2 overlay: Vivado 2024.2 with Zynq-7000 devices installed.
* The scripts look for `settings64.sh` under `/tools/Xilinx` or `/opt/Xilinx`, or use `VIVADO_SETTINGS=/path/settings64.sh`.

## Vitis AI
`11_fpga_parallel_core/vitis_ai/run_vitis_ai.sh` runs the Vitis AI 3.5 CPU image with Docker or rootless
Podman (`VAI_IMAGE` overrides the image). The first pull is about 10 GB. Vitis AI 2.5
(`13_external_validation_bench/run.sh dpu25`) is optional and needs 25 GB of free disk.

## Board
TUL PYNQ-Z2 with the PYNQ v3.1.1 SD image. Connect it by Ethernet to the host (static address), copy the
kit with `scp`, and run the board scripts with `sudo -E` so that the PYNQ virtual environment is kept.
