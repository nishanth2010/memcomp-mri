# Reference outputs

These are the reports behind the paper's hardware numbers. Machine names and build paths have been
removed from the report headers. Bitstreams are release assets and are not in git.

| Folder | Content |
|---|---|
| `pynq_z2_P4_40MHz/` | On-board run (`board_report.md`), build info and Vivado 2024.2 routed reports of the Z2 overlay (P = 4, 40 MHz, WNS +0.273 ns, LUT 88.7 %) |
| `vivado_75MHz/kv260`, `vivado_75MHz/zcu104` | Vivado 2023.2 post-route reports of the final overlays. The KV260 `pl_clk_mhz 75` is the requested clock. The actual PL clock is 71.43 MHz (PLL divider) |
| `vivado_100MHz_ooc/` | Out-of-context sweep (8 configurations) at 100 MHz: LUT/FF/BRAM/URAM/DSP, WNS, Fmax, power |
| `x86_gpu_bench/` | x86 CPU (RAPL) and GPU latency/energy baselines from `13_external_validation_bench/bench_x86_gpu.py` (idle-machine run) |
