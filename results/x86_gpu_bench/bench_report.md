# x86 CPU and GPU baselines (GPU workstation)

- CPU: INTEL(R) XEON(R) SILVER 4509Y (16 threads); GPU: NVIDIA RTX 6000 Ada Generation, 620.73.04
- Idle: CPU 47.3 W (RAPL, package), GPU 76.3 W
- Energy 'active' = (average - idle) power x time / items; 'total' = average power x time / items.

| Part | ms per item | median call (ms) | p99 call (ms) | items/s | CPU W | GPU W | mJ/item active (CPU+GPU) | mJ/item total |
|---|---|---|---|---|---|---|---|---|
| cnn cpu fp32 batch 1 threads 1 | 35.236 | 32.491 | 48.051 | 28.4 | 64.6 | 75.3 | 615 | 4.99e+03 |
| cnn cpu fp32 batch 1 threads 8 | 7.967 | 7.548 | 16.833 | 125.5 | 96.8 | 74.4 | 397 | 1.37e+03 |
| cnn cpu fp32 batch 32 threads 8 | 7.753 | 236.982 | 366.428 | 129.0 | 96.6 | 74.3 | 403 | 1.4e+03 |
| cnn cuda fp32 batch 1 threads - | 0.819 | 0.831 | 1.047 | 1220.8 | 70.2 | 177.2 | 102 | 205 |
| cnn cuda fp16 batch 1 threads - | 1.061 | 1.047 | 1.306 | 942.6 | 70.1 | 156.9 | 111 | 243 |
| cnn cuda fp32 batch 32 threads - | 0.104 | 3.331 | 3.433 | 9625.9 | 69.4 | 294.8 | 25.2 | 38.2 |
| cnn cuda fp16 batch 32 threads - | 0.065 | 1.919 | 4.986 | 15359.2 | 60.6 | 292.5 | 15 | 23.1 |
| mlp integer numpy batch 1 | 0.223 | 0.224 | 0.317 | 4482.4 | 70.5 | 85.3 | 7.18 | 34.8 |
| mlp integer numpy batch 613 | 0.001 | 0.743 | 0.935 | 831230.1 | 69.7 | 79.7 | 0.031 | 0.18 |
| select pool64 K8 tabu | 198.823 | 163.460 | 483.712 | 5.0 | 62.4 | 77.4 | 3.25e+03 | 2.81e+04 |
| select pool64 K8 greedy | 0.286 | 0.277 | 0.318 | 3501.3 | 71.2 | 75.8 | 6.83 | 42 |
| select pool64 K8 dmm_float | 28089.416 | 28089.416 | 28089.416 | 0.0 | 69.5 | 74.2 | 1.24e+06 | 8.05e+06 |
| select pool64 K8 dmm_int | 13653.611 | 13653.611 | 13653.611 | 0.1 | 70.0 | 73.0 | 6.21e+05 | 3.91e+06 |

CPU power is the whole package (all cores), also for single-thread runs. Selection runs are single runs (times in seconds = ms per item / 1000).
