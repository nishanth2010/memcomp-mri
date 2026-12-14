# Board run (pynq)

DMM overlay P = 4, x_l Q10.22, PL clock 40.0 MHz; 613 test images.

## CNN
- source: test_emb_int8sim
- embedding vs Vitis AI INT8 simulation: relative RMSE 0.0000

## MLP core
| pipeline | K | bit-exact | F1 board | F1 bundle (int) | codes = bundle | us/image core+AXI | us/image ARM numpy |
|---|---|---|---|---|---|---|---|
| tabu128 | 8 | True (0 mism.) | 0.9504 | 0.9504 | 100.0% | 980 | 17970 |
| dmm32 | 8 | True (0 mism.) | 0.9265 | 0.9265 | 100.0% | 960 | 17872 |

## DMM core
- instance: n = 96, 9216 clauses, P = 4, G = 2304 groups
- bit-exact vs integer model: True (0 of 40 chunks differ)
- best QUBO energy -2.5879 (golden -2.5879), same mask: True
- cycles/step 4736 (predicted 4691), 118.41 us/step core, 191.1 us/step incl. host, 48699 us/step ARM numpy, speed-up 411x

## Power (mean of the PMBus rails, W)
- not measured

Run time 0.81 min.
