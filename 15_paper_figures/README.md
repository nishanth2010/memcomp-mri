# Paper figures

Schematic and summary figures (Okabe-Ito colours, Liberation Sans, IEEE two-column widths). Each script
writes PDF + PNG to `$FIG_OUT` (default `figures_out/`). The data-driven ones read run outputs from
`$MEMCOMP_RESULTS` (default: current folder).

| Script | Figure | Inputs |
|---|---|---|
| `hd_fig1.py` | Fig. 1 system overview | none |
| `hd_fig2.py` | DMM core datapath (supp.) | none |
| `nf_c.py` | DMM characterisation (supp.) | `characterisation/accuracy_to_solution.csv`, `characterisation/ttt.csv` |
| `hd_fig4.py` | E12 re-selection (supp.) | `external/<set>/e12b.csv` |
| `hd_flow.py`, `hd_bd.py`, `nf_util.py` | design flow, block design, utilisation (supp.) | none (values from the Vivado reports in `results/`) |
| `check.py` | overlap check for a figure script: `python check.py hd_fig1.py` | |
| `check_gaps.py` | blank-space check of a compiled PDF: `python check_gaps.py paper.pdf` | needs `pdftoppm` |
| `vivado/floorplan.tcl` | device floorplan export (run in Vivado on a routed overlay) | |

The other result figures come from the pipeline itself: `10_selection_hw_etable/e_table.py` (frontier,
solvers), `13_external_validation_bench/char_*.py` (accuracy-to-solution, time-to-target, trap) and
`14_bibliometrics/` (bibliometric maps).
