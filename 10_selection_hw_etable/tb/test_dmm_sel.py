"""
cocotb: rtl/dmm_core.v (weeks 13-15) on one REAL MRI selection instance, bit for bit against dmm_int.py.

The instance (written by selection_hw.py --dump-rtl-case) is the DMM dynamics QUBO of one hold-out model
(pool of 64 channels x 3 bit-widths = 192 variables, K = 8, dense: about 37k clauses), so it fits the
reference core's 16-bit clause address. The full state is compared after every chunk of steps.
"""
import json
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

import _paths  # noqa: F401
import dmm_int as DI
import test_dmm as T            # helpers of the weeks 13-15 testbench (module import: its test is not re-run)

CASE = os.environ.get("DMM_SEL_CASE", "sel_case.npz")
CHUNKS = int(os.environ.get("DMM_SEL_CHUNKS", "2"))
CHUNK_STEPS = int(os.environ.get("DMM_SEL_CHUNK_STEPS", "10"))
XF = int(os.environ.get("XF", "22"))


@cocotb.test()
async def dmm_selection_instance(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.cfg_we.value = 0
    dut.start.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    z = np.load(CASE)
    sat = (z["var"], z["q"], z["w"], float(z["const"]))
    n = int(z["n"])
    prm = DI.quantise_params(json.loads(str(z["params"])), xf=XF)
    cl = DI.encode(sat)
    M = len(cl["WH"])
    st = DI.init_state(n, M, np.random.default_rng(0), prm)
    dut._log.info(f"{z['source']}: n = {n}, clauses = {M}")
    await T.load(dut, cl, prm, n, CHUNK_STEPS, 10, st)
    errs, ks = [], set()
    for ch in range(CHUNKS):
        st, best, bx, k = DI.run(cl, prm, n, CHUNK_STEPS, st, 10)
        ks.add(int(k))
        await T.run_chunk(dut)
        e = await T.compare(dut, st, best, bx, k, n, M)
        dut._log.info(f"chunk {ch}: {'BIT-EXACT' if not e else str(len(e)) + ' mismatches, first ' + str(e[:5])}")
        if e:
            errs.append(f"chunk {ch}: {e[:5]}")
            break
    with open(os.environ.get("DMM_SEL_RESULTS", "dmm_sel_rtl_results.json"), "w") as fh:
        json.dump(dict(case=str(z["source"]), n=n, clauses=M, steps=CHUNKS * CHUNK_STEPS, xf=XF,
                       bit_exact=not errs, errors=errs, k_values=sorted(ks)), fh, indent=2)
    assert not errs
