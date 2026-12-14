"""
cocotb: rtl/dmm_par.v (P-way parallel DMM core) against the integer golden model dmm_int.py, bit for bit.

Cases: random sparse weighted MAX-2-SAT instances with random parameters (as in weeks 13-15), the
corner cases (dt at its floor, x_l at its cap, unit clauses only, v = 0 ties), and optionally a real MRI
selection instance (DMM_PAR_SEL_CASE, from selection_hw.py --dump-rtl-case). Clauses are scheduled
by dmm_par_host.schedule; after every chunk of steps the full state is read back through the slot map
and compared. Also records the cycle count per step. Results: dmm_par_rtl_results.json
"""
import json
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly

import _paths  # noqa: F401
import dmm_int as DI
import dmm_par_host as H
import test_dmm as T                 # weeks 13-15 helpers (rand_instance, rand_params); its test is not re-run
from qubo import to_ising, to_max2sat

P = int(os.environ.get("P", "8"))
XF = int(os.environ.get("XF", "22"))
N_RANDOM = int(os.environ.get("DMM_N_RANDOM", "12"))
CHUNKS = int(os.environ.get("DMM_CHUNKS", "3"))
CHUNK_STEPS = int(os.environ.get("DMM_CHUNK_STEPS", "30"))
SEL = os.environ.get("DMM_PAR_SEL_CASE", "")


async def write(dut, sel, addr, data):
    dut.cfg_sel.value = sel
    dut.cfg_addr.value = int(addr)
    dut.cfg_wdata.value = int(data) & ((1 << 64) - 1)
    dut.cfg_we.value = 1
    await RisingEdge(dut.clk)
    dut.cfg_we.value = 0


async def read(dut, sel, addr):
    dut.rd_sel.value = sel
    dut.rd_addr.value = int(addr)
    await RisingEdge(dut.clk)                       # x_s / x_l memories have a registered read port
    await ReadOnly()
    v = dut.rd_data.value.integer
    await RisingEdge(dut.clk)
    return v


async def load(dut, cl, sch, prm, n, steps, check, st):
    for a, val in enumerate([n, sch["G"], steps, check, prm["ALPHA"], prm["BETA"], prm["ZETA"], prm["GAMMA"],
                             prm["DELTA"], prm["DVMAX"], prm["EPS"], prm["KMAX"]]):
        await write(dut, 0, a, val)
    for g, d in enumerate(sch["D"]):
        await write(dut, 7, g, int(d))
    for addr, w in enumerate(H.slot_words(cl, sch)):
        await write(dut, 1, addr, w)
    for i in range(n):
        await write(dut, 2, i, int(st["v"][i]))
    for addr, m in enumerate(sch["slot"].ravel()):
        if m >= 0:
            await write(dut, 3, addr, int(st["xs"][m]))
            await write(dut, 4, addr, int(st["xl"][m]))


async def compare(dut, sch, st, best, bx, k, n):
    errs = []
    for i in range(n):
        if T.signed(await read(dut, 2, i), 64) != st["v"][i]:
            errs.append(f"v[{i}]")
    for addr, m in enumerate(sch["slot"].ravel()):
        if m < 0:
            continue
        if await read(dut, 3, addr) != st["xs"][m]:
            errs.append(f"xs[{m}]")
        if await read(dut, 4, addr) != st["xl"][m]:
            errs.append(f"xl[{m}]")
    valid = await read(dut, 6, 1)
    if (best is not None) != bool(valid) or (best is not None and await read(dut, 6, 0) != best):
        errs.append("best")
    if best is not None:
        for i in range(n):
            if await read(dut, 5, i) != bx[i]:
                errs.append(f"bestx[{i}]")
    if await read(dut, 6, 2) != k:
        errs.append("k")
    return errs


@cocotb.test()
async def dmm_par_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.cfg_we.value = 0
    dut.start.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    rng = np.random.default_rng(2027)
    cases = []
    for t in range(N_RANDOM):
        n = int(rng.integers(8, 97))
        cases.append((f"random_{t}_n{n}", T.rand_instance(rng, n), n, T.rand_params(rng)))
    p0 = dict(alpha=5.0, beta=20.0, gamma=0.25, delta=0.0, zeta=0.1, dv_max=0.15)
    cases.append(("dt_floor", T.rand_instance(rng, 40), 40, dict(p0, dv_max=0.0005)))
    cases.append(("xl_cap", T.rand_instance(rng, 16), 16, dict(p0, alpha=255.0, zeta=15.0)))
    cases.append(("unit_only", to_max2sat(*to_ising(np.diag(rng.normal(size=12)), 0.0)), 12, p0))
    cases.append(("ties_v0", T.rand_instance(rng, 24), 24, p0))
    if SEL and os.path.exists(SEL):
        z = np.load(SEL)
        cases.append(("selection", (z["var"], z["q"], z["w"], float(z["const"])), int(z["n"]),
                      json.loads(str(z["params"]))))
    results, fails = [], 0
    for name, sat, n, p in cases:
        prm = DI.quantise_params(p, xf=XF)
        cl = DI.encode(sat)
        M = len(cl["WH"])
        sch = H.schedule(cl, P)
        H.check_banks(cl, sch, P)
        st = DI.init_state(n, M, rng, prm)
        if name == "xl_cap":
            st["xl"][:] = prm["XL_MAX"] - (prm["ONE_XL"] >> 2)
        if name == "ties_v0":
            st["v"][:] = 0
        steps = CHUNK_STEPS if name != "selection" else 5
        await load(dut, cl, sch, prm, n, steps, 10 if name != "selection" else 5, st)
        errs, cyc = [], None
        for ch in range(CHUNKS if name != "selection" else 2):
            st, best, bx, k = DI.run(cl, prm, n, steps, st, 10 if name != "selection" else 5)
            dut.start.value = 1
            await RisingEdge(dut.clk)
            dut.start.value = 0
            await RisingEdge(dut.done)
            await RisingEdge(dut.clk)
            cyc = await read(dut, 6, 4)
            e = await compare(dut, sch, st, best, bx, k, n)
            if e:
                errs.append(f"chunk {ch}: {len(e)} mismatches, first {e[:5]}")
                break
        fails += bool(errs)
        results.append(dict(case=name, n=n, clauses=M, P=P, groups=sch["G"], util=round(sch["util"], 3),
                            cycles_per_step=cyc / steps if cyc else None, bit_exact=not errs, errors=errs))
        dut._log.info(f"{name}: n={n} M={M} G={sch['G']} util={sch['util']:.2f} {cyc / steps:.0f} cycles/step "
                      f"{'BIT-EXACT' if not errs else 'MISMATCH ' + errs[0]}")
    with open(os.environ.get("DMM_PAR_RESULTS", "dmm_par_rtl_results.json"), "w") as fh:
        json.dump(dict(P=P, xf=XF, cases=results, passed=len(cases) - fails, total=len(cases)), fh, indent=2)
    assert fails == 0, f"{fails} of {len(cases)} instances not bit-exact"
