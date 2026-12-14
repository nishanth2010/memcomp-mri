"""
cocotb: dmm_core.v against the integer golden model dmm_int.py, bit for bit.

Instances: random sparse weighted MAX-2-SAT (from random 2-local QUBOs, n = 8..64) with random
parameters, plus corner cases (dt always at its floor, x_l driven to its cap, all-unit clauses),
plus one 3D spin glass (sg3d_6, n = 216). Each instance runs in chunks of steps; after every chunk
the full state (v, x_s, x_l), the best violated weight, the best assignment and the last k are compared.
Results (and coverage counts) are written to dmm_rtl_results.json.
"""
import json
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly

import _paths  # noqa: F401
import dmm_int as DI
from qubo import to_ising, to_max2sat

XF = int(os.environ.get("XF", "22"))
N_RANDOM = int(os.environ.get("DMM_N_RANDOM", "30"))
CHUNKS = int(os.environ.get("DMM_CHUNKS", "4"))
CHUNK_STEPS = int(os.environ.get("DMM_CHUNK_STEPS", "50"))


def rand_params(rng):
    return dict(alpha=float(np.exp(rng.uniform(np.log(0.5), np.log(20)))), beta=float(np.exp(rng.uniform(np.log(5), np.log(60)))),
                gamma=float(rng.uniform(0.05, 0.45)), delta=float(rng.choice([0.0, 0.05])),
                zeta=float(np.exp(rng.uniform(np.log(0.01), np.log(1.0)))), dv_max=float(rng.choice([0.02, 0.05, 0.1, 0.2, 0.5])))


def rand_instance(rng, n):
    Q = np.zeros((n, n))
    for _ in range(2 * n):
        i, j = sorted(rng.choice(n, 2, replace=False))
        Q[i, j] = rng.normal()
    Q[np.diag_indices(n)] = rng.normal(size=n)
    return to_max2sat(*to_ising(Q, 0.0))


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
    await ReadOnly()
    v = dut.rd_data.value.integer
    await RisingEdge(dut.clk)
    return v


def signed(x, bits):
    return x - (1 << bits) if x >> (bits - 1) else x


async def load(dut, cl, prm, n, steps, check, state):
    M = len(cl["WH"])
    for a, val in enumerate([n, M, steps, check, prm["ALPHA"], prm["BETA"], prm["ZETA"], prm["GAMMA"],
                             prm["DELTA"], prm["DVMAX"], prm["EPS"], prm["KMAX"]]):
        await write(dut, 0, a, val)
    code = {1: 1, -1: 3, 0: 0}
    for m in range(M):
        w = (int(cl["va"][m]) | int(cl["vb"][m]) << 16 | code[int(cl["qa"][m])] << 32 | code[int(cl["qb"][m])] << 34
             | int(cl["WH"][m]) << 36)
        await write(dut, 1, m, w)
    await load_state(dut, state, n, M)


async def load_state(dut, st, n, M):
    for i in range(n):
        await write(dut, 2, i, int(st["v"][i]))
    for m in range(M):
        await write(dut, 3, m, int(st["xs"][m]))
        await write(dut, 4, m, int(st["xl"][m]))


async def run_chunk(dut):
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    while True:
        await RisingEdge(dut.done)
        break
    await RisingEdge(dut.clk)


async def compare(dut, st, best, bx, k, n, M):
    errs = []
    for i in range(n):
        if signed(await read(dut, 2, i), 64) != st["v"][i]:
            errs.append(f"v[{i}]")
    for m in range(M):
        if await read(dut, 3, m) != st["xs"][m]:
            errs.append(f"xs[{m}]")
        if await read(dut, 4, m) != st["xl"][m]:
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


def coverage(cl, prm, n, state, steps):
    st = {a: b.copy() for a, b in state.items()}
    ks, xl_cap, xs_hi, xs_lo, v_sat = set(), 0, 0, 0, 0
    for _ in range(steps):
        st, k = DI.step(st, cl, prm, n)
        ks.add(int(k))
        xl_cap += int((st["xl"] == prm["XL_MAX"]).sum())
        xs_hi += int((st["xs"] == DI.ONE_S).sum())
        xs_lo += int((st["xs"] == 0).sum())
        v_sat += int((np.abs(st["v"]) == DI.ONE).sum())
    return dict(k_values=sorted(ks), xl_at_cap=xl_cap, xs_at_1=xs_hi, xs_at_0=xs_lo, v_saturated=v_sat)


@cocotb.test()
async def dmm_bit_exact(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.cfg_we.value = 0
    dut.start.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    rng = np.random.default_rng(2026)
    cases = []
    for t in range(N_RANDOM):
        n = int(rng.integers(8, 65))
        cases.append((f"random_{t}_n{n}", rand_instance(rng, n), n, rand_params(rng)))
    p0 = dict(alpha=5.0, beta=20.0, gamma=0.25, delta=0.0, zeta=0.1, dv_max=0.15)
    cases.append(("dt_floor", rand_instance(rng, 32), 32, dict(p0, dv_max=0.0005)))
    cases.append(("xl_cap", rand_instance(rng, 16), 16, dict(p0, alpha=255.0, delta=0.0)))
    Q1 = np.diag(rng.normal(size=12))
    cases.append(("unit_only", to_max2sat(*to_ising(Q1, 0.0)), 12, p0))
    cases.append(("ties_v0", rand_instance(rng, 24), 24, p0))           # v = 0: T_a = T_b in every clause
    try:
        from bench_instances import FAMILIES
        Q, c = FAMILIES["sg3d_6"](0)
        cases.append(("sg3d_6", to_max2sat(*to_ising(Q, c)), 216, p0))
    except Exception as e:  # noqa: BLE001
        dut._log.warning(f"sg3d_6 skipped: {e}")
    results, fails = [], 0
    for name, sat, n, p in cases:
        prm = DI.quantise_params(p, xf=XF)
        cl = DI.encode(sat)
        M = len(cl["WH"])
        st = DI.init_state(n, M, rng, prm)
        if name == "xl_cap":
            st["xl"][:] = prm["XL_MAX"] - (prm["ONE_XL"] >> 2)        # start next to the cap
        if name == "ties_v0":
            st["v"][:] = 0
        cov = coverage(cl, prm, n, st, CHUNKS * CHUNK_STEPS)
        await load(dut, cl, prm, n, CHUNK_STEPS, 10, st)
        errs = []
        for ch in range(CHUNKS):
            st, best, bx, k = DI.run(cl, prm, n, CHUNK_STEPS, st, 10)
            await run_chunk(dut)
            e = await compare(dut, st, best, bx, k, n, M)
            if e:
                errs.append(f"chunk {ch}: {len(e)} mismatches, first {e[:5]}")
                break
        fails += bool(errs)
        results.append(dict(case=name, n=n, clauses=M, steps=CHUNKS * CHUNK_STEPS, bit_exact=not errs, errors=errs, **cov))
        dut._log.info(f"{name}: n={n} M={M} {'BIT-EXACT' if not errs else 'MISMATCH ' + errs[0]}  k seen {cov['k_values']}")
    json.dump(dict(xf=XF, cases=results, passed=len(cases) - fails, total=len(cases)),
              open(os.environ.get("DMM_RESULTS", "dmm_rtl_results.json"), "w"), indent=2)
    assert fails == 0, f"{fails} of {len(cases)} instances not bit-exact"
