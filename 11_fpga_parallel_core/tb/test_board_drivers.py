"""
cocotb: the board's own driver code (board/cores.py: DmmCore, MlpCore) run against the RTL behind the
AXI-Lite bridge. The drivers are ordinary blocking Python; here their bus is the cocotb AXI master,
reached through cocotb.external / cocotb.function, so every register access they make on the board is
replayed on the simulated core. Top dmm_par_axil (P=8) or quant_mlp_axil, see Makefile.drivers.
"""
import os
import sys

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

import _paths  # noqa: F401
import dmm_int as DI
import dmm_par_host as H
import mlp_int as MI
import test_dmm as T
from axil import AxiLite

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(_paths.__file__)), "board"))
from cores import DmmCore, MlpCore  # noqa: E402

TOP = os.environ.get("TOPLEVEL", "")
P = int(os.environ.get("P", "8"))


@cocotb.function
async def _w(axi, off, val):
    await axi.write(off, val)


@cocotb.function
async def _r(axi, off):
    return await axi.read(off)


class SimBus:
    def __init__(self, axi):
        self.axi = axi

    def write32(self, off, val):
        _w(self.axi, off, int(val) & 0xFFFFFFFF)

    def read32(self, off):
        return _r(self.axi, off)


async def reset(dut):
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())
    axi = AxiLite(dut)
    dut.aresetn.value = 0
    for _ in range(4):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)
    return axi


def dmm_session(axi, log):
    rng = np.random.default_rng(9)
    n = 30
    sat = T.rand_instance(rng, n)
    prm = DI.quantise_params(T.rand_params(rng), xf=22)
    cl = DI.encode(sat)
    sch = H.schedule(cl, P)
    slot = sch["slot"].ravel()
    st = DI.init_state(n, len(cl["WH"]), rng, prm)
    core = DmmCore(SimBus(axi), P)
    check = 5
    core.load(n, sch["G"], H.slot_words(cl, sch), sch["D"], [prm[k] for k in DmmCore.PRM], check, check)
    core.set_state(st["v"], np.where(slot >= 0, st["xs"][np.maximum(slot, 0)], 0),
                   np.where(slot >= 0, st["xl"][np.maximum(slot, 0)], 0))
    bad = 0
    for ch in range(3):
        st, best, _, k = DI.run(cl, prm, n, check, st, check)
        core.run(timeout_s=1e9)
        v = core.read_v()
        s = core.status()
        xs = core.read_slots(3, len(slot))
        ok = np.array_equal(v, st["v"]) and s["best"] == best and s["k"] == k and \
            all(xs[i] == st["xs"][m] for i, m in enumerate(slot) if m >= 0)
        log.info(f"DmmCore chunk {ch}: {'BIT-EXACT' if ok else 'MISMATCH'} ({s['cycles']} cycles)")
        bad += not ok
    return bad


def mlp_session(axi, log):
    rng = np.random.default_rng(3)
    K, acc = 8, 24
    lim = 1 << (acc - 1)
    Pm = dict(K=K, S=14, acc_bits=acc, W1=rng.integers(-128, 128, (K, MI.H)), B1=rng.integers(-lim // 8, lim // 8, MI.H),
              W2=rng.integers(-128, 128, (MI.H, 3)), B2=rng.integers(-lim // 8, lim // 8, 3), MQ=rng.integers(1, 1 << 12, MI.H))
    X = rng.integers(0, 8, (12, K))
    cls, out, _ = MI.infer(Pm, X)
    core = MlpCore(SimBus(axi))
    core.load(Pm["W1"], Pm["B1"], Pm["W2"], Pm["B2"], Pm["MQ"], Pm["S"])
    bad = 0
    for i in range(len(X)):
        c, lg = core.infer(X[i])
        bad += int(c != cls[i] or lg != [int(v) for v in out[i]])
    log.info(f"MlpCore: {len(X)} vectors, {bad} mismatches")
    return bad


@cocotb.test(skip=TOP != "dmm_par_axil")
async def dmm_driver(dut):
    axi = await reset(dut)
    bad = await cocotb.external(dmm_session)(axi, dut._log)
    assert bad == 0


@cocotb.test(skip=TOP != "quant_mlp_axil")
async def mlp_driver(dut):
    axi = await reset(dut)
    bad = await cocotb.external(mlp_session)(axi, dut._log)
    assert bad == 0
