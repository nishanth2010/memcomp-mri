"""
cocotb: quant_mlp behind the AXI4-Lite bridge (quant_mlp_axil.v), the way the PYNQ host drives it on the
board: bulk parameter load with auto-increment, per-image input write, start, poll, read class/logits.
Compared with mlp_int.infer on random parameters and inputs (including saturating ones).
"""
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

import _paths  # noqa: F401
import mlp_int as MI
from axil import AxiLite, ID

N_VEC = int(os.environ.get("AXI_N_VEC", "40"))


@cocotb.test()
async def mlp_through_axi(dut):
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())
    bus = AxiLite(dut)
    dut.aresetn.value = 0
    for _ in range(4):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)
    assert await bus.read(ID) == 0x4D4C5030
    rng = np.random.default_rng(11)
    K, acc = 12, 24
    lim = 1 << (acc - 1)
    P = dict(K=K, S=16, acc_bits=acc, W1=rng.integers(-128, 128, (K, MI.H)), B1=rng.integers(-lim // 4, lim // 4, MI.H),
             W2=rng.integers(-128, 128, (MI.H, 3)), B2=rng.integers(-lim // 4, lim // 4, 3), MQ=rng.integers(1, 1 << 12, MI.H))
    X = rng.integers(0, 8, (N_VEC, K))
    X[:5] = 7
    cls, out, h = MI.infer(P, X)
    await bus.cfg(0, 0, K)
    await bus.cfg(0, 1, P["S"])
    await bus.bulk(1, 0, [P["W1"][i, j] for i in range(K) for j in range(MI.H)])
    await bus.bulk(2, 0, P["B1"])
    await bus.bulk(5, 0, P["MQ"])
    w2 = np.zeros(MI.H * 4, np.int64)
    for j in range(MI.H):
        w2[j * 4: j * 4 + 3] = P["W2"][j]
    await bus.bulk(3, 0, w2)
    await bus.bulk(4, 0, P["B2"])
    bad = 0
    for r in range(N_VEC):
        await bus.bulk(6, 0, X[r])
        await bus.run()
        c = await bus.get(0, 0)
        lg = [(lambda v: v - (1 << 64) if v >> 63 else v)(await bus.get(1, k)) for k in range(3)]
        bad += int(c != cls[r] or lg != list(out[r]))
    dut._log.info(f"{N_VEC} vectors through AXI-Lite, {bad} mismatches")
    assert bad == 0
