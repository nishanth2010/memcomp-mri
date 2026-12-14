"""
cocotb: dmm_par behind the AXI4-Lite bridge (dmm_par_axil.v), driven exactly the way the PYNQ host
(board/dmm_board.py) drives it: bulk loads with auto-increment, start, poll CTRL, read back state.
Two random instances, two chunks each, compared with the integer golden model dmm_int.run.
"""
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

import _paths  # noqa: F401
import dmm_int as DI
import dmm_par_host as H
import test_dmm as T
from axil import AxiLite, ID

P = int(os.environ.get("P", "8"))
XF = int(os.environ.get("XF", "22"))


async def load(bus, cl, sch, prm, n, steps, check, st):
    await bus.bulk(0, 0, [n, sch["G"], steps, check, prm["ALPHA"], prm["BETA"], prm["ZETA"], prm["GAMMA"],
                          prm["DELTA"], prm["DVMAX"], prm["EPS"], prm["KMAX"]])
    await bus.bulk(7, 0, [int(d) for d in sch["D"]])
    await bus.bulk(1, 0, H.slot_words(cl, sch))
    await bus.bulk(2, 0, [int(x) for x in st["v"]])
    flat = sch["slot"].ravel()
    await bus.bulk(3, 0, [int(st["xs"][m]) if m >= 0 else 0 for m in flat])
    await bus.bulk(4, 0, [int(st["xl"][m]) if m >= 0 else 0 for m in flat])


@cocotb.test()
async def dmm_through_axi(dut):
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())
    bus = AxiLite(dut)
    dut.aresetn.value = 0
    for _ in range(4):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)
    assert await bus.read(ID) == 0x444D4D50
    rng = np.random.default_rng(5)
    fails = 0
    for t, n in enumerate((24, 40)):
        sat = T.rand_instance(rng, n)
        prm = DI.quantise_params(T.rand_params(rng), xf=XF)
        cl = DI.encode(sat)
        sch = H.schedule(cl, P)
        st = DI.init_state(n, len(cl["WH"]), rng, prm)
        steps, check = 12, 4
        await load(bus, cl, sch, prm, n, steps, check, st)
        for ch in range(2):
            st, best, bx, k = DI.run(cl, prm, n, steps, st, check)
            await bus.run()
            errs = []
            for i in range(n):
                if T.signed(await bus.get(2, i), 64) != st["v"][i]:
                    errs.append(f"v[{i}]")
            for addr, m in enumerate(sch["slot"].ravel()):
                if m >= 0 and (await bus.get(3, addr) != st["xs"][m] or await bus.get(4, addr) != st["xl"][m]):
                    errs.append(f"x[{m}]")
            if best is not None and (await bus.get(6, 0) != best or
                                     [await bus.get(5, i) for i in range(n)] != [int(b) for b in bx]):
                errs.append("best")
            if await bus.get(6, 2) != k:
                errs.append("k")
            dut._log.info(f"case {t} n={n} chunk {ch}: {'BIT-EXACT' if not errs else errs[:5]}")
            fails += bool(errs)
    assert fails == 0
