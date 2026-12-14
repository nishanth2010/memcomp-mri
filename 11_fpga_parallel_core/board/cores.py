"""
Host drivers for the two cores behind axil_bridge.v (register map below), for the PYNQ board.
They only need a bus object with write32(offset, value) and read32(offset) for one core's window:
on the board that is pynq.MMIO (see MmioBus); in the tests it is the cocotb AXI master (tb/test_board_drivers.py),
so the exact register sequences used on the board are checked against the RTL.

axil_bridge: 0x00 CTRL (w: bit0 start, bit1 auto-increment; r: bit0 busy, bit1 done), 0x04 SEL, 0x08 ADDR,
             0x0C WLO, 0x10 WHI (writing WHI issues one 64-bit core write), 0x14 RLO, 0x18 RHI, 0x1C ID
"""
import time

import numpy as np

CTRL, SEL, ADDR, WLO, WHI, RLO, RHI, ID = (0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C)
DMM_ID, MLP_ID = 0x444D4D50, 0x4D4C5030
M64 = (1 << 64) - 1


class MmioBus:
    """pynq.MMIO window of one core."""

    def __init__(self, base, size=0x10000):
        from pynq import MMIO
        self.m = MMIO(base, size)

    def write32(self, off, val):
        self.m.write(off, int(val) & 0xFFFFFFFF)

    def read32(self, off):
        return int(self.m.read(off))


class AxilCore:
    def __init__(self, bus, expect_id=None):
        self.b = bus
        if expect_id is not None:
            got = self.b.read32(ID)
            if got != expect_id:
                raise RuntimeError(f"core ID 0x{got:08x}, expected 0x{expect_id:08x} (wrong overlay or address?)")

    def cfg(self, sel, addr, data):
        data = int(data) & M64
        self.b.write32(SEL, sel)
        self.b.write32(ADDR, addr)
        self.b.write32(WLO, data & 0xFFFFFFFF)
        self.b.write32(WHI, data >> 32)

    def bulk(self, sel, addr0, words):
        w32 = self.b.write32
        w32(CTRL, 2)
        w32(SEL, sel)
        w32(ADDR, addr0)
        for w in words:
            w = int(w) & M64
            w32(WLO, w & 0xFFFFFFFF)
            w32(WHI, w >> 32)
        w32(CTRL, 0)

    def get(self, sel, addr):
        self.b.write32(SEL, sel)
        self.b.write32(ADDR, addr)
        return self.b.read32(RLO) | self.b.read32(RHI) << 32

    def get_many(self, sel, addrs):
        """Reads with SEL written once (the read port follows SEL/ADDR one clock later)."""
        self.b.write32(SEL, sel)
        out = []
        for a in addrs:
            self.b.write32(ADDR, int(a))
            out.append(self.b.read32(RLO) | self.b.read32(RHI) << 32)
        return out

    def run(self, timeout_s=60.0):
        self.b.write32(CTRL, 1)
        t_end = time.perf_counter() + timeout_s
        while True:
            s = self.b.read32(CTRL)
            if s & 2 and not s & 1:
                return
            if time.perf_counter() > t_end:
                raise TimeoutError("core did not finish")


def s64(v):
    return v - (1 << 64) if v >> 63 else v


class DmmCore(AxilCore):
    """dmm_par: load a scheduled instance, set a state, run, read v / x_s / x_l / status."""
    PRM = ("ALPHA", "BETA", "ZETA", "GAMMA", "DELTA", "DVMAX", "EPS", "KMAX")

    def __init__(self, bus, P):
        super().__init__(bus, DMM_ID)
        self.P = P

    def load(self, n, G, words, D, prm_vals, steps, check):
        self.n, self.G = n, G
        self.bulk(0, 0, [n, G, steps, check] + [int(x) for x in prm_vals])
        self.bulk(7, 0, D)
        self.bulk(1, 0, words)

    def set_steps(self, steps, check):
        self.bulk(0, 2, [steps, check])

    def set_state(self, v, xs_slot, xl_slot):
        self.bulk(2, 0, [int(x) & M64 for x in v])
        self.bulk(3, 0, xs_slot)
        self.bulk(4, 0, xl_slot)

    def read_v(self):
        return np.array([s64(x) for x in self.get_many(2, range(self.n))], np.int64)

    def read_slots(self, sel, n_slots):
        return np.array(self.get_many(sel, range(n_slots)), np.int64)

    def status(self):
        st = self.get_many(6, range(5))
        return dict(best=st[0], best_valid=st[1], k=st[2], steps=st[3], cycles=st[4])


class MlpCore(AxilCore):
    """quant_mlp: load integer parameters once, then classify code vectors."""
    H = 32

    def __init__(self, bus):
        super().__init__(bus, MLP_ID)

    def load(self, W1, B1, W2, B2, MQ, S):
        K = W1.shape[0]
        self.K = K
        self.cfg(0, 0, K)
        self.cfg(0, 1, S)
        self.bulk(1, 0, np.asarray(W1).reshape(-1))
        self.bulk(2, 0, B1)
        self.bulk(5, 0, MQ)
        w2 = np.zeros(self.H * 4, np.int64)
        for j in range(self.H):
            w2[j * 4: j * 4 + 3] = W2[j]
        self.bulk(3, 0, w2)
        self.bulk(4, 0, B2)

    def infer(self, codes):
        self.bulk(6, 0, codes)
        self.run()
        c = self.get(0, 0)
        return c, [s64(x) for x in self.get_many(1, range(3))]
