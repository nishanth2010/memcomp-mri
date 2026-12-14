"""Minimal AXI4-Lite master for cocotb (no extra packages) and the axil_bridge register map."""
from cocotb.triggers import RisingEdge, ReadOnly

CTRL, SEL, ADDR, WLO, WHI, RLO, RHI, ID = (0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C)


class AxiLite:
    def __init__(self, dut):
        self.d = dut
        for s in ("awvalid", "wvalid", "bready", "arvalid", "rready"):
            getattr(dut, "s_axi_" + s).value = 0
        dut.s_axi_wstrb.value = 0xF

    async def write(self, addr, data):
        d = self.d
        d.s_axi_awaddr.value = addr
        d.s_axi_awvalid.value = 1
        d.s_axi_wdata.value = data & 0xFFFFFFFF
        d.s_axi_wvalid.value = 1
        d.s_axi_bready.value = 1
        aw = w = False
        while not (aw and w):
            await RisingEdge(d.clk if hasattr(d, "clk") else d.aclk)
            if d.s_axi_awready.value == 1:
                aw = True
                d.s_axi_awvalid.value = 0
            if d.s_axi_wready.value == 1:
                w = True
                d.s_axi_wvalid.value = 0
        while True:
            await RisingEdge(d.aclk)
            if d.s_axi_bvalid.value == 1:
                break
        d.s_axi_bready.value = 0

    async def read(self, addr):
        d = self.d
        d.s_axi_araddr.value = addr
        d.s_axi_arvalid.value = 1
        d.s_axi_rready.value = 1
        while True:
            await RisingEdge(d.aclk)
            if d.s_axi_arready.value == 1:
                d.s_axi_arvalid.value = 0
            if d.s_axi_rvalid.value == 1:
                v = d.s_axi_rdata.value.integer
                break
        d.s_axi_rready.value = 0
        await RisingEdge(d.aclk)
        return v

    # core access through the bridge
    async def cfg(self, sel, addr, data):
        await self.write(SEL, sel)
        await self.write(ADDR, addr)
        await self.write(WLO, data & 0xFFFFFFFF)
        await self.write(WHI, (data >> 32) & 0xFFFFFFFF)

    async def bulk(self, sel, addr0, words):
        await self.write(CTRL, 2)                       # auto-increment on
        await self.write(SEL, sel)
        await self.write(ADDR, addr0)
        for w in words:
            w = int(w) & ((1 << 64) - 1)
            await self.write(WLO, w & 0xFFFFFFFF)
            await self.write(WHI, w >> 32)
        await self.write(CTRL, 0)

    async def get(self, sel, addr):
        await self.write(SEL, sel)
        await self.write(ADDR, addr)
        lo = await self.read(RLO)
        hi = await self.read(RHI)
        return lo | hi << 32

    async def run(self):
        await self.write(CTRL, 1)
        while True:
            s = await self.read(CTRL)
            if s & 2 and not s & 1:
                return
