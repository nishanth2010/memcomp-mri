"""
cocotb: quant_mlp.v against the integer golden model mlp_int.py, bit for bit.

Vectors come from make_vectors.py (mlp_vectors.npz): a K -> 32 -> 3 MLP trained on real MRI
embeddings, with every recorded image as one input vector, plus random input codes (including
all-zero and all-maximum vectors) to exercise saturation. Compared per vector: class, the three
output accumulators and the 32 hidden activations. Results in mlp_rtl_results.json.
"""
import json
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly

import _paths  # noqa: F401
import mlp_int as MI

VEC = os.environ.get("MLP_VECTORS", "mlp_vectors.npz")
MAX_VEC = int(os.environ.get("MLP_MAX_VECTORS", "0"))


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
    return v - (1 << 64) if v >> 63 else v


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst.value = 1
    dut.cfg_we.value = 0
    dut.start.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0


async def load_params(dut, P):
    await write(dut, 0, 0, P["K"])
    await write(dut, 0, 1, P["S"])
    for i in range(P["K"]):
        for j in range(MI.H):
            await write(dut, 1, i * MI.H + j, int(P["W1"][i, j]))
    for j in range(MI.H):
        await write(dut, 2, j, int(P["B1"][j]))
        await write(dut, 5, j, int(P["MQ"][j]))
        for c in range(3):
            await write(dut, 3, j * 4 + c, int(P["W2"][j, c]))
    for c in range(3):
        await write(dut, 4, c, int(P["B2"][c]))


async def run_set(dut, P, X, check_hidden=200):
    cls_g, log_g, h_g = MI.infer(P, X)
    bad, first = 0, None
    for r in range(len(X)):
        for i in range(P["K"]):
            await write(dut, 6, i, int(X[r, i]))
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        await RisingEdge(dut.done)
        await RisingEdge(dut.clk)
        ok = await read(dut, 0, 0) == cls_g[r]
        for c in range(3):
            ok &= await read(dut, 1, c) == log_g[r, c]
        if r < check_hidden or not ok:
            for j in range(MI.H):
                ok &= await read(dut, 2, j) == h_g[r, j]
        if not ok:
            bad += 1
            first = first if first is not None else r
    return dict(vectors=len(X), mismatches=bad, first_mismatch=first)


@cocotb.test()
async def mlp_saturation(dut):
    """Synthetic extreme parameters that drive both accumulators into saturation."""
    await reset(dut)
    acc = int(os.environ.get("ACC", "24"))
    lim = 1 << (acc - 1)
    rng = np.random.default_rng(7)
    K = 64
    # |K * 255 * 128| < 2^23, so the biases sit next to the limits to push the sums over them
    near = lambda m: rng.choice([-lim, lim - 1], m) - np.sign(rng.choice([-1, 1], m)) * rng.integers(0, 1 << 20, m)
    P = dict(K=K, S=20, acc_bits=acc, W1=rng.choice([-128, 127], size=(K, MI.H)).astype(np.int64),
             B1=MI.sat(near(MI.H), acc), W2=rng.choice([-128, 127], size=(MI.H, 3)).astype(np.int64),
             B2=MI.sat(near(3), acc), MQ=rng.integers(1 << 4, 1 << 8, MI.H))
    X = rng.integers(200, 256, size=(150, K))
    _, out, h = MI.infer(P, X)
    acc1 = np.tile(P["B1"], (len(X), 1))
    hit1 = 0
    for i in range(K):
        raw = acc1 + X[:, [i]] * P["W1"][i][None, :]
        hit1 += int(((raw >= lim) | (raw < -lim)).sum())
        acc1 = MI.sat(raw, acc)
    acc2, hit = np.tile(P["B2"], (len(X), 1)), 0
    for j in range(MI.H):
        raw = acc2 + h[:, [j]] * P["W2"][j][None, :]
        hit += int(((raw >= lim) | (raw < -lim)).sum())
        acc2 = MI.sat(raw, acc)
    await load_params(dut, P)
    res = await run_set(dut, P, X)
    dut._log.info(f"saturation: {res['vectors']} vectors, {res['mismatches']} mismatches, {hit1} layer-1 and {hit} layer-2 saturating adds")
    assert hit > 0 and hit1 > 0, "stimulus did not reach saturation"
    assert res["mismatches"] == 0


@cocotb.test()
async def mlp_bit_exact(dut):
    await reset(dut)
    z = np.load(VEC)
    P = dict(W1=z["W1"], B1=z["B1"], W2=z["W2"], B2=z["B2"], MQ=z["MQ"], S=int(z["S"]), acc_bits=int(z["acc_bits"]), K=int(z["K"]))
    acc_env = int(os.environ.get("ACC", P["acc_bits"]))
    assert acc_env == P["acc_bits"], f"RTL built with ACC={acc_env}, vectors made for {P['acc_bits']}"
    await load_params(dut, P)
    out = {}
    for name, X in [("recorded", z["X_rec"]), ("random", z["X_rand"])]:
        if MAX_VEC:
            X = X[:MAX_VEC]
        out[name] = await run_set(dut, P, X)
        dut._log.info(f"{name}: {len(X)} vectors, {out[name]['mismatches']} mismatches")
    out["golden_vs_labels"] = {k: float(z[k]) for k in z.files if k.startswith("acc_") or k.startswith("f1_")}
    json.dump(out, open(os.environ.get("MLP_RESULTS", "mlp_rtl_results.json"), "w"), indent=2)
    assert all(v["mismatches"] == 0 for k, v in out.items() if k in ("recorded", "random"))
