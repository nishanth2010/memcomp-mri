"""
Host side of the P-way parallel DMM core (rtl/dmm_par.v): clause scheduling and slot packing.

The core processes one GROUP of P clauses per clock. In group g, lane l must hold a clause whose first
literal is a variable in bank l (variable mod P == l) and, for a two-literal clause, whose second
literal is in bank (l + D[g]) mod P. schedule() builds such groups for any clause list:
  * each two-literal clause can be stored in either literal order (the equations are symmetric), which
    gives it two possible (lane, shift) buckets; a greedy pass puts it in the emptier bucket;
  * for every shift d, max over lanes of the bucket size groups are opened;
  * unit clauses fill free slots of their lane in any group; leftovers open extra groups.
The result is a permutation of the clauses: the integer golden model (dmm_int.py) is unchanged, and
the core is bit-exact to it because the dv sums do not depend on the order of the terms.
"""
import numpy as np

import dmm_int as DI


def schedule(cl, P):
    """Returns dict(slot = (G, P) clause index or -1, swap = (G, P) bool, D = (G,) shifts, G, util)."""
    va, vb, qb = cl["va"], cl["vb"], cl["qb"]
    M = len(va)
    unit = qb == 0
    buckets = {}                                     # (lane, d) -> list of (m, swapped)
    cnt = np.zeros((P, P), np.int64)
    pairs = np.flatnonzero(~unit)
    for m in pairs:
        a, b = int(va[m]), int(vb[m])
        o1 = (a % P, (b - a) % P)
        o2 = (b % P, (a - b) % P)
        if cnt[o2] < cnt[o1]:
            buckets.setdefault(o2, []).append((m, True))
            cnt[o2] += 1
        else:
            buckets.setdefault(o1, []).append((m, False))
            cnt[o1] += 1
    slot, swap, D = [], [], []
    for d in range(P):
        need = int(cnt[:, d].max()) if len(pairs) else 0
        for r in range(need):
            row = np.full(P, -1, np.int64)
            sw = np.zeros(P, bool)
            for lane in range(P):
                lst = buckets.get((lane, d), [])
                if r < len(lst):
                    row[lane], sw[lane] = lst[r]
            slot.append(row)
            swap.append(sw)
            D.append(d)
    slot = np.array(slot, np.int64).reshape(-1, P)
    swap = np.array(swap, bool).reshape(-1, P)
    D = list(D)
    units = np.flatnonzero(unit)
    by_lane = {}
    for m in units:
        by_lane.setdefault(int(va[m]) % P, []).append(int(m))
    for lane, ms in by_lane.items():
        free = list(np.flatnonzero(slot[:, lane] < 0)) if len(slot) else []
        for m in ms:
            if free:
                slot[free.pop(0), lane] = m
            else:
                row = np.full((1, P), -1, np.int64)
                row[0, lane] = m
                slot = np.vstack([slot, row]) if len(slot) else row
                swap = np.vstack([swap, np.zeros((1, P), bool)]) if len(swap) else np.zeros((1, P), bool)
                D.append(0)
    G = len(slot)
    D = np.array(D, np.int64)
    used = int((slot >= 0).sum())
    assert used == M, (used, M)
    return dict(slot=slot, swap=swap, D=D, G=G, util=M / max(1, G * P))


def slot_words(cl, sch):
    """64-bit clause words per slot (address g * P + l), valid bit 52; literal order as scheduled."""
    code = {1: 1, -1: 3, 0: 0}
    G, P = sch["slot"].shape
    words = np.zeros(G * P, dtype=object)
    for g in range(G):
        for lane in range(P):
            m = sch["slot"][g, lane]
            if m < 0:
                words[g * P + lane] = 0
                continue
            a, b, qa, qb = int(cl["va"][m]), int(cl["vb"][m]), int(cl["qa"][m]), int(cl["qb"][m])
            if sch["swap"][g, lane]:
                a, b, qa, qb = b, a, qb, qa
            if qb == 0:
                b = a                                    # unused second literal: any row of a valid bank
            words[g * P + lane] = (a | b << 16 | code[qa] << 32 | code[qb] << 34 | int(cl["WH"][m]) << 36 | 1 << 52)
    return words


def check_banks(cl, sch, P):
    """Every scheduled slot satisfies the bank constraints (used by the tests)."""
    for g in range(sch["G"]):
        for lane in range(P):
            m = sch["slot"][g, lane]
            if m < 0:
                continue
            a, b = int(cl["va"][m]), int(cl["vb"][m])
            if sch["swap"][g, lane]:
                a, b = b, a
            assert a % P == lane
            if cl["qb"][m] != 0:
                assert b % P == (lane + sch["D"][g]) % P
    return True


def cycles_per_step(n, G, P, k=4, check=False, new_best=False):
    """Clock cycles of one step of rtl/dmm_par.v (pipelined version), see the header of the RTL."""
    nb = -(-n // P)
    c = nb + (G + 3) + (nb + 1) + (k + 1) + nb + (G + 1) + 1
    if check:
        c += (G + 3) + 1 + (nb if new_best else 0)
    return c
