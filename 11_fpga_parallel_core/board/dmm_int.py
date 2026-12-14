"""
Integer golden model of the DMM core: the reference the RTL (rtl/dmm_core.v) must match bit for bit.

Every quantity is an integer; '>>' is an arithmetic shift (floor), exactly as Verilog '>>>' on
signed values. One Euler step, all updates from the OLD state:

  T_l   = ONE - q_l * v[var_l]                  per literal, Q2.14 (unit clause: T_b = BIG)
  C     = min(T_a, T_b) >> 1                    clause function C_m, Q2.14
  G_a   = q_a * (T_b >> 1)   (unit: q_a * ONE/2)   gradient term
  R_a   = (q_a*ONE - v_a) >> 1 if T_a <= T_b else 0   rigidity term
  coef  = (WH * (((xl*xs >> 15) * G >> XF) + ((((ONE_XL + (ZETA*xl >> 12)) * (ONE_S - xs)) >> 15) * R >> XF))) >> 15
  dv[var] += coef
  k     = smallest k in [0, KMAX] with max|dv| <= DVMAX << k         (dt = 2^-k)
  v    <- clip(v + (dv >> k), -ONE, ONE)
  xs   <- clip(xs + (((((xs + EPS) * (C - GAMMA)) >> 14) * BETA >> 8) >> k), 0, ONE_S)
  xl   <- clip(xl + ((to_xf(((WH * (C - DELTA)) >> 15) * ALPHA >> 8)) >> k), ONE_XL, XL_MAX)
Every CHECK steps (after the update): violated weight = sum of WH over clauses with no true
literal (literal true iff q*v > 0); the lowest value and its assignment x = [v > 0] are kept.

Formats: v Q2.14 (16 bit), x_s Q1.15 (16 bit), clause weights Q1.15 (16 bit),
x_l Q10.XF (XF = 22 -> 32 bit; XF = 6 is the plan's 16-bit Q10.6), alpha/beta Q8.8, zeta Q4.12,
gamma/delta/dv_max Q2.14, eps Q1.15.

Week-11 finding behind XF = 22: with Q10.6, most x_l increments (dt * alpha * w * C, often < 1/64)
truncate to 0, so the long-term memory barely grows; the fx16 results of week 11 were in effect
"weak long-term memory".
"""
import numpy as np

ONE, ONE_S = 1 << 14, 1 << 15
BIG = 1 << 20


def quantise_params(p, xf=22, xl_int=10, kmax=7):
    q = dict(ALPHA=int(round(p["alpha"] * 256)), BETA=int(round(p["beta"] * 256)),
             ZETA=int(round(p["zeta"] * 4096)), GAMMA=int(round(p["gamma"] * ONE)),
             DELTA=int(round(p.get("delta", 0.0) * ONE)), DVMAX=max(1, int(round(p["dv_max"] * ONE))),
             EPS=int(round(p.get("eps", 1e-3) * ONE_S)), XF=xf, KMAX=kmax)
    q["ONE_XL"] = 1 << xf
    q["XL_MAX"] = (1 << (xl_int + xf)) - 1
    return q


def encode(sat):
    """MAX-2-SAT clauses (var, q, w) -> integer arrays. Weights Q1.15, at least 1."""
    var, q, w, _ = sat
    WH = np.maximum(np.round(w / w.max() * ONE_S), 1).astype(np.int64)
    return dict(va=var[:, 0].astype(np.int64), vb=var[:, 1].astype(np.int64), qa=q[:, 0].astype(np.int64),
                qb=q[:, 1].astype(np.int64), WH=WH)


def init_state(n, M, rng, prm):
    v = np.floor(rng.uniform(-1, 1, n) * ONE).astype(np.int64)
    return dict(v=v, xs=np.full(M, ONE_S // 2, np.int64), xl=np.full(M, prm["ONE_XL"], np.int64))


def to_xf(x14, xf):
    return x14 << (xf - 14) if xf >= 14 else x14 >> (14 - xf)


def step(st, cl, prm, n):
    v, xs, xl = st["v"], st["xs"], st["xl"]
    va, vb, qa, qb, WH = cl["va"], cl["vb"], cl["qa"], cl["qb"], cl["WH"]
    unit = qb == 0
    Ta = ONE - qa * v[va]
    Tb = np.where(unit, BIG, ONE - qb * v[vb])
    C = np.minimum(Ta, Tb) >> 1
    Ga = np.where(unit, qa * (ONE >> 1), qa * (Tb >> 1))
    Gb = qb * (Ta >> 1)
    Ra = np.where(Ta <= Tb, (qa * ONE - v[va]) >> 1, 0)
    Rb = np.where(~unit & (Tb <= Ta), (qb * ONE - v[vb]) >> 1, 0)
    XF = prm["XF"]
    xlxs = (xl * xs) >> 15
    opz = (prm["ONE_XL"] + ((prm["ZETA"] * xl) >> 12)) * (ONE_S - xs) >> 15
    ca = (WH * ((((xlxs * Ga) >> XF)) + ((opz * Ra) >> XF))) >> 15
    cb = (WH * ((((xlxs * Gb) >> XF)) + ((opz * Rb) >> XF))) >> 15
    dv = np.zeros(n, np.int64)
    np.add.at(dv, va, ca)
    np.add.at(dv, vb[~unit], cb[~unit])
    mx = int(np.abs(dv).max()) if len(dv) else 0
    k = 0
    while k < prm["KMAX"] and mx > (prm["DVMAX"] << k):
        k += 1
    v_new = np.clip(v + (dv >> k), -ONE, ONE)
    dxs = ((((xs + prm["EPS"]) * (C - prm["GAMMA"])) >> 14) * prm["BETA"]) >> 8
    xs_new = np.clip(xs + (dxs >> k), 0, ONE_S)
    dxl = to_xf((((WH * (C - prm["DELTA"])) >> 15) * prm["ALPHA"]) >> 8, XF)
    xl_new = np.clip(xl + (dxl >> k), prm["ONE_XL"], prm["XL_MAX"])
    return dict(v=v_new, xs=xs_new, xl=xl_new), k


def violated(v, cl):
    ta = cl["qa"] * v[cl["va"]] > 0
    tb = (cl["qb"] != 0) & (cl["qb"] * v[cl["vb"]] > 0)
    return int(cl["WH"][~(ta | tb)].sum())


def run(cl, prm, n, steps, state, check_every=10):
    """Runs `steps` steps from `state`. Returns final state, best violated weight, best x, last k."""
    st = {k: v.copy() for k, v in state.items()}
    best, best_x, k = None, None, 0
    for t in range(1, steps + 1):
        st, k = step(st, cl, prm, n)
        if t % check_every == 0:
            e = violated(st["v"], cl)
            if best is None or e < best:
                best, best_x = e, (st["v"] > 0).astype(np.int8)
    return st, best, best_x, k


def solve(Q, c, sat, p, steps, seed, restarts=1, check_every=10, xf=22):
    """Host-side restarts around the integer core. Returns (best energy on Q, best x)."""
    from qubo import energy
    prm = quantise_params(p, xf=xf)
    cl = encode(sat)
    n, M = Q.shape[0], len(cl["WH"])
    rng = np.random.default_rng(seed)
    best_e, best_x = np.inf, None
    for _ in range(restarts):
        _, _, x, _ = run(cl, prm, n, max(check_every, steps // restarts), init_state(n, M, rng, prm), check_every)
        if x is not None:
            e = energy(Q, c, x.astype(float))
            if e < best_e:
                best_e, best_x = e, x
    return best_e, best_x
