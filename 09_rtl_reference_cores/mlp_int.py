"""
Integer golden model of quant_mlp (rtl/quant_mlp.v): K -> 32 -> 3, bit-exact reference.

  inputs   b-bit channel codes (unsigned, b <= 8)
  layer 1  int8 weights, one scale per hidden unit (input step and standardisation folded in);
           acc = sat(B1[j]); for i in 0..K-1: acc = sat(acc + code[i] * W1[i][j])   (saturating, ACC bits)
  requant  h[j] = clip((max(acc, 0) * MQ[j] + 2^(S-1)) >> S, 0, 255)                 (uint8)
  layer 2  acc = sat(B2[c]); for j in 0..31: acc = sat(acc + h[j] * W2[j][c]); class = first argmax
Everything is integer; the per-add saturation and the loop order are what the RTL does.
"""
import numpy as np

H = 32


def sym_q(w, bits=8, axis=0):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(w).max(axis=axis, keepdims=True) / qmax
    s = np.where(s == 0, 1.0, s)
    return np.clip(np.round(w / s), -qmax - 1, qmax).astype(np.int64), s


def sat(x, acc_bits):
    lim = 1 << (acc_bits - 1)
    return np.clip(x, -lim, lim - 1)


def codes(emb, ch, bits, lo, hi):
    from qubo import quantise_codes
    return np.stack([quantise_codes(emb[:, c], lo[c], hi[c], b) for c, b in zip(ch, bits)], 1).astype(np.int64)


def build(mlp, scaler, ch, bits, lo, hi, emb_tr, acc_bits=24):
    """Integer parameters from a trained sklearn MLP (32 ReLU units) on standardised dequantised features."""
    ch, bits = np.asarray(ch), np.asarray(bits)
    lo_c, hi_c = lo[ch], hi[ch]
    step = (hi_c - lo_c) / (2.0 ** bits - 1)
    mu, sd = scaler.mean_, scaler.scale_
    W1, b1 = mlp.coefs_[0], mlp.intercepts_[0]
    W2, b2 = mlp.coefs_[1], mlp.intercepts_[1]
    A = W1 * (step / sd)[:, None]
    b1f = b1 + ((lo_c - mu) / sd) @ W1
    alive = np.abs(A).max(0) > 0                      # dead units: weights 0 -> output relu(b1f) is constant
    A_q, sa = sym_q(A, 8, axis=0)
    W2_q, s2 = sym_q(W2, 8, axis=0)
    h_tr = np.maximum(codes(emb_tr, ch, bits, lo, hi) @ A_q * sa + b1f, 0) * alive
    sh = max(h_tr.max(), 1e-8) / 255.0
    r = np.where(alive, (sa / sh).ravel(), 0.0)        # dead units: multiplier 0
    S = int(np.clip(15 - np.ceil(np.log2(max(r.max(), 1e-12))), 1, 40))
    MQ = np.round(r * 2 ** S).astype(np.int64)
    B1 = sat(np.where(alive, np.round(b1f / sa.ravel()), 0).astype(np.int64), acc_bits)
    b2 = b2 + np.maximum(b1f * ~alive, 0) @ W2          # dead units are constants: fold them into the bias
    B2 = sat(np.round(b2 / (sh * s2.ravel())).astype(np.int64), acc_bits)
    return dict(W1=A_q, B1=B1, W2=W2_q, B2=B2, MQ=MQ, S=S, acc_bits=acc_bits, K=len(ch), sh=sh, s2=s2.ravel())


def infer(P, X):
    """X: (n, K) integer codes. Returns (class, logits as integers (n, 3), hidden (n, 32))."""
    ab = P["acc_bits"]
    n = X.shape[0]
    acc = np.tile(P["B1"], (n, 1))
    for i in range(P["K"]):
        acc = sat(acc + X[:, [i]] * P["W1"][i][None, :], ab)
    h = np.clip((np.maximum(acc, 0) * P["MQ"][None, :] + (1 << (P["S"] - 1))) >> P["S"], 0, 255)
    out = np.tile(P["B2"], (n, 1))
    for j in range(H):
        out = sat(out + h[:, [j]] * P["W2"][j][None, :], ab)
    return out.argmax(1), out, h
