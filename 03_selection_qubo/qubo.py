"""
QUBO for hardware-aware, mixed-precision channel selection (plan, section "Proposed equations").

Variables x[u], u = 2*i + k, for channel i and bit-width B[k] (B = (4, 8)): 2N variables.

  J(x) = -l1 sum R[i,b] x[i,b]
         + l2/(K-1) sum_{i<j} sum_{b,b'} D[i,j] x[i,b] x[j,b']
         + l3 sum C[i,b] x[i,b]
         + l4 (sum x - K)^2
         + P sum_i x[i,4] x[i,8]

Stored as an upper-triangular matrix Q (diagonal = linear terms) plus a constant c, so
J(x) = x^T Q x + c for binary x (with Q upper triangular).
"""
import numpy as np

BITS = (4, 8)

# Last convolutional stage of each backbone (the layer whose output channels are the features).
#   c_in: input channels, k: kernel size, hw: output spatial size at 224x224 input.
LAST_STAGE = {
    "resnet18": dict(c_in=512, k=3, hw=7 * 7),            # layer4[1].conv2, 512 -> 512
    "mobilenet_v3_small": dict(c_in=96, k=1, hw=7 * 7),   # features[12], 1x1 conv 96 -> 576
}


# ----------------------------------------------------------------------------- quantisation
def quant_ranges(f, lo_pct=0.1, hi_pct=99.9):
    """Per-channel [lo, hi] from TRAINING features only."""
    lo = np.percentile(f, lo_pct, axis=0)
    hi = np.percentile(f, hi_pct, axis=0)
    hi = np.where(hi <= lo, lo + 1e-6, hi)
    return lo, hi


def quantise_codes(f, lo, hi, bits):
    """Uniform per-channel quantisation to integer codes 0 .. 2^bits - 1."""
    L = 2 ** bits - 1
    return np.clip(np.rint((f - lo) / (hi - lo) * L), 0, L).astype(np.int32)


def dequantise(codes, lo, hi, bits):
    return lo + codes.astype(np.float64) / (2 ** bits - 1) * (hi - lo)


# ----------------------------------------------------------------------------- relevance
def mutual_info_mm(codes, y):
    """Mutual information (bits) between a discrete feature and the class, with the
    Miller-Madow bias correction. Without it, 8-bit codes (256 bins) look more informative
    than 4-bit codes purely because of plug-in bias on ~2,000 samples."""
    n = len(y)
    _, ci = np.unique(codes, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    joint = np.zeros((ci.max() + 1, yi.max() + 1))
    np.add.at(joint, (ci, yi), 1)

    def H(counts):
        p = counts[counts > 0] / n
        return -(p * np.log2(p)).sum() + (np.count_nonzero(counts) - 1) / (2 * n * np.log(2))

    return max(0.0, H(joint.sum(1)) + H(joint.sum(0)) - H(joint.ravel()))


def relevance(f, y, lo, hi):
    """R[i, k] = I(Q_b(f_i); y) / max over all (j, b')."""
    N = f.shape[1]
    R = np.zeros((N, len(BITS)))
    for k, b in enumerate(BITS):
        codes = quantise_codes(f, lo, hi, b)
        for i in range(N):
            R[i, k] = mutual_info_mm(codes[:, i], y)
    m = R.max()
    return R / m if m > 0 else R


def redundancy(f, tau):
    D = np.abs(np.corrcoef(f, rowvar=False))
    D = np.nan_to_num(D)
    np.fill_diagonal(D, 0.0)
    D[D < tau] = 0.0
    return D


def cost(arch, N, alpha_mac=1.0, alpha_mem=1.0, b_a=8, h1=32):
    """C[i, b] = a_mac * c_in*k^2*HW*b*b_a / MAC_ref + a_mem * (c_in*k^2 + h1)*b / Bits_ref.

    The plan writes c_in*HW*b*b_a; k^2 is added here because the last stage of ResNet-18
    is a 3x3 convolution. MAC_ref and Bits_ref are the values of one channel at 8 bits, so
    C = a_mac + a_mem for an 8-bit channel and half that for a 4-bit one. All channels of one
    layer have the same cost; the cost differs by bit-width. Replace alpha_mac and alpha_mem
    with the values fitted from Vivado (plan, week 3) via --alpha-mac / --alpha-mem.
    """
    s = LAST_STAGE[arch]
    mac = np.array([s["c_in"] * s["k"] ** 2 * s["hw"] * b * b_a for b in BITS], float)
    mem = np.array([(s["c_in"] * s["k"] ** 2 + h1) * b for b in BITS], float)
    C = alpha_mac * mac / mac[-1] + alpha_mem * mem / mem[-1]
    return np.tile(C, (N, 1))


# ----------------------------------------------------------------------------- QUBO
def build_qubo(R, D, C, K, l1=1.0, l2=1.0, l3=0.1, l4=2.0, P=5.0):
    """Return (Q upper-triangular (2N x 2N), c). Variable u = 2*i + k."""
    N, nb = R.shape
    n = N * nb
    ch = np.repeat(np.arange(N), nb)
    Q = np.zeros((n, n))
    lin = (-l1 * R + l3 * C).ravel() + l4 * (1 - 2 * K)
    Dv = D[np.ix_(ch, ch)]                        # D between the channels of u and v
    same = ch[:, None] == ch[None, :]
    pair = (l2 / max(K - 1, 1)) * Dv + 2 * l4 + P * same
    Q[np.triu_indices(n, 1)] = pair[np.triu_indices(n, 1)]
    Q[np.diag_indices(n)] = lin
    return Q, float(l4 * K * K)


def energy(Q, c, x):
    """J(x) for one assignment (1-D) or many (2-D, one per row)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return float(x @ Q @ x + c)
    return np.einsum("ri,ij,rj->r", x, Q, x) + c


def objective_direct(R, D, C, K, x, l1=1.0, l2=1.0, l3=0.1, l4=2.0, P=5.0):
    """J(x) written term by term from the plan, used to test build_qubo."""
    N, nb = R.shape
    X = np.asarray(x, float).reshape(N, nb)
    t1 = -l1 * (R * X).sum()
    s = X.sum(1)
    t2 = l2 / max(K - 1, 1) * sum(D[i, j] * s[i] * s[j] for i in range(N) for j in range(i + 1, N))
    t3 = l3 * (C * X).sum()
    t4 = l4 * (X.sum() - K) ** 2
    t5 = P * (X[:, 0] * X[:, 1]).sum() if nb == 2 else 0.0
    return t1 + t2 + t3 + t4 + t5


# ----------------------------------------------------------------------------- Ising
def to_ising(Q, c):
    """x = (1 + s)/2. Returns J (upper triangular, zero diagonal), h, c' with
    E(s) = c' + h.s + sum_{u<v} J_uv s_u s_v."""
    q = np.diag(Q).copy()
    U = np.triu(Q, 1)
    J = U / 4
    h = q / 2 + (U.sum(1) + U.sum(0)) / 4
    c2 = c + q.sum() / 2 + U.sum() / 4
    return J, h, c2


def ising_energy(J, h, c2, s):
    s = np.asarray(s, float)
    return float(c2 + h @ s + s @ J @ s)


# ----------------------------------------------------------------------------- weighted MAX-2-SAT
def to_max2sat(J, h, c2, eps=0.0):
    """Clauses as arrays: var (M x 2), sign q (M x 2, +1 literal x, -1 literal not-x, 0 unused),
    weight w (M,). Encoding (plan table): for J_uv > 0, (x_u or x_v) and (not x_u or not x_v),
    each weight 2 J_uv; for J_uv < 0, (x_u or not x_v) and (not x_u or x_v), each 2|J_uv|;
    for h_u > 0, (not x_u) with weight 2 h_u; for h_u < 0, (x_u) with weight 2|h_u|.
    Then E(s) = sum_m w_m [clause m violated] + const; const is returned.
    Couplings with |J| <= eps are dropped (sparsification)."""
    iu, ju = np.nonzero(np.abs(np.triu(J, 1)) > eps)
    Jv = J[iu, ju]
    pos = Jv > 0
    var2 = np.concatenate([np.stack([iu, ju], 1)] * 2)
    q2 = np.concatenate([np.where(pos[:, None], [[1, 1]], [[1, -1]]),
                         np.where(pos[:, None], [[-1, -1]], [[-1, 1]])])
    w2 = np.concatenate([2 * np.abs(Jv)] * 2)
    u1 = np.nonzero(np.abs(h) > 0)[0]
    var1 = np.stack([u1, u1], 1)
    q1 = np.stack([np.where(h[u1] > 0, -1, 1), np.zeros(len(u1), int)], 1)
    w1 = 2 * np.abs(h[u1])
    var = np.concatenate([var2, var1]).astype(np.int64)
    q = np.concatenate([q2, q1]).astype(np.int8)
    w = np.concatenate([w2, w1])
    # Each J term: violated weight is 2|J| when the Ising term is +|J|, 0 when -|J| -> const -|J|.
    # Each h term: violated weight 2|h| when term is +|h|, 0 when -|h| -> const -|h|.
    const = c2 - np.abs(Jv).sum() - np.abs(h[u1]).sum()
    return var, q, w, float(const)


def sat_violated_weight(var, q, w, x):
    """Total weight of clauses violated by binary assignment x."""
    x = np.asarray(x).astype(bool)
    lit = np.where(q > 0, x[var], ~x[var])
    lit[q == 0] = False
    return float(w[~lit.any(1)].sum())
