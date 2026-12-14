#!/usr/bin/env python3
"""
Unit tests that enumerate every selection (plan, week 3).

For random small instances (5 channels x 2 bit-widths = 10 variables, 1,024 assignments):
  1. x^T Q x + c equals the objective J(x) written term by term from the plan
  2. the Ising energy equals J(x) for every assignment
  3. the weighted MAX-2-SAT violated weight + constant equals J(x) for every assignment
  4. SA, tabu and the DMM (clauses without the cardinality term, top-K readout)
     find the exact optimum (8 channels = 16 variables, 65,536 assignments)

Run:  python 03_selection_qubo/test_qubo.py      (prints PASS/FAIL, exits 1 on any failure)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qubo import (build_qubo, energy, ising_energy, objective_direct, sat_violated_weight,  # noqa: E402
                  to_ising, to_max2sat)
from solvers import repair, solve_dmm, solve_exact, solve_sa, solve_tabu  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAIL.append(name)


def instance(N, K, seed, tau=0.2):
    rng = np.random.default_rng(seed)
    R = rng.random((N, 2))
    A = rng.normal(size=(N, N))
    D = np.abs(np.corrcoef(A))
    np.fill_diagonal(D, 0)
    D[D < tau] = 0
    C = np.tile([0.4 + 0.2 * rng.random(), 1.0], (N, 1))
    lam = dict(l1=1.0, l2=rng.uniform(0.5, 2), l3=rng.uniform(0, 0.3), l4=rng.uniform(1, 3), P=rng.uniform(2, 6))
    Q, c = build_qubo(R, D, C, K, **lam)
    return R, D, C, K, lam, Q, c


def all_states(n):
    ids = np.arange(1 << n)
    return ((ids[:, None] >> np.arange(n)) & 1).astype(np.int8)


def main():
    for seed in range(5):
        N, K = 5, 2 + seed % 3
        R, D, C, K, lam, Q, c = instance(N, K, seed)
        X = all_states(2 * N)
        eq = energy(Q, c, X)
        direct = np.array([objective_direct(R, D, C, K, x, **lam) for x in X])
        check(f"QUBO matrix = plan objective (seed {seed}, 1024 states)", np.allclose(eq, direct, atol=1e-9),
              f"max dev {np.abs(eq - direct).max():.1e}")
        J, h, c2 = to_ising(Q, c)
        ei = np.array([ising_energy(J, h, c2, 2 * x - 1) for x in X])
        check(f"Ising energy = QUBO energy (seed {seed})", np.allclose(ei, eq, atol=1e-9),
              f"max dev {np.abs(ei - eq).max():.1e}")
        var, q, w, const = to_max2sat(J, h, c2)
        es = np.array([sat_violated_weight(var, q, w, x) for x in X]) + const
        check(f"MAX-2-SAT violated weight + const = QUBO energy (seed {seed})", np.allclose(es, eq, atol=1e-9),
              f"max dev {np.abs(es - eq).max():.1e}, {len(w)} clauses")

    for seed in range(3):
        R, D, C, K, lam, Q, c = instance(8, 3, 100 + seed)
        xe = solve_exact(Q, c)
        ee = energy(Q, c, xe)
        for name, fn in [("SA", lambda: solve_sa(Q, c, seed=seed)),
                         ("tabu", lambda: solve_tabu(Q, c, seed=seed)),
                         ("DMM (k-hot readout)", lambda: solve_dmm(
                             Q, c, seed=seed, params=dict(steps=3000, restarts=3), K=K,
                             sat=to_max2sat(*to_ising(build_qubo(R, D, C, K, **dict(lam, l4=0.0))[0], 0.0))))]:
            x = repair(Q, c, fn())
            e = energy(Q, c, x)
            check(f"{name} reaches the exact optimum (seed {seed}, 65,536 states)", e <= ee + 1e-9 * max(1, abs(ee)),
                  f"exact {ee:.5f}, {name} {e:.5f}")

    print(f"\n{'ALL TESTS PASSED' if not FAIL else f'{len(FAIL)} TEST(S) FAILED'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
