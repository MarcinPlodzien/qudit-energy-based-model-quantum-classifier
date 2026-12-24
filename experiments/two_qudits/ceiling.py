"""Ceiling for additive scores on the task "same or different" when the digit classes a, b are known exactly.
Rule: predict "same" iff g(a) + h(b) > 0 (the paper writes the same rule with the opposite sign of g and h). Balanced accuracy with n digit classes, same pairs uniform over the n
diagonal cells and different pairs uniform over the n(n-1) off-diagonal cells:
    acc = 1/2 [ (1/n) #{a: g_a + h_a > 0} + (1/(n(n-1))) #{a != b: g_a + h_b <= 0} ].
(1) exhaustive search over all g, h on an integer grid for n = 2, 3 (the sign pattern of g_a + h_b depends only on
    the order of the 2n numbers g_a and -h_b, so the grid g in {0..2n}, h in {-2n..0} - 1/2 realises every pattern);
(2) exact maximisation by mixed-integer linear programming (HiGHS through scipy.optimize.milp) for n = 2..10;
(3) the closed form max_s 1/2 [ s/n + 1 - s(s-1)/(2n(n-1)) ].
This is the bound of 3/4 for separate qudits (paper, Sec. V C and Appendix C 2). Prints only; the output of the run
of the paper is stored/ceiling.log (the times in it depend on the machine).

usage: python experiments/two_qudits/ceiling.py"""
import os, itertools, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

def say(s):
    print(s, flush=True)

def acc(Z, n):
    """Z[a, b] = True where the rule says "same"."""
    diag = np.trace(Z); off = Z.sum() - diag
    return 0.5 * (diag / n + (n * (n - 1) - off) / (n * (n - 1)))

def closed(n):
    return max(0.5 * (s / n + 1 - s * (s - 1) / (2 * n * (n - 1))) for s in range(n + 1))

def brute(n):
    best = 0; vals = np.arange(2 * n + 1)
    for g in itertools.product(vals, repeat=n):
        g = np.array(g)
        for h in itertools.product(vals, repeat=n):
            Z = g[:, None] - np.array(h)[None, :] + 0.5 > 0
            best = max(best, acc(Z, n))
    return best

def exact(n):
    """max over g, h, z of  (n-1) sum_a z_aa + sum_{a != b} (1 - z_ab)   [= 2 n (n-1) acc],
    z_ab = 1 => g_a + h_b >= 1/2,  z_ab = 0 => g_a + h_b <= -1/2,  |g|, |h| <= R = 2n + 1."""
    R = 2 * n + 1; M = 2 * R + 1; nv = 2 * n + n * n
    c = np.zeros(nv); rows = []; lo = []; hi = []
    for a in range(n):
        for b in range(n):
            iz = 2 * n + a * n + b
            c[iz] = -(n - 1) if a == b else 1.0            # milp minimises
            r = np.zeros(nv); r[a] = 1; r[n + b] = 1; r[iz] = -M; rows.append(r); lo.append(-np.inf); hi.append(-0.5)   # g+h <= -1/2 + M z
            r = np.zeros(nv); r[a] = 1; r[n + b] = 1; r[iz] = -M; rows.append(r); lo.append(0.5 - M); hi.append(np.inf)  # g+h >= 1/2 - M (1-z)
    integrality = np.r_[np.zeros(2 * n), np.ones(n * n)]
    bounds = Bounds(np.r_[-R * np.ones(2 * n), np.zeros(n * n)], np.r_[R * np.ones(2 * n), np.ones(n * n)])
    t = time.time()
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integrality, bounds=bounds,
               options={"time_limit": 600, "mip_rel_gap": 0.0})
    Z = res.x[2 * n:].reshape(n, n) > 0.5
    g, h = res.x[:n], res.x[n:2 * n]
    assert np.array_equal(g[:, None] + h[None, :] > 0, Z)
    return acc(Z, n), Z, g, h, res.status, res.message, time.time() - t, res.mip_gap if hasattr(res, "mip_gap") else None

say("n  closed form  exhaustive(grid)  MILP optimum  MILP status")
for n in range(2, 11):
    b = brute(n) if n <= 3 else None
    a, Z, g, h, status, msg, dt, gap = exact(n)
    say(f"{n:2d}  {closed(n):.6f}   {('%.6f' % b) if b is not None else '   -    '}       {a:.6f}     status {status} ({msg}; gap {gap}; {dt:.1f} s)")
    if n == 10:
        say("n = 10: an optimal rule found by the MILP, pattern Z[a, b] = 1 where the rule says 'same' (rows a, columns b):")
        for row in Z.astype(int):
            say("   " + " ".join(map(str, row)))
        say("   g = " + np.array2string(g, precision=2) + "\n   h = " + np.array2string(h, precision=2))
        say(f"   accuracy on same pairs {np.trace(Z) / n:.4f}, on different pairs {1 - (Z.sum() - np.trace(Z)) / (n * (n - 1)):.4f}, balanced {a:.6f}")
n = 10; g = np.arange(n); h = -np.arange(n) + 0.5; Z = g[:, None] + h[None, :] > 0
say(f"explicit rule g(a) = a, h(b) = 1/2 - b ('same' iff a >= b), n = 10: same {np.trace(Z) / n:.4f}, different "
    f"{1 - (Z.sum() - np.trace(Z)) / (n * (n - 1)):.4f}, balanced {acc(Z, n):.6f}")
Z = np.zeros((n, n), bool); Z[0, 0] = True
say(f"rule 'same' only for the digit pair (0, 0): balanced {acc(Z, n):.6f}")
