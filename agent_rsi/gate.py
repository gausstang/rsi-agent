"""Acceptance gate (MOP section 6): paired one-sided sign-flip test per candidate against the parent on the same
dev draw, Benjamini-Hochberg across the round's candidates, keep the passing candidate with the largest gain.
For 0/1 outcomes the sign-flip permutation distribution is exactly the binomial sign test, so it is computed exactly."""
from math import comb, sqrt


def sign_flip_p(parent, cand):
    """parent, cand: aligned lists of 0/1. One-sided H1: candidate better. Returns (p, n_pos, n_neg, mean_gain, ci)."""
    d = [c - p for p, c in zip(parent, cand)]
    n_pos, n_neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = n_pos + n_neg
    p = 1.0 if n == 0 else sum(comb(n, j) for j in range(n_pos, n + 1)) / 2 ** n
    m = len(d); mean = sum(d) / m if m else 0.0
    sd = sqrt(sum((x - mean) ** 2 for x in d) / (m - 1)) if m > 1 else 0.0
    half = 1.96 * sd / sqrt(m) if m else 0.0
    return p, n_pos, n_neg, mean, (mean - half, mean + half)


def bh(pvals, q=0.10):
    """Benjamini-Hochberg: returns a list of booleans (rejected = passes the gate)."""
    k = len(pvals)
    order = sorted(range(k), key=lambda i: pvals[i])
    cut = 0
    for rank, i in enumerate(order, 1):
        if pvals[i] <= rank / k * q:
            cut = rank
    passed = [False] * k
    for rank, i in enumerate(order, 1):
        if rank <= cut:
            passed[i] = True
    return passed


def choose(gains, passed, pvals=None):
    """Within-round tie-break rule (proposal 4.7): among passing candidates keep ONE, the largest dev mean gain;
    ties -> the smallest p-value; still tied -> the lowest index. Returns the index or None."""
    best = None
    for i, (g, ok) in enumerate(zip(gains, passed)):
        if not ok:
            continue
        if best is None or g > gains[best]:
            best = i
        elif g == gains[best] and pvals is not None and pvals[i] < pvals[best]:
            best = i
    return best
