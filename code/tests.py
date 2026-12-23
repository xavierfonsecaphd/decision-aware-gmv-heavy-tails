# Tests for H0: E d_t = 0, d_t = loss differential (here: squared portfolio returns, a minus b).
import numpy as np
from scipy.stats import norm
def dm_hac(d):
    n = len(d); m = d.mean(); x = d - m; L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    s = x @ x / n
    for k in range(1, L + 1):
        s += 2 * (1 - k / (L + 1)) * (x[k:] @ x[:-k]) / n
    t = m / np.sqrt(max(s, 1e-300) / n); return 2 * norm.sf(abs(t))
def cbb_pvalue(d, rng, block=21, B=999):
    # percentile CI of the mean via circular block bootstrap (what E2 used); returns 1 if 0 inside 95% CI else 0.04
    n = len(d); dd = np.concatenate([d, d[:block]]); cs = np.concatenate([[0], np.cumsum(dd)])
    bs = cs[block:block + n] - cs[:n]                      # block sums for every circular start
    k = int(np.ceil(n / block)); st = rng.integers(0, n, (B, k))
    means = bs[st].sum(1) / (k * block)
    lo, hi = np.percentile(means, [2.5, 97.5]); return 0.04 if (lo > 0 or hi < 0) else 1.0
def subsample_sn(d, b=None, eta=0.05, centred=False):
    # Frederiksen–Matsui–Pedersen (arXiv 2605.16866v3) Algorithm 3.1: T_n = Σd/sqrt(Σd²), overlapping blocks,
    # equal-tailed subsampling quantiles; b = floor(1.5 sqrt(n)) (their eq. 3.5).
    # centred=True: McElroy–Politis-type centring of the subsample sums at the full-sample mean.
    n = len(d); b = b or int(np.floor(1.5 * np.sqrt(n)))
    c1 = np.concatenate([[0], np.cumsum(d)]); c2 = np.concatenate([[0], np.cumsum(d * d)])
    S = c1[b:] - c1[:-b]; Q = c2[b:] - c2[:-b]
    if centred:
        m = d.mean(); S = S - b * m; Q = Q - 2 * m * (c1[b:] - c1[:-b]) + b * m * m
        Tn = n * m / np.sqrt(((d - m) ** 2).sum())
    else:
        Tn = d.sum() / np.sqrt((d * d).sum())
    Tb = S / np.sqrt(Q)
    lo, hi = np.quantile(Tb, [eta / 2, 1 - eta / 2])
    return Tn, lo, hi, bool(Tn < lo or Tn > hi)
