# Size under H0 for: HAC Diebold–Mariano, circular block bootstrap (E2's current method), FMP subsampling.
# DGP: SV with Kesten volatility (beta=0.5, kappa_h ∈ {3, 3.5} for returns => d has index kappa/2),
# Z either Gaussian (=> d symmetric) or with a skewed common factor (=> d asymmetric). Two fixed portfolios
# with equal variance under R => E d = 0 exactly.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json, sys
from scipy.optimize import brentq
from scipy import integrate
from tests import dm_hac, cbb_pvalue, subsample_sn
def gamma_for(beta, a):
    f = lambda g: integrate.quad(lambda x: (beta + g * x * x) ** a * np.exp(-x * x / 2) / np.sqrt(2 * np.pi), -np.inf, np.inf)[0] - 1
    return brentq(f, 1e-4, 2)
p = 6; rs = np.random.default_rng(5)
lam = rs.uniform(0.5, 1.5, p); psi = rs.uniform(0.5, 1.5, p)
R = np.outer(lam, lam) + np.diag(psi)
wa = np.ones(p) / p
wb = rs.uniform(-0.2, 0.6, p); wb /= wb.sum(); wb *= np.sqrt(wa @ R @ wa / (wb @ R @ wb))  # equal variance (not budget-normalised; irrelevant for H0)
def gen(n, beta, g, skew, rng, omega=0.05):
    h = np.empty(n); x = omega / (1 - beta - g)
    for _ in range(2000): x = omega + (beta + g * rng.standard_normal() ** 2) * x
    eta = rng.standard_normal(n) ** 2
    for t in range(n): x = omega + (beta + g * eta[t]) * x; h[t] = x
    if skew:   # common factor = standardized (chi2_3 - 3)/sqrt(6): skewed, light-tailed
        f = (rng.chisquare(3, n) - 3) / np.sqrt(6)
    else:
        f = rng.standard_normal(n)
    Z = f[:, None] * lam[None, :] + rng.standard_normal((n, p)) * np.sqrt(psi)[None, :]
    X = np.sqrt(h)[:, None] * Z
    return (X @ wa) ** 2 - (X @ wb) ** 2
M = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(2026); out = {}
for kappa in [3.0, 3.5]:
    g = gamma_for(0.5, kappa / 2)
    for skew in [False, True]:
        for n in [2500, 13000]:
            rej = dict(DM_HAC=0, CBB=0, SUB=0, SUBc=0)
            for _ in range(M):
                d = gen(n, 0.5, g, skew, rng)
                rej['DM_HAC'] += dm_hac(d) < 0.05
                rej['CBB'] += cbb_pvalue(d, rng) < 0.05
                rej['SUB'] += subsample_sn(d)[3]
                rej['SUBc'] += subsample_sn(d, centred=True)[3]
            key = f"kappa={kappa} {'skew' if skew else 'sym'} n={n}"
            out[key] = {k: v / M for k, v in rej.items()}
            print(key, out[key], flush=True)
json.dump(out, open(outpath('size_study.json'), 'w'), indent=1)
