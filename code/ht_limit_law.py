"""Heavy-tail limit law of GMV relative loss (fixed p, i.i.d. scale mixture).

Model:  X = sigma * Y,  sigma^2 = 1/W,  W ~ chi2_nu / nu,  Y = g(Z), Z ~ N(0,R)  (nu = kappa)
        symmetric case: Y = Z ;  skew case: Y_i = d|Z_i| + sqrt(1-d^2) Z_i
Tail:   P(sigma^2 > x) ~ c x^{-a},  a = nu/2,  c = (nu/2)^{nu/2} / Gamma(nu/2 + 1)

Claim (Theorem H):  r_n = n^{(kappa-2)/kappa}
   r_n (S_hat - S)  ->d  c^{1/a} S0,   S0 = sum_i [G_i^{-1/a} Y_i Y_i^T - E(G_i^{-1/a}) C],  C = E[YY^T]
   r_n^2 R_n        ->d  c^{2/a} (S0 w)^T M (S0 w),  M = S^{-1} - w w^T / V
Usage: python -I ht_limit_law.py <kappa> <case:sym|skew> <reps> <seed>
"""
from paths import DATA, RESULTS, out as outpath  # repository paths
import sys
import json
import numpy as np
from scipy.special import gammaln, gamma as G

kappa = float(sys.argv[1]); case = sys.argv[2]; reps = int(sys.argv[3]); seed = int(sys.argv[4])
p = 6
nu = kappa
a = nu / 2
c = (nu / 2) ** (nu / 2) / G(nu / 2 + 1)
alpha_skew = 5.0
dsk = alpha_skew / np.sqrt(1 + alpha_skew**2)
rng = np.random.default_rng(seed)

# correlation with cond = 5
Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((p, p)))
ev = np.linspace(1, 5, p); ev = ev / ev.mean()
Rm = Q @ np.diag(ev) @ Q.T
dg = np.sqrt(np.diag(Rm)); Rm = Rm / np.outer(dg, dg)
L = np.linalg.cholesky(Rm)


def Yfun(Z):
    return Z if case == "sym" else dsk * np.abs(Z) + np.sqrt(1 - dsk**2) * Z


# population moments: C = E[YY^T], mY = E[Y]; m2 = E sigma^2, m1 = E sigma
Zbig = rng.standard_normal((2_000_000, p)) @ L.T  # only for C, mY in the skew case
if case == "sym":
    C = Rm.copy(); mY = np.zeros(p)
else:  # closed form (eq. 8-10 of the submitted paper) for E[YY^T]
    g = lambda r: (2 / np.pi) * (np.sqrt(1 - r**2) + r * np.arcsin(np.clip(r, -1, 1)))
    C = dsk**2 * g(Rm) + (1 - dsk**2) * Rm
    np.fill_diagonal(C, 1.0)
    mY = np.full(p, dsk * np.sqrt(2 / np.pi))
m2 = nu / (nu - 2)
m1 = np.sqrt(nu / 2) * np.exp(gammaln((nu - 1) / 2) - gammaln(nu / 2))
mu = m1 * mY
Sig = m2 * C - np.outer(mu, mu)
one = np.ones(p)
w = np.linalg.solve(Sig, one); w /= w.sum()
V = w @ Sig @ w
M = np.linalg.inv(Sig) - np.outer(w, w) / V


def regret(Sh):
    wh = np.linalg.solve(Sh, one); wh /= wh.sum()
    return wh @ Sig @ wh - V


def sample_relloss(n):
    out = np.empty(reps)
    for r in range(reps):
        S_ = np.zeros((p, p)); s_ = np.zeros(p); left = n
        while left > 0:
            m = min(left, 200_000)
            Wc = rng.chisquare(nu, m) / nu
            X = Yfun(rng.standard_normal((m, p)) @ L.T) / np.sqrt(Wc)[:, None]
            S_ += X.T @ X; s_ += X.sum(0); left -= m
        xb = s_ / n
        if case.endswith("or"):   # oracle centring at the true mean (diagnostic only)
            Sh = S_ / n - np.outer(xb, mu) - np.outer(mu, xb) + np.outer(mu, mu)
        else:
            Sh = S_ / n - np.outer(xb, xb)
        out[r] = regret(Sh) / V
    return out


def lepage_limit(draws, m=3000):
    """c^{2/a} (S0 w)^T M (S0 w) / V  via truncated LePage + Gaussian tail correction."""
    i = np.arange(1, m + 1)
    EG = np.exp(gammaln(i - 1 / a) - gammaln(i))           # E Gamma_i^{-1/a}
    # tail variance factor sum_{i>m} (E G_i^{-1/a})^2 ~ sum i^{-2/a}
    tailf = (m + 0.5) ** (1 - 2 / a) / (2 / a - 1)
    # covariance of vec(Y Y^T w) needed for Gaussian tail: estimate by MC
    Ys = Yfun(rng.standard_normal((400_000, p)) @ L.T)
    U = Ys * (Ys @ w)[:, None]                             # Y (Y^T w)
    CovU = np.cov(U.T)
    Lu = np.linalg.cholesky(CovU + 1e-14 * np.eye(p))
    Cw = C @ w
    out = np.empty(draws)
    for k in range(draws):
        Gm = np.cumsum(rng.exponential(size=m))
        Yi = Yfun(rng.standard_normal((m, p)) @ L.T)
        v = ((Gm ** (-1 / a))[:, None] * Yi * (Yi @ w)[:, None]).sum(0) - EG.sum() * Cw
        v += np.sqrt(tailf) * (Lu @ rng.standard_normal(p))    # Gaussian remainder
        v *= c ** (1 / a)
        out[k] = v @ M @ v / V
    return out


res = {"kappa": kappa, "case": case, "p": p, "reps": reps, "c": c, "a": a}
lim = lepage_limit(20000)
qs = [0.1, 0.25, 0.5, 0.75, 0.9]
res["limit_q"] = list(np.quantile(lim, qs))
rate = min((kappa - 2) / kappa, 0.5)
res["n"] = []; res["scaled_q"] = []; res["ks"] = []; res["mean_relloss"] = []; res["median_relloss"] = []
from scipy.stats import ks_2samp
for n in [1_000, 4_000, 16_000, 64_000]:
    rl = sample_relloss(n)
    sc = rl * n ** (2 * rate)
    res["n"].append(n)
    res["scaled_q"].append(list(np.quantile(sc, qs)))
    res["ks"].append(float(ks_2samp(sc, lim).statistic))
    res["mean_relloss"].append(float(rl.mean()))
    res["median_relloss"].append(float(np.median(rl)))
    print(f"kappa={kappa} {case} n={n:6d}  scaled quantiles {np.round(np.quantile(sc, qs), 4)}  "
          f"KS vs limit {res['ks'][-1]:.3f}  mean RL {rl.mean():.3e}  median RL {np.median(rl):.3e}", flush=True)
print(f"kappa={kappa} {case} LIMIT          quantiles {np.round(res['limit_q'], 4)}")
json.dump(res, open(outpath(f"ht_{case}_k{kappa}.json"), 'w'), indent=1)
