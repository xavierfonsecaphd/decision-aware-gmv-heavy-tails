# Item 4: genuine GARCH(1,1) common volatility (shock feeds back): X_t = sqrt(h_t) Z_t, Z ~ N(0,R),
#   h_t = ω + (β + γ ε_{t-1}²) h_{t-1},  ε_{t-1} = standardized market return (𝟙'Z_{t-1})/sqrt(𝟙'R𝟙).
# Same A-law as the SV design, so the same tail index κ = 2a for h. Checks:
#  (a) mean rate: n^{a-1} E RL stabilises?  (b) E RL ≈ (p-1) E[1/n_eff]?  (c) FMP test size for fixed equal-variance portfolios.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json, sys
from scipy.optimize import brentq
from scipy import integrate
from tests import subsample_sn, cbb_pvalue
def gamma_for(beta, a):
    f = lambda g: integrate.quad(lambda x: (beta + g * x * x) ** a * np.exp(-x * x / 2) / np.sqrt(2 * np.pi), -np.inf, np.inf)[0] - 1
    return brentq(f, 1e-4, 2)
rng = np.random.default_rng(31); p = 6; om = 0.05
r = np.random.default_rng(7); b = r.uniform(0.5, 1.5, p); d = r.uniform(0.5, 2.0, p); R = np.outer(b, b) + np.diag(d)
L = np.linalg.cholesky(R); one = np.ones(p); sm = np.sqrt(one @ R @ one)
w = np.linalg.solve(R, one); w /= w.sum(); V = w @ R @ w          # RL is scale-invariant, so Σ ∝ R suffices
def path(n, beta, g, burn=3000):
    Z = rng.standard_normal((n + burn, p)) @ L.T; eps2 = (Z @ one / sm) ** 2
    h = np.empty(n + burn); x = om / (1 - beta - g)
    for t in range(n + burn):
        h[t] = x; x = om + (beta + g * eps2[t]) * x                # h_t uses ε_{t-1}: feedback
    return h[burn:], Z[burn:]
def RL(S):
    wh = np.linalg.solve(S, one); wh /= wh.sum(); return (wh @ R @ wh - V) / V
out = {}
for beta in [0.5, 0.8]:
    a = 1.5; g = gamma_for(beta, a); out[beta] = {}
    for n, reps in [(500, 3000), (2000, 2000), (8000, 1000), (32000, 400)]:
        rl = []; sv = []
        for _ in range(reps):
            h, Z = path(n, beta, g); X = np.sqrt(h)[:, None] * Z
            rl.append(RL(np.cov(X.T))); v = h / h.sum(); sv.append((v * v).sum())
        rl = np.array(rl); sv = np.array(sv)
        out[beta][n] = dict(scaled_mean=float(n ** (a - 1) * rl.mean()), se=float(n ** (a - 1) * rl.std() / np.sqrt(reps)),
                            ratio_neff=float(rl.mean() / ((p - 1) * sv.mean())))
        print('beta', beta, 'n', n, {k: round(v, 3) for k, v in out[beta][n].items()}, flush=True)
# (c) size of the FMP test under GARCH feedback (fixed equal-variance portfolios, E d = 0)
wa = np.ones(p) / p; wb = r.uniform(-0.2, 0.6, p); wb /= wb.sum(); wb *= np.sqrt(wa @ R @ wa / (wb @ R @ wb))
for beta in [0.5, 0.8]:
    g = gamma_for(beta, 1.5); rej = dict(SUB=0, CBB=0); M = 500
    for _ in range(M):
        h, Z = path(13000, beta, g); X = np.sqrt(h)[:, None] * Z; dd = (X @ wa) ** 2 - (X @ wb) ** 2
        rej['SUB'] += subsample_sn(dd)[3]; rej['CBB'] += cbb_pvalue(dd, rng) < 0.05
    out[f'size_beta{beta}'] = {k: v / M for k, v in rej.items()}; print('size beta', beta, out[f'size_beta{beta}'], flush=True)
json.dump({str(k): v for k, v in out.items()}, open(outpath('garch_check.json'), 'w'), indent=1, default=str)
