# D — Ledoit–Wolf linear shrinkage at fixed p under infinite fourth moments.
# Claims checked: (i) LW intensity ~ n^{4/κ-2} (vs n^{-1} with finite 4th moments); OAS ~ n^{-1} always.
# (ii) LW has the same typical-RL limit law as the sample covariance (ratio of scaled medians -> 1).
# (iii) the MEAN relative loss: same rate n^{1-a}, possibly a smaller constant (big-jump shrinkage).
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, pandas as pd, json, sys, os, time, warnings
import lw
from sklearn.covariance import LedoitWolf, OAS
warnings.filterwarnings('ignore')
rng = np.random.default_rng(20261215)
p = 6
r = np.random.default_rng(7); beta = r.uniform(0.5, 1.5, p); idio = r.uniform(0.5, 2.0, p)
Sig = np.outer(beta, beta) + np.diag(idio); L = np.linalg.cholesky(Sig); one = np.ones(p)
w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
def draw(n, nu):
    Z = rng.standard_normal((n, p)) @ L.T
    if nu is None: return Z
    W = rng.chisquare(nu, n) / nu
    return Z / np.sqrt(W)[:, None] * np.sqrt((nu - 2) / nu)
def RL(Sh):
    wh = np.linalg.solve(Sh, one); wh /= wh.sum(); return (wh @ Sig @ wh - V) / V
def cell(n, nu, R):
    out = {k: [] for k in ['rho_LW', 'rho_OAS', 'disp_cc', 'disp_mk', 'RL_S', 'RL_LW', 'RL_OAS', 'RL_cc', 'RL_mk']}
    for _ in range(R):
        X = draw(n, nu); Xc = X - X.mean(0); S = Xc.T @ Xc / (n - 1)
        lwf = LedoitWolf().fit(X); oas = OAS().fit(X)
        Xd = pd.DataFrame(X); Scc = lw.covCor(Xd).to_numpy(); Smk = lw.covMarket(Xd).to_numpy()
        out['rho_LW'].append(lwf.shrinkage_); out['rho_OAS'].append(oas.shrinkage_)
        out['disp_cc'].append(np.linalg.norm(Scc - S) / np.linalg.norm(S))
        out['disp_mk'].append(np.linalg.norm(Smk - S) / np.linalg.norm(S))
        out['RL_S'].append(RL(S)); out['RL_LW'].append(RL(lwf.covariance_)); out['RL_OAS'].append(RL(oas.covariance_))
        out['RL_cc'].append(RL(Scc)); out['RL_mk'].append(RL(Smk))
    return {k: np.array(v) for k, v in out.items()}
ns = [250, 1000, 4000, 16000]; res = {}
for nu in [2.5, 3.0, 3.5, None]:
    key = 'gauss' if nu is None else f't{nu}'; res[key] = {}
    for n in ns:
        t0 = time.time(); R = 400 if n < 16000 else 200
        c = cell(n, nu, R)
        res[key][n] = {k: dict(median=float(np.median(v)), mean=float(v.mean()), se=float(v.std() / np.sqrt(len(v)))) for k, v in c.items()}
        print(key, n, {k: round(res[key][n][k]['median'], 5) for k in ['rho_LW', 'rho_OAS', 'disp_cc', 'disp_mk']},
              'RLmean S/LW/cc/mk', [round(res[key][n][k]['mean'], 5) for k in ['RL_S', 'RL_LW', 'RL_cc', 'RL_mk']], f'[{time.time()-t0:.0f}s]', flush=True)
json.dump(res, open(outpath('lw_intensity.json'), 'w'), indent=1)
# slopes of log-median intensity vs log n
for key, d in res.items():
    ln = np.log(ns)
    for k in ['rho_LW', 'rho_OAS', 'disp_cc', 'disp_mk']:
        print(key, k, 'slope', round(np.polyfit(ln, np.log([d[n][k]['median'] for n in ns]), 1)[0], 3))
