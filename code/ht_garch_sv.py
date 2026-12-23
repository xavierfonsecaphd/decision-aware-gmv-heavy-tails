"""Rate check under volatility clustering (common GARCH-type volatility; stochastic recurrence).

X_t = sqrt(h_t) Z_t,  Z_t ~ N(0,R) iid,  h_t = omega + (beta + gam * eta_{t-1}^2) h_{t-1},  eta iid N(0,1)
Kesten: P(h > x) ~ x^{-a} with E[(beta + gam eta^2)^a] = 1. Choose a = kappa/2  =>  X has tail index kappa.
Prediction (transfer principle + Davis-Mikosch-type stable limit for the sample covariance):
  median R_n ~ n^{-2(kappa-2)/kappa}, mean R_n slower.
Usage: python -I ht_garch_sv.py <kappa> <reps> <seed>
"""
from paths import DATA, RESULTS, out as outpath  # repository paths
import sys, json
import numpy as np
from scipy.optimize import brentq

kappa = float(sys.argv[1]); reps = int(sys.argv[2]); seed = int(sys.argv[3])
a = kappa / 2; p = 6; beta = 0.80; omega = 0.05
rng = np.random.default_rng(seed)
gh = np.polynomial.hermite_e.hermegauss(200)
def Epow(gam):
    x, wt = gh
    return np.sum(wt * (beta + gam * x**2) ** a) / np.sqrt(2 * np.pi) - 1
gam = brentq(Epow, 1e-6, 1 - beta - 1e-9)
Eh = omega / (1 - beta - gam)

Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((p, p)))
ev = np.linspace(1, 5, p); ev /= ev.mean()
Rm = Q @ np.diag(ev) @ Q.T; dg = np.sqrt(np.diag(Rm)); Rm /= np.outer(dg, dg)
L = np.linalg.cholesky(Rm)
Sig = Eh * Rm; one = np.ones(p)
w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w


def path_h(n, burn=5000):
    eta2 = rng.standard_normal(n + burn) ** 2
    A = beta + gam * eta2
    h = np.empty(n + burn); h[0] = Eh
    for t in range(1, n + burn):          # recurrence (numba-free; n up to 6.4e4 ok)
        h[t] = omega + A[t - 1] * h[t - 1]
    return h[burn:]


res = {"kappa": kappa, "gamma": gam, "beta": beta, "n": [], "mean": [], "median": [], "opn_med": []}
for n in [1_000, 4_000, 16_000, 64_000]:
    rl = np.empty(reps); op = np.empty(reps)
    for r in range(reps):
        h = path_h(n)
        X = np.sqrt(h)[:, None] * (rng.standard_normal((n, p)) @ L.T)
        xb = X.mean(0); Sh = X.T @ X / n - np.outer(xb, xb)
        wh = np.linalg.solve(Sh, one); wh /= wh.sum()
        rl[r] = (wh @ Sig @ wh - V) / V
        op[r] = np.linalg.norm(Sh - Sig, 2)
    for k_, v_ in [("n", n), ("mean", rl.mean()), ("median", np.median(rl)), ("opn_med", np.median(op))]:
        res[k_].append(float(v_))
    print(f"GARCH kappa={kappa} gam={gam:.4f} n={n:6d} mean RL {rl.mean():.3e} median RL {np.median(rl):.3e} "
          f"median ||E|| {np.median(op):.3e}", flush=True)
ln = np.log(res["n"])
for k_ in ["mean", "median", "opn_med"]:
    print(f"  slope {k_:8s}: {np.polyfit(ln, np.log(res[k_]), 1)[0]:+.3f}")
print(f"  predicted: median {-2*(kappa-2)/kappa:+.3f}, opnorm {-(kappa-2)/kappa:+.3f}, mean (conj.) {-(kappa-2)/2:+.3f}")
json.dump(res, open(outpath(f"garch_k{kappa}.json"), 'w'), indent=1)
