# Single-big-jump mean constant for the sample covariance (Thm E(c)) and for LW2004 (identity target).
# One shock X = sqrt(u)*y, y = c0*L*g, u has Levy measure c*a*u^{-a-1}du (sigma^2 = 1/W, W ~ chi2_nu/nu).
# Sample:  Sh = Sig + u y y'.   LW: rho = min(b2,d2)/d2, b2 = u^2||y||^4/p, d2 = ||Sh - m I||^2/p, m = tr(Sh)/p.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json
from scipy.special import gamma as G
p = 6; r = np.random.default_rng(7); beta = r.uniform(0.5, 1.5, p); idio = r.uniform(0.5, 2.0, p)
Sig = np.outer(beta, beta) + np.diag(idio); L = np.linalg.cholesky(Sig); one = np.ones(p)
w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
def RLb(Sh):
    wh = np.linalg.solve(Sh, np.broadcast_to(one, Sh.shape[:-1])[..., None])[..., 0]
    wh = wh / wh.sum(-1, keepdims=True)
    return (np.einsum('bi,ij,bj->b', wh, Sig, wh) - V) / V
rng = np.random.default_rng(1); M = 40000; res = {}
for nu in [2.5, 3.0, 3.5]:
    a = nu / 2; c = (nu / 2) ** (nu / 2) / G(nu / 2 + 1); c0 = np.sqrt((nu - 2) / nu)
    g = rng.standard_normal((M, p)); y = c0 * g @ L.T; yy = y[:, :, None] * y[:, None, :]
    logu = np.linspace(np.log(1e-4), np.log(1e5), 90); dl = logu[1] - logu[0]
    fS = []; fL = []; rhos = []
    for lu in logu:
        u = np.exp(lu); Sh = Sig + u * yy
        fS.append(RLb(Sh).mean())
        m = np.trace(Sh, axis1=1, axis2=2) / p
        D = Sh - m[:, None, None] * np.eye(p); d2 = (D ** 2).sum((1, 2)) / p
        b2 = u ** 2 * (y ** 2).sum(1) ** 2 / p; rho = np.minimum(b2, d2) / d2
        ShL = rho[:, None, None] * m[:, None, None] * np.eye(p) + (1 - rho)[:, None, None] * Sh
        fL.append(RLb(ShL).mean()); rhos.append(np.median(rho))
    fS, fL = np.array(fS), np.array(fL); wts = c * a * np.exp(-a * logu) * dl   # u^{-a-1}du = u^{-a} dlog u
    # small-u tails: f ~ C u^2 -> integral from 0 to umin ≈ C*c*a*umin^{2-a}/(2-a); include with C = f[0]/umin^2
    umin = np.exp(logu[0])
    KS = (fS * wts).sum() + fS[0] / umin ** 2 * c * a * umin ** (2 - a) / (2 - a)
    KL = (fL * wts).sum() + fL[0] / umin ** 2 * c * a * umin ** (2 - a) / (2 - a)
    res[nu] = dict(K_sample=KS, K_LW=KL, ratio=KL / KS)
    print(f"nu={nu}: K_sample={KS:.4f}  K_LW={KL:.4f}  ratio={KL/KS:.3f}  median rho at u=1,10,100:",
          [round(float(rhos[np.argmin(abs(logu-np.log(x)))]),3) for x in (1,10,100)], flush=True)
json.dump({str(k): v for k, v in res.items()}, open(outpath('k_lw.json'), 'w'), indent=1)
