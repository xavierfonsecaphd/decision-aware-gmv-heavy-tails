# E1 — rank reversals between covariance estimators: matrix-norm loss vs GMV relative loss.
# Estimators: sample; Ledoit–Wolf (2004) linear shrinkage to scaled identity (sklearn);
# OAS (Chen et al. 2010, sklearn); diagonal (sample variances); single-index / market model
# (equal-weighted market proxy); scaled identity (=> 1/N portfolio).
# Metrics per replicate: RL (decision loss), relF = ||S-Σ||_F/||Σ||_F, eps = ||A-I||_2,
# k = cond(A), g2 = ||(I-qq')(A-I)q||^2 (first-order "seen" part; RL ≈ g2 for small errors).
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, pandas as pd, json, sys, time, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lw   # QIS, covCor, covMarket from github.com/pald22/covShrinkage
warnings.filterwarnings('ignore')
from itertools import combinations
from sklearn.covariance import LedoitWolf, OAS
from scipy.stats import spearmanr, kendalltau

rng = np.random.default_rng(20261214)

def make_sigma(p, seed):
    r = np.random.default_rng(seed)
    beta = r.uniform(0.5, 1.5, p)
    idio = r.uniform(0.5, 2.0, p)
    return np.outer(beta, beta) * 1.0 + np.diag(idio)

def draw(n, p, L, dist):
    Z = rng.standard_normal((n, p)) @ L.T
    if dist == 'gauss':
        return Z
    nu = {'t5': 5.0, 't3': 3.0}[dist]
    W = rng.chisquare(nu, n) / nu
    return Z / np.sqrt(W)[:, None] * np.sqrt((nu - 2) / nu)   # Cov = Σ

def est_all(X):
    n, p = X.shape
    S = np.cov(X, rowvar=False)
    out = {'sample': S,
           'LW2004': LedoitWolf().fit(X).covariance_,
           'OAS': OAS().fit(X).covariance_,
           'diag': np.diag(np.diag(S))}
    m = X.mean(1); Xc = X - X.mean(0); mc = m - m.mean()
    vm = mc @ mc / (n - 1); b = Xc.T @ mc / (n - 1) / vm
    res = Xc - np.outer(mc, b)
    out['single_index'] = np.outer(b, b) * vm + np.diag(res.var(0, ddof=1))
    out['identity'] = np.trace(S) / p * np.eye(p)
    Xd = pd.DataFrame(X)                      # Ledoit–Wolf official code (lw.py), default demeaning
    out['QIS'] = lw.QIS(Xd).to_numpy()
    out['LW_constcorr'] = lw.covCor(Xd).to_numpy()
    out['LW_market'] = lw.covMarket(Xd).to_numpy()
    return out

def metrics(Sh, Sig, Sih, q, w, V, one):
    wh = np.linalg.solve(Sh, one); wh /= wh.sum()
    RL = (wh @ Sig @ wh - V) / V
    A = Sih @ Sh @ Sih; Et = A - np.eye(len(q))
    ev = np.linalg.eigvalsh(A)
    v = Et @ q; v = v - q * (q @ v)
    cosang = np.sum(Sh * Sig) / (np.linalg.norm(Sh) * np.linalg.norm(Sig))
    return dict(RL=RL, relF=np.linalg.norm(Sh - Sig) / np.linalg.norm(Sig),
                relF_sf=np.sqrt(max(0.0, 1 - cosang ** 2)),   # min_c ||c*Sh - Sig||_F / ||Sig||_F
                eps=np.max(np.abs(np.linalg.eigvalsh(Et))), k=ev[-1] / ev[0], g2=v @ v)

def run_cell(p, n, dist, R, Sig):
    L = np.linalg.cholesky(Sig); one = np.ones(p)
    ev, U = np.linalg.eigh(Sig); Sih = U @ np.diag(ev ** -0.5) @ U.T
    w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
    q = Sih @ one; q /= np.linalg.norm(q)
    names = None; rec = {}
    for r in range(R):
        ests = est_all(draw(n, p, L, dist))
        if names is None:
            names = list(ests); rec = {e: {m: [] for m in ['RL', 'relF', 'relF_sf', 'eps', 'k', 'g2']} for e in names}
        for e, Sh in ests.items():
            for m, val in metrics(Sh, Sig, Sih, q, w, V, one).items():
                rec[e][m].append(val)
    return names, {e: {m: np.array(v) for m, v in d.items()} for e, d in rec.items()}

def analyse(names, rec):
    stat = {e: {m: float(np.median(rec[e][m])) for m in rec[e]} for e in names}
    mean = {e: {m: float(np.mean(rec[e][m])) for m in rec[e]} for e in names}
    order = lambda m, st: [st[e][m] for e in names]
    tau = {m: float(kendalltau(order('RL', stat), order(m, stat)).statistic) for m in ['relF', 'relF_sf', 'eps', 'k', 'g2']}
    rev = []
    rng = np.random.default_rng(7)
    for a, b in combinations(names, 2):
        dRL = stat[a]['RL'] - stat[b]['RL']; dF = stat[a]['relF'] - stat[b]['relF']
        if dRL * dF < 0:
            B = 1000; R_ = len(rec[a]['RL']); bs = np.empty((B, 2))
            for bi in range(B):
                ix = rng.integers(0, R_, R_)
                bs[bi] = [np.median(rec[a]['RL'][ix]) - np.median(rec[b]['RL'][ix]),
                          np.median(rec[a]['relF'][ix]) - np.median(rec[b]['relF'][ix])]
            ciRL = np.percentile(bs[:, 0], [2.5, 97.5]); ciF = np.percentile(bs[:, 1], [2.5, 97.5])
            sig = bool((ciRL[0] > 0 or ciRL[1] < 0) and (ciF[0] > 0 or ciF[1] < 0))
            dFs = stat[a]['relF_sf'] - stat[b]['relF_sf']
            dg = stat[a]['g2'] - stat[b]['g2']; dk = stat[a]['k'] - stat[b]['k']
            rev.append(dict(pair=[a, b], RL=[stat[a]['RL'], stat[b]['RL']], relF=[stat[a]['relF'], stat[b]['relF']],
                            g2_agrees=bool(dg * dRL > 0), k_agrees=bool(dk * dRL > 0),
                            significant=sig, ciRL=ciRL.tolist(), ciF=ciF.tolist(),
                            survives_scalefree=bool(dFs * dRL < 0)))
    allRL = np.concatenate([rec[e]['RL'] for e in names])
    rho = {m: float(spearmanr(allRL, np.concatenate([rec[e][m] for e in names])).statistic) for m in ['relF', 'relF_sf', 'eps', 'k', 'g2']}
    return dict(median=stat, mean=mean, kendall_vs_RL=tau, reversals=rev, spearman_rep_level=rho)

if __name__ == '__main__':
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    results = []
    for p in [10, 30]:
        Sig = make_sigma(p, 100 + p)
        for n in [60, 120, 250]:
            for dist in ['gauss', 't5', 't3']:
                t0 = time.time()
                names, rec = run_cell(p, n, dist, R, Sig)
                a = analyse(names, rec); a.update(p=p, n=n, dist=dist, R=R)
                results.append(a)
                print(f"p={p} n={n} {dist}: tau(relF)={a['kendall_vs_RL']['relF']:+.2f} "
                      f"tau(relF_sf)={a['kendall_vs_RL']['relF_sf']:+.2f} tau(k)={a['kendall_vs_RL']['k']:+.2f} tau(g2)={a['kendall_vs_RL']['g2']:+.2f} | "
                      f"reversals={len(a['reversals'])} sig={sum(x['significant'] for x in a['reversals'])} sf={sum(x['survives_scalefree'] for x in a['reversals'])} (g2 explains {sum(x['g2_agrees'] for x in a['reversals'])}, "
                      f"k explains {sum(x['k_agrees'] for x in a['reversals'])}) | "
                      f"rho rep: relF {a['spearman_rep_level']['relF']:+.2f} k {a['spearman_rep_level']['k']:+.2f} "
                      f"g2 {a['spearman_rep_level']['g2']:+.2f} [{time.time()-t0:.0f}s]", flush=True)
    json.dump(results, open(outpath('e1_results.json'), 'w'), indent=1)
