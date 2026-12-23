# A — re-test the E2 real-data reversals with inference valid under infinite-variance loss differentials.
# Variance gap: d_t = r_a,t^2 - r_b,t^2 (daily OOS GMV returns); E d = 0 tested by the subsampled self-normalised
#   DM test of Frederiksen–Matsui–Pedersen (arXiv 2605.16866v3, Alg. 3.1/Thm 3.2; b = floor(1.5 sqrt n)).
#   The centred variant and E2's original circular block bootstrap (CBB) are reported for comparison.
# Frobenius gap: difference of medians of relF over rebalances; subsampling (Politis & Romano 1994) at rate sqrt(K),
#   overlapping blocks of b = floor(1.5 sqrt K) rebalances; equal-tailed 95% interval.
# A reversal counts as significant iff both gaps are significant (as in E2).
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json, sys, time, os
from itertools import combinations
import e1_rank_reversal as E
from e2_oos import load
from tests import subsample_sn, cbb_pvalue
OUT = str(RESULTS / 'series'); os.makedirs(OUT, exist_ok=True)
def series(panel, n, H=21, LOOK=252):
    f = f'{OUT}/{panel}_{n}.npz'
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); return list(z['names']), z['r'].item(), z['L'].item()
    X = load(panel).to_numpy(); T, p = X.shape; one = np.ones(p); names = None
    for t0 in range(n, T - LOOK, H):
        ests = E.est_all(X[t0 - n:t0]); Snext = np.cov(X[t0:t0 + LOOK], rowvar=False)
        ev, U = np.linalg.eigh(Snext); Sih = U @ np.diag(ev ** -0.5) @ U.T
        wN = np.linalg.solve(Snext, one); wN /= wN.sum(); VN = wN @ Snext @ wN; qN = Sih @ one; qN /= np.linalg.norm(qN)
        if names is None:
            names = list(ests); r = {e: [] for e in names}; L = {e: {m: [] for m in ['relF', 'relF_sf', 'k']} for e in names}
        for e, Sh in ests.items():
            wh = np.linalg.solve(Sh, one); wh /= wh.sum(); r[e].append(X[t0:t0 + H] @ wh)
            m = E.metrics(Sh, Snext, Sih, qN, wN, VN, one)
            for k in L[e]: L[e][k].append(m[k])
    r = {e: np.concatenate(v) for e, v in r.items()}; L = {e: {m: np.array(v) for m, v in d.items()} for e, d in L.items()}
    np.savez(f, names=np.array(names), r=np.array(r, dtype=object), L=np.array(L, dtype=object)); return names, r, L
def sub_median_diff(x, y, eta=0.05):
    K = len(x); b = int(np.floor(1.5 * np.sqrt(K))); th = np.median(x) - np.median(y)
    tb = np.array([np.median(x[i:i + b]) - np.median(y[i:i + b]) for i in range(K - b + 1)])
    z = np.sqrt(b) * (tb - th); lo, hi = np.quantile(z, [eta / 2, 1 - eta / 2])
    ci = (th - hi / np.sqrt(K), th - lo / np.sqrt(K)); return bool(ci[0] > 0 or ci[1] < 0), ci
def analyse(panel, n):
    names, r, L = series(panel, n); rng = np.random.default_rng(1)
    sd = {e: r[e].std(ddof=1) * np.sqrt(252) * 100 for e in names}; mF = {e: np.median(L[e]['relF']) for e in names}
    mk = {e: np.median(L[e]['k']) for e in names}; rows = []
    for a, b in combinations(names, 2):
        if (sd[a] - sd[b]) * (mF[a] - mF[b]) >= 0: continue          # not a reversal
        d = r[a] ** 2 - r[b] ** 2
        Tn, lo, hi, sub = subsample_sn(d); subc = subsample_sn(d, centred=True)[3]
        cbb = cbb_pvalue(d, rng, block=21, B=1999) < 0.05
        fsig, ci = sub_median_diff(L[a]['relF'], L[b]['relF'])
        rows.append(dict(pair=[a, b], sd=[sd[a], sd[b]], relF=[mF[a], mF[b]], var_sub=sub, var_subc=subc, var_cbb=bool(cbb),
                         T=Tn, crit=[lo, hi], F_sub=fsig, F_ci=list(ci), k_ok=bool((sd[a] - sd[b]) * (mk[a] - mk[b]) > 0),
                         sig_new=bool(sub and fsig), sig_new_var_only=bool(sub)))
    return dict(panel=panel, n=n, p=int(len(next(iter(L.values()))['relF']) and r[names[0]].shape[0] and 0), reversals=rows)
if __name__ == '__main__':
    main = [('ind49', 252), ('ind49', 504), ('ind49', 1008), ('sbm100', 504), ('sbm25', 126), ('sbm25', 252), ('sbm25', 504),
            ('ind10', 126), ('ind10', 252), ('ind10', 504)]
    stress = [('ind49', 126), ('sbm100', 126), ('sbm100', 252)]
    out = {}
    for design, cells in [('main', main), ('stress', stress)]:
        for panel, n in cells:
            t = time.time(); res = analyse(panel, n); res['design'] = design; out[f'{panel}_{n}'] = res
            R = res['reversals']
            print(f"{design} {panel} n={n}: reversals {len(R)} | var gap sig: SUB {sum(x['var_sub'] for x in R)} "
                  f"SUBc {sum(x['var_subc'] for x in R)} CBB {sum(x['var_cbb'] for x in R)} | Frob gap sig {sum(x['F_sub'] for x in R)} | "
                  f"significant reversal (new: var SUB & Frob) {sum(x['sig_new'] for x in R)}, k orders {sum(x['k_ok'] for x in R if x['sig_new'])} | "
                  f"var-only sig {sum(x['sig_new_var_only'] for x in R)}, k orders {sum(x['k_ok'] for x in R if x['sig_new_var_only'])} [{time.time()-t:.0f}s]", flush=True)
    json.dump(out, open(outpath('e2_retest.json'), 'w'), indent=1, default=float)
