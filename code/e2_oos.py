# E2 — out-of-sample GMV on Kenneth French daily portfolios (public data; CRSP release 202610).
# Panels: 49 industries (VW) and 100 size×BM (VW, 5 gappy cells dropped -> p = 95), 1972-01 → 2026-10.
# Rolling estimation window n ∈ {126, 252, 504} trading days; rebalance and hold every 21 days.
# Decision outcome: realised out-of-sample variance of the daily GMV returns (fixed weights within the month).
# Matrix-loss proxy: distance to the next-252-day sample covariance S_next (Σ is unknown on real data).
# Significance: circular block bootstrap (block 21 days / 12 rebalances), B = 2000.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, pandas as pd, json, sys, time
from itertools import combinations
from scipy.stats import kendalltau
import e1_rank_reversal as E

D = str(DATA) + '/'
def load(panel):
    f = {'ind49': '49_Industry_Portfolios_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet',
         'sbm100': '100_Portfolios_10x10_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet',
         'sbm25': '25_Portfolios_5x5_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet',
         'ind10': '10_Industry_Portfolios_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet'}[panel]
    x = pd.read_parquet(D + f).loc['1972-01-01':] / 100.0
    x = x.dropna(axis=1)              # drops the 5 gappy size×BM cells
    assert not x.isna().any().any()
    return x

def cbb_index(T, block, rng):
    starts = rng.integers(0, T, int(np.ceil(T / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T

def run(panel, n, H=21, LOOK=252, B=2000, seed=1):
    X = load(panel).to_numpy(); T, p = X.shape; one = np.ones(p)
    names = None; oos = {}; loss = {}
    for t0 in range(n, T - LOOK, H):
        ests = E.est_all(X[t0 - n:t0])
        Snext = np.cov(X[t0:t0 + LOOK], rowvar=False)
        ev, U = np.linalg.eigh(Snext); Sih = U @ np.diag(ev ** -0.5) @ U.T
        wN = np.linalg.solve(Snext, one); wN /= wN.sum(); VN = wN @ Snext @ wN
        qN = Sih @ one; qN /= np.linalg.norm(qN)
        if names is None:
            names = list(ests); oos = {e: [] for e in names}
            loss = {e: {m: [] for m in ['relF', 'relF_sf', 'k', 'RLproxy']} for e in names}
        for e, Sh in ests.items():
            wh = np.linalg.solve(Sh, one); wh /= wh.sum()
            oos[e].append(X[t0:t0 + H] @ wh)
            m = E.metrics(Sh, Snext, Sih, qN, wN, VN, one)
            loss[e]['relF'].append(m['relF']); loss[e]['relF_sf'].append(m['relF_sf'])
            loss[e]['k'].append(m['k']); loss[e]['RLproxy'].append(m['RL'])
    r = {e: np.concatenate(oos[e]) for e in names}
    L = {e: {m: np.array(v) for m, v in d.items()} for e, d in loss.items()}
    sd = {e: float(r[e].std(ddof=1) * np.sqrt(252) * 100) for e in names}      # annualised %, OOS
    mloss = {e: {m: float(np.median(L[e][m])) for m in L[e]} for e in names}
    tau = {m: float(kendalltau([sd[e] for e in names], [mloss[e][m] for e in names]).statistic)
           for m in ['relF', 'relF_sf', 'k', 'RLproxy']}
    rng = np.random.default_rng(seed); Tr = len(r[names[0]]); K = len(L[names[0]]['relF'])
    idx_r = [cbb_index(Tr, 21, rng) for _ in range(B)]; idx_k = [cbb_index(K, 12, rng) for _ in range(B)]
    pairs = []
    for a, b in combinations(names, 2):
        lv = np.array([np.log(r[a][ix].var() / r[b][ix].var()) for ix in idx_r])
        dF = np.array([np.median(L[a]['relF'][ix]) - np.median(L[b]['relF'][ix]) for ix in idx_k])
        dFs = np.array([np.median(L[a]['relF_sf'][ix]) - np.median(L[b]['relF_sf'][ix]) for ix in idx_k])
        ci_v = np.percentile(lv, [2.5, 97.5]); ci_F = np.percentile(dF, [2.5, 97.5]); ci_Fs = np.percentile(dFs, [2.5, 97.5])
        sig = lambda ci: bool(ci[0] > 0 or ci[1] < 0)
        dv = sd[a] - sd[b]
        rev = dv * (mloss[a]['relF'] - mloss[b]['relF']) < 0
        rev_sf = dv * (mloss[a]['relF_sf'] - mloss[b]['relF_sf']) < 0
        pairs.append(dict(pair=[a, b], sd=[sd[a], sd[b]], relF=[mloss[a]['relF'], mloss[b]['relF']],
                          reversal=bool(rev), significant=bool(rev and sig(ci_v) and sig(ci_F)),
                          reversal_sf=bool(rev_sf), significant_sf=bool(rev_sf and sig(ci_v) and sig(ci_Fs)),
                          k_agrees=bool(dv * (mloss[a]['k'] - mloss[b]['k']) > 0),
                          ci_logvar=ci_v.tolist()))
    return dict(panel=panel, n=n, p=p, T=int(T), rebalances=K, oos_days=Tr, names=names, oos_sd=sd,
                median_loss=mloss, kendall_sd_vs=tau, pairs=pairs)

if __name__ == '__main__':
    # All 13 settings of Section 8: main design (p/n <= 0.2) and stress test (p/n >= 0.38).
    settings = [('ind49', 126), ('ind49', 252), ('ind49', 504), ('ind49', 1008),
                ('sbm100', 126), ('sbm100', 252), ('sbm100', 504),
                ('sbm25', 126), ('sbm25', 252), ('sbm25', 504),
                ('ind10', 126), ('ind10', 252), ('ind10', 504)]
    out_list = []
    for panel, n in settings:
        t = time.time(); res = run(panel, n); out_list.append(res)
        print(f"{panel} p={res['p']} n={n} rebal={res['rebalances']}: OOS sd% " +
              ", ".join(f"{e} {v:.2f}" for e, v in res['oos_sd'].items()) +
              f" | tau(sd, relF) {res['kendall_sd_vs']['relF']:+.2f} k {res['kendall_sd_vs']['k']:+.2f} [{time.time()-t:.0f}s]", flush=True)
    json.dump(out_list, open(outpath('e2_oos_all.json'), 'w'), indent=1)
