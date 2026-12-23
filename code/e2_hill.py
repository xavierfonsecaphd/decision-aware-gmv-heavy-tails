# E2 motivating fact: tail index of daily French portfolio returns, raw and GARCH(1,1)-filtered.
# Hill estimator on |r| (raw) and on |z| (standardised residuals of a Gaussian-QML GARCH(1,1),
# constant mean, arch package), at the top 1%, 2% and 5% order statistics. Sample: 1990-01 → 2026-10.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, pandas as pd, json, warnings
from arch import arch_model
warnings.filterwarnings('ignore')
D = str(DATA) + '/'
files = {'ind49': '49_Industry_Portfolios_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet',
         'sbm100': '100_Portfolios_10x10_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet',
         'sbm25': '25_Portfolios_5x5_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet',
         'ind10': '10_Industry_Portfolios_Daily__b00_Average_Value_Weighted_Returns_Daily__D.parquet'}

def hill(x, frac):
    a = np.sort(np.abs(x[np.isfinite(x)]))[::-1]; k = max(10, int(frac * len(a)))
    return 1.0 / np.mean(np.log(a[:k] / a[k]))

out = {}
for panel, f in files.items():
    X = pd.read_parquet(D + f).loc['1990-01-01':].dropna(axis=1)
    res = {fr: {'raw': [], 'garch': []} for fr in [0.01, 0.02, 0.05]}
    persist = []
    for c in X.columns:
        r = X[c].to_numpy()                       # percent units, good scaling for arch
        m = arch_model(r, mean='Constant', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
        z = m.std_resid; persist.append(float(m.params['alpha[1]'] + m.params['beta[1]']))
        for fr in res:
            res[fr]['raw'].append(hill(r - r.mean(), fr)); res[fr]['garch'].append(hill(z, fr))
    out[panel] = {'p': X.shape[1], 'T': X.shape[0], 'persistence_median': float(np.median(persist)),
                  'hill': {str(fr): {k: dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                                             q75=float(np.percentile(v, 75)),
                                             share_2_4=float(np.mean((np.array(v) > 2) & (np.array(v) < 4))))
                                     for k, v in d.items()} for fr, d in res.items()}}
    print(panel, json.dumps(out[panel], indent=1), flush=True)
json.dump(out, open(outpath('e2_hill.json'), 'w'), indent=1)
