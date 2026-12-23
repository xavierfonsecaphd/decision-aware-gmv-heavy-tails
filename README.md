# Decision-Aware Evaluation of Covariance Estimators under Heavy Tails

Code that reproduces every numerical result in

> Dr. Xavier Fonseca. *Decision-Aware Evaluation of Covariance Estimators under Heavy Tails, with Application to Minimum-Variance Portfolios.* Submitted to ACM Transactions on Intelligent Systems and Technology, 2026.

The article studies when a statistical accuracy criterion (such as Frobenius loss) and the decision a covariance estimate drives (the global minimum-variance portfolio) rank estimators differently, and how decision losses should be compared when returns have finite variance but infinite fourth moment.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.13 was used
pip install -r requirements.txt
python data/download_french.py                        # public data, not redistributed here
python code/parse_french.py data/raw data/processed
bash run_all.sh                                       # or: bash run_all.sh theory / bash run_all.sh empirics
```

Outputs are written to `results/` (JSON) and `logs/` (console output). The `results/` and `logs/` folders in this repository contain the outputs of the run used for the article. The full run takes about one hour on a two-core machine; the `theory` and `empirics` halves can run in parallel. All random seeds are fixed in the scripts or in `run_all.sh`.

## Data

The empirical section uses four daily value-weighted portfolio files from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): 10 and 49 industry portfolios, and 25 and 100 portfolios formed on size and book-to-market. The data are free to download but are not redistributed in this repository. `data/download_french.py` fetches them and reports whether each file matches the vintage used in the article (built from the 202610 CRSP database; checksums in `data/SHA256SUMS.txt`). The Data Library is updated regularly, so a later download can produce slightly different empirical numbers.

## Where each result comes from

Table and section numbers refer to the article; tables numbered S1–S3 are in its Online Appendix.

| Result | Script(s) | Output in `results/` |
|---|---|---|
| Section 2: exact displacement, loss identity, blind subspace, efficiency identity, Kantorovich attainment | `verify_exact_geometry.py` | `logs/` |
| Section 2: relation to the Jacobian of Kim et al. (2025) | `kim_jacobian_check.py` | `logs/` |
| Theorem 3.1 (limit law) and Table 1 (constant *K* and simulated means) | `ht_limit_law.py`, `ht_limit_law_big.py`, then `mean_constant.py` | `ht_*.json` |
| Corollary B.1 (mean of the limit with a finite fourth moment) | `kl_check.py` | `logs/` |
| Assumption 2 and Lemma 3.3 (smallest eigenvalue) | `h5_check.py` | `logs/` |
| Proposition 4.1 (stochastic-volatility conditions) | `g2_check.py` | `logs/` |
| Reduction (4.1) | `sv_reduction_check.py` | `logs/` |
| Section 4: ratios to (*p*−1)E[1/*n*<sub>eff</sub>] | `sv_neff_check.py` | `sv_neff_check.json` |
| Table S1 (constant under clustering, conjecture) | `sv_mean_check.py` | `sv_mean_check.json` |
| Table S2 and the GARCH test sizes in Section 6 | `garch_check.py` | `garch_check.json` |
| Proposition 5.1, Table S3, and the shrinkage gains in Section 5 | `lw_intensity.py`, `k_lw.py` | `lw_intensity.json`, `k_lw.json` |
| Theorem 5.2 and Table 2 (second-order comparison) | `s2_check.py` | `s2_check.json` |
| Proposition 5.3 (sign with skewed marks) | `s2_centring.py` | `logs/` |
| Table 3 (size of the tests) | `size_study.py` (uses `tests.py`) | `size_study.json` |
| Section 6: tail index of the per-replication loss | `rl_tail_check.py` | `logs/` |
| Section 7: shrinkage intensities and the *t*<sub>3</sub> example | `e1_rank_reversal.py` | `e1_results.json` |
| Table 4 (rank reversals in simulation) | `e1b_designs.py` | `e1b_results.json` |
| Table 5 (tail indices of portfolio returns) | `e2_hill.py` | `e2_hill.json` |
| Table 6 (out-of-sample realized risk) | `e2_oos.py` | `e2_oos_all.json` |
| Table 7 (reversals and their significance) | `e2_retest.py` (uses `tests.py`) | `e2_retest.json` |

`tests.py` implements the Diebold–Mariano test with a Newey–West variance, the circular block bootstrap, and the subsampled self-normalized test of Frederiksen, Matsui and Pedersen (2026).

## Third-party code

`code/lw.py` contains the quadratic-inverse shrinkage (QIS), constant-correlation and single-index shrinkage functions copied from the authors' repository [pald22/covShrinkage](https://github.com/pald22/covShrinkage), with their licence notices. All other code is by the author and released under the MIT licence (see `LICENSE`).

## Citation

See `CITATION.cff`. Please cite the article and, for the data, the Kenneth R. French Data Library.
