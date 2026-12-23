#!/usr/bin/env bash
# Reproduce every numerical result of the article and its Online Appendix.
# Run from the repository root:  bash run_all.sh   (logs go to logs/, outputs to results/)
# Total run time on a 2-core machine is roughly one hour; the two halves below can run in parallel:
#   bash run_all.sh theory   and   bash run_all.sh empirics
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs results
part="${1:-all}"
run() { echo "== $*"; ( cd code && python "$@" ) 2>&1 | tee "logs/$(basename "$1" .py)${2:+_$2}${3:+_$3}.log"; }

if [[ "$part" == "all" || "$part" == "theory" ]]; then
  # Section 2: exact geometry and the Jacobian of Kim et al. (2025)
  run verify_exact_geometry.py
  run kim_jacobian_check.py
  # Section 3 and Online Appendix B: limit law, mean constant K (Table 1), Corollary B.1, Lemma 3.3
  run ht_limit_law.py 2.5 sym 2000 251
  run ht_limit_law.py 2.5 skew 2000 252
  run ht_limit_law.py 3.0 sym 2000 301
  run ht_limit_law.py 3.0 skew 2000 302
  run ht_limit_law.py 3.5 sym 2000 351
  run ht_limit_law.py 3.5 skew 2000 352
  run ht_limit_law_big.py 3.0 sym 500 303
  run ht_limit_law_big.py 3.0 skew 500 304
  run mean_constant.py
  run kl_check.py
  run h5_check.py
  # Section 4 and Online Appendix C: SV model, effective sample size, constant (Table S1), GARCH (Table S2)
  run g2_check.py
  run sv_reduction_check.py
  run sv_neff_check.py
  run sv_mean_check.py
  run garch_check.py
  # Section 5 and Online Appendix D: shrinkage intensity and K_LW (Table S3), second order (Table 2)
  run lw_intensity.py
  run k_lw.py
  run s2_check.py
  run s2_centring.py
fi

if [[ "$part" == "all" || "$part" == "empirics" ]]; then
  # Section 6: size of the tests (Table 3); tail index of the per-replication loss
  run size_study.py 600
  run rl_tail_check.py
  # Section 7: rank reversals in simulation (Table 4 and the shrinkage-intensity figures)
  run e1_rank_reversal.py 2000
  run e1b_designs.py 1000
  # Section 8: Kenneth French data (download once with: python data/download_french.py)
  [[ -d data/processed ]] || python code/parse_french.py data/raw data/processed
  run e2_hill.py          # Table 5
  run e2_oos.py           # Table 6
  run e2_retest.py        # Table 7
fi
