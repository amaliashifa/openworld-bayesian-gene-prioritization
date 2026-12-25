[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25599814.svg)](https://doi.org/10.5281/zenodo.25599814)

# Reproducible code for "Open-World Bayesian Likelihood-Ratio Integration for Rare-Disease Gene Prioritization: A Simulation Study"

Author: Amalia Shifa Aldila

Accepted for publication in *Jurnal Statistika dan Aplikasinya*

This package reproduces every number, table and figure in the manuscript.
No real patient data are involved: all data are synthetic and are generated
from fixed random seeds, so the output is deterministic and identical on any
machine with the same package versions.

## Contents

| File | What it is |
|---|---|
| `sim2.py` | The simulation, the estimators and all statistical analysis. Writes `results2.json`. |
| `figs2.py` | Draws Figures 1–5 from `results2.json`. |
| `eqs.tex` | LaTeX source of the 17 displayed equations. |
| `make_equations.sh` | Renders `eqs.tex` to the cropped PNG images used in the manuscript. |
| `results2.json` | The results file produced by the run reported in the manuscript. |
| `requirements.txt` | Python dependencies. |

## How to run

```bash
python3 -m pip install -r requirements.txt

# 1. Run the study: 20 replications of 500 patients, plus all sensitivity
#    analyses. Writes results2.json. Takes about 10 minutes on two CPU cores.
python3 sim2.py 20 500

# 2. Draw the figures (rfig1.png ... rfig5.png).
python3 figs2.py

# 3. Optional: re-render the equations (needs a LaTeX installation
#    with amsmath, preview and mathptmx, plus pdftoppm from Poppler).
bash make_equations.sh
```

A faster smoke test, which produces the same structure with wider Monte Carlo
error, is `python3 sim2.py 3 100` (about one minute).

## What the study does

Six methods rank the candidate genes of each simulated patient:

1. genotype evidence only;
2. Resnik semantic similarity only;
3. phenotype likelihood ratio only;
4. a heuristic average of normalised similarity and raw variant score;
5. the closed-world Bayesian model;
6. the open-world Bayesian model.

`sim2.py` then computes, and stores in `results2.json`:

- `agg_main`, `agg_known`, `agg_novel` — per-replication means, standard
  deviations and Monte Carlo intervals for top-1, top-3, top-10 and MRR;
- `pooled_metrics`, `pooled_metric_ci` — estimates pooled over all patients
  with 95% bootstrap intervals (Table 2);
- `tests` — exact McNemar tests with discordant pairs, paired differences,
  bootstrap intervals and Holm-adjusted p-values (Table 3);
- `pooled_known`, `pooled_novel` — accuracy split by whether the causal gene
  is in the knowledge base (Table 4);
- `pooled_calib`, `calib_ci`, `ece_bins` — expected calibration error, Brier
  score, calibration intercept and slope (Table 5, Figure 5);
- `mis*` — everything above recomputed under the misspecified data-generating
  process (Table 2 panel b);
- `prior_grid`, `empirical_bayes_pi` — sensitivity to the open-world prior and
  its empirical-Bayes estimate (Figure 3);
- `temper` — sensitivity to the conditional-independence assumption;
- `noise`, `imprecision` — robustness analyses (Figure 4).

## Reproducibility notes

- Every replication is seeded (`1000 + i` for the matched generator,
  `5000 + i` for the misspecified one), so results are exactly reproducible.
- Worlds are cached by seed, so a sweep over one parameter reuses the same
  ontology and knowledge base. Sweeps are therefore paired comparisons.
- The calibration sample is drawn before any patient in each replication and
  the fitted coefficients are frozen, so no information leaks from the
  evaluation data into the calibrated likelihood ratios.
- `sim2.py` is pure Python with NumPy; there is no GPU or parallel code, and
  results do not depend on the number of cores.

## Licence

Code released under the MIT Licence. Please cite the article if you use it.
