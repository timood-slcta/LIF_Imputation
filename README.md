# Imputation benchmark on forest tree attributes

Goal: impute `htot` (height), `ir5` (5-year radius increment) and `v` (volume, computed from
`htot` and `ir5`) on simplified trees, using complete trees as references.

## Layout

| File | Role |
|---|---|
| `config.py` | variables and types, groups, hierarchies, models |
| `src/data.py` | loading and mask alignment |
| `src/masks.py` | one complete tree per `npp`, `ess`, `dimess_2` |
| `src/encoding.py` | no encoding, one-hot, hierarchical target encoding |
| `src/rules.py` | nearest tree, rule of three, group means |
| `src/methods.py` | constant, iterative and HyperImpute methods |
| `src/metrics.py` | scores on masked trees |
| `run_benchmark.py` | single entry point, restartable |
| `make_figures.py` | error, distribution and residual figures |
| `studies/` | one script per method question (coverage, smoothing) |
| `docs/` | method notes and known issues |

## Reproduce

    pip install -r requirements.txt
    python -m src.masks --n-masks 8
    python run_benchmark.py --years 2005 --masks 1 2 3
    python make_figures.py
    python -m studies.coverage
    python -m studies.smoothing
    python -m unittest discover -s tests -t .
