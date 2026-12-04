# Smoothing the hierarchical target encoding

## Problem
With one reference tree per group, a masked tree receives that single value, however noisy.

## Idea
Blend each level with its parent: `(sum + k * parent) / (n + k)`.
Example: one tree at 24, parent at 18, `k = 2` gives (24 + 36) / 3 = 20.

## Test
`k` in 0, 0.5, 1, 2, 5, 10, same `k` for all hierarchies. Random masks 1-3, 2005 and 2006.
Reproduce: `python -m studies.smoothing`.

![smoothing](smoothing_mae.png)

## Results (MAE change vs k = 0, years 2005 / 2006)
- Local hierarchy used alone, `ir5`: -7.7 % / -8.1 % at k = 1.
- Local hierarchy alone, `htot` and `v`: smoothing beyond 0.5 clearly hurts.
- Ridge, `htot`: -2.4 % / -2.2 % at k = 2. Ridge, `ir5`: hurts for k >= 1.
- Decision tree: small effects, often within mask-to-mask variation.

## Decision
No single `k` suits every target and method: the default stays 0. Candidate for a per-target
setting (for example `ir5` with the local hierarchy, k = 1), to confirm on 2007-2011.

## Coverage
`python -m studies.coverage`: with mask 1, every masked tree finds its reference in
`npp + ess + dimess_2`; reference trees must fall back to a coarser level.

![coverage](coverage.png)
