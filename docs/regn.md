# Adding `regn` through target encoding

## Problem
`regn` is a category with many values (295 in 2005). Every encoding dropped it, so no model used it.

## Idea
One-hot encoding would add hundreds of columns. Instead, each `regn` code is replaced by the mean
target of the reference trees sharing it (one extra column). Masked trees never contribute.

Example: if the reference trees of a code measure 18 m and 22 m, its trees get 20.
Reference trees are encoded leave-one-out, as the other target encodings (see `known_issues.md`).

## Test
Only change: `regn` added. Methods `iterative_ridge` and `iterative_dt`, both target encodings,
random masks 1-3. Explored on 2005, then repeated on 2006.

## Figures (MAE change in %, negative = better; error bars: standard deviation over masks)
![2005](regn_mae.png)

![2006](regn_mae_2006.png)

## Decision
Adopted for both target encodings.
- `htot`, hierarchical encoding, ridge: -1.8 % (2005), -1.9 % (2006).
- `v`, hierarchical encoding, decision tree: -2.4 % both years.
- `ir5`, ridge: very small gain (-0.1 to -0.2 %).
- Decision tree results are otherwise often within mask-to-mask variation; `v` with ridge is unchanged
  on average (+0.2 % in 2005, -0.2 % in 2006).

## Limits
Two years, three masks, two methods. `one_hot` and `no_encoding` still do not use `regn`.
