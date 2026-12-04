# Known issues and open questions

Measured on 2005, first random mask, target-encoding features, target `htot`/`v` MAE.

| Issue | Evidence | Status |
|---|---|---|
| `r`, `w` used as predictors | removed on the author's request | fixed |
| `zp`, `troph_r`, `hydr_r`, `reserutile` treated as categories | dropped in `no_encoding` | fixed (confirm types of the last three) |
| Reference rules started from the true value | latent: a masked tree without reference would score zero error | fixed |
| KNN on unscaled predictors | MAE `v` 0.42 raw, 0.15 standardised; `htot` 2.99 / 2.11 | open |
| Lasso with `alpha=1` on unscaled data | `ir5`: all coefficients zero, same MAE as the mean | open: tune alpha and scale |
| Number-coded categories used as numbers | `ess`, `esspre`, `tcar`, `sfo_nm` in some encodings | open |
| `regn` (295 categories) absent from the features | target-encoded on its own, see `docs/regn.md`; still absent from `no_encoding` (by design) and `one_hot` | partly fixed |
| Target encoding is leave-one-out on reference trees | encoding mirrors the target within a group; an out-of-fold variant did not reduce errors on 2005 | documented |
| `v` is computed from `htot` and `ir5` | author's choice: impute `v` as an independent target; `htot` and `ir5` are never predictors | decided |
| Hierarchies explored on 2005 and 2012 | confirm on 2006-2011 | open |
