"""Target-specific tree-reference rules, independent of feature encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd
from config import GROUP_COLUMNS, TARGET_ENCODING_GROUPS
from src.encoding import hierarchical_target_encoding


def impute_with_reference_rules(frame: pd.DataFrame, target: str, mask_col: str) -> dict[str, np.ndarray]:
    """Return nearest-tree and c13 rule predictions for one target.

    Reference trees are observed rows in the same (npp, ess, dimess_2) group.
    The closest reference by absolute c13 distance is chosen, matching the
    original rule scripts.
    """
    required = {*GROUP_COLUMNS, "c13", target, mask_col}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns for {target} target rules: {missing}")

    y = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    mask = pd.to_numeric(frame[mask_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    c13 = pd.to_numeric(frame["c13"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)

    method_names = ["nearest_tree", "rule_of_three_c13"]
    # Masked trees start empty so a missing reference can never leave the truth in place.
    predictions = {method: np.where(mask == 1, y, np.nan) for method in method_names}

    # Score the two hierarchical target encodings as standalone imputers as
    # well as using their encoded columns as predictors in the ML pipelines.
    observed = pd.Series(mask == 1, index=frame.index) & pd.Series(np.isfinite(y), index=frame.index)
    for group in TARGET_ENCODING_GROUPS:
        method = "te_" + "_".join(group)
        predictions[method] = hierarchical_target_encoding(
            frame, pd.Series(y, index=frame.index), observed, group, method
        ).to_numpy(dtype=float)

    # Mask code 1 means observed/reference and 0 means to impute.
    groups = frame.groupby(list(GROUP_COLUMNS), sort=False, dropna=False).indices
    for indices in groups.values():
        indices = np.asarray(indices, dtype=int)
        known = indices[(mask[indices] == 1) & np.isfinite(y[indices])]
        missing_rows = indices[(mask[indices] == 0) & np.isfinite(y[indices])]
        if not len(known) or not len(missing_rows):
            continue

        known_c13 = c13[known]
        for row_idx in missing_rows:
            row_c13 = c13[row_idx]
            if not np.isfinite(row_c13):
                continue
            valid_known = np.isfinite(known_c13)
            if not valid_known.any():
                continue
            candidates = known[valid_known]
            candidate_c13 = known_c13[valid_known]
            ref_idx = candidates[int(np.argmin(np.abs(candidate_c13 - row_c13)))]
            y_ref = y[ref_idx]
            c13_ref = c13[ref_idx]
            if not np.isfinite(y_ref):
                continue

            predictions["nearest_tree"][row_idx] = y_ref
            if np.isfinite(c13_ref) and c13_ref != 0:
                predictions["rule_of_three_c13"][row_idx] = y_ref * row_c13 / c13_ref

    return predictions
