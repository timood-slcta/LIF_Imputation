"""Turn predictors into numbers: dropped, one-hot or hierarchical target encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from config import (CATEGORICAL_COLUMNS, EXCLUDED_PREDICTORS, INDIVIDUAL_TARGET_ENCODING_COLUMNS, KEYS, ONE_HOT_COLUMNS,
                    TARGET_ENCODING_GROUPS, TARGETS)

def _categorical_columns(frame: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    return [
        c for c in feature_cols
        if c in CATEGORICAL_COLUMNS or pd.api.types.is_object_dtype(frame[c])
        or pd.api.types.is_string_dtype(frame[c]) or isinstance(frame[c].dtype, pd.CategoricalDtype)
    ]


def hierarchical_target_encoding(frame: pd.DataFrame, target: pd.Series, observed: pd.Series,
                                  group: tuple[str, ...], name: str, smoothing: float | None = None,
                                  return_level: bool = False):
    """Encode by full group then by ordered prefixes, using observed rows only.

    The target of an observed training row is excluded from its own encoding
    at every fallback level (leave-one-out). Masked rows use reference rows only.
    
    With smoothing = k > 0, each level is blended with its parent:
    (sum + k * parent) / (n + k). With k = 0 the first non-empty level is used.
    return_level also returns how many categories that first level has (0 = global mean).
    """
    smoothing = config.TARGET_ENCODING_SMOOTHING if smoothing is None else smoothing
    if smoothing < 0:
        raise ValueError("smoothing must be positive or zero")
    groups = [col for col in group if col in frame.columns]
    if not groups:
        return pd.Series(np.nan, index=frame.index, name=name, dtype=float)
    target_values = pd.to_numeric(target, errors="coerce")
    observed = observed & target_values.notna()
    encoded = pd.Series(np.nan, index=frame.index, dtype=float, name=name)
    normalized = pd.DataFrame(index=frame.index)
    for col in groups:
        normalized[col] = frame[col].astype("string").fillna("__MISSING__")

    # Statistics of every level, from the full group to its shortest prefix.
    levels = []
    row_observed = observed.astype(bool)
    own = target_values.where(row_observed, 0.0).fillna(0.0)
    for prefix_len in range(len(groups), 0, -1):
        keys = pd.Series(list(map(tuple, normalized[groups[:prefix_len]].to_numpy())), index=frame.index)
        stats = pd.DataFrame({"key": keys, "target": target_values.where(row_observed)}, index=frame.index)
        agg = stats.groupby("key", sort=False)["target"].agg(["sum", "count"])
        # A reference tree never contributes to its own encoding, at any level.
        sums = keys.map(agg["sum"]).fillna(0.0).astype(float) - own
        counts = keys.map(agg["count"]).fillna(0.0).astype(float) - row_observed.astype(float)
        levels.append((prefix_len, sums, counts))

    # Global mean, also without the tree itself.
    total = float(target_values[row_observed].sum())
    count = int(row_observed.sum())
    denominator = count - row_observed.astype(float)
    prior = (total - own) / denominator.where(denominator.gt(0))
    prior = prior.fillna(total / count if count else 0.0)

    # Walk from coarse to fine: each non-empty level refines its parent.
    encoded = prior.astype(float)
    used = pd.Series(0, index=frame.index)
    for prefix_len, sums, counts in reversed(levels):
        filled = counts.gt(0)
        encoded.loc[filled] = (sums[filled] + smoothing * encoded[filled]) / (counts[filled] + smoothing)
        used.loc[filled] = prefix_len
    encoded.name = name
    return (encoded, used) if return_level else encoded


def make_features(frame: pd.DataFrame, target: str, mask_col: str, encoding: str) -> pd.DataFrame:
    """Prepare predictors without identifiers, masks, or any target values."""
    excluded = set(KEYS) | set(TARGETS) | EXCLUDED_PREDICTORS
    cols = [c for c in frame.columns if c not in excluded and not c.startswith("is_ref_")]
    cats = _categorical_columns(frame, cols)
    X = frame[cols].copy()
    if encoding == "no_encoding":
        X = X.drop(columns=cats)
    elif encoding == "one_hot":
        # Match the six fields explicitly one-hot encoded by the legacy scripts;
        # any other string field is still encoded so sklearn receives numbers.
        to_encode = [c for c in cats if c in ONE_HOT_COLUMNS or pd.api.types.is_object_dtype(frame[c])
                     or pd.api.types.is_string_dtype(frame[c])]
        for col in to_encode:
            X[col] = X[col].astype("string").fillna("__MISSING__")
        X = pd.get_dummies(X, columns=to_encode, dtype=float)
    elif encoding in {"target_encoding", "target_encoding_individual"}:
        known = pd.to_numeric(frame[target], errors="coerce")
        observed = pd.to_numeric(frame[mask_col], errors="coerce").eq(1) & known.notna()
        if encoding == "target_encoding":
            te_group_columns = {col for group in TARGET_ENCODING_GROUPS for col in group}
            drop_cols = [c for c in te_group_columns if c in X.columns]
            X = X.drop(columns=drop_cols)
            for group in TARGET_ENCODING_GROUPS:
                te_name = "te_" + "_".join(group)
                X[te_name] = hierarchical_target_encoding(frame, known, observed, group, te_name)
        else:
            drop_cols = [c for c in INDIVIDUAL_TARGET_ENCODING_COLUMNS if c in X.columns]
            X = X.drop(columns=drop_cols)
            for col in INDIVIDUAL_TARGET_ENCODING_COLUMNS:
                if col not in frame.columns:
                    continue
                te_name = f"te_{col}"
                X[te_name] = hierarchical_target_encoding(frame, known, observed, (col,), te_name)
    else:
        raise ValueError(f"Unknown encoding {encoding!r}")

    # Remaining non-numeric fields can occur in raw exports; exclude them
    # consistently rather than silently factorizing arbitrary labels.
    X = X.select_dtypes(include=[np.number, "bool"]).replace([np.inf, -np.inf], np.nan)
    return X
