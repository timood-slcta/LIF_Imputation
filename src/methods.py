"""Imputation methods: constants, iterative regressions and HyperImpute."""

from __future__ import annotations

import logging
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer

from config import ESTIMATORS, HYPERIMPUTE_PLUGIN_BY_METHOD

def _estimator(method: str):
    if not method.startswith("iterative_"):
        return None
    key = method.removeprefix("iterative_")
    if key not in ESTIMATORS:
        raise ValueError(f"Unknown iterative estimator {key!r}")
    return clone(ESTIMATORS[key])


@lru_cache(maxsize=1)
def _hyperimpute_registry():
    try:
        from hyperimpute.plugins.imputers import Imputers
    except ImportError as exc:
        raise RuntimeError("Install HyperImpute in this environment with `python -m pip install hyperimpute`.") from exc
    if int(pd.__version__.split(".")[0]) >= 3:
        _patch_hyperimpute_copy_on_write()
    return Imputers()


def _patch_hyperimpute_copy_on_write() -> None:
    from hyperimpute.plugins.imputers import _hyperimpute_internals
    cls = _hyperimpute_internals.IterativeErrorCorrection
    if getattr(cls, "_codex_copy_on_write_patch", False):
        return

    def impute_single_column(self, X, col, train):
        mask = self.mask[col].astype(bool)
        if not mask.any():
            return X
        covs = X[self._get_neighbors_for_col(col)]
        y_train = X.loc[~mask, col]
        if col in self.categorical_cols:
            y_train = y_train.astype(int)
        if len(np.unique(y_train)) == 1:
            X.loc[mask, col] = np.asarray(y_train)[0]
            return X
        estimator = self.column_to_model[col]
        if train:
            estimator.fit(covs.loc[~mask], y_train)
        X.loc[mask, col] = np.asarray(estimator.predict(covs.loc[mask])).squeeze()
        lo, hi = self.limits[col]
        X.loc[mask, col] = np.clip(X.loc[mask, col].to_numpy(), lo, hi)
        return X

    cls._impute_single_column = impute_single_column
    cls._codex_copy_on_write_patch = True


def impute_target(X: pd.DataFrame, y: pd.Series, method: str) -> np.ndarray:
    """Impute one target, using observed rows as ground truth."""
    y_num = pd.to_numeric(y, errors="coerce").astype(float)
    missing = y_num.isna().to_numpy()
    if not missing.any():
        return y_num.to_numpy()
    if not (~missing).any():
        raise ValueError("Target has no observed values under this mask")
    if method in {"mean", "median", "most_frequent"}:
        imp = SimpleImputer(strategy=method)
        return imp.fit_transform(y_num.to_frame()).ravel()

    if method in HYPERIMPUTE_PLUGIN_BY_METHOD:
        data = X.copy()
        data["__target_to_impute__"] = y_num
        missing_count = int(missing.sum())
        constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
        nonfinite_cols = [col for col in X.select_dtypes(include=[np.number]).columns
                          if not np.isfinite(X[col].to_numpy(dtype=float, na_value=np.nan)).all()]
        logging.info("HyperImpute diagnostics start: method=%s rows=%d features=%d masked=%d constants=%s nonfinite=%s",
                     method, len(X), X.shape[1], missing_count, constant_cols, nonfinite_cols)
        started = time.perf_counter()
        result = _hyperimpute_registry().get(HYPERIMPUTE_PLUGIN_BY_METHOD[method]).fit_transform(data)
        if isinstance(result, pd.DataFrame):
            pred = pd.to_numeric(result["__target_to_impute__"], errors="coerce").to_numpy(dtype=float)
        else:
            pred = np.asarray(result)[:, data.columns.get_loc("__target_to_impute__")].astype(float)
        remaining = int(np.isnan(pred[missing]).sum())
        logging.info("HyperImpute diagnostics end: method=%s seconds=%.2f missing_after=%d/%d finite_predictions=%d/%d",
                     method, time.perf_counter() - started, remaining, missing_count,
                     int(np.isfinite(pred[missing]).sum()), missing_count)
        return pred

    X_imp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X)
    # Only the target column contains missing values after predictor cleaning;
    # IterativeImputer therefore performs the same conditional regression step
    # as the legacy single-target imputation scripts.
    matrix = np.column_stack((X_imp, y_num.to_numpy()))
    out = IterativeImputer(
        estimator=_estimator(method), max_iter=10, initial_strategy="median",
        random_state=43, skip_complete=True,
    ).fit_transform(matrix)
    return out[:, -1]
