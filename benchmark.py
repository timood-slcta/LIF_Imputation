"""Reproducible three-encoding imputation benchmark for htot, ir5, and v."""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data" / "raw"
DEFAULT_MASK_DIR = ROOT / "data" / "masks"
YEARS = range(2005, 2013)
TARGETS = ("htot", "ir5", "v")
GROUP_COLUMNS = ("npp", "ess", "dimess_2")
KEYS = ("npp", "a")
MASK_COLUMNS = tuple(f"is_ref_{i}" for i in range(1, 7))
SKLEARN_METHODS = (
    "mean", "median", "most_frequent", "iterative_bayes", "iterative_ridge",
    "iterative_lasso", "iterative_elastic_net", "iterative_rf", "iterative_et",
    "iterative_gb", "iterative_knn", "iterative_dt",
)
HYPERIMPUTE_METHODS = ("hyperimpute_hy",)
HYPERIMPUTE_PLUGIN_BY_METHOD = {
    "hyperimpute_hy": "hyperimpute",
}
DEFAULT_METHODS = SKLEARN_METHODS + HYPERIMPUTE_METHODS
ONE_HOT_DEFAULT_METHODS = SKLEARN_METHODS + ("hyperimpute_hy",)

# The reduced predictor table used by the existing benchmark contains these
# categorical fields. Additional string columns are detected from the input.
CATEGORICAL_COLUMNS = {
    "ess", "dimess_2", "esspre", "esspre_fr", "tcar", "sfo_nm",
    "reserutile", "troph_r", "hydr_r", "pro_psg", "ser_86", "pro_nm",
    "regn", "zp", "ori", "lib", "espar",
}
ONE_HOT_COLUMNS = {"ser_86", "lib", "esspre_fr", "pro_psg", "ori", "pro_nm"}
INDIVIDUAL_TARGET_ENCODING_COLUMNS = ("ser_86", "lib", "esspre_fr", "pro_psg", "ori", "pro_nm")
TARGET_ENCODING_GROUPS = (
    ("npp", "ess", "dimess_2"),
    ("ser_86", "pro_psg", "pro_nm", "espar", "esspre_fr", "esspre", "lib", "ori", "dimess_2"),
)

ESTIMATORS = {
    "bayes": BayesianRidge(),
    "ridge": Ridge(),
    "lasso": Lasso(alpha=1.0, max_iter=10000),
    "elastic_net": ElasticNet(alpha=1.0, max_iter=10000),
    "rf": RandomForestRegressor(n_estimators=200, max_features=0.75, n_jobs=-1, random_state=43),
    "et": ExtraTreesRegressor(n_estimators=100, n_jobs=-1, random_state=43),
    "gb": GradientBoostingRegressor(n_estimators=100, random_state=43),
    "knn": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
    "dt": DecisionTreeRegressor(random_state=43),
}


def clean_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, ~frame.columns.astype(str).str.match(r"^Unnamed")].copy()


def load_year(year: int, data_dir: Path, mask_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw year data and attach the stored legacy masks by stable keys."""
    raw_path = data_dir / f"df_{year}.csv"
    mask_path = mask_dir / f"df_{year}_wmask.csv"
    if not raw_path.exists() or not mask_path.exists():
        raise FileNotFoundError(f"Missing raw or mask CSV for {year}: {raw_path}, {mask_path}")
    raw = clean_column_names(pd.read_csv(raw_path, low_memory=False))
    masks = clean_column_names(pd.read_csv(mask_path, low_memory=False))
    for col in (*KEYS, *TARGETS):
        if col not in raw.columns:
            raise ValueError(f"{raw_path.name} lacks required column {col!r}")
    for col in (*KEYS, *MASK_COLUMNS):
        if col not in masks.columns:
            raise ValueError(f"{mask_path.name} lacks required column {col!r}")
    if raw.duplicated(list(KEYS)).any() or masks.duplicated(list(KEYS)).any():
        raise ValueError(f"Non-unique alignment keys in year {year}; refusing ambiguous merge")

    # Use the exact masks and reduced predictor table from the original
    # experiments, but take scoring truth from the requested raw df_YEAR.csv.
    # The raw and masked exports differ slightly in row coverage, so retain
    # their key intersection and report the coverage in the run manifest.
    predictors = [c for c in masks.columns if c not in (*KEYS, *TARGETS) and not c.startswith("is_ref_")]
    mask_columns = [c for c in masks.columns if c.startswith("is_ref_")]
    joined = masks[list(KEYS) + predictors + mask_columns].merge(
        raw[list(KEYS) + list(TARGETS)], on=list(KEYS), how="inner", validate="one_to_one"
    )
    logging.info("%s: raw=%d, mask=%d, aligned=%d", year, len(raw), len(masks), len(joined))
    return joined, masks


def _categorical_columns(frame: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    return [
        c for c in feature_cols
        if c in CATEGORICAL_COLUMNS or pd.api.types.is_object_dtype(frame[c])
        or pd.api.types.is_string_dtype(frame[c]) or isinstance(frame[c].dtype, pd.CategoricalDtype)
    ]


def _hierarchical_target_encoding(frame: pd.DataFrame, target: pd.Series, observed: pd.Series,
                                  group: tuple[str, ...], name: str) -> pd.Series:
    """Encode by full group then by ordered prefixes, using observed rows only.

    The target of an observed training row is excluded from its own encoding
    at every fallback level (leave-one-out). Masked rows use reference rows only.
    """
    groups = [col for col in group if col in frame.columns]
    if not groups:
        return pd.Series(np.nan, index=frame.index, name=name, dtype=float)
    target_values = pd.to_numeric(target, errors="coerce")
    observed = observed & target_values.notna()
    encoded = pd.Series(np.nan, index=frame.index, dtype=float, name=name)
    normalized = pd.DataFrame(index=frame.index)
    for col in groups:
        normalized[col] = frame[col].astype("string").fillna("__MISSING__")

    # Longest group first, then its ordered prefixes, matching the legacy TE.
    for prefix_len in range(len(groups), 0, -1):
        prefix = groups[:prefix_len]
        keys = pd.Series(list(map(tuple, normalized[prefix].to_numpy())), index=frame.index)
        stats = pd.DataFrame({"key": keys, "target": target_values.where(observed)}, index=frame.index)
        agg = stats.groupby("key", sort=False)["target"].agg(["sum", "count"])
        sums = keys.map(agg["sum"]).fillna(0.0).astype(float)
        counts = keys.map(agg["count"]).fillna(0.0).astype(float)

        # Prevent a training row from encoding itself. This subtraction also
        # applies to global/prefix fallbacks when its full group is a singleton.
        row_observed = observed.astype(bool)
        sums.loc[row_observed] -= target_values.loc[row_observed]
        counts.loc[row_observed] -= 1.0
        available = encoded.isna() & counts.gt(0)
        encoded.loc[available] = (sums.loc[available] / counts.loc[available])

    # Global prior, also leave-one-out for observed rows.
    total = float(target_values.loc[observed].sum())
    count = int(observed.sum())
    prior = pd.Series(total, index=frame.index, dtype=float)
    denominator = pd.Series(count, index=frame.index, dtype=float)
    row_observed = observed.astype(bool)
    prior.loc[row_observed] -= target_values.loc[row_observed]
    denominator.loc[row_observed] -= 1.0
    valid_prior = denominator.gt(0)
    encoded.loc[encoded.isna() & valid_prior] = (
        prior.loc[encoded.isna() & valid_prior] / denominator.loc[encoded.isna() & valid_prior]
    )
    encoded = encoded.fillna(float(target_values.loc[observed].mean()) if observed.any() else 0.0)
    return encoded


def make_features(frame: pd.DataFrame, target: str, mask_col: str, encoding: str) -> pd.DataFrame:
    """Prepare predictors without identifiers, masks, or any target values."""
    excluded = set(KEYS) | set(TARGETS) | {"incref", "simplif", "cible"}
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
                X[te_name] = _hierarchical_target_encoding(frame, known, observed, group, te_name)
        else:
            drop_cols = [c for c in INDIVIDUAL_TARGET_ENCODING_COLUMNS if c in X.columns]
            X = X.drop(columns=drop_cols)
            for col in INDIVIDUAL_TARGET_ENCODING_COLUMNS:
                if col not in frame.columns:
                    continue
                te_name = f"te_{col}"
                X[te_name] = _hierarchical_target_encoding(frame, known, observed, (col,), te_name)
    else:
        raise ValueError(f"Unknown encoding {encoding!r}")

    # Remaining non-numeric fields can occur in raw exports; exclude them
    # consistently rather than silently factorizing arbitrary labels.
    X = X.select_dtypes(include=[np.number, "bool"]).replace([np.inf, -np.inf], np.nan)
    return X


def _estimator(method: str):
    if not method.startswith("iterative_"):
        return None
    key = method.removeprefix("iterative_")
    if key not in ESTIMATORS:
        raise ValueError(f"Unknown iterative estimator {key!r}")
    from sklearn.base import clone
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


def run_encoding(encoding: str, data_dir: Path, mask_dir: Path, output_dir: Path,
                 years: Iterable[int] = YEARS, targets: Iterable[str] = TARGETS,
                 methods: Iterable[str] | None = None, mask_number: int = 1) -> None:
    if methods is None:
        methods = ONE_HOT_DEFAULT_METHODS if encoding == "one_hot" else DEFAULT_METHODS
    mask_col = f"is_ref_{mask_number}"
    all_metrics: list[dict] = []
    manifest: list[dict] = []
    failures: list[dict] = []
    preview_printed = False
    for year in years:
        frame, original_masks = load_year(year, data_dir, mask_dir)
        # Keep only rows having a finite ground truth for the target being scored.
        for target in targets:
            eligible = pd.to_numeric(frame[target], errors="coerce").notna()
            subset = frame.loc[eligible].reset_index(drop=True).copy()
            y = pd.to_numeric(subset[target], errors="coerce")
            mask = pd.to_numeric(subset[mask_col], errors="coerce").fillna(1).astype(int)
            X = make_features(subset, target, mask_col, encoding)
            if not preview_printed:
                print(f"\n[{encoding}] Colonnes du benchmark — cible={target}, année={year}")
                print(f"Colonnes sélectionnées/encodées ({X.shape[1]}): {list(X.columns)}")
                print(X.head(10).to_string(index=False))
                preview_printed = True
            eval_mask = mask.eq(0) & y.notna()
            if not eval_mask.any():
                logging.warning("No masked observed values: %s %s %s", year, encoding, target)
                continue
            pred_frame = subset[list(KEYS)].copy()
            pred_frame["year"] = year
            pred_frame["target"] = target
            pred_frame["mask_col"] = mask_col
            pred_frame["is_imputed"] = mask.eq(0)
            pred_frame["y_true"] = y
            for method in methods:
                started = time.perf_counter()
                try:
                    pred = impute_target(X, y.mask(mask.eq(0)), method)
                except Exception as exc:
                    logging.exception("Method failed: %s %s %s %s", year, encoding, target, method)
                    failures.append({
                        "year": year, "encoding": encoding, "target": target,
                        "method": method, "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                pred_frame[method] = pred
                valid = eval_mask.to_numpy() & np.isfinite(pred)
                yt = y.to_numpy()[valid]
                yp = pred[valid]
                mae = float(np.mean(np.abs(yt - yp)))
                rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
                total = float(np.sum(yt))
                all_metrics.append({
                    "year": year, "encoding": encoding, "target": target,
                    "mask": mask_col, "method": method, "n": int(valid.sum()),
                    "MAE": mae, "RMSE": rmse,
                    "RTE_pct": float((np.sum(yp) - total) / total * 100) if total else np.nan,
                    "CAE": float(np.sum(np.abs(yt - yp))),
                    "seconds": time.perf_counter() - started,
                })
                logging.info("%d %s %s %s: n=%d MAE=%.5g RMSE=%.5g", year, encoding, target, method, valid.sum(), mae, rmse)
            pred_dir = output_dir / "predictions" / encoding / target
            pred_dir.mkdir(parents=True, exist_ok=True)
            pred_frame.to_csv(pred_dir / f"predictions_{year}.csv", index=False)
            manifest.append({
                "year": year, "raw_rows": int(len(pd.read_csv(data_dir / f"df_{year}.csv", low_memory=False))),
                "mask_rows": int(len(original_masks)), "aligned_rows": int(len(frame)),
                "target": target, "encoding": encoding, "mask": mask_col,
                "n_scored": int(eval_mask.sum()), "feature_count": int(X.shape[1]),
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"metrics_{encoding}.csv"
    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)
    manifest_path = output_dir / f"manifest_{encoding}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if failures:
        pd.DataFrame(failures).to_csv(output_dir / f"failures_{encoding}.csv", index=False)
    if not all_metrics:
        raise RuntimeError("No metrics were generated")
    logging.info("Wrote %s (%d rows)", metrics_path, len(all_metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", required=True, choices=("one_hot", "target_encoding", "target_encoding_individual", "no_encoding"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--mask-number", type=int, default=1)
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    run_encoding(args.encoding, args.data_dir, args.mask_dir, args.output_dir,
                 args.years, args.targets, args.methods, args.mask_number)


if __name__ == "__main__":
    main()
