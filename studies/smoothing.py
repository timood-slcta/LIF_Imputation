"""Error as a function of the smoothing strength k of the hierarchical target encoding."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config
from src.data import load_year
from src.encoding import hierarchical_target_encoding, make_features
from src.methods import impute_target
from src.metrics import score

STRENGTHS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
LOCAL = "local hierarchy alone"


def run_year(year: int, masks: list[int]) -> pd.DataFrame:
    frame, _ = load_year(year, config.DEFAULT_DATA_DIR, config.RANDOM_MASK_DIR)
    rows = []
    for mask_number in masks:
        mask_col = f"is_ref_{mask_number}"
        masked = frame[mask_col].eq(0)
        for target in config.TARGETS:
            y = pd.to_numeric(frame[target], errors="coerce")
            for k in STRENGTHS:
                config.TARGET_ENCODING_SMOOTHING = k
                local = hierarchical_target_encoding(
                    frame, y, ~masked, config.TARGET_ENCODING_GROUPS[0], "local")
                X = make_features(frame, target, mask_col, "target_encoding")
                predictions = {LOCAL: local.to_numpy(float)}
                for method in ("iterative_ridge", "iterative_dt"):
                    predictions[method] = impute_target(X, y.mask(masked), method)
                for method, prediction in predictions.items():
                    rows.append({"year": year, "mask": mask_number, "target": target, "k": k,
                                 "method": method,
                                 **score(y.to_numpy(float), prediction, masked.to_numpy())})
    return pd.DataFrame(rows)


def plot(data: pd.DataFrame, path) -> None:
    keys = ["year", "mask", "target", "method"]
    base = data[data.k == 0].set_index(keys).MAE
    data = data.join(base.rename("base"), on=keys)
    data["change"] = (data.MAE / data.base - 1) * 100
    data["strength"] = data.k.map("{:g}".format)
    sns.set_theme(style="whitegrid")
    grid = sns.relplot(data=data, x="strength", y="change", hue="method", style="method", col="target",
                       row="year", kind="line", markers=True, errorbar="sd", height=3.3, aspect=1.2,
                       facet_kws={"sharey": False})
    grid.set_axis_labels("smoothing strength k", "MAE change vs k = 0 (%)")
    for ax in grid.axes.flat:
        ax.axhline(0, color="black", linewidth=1)
    grid.figure.suptitle("Smoothing the hierarchical target encoding (negative = better)", y=1.02)
    grid.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=[2005, 2006])
    parser.add_argument("--masks", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    out = config.ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for year in args.years:
        cache = out / f"smoothing_{year}.csv"
        if not cache.exists():  # delete the file to recompute
            run_year(year, args.masks).to_csv(cache, index=False)
        parts.append(pd.read_csv(cache))
    plot(pd.concat(parts, ignore_index=True), config.ROOT / "docs" / "smoothing_mae.png")


if __name__ == "__main__":
    main()
