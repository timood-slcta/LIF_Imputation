"""Figures (in English) from results/<run>/metrics.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import ROOT


LABELS = {"htot": "htot (m)", "ir5": "ir5", "v": "v"}


def best_approaches(part: pd.DataFrame, count: int = 6) -> pd.DataFrame:
    """Lowest mean MAE; approaches giving identical errors are shown once."""
    mean = part.groupby(["method", "encoding"], as_index=False)[["MAE", "RMSE"]].mean()
    mean = mean.sort_values("MAE")
    return mean[~mean.MAE.round(10).duplicated()].head(count)


def load_predictions(results_dir: Path, data: pd.DataFrame, target: str, method: str,
                     encoding: str) -> pd.DataFrame:
    selected = data[(data.target == target) & (data.method == method) & (data.encoding == encoding)]
    paths = [results_dir / "predictions" / f"{r.year}_m{r['mask']}_{target}_{encoding}_{method}.csv.gz"
             for _, r in selected.iterrows()]
    return pd.concat(map(pd.read_csv, paths), ignore_index=True).dropna()


def plot_predictions(results_dir: Path, data: pd.DataFrame, target: str, figures_dir: Path) -> None:
    best = best_approaches(data[data.target == target])
    sets = [load_predictions(results_dir, data, target, r.method, r.encoding) for r in best.itertuples()]
    everything = pd.concat(sets)
    low, high = everything.y_true.quantile([0.005, 0.995])
    residual_limit = (everything.y_pred - everything.y_true).abs().quantile(0.995)
    label = LABELS.get(target, target)
    for kind in ("distribution", "residuals"):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True, squeeze=False)
        for ax, row, values in zip(axes.flat, best.itertuples(), sets):
            if kind == "distribution":
                bins = np.linspace(low, high, 60)
                ax.hist(values.y_true, bins=bins, density=True, alpha=0.45, color="#0072b2", label="true")
                ax.hist(values.y_pred, bins=bins, density=True, histtype="step", linewidth=1.8,
                        color="#d55e00", label="imputed")
                ax.set_xlabel(label)
                ax.set_ylabel("density")
            else:
                residual = values.y_pred - values.y_true
                ax.hexbin(values.y_true, residual, gridsize=55, bins="log", mincnt=1, cmap="viridis",
                          extent=(low, high, -residual_limit, residual_limit))
                ax.axhline(0, color="red", linestyle="--", linewidth=1)
                ax.set_xlabel(f"true {label}")
                ax.set_ylabel("residual (imputed - true)")
                ax.text(0.03, 0.04, f"bias {residual.mean():.3g}", transform=ax.transAxes)
            ax.set_title(f"{row.method} | {row.encoding}\nMAE {row.MAE:.4g}, RMSE {row.RMSE:.4g}", fontsize=10)
        for ax in axes.flat[len(sets):]:
            ax.set_visible(False)
        if kind == "distribution":
            axes[0, 0].legend()
        title = "true vs imputed distributions" if kind == "distribution" else "residuals (log colour scale)"
        fig.suptitle(f"{target}: {title}, best approaches on masked trees (axes show the central 99%)")
        fig.tight_layout()
        fig.savefig(figures_dir / f"{target}_{kind}.png", dpi=140)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "benchmark")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures" / "benchmark")
    args = parser.parse_args()
    data = pd.read_csv(args.results_dir / "metrics.csv")
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    for target, part in data.groupby("target"):
        plot_predictions(args.results_dir, data, target, args.figures_dir)
        for metric in ("MAE", "RMSE"):
            table = part.pivot_table(index="method", columns="encoding", values=metric)
            table = table.loc[table.min(axis=1).sort_values().index]
            fig, ax = plt.subplots(figsize=(11, 0.4 * len(table) + 2))
            # colour is capped so that very poor approaches do not hide the others
            sns.heatmap(table, annot=True, fmt=".4g", cmap="viridis_r", vmax=table.min().min() * 2,
                        ax=ax, cbar_kws={"label": f"mean {metric}"})
            ax.set_title(f"{target}: mean {metric} by method and encoding (lower is better)")
            ax.set_xlabel("")
            ax.set_ylabel("")
            fig.tight_layout()
            fig.savefig(args.figures_dir / f"{target}_{metric.lower()}.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    main()
