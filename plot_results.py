"""Create the MAE/RMSE and prediction/residual figures from benchmark CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
ENCODINGS = ("target_encoding", "target_encoding_individual", "one_hot", "no_encoding", "independent")
LABELS = {
    "target_encoding": "Hierarchical Target Encoding",
    "target_encoding_individual": "Individual Target Encoding",
    "one_hot": "One Hot Encoding",
    "no_encoding": "No Encoding (categoricals dropped)",
    "independent": "Independent of encoding",
}
COMPARISON_ENCODINGS = (
    "target_encoding", "target_encoding_individual", "one_hot", "no_encoding", "independent"
)
ENCODING_COMPARISON_EXCLUDED_METHODS = {"mean", "median", "most_frequent"}


def make_reference_style_plots(target: str, group: pd.DataFrame, predictions: pd.DataFrame,
                               target_dir: Path) -> None:
    """Create cross-encoding error, imputation-distribution, and residual views."""
    encodings = [e for e in COMPARISON_ENCODINGS if e in group["encoding"].unique()]
    if not encodings:
        return
    comparison_group = group[group["encoding"].isin(encodings)
                             & ~group["method"].isin(ENCODING_COMPARISON_EXCLUDED_METHODS)]
    method_order = (comparison_group.groupby("method")["RMSE"]
                    .mean().sort_values().index.tolist())
    colors = {"target_encoding": "#69b3a2", "target_encoding_individual": "#e6bd55",
              "one_hot": "#e89070", "no_encoding": "#8999bd", "independent": "#b38ac4"}
    short_names = {
        "te_npp_ess_dimess_2": "TE: npp/ess/dimess",
        "te_ser_86_pro_psg_pro_nm_espar_esspre_fr_esspre_lib_ori_dimess_2": "TE: forest groups",
        "nearest_tree": "Nearest tree",
        "rule_of_three_c13": "Rule of three (c13)",
    }
    plot_group = comparison_group.copy()
    plot_group["method_label"] = plot_group["method"].map(lambda value: short_names.get(value, value))
    method_labels = [short_names.get(value, value) for value in method_order]
    legend_labels = [LABELS.get(e, e) for e in encodings]
    for metric, title in (("RMSE", "Root Mean Squared Error (RMSE)"),
                          ("MAE", "Mean Absolute Error (MAE)")):
        height = 10 if metric == "MAE" else 7
        fig, ax = plt.subplots(figsize=(max(14, len(method_order) * 0.85), height), dpi=180)
        sns.boxplot(data=plot_group, x="method_label", y=metric,
                    hue="encoding", order=method_labels, hue_order=encodings,
                    palette=colors, showfliers=False, ax=ax)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Imputation method")
        ax.set_ylabel(f"{metric} (m)")
        ax.tick_params(axis="x", rotation=40, labelsize=9)
        ax.get_legend().remove()
        fig.suptitle(f"{target}: encoding comparison — {metric}", fontsize=18, fontweight="bold")
        handles, _ = ax.get_legend_handles_labels()
        fig.legend(handles[:len(encodings)], legend_labels, title="Stratégie d’encodage",
               loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=len(encodings), frameon=True)
        fig.subplots_adjust(top=0.88, bottom=0.24, left=0.07, right=0.99)
        fig.savefig(target_dir / f"encoding_comparison_{metric}.png", bbox_inches="tight")
        plt.close(fig)

    selected_years = sorted(int(year) for year in predictions["year"].dropna().unique())
    ranked_methods = (group[group["encoding"].isin(encodings) & group["year"].isin(selected_years)]
                      .groupby("method")["RMSE"].mean().sort_values().head(6).index.tolist())
    pred = predictions[predictions["encoding"].isin(encodings)
                       & predictions["method"].isin(ranked_methods)
                       & predictions["year"].isin(selected_years)]
    if pred.empty:
        return
    ncols = len(encodings)
    year_label = f"{selected_years[0]}–{selected_years[-1]}" if selected_years else "years unavailable"
    fig, axes = plt.subplots(len(ranked_methods), ncols, figsize=(5.4 * ncols, 3.8 * len(ranked_methods)),
                             dpi=180, squeeze=False)
    for row, method in enumerate(ranked_methods):
        for col, encoding in enumerate(encodings):
            ax = axes[row, col]
            part = pred[(pred["method"] == method) & (pred["encoding"] == encoding)]
            true = part["y_true"].dropna()
            imputed = part["y_pred"].dropna()
            if len(true) > 1 and true.nunique() > 1:
                sns.kdeplot(x=true, ax=ax, label="True value", color="#2878b5", linewidth=2)
            if len(imputed) > 1 and imputed.nunique() > 1:
                sns.kdeplot(x=imputed, ax=ax, label="Imputed value", color="#d62728", linestyle="--", linewidth=2)
            error = part["y_pred"] - part["y_true"]
            ax.text(0.03, 0.96, f"MAE: {error.abs().mean():.2f}\nRMSE: {(error.pow(2).mean())**0.5:.2f}",
                    transform=ax.transAxes, va="top", fontweight="bold")
            ax.set_title(f"{method} | {LABELS.get(encoding, encoding)}")
            ax.set_xlabel("Target value (m)")
            ax.set_ylabel("Density")
            if row == 0 and col == 0:
                handles, labels = ax.get_legend_handles_labels()
                if ax.get_legend():
                    ax.get_legend().remove()
    fig.suptitle(f"{target}: imputation distributions — top 6 methods × encodings ({year_label})", fontsize=17, fontweight="bold")
    fig.legend(handles, labels, title="Valeurs", loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(target_dir / "top3_imputation_distributions_by_encoding.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(len(ranked_methods), ncols, figsize=(5.4 * ncols, 3.8 * len(ranked_methods)),
                             dpi=180, squeeze=False)
    for row, method in enumerate(ranked_methods):
        for col, encoding in enumerate(encodings):
            ax = axes[row, col]
            part = pred[(pred["method"] == method) & (pred["encoding"] == encoding)]
            if len(part) > 15000:
                part = part.sample(15000, random_state=42)
            residual = part["y_pred"] - part["y_true"]
            ax.scatter(part["y_true"], residual, s=5, alpha=0.2, c="#5d3a78", rasterized=True)
            ax.axhline(0, color="red", linestyle="--", linewidth=1)
            ax.axhline(residual.mean(), color="black", linestyle=":", linewidth=1.2)
            ax.text(0.03, 0.96, f"MAE: {residual.abs().mean():.2f}\nBias: {residual.mean():.2f}",
                    transform=ax.transAxes, va="top", fontweight="bold")
            ax.set_title(f"{method} | {LABELS.get(encoding, encoding)}")
            ax.set_xlabel("True value (m)")
            ax.set_ylabel("Residual (pred − true)")
    fig.suptitle(f"{target}: residual diagnostics — top 6 methods × encodings ({year_label})", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(target_dir / "top3_residuals_by_encoding.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    metric_frames = []
    for encoding in ENCODINGS:
        path = (args.results_dir / "metrics_target_rules.csv" if encoding == "independent"
                else args.results_dir / f"metrics_{encoding}.csv")
        if path.exists():
            frame = pd.read_csv(path)
            if not frame.empty:
                metric_frames.append(frame)
    if not metric_frames:
        raise FileNotFoundError(f"No metrics CSVs found in {args.results_dir}; run all three pipelines first")
    metrics = pd.concat(metric_frames, ignore_index=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    for target, group in metrics.groupby("target"):
        target_dir = args.figures_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        # Per-year MAE/RMSE lines make missing years and encoding differences visible.
        for metric in ("MAE", "RMSE"):
            fig, ax = plt.subplots(figsize=(13, 7), dpi=180)
            sns.lineplot(data=group, x="year", y=metric, hue="encoding", style="method",
                         markers=True, dashes=False, estimator=None, ax=ax)
            ax.set_title(f"{target}: {metric} par année")
            ax.set_xticks(sorted(group["year"].unique()))
            ax.set_ylabel(metric)
            fig.tight_layout()
            fig.savefig(target_dir / f"{metric.lower()}_by_year.png", bbox_inches="tight")
            plt.close(fig)

        pred_parts = []
        for encoding in ENCODINGS:
            for path in (args.results_dir / "predictions" / encoding / target).glob("predictions_*.csv"):
                frame = pd.read_csv(path)
                for method in [c for c in frame.columns if c not in {"npp", "a", "year", "target", "mask_col", "is_imputed", "y_true"}]:
                    scored = frame.loc[frame["is_imputed"].astype(bool) & frame["y_true"].notna() & frame[method].notna(),
                                       ["year", "y_true", method]].copy()
                    scored["y_pred"] = scored.pop(method)
                    scored["residual"] = scored["y_pred"] - scored["y_true"]
                    scored["encoding"] = encoding
                    scored["method"] = method
                    pred_parts.append(scored)
        if pred_parts:
            predictions = pd.concat(pred_parts, ignore_index=True)
            make_reference_style_plots(target, group, predictions, target_dir)
            # Select the best methods across all years for global diagnostics.
            selected_years = sorted(int(year) for year in predictions["year"].dropna().unique())
            plot_encodings = [e for e in COMPARISON_ENCODINGS if e in predictions["encoding"].unique()]
            ranked_methods = (metrics[(metrics["target"] == target)
                                      & metrics["encoding"].isin(plot_encodings)
                                      & metrics["year"].isin(selected_years)]
                              .groupby("method")["RMSE"].mean().sort_values().head(6).index.tolist())
            ranked = [(e, m) for m in ranked_methods for e in plot_encodings]
            pair_index = pd.MultiIndex.from_frame(predictions[["encoding", "method"]])
            chosen = predictions[pair_index.isin(ranked) & predictions["year"].isin(selected_years)].copy()
            if chosen.empty:
                continue
            chosen["series"] = chosen["encoding"].map(LABELS) + " · " + chosen["method"].astype(str)
            chosen = pd.concat(
                [part.sample(n=min(5000, len(part)), random_state=42)
                 for _, part in chosen.groupby("series", sort=False)],
                ignore_index=True,
            )

            def density_grid(data: pd.DataFrame, value: str, title: str, filename: str) -> None:
                keys = data["series"].drop_duplicates().tolist()[:9]
                fig, axes = plt.subplots(3, 3, figsize=(15, 11), dpi=160)
                for ax, key in zip(axes.flat, keys):
                    sample = data.loc[data["series"] == key, value].dropna()
                    if len(sample) > 1 and sample.nunique() > 1:
                        sns.kdeplot(x=sample, fill=True, ax=ax, warn_singular=False)
                    else:
                        ax.hist(sample, bins=25, density=True, alpha=0.7)
                    ax.set_title(key, fontsize=9)
                    ax.set_xlabel(value)
                    ax.set_ylabel("Densité")
                for ax in axes.flat[len(keys):]:
                    ax.set_visible(False)
                fig.suptitle(title, y=1.01)
                fig.tight_layout()
                fig.savefig(target_dir / filename, bbox_inches="tight")
                plt.close(fig)

            density_grid(chosen, "y_pred", f"{target}: distributions des prédictions", "grid_3x3_kde_global.png")
            density_grid(chosen, "residual", f"{target}: distributions des résidus", "grid_3x3_kde_residuals_global.png")
            fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
            scatter_data = chosen.sample(n=min(20000, len(chosen)), random_state=42)
            sns.scatterplot(data=scatter_data, x="y_true", y="y_pred", hue="series", alpha=0.3, s=12, ax=ax)
            handles, labels = ax.get_legend_handles_labels()
            if ax.get_legend():
                ax.get_legend().remove()
            low = min(chosen["y_true"].min(), chosen["y_pred"].min())
            high = max(chosen["y_true"].max(), chosen["y_pred"].max())
            ax.plot([low, high], [low, high], linestyle="--", color="black", linewidth=1)
            ax.set_title(f"{target}: valeurs prédites vs valeurs réelles")
            fig.legend(handles, labels, title="Méthodes et encodages", loc="lower center",
                       bbox_to_anchor=(0.5, 0.01), ncol=min(3, len(labels)), frameon=True)
            fig.tight_layout(rect=(0, 0.12, 1, 0.95))
            fig.savefig(target_dir / "prediction_scatter_global.png", bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    main()
