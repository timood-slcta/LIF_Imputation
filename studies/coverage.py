"""At which level of each hierarchy does a masked tree find its first reference trees?"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from src.data import load_year
from src.encoding import hierarchical_target_encoding


def main() -> None:
    rows = []
    for year in config.YEARS:
        frame, _ = load_year(year, config.DEFAULT_DATA_DIR, config.RANDOM_MASK_DIR)
        reference = frame.is_ref_1.eq(1)
        for group in config.TARGET_ENCODING_GROUPS:
            _, level = hierarchical_target_encoding(
                frame, frame.htot, reference, group, "te", 0.0, return_level=True)
            for role, selected in (("masked trees", ~reference), ("reference trees", reference)):
                for value, share in level[selected].value_counts(normalize=True).items():
                    name = " + ".join(group[:value]) if value else "global mean"
                    rows.append({"year": year, "hierarchy": " > ".join(group), "role": role,
                                 "level": value, "name": name, "share": share * 100})
    data = pd.DataFrame(rows)
    data.to_csv(config.ROOT / "results" / "summary" / "coverage.csv", index=False)
    mean = data.groupby(["hierarchy", "role", "level", "name"]).share.sum() / len(config.YEARS)
    hierarchies = [" > ".join(g) for g in config.TARGET_ENCODING_GROUPS]
    fig, axes = plt.subplots(len(hierarchies), 1, figsize=(11, 11),
                             gridspec_kw={"height_ratios": [len(g) + 1 for g in config.TARGET_ENCODING_GROUPS]})
    for ax, hierarchy in zip(axes, hierarchies):
        table = mean.loc[hierarchy].reset_index().pivot_table(
            index=["level", "name"], columns="role", values="share").fillna(0).sort_index(ascending=False)
        table.index = [name for _, name in table.index]
        table.plot.barh(ax=ax, color=["#0072b2", "#e69f00"])
        ax.invert_yaxis()
        ax.set_title(hierarchy.replace(" > ", " → "), fontsize=9)
        ax.set_xlabel("share of trees (%)")
    fig.suptitle("First level with at least one other reference tree (mask 1, mean of 2005-2012)")
    fig.tight_layout()
    fig.savefig(config.ROOT / "docs" / "coverage.png", dpi=150)


if __name__ == "__main__":
    main()
