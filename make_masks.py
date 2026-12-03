"""Generate reference masks with exactly one complete tree per (npp, ess, dimess_2).

Mask code: 1 = complete (reference) tree, 0 = simplified tree to impute.
A tree alone in its group is therefore always complete.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import (DEFAULT_DATA_DIR, DEFAULT_MASK_DIR, GROUP_COLUMNS, KEYS, ROOT, TARGETS,
                       YEARS, clean_column_names)

DEFAULT_OUTPUT_DIR = ROOT / "data" / "masks_random"


def generate_masks(frame: pd.DataFrame, complete: pd.Series, n_masks: int, seed) -> pd.DataFrame:
    """Return columns is_ref_1..is_ref_n aligned on `frame`.

    `complete` flags trees whose true values are all known; they are preferred
    as references. Within a group, successive masks rotate through a random
    order of these trees, so a reference is only reused once all have served.
    """
    if n_masks < 1:
        raise ValueError("n_masks must be at least 1")
    rng = np.random.default_rng(seed)
    flags = complete.to_numpy(dtype=bool)
    masks = np.zeros((len(frame), n_masks), dtype=np.int8)
    groups = frame.groupby(list(GROUP_COLUMNS), sort=False, dropna=False).indices
    for indices in groups.values():
        candidates = indices[flags[indices]]
        if not len(candidates):
            candidates = indices
        order = rng.permutation(candidates)
        for k in range(n_masks):
            masks[order[k % len(order)], k] = 1
    return pd.DataFrame(masks, index=frame.index, columns=[f"is_ref_{k + 1}" for k in range(n_masks)])


def check_masks(frame: pd.DataFrame, masks: pd.DataFrame) -> None:
    """Fail unless every group has exactly one reference in every mask."""
    per_group = masks.groupby([frame[c] for c in GROUP_COLUMNS], dropna=False).sum()
    bad = per_group.ne(1).sum()
    if bad.any():
        raise ValueError(f"Groups without exactly one reference: {bad[bad > 0].to_dict()}")


def build_year(year: int, data_dir: Path, source_dir: Path, output_dir: Path,
               n_masks: int, seed: int) -> None:
    # Predictors (including dimess_2) come from the existing mask table;
    # the complete values come from data/raw/df_YEAR.csv.
    table = clean_column_names(pd.read_csv(source_dir / f"df_{year}_wmask.csv",
                                           dtype=str, keep_default_na=False))
    table = table.drop(columns=[c for c in table.columns if c.startswith("is_ref_")])
    raw = pd.read_csv(data_dir / f"df_{year}.csv", usecols=[*KEYS, *TARGETS],
                      dtype={k: str for k in KEYS})
    joined = table[list(KEYS)].merge(raw, on=list(KEYS), how="left", validate="one_to_one")
    complete = pd.Series(joined[list(TARGETS)].notna().all(axis=1).to_numpy(), index=table.index)
    masks = generate_masks(table, complete, n_masks, [seed, year])
    check_masks(table, masks)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([table, masks], axis=1).to_csv(output_dir / f"df_{year}_wmask.csv", index=False)
    print(f"{year}: {len(table)} arbres, {int(masks.iloc[:, 0].sum())} complets, "
          f"{int((masks.iloc[:, 0] == 0).sum())} à imputer, {n_masks} masques")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    parser.add_argument("--n-masks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if args.n_masks < 6:
        parser.error("--n-masks must be at least 6 (benchmark.py expects is_ref_1..is_ref_6)")
    if args.output_dir.resolve() == args.source_dir.resolve():
        parser.error("--output-dir must differ from --source-dir")
    for year in args.years:
        build_year(year, args.data_dir, args.source_dir, args.output_dir, args.n_masks, args.seed)


if __name__ == "__main__":
    main()
