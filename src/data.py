"""Load one year of data and attach its masks."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import KEYS, TARGETS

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
    for col in (*KEYS, "is_ref_1"):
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
