"""Run target-specific reference-tree rules, independently of encoding."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import DEFAULT_DATA_DIR, DEFAULT_MASK_DIR, ROOT, TARGETS, YEARS, load_year
from target_rules import impute_with_reference_rules


def run(data_dir: Path, mask_dir: Path, output_dir: Path, years: list[int], targets: list[str],
        mask_number: int) -> None:
    mask_col = f"is_ref_{mask_number}"
    metrics: list[dict] = []
    for year in years:
        frame, _ = load_year(year, data_dir, mask_dir)
        for target in targets:
            y = pd.to_numeric(frame[target], errors="coerce")
            mask = pd.to_numeric(frame[mask_col], errors="coerce").fillna(1).astype(int)
            scored = mask.eq(0) & y.notna()
            predictions = impute_with_reference_rules(frame, target, mask_col)
            pred_frame = frame[["npp", "a"]].copy()
            pred_frame["year"] = year
            pred_frame["target"] = target
            pred_frame["mask_col"] = mask_col
            pred_frame["is_imputed"] = mask.eq(0)
            pred_frame["y_true"] = y
            for method, pred in predictions.items():
                pred_frame[method] = pred
                valid = scored.to_numpy() & np.isfinite(pred)
                yt = y.to_numpy(dtype=float, na_value=np.nan)[valid]
                yp = pred[valid]
                if not len(yt):
                    logging.warning("No valid reference-rule predictions: %s %s %s", year, target, method)
                    continue
                total = float(yt.sum())
                metrics.append({
                    "year": year, "encoding": "independent", "target": target,
                    "mask": mask_col, "method": method, "n": len(yt),
                    "MAE": float(np.mean(np.abs(yt - yp))),
                    "RMSE": float(np.sqrt(np.mean((yt - yp) ** 2))),
                    "RTE_pct": float((yp.sum() - total) / total * 100) if total else np.nan,
                    "CAE": float(np.sum(np.abs(yt - yp))), "seconds": np.nan,
                })
            out_dir = output_dir / "predictions" / "independent" / target
            out_dir.mkdir(parents=True, exist_ok=True)
            pred_frame.to_csv(out_dir / f"predictions_{year}.csv", index=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metrics_target_rules.csv"
    pd.DataFrame(metrics).to_csv(path, index=False)
    logging.info("Wrote %s (%d rows)", path, len(metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--mask-number", type=int, default=1, choices=range(1, 7))
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    run(args.data_dir, args.mask_dir, args.output_dir, args.years, args.targets, args.mask_number)


if __name__ == "__main__":
    main()
