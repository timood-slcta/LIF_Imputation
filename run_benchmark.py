"""Single entry point: run any combination of years, masks, targets, encodings and methods.

Each combination is written to its own small CSV; existing ones are skipped, so an
interrupted run can simply be restarted. Delete the output folder after changing code.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from config import DEFAULT_DATA_DIR, DEFAULT_METHODS, ENCODINGS, RANDOM_MASK_DIR, ROOT, TARGETS, YEARS
from src.data import load_year
from src.encoding import make_features
from src.methods import impute_target
from src.metrics import score
from src.rules import impute_with_reference_rules

CONSTANT_METHODS = ("mean", "median", "most_frequent")  # use no predictor: run once


def run(args: argparse.Namespace) -> None:
    runs = args.output_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    failures = []
    for year in args.years:
        frame, _ = load_year(year, args.data_dir, args.mask_dir)
        for mask_number in args.masks:
            mask_col = f"is_ref_{mask_number}"
            for target in args.targets:
                subset = frame[pd.to_numeric(frame[target], errors="coerce").notna()].reset_index(drop=True)
                y = pd.to_numeric(subset[target], errors="coerce")
                masked = pd.to_numeric(subset[mask_col], errors="coerce").eq(0)

                def record(encoding, method, predict):
                    path = runs / f"{year}_m{mask_number}_{target}_{encoding}_{method}.csv"
                    if path.exists():
                        return
                    started = time.perf_counter()
                    try:
                        prediction = predict()
                        result = score(y.to_numpy(float), prediction, masked.to_numpy())
                    except Exception as error:  # keep going, but report
                        logging.exception("Failed: %s", path.stem)
                        failures.append({"run": path.stem, "error": f"{type(error).__name__}: {error}"})
                        return
                    row = {"year": year, "mask": mask_number, "target": target, "encoding": encoding,
                           "method": method, **result, "seconds": time.perf_counter() - started}
                    # keep masked trees only, for distribution and residual figures
                    saved = args.output_dir / "predictions" / f"{path.stem}.csv.gz"
                    saved.parent.mkdir(exist_ok=True)
                    selected = masked.to_numpy()
                    pd.DataFrame({"y_true": y.to_numpy(float)[selected],
                                  "y_pred": prediction[selected]}).to_csv(saved, index=False)
                    pd.DataFrame([row]).to_csv(path, index=False)

                if args.rules:
                    rules = impute_with_reference_rules(subset, target, mask_col)
                    for method, prediction in rules.items():
                        record("independent", method, lambda p=prediction: p)
                for method in [m for m in args.methods if m in CONSTANT_METHODS]:
                    record("independent", method,
                           lambda: impute_target(subset[[]], y.mask(masked), method))
                for encoding in args.encodings:
                    X = None
                    for method in [m for m in args.methods if m not in CONSTANT_METHODS]:
                        def predict():
                            nonlocal X
                            if X is None:
                                X = make_features(subset, target, mask_col, encoding)
                            return impute_target(X, y.mask(masked), method)
                        record(encoding, method, predict)

    files = sorted(runs.glob("*.csv"))
    if files:
        pd.concat(map(pd.read_csv, files)).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(failures, columns=["run", "error"]).to_csv(args.output_dir / "failures.csv", index=False)
    logging.warning("%d results in %s, %d failures", len(files), args.output_dir, len(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    parser.add_argument("--masks", nargs="+", type=int, default=[1])
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--encodings", nargs="*", choices=ENCODINGS, default=list(ENCODINGS))
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    parser.add_argument("--no-rules", dest="rules", action="store_false")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mask-dir", type=Path, default=RANDOM_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "benchmark")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
