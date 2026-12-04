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


def say(message: str) -> None:
    """Progress line with the clock time, shown immediately."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"


def run(args: argparse.Namespace) -> None:
    runs = args.output_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    failures = []
    began = time.perf_counter()
    constants = [m for m in args.methods if m in CONSTANT_METHODS]
    others = [m for m in args.methods if m not in CONSTANT_METHODS]
    blocks = len(args.years) * len(args.masks) * len(args.targets)
    block = 0
    say(f"{blocks} blocks (year x mask x target), {len(constants) + len(args.encodings) * len(others)} "
        f"model runs per block{' + reference rules' if args.rules else ''}")
    for year in args.years:
        say(f"Loading year {year}...")
        frame, _ = load_year(year, args.data_dir, args.mask_dir)
        for mask_number in args.masks:
            mask_col = f"is_ref_{mask_number}"
            for target in args.targets:
                subset = frame[pd.to_numeric(frame[target], errors="coerce").notna()].reset_index(drop=True)
                y = pd.to_numeric(subset[target], errors="coerce")
                masked = pd.to_numeric(subset[mask_col], errors="coerce").eq(0)

                block += 1
                say(f"Block {block}/{blocks}: year {year}, mask {mask_number}, target {target} "
                    f"({int(masked.sum())} trees to impute, elapsed {duration(time.perf_counter() - began)})")
                done = 0
                total = len(constants) + len(args.encodings) * len(others)

                def record(encoding, method, predict, counted=True):
                    nonlocal done
                    done += counted
                    label = f"  {f'{done}/{total}' if counted else 'rule':>7}  {encoding} | {method}"
                    path = runs / f"{year}_m{mask_number}_{target}_{encoding}_{method}.csv"
                    if path.exists():
                        say(f"{label}: already done, skipped")
                        return
                    say(f"{label}: running...")
                    started = time.perf_counter()
                    try:
                        prediction = predict()
                        result = score(y.to_numpy(float), prediction, masked.to_numpy())
                    except Exception as error:  # keep going, but report
                        logging.exception("Failed: %s", path.stem)
                        failures.append({"run": path.stem, "error": f"{type(error).__name__}: {error}"})
                        say(f"{label}: FAILED ({type(error).__name__}: {error})")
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
                    say(f"{label}: MAE {row['MAE']:.4g} in {row['seconds']:.1f}s")

                if args.rules:
                    say("  Computing reference rules...")
                    rules = impute_with_reference_rules(subset, target, mask_col)
                    for method, prediction in rules.items():
                        record("independent", method, lambda p=prediction: p, counted=False)
                for method in constants:
                    record("independent", method,
                           lambda: impute_target(subset[[]], y.mask(masked), method))
                for encoding in args.encodings:
                    X = None
                    for method in others:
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
    say(f"Finished in {duration(time.perf_counter() - began)}: {len(files)} results in "
        f"{args.output_dir}, {len(failures)} failures")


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
