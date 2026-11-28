#!/usr/bin/env python3
"""Compare saved FEM paired responses with unchanged controls; standard library only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[1]
DEFAULT_INPUT = HERE.parent / "results" / "paired_response_per_run.csv"
DEFAULT_OUTPUT = PACKAGE_ROOT / "build" / "paired_baseline_summary.json"


def package_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PACKAGE_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def analyze(input_path: Path) -> dict:
    raw = input_path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    required = {"seed", "solver", "target_increment_RMS_K", "pattern_error_RMS_K", "eta"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("The input does not contain the required paired-response fields.")
    all_rows = list(reader)
    rows = sorted((row for row in all_rows if row["solver"] == "FEM"),
                  key=lambda row: int(row["seed"]))
    if len(rows) != 10 or len({row["seed"] for row in rows}) != 10:
        raise ValueError("This released comparison requires ten distinct FEM seed pairs.")

    target_rms = float(rows[0]["target_increment_RMS_K"])
    if not math.isfinite(target_rms) or target_rms <= 0:
        raise ValueError("The target-increment RMS must be finite and positive.")

    per_run = []
    for row in rows:
        eta = float(row["eta"])
        pattern_error = float(row["pattern_error_RMS_K"])
        row_target = float(row["target_increment_RMS_K"])
        if not all(math.isfinite(value) for value in (eta, pattern_error, row_target)):
            raise ValueError("Nonfinite value in paired-response input.")
        if eta < 0 or pattern_error < 0:
            raise ValueError("RMS discrepancies must be nonnegative.")
        if not math.isclose(row_target, target_rms, rel_tol=1e-13, abs_tol=0):
            raise ValueError("The paired runs do not have a common requested increment.")
        if not math.isclose(eta, pattern_error / row_target, rel_tol=1e-13, abs_tol=1e-14):
            raise ValueError("Stored eta disagrees with its dimensional RMS definition.")
        outcome = "improved" if eta < 1 else "worsened" if eta > 1 else "equal"
        per_run.append({
            "seed": int(row["seed"]),
            "eta": eta,
            "eta_squared": eta * eta,
            "squared_pattern_error_reduction_percent": 100 * (1 - eta * eta),
            "comparison_with_unchanged_controls": outcome,
        })

    n = len(per_run)
    eta = [row["eta"] for row in per_run]
    mean_eta = math.fsum(eta) / n
    sample_sd_eta = statistics.stdev(eta)
    mean_eta_squared = math.fsum(row["eta_squared"] for row in per_run) / n
    moment_check = mean_eta * mean_eta + (n - 1) / n * sample_sd_eta * sample_sd_eta
    if not math.isclose(mean_eta_squared, moment_check, rel_tol=1e-14, abs_tol=1e-15):
        raise ValueError("The sample-moment identity did not close.")

    categories = ("improved", "equal", "worsened")
    return {
        "analysis": "FEM paired-response comparison with unchanged controls",
        "analysis_version": 1,
        "scope": {
            "operation": "Postprocessing of existing full-precision paired-response records",
            "new_training_runs": 0,
            "new_forward_solves": 0,
        },
        "input": {
            "path": package_relative(input_path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "total_rows": len(all_rows),
            "selected_solver": "FEM",
            "selected_rows": n,
        },
        "unchanged_control_baseline": {
            "reason": "Only the desired target changes; retaining each original control pair leaves its forward temperature unchanged.",
            "response_RMS_K": 0.0,
            "target_increment_RMS_K": target_rms,
            "pattern_error_RMS_K": target_rms,
            "eta": 1.0,
            "eta_squared": 1.0,
        },
        "FEM_summary": {
            "n": n,
            "mean_eta": mean_eta,
            "sample_sd_eta": sample_sd_eta,
            "mean_eta_squared": mean_eta_squared,
            "mean_eta_squared_from_sample_moments": moment_check,
            "mean_squared_pattern_error_reduction_percent": 100 * (1 - mean_eta_squared),
            "counts": {key: sum(row["comparison_with_unchanged_controls"] == key
                                 for row in per_run) for key in categories},
            "seeds_by_outcome": {key: [row["seed"] for row in per_run
                                       if row["comparison_with_unchanged_controls"] == key]
                                 for key in categories},
        },
        "formulas": {
            "eta": "RMS(response increment - target increment) / RMS(target increment)",
            "unchanged_control_eta": "RMS(0 - target increment) / RMS(target increment) = 1",
            "sample_moment_identity": "mean(eta^2) = mean(eta)^2 + (n-1)/n * sample_sd(eta)^2",
            "reduction_percent": "100 * (1 - mean(eta^2))",
        },
        "per_run": per_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = analyze(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    summary = result["FEM_summary"]
    print(f"Saved {args.output}")
    print(f"FEM mean eta^2: {summary['mean_eta_squared']:.16g}")
    print(f"Mean squared pattern-error reduction: "
          f"{summary['mean_squared_pattern_error_reduction_percent']:.16g}%")
    print(f"Counts: {summary['counts']}")


if __name__ == "__main__":
    main()
