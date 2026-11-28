#!/usr/bin/env python3
"""Check portable interfaces and reproduce retained numerical reference results.

No training, target generation, or forward PDE integration is performed.
The checks compare output with the retained release results.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(script: str, *arguments: str) -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    result = subprocess.run([sys.executable, str(ROOT / script), *arguments],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(f"{script} failed:\n{result.stdout}\n{result.stderr}")


def compare(actual, expected, location: str = "root") -> int:
    if isinstance(expected, dict):
        assert set(actual) == set(expected), f"Different keys at {location}"
        return sum(compare(actual[k], v, f"{location}.{k}") for k, v in expected.items())
    if isinstance(expected, list):
        assert len(actual) == len(expected), f"Different length at {location}"
        return sum(compare(a, e, f"{location}[{i}]")
                   for i, (a, e) in enumerate(zip(actual, expected)))
    if isinstance(expected, bool) or expected is None:
        assert actual == expected, location
        return 0
    try:
        a, e = float(actual), float(expected)
    except (TypeError, ValueError):
        assert actual == expected, f"Different text at {location}"
        return 0
    assert math.isfinite(a) and math.isfinite(e), f"Non-finite value at {location}"
    assert math.isclose(a, e, rel_tol=2e-11, abs_tol=1e-12), f"Numeric mismatch at {location}: {a} != {e}"
    return 1


def main() -> None:
    # Check syntax without creating compiled files or importing optional plotters.
    sources = [p for p in ROOT.rglob("*.py")
               if not any(part in {"build", "runs", ".venv", "__pycache__"} for part in p.relative_to(ROOT).parts)]
    for path in sources:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    inputs = ROOT / "verification_diagnostics/inputs"
    provenance = json.loads((inputs / "provenance.json").read_text())
    for name, record in provenance["input_files"].items():
        assert digest(inputs / name) == record["sha256"], f"Input changed: {name}"

    protected = [p for folder in (
        "archive_inputs", "gas_proposal", "verification_diagnostics/inputs",
        "verification_diagnostics/results", "visualization/data", "tables/data",
        "reference/tables", "material_extension/results",
    ) for p in (ROOT / folder).rglob("*") if p.is_file()]
    before = {p: digest(p) for p in protected}

    interfaces = (
        "reproduce_campaign.py", "code/run_extension.py", "code/fem_case_worker.py",
        "material_extension/run_material_transfer.py", "scripts/reproduce.py",
        "analysis/analyze_campaign.py", "analysis/derived_quantities.py",
        "analysis/refinement_metric_sensitivity.py",
    )
    for script in interfaces:
        run(script, "--help")

    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    comparisons = 0
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=build) as tmp:
        out = Path(tmp)
        run("scripts/reproduce.py", "diagnostics", "--output", str(out))
        references = ROOT / "verification_diagnostics/results"
        actual = out / "diagnostics"
        for expected_path in sorted(references.glob("*.csv")):
            with expected_path.open(newline="") as handle:
                expected_rows = list(csv.DictReader(handle))
            with (actual / expected_path.name).open(newline="") as handle:
                actual_rows = list(csv.DictReader(handle))
            comparisons += compare(actual_rows, expected_rows, expected_path.name)
        comparisons += compare(json.loads((actual / "summary.json").read_text()),
                               json.loads((references / "summary.json").read_text()), "summary")
        paired = json.loads((actual / "paired_baseline_summary.json").read_text())
        paired_ref = json.loads((ROOT / "verification_diagnostics/review3/paired_baseline_summary.json").read_text())
        for key in ("FEM_summary", "per_run", "unchanged_control_baseline"):
            comparisons += compare(paired[key], paired_ref[key], f"paired.{key}")

        run("scripts/reproduce.py", "tables", "--output", str(out))
        fragments = sorted((ROOT / "reference/tables").glob("*.tex"))
        assert len(fragments) == 7
        for reference in fragments:
            assert (out / "tables" / reference.name).read_bytes() == reference.read_bytes(), reference.name

    for path, expected_hash in before.items():
        assert digest(path) == expected_hash, f"Reference/input modified: {path.relative_to(ROOT)}"
    report = {
        "passed": True,
        "python": sys.version.split()[0],
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "python_sources_parsed": len(sources),
        "command_interfaces_checked": len(interfaces),
        "numeric_reference_comparisons": comparisons,
        "tables_byte_identical": 7,
        "input_and_reference_files_preserved": len(before),
        "new_training_runs": 0,
        "new_forward_PDE_solves": 0,
    }
    (build / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
