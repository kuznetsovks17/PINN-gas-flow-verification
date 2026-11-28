#!/usr/bin/env python3
"""Reproduce compact diagnostics, manuscript tables, and figures from saved inputs.

This wrapper never starts inverse training or a forward PDE solve.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN_FIGURES = (
    "verification_points", "desired_temperatures", "state_ensemble",
    "state_profiles_A", "state_profiles_B", "recovered_controls",
    "training_and_tracking", "boundary_velocity_changes",
)


def run(script: str, arguments: list[str], output: Path, label: str) -> None:
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{label}.log"
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(output / ".matplotlib")
    command = [sys.executable, str(ROOT / script), *arguments]
    print(f"Running {script}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=ROOT, env=env,
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
        raise RuntimeError(f"{script} failed; full log: {log}")


def diagnostics(output: Path) -> None:
    destination = output / "diagnostics"
    if (destination / "summary.json").exists():
        raise FileExistsError(
            f"Completed diagnostics already exist in {destination}. "
            "Choose a fresh --output directory."
        )
    run("verification_diagnostics/analyze_saved_data.py",
        ["--output", str(destination)], output, "diagnostics")
    run("verification_diagnostics/review3/reproduce_paired_baseline.py",
        ["--input", str(destination / "paired_response_per_run.csv"),
         "--output", str(destination / "paired_baseline_summary.json")],
        output, "paired_baseline")


def tables(output: Path) -> None:
    for name in ("format_tables", "format_diagnostic_table", "format_material_table"):
        run(f"tables/{name}.py", ["--output", str(output / "tables")], output, name)


def figures(output: Path) -> None:
    # The diagnostic plotter replaces the earlier editorial control figure
    # with the retained generating-reference comparison. Keep it last.
    scripts = (
        "visualization/scripts/plot_editorial_figures.py",
        "visualization/scripts/plot_state_profiles.py",
        "visualization/scripts/plot_state_ensemble.py",
        "visualization/scripts/plot_verification_points.py",
        "verification_diagnostics/visuals/plot_verification_diagnostics.py",
    )
    for script in scripts:
        run(script, ["--output", str(output)], output, Path(script).stem)
    expected = (*MAIN_FIGURES, "initial_controls_wall_cores")
    missing = [name for name in expected if not (output / "figures" / f"{name}.pdf").is_file()]
    if missing:
        raise RuntimeError(f"Missing expected figure PDFs: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("diagnostics", "tables", "figures", "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "build",
                        help="Output root; diagnostics require a fresh destination")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    # Protect shipped sources and reference results against an accidental path.
    protected = [ROOT / name for name in (
        "code", "archive_inputs", "verification_diagnostics", "visualization",
        "tables", "reference", "material_extension", "gas_proposal", "analysis",
    )]
    if output == ROOT or any(output == p or p in output.parents for p in protected):
        parser.error("Choose build/, runs/, or an external output directory, not a source/data directory.")
    output.mkdir(parents=True, exist_ok=True)
    for name, action in (("diagnostics", diagnostics), ("tables", tables), ("figures", figures)):
        if args.workflow in (name, "all"):
            action(output)
    print(f"Completed {args.workflow}: {output}")
    print("No training or forward PDE solve was run.")


if __name__ == "__main__":
    main()
