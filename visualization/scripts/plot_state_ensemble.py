#!/usr/bin/env python3
"""Replot the existing A/B complete-state metrics without new PDE calculations.

Every marker is one archived initialization. Black summaries reproduce the
existing run-level mean and sample SD; they are not confidence intervals.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


VARIABLES = ("density", "velocity", "temperature")
REGIONS = ("all", "left_core", "right_core")
CASES = ("A", "B")
COLORS = {"density": "#16803b", "velocity": "#d62728", "temperature": "#185adb"}
LABELS = {"density": r"Density $\rho$", "velocity": r"Velocity $u$", "temperature": r"Temperature $T$"}
TITLES = {"all": "Full domain", "left_core": "Left wall core", "right_core": "Right wall core"}
EXPECTED_SEEDS = list(range(150001, 160001, 1000))
CAPTION = (
    "Complete-state PINN–FEM agreement for the two principal targets. "
    "Rows show density, velocity, and temperature; columns show the full "
    "space–time domain, the left core x < 8 ell_L, and the right core "
    "1 − x < 8 ell_R, where ell_L = 2.402943130437406e−8 and "
    "ell_R = 6.770713038532898e−8 are the stationary reference decay lengths. "
    "Each colored point is one of the ten training initializations; filled "
    "and open circles denote A and B. Horizontal offsets separate points "
    "and have no numerical meaning. Black squares and bars show the "
    "arithmetic mean and one sample standard deviation across runs. "
    "The ordinate is 100 times the PINN–FEM RMS discrepancy divided by the "
    "same run’s FEM RMS norm for that field and region. Each regional RMS "
    "uses its own physical quadrature measure. The cores are nested subsets "
    "of the domain; their values are separate local comparisons, not "
    "additive global-error contributions. The vertical scale is shared "
    "across the three columns of each row."
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_figure(source: Path, reference: Path, out_root: Path) -> None:
    rows = read_csv(source)
    reference_rows = read_csv(reference)
    refs = {
        (r["case"], r["variable"], r["region"]): r
        for r in reference_rows
        if r["metric"] == "relative_fem_percent" and r["region"] in REGIONS
    }
    expected_keys = {(c, v, r) for c in CASES for v in VARIABLES for r in REGIONS}
    if set(refs) != expected_keys:
        raise ValueError("Reference summary does not contain exactly the 18 required groups")

    groups = {}
    summaries = []
    point_rows = []
    max_mean_difference = max_sd_difference = max_ratio_difference = 0.0
    # Horizontal separation is wider than the marker diameter even when two
    # runs have nearly identical values, keeping all ten observations visible.
    seed_offsets = np.linspace(-0.29, 0.29, len(EXPECTED_SEEDS))
    for case in CASES:
        for variable in VARIABLES:
            for region in REGIONS:
                group = sorted(
                    (r for r in rows if r["case"] == case and r["variable"] == variable and r["region"] == region),
                    key=lambda r: int(r["seed"]),
                )
                if [int(r["seed"]) for r in group] != EXPECTED_SEEDS:
                    raise ValueError(f"Unexpected or duplicate seeds for {case}/{variable}/{region}")
                values = np.array([float(r["relative_fem_percent"]) for r in group])
                ratios = np.array([100.0 * float(r["rms_error"]) / float(r["fem_rms"]) for r in group])
                if not np.all(np.isfinite(values)) or np.any(values < 0):
                    raise ValueError("Invalid relative RMS metric")
                ratio_diff = float(np.max(np.abs(ratios-values)))
                max_ratio_difference = max(max_ratio_difference, ratio_diff)
                np.testing.assert_allclose(values, ratios, rtol=2e-14, atol=1e-15)
                mean = float(np.mean(values))
                sample_sd = float(np.std(values, ddof=1))
                ref = refs[(case, variable, region)]
                if int(ref["n"]) != 10:
                    raise ValueError("Summary sample size is not 10")
                dm = abs(mean-float(ref["mean"]))
                ds = abs(sample_sd-float(ref["sample_sd"]))
                max_mean_difference = max(max_mean_difference, dm)
                max_sd_difference = max(max_sd_difference, ds)
                np.testing.assert_allclose([mean, sample_sd], [float(ref["mean"]), float(ref["sample_sd"])], rtol=2e-14, atol=1e-15)
                measure_values = {float(r["region_measure"]) for r in group}
                if len(measure_values) != 1:
                    raise ValueError("Region measure changes between runs")
                measure = measure_values.pop()
                groups[(case, variable, region)] = (values, mean, sample_sd)
                summaries.append({"case": case, "variable": variable, "region": region, "n": 10,
                                  "mean_relative_fem_percent": mean, "sample_sd_relative_fem_percent": sample_sd,
                                  "region_measure": measure})
                for offset, row, value in zip(seed_offsets, group, values):
                    point_rows.append({"case": case, "seed": int(row["seed"]), "variable": variable,
                                       "region": region, "relative_fem_percent": float(value),
                                       "rms_error": float(row["rms_error"]), "fem_rms": float(row["fem_rms"]),
                                       "dimensional_unit": row["unit"], "region_measure": measure,
                                       "display_x": CASES.index(case)-0.08+float(offset)})

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.labelsize": 9.5, "axes.titlesize": 10.0,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "legend.fontsize": 9.5, "axes.linewidth": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.15), sharey="row")
    fig.subplots_adjust(left=0.119, right=0.986, top=0.928, bottom=0.124, hspace=0.36, wspace=0.17)
    limits = {}
    for i, variable in enumerate(VARIABLES):
        color = COLORS[variable]
        max_value = max(max(float(np.max(groups[(c, variable, r)][0])), groups[(c, variable, r)][1]+groups[(c, variable, r)][2])
                        for c in CASES for r in REGIONS)
        locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        ticks = locator.tick_values(0, max_value*1.12)
        upper = float(ticks[-1])
        limits[variable] = [0.0, upper]
        for j, region in enumerate(REGIONS):
            ax = axes[i, j]
            ax.set_ylim(0, upper)
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.set_xlim(-0.47, 1.49)
            ax.set_xticks([0, 1], ["A", "B"])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d5d9dd", linewidth=0.55, alpha=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(color)
            ax.spines["bottom"].set_color("#8d949b")
            ax.tick_params(axis="both", length=3, width=0.65)
            ax.tick_params(axis="y", colors="#353535")
            ax.text(0.035, 0.94, f"({chr(97+3*i+j)})", transform=ax.transAxes,
                    ha="left", va="top", fontsize=9.5)
            if i == 0:
                ax.set_title(TITLES[region], pad=10, fontweight="medium")
            if j == 0:
                ax.set_ylabel(LABELS[variable]+"\nRelative RMS (%)", color=color, labelpad=7)
            for k, case in enumerate(CASES):
                values, mean, sample_sd = groups[(case, variable, region)]
                positions = k-0.08+seed_offsets
                ax.scatter(positions, values, s=12.0, marker="o", color=color if case == "A" else "white",
                           edgecolors=color, linewidths=0.7, zorder=3)
                ax.errorbar(k+0.36, mean, yerr=sample_sd, fmt="s", markersize=3.4,
                            color="#151515", ecolor="#151515", elinewidth=1.0, capsize=3.0,
                            capthick=1.0, zorder=4)

    legend_handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor="#666666", markeredgecolor="#666666",
               markersize=4.4, label="A: 10 initializations"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor="#666666",
               markersize=4.4, label="B: 10 initializations"),
        Line2D([], [], marker="s", color="#151515", linewidth=1.0, markersize=3.4,
               label="Mean ± sample SD"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.545, 0.023),
               ncol=3, frameon=False, handlelength=1.35, handletextpad=0.55, columnspacing=1.6)

    figure_dir = out_root/"figures"
    data_dir = out_root/"data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figure_dir/"state_ensemble.pdf"
    png_path = figure_dir/"state_ensemble.png"
    fig.savefig(pdf_path, metadata={"Title": "Complete-state verification across ten initializations", "Author": "", "Subject": CAPTION})
    fig.savefig(png_path, dpi=240)
    plt.close(fig)
    data_path = data_dir/"state_ensemble_points.csv"
    with data_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(point_rows[0]))
        writer.writeheader()
        writer.writerows(point_rows)
    manifest = {
        "figure": "state_ensemble", "caption": CAPTION,
        "source": {"path": str(source), "sha256": sha256(source)},
        "reference_statistics": {"path": str(reference), "sha256": sha256(reference)},
        "metric": "relative_fem_percent; 100*rms_error/fem_rms, separately for each run/field/region",
        "statistical_unit": "one independent training initialization; ten per case",
        "summary": "arithmetic mean and sample standard deviation (ddof=1); no confidence intervals",
        "region_definitions": {"all": "0<x<1, 0<tau<1", "left_core": "x<8*ell_left, 0<tau<1", "right_core": "1-x<8*ell_right, 0<tau<1"},
        "stationary_reference_lengths": {"ell_left": 2.402943130437406e-8, "ell_right": 6.770713038532898e-8},
        "regional_normalization": "Each RMS is divided by its own physical quadrature measure before taking the square root.",
        "region_relationship": "Cores are nested subsets of the full domain; panels are separate comparisons, not additive contributions.",
        "seeds": EXPECTED_SEEDS, "point_count": len(point_rows), "group_count": len(summaries),
        "display": {"width_inches": 7.1, "height_inches": 6.15, "body_font_pt": 9.5, "tick_font_pt": 9.0,
                    "palette_source": "high_re_fast_solver/high_re_plotting_v11.py FIELD_COLORS",
                    "field_colors": COLORS, "row_shared_y_limits": limits,
                    "point_offsets": "Equally spaced by ascending seed; display-only, no RNG or data selection",
                    "summary_x_offset": 0.36},
        "checks": {"max_mean_abs_difference_from_existing_statistics": max_mean_difference,
                   "max_sample_sd_abs_difference_from_existing_statistics": max_sd_difference,
                   "max_relative_metric_reconstruction_abs_difference": max_ratio_difference,
                   "all_groups_exactly_ten_prespecified_seeds": True},
        "summaries": summaries,
        "artifacts": {"pdf_sha256": sha256(pdf_path), "png_sha256": sha256(png_path), "points_csv_sha256": sha256(data_path)},
    }
    (data_dir/"state_ensemble_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"points": len(point_rows), "groups": len(summaries), "checks": manifest["checks"], "limits": limits}, indent=2))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root/"data/full_state_per_run.csv")
    parser.add_argument("--reference", type=Path, default=root/"data/full_state_group_statistics.csv")
    parser.add_argument("--output", type=Path, default=root.parent/"build",
                        help="Render root; figures go to OUTPUT/figures (default: repository build/)")
    args = parser.parse_args()
    make_figure(args.source.resolve(), args.reference.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
