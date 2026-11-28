#!/usr/bin/env python3
"""Render the approved control-reference and boundary-change diagnostics.

This script only reads shipped plotting data.  It does not train a model,
evaluate a PDE, regenerate the controls, or compute the reported temporal
quadrature metrics.  The original four control CSV files remain unchanged.

Run from any directory:
    python verification_diagnostics/visuals/plot_verification_diagnostics.py

Boundary curves join 401 equally spaced normalized times.  The shaded bands
are pointwise sample standard deviations over the ten initialization blocks.
The independently supplied temporal RMS metrics use their positive temporal
quadrature and must not be recomputed from the display grid.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(150001, 160001, 1000))
SEED_COLUMNS = [f"seed_{seed}_m_per_s" for seed in SEEDS]
INK = "#20272b"
SEED_COLORS = ["#205B87", "#C96B2C", "#2A7D56", "#9167A2", "#AB4151",
               "#418D9F", "#807B24", "#6E5146", "#CC6C98", "#545E6B"]
VELOCITY_COLOR = "#d62728"
FEM_COLOR = tuple(.58 * np.array(to_rgb(VELOCITY_COLOR)))
FEM_DASH = (0, (4.2, 2.2))
REFERENCE_DASH = (0, (5.3, 2.7))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_record(path: Path, relative_to: Path = ROOT) -> dict:
    return {"path": str(path.relative_to(relative_to)), "sha256": digest(path)}


def figure_style() -> None:
    """Use the accepted Figure 4 font, field color, grid and spine settings."""
    path = ROOT / "visualization/scripts/plot_state_profiles.py"
    spec = importlib.util.spec_from_file_location("jiip_accepted_profile_style", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.style()
    plt.rcParams.update({"axes.formatter.useoffset": False,
                         "legend.handlelength": 2.3,
                         "legend.handletextpad": .55})


def export_figure(fig, name: str, output: Path) -> list[dict]:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    pdf, png = [figures / f"{name}.{extension}" for extension in ("pdf", "png")]
    fig.savefig(pdf, bbox_inches="tight", pad_inches=.045,
                metadata={"CreationDate": None, "ModDate": None,
                          "Title": name.replace("_", " ")})
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=.045)
    plt.close(fig)
    return [file_record(path, relative_to=output) for path in (pdf, png)]


def controls_data(case: str, control: str):
    path = ROOT / f"visualization/data/control_{case}_{control}_pointwise.csv"
    frame = pd.read_csv(path)
    values = frame[SEED_COLUMNS].to_numpy()
    coordinates = frame.coordinate.to_numpy()
    assert len(frame) == (2689 if control == "u0" else 1601)
    assert np.all(np.diff(coordinates) > 0)
    np.testing.assert_allclose(values.mean(axis=1), frame.mean_m_per_s,
                               atol=1e-12, rtol=1e-14)
    np.testing.assert_allclose(values.std(axis=1, ddof=1), frame.sample_sd_m_per_s,
                               atol=1e-12, rtol=1e-11)
    return frame, values, path


def draw_recovered(ax, frame, values, *, inset: bool = False) -> None:
    x = frame.coordinate.to_numpy()
    mean = frame.mean_m_per_s.to_numpy()
    sd = frame.sample_sd_m_per_s.to_numpy()
    ax.fill_between(x, mean-sd, mean+sd, color="#cfd3d6", alpha=.65,
                    zorder=1, linewidth=0)
    for column, color in enumerate(SEED_COLORS):
        ax.plot(x, values[:, column], color=color,
                lw=.75 if inset else .95, alpha=.92, zorder=2)
    ax.plot(x, mean, color=INK, lw=1.15 if inset else 1.65,
            ls="-", zorder=3)
    ax.grid(True)


def controls_legend(fig) -> None:
    fig.legend(handles=[
        Line2D([], [], color=INK, lw=1.65, ls="-", label="Recovered mean"),
        Patch(facecolor="#cfd3d6", alpha=.65, label=r"Mean $\pm$ sample SD"),
        Line2D([], [], color="#111111", lw=1.6, ls=REFERENCE_DASH,
               label="Generating reference (A only)")],
        loc="lower center", bbox_to_anchor=(.5, .155), ncols=3,
        fontsize=8.8, columnspacing=1.35, handlelength=2.4)
    fig.legend(handles=[Line2D([], [], color=color, lw=1.2, label=str(seed))
                        for color, seed in zip(SEED_COLORS, SEEDS)],
        loc="lower center", bbox_to_anchor=(.5, .014), ncols=5,
        title="Initialization seed (same colours in all panels)",
        fontsize=8.8, title_fontsize=9.1, columnspacing=1.6, handlelength=1.6)


def render_controls(output: Path) -> dict:
    reference_path = ROOT / "verification_diagnostics/results/control_A_plot.csv"
    reference = pd.read_csv(reference_path)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.2))
    fig.subplots_adjust(left=.11, right=.985, bottom=.29, top=.94,
                        wspace=.31, hspace=.58)
    sources = [file_record(reference_path)]
    panel_records = []
    for row, case in enumerate("AB"):
        for col, control in enumerate(("u0", "uR")):
            frame, values, path = controls_data(case, control)
            sources.append(file_record(path))
            ax = axes[row, col]
            draw_recovered(ax, frame, values)
            reference_rows = 0
            if case == "A":
                selected = reference[reference.control == control].sort_values("coordinate")
                assert len(selected) == len(frame)
                np.testing.assert_allclose(selected.coordinate, frame.coordinate,
                                           atol=5e-16, rtol=0)
                # The runner reads full-precision exported arrays; the old
                # plotting CSV rounds values at approximately 1e-10 m/s.
                np.testing.assert_allclose(selected[SEED_COLUMNS], values,
                                           atol=2e-10, rtol=0)
                ax.plot(selected.coordinate, selected.true_m_per_s,
                        color="#111111", lw=1.6, ls=REFERENCE_DASH, zorder=4)
                reference_rows = len(selected)
            ax.set_title(f"({chr(97+row*2+col)}) Case {case}: " +
                         ("initial velocity" if col == 0 else "right-boundary velocity"),
                         loc="left")
            ax.set_ylabel(r"Velocity (m s$^{-1}$)")
            ax.set_xlabel(r"Normalized position $x$" if col == 0
                          else r"Normalized time $\tau$")
            ax.set_xlim(-.02, 1.02)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            record = {"case": case, "control": control, "samples_per_run": len(frame),
                      "runs": 10, "reference_samples": reference_rows}
            if (case, control) == ("A", "u0"):
                ax.set_ylim(177.3, 194.2)
                ax.set_yticks([180, 185, 190])
                inset = ax.inset_axes([.025, .64, .245, .30])
                draw_recovered(inset, frame, values, inset=True)
                inset.set_facecolor("white")
                inset.patch.set_alpha(1)
                inset.set_xlim(-.02, 1.02)
                span = float(values.max()-values.min())
                inset.set_ylim(float(values.min())-.07*span,
                               float(values.max())+.07*span)
                inset.set_xticks([0, 1])
                inset.set_yticks([185, 186])
                inset.yaxis.tick_right()
                inset.tick_params(labelsize=7.5, length=2, pad=1.5)
                inset.set_title("Recovered", loc="left", fontsize=7.8, pad=2)
                for spine in inset.spines.values():
                    spine.set_visible(True)
                    spine.set_color("#8a9297")
                    spine.set_linewidth(.55)
                record["inset"] = {"content": "all ten recovered curves, their mean and sample SD",
                                   "reference_omitted": True,
                                   "x_limits": list(inset.get_xlim()),
                                   "y_limits_m_per_s": list(inset.get_ylim())}
            record["x_limits"] = list(ax.get_xlim())
            record["y_limits_m_per_s"] = list(ax.get_ylim())
            panel_records.append(record)
    controls_legend(fig)
    return {"name": "recovered_controls", "sources": sources,
            "panels": panel_records, "outputs": export_figure(fig, "recovered_controls", output),
            "mean": "black solid", "generating_reference": "black long-dashed; Case A only",
            "reference_kind": "known target-generating controls, not an identification requirement",
            "spread": "pointwise sample standard deviation, ddof=1; unchanged source statistics",
            "representation": "straight segments on the unchanged 2689/1601-point control grids"}


def render_boundary_changes(output: Path) -> dict:
    path = ROOT / "verification_diagnostics/results/core_velocity_change_plot.csv"
    frame = pd.read_csv(path)
    assert set(frame.case) == {"A", "B"}
    assert set(frame.side) == {"left", "right"}
    assert set(frame.seed) == set(SEEDS)
    assert len(frame) == 2*2*10*401
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.25))
    fig.subplots_adjust(left=.115, right=.985, top=.855, bottom=.17,
                        wspace=.32, hspace=.62)
    panel_records = []
    for row, case in enumerate("AB"):
        for col, side in enumerate(("left", "right")):
            selected = frame[(frame.case == case) & (frame.side == side)]
            ax = axes[row, col]
            extrema = [0.]
            for name, color, line in [("pinn_change_m_per_s", VELOCITY_COLOR, "-"),
                                      ("fem_change_m_per_s", FEM_COLOR, FEM_DASH)]:
                table = selected.pivot(index="tau", columns="seed", values=name)
                table = table.reindex(columns=SEEDS).sort_index()
                assert table.shape == (401, 10) and table.notna().all().all()
                times = table.index.to_numpy(dtype=float)
                np.testing.assert_allclose(times, np.linspace(0., 1., 401), atol=1e-15, rtol=0)
                values = table.to_numpy()
                mean = values.mean(axis=1)
                sd = values.std(axis=1, ddof=1)
                ax.fill_between(times, mean-sd, mean+sd, color=color,
                                alpha=.14 if name.startswith("pinn") else .11,
                                linewidth=0, zorder=1)
                ax.plot(times, mean, color=color, ls=line,
                        lw=1.7 if name.startswith("pinn") else 1.6,
                        zorder=3 if name.startswith("pinn") else 4)
                extrema.extend([float(np.min(mean-sd)), float(np.max(mean+sd))])
            low, high = min(extrema), max(extrema)
            span = max(high-low, .05)
            ax.set_ylim(low-.07*span, high+.08*span)
            ax.set_xlim(-.02, 1.02)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.axhline(0, color="#707980", lw=.65, zorder=2)
            ax.grid(True)
            ax.set_title(f"({chr(97+row*2+col)}) Case {case}: {side} core", loc="left")
            ax.set_ylabel("Wall-to-core change\n"+r"(m s$^{-1}$)")
            ax.set_xlabel(r"Normalized time $\tau$")
            panel_records.append({"case": case, "side": side, "runs": 10,
                                  "times": 401, "x_limits": list(ax.get_xlim()),
                                  "y_limits_m_per_s": list(ax.get_ylim())})
    fig.legend(handles=[
        Line2D([], [], color=VELOCITY_COLOR, lw=1.7, ls="-", label="PINN mean"),
        Line2D([], [], color=FEM_COLOR, lw=1.6, ls=FEM_DASH, label="FEM mean"),
        Patch(facecolor="#a87e7e", alpha=.27, label=r"Mean $\pm$ sample SD")],
        loc="upper center", bbox_to_anchor=(.53, .975), ncols=3,
        columnspacing=1.5, handlelength=2.5)
    fig.text(.54, .025, "Positive values: velocity increases from the wall to the core edge.",
             ha="center", va="center", fontsize=8.9, color="#39424a")
    return {"name": "boundary_velocity_changes", "sources": [file_record(path)],
            "panels": panel_records, "outputs": export_figure(fig, "boundary_velocity_changes", output),
            "sign": "core-edge velocity minus wall velocity at each wall",
            "units": "m/s", "reference_core_edges": "x=8*ell_left and x=1-8*ell_right",
            "display_times": "401 equally spaced normalized times from 0 to 1, inclusive",
            "representation": "straight segments between display values; no smoothing",
            "pinn": "red solid; mean of all ten runs",
            "fem": "dark-red dashed; mean of all ten runs",
            "bands": "pointwise mean +/- sample SD over ten runs (ddof=1)",
            "metric_distinction": "Reported temporal RMS values are supplied separately by positive temporal quadrature, not computed from this display grid."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", choices=("all", "controls", "boundary"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT/"build",
                        help="Render root; figures go to OUTPUT/figures (default: repository build/)")
    args = parser.parse_args()
    output = args.output.resolve()
    figure_style()
    results = []
    if args.figures in ("all", "controls"):
        results.append(render_controls(output))
    if args.figures in ("all", "boundary"):
        results.append(render_boundary_changes(output))
    manifest = {
        "purpose": "Approved diagnostic figure revision from existing control and field data",
        "new_training_runs": 0, "new_PDE_solves": 0,
        "original_control_CSVs_modified": False,
        "style_source": file_record(ROOT / "visualization/scripts/plot_state_profiles.py"),
        "seed_palette_source": file_record(ROOT / "visualization/scripts/plot_editorial_figures.py"),
        "script": file_record(Path(__file__).resolve()),
        "render_command": "python verification_diagnostics/visuals/plot_verification_diagnostics.py",
        "figures": results,
    }
    manifest_path = output/"review/diagnostic_figure_provenance.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"figures": [result["name"] for result in results],
                      "manifest": str(manifest_path),
                      "new_training_runs": 0, "new_PDE_solves": 0}, indent=2))


if __name__ == "__main__":
    main()
