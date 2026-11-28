#!/usr/bin/env python3
"""Render complete-state comparisons from archived runs or the shipped CSV.

Default: render from the data CSV shipped beside this script.
Regenerate data (postprocessing only; no training or new forward solve):
  python plot_state_profiles.py --extract-original --package /path/to/JIIP_reproducibility \
      --source /path/to/full_state/results --output /path/to/editorial_revision
Render without original runs:
  python plot_state_profiles.py --from-csv data/state_profile_points.csv --output .

Whole-domain curves retain the 192 cached quadrature samples. Each wall curve
uses the accepted 201 points uniformly spaced on [0,8] in stationary layer
coordinates, including the boundaries. PINN fields are evaluated from saved
weights; FEM fields use the original bilinear saved-trajectory interpolant.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#16803b", "#d62728", "#185adb")
SEED = 150001
VARIABLES = ("density", "velocity", "temperature")
UNITS = ("kg/m^3", "m/s", "K")
LABELS = (r"Density $\rho$ (kg m$^{-3}$)", r"Velocity $u$ (m s$^{-1}$)", r"Temperature $T$ (K)")
REGIONS = ("domain", "left_core", "right_core")
TITLES = ("Whole domain", "Left wall core", "Right wall core")
XLABELS = (r"Normalized position $x$", "Distance from left wall\n"+r"($\mu$m)",
           "Distance from right wall\n"+r"($\mu$m)")

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def file_record(path):
    return {"source": str(path.resolve()), "sha256": sha256(path)}

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.3,
        "axes.titlesize": 9.6, "axes.labelsize": 9.6,
        "xtick.labelsize": 9.3, "ytick.labelsize": 9.3,
        "legend.fontsize": 9.3, "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#737980", "axes.linewidth": .65,
        "axes.axisbelow": True, "text.color": "#20272b",
        "axes.labelcolor": "#20272b", "xtick.color": "#30363b",
        "ytick.color": "#30363b", "grid.color": "#c7ced1",
        "grid.linewidth": .45, "grid.alpha": .65,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "legend.frameon": False, "axes.titlepad": 6,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })

def limits(values):
    low, high = float(values.min()), float(values.max())
    span = max(high-low, 1e-7*max(abs(low), abs(high), 1.))
    return low-.075*span, high+.075*span

def prepare_data(source, package, data_dir):
    from scipy.interpolate import RegularGridInterpolator
    provenance_path = source / "provenance.json"
    metadata = json.loads(provenance_path.read_text())
    grid_path = source / "evaluation_quadrature.npz"
    with np.load(grid_path, allow_pickle=False) as archive:
        coordinates = archive["X"].copy()
    assert coordinates.shape == (23040, 2)
    times = np.unique(coordinates[:, 1]); tau = float(times[times <= .5].max())
    assert tau == .49718245836551855
    time_indices = np.flatnonzero(coordinates[:, 1] == tau)
    time_indices = time_indices[np.argsort(coordinates[time_indices, 0])]
    assert len(time_indices) == 192
    x_global, X_global = coordinates[time_indices, 0], coordinates[time_indices]
    assert np.all(np.diff(x_global) > 0) and x_global[0] > 0 and x_global[-1] < 1
    physical_scales = metadata["dimensional_scales"]
    scales = np.array([physical_scales[name] for name in VARIABLES])
    layer = metadata["layer_scales"]; length_m = float(layer["X_phys"])
    ell_l, ell_r = float(layer["ell_left"]), float(layer["ell_right"])
    stationary = np.linspace(0., 8., 201)
    region_x = {"domain": x_global, "left_core": stationary*ell_l, "right_core": 1.-stationary*ell_r}
    display_x = {"domain": x_global, "left_core": stationary*ell_l*length_m*1e6,
                 "right_core": stationary*ell_r*length_m*1e6}
    region_limits = {"domain": [0., 1.], "left_core": [0., float(display_x["left_core"][-1])],
                     "right_core": [0., float(display_x["right_core"][-1])]}
    code = package / "analytic-B" / "code"
    sys.path.insert(0, str(code))
    PressureModel = load_module(code / "model_fast.py", "jiip_profile_model").PressureModel
    target_module = load_module(code / "target_profile.py", "jiip_profile_target")
    archive_root = package / "archived-study"
    record = next(r for r in json.loads((archive_root / "provenance.json").read_text())["targets"] if r["case"] == "A")
    a_target_path = archive_root / record["path"]
    assert sha256(a_target_path) == record["sha256"]
    with np.load(a_target_path, allow_pickle=False) as archive:
        a_target = RegularGridInterpolator((archive["t"], archive["x"]), archive["q"][..., 2],
                                          method="linear", bounds_error=True)
    records, cases = [], []
    for case in ("A", "B"):
        group = package / ("archived-study/experiments/convergence_revision/results/A_original"
                           if case == "A" else "analytic-B/results")
        run = group / f"seed_{SEED}"
        config_path = run / "model.json" if case == "A" else group / "configuration.json"
        document = json.loads(config_path.read_text())
        config = document["config"] if case == "A" else document["physics_config"]
        with np.load(run / "weights.npz", allow_pickle=False) as archive:
            weights = [archive[name].copy() for name in sorted(archive.files)]
        model = PressureModel(config, weights)
        with np.load(run / "fem_replay.npz", allow_pickle=False) as archive:
            fem_lookup = RegularGridInterpolator((archive["t"], archive["x"]), archive["q"],
                                                 method="linear", bounds_error=True)
            assert archive["q"].shape == (41, 673, 3)
        replay_metadata = json.loads((run / "fem_replay.json").read_text())
        assert sha256(run / "frozen_controls.npz") == replay_metadata["controls_sha256"]
        assert replay_metadata["completed"] and not replay_metadata["observations_assimilated"]
        field_path = source / "fields" / f"{case}_seed_{SEED}.npz"
        provenance = next(r for r in metadata["run_sources"] if r["case"] == case and r["seed"] == SEED)
        assert sha256(field_path) == provenance["exported_states_sha256"]
        for key, path in (("configuration", config_path), ("neural_weights", run/"weights.npz"),
                          ("fem_trajectory", run/"fem_replay.npz"), ("frozen_controls", run/"frozen_controls.npz")):
            assert sha256(path) == provenance["sources"][key]["sha256"]
        with np.load(field_path, allow_pickle=False) as archive:
            neural_global, fem_global = archive["neural"][time_indices].copy(), archive["fem"][time_indices].copy()
        target_grid_path = group / "temperature_evaluation_quadrature.npz"
        with np.load(target_grid_path, allow_pickle=False) as archive:
            assert np.array_equal(archive["X"], coordinates)
            target_global = archive["theta_d"].reshape(-1)[time_indices].copy()
        def temperature_lookup(points):
            return a_target(points[:, [1, 0]]) if case == "A" else target_module.temperature(points)
        # Overlap check covers all 192 cached global points, including the 20
        # existing quadrature points in each microscopic core.
        differences = {
            "neural_max_abs_dimensionless": float(np.max(abs(model.values(X_global)-neural_global))),
            "fem_max_abs_dimensionless": float(np.max(abs(fem_lookup(X_global[:, [1, 0]])-fem_global))),
            "target_max_abs_dimensionless": float(np.max(abs(temperature_lookup(X_global)-target_global))),
        }
        assert max(differences.values()) < 2e-13, differences
        for region in REGIONS:
            xs = region_x[region]; points = np.column_stack((xs, np.full(len(xs), tau)))
            if region == "domain":
                neural, fem, target = neural_global.copy(), fem_global.copy(), target_global.copy()
                source_kind = "saved_verification_quadrature"
            else:
                neural, fem, target = model.values(points), fem_lookup(points[:, [1, 0]]), temperature_lookup(points)
                source_kind = "direct_neural_and_original_FEM_interpolant"
            neural, fem, target = neural*scales, fem*scales, target*scales[2]
            assert np.isfinite(neural).all() and np.isfinite(fem).all() and np.isfinite(target).all()
            for j, variable in enumerate(VARIABLES):
                for i, value in enumerate(xs):
                    records.append({"case": case, "seed": SEED, "tau": tau,
                        "t_seconds": tau*float(layer["T_phys"]), "region": region,
                        "variable": variable, "field_unit": UNITS[j], "sample_index": i,
                        "sample_source": source_kind,
                        "evaluation_point_index": int(time_indices[i]) if region == "domain" else "",
                        "stationary_coordinate": float(stationary[i]) if region != "domain" else "",
                        "x_normalized": float(value), "display_coordinate": float(display_x[region][i]),
                        "display_coordinate_unit": "dimensionless" if region == "domain" else "micrometre",
                        "pinn": float(neural[i, j]), "fem": float(fem[i, j]),
                        "temperature_target_K": float(target[i]) if variable == "temperature" else ""})
        cases.append({"case": case, "seed": SEED, "cached_fields": file_record(field_path),
            "model_config": file_record(config_path), "weights": file_record(run/"weights.npz"),
            "fem_trajectory": file_record(run/"fem_replay.npz"), "frozen_controls": file_record(run/"frozen_controls.npz"),
            "temperature_target": file_record(a_target_path if case == "A" else code/"target_profile.py"),
            "cached_target": file_record(target_grid_path),
            "overlap_validation": {"points": 192, "old_core_points_per_wall": 20,
                                   "maximum_absolute_differences": differences, "tolerance_dimensionless": 2e-13},
            "pdf": f"figures/state_profiles_{case}.pdf", "png": f"figures/state_profiles_{case}.png"})
    csv_path = data_dir / "state_profile_points.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    manifest = {
        "purpose": "Restyled complete-state profiles with accepted dense 201-point wall sampling",
        "new_forward_solves": 0, "new_training": 0, "new_statistics": False,
        "neural_postprocessing": "Direct evaluation of saved weights on the wall coordinates used by the accepted profile figure",
        "selection": "Prespecified first seed and last available quadrature time <=0.5",
        "seed": SEED, "tau_exact": tau, "t_seconds": tau*float(layer["T_phys"]),
        "X_phys_m": length_m, "T_phys_s": float(layer["T_phys"]),
        "ell_left_dimensionless": ell_l, "ell_right_dimensionless": ell_r,
        "dimensional_scales": physical_scales,
        "region_counts": {name: len(region_x[name]) for name in REGIONS},
        "region_limits_display": region_limits,
        "whole_domain_sampling": "192 original quadrature points, unchanged; no exact endpoints",
        "wall_sampling": "201 equally spaced stationary-coordinate points on [0,8], including the wall and outer core edge",
        "quadrature": file_record(grid_path), "source_provenance": file_record(provenance_path),
        "model_code": file_record(code/"model_fast.py"), "model_dependency": file_record(code/"pinn_ad.py"),
        "cases": cases,
        "style": {"reference": "high_re_fast_solver/high_re_plotting_v11.py and presentation separate-field charts",
                  "field_colors": dict(zip(VARIABLES, COLORS)), "pinn": "solid",
                  "fem": "dashed; field colour multiplied by .58",
                  "temperature_target": "near-black dotted line with narrow white halo; temperature panels only",
                  "font_min_pt": 9.3, "width_in": 7.1, "height_in": 5.9},
        "representation": "Straight line segments between samples; no smoothing; FEM and case A target use original saved bilinear interpolants",
        "y_limits": "Independent data ranges padded by 7.5%; wall fields have different baselines and amplitudes",
        "csv": {"path": "data/state_profile_points.csv", "rows": len(records), "sha256": sha256(csv_path)},
        "script_sha256": sha256(Path(__file__)),
        "csv_only_render_command": "python scripts/plot_state_profiles.py --from-csv data/state_profile_points.csv --output ."}
    (data_dir / "state_profile_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return records, manifest

def draw(records, manifest, figure_dir):
    style()
    assert manifest["region_counts"] == {"domain": 192, "left_core": 201, "right_core": 201}
    for case in ("A", "B"):
        fig, axes = plt.subplots(3, 3, figsize=(7.1, 5.9))
        fig.subplots_adjust(left=.105, right=.987, top=.865, bottom=.17, wspace=.46, hspace=.47)
        fig.suptitle(f"Case {case}  |  seed {SEED}  |  "+r"$\tau \approx 0.50$",
                     y=.975, fontsize=10.6, fontweight="semibold")
        for j, variable in enumerate(VARIABLES):
            color = COLORS[j]; dark = tuple(.58*np.array(to_rgb(color)))
            for k, region in enumerate(REGIONS):
                ax = axes[j, k]
                values = [r for r in records if (r["case"], r["variable"], r["region"]) == (case, variable, region)]
                values.sort(key=lambda r: float(r["display_coordinate"]))
                assert len(values) == manifest["region_counts"][region]
                xx = np.array([float(r["display_coordinate"]) for r in values])
                a, b = [np.array([float(r[name]) for r in values]) for name in ("pinn", "fem")]
                ax.plot(xx, a, color=color, lw=1.6, ls="-", zorder=3)
                ax.plot(xx, b, color=dark, lw=1.35, ls=(0, (4.2, 2.2)), zorder=4)
                ordinate_values = np.r_[a, b]
                if variable == "temperature":
                    target = np.array([float(r["temperature_target_K"]) for r in values])
                    ax.plot(xx, target, color="#151515", lw=1.9, ls=(0, (.05, 3.2)),
                            dash_capstyle="round", zorder=5,
                            path_effects=[patheffects.Stroke(linewidth=2.9, foreground="white"), patheffects.Normal()])
                    ordinate_values = np.r_[ordinate_values, target]
                x_min, x_max = manifest["region_limits_display"][region]
                x_pad = .02 * (x_max - x_min)
                ax.set_xlim(x_min - x_pad, x_max + x_pad)
                ax.set_ylim(limits(ordinate_values))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                formatter = ScalarFormatter(useOffset=False);formatter.set_scientific(False)
                ax.yaxis.set_major_formatter(formatter)
                if k == 0: ax.set_xticks([0, .5, 1])
                else: ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
                ax.grid(True);panel = chr(ord("a")+3*j+k)
                ax.set_title(f"({panel}) {TITLES[k]}" if j == 0 else f"({panel})", loc="left")
                if k == 0: ax.set_ylabel(LABELS[j], color=color, labelpad=6)
                if j == 2: ax.set_xlabel(XLABELS[k], labelpad=5)
                else: ax.tick_params(axis="x", labelbottom=False)
        handles = [Line2D([], [], color="#41484e", lw=1.6, ls="-"),
                   Line2D([], [], color="#20272b", lw=1.35, ls=(0, (4.2, 2.2))),
                   Line2D([], [], color="#151515", lw=1.9, ls=(0, (.05, 3.2)), dash_capstyle="round")]
        fig.legend(handles, ["PINN", "FEM replay", "Target (temperature only)"],
                   loc="upper center", bbox_to_anchor=(.5, .94), ncol=3, handlelength=2.3, columnspacing=1.6)
        fig.text(.5, .029,
                 "Whole domain: 192 saved samples. Wall profiles: 201 points per core.\n"
                 "Wall views include the boundaries and extend to "+r"$8\ell_L$ and $8\ell_R$.",
                 ha="center", va="center", fontsize=9.3, linespacing=1.5, color="#39424a")
        for extension in ("pdf", "png"):
            fig.savefig(figure_dir/f"state_profiles_{case}.{extension}", dpi=300,
                        metadata={"CreationDate": None} if extension == "pdf" else None)
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-original", action="store_true", help="Regenerate plotting data from original runs instead of using the shipped CSV")
    parser.add_argument("--source", type=Path, help="Original full-state results; supplying this enables original-run extraction")
    parser.add_argument("--package", type=Path, help="Original JIIP archive root; supplying this enables original-run extraction")
    parser.add_argument("--from-csv", type=Path, help="Render CSV and its adjacent state_profile_manifest.json without original runs")
    parser.add_argument("--output", type=Path, default=ROOT.parent/"build",
                        help="Render root; figures go to OUTPUT/figures (default: repository build/)")
    args = parser.parse_args();out = args.output.resolve()
    figure_dir, data_dir = out/"figures", out/"data"; figure_dir.mkdir(parents=True, exist_ok=True)
    extract_original = args.extract_original or args.source is not None or args.package is not None
    if extract_original and args.from_csv is not None:
        parser.error("--from-csv cannot be combined with original-run extraction options")
    if extract_original and (args.source is None or args.package is None):
        parser.error("Original-run extraction requires both --source and --package explicitly")
    if not extract_original:
        path = (args.from_csv or ROOT/"data/state_profile_points.csv").resolve();manifest = json.loads((path.parent/"state_profile_manifest.json").read_text())
        assert sha256(path) == manifest["csv"]["sha256"]
        with path.open(newline="") as stream: records = list(csv.DictReader(stream))
        assert len(records) == manifest["csv"]["rows"]
    else:
        data_dir.mkdir(parents=True, exist_ok=True)
        records, manifest = prepare_data(args.source.resolve(), args.package.resolve(), data_dir)
    draw(records, manifest, figure_dir)
    print(json.dumps({"figures": [r["pdf"] for r in manifest["cases"]], "csv_rows": len(records),
                      "tau": manifest["tau_exact"], "region_counts": manifest["region_counts"],
                      "csv_only": not extract_original,
                      "overlap_validation": [r["overlap_validation"] for r in manifest["cases"]]}, indent=2))

if __name__ == "__main__":
    main()
