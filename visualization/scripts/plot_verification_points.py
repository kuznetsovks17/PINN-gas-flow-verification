#!/usr/bin/env python3
"""Plot the actual spatial point sets used in the principal A/B study.

Default mode renders directly from the shipped CSV, without the solver package.
Use --extract-original PACKAGE once to regenerate and verify the CSV from the
original study's saved mesh/quadratures and unchanged training-grid function.
No network training, forward solve, or new integration is performed.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, LogFormatterMathtext
import numpy as np


ROLES = ("fem", "physics", "thermal", "verification")
LABELS = {
    "physics": "Equation training\n146 × 14 points",
    "thermal": "Temperature fitting\n144 × 80 points",
    "verification": "State verification\n192 × 120 points",
}
COLORS = {"fem": "#434a50", "physics": "#185adb", "thermal": "#d62728", "verification": "#16803b"}
MARKERS = {"physics": "o", "thermal": "s", "verification": "v"}
EXPECTED_COUNTS = {"fem": 673, "physics": 146, "thermal": 144, "verification": 192}
CAPTION = (
    "Spatial locations and FEM resolution for the principal A/B study. "
    "The columns show the full domain and the left and right near-wall cores: "
    "the intervals within eight reference boundary-layer decay lengths of "
    "each wall. All horizontal coordinates are dimensionless, normalized by "
    "the same domain length: x=X/L_s globally and at the left wall, and 1-x "
    "at the right wall. The upper panels distinguish equation training "
    "(strong PDE residuals and integral conservation-balance moments), "
    "temperature fitting to the prescribed target, and independent PINN-FEM "
    "state verification. Row counts are spatial locations times temporal nodes. "
    "The equation grid includes two endpoint locations for boundary fluxes; "
    "its interior spatial nodes coincide with those of temperature fitting, "
    "but the temporal rules contain 14 and 80 nodes, respectively. "
    "The verification rule uses 192 spatial and 120 temporal nodes, with "
    "20 spatial nodes in each core. The lower panels show every FEM element "
    "width Delta x on a logarithmic vertical scale: 672 elements in total, "
    "including 48 uniform elements in each core. Their horizontal positions "
    "are the element midpoints. No points or elements are subsampled. "
    "Verification integrals retain positive physical quadrature weights."
)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(*arrays: np.ndarray) -> str:
    # Exact original study_contract.array_hash convention.
    h = hashlib.sha256()
    for values in arrays:
        a = np.ascontiguousarray(values, dtype=np.float64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: np.array(saved[key], copy=True) for key in saved.files}


def unchanged_grid_functions(path: Path) -> dict:
    """Load only the two original pure NumPy functions, avoiding TensorFlow.

    Their AST bodies are used unchanged. Other module code is not executed.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    wanted = {"composite_gauss", "training_grid"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {node.name for node in nodes} != wanted:
        raise ValueError("The source does not contain the expected original grid functions")
    namespace = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def extract_original(package: Path, csv_path: Path, manifest_path: Path) -> None:
    archive = package/"archived-study"
    case = archive/"experiments/convergence_revision/results/A_original"
    seed = case/"seed_150001"
    paths = {
        "fem_mesh": seed/"fem_replay.npz",
        "model_config": seed/"model.json",
        "study_config": case/"configuration.json",
        "saved_physics_grid": archive/"solver/runs/pressure_fresh/training_grid.npz",
        "physics_grid_generator": archive/"solver/fast_training.py",
        "temperature_training_grid": package/"analytic-B/results/temperature_training_quadrature.npz",
        "temperature_verification_grid": package/"analytic-B/results/temperature_evaluation_quadrature.npz",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    cfg = json.loads(paths["model_config"].read_text())["config"]
    study_cfg = json.loads(paths["study_config"].read_text())
    saved_physics = read_npz(paths["saved_physics_grid"])
    reconstructed = unchanged_grid_functions(paths["physics_grid_generator"])["training_grid"](SimpleNamespace(**cfg), 3, 2, 16)
    # The saved physics grid is accepted only after bitwise equality with the
    # unchanged original generator evaluated at the current A configuration.
    for key in ("x", "wx", "t", "wt", "X", "pde_w", "knots"):
        np.testing.assert_array_equal(saved_physics[key], reconstructed[key], err_msg=f"Physics grid mismatch: {key}")
    thermal = read_npz(paths["temperature_training_grid"])
    verification = read_npz(paths["temperature_verification_grid"])
    thermal_hash = array_hash(thermal["X"], thermal["weights"])
    verification_hash = array_hash(verification["X"], verification["weights"])
    if thermal_hash != study_cfg["temperature_training_quadrature_sha256"]:
        raise ValueError("Saved A/B thermal quadrature does not match the principal A configuration hash")
    if verification_hash != study_cfg["temperature_evaluation_quadrature_sha256"]:
        raise ValueError("Saved A/B verification quadrature does not match the principal A configuration hash")
    # The study stores an overall generator hash as an additional source check.
    if file_sha(paths["physics_grid_generator"]) != study_cfg["pde_source_sha256"]:
        raise ValueError("Original grid generator file differs from the recorded study source")
    fem = read_npz(paths["fem_mesh"])
    point_sets = {
        "fem": np.unique(fem["x"]),
        "physics": np.unique(reconstructed["X"][:, 0]),
        "thermal": np.unique(thermal["X"][:, 0]),
        "verification": np.unique(verification["X"][:, 0]),
    }
    np.testing.assert_array_equal(point_sets["thermal"], reconstructed["x"])
    lengths = {"ell_left": float(cfg["ell_left"]), "ell_right": float(cfg["ell_right"]), "length_scale_m": float(cfg["X_phys"])}
    left_edge = 8*lengths["ell_left"]
    right_edge = 1-8*lengths["ell_right"]
    rows = []
    counts = {}
    for role in ROLES:
        x_values = point_sets[role]
        if len(x_values) != EXPECTED_COUNTS[role]:
            raise ValueError(f"Unexpected spatial node count for {role}")
        left = x_values <= left_edge
        right = x_values >= right_edge
        counts[role] = {"whole": len(x_values), "left_core": int(np.sum(left)), "right_core": int(np.sum(right))}
        for index, (x, in_left, in_right) in enumerate(zip(x_values, left, right)):
            rows.append({"role": role, "spatial_index": index, "x_normalized": float(x),
                         "left_distance_um": float(x*lengths["length_scale_m"]*1e6),
                         "right_distance_um": float((1-x)*lengths["length_scale_m"]*1e6),
                         "within_left_core": int(in_left), "within_right_core": int(in_right),
                         **lengths})
    if counts["verification"] != {"whole": 192, "left_core": 20, "right_core": 20}:
        raise ValueError("Verification core node counts do not match the approved metric regions")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "figure": "verification_points", "caption": CAPTION,
        "source_files": {name: {"path": str(path), "sha256": file_sha(path)} for name, path in paths.items()},
        "spatial_node_counts": counts,
        "temporal_node_counts": {"physics": len(reconstructed["t"]), "thermal": len(np.unique(thermal["X"][:, 1])),
                                 "verification": len(np.unique(verification["X"][:, 1]))},
        "total_point_counts": {"physics": len(reconstructed["X"]), "thermal": len(thermal["X"]), "verification": len(verification["X"])},
        "length_scales": lengths,
        "core_extents_um": {"left": float(8*lengths["ell_left"]*lengths["length_scale_m"]*1e6),
                            "right": float(8*lengths["ell_right"]*lengths["length_scale_m"]*1e6)},
        "physics_boundary_point_meaning": "The row includes x=0 and x=1 boundary jets used for conservative flux/moment calculations.",
        "comparison_domains": "Full spatial domain and inclusive wall-coordinate display windows 0<=d<=8*ell. Evaluation nodes are all interior, so strict/inclusive definitions select the same 20 nodes per core.",
        "selection": "All unique spatial nodes are shown in each displayed region; no subsampling or invented coordinates.",
        "checks": {"saved_physics_grid_equals_original_generator": True,
                   "generator_file_sha_matches_A_study_configuration": True,
                   "thermal_quadrature_array_hash_matches_A_study_configuration": True,
                   "verification_quadrature_array_hash_matches_A_study_configuration": True,
                   "thermal_spatial_nodes_equal_physics_interior_nodes": True,
                   "temperature_training_quadrature_sha256": thermal_hash,
                   "temperature_evaluation_quadrature_sha256": verification_hash},
        "csv_sha256": file_sha(csv_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


def plot_from_csv(csv_path: Path, output: Path, manifest_path: Path,
                  review_path: Path) -> None:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if set(row["role"] for row in rows) != set(ROLES):
        raise ValueError("CSV must contain exactly the four documented roles")
    scales = {}
    for key in ("ell_left", "ell_right", "length_scale_m"):
        vals = {float(row[key]) for row in rows}
        if len(vals) != 1:
            raise ValueError(f"Inconsistent {key} in CSV")
        scales[key] = vals.pop()
    data = {role: [r for r in rows if r["role"] == role] for role in ROLES}
    point_sets = {}
    for role, group in data.items():
        values = np.array([float(r["x_normalized"]) for r in group])
        if len(group) != EXPECTED_COUNTS[role] or not np.all(np.diff(values) > 0):
            raise ValueError("Spatial coordinates must be unique, ordered, and complete")
        point_sets[role] = values
    if len(rows) != sum(EXPECTED_COUNTS.values()):
        raise ValueError("Unexpected total CSV row count")
    if not np.array_equal(point_sets["physics"][1:-1], point_sets["thermal"]):
        raise ValueError("The two training rules must retain identical interior x nodes")

    fem = point_sets["fem"]
    cell_widths = np.diff(fem)
    cell_centres = .5 * (fem[:-1] + fem[1:])
    assert len(cell_widths) == 672 and np.all(cell_widths > 0)
    core_edges = (8*scales["ell_left"], 8*scales["ell_right"])
    fem_core_masks = {}
    for side in ("left", "right"):
        node_mask = np.array([int(r[f"within_{side}_core"]) for r in data["fem"]], dtype=bool)
        fem_core_masks[side] = node_mask[:-1] & node_mask[1:]
        assert np.count_nonzero(fem_core_masks[side]) == 48

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.3,
        "axes.labelsize": 9.3, "axes.titlesize": 9.6,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "axes.linewidth": .65, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#737980", "text.color": "#20272b",
        "axes.labelcolor": "#20272b", "xtick.color": "#30363b",
        "ytick.color": "#30363b", "axes.axisbelow": True,
        "grid.color": "#c7ced1", "grid.linewidth": .45, "grid.alpha": .65,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.35),
                             gridspec_kw={"height_ratios": [1.15, 1.]})
    fig.subplots_adjust(left=.235, right=.985, top=.83, bottom=.24,
                        wspace=.32, hspace=.6)
    regions = ("whole", "left_core", "right_core")
    widths = (1., *core_edges)
    titles = (
        "(a) Full domain\n" + r"$0\leq x\leq1$",
        "(b) Left near-wall core\n" + r"$C_L: 0<x<8\ell_L$",
        "(c) Right near-wall core\n" + r"$C_R: 0<1-x<8\ell_R$",
    )
    xlabels = ("Normalized position\n" + r"$x$",
               "Normalized distance\n" + r"$x\;(\times10^{-7})$",
               "Normalized distance\n" + r"$(1-x)\;(\times10^{-7})$")
    point_roles = ("physics", "thermal", "verification")
    display_counts = {}
    element_counts = {}
    for j, (region, width, title, xlabel) in enumerate(zip(regions, widths, titles, xlabels)):
        ax, mesh_ax = axes[0, j], axes[1, j]
        ax.set_title(title, pad=8, linespacing=1.5)
        ax.set_ylim(-.55, 2.55)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([LABELS[r] for r in point_roles] if j == 0 else [])
        ax.tick_params(axis="y", length=0, pad=10, labelsize=8.6)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        display_counts[region] = {}
        for i, role in enumerate(point_roles):
            group = data[role]
            if region == "whole":
                values = point_sets[role]
            else:
                side = region.split("_")[0]
                values = np.array([float(r["x_normalized"]) for r in group
                                   if int(r[f"within_{side}_core"])])
                if side == "right":
                    values = 1. - values
            display_counts[region][role] = len(values)
            y = 2-i
            ax.hlines(y, 0, width, color="#e0e3e6", linewidth=.6, zorder=1)
            ax.scatter(values, np.full(len(values), y), marker=MARKERS[role],
                       s=3.2 if region == "whole" else 9,
                       facecolors=COLORS[role], edgecolors="none", zorder=3)
        if j == 0:
            for tick, role in zip(ax.get_yticklabels(), point_roles):
                tick.set_color(COLORS[role])

        if region == "whole":
            centres, sizes = cell_centres, cell_widths
            mesh_ax.plot(centres, sizes, color=COLORS["fem"], lw=.8)
            count = len(sizes)
        else:
            side = region.split("_")[0]
            mask = fem_core_masks[side]
            centres, sizes = cell_centres[mask], cell_widths[mask]
            if side == "right":
                centres = 1. - centres
            mesh_ax.plot(centres, sizes, color=COLORS["fem"], lw=.55,
                         marker="o", ms=1.55, markerfacecolor="white", markeredgewidth=.5)
            count = int(mask.sum())
        element_counts[region] = count
        mesh_ax.set_yscale("log")
        mesh_ax.set_ylim(1e-9, 1e-2)
        mesh_ax.set_yticks([1e-9, 1e-6, 1e-3])
        mesh_ax.yaxis.set_major_formatter(LogFormatterMathtext())
        mesh_ax.minorticks_off()
        mesh_ax.grid(axis="y")
        mesh_ax.tick_params(axis="both", length=2.8, width=.65)
        mesh_ax.set_title(f"{count} FEM elements", pad=5, fontsize=8.6, color=COLORS["fem"])
        if j == 0:
            mesh_ax.set_ylabel("FEM element width\n"+r"$\Delta x$ (log scale)", labelpad=5)
        else:
            mesh_ax.set_yticklabels([])
            mesh_ax.tick_params(axis="y", length=0)
        for axis in (ax, mesh_ax):
            axis.set_xlim(-.025*width, 1.025*width)
        mesh_ax.set_xlabel(xlabel, labelpad=5)
        if j == 0:
            mesh_ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
        else:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-7, -7))
            formatter.set_useOffset(False)
            mesh_ax.xaxis.set_major_formatter(formatter)
            mesh_ax.set_xticks([0, 1e-7, core_edges[0]] if j == 1
                              else [0, 2e-7, 4e-7, core_edges[1]])
            # The exact core edge stays in the data and x limits; its label is
            # rounded only for display, with the 10^-7 scale stated on the axis.
            mesh_ax.set_xticklabels(["0", "1", "1.9"] if j == 1 else ["0", "2", "4", "5.4"])
    fig.text(.61, .945, "Core: first eight reference decay lengths from the wall",
             ha="center", va="center", fontsize=9.0)
    fig.text(.5, .087, "Counts refer to full grids: spatial locations × temporal nodes.",
             ha="center", va="center", fontsize=8.8)
    fig.text(.5, .035, "All distances are normalized by the same physical domain length.",
             ha="center", va="center", fontsize=8.8)
    output.mkdir(parents=True, exist_ok=True)
    pdf, png = output/"verification_points.pdf", output/"verification_points.png"
    fig.savefig(pdf, metadata={"Title": "Normalized spatial locations and FEM resolution", "Author": "", "Subject": CAPTION})
    fig.savefig(png, dpi=400)
    plt.close(fig)

    source_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if source_manifest.get("csv_sha256") and source_manifest["csv_sha256"] != file_sha(csv_path):
        raise ValueError("Source CSV hash differs from recorded provenance")
    result = {
        "figure": "verification_points", "caption": CAPTION,
        "input_csv": str(csv_path), "csv_sha256": file_sha(csv_path),
        "source_manifest_sha256": file_sha(manifest_path),
        "spatial_node_counts": source_manifest.get("spatial_node_counts"),
        "temporal_node_counts": source_manifest.get("temporal_node_counts"),
        "displayed_point_counts": display_counts,
        "displayed_element_counts": element_counts,
        "core_widths_dimensionless": list(core_edges),
        "horizontal_normalization": "X/L_s throughout; x at the left wall and 1-x at the right wall",
        "FEM_display": "All element widths, from adjacent saved mesh nodes, plotted at their midpoints; vertical log scale shared by all three columns",
        "minimum_element_width": float(cell_widths.min()),
        "maximum_element_width": float(cell_widths.max()),
        "width_inches": 7.1, "height_inches": 4.35,
        "csv_and_original_manifest_unmodified": True,
        "new_training_or_forward_solve": False,
        "artifacts": {"pdf_sha256": file_sha(pdf), "png_sha256": file_sha(png)},
    }
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"point_counts": display_counts, "element_counts": element_counts,
                      "core_widths_dimensionless": list(core_edges), "review": str(review_path)}, indent=2))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-original", type=Path,
                        help="Explicit original JIIP archive root; extracted data default to OUTPUT/data")
    parser.add_argument("--csv", type=Path, help="Input CSV; defaults to shipped data, or OUTPUT/data during extraction")
    parser.add_argument("--manifest", type=Path, help="Input provenance; defaults beside the selected CSV")
    parser.add_argument("--output", type=Path, default=root.parent/"build",
                        help="Render root; figures go to OUTPUT/figures (default: repository build/)")
    parser.add_argument("--review-manifest", type=Path,
                        help="Optional review output path (default: OUTPUT/review/figure1_clarity.json)")
    args = parser.parse_args()
    output = args.output.resolve()
    data_root = output/"data" if args.extract_original is not None else root/"data"
    csv_path = (args.csv or data_root/"verification_points.csv").resolve()
    manifest_path = (args.manifest or csv_path.parent/"verification_points_manifest.json").resolve()
    review_path = (args.review_manifest or output/"review/figure1_clarity.json").resolve()
    if args.extract_original is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        extract_original(args.extract_original.resolve(), csv_path, manifest_path)
    plot_from_csv(csv_path, output/"figures", manifest_path, review_path)


if __name__ == "__main__":
    main()
