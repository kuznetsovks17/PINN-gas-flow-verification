#!/usr/bin/env python3
"""Format the single-run argon table from its full-precision verification CSV."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from format_tables import column_format, significant, table

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "material_extension/results/argon_B/analysis/complete_state_and_derived_metrics.csv"
SOURCE_RECORD = Path(__file__).with_name("material_table_source.json")
NAMES = {
    "density": r"$\rho$",
    "velocity": "$u$",
    "temperature": "$T$",
    "pressure": "$P$",
    "mass_flux": "$J_m$",
    "total_energy_density": r"$E_{\mathrm{tot}}$",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "tables",
                        help="Directory for the table fragment and audit JSON file.")
    args = parser.parse_args()
    source_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    expected = json.loads(SOURCE_RECORD.read_text())
    if source_sha != expected["sha256"]:
        raise ValueError("The approved argon source CSV has changed.")
    with SOURCE.open(newline="") as handle:
        data = list(csv.DictReader(handle))
    index = {(row["FEM_resolution"], row["region"], row["quantity"]): row for row in data}
    rows, audit = [], []
    for quantity, label in NAMES.items():
        shown = []
        for region in ("global", "left_core", "right_core"):
            row = index["672/400", region, quantity]
            if row["seed"] != "150001" or row["case"] != "argon_B":
                raise ValueError("Unexpected case or initialization in the transfer table.")
            raw = Decimal(row["relative_RMS_percent"])
            scaled = raw / Decimal(".01")
            display = significant(scaled)
            shown.append(display)
            audit.append({
                "quantity": quantity, "region": region,
                "raw_percent": str(raw), "display_unit_percent": "0.01",
                "display": display, "significant_digits": 3,
            })
        rows.append([label] + shown)
    numeric = [column_format([row[i] for row in rows]) for i in range(1, 4)]
    filename, content = table(
        "material_transfer_table.tex", "tab:material-transfer",
        r"PINN--FEM relative RMS discrepancies for the single argon inverse run, "
        r"using the baseline 672-element, 400-step forward solution. "
        r"Each quantity is normalized by its FEM norm within the indicated region. "
        r"The cores in \eqref{eq:cores} use the argon decay lengths. "
        r"All entries have the common scale $10^{-2}\%$: 15.2 denotes $0.152\%$.",
        r"l!{\extracolsep{\fill}}" + "".join(numeric),
        ["Quantity", r"\multicolumn{3}{c}{Relative RMS ($10^{-2}\%$)}"],
        rows, (3,),
    )
    second_header = (
        r"\cmidrule(lr){2-4}" + "\n"
        + " & " + " & ".join(r"\multicolumn{1}{c}{" + name + "}"
                            for name in ("Global", "Left core", "Right core"))
        + r" \\" + "\n" + r"\midrule"
    )
    content = content.replace(r"\midrule", second_header, 1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / filename).write_text(content)
    record = {"source": str(SOURCE.relative_to(ROOT)), "source_sha256": source_sha,
              "cells": audit, "n_cells": len(audit),
              "policy": "Three significant digits for deterministic single-run values; common 10^-2 percent unit."}
    (args.output / "material_table_rounding_audit.json").write_text(
        json.dumps(record, indent=2) + "\n")
    print(json.dumps({"table": str(args.output / filename), "cells": len(audit)}))


if __name__ == "__main__":
    main()
