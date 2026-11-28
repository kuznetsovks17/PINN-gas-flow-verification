#!/usr/bin/env python3
"""Format the paired-response table from the saved-data diagnostic summary."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from format_tables import column_format, pair, table

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "verification_diagnostics/results/summary.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "tables",
                        help="Directory for the table fragment and audit JSON file.")
    args = parser.parse_args()
    manifest = json.loads(SOURCE.with_name("result_manifest.json").read_text())
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != manifest["files"]["summary.json"]["sha256"]:
        raise ValueError("Saved-data summary hash does not match its analysis manifest.")
    summary = json.loads(SOURCE.read_text())["paired_response"]
    rows, audit = [], []
    for solver in ("PINN", "FEM"):
        row = [solver]
        for metric in ("alpha", "pattern_error_RMS_K", "eta"):
            stats = summary["summary"][solver][metric]
            if stats["n"] != 10:
                raise ValueError("All ten matched initialization pairs are required.")
            shown = pair(stats["mean"], stats["sample_sd"])
            row.extend(shown)
            for key, display in zip(("mean", "sample_sd"), shown):
                raw = Decimal(str(stats[key]))
                rounded = Decimal(display)
                half_unit = Decimal(1).scaleb(rounded.as_tuple().exponent) / 2
                error = abs(raw - rounded)
                if error > half_unit or (raw > 0 and rounded == 0):
                    raise ValueError("Diagnostic table rounding verification failed.")
                audit.append({"solver": solver, "metric": metric, "statistic": key,
                              "raw": str(raw), "display": display,
                              "rounding_error": str(error),
                              "half_display_unit": str(half_unit), "passed": True})
        rows.append(row)
    numeric = [column_format([row[i] for row in rows]) for i in range(1, 7)]
    spec = r"l!{\extracolsep{\fill}}" + r"!{\extracolsep{\fill}}".join(
        numeric[i] + r"@{\extracolsep{0pt}\,${}\pm{}$\,}" + numeric[i+1]
        for i in (0, 2, 4))
    filename, content = table(
        "paired_response_diagnostics_table.tex", "tab:paired-response",
        r"Response to the paired change in target B. Entries are mean $\pm$ sample "
        r"standard deviation over ten matched initialization pairs, with each metric "
        r"computed before aggregation. The projection $\alpha$ and relative pattern "
        r"discrepancy $\eta$ are dimensionless; $D_T^{\mathrm{resp}}$ is in kelvin. "
        r"The requested increment has RMS approximately $0.129\ \mathrm K$. "
        r"Definitions are given in \eqref{eq:paired-response-metrics}.",
        spec, ["Solver", r"\multicolumn{2}{c}{Projection $\alpha$}",
               r"\multicolumn{2}{c}{$D_T^{\mathrm{resp}}$ (K)}",
               r"\multicolumn{2}{c}{Relative error $\eta$}"], rows)
    content = content.replace("source CSV files", "source JSON data")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / filename).write_text(content)
    record = {"source": str(SOURCE.relative_to(ROOT)), "source_sha256": digest,
              "target_increment_RMS_K": summary["target_increment_RMS_K"],
              "numeric_cells": len(audit), "all_within_half_display_unit": True,
              "positive_entries_rounded_to_zero": 0,
              "policy": "Sample SD to two significant digits; mean at the same decimal place.",
              "cells": audit}
    (args.output / "diagnostic_table_rounding_audit.json").write_text(
        json.dumps(record, indent=2) + "\n")
    print(json.dumps({"table": str(args.output / filename), "cells": len(audit)}))


if __name__ == "__main__":
    main()
