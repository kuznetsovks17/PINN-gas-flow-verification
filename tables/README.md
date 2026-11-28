# Reproduce the numerical tables

These scripts format retained full-precision results. They use only the Python
standard library and check input hashes before generating the table fragments.
They do not train a model or solve the PDE.

From the repository root, run:

```sh
python tables/format_tables.py
python tables/format_diagnostic_table.py
python tables/format_material_table.py
```

The seven LaTeX fragments and their formatting audit JSON files are written to
`build/tables/`. Pass `--output /path/to/directory` to any command to select a
different output directory. The scripts leave the input data and the retained
fragments in `reference/tables/` unchanged.

`format_tables.py` reads the seven CSV files in `tables/data/` and their
`input_manifest.json`. The diagnostic formatter reads the saved diagnostic
summary and its result manifest. The material formatter reads the argon
verification CSV and checks it against `material_table_source.json`.

The fragments retain the article's captions, labels, formatting, and cross
references. Compiling them requires the article's LaTeX preamble and table
macros; the formatting commands themselves do not require LaTeX.
