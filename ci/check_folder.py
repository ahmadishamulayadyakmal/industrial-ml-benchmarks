"""Light structural check for a notebook folder (no data download, no training).

Usage: python ci/check_folder.py <folder>

Checks: README.md exists, every .py file compiles, every .ipynb is valid nbformat,
and the committed result tables in outputs/ are non-empty CSV files.
shortcut: this does not re-run the notebooks (they need CWRU / NASA / UCI downloads
and, for two of them, a GPU). Upgrade to a scheduled full run if that becomes cheap.
"""
import py_compile
import sys
from pathlib import Path

import nbformat

folder = Path(sys.argv[1])
errors = []

if not (folder / "README.md").is_file():
    errors.append(f"{folder}/README.md is missing")

py_files = [p for p in folder.rglob("*.py") if ".venv" not in p.parts]
for p in py_files:
    try:
        py_compile.compile(str(p), doraise=True)
    except py_compile.PyCompileError as e:
        errors.append(f"compile error: {e}")

notebooks = sorted(folder.rglob("*.ipynb"))
for nb in notebooks:
    try:
        nbformat.validate(nbformat.read(nb, as_version=4))
    except Exception as e:  # nbformat raises several error types
        errors.append(f"invalid notebook {nb}: {e}")

csvs = sorted((folder / "outputs").rglob("*.csv"))
for c in csvs:
    if c.stat().st_size == 0:
        errors.append(f"empty result table {c}")

print(f"{folder}: {len(py_files)} py, {len(notebooks)} notebooks, {len(csvs)} result tables")
if errors:
    print("\n".join(errors))
    sys.exit(1)
print("OK")
