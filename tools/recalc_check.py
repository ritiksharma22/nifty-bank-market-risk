"""Recalculate a copy of an .xlsx with LibreOffice and fail (exit 1) if any formula evaluates to an error.

The original file is not modified. Usage: python tools/recalc_check.py file.xlsx
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from openpyxl import load_workbook

ERRORS = ("#VALUE!", "#DIV/0!", "#REF!", "#NAME?", "#NULL!", "#NUM!", "#N/A")


def main(path: str) -> int:
    src = Path(path)
    if not src.exists():
        print(f"ERROR: {src} not found", file=sys.stderr)
        return 2
    n_formulas = sum(1 for ws in load_workbook(src) for row in ws.iter_rows() for c in row
                     if isinstance(c.value, str) and c.value.startswith("="))
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "in.xlsx"
        shutil.copy(src, copy)
        outdir = Path(tmp) / "out"
        res = subprocess.run(["soffice", "--headless", "--calc", "--convert-to", "xlsx", "--outdir", str(outdir),
                              str(copy)], capture_output=True, text=True, timeout=180)
        out = outdir / "in.xlsx"
        if res.returncode != 0 or not out.exists():
            print(f"ERROR: LibreOffice conversion failed: {res.stderr[-500:]}", file=sys.stderr)
            return 2
        wb = load_workbook(out, data_only=True)
        bad = [f"{ws.title}!{c.coordinate}={c.value}" for ws in wb for row in ws.iter_rows() for c in row
               if isinstance(c.value, str) and c.value.startswith(ERRORS)]
    if bad:
        print(f"FORMULA ERRORS ({len(bad)} of {n_formulas} formulas): {bad[:20]}", file=sys.stderr)
        return 1
    print(f"OK: {n_formulas} formulas recalculated by LibreOffice, 0 errors ({src.name})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: recalc_check.py file.xlsx")
    sys.exit(main(sys.argv[1]))
