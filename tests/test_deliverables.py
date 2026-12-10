"""Phase 5 tests: limit calibration, exhibit formulas, memo generation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from risk1.limits import calibration_multiplier, round_up
from risk1.memo import _tex_escape, facts, latex, load, markdown

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
HAVE_OUTPUTS = all((REPORTS / p / "summary.json").exists() for p in ("eda", "models", "backtest", "limits"))


def test_calibration_multiplier_worked_example():
    # 1,000 days, VaR = 1; losses: 990 small, and 10 at 1.05,1.10,...,1.50 -> target floor(10) = 10 already met at k=1? No:
    loss = pd.Series(np.r_[np.full(985, 0.5), np.linspace(1.05, 1.75, 15)])
    var = pd.Series(np.ones(1000))
    c = calibration_multiplier(loss, var)
    # need <= 10 exceptions: losses above k must be <= 10 -> k must reach the 5th largest of the 15 (=1.25)
    assert c["target"] == 10 and c["exceptions_at_1"] == 15
    assert c["k"] == 1.25 and c["exceptions_at_k"] == 10


def test_calibration_no_add_on_when_well_covered():
    c = calibration_multiplier(pd.Series([0.1] * 500), pd.Series([1.0] * 500))
    assert c["k"] == 1.0


def test_round_up():
    assert round_up(0.0551) == 0.0575 and round_up(0.0575) == 0.0575 and round_up(0.0001) == 0.0025


def test_tex_escape():
    assert _tex_escape("5% & a_b") == r"5\% \& a\_b" and _tex_escape(r"5\%") == r"5\%"


@pytest.mark.skipif(not HAVE_OUTPUTS, reason="run `make run` first")
def test_memo_numbers_come_from_outputs():
    f = facts(load(REPORTS))
    md = markdown(f)
    lim = json.loads((REPORTS / "limits" / "summary.json").read_text())
    assert f"{lim['limit_simple'] * 100:.2f}%" in md
    assert f"k = {lim['calibration']['k']:.2f}" in md
    assert "not investment advice" in md
    tex = latex(f, None)
    assert "\\begin{document}" in tex and "% of" not in tex.replace("\\%", "")


@pytest.mark.skipif(not (REPORTS / "Project1_Risk_Exhibit.xlsx").exists(), reason="run `make exhibit` first")
def test_exhibit_has_live_formulas_and_input_cell():
    ws = load_workbook(REPORTS / "Project1_Risk_Exhibit.xlsx")["Exhibit"]
    assert ws["A6"].value == "Portfolio value (INR)" and isinstance(ws["B6"].value, (int, float))
    formulas = [c.value for row in ws.iter_rows() for c in row if isinstance(c.value, str) and c.value.startswith("=")]
    assert len(formulas) >= 40
    assert any("$B$6" in f for f in formulas)                 # INR figures depend on the input cell
    assert any("CHIDIST" in f for f in formulas)              # Kupiec p-value is live


def test_handbook_fill_guards():
    from risk1.handbook import fill
    assert fill("a <<x>> b", {"x": "1"}) == "a 1 b"
    with pytest.raises(KeyError, match="without values"):
        fill("<<x>> <<y>>", {"x": "1"})
    with pytest.raises(KeyError, match="never used"):
        fill("<<x>>", {"x": "1", "z": "2"})


@pytest.mark.skipif(not (HAVE_OUTPUTS and (REPORTS / "Project1_Risk_Exhibit.xlsx").exists()
                         and (ROOT / "data" / "risk.db").exists()), reason="run `make run` first")
def test_handbook_values_and_cells():
    from risk1.handbook import TEMPLATE, build_values, exhibit_cells, fill
    cells = exhibit_cells(REPORTS / "Project1_Risk_Exhibit.xlsx")
    ws = load_workbook(REPORTS / "Project1_Risk_Exhibit.xlsx")["Exhibit"]
    assert ws[cells["xl_value"]].value == ws["B6"].value                     # input cell located by label
    assert str(ws[cells["xl_status"]].value).startswith("=IF(")              # status cell is a formula
    v = build_values(REPORTS, ROOT / "data" / "risk.db")
    assert v["kup_lr0"] == "5.025" and v["kup_lr10"] == "12.955"             # worked examples from code
    tex = fill(TEMPLATE.read_text(), v)
    assert "<<" not in tex and "not investment advice" in tex
