"""planner_sim's decode fits and their bootstrap (the paper's phi0 and phi1)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _planner():
    spec = importlib.util.spec_from_file_location(
        "planner_sim", Path(__file__).parents[1] / "scripts" / "planner_sim.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


def test_the_partial_fit_recovers_a_line():
    ps = _planner()
    alpha, beta = ps._partial_fit([(s, 750.0 + 45.0 * s) for s in (1.0, 2.0, 4.0, 7.0)])
    assert alpha == pytest.approx(750.0)
    assert beta == pytest.approx(45.0)


def test_the_final_fit_is_within_item_and_ignores_item_offsets():
    """Two items with intercepts 1000 and 2000 ms and one slope: pooled across items the
    slope would be biased by the offsets; within item it is exact."""
    ps = _planner()
    fin = [
        {"NOP": [(10.0, 1000.0 + 70.0 * 10.0)], "STOP": [(2.0, 1000.0 + 70.0 * 2.0)]},
        {"NOP": [(4.0, 2000.0 + 70.0 * 4.0)], "STOP": [(1.0, 2000.0 + 70.0 * 1.0)]},
    ]
    a, b_w = ps._final_fit(fin)
    assert b_w == pytest.approx(70.0)
    assert a == pytest.approx(1500.0)  # the median over the four turns' intercepts


def test_the_ci_line_prints_the_point_fits_and_its_counts():
    ps = _planner()
    dec, dec_item, fin = [], [], {}
    for k in range(12):
        f = f"item{k}"
        for s in (1.0, 2.0, 3.0):
            dec.append((s, 750.0 + 45.0 * s + (k % 3) * 5.0))
            dec_item.append(f)
        fin[f] = {
            "NOP": [(8.0 + k, 1300.0 + 68.0 * (8.0 + k) + k)],
            "STOP": [(2.0, 1300.0 + 136.0)],
        }
    alpha, beta = ps._partial_fit(dec)
    a, b_w = ps._final_fit(list(fin.values()))
    cal = ps.Calib({}, {}, alpha, beta, [], a, b_w, {})
    cal.fit_inputs = (dec, dec_item, fin)
    line = ps.decode_fit_ci(cal, reps=200)
    assert line.startswith("  [report] decode fits, 95% CI over items (200 resamples, seed 0)")
    assert "n=36 decodes" in line and "n=24 turns" in line and "12 items" in line
    assert f"partial (tiny) {alpha:.0f} ms [" in line and f"+ {beta:.1f} ms/s [" in line
    assert f"final (base) {a:.0f} ms [" in line and f"+ {b_w:.1f} ms/s [" in line


def test_the_ci_line_refuses_fits_that_differ_from_calibrates():
    ps = _planner()
    dec = [(s, 750.0 + 45.0 * s) for s in (1.0, 2.0, 3.0)]
    fin = {"x": {"NOP": [(8.0, 1844.0)], "STOP": [(2.0, 1436.0)]}}
    cal = ps.Calib({}, {}, 0.0, 0.0, [], 0.0, 0.0, {})
    cal.fit_inputs = (dec, ["x"] * 3, fin)
    with pytest.raises(ValueError, match="differ from calibrate"):
        ps.decode_fit_ci(cal, reps=10)
