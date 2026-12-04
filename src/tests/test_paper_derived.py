"""The paper's derived numbers: the sign flip and the arithmetic paper_results.py does
on claim lines (values checked by hand)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _pr():
    scripts = Path(__file__).parents[1] / "scripts"
    sys.path.insert(0, str(scripts))  # paper_results imports paper_sources by name
    spec = importlib.util.spec_from_file_location("paper_results", scripts / "paper_results.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_flipped_reverses_a_reduction_into_a_difference():
    pr = _pr()
    assert pr.flipped("+357 ms [+294, +412]") == "-357 ms [-412, -294]"


def test_flipped_prints_a_zero_unsigned():
    pr = _pr()
    assert pr.flipped("+12 ms [+0, +30]") == "-12 ms [-30, 0]"


def test_flipped_turns_a_negative_point_positive():
    pr = _pr()
    assert pr.flipped("-155 ms [-487, +59]") == "+155 ms [-59, +487]"


def test_flipped_keeps_a_value_without_a_unit():
    pr = _pr()
    assert pr.flipped("+0.25 [+0.10, +0.40]") == "-0.25 [-0.40, -0.10]"


def test_flipped_refuses_a_value_without_an_interval():
    pr = _pr()
    with pytest.raises(ValueError, match="not a value with an interval"):
        pr.flipped("+357 ms")


DECODE_FITS = (
    "[report] decode fits, 95% CI over items (2000 resamples, seed 0): partial (tiny) 754 ms "
    "[744, 763] + 45.0 ms/s [42.1, 48.0], n=2105 decodes; final (base) 1284 ms [1119, 1407] + "
    "68.2 ms/s [57.0, 81.8] within item, n=421 turns; 71 items"
)


def test_the_ceiling_is_base_slope_times_the_buffer():
    pr = _pr()
    # 68.2 x 15.39 = 1049.6; 57.0 x 15.39 = 877.2; 81.8 x 15.39 = 1258.9
    assert pr.listener_ceiling(DECODE_FITS, 15.39) == "1050 ms [877, 1259]"


def test_the_ceiling_refuses_a_line_without_base_slope():
    pr = _pr()
    with pytest.raises(LookupError):
        pr.listener_ceiling("partial (tiny) 754 ms [744, 763]", 15.39)


def test_the_charge_is_joules_over_volts_over_3_6():
    pr = _pr()
    line = "[report] paired energy per turn STOP - NOPARTIAL j_net: +17.83 J [+17.12, +18.58] n=70"
    # 17.83 / 3.7 / 3.6 = 1.3386; 17.12 -> 1.2853; 18.58 -> 1.3949; 1000 / 1.3386 = 747.0
    assert pr.listener_charge(line) == {
        "EnergyListenerMah": "1.34 mAh [1.29, 1.39]",
        "ListenerTurnsPerAh": "747",
    }
