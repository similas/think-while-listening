"""thesis/generated/ch2_example.tex: Chapter 2's worked example is what
src/scripts/thesis_figures.py renders from its run now (round 150, finding 6).
results/raw is not in git; where the run is absent the test is skipped."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "src" / "scripts"
RAW = REPO / "results" / "raw" / "reactive"


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


tf = _load("thesis_figures")


@pytest.mark.skipif(not (RAW / tf.EX_RUN).exists(), reason="the example's run is not on this box")
def test_the_committed_example_is_what_the_script_renders() -> None:
    assert tf.EXAMPLE_TEX.read_text() == tf.ch2_example_render(tf.ch2_example(RAW))


def test_a_figure_run_elsewhere_does_not_write_the_thesis_file(tmp_path: Path) -> None:
    assert tf.example_tex_path(tf.FIGURES) == REPO / "thesis" / "generated" / "ch2_example.tex"
    assert tf.example_tex_path(tmp_path) == tmp_path / "ch2_example.tex"
