"""thesis/generated/config.tex is what src/scripts/config_macros.py writes from
src/configs: the settings Chapter 2 cites are never typed and never stale."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _cm():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "config_macros", REPO / "src" / "scripts" / "config_macros.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_file_is_what_the_script_writes() -> None:
    cm = _cm()
    assert cm.OUT.read_text() == cm.render()


def test_each_macro_names_its_file_and_key() -> None:
    text = _cm().render()
    for line in text.splitlines()[1:]:
        assert line.startswith("\\newcommand{\\Cfg"), line
        assert ".yaml" in line.split("%", 1)[1], line


def test_a_missing_key_fails_loudly(tmp_path: Path) -> None:
    cm = _cm()
    (tmp_path / cm.BASELINE).write_text("vad: {}\n")
    (tmp_path / cm.LISTENER).write_text("stt: {}\n")
    cm.CONFIGS = tmp_path
    try:
        cm.render()
    except KeyError:
        return
    raise AssertionError("render() accepted configs without the keys it cites")


def test_the_listener_commits_whole_segments() -> None:
    # Chapter 2 says the listener compares and commits whole segments
    assert "\\newcommand{\\CfgCommitGranularity}{segment}" in _cm().render()
