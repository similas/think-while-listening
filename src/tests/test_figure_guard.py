"""paper_figures.clipped(): the guard save() runs before writing a figure (rounds
143-144). It flags a panel or figure-level text or legend drawn past the figure's edge
and passes a figure that fits; synthetic figures, nothing written."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pf = _load("paper_figures")
plt = pf.plt


def _fig():  # type: ignore[no-untyped-def]
    fig, ax = plt.subplots(figsize=(2.0, 1.0))
    ax.plot([0, 1], [0, 1], label="a line")
    return fig, ax


def test_a_figure_that_fits_passes() -> None:
    fig, ax = _fig()
    ax.set_title("short")
    fig.tight_layout()
    assert pf.clipped(fig) == []
    plt.close(fig)


def test_a_title_wider_than_the_figure_is_flagged() -> None:
    fig, ax = _fig()
    ax.set_title("a title far wider than a figure two inches across can hold")
    fig.tight_layout()  # without it the default margins flag the panel anyway
    assert pf.clipped(fig) == [f"panel 0 ({ax.get_title()!r})"]
    plt.close(fig)


def test_a_figure_text_past_the_edge_is_flagged() -> None:
    fig, _ax = _fig()
    fig.tight_layout()
    fig.text(0.95, 0.5, "past the edge")
    assert pf.clipped(fig) == ["'past the edge'"]
    plt.close(fig)


def test_a_figure_legend_past_the_edge_is_flagged() -> None:
    fig, _ax = _fig()
    fig.tight_layout()
    fig.legend(loc="center left", bbox_to_anchor=(0.9, 0.5))
    assert pf.clipped(fig) == ["figure legend"]
    plt.close(fig)


def test_a_y_label_taller_than_the_figure_is_flagged() -> None:
    # Axes.get_tightbbox trims an axis label to the panel; the guard reads the axis's box
    fig, ax = _fig()
    ax.set_ylabel("a y label far taller than one inch")
    fig.tight_layout()
    assert pf.clipped(fig) == ["panel 0 ('')"]
    plt.close(fig)


def test_an_x_label_wider_than_the_figure_is_flagged() -> None:
    fig, ax = _fig()
    ax.set_xlabel("an x label far wider than a figure two inches across can hold")
    fig.tight_layout()
    assert pf.clipped(fig) == ["panel 0 ('')"]
    plt.close(fig)


def test_an_axis_turned_off_is_not_flagged() -> None:
    # axis("off") draws no tick label, but the axis still reports their box
    fig, ax = _fig()
    ax.set_ylim(0, 1e9)  # tick labels far wider than the margin, never drawn
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99)
    assert pf.clipped(fig) == []
    plt.close(fig)
