"""One look for all pictures: dark page, light text, colours that people with a colour-vision deficiency can tell apart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib import patheffects                                # noqa: E402

PAGE, TEXT, DIM = "#11151b", "#f5f6f8", "#aeb6c2"
TURNS = ("#3fc1ff", "#ffb21a")                                    # even and odd windings
ON_SHEET, BETWEEN_SHEETS, CANNOT_TELL = "#3d8fe0", "#ff8a1f", "#566070"
DPI = 100


class Page:
    """A picture measured in pixels from its upper left corner."""

    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=PAGE)

    def panel(self, x, y, w, h):
        ax = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], facecolor=PAGE)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        return ax

    def text(self, x, y, words, size=22, color=TEXT, weight="normal", ha="left", va="top"):
        """`size` is the height of the letters' line in pixels."""
        return self.fig.text(x / self.w, 1 - y / self.h, words, fontsize=size * 72 / DPI, color=color, weight=weight, ha=ha, va=va)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=DPI, facecolor=PAGE)
        plt.close(self.fig)
        return path


def outlined(width=3.0):
    return [patheffects.withStroke(linewidth=width, foreground="black")]


def ruler(ax, x, y, length, words, size=20):
    """A scale bar in the units of the axes."""
    ax.plot([x, x + length], [y, y], color="white", lw=4, solid_capstyle="butt", path_effects=outlined(7))
    ax.annotate(words, (x + length / 2, y), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", color="white",
                fontsize=size * 72 / DPI, path_effects=outlined())


def judged(laid: str | None = None) -> str:
    """The line on where the shares come from; `laid`: the name of a surface that was itself laid on the prediction."""
    text = "Shares by the team's surface prediction m7."
    return text if laid is None else f"{text} \"{laid}\" was laid on m7 itself: its share shows how well it keeps to m7, the scan shows whether it is right."
