"""Tables, figures and settings shared by the notebooks."""
from __future__ import annotations

import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import Image, Markdown, display
from matplotlib import font_manager
from matplotlib.ticker import ScalarFormatter
from PIL import Image as PILImage

from .network import DATA, ROOT

TABLES, FIGURES = ROOT / "artifacts", ROOT / "figures"
CONFIG = ROOT / "notebooks" / "config"
GENERATED = TABLES / "generated"  # fitted models and predictions, recreated by notebooks 03 and 04
DPI, MINUS = 350, "−"
SERIF = ("Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif")
# Colour-blind-safe palette; levels and methods keep the same colour in every figure.
INK, GREY, LIGHT = "#1B2A41", "#8A94A6", "#E9EDF2"
LEVEL_COLORS = ("#9CC5A1", "#F2C14E", "#B23A48")
LEVEL_HATCH = ("", "//", "xx")
LEVEL_NAMES = ("u = 0", "u = 1", "u = 2")


class CommaFormatter(ScalarFormatter):
    """Tick labels with a decimal comma, as in the Russian text of the article."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def load_config(name: str) -> dict:
    return yaml.safe_load((CONFIG / f"{name}.yaml").read_text(encoding="utf-8"))


def save_config(name: str, values: dict) -> None:
    (CONFIG / f"{name}.yaml").write_text(yaml.safe_dump(values, allow_unicode=True, sort_keys=False), encoding="utf-8")


def setup() -> None:
    for option in ("max_rows", "max_columns", "width", "max_colwidth"):
        pd.set_option(f"display.{option}", None)
    GENERATED.mkdir(parents=True, exist_ok=True)
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    font = next(name for name in SERIF if name in installed)
    mpl.rcParams.update({
        "font.family": font, "font.size": 18, "axes.titlesize": 19, "axes.labelsize": 19,
        "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18, "legend.title_fontsize": 18,
        "figure.titlesize": 20, "figure.labelsize": 19, "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "axes.unicode_minus": True, "figure.dpi": DPI,
        "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.08,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.1,
        "hatch.linewidth": 0.7, "lines.linewidth": 2.2, "lines.markersize": 8,
    })


def num(x: float, digits: int = 3) -> str:
    """Fixed-point number with a decimal comma and a typographic minus."""
    text = f"{x:.{digits}f}"
    if float(text) == 0.0:
        text = f"{0.0:.{digits}f}"
    return text.replace("-", MINUS).replace(".", ",")


def comma_axes(*axes) -> None:
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(CommaFormatter(useOffset=False))


def _typographic(value):
    """Minus sign instead of the hyphen of negative numbers in the displayed copy."""
    if isinstance(value, float) and value < 0:
        return f"{value:.3f}".replace("-", MINUS)
    if isinstance(value, str):
        return re.sub(r"(?<![\w.–-])-(?=\d)", MINUS, value)
    return value


def save_table(table: pd.DataFrame, name: str) -> None:
    """Numeric results for the ``artifacts`` folder, six significant digits."""
    table.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.6g", na_rep="n/a")


def show_table(table: pd.DataFrame, caption: str) -> None:
    display(Markdown(f"**{caption}**"))
    display(table.map(_typographic))


def label_panels(axes) -> None:
    for i, ax in enumerate(np.ravel(axes)):
        letter = f"({chr(ord('a') + i)})"
        current = ax.get_xlabel()
        ax.set_xlabel(f"{current}\n{letter}" if current else letter)


def save_and_show(fig, name: str) -> None:
    """Save the figure at 350 dpi and show it at its physical size."""
    fig.canvas.draw()  # settles the constrained layout before the file is written
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    with PILImage.open(path) as image:
        width = image.width
    display(Image(filename=path, width=round(width / DPI * 96)))
