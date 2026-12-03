from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


SUPPLEMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUPPLEMENT_DIR.parents[1]
DEFAULT_OUTPUT_DIR = SUPPLEMENT_DIR / "outputs"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def ensure_output_dir(output_dir: str | Path | None = None) -> Path:
    output = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    if not output.is_absolute():
        output = SUPPLEMENT_DIR / output
    output.mkdir(parents=True, exist_ok=True)
    return output


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def require_path(path: str | Path, label: str | None = None) -> Path:
    resolved = Path(path)
    if not resolved.exists():
        name = label or str(resolved)
        raise FileNotFoundError(f"Missing cached input for {name}: {resolved}")
    return resolved


def first_existing(paths: Iterable[str | Path], label: str) -> Path:
    for path in paths:
        candidate = Path(path)
        if candidate.exists():
            return candidate
    joined = "\n  ".join(str(Path(p)) for p in paths)
    raise FileNotFoundError(f"No cached input found for {label}. Tried:\n  {joined}")


def read_image(path: str | Path) -> np.ndarray:
    return plt.imread(str(require_path(path)))


def show_image(ax, path: str | Path, title: str | None = None) -> None:
    image = read_image(path)
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.04,
        1.04,
        str(label).lower(),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )


def add_scalebar(ax, length: float, label: str | None = None, loc: str = "lower right") -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_min, x_max = min(x0, x1), max(x0, x1)
    y_min, y_max = min(y0, y1), max(y0, y1)
    pad_x = 0.08 * (x_max - x_min)
    pad_y = 0.08 * (y_max - y_min)
    if loc == "lower left":
        start = x_min + pad_x
        y = y_min + pad_y
    else:
        start = x_max - pad_x - float(length)
        y = y_min + pad_y
    ax.plot([start, start + float(length)], [y, y], color="black", lw=1.8, solid_capstyle="butt")
    if label:
        ax.text(start + 0.5 * float(length), y + 0.03 * (y_max - y_min), label, ha="center", va="bottom", fontsize=7)


def save_figure(fig, output_dir: str | Path | None, stem: str, formats=("png", "svg")) -> list[Path]:
    output = ensure_output_dir(output_dir)
    saved: list[Path] = []
    for ext in formats:
        path = output / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def copy_cached_file(source: str | Path, output_dir: str | Path | None, name: str | None = None) -> Path:
    src = require_path(source)
    output = ensure_output_dir(output_dir)
    dst = output / (name or src.name)
    shutil.copy2(src, dst)
    return dst


def write_manifest(output_dir: str | Path | None, stem: str, payload: dict) -> Path:
    output = ensure_output_dir(output_dir)
    path = output / f"{stem}_manifest.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    return path


def result_record(figure: str, files: Iterable[Path], cached_inputs: Iterable[Path], notes: str = "") -> dict:
    return {
        "figure": figure,
        "files": [str(Path(p)) for p in files],
        "cached_inputs": [str(Path(p)) for p in cached_inputs],
        "notes": notes,
    }
