from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib as mpl
from lxml import etree
from matplotlib.text import Text


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
NSMAP = {None: SVG_NS, "xlink": XLINK_NS}
URL_REF_RE = re.compile(r"url\(#([^)]+)\)")


@dataclass(frozen=True)
class PublicationStyle:
    font_family: str = "Arial"
    base_font_size: float = 7.5
    label_size: float = 8.0
    tick_size: float = 7.0
    legend_size: float = 6.8
    title_size: float = 8.0
    panel_label_size: float = 10.0
    axes_linewidth: float = 1.0
    tick_width: float = 1.0
    tick_length: float = 4.0

    def rc_params(self) -> dict[str, object]:
        return {
            "svg.fonttype": "none",
            "font.family": self.font_family,
            "font.size": self.base_font_size,
            "axes.labelsize": self.label_size,
            "axes.titlesize": self.title_size,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "legend.fontsize": self.legend_size,
            "axes.linewidth": self.axes_linewidth,
            "xtick.major.width": self.tick_width,
            "ytick.major.width": self.tick_width,
            "xtick.major.size": self.tick_length,
            "ytick.major.size": self.tick_length,
            "savefig.transparent": True,
        }


def mm_to_inches(mm: float) -> float:
    return float(mm) / 25.4


def row_layout(
    names: list[str],
    width_ratios: list[float],
    *,
    y_mm: float,
    height_mm: float,
    figure_width_mm: float,
    left_mm: float,
    right_mm: float,
    gap_mm: float,
) -> dict[str, dict[str, float]]:
    if len(names) != len(width_ratios):
        raise ValueError("names and width_ratios must have the same length.")
    if not names:
        return {}

    inner_width = float(figure_width_mm) - float(left_mm) - float(right_mm) - float(gap_mm) * (len(names) - 1)
    if inner_width <= 0:
        raise ValueError("Panel row has no drawable width.")

    ratio_sum = sum(float(r) for r in width_ratios)
    if ratio_sum <= 0:
        raise ValueError("width_ratios must sum to a positive value.")

    x_mm = float(left_mm)
    boxes: dict[str, dict[str, float]] = {}
    for name, ratio in zip(names, width_ratios):
        width_mm = inner_width * float(ratio) / ratio_sum
        boxes[name] = {
            "x_mm": x_mm,
            "y_mm": float(y_mm),
            "width_mm": width_mm,
            "height_mm": float(height_mm),
        }
        x_mm += width_mm + float(gap_mm)
    return boxes


def restyle_figure(fig, style: PublicationStyle) -> None:
    for ax in fig.axes:
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=style.tick_size,
            width=style.tick_width,
            length=style.tick_length,
        )
        ax.xaxis.label.set_fontsize(style.label_size)
        ax.yaxis.label.set_fontsize(style.label_size)
        ax.title.set_fontsize(style.title_size)
        for spine in ax.spines.values():
            spine.set_linewidth(style.axes_linewidth)

        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(style.legend_size)
                text.set_fontfamily(style.font_family)
            if legend.get_title() is not None:
                legend.get_title().set_fontsize(style.legend_size)
                legend.get_title().set_fontfamily(style.font_family)

    for text in fig.findobj(match=lambda artist: isinstance(artist, Text)):
        text.set_fontfamily(style.font_family)


def resize_figure_to_box(fig, box: dict[str, float]) -> None:
    fig.set_size_inches(mm_to_inches(box["width_mm"]), mm_to_inches(box["height_mm"]), forward=True)


def configure_geometry_residual_panel(
    fig,
    ax_geom,
    ax_resid,
    style: PublicationStyle,
    *,
    z_max_um: float = 10.0,
    geometry_legend_loc: str = "upper right",
    geometry_legend_anchor: tuple[float, float] = (0.98, 0.98),
    residual_legend_loc: str = "upper right",
    residual_legend_anchor: tuple[float, float] = (0.98, 0.98),
    left: float = 0.13,
    right: float = 0.98,
    bottom: float = 0.14,
    top: float = 0.94,
    hspace: float = 0.20,
) -> None:
    ymin, _ = ax_geom.get_ylim()
    ax_geom.set_ylim(float(ymin), float(z_max_um))

    geom_handles, geom_labels = ax_geom.get_legend_handles_labels()
    if geom_handles:
        ax_geom.legend(
            geom_handles,
            geom_labels,
            frameon=False,
            loc=geometry_legend_loc,
            bbox_to_anchor=geometry_legend_anchor,
            borderaxespad=0.0,
        )

    resid_handles, resid_labels = ax_resid.get_legend_handles_labels()
    if resid_handles:
        ax_resid.legend(
            resid_handles,
            resid_labels,
            frameon=False,
            loc=residual_legend_loc,
            bbox_to_anchor=residual_legend_anchor,
            borderaxespad=0.0,
        )

    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, hspace=hspace)
    restyle_figure(fig, style)


def configure_standard_axes_panel(
    fig,
    style: PublicationStyle,
    *,
    left: float = 0.16,
    right: float = 0.98,
    bottom: float = 0.18,
    top: float = 0.94,
) -> None:
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    restyle_figure(fig, style)


def export_svg(fig, path: str | Path, style: PublicationStyle | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    style = style or PublicationStyle()
    with mpl.rc_context({"svg.fonttype": "none", "font.family": style.font_family}):
        fig.savefig(path, format="svg", bbox_inches=None, transparent=True)
    return path


def _view_box(root: etree._Element) -> tuple[float, float, float, float]:
    raw = root.get("viewBox")
    if raw:
        values = [float(value) for value in raw.replace(",", " ").split()]
        if len(values) != 4:
            raise ValueError(f"Invalid viewBox: {raw}")
        return tuple(values)  # type: ignore[return-value]

    width = float(root.get("width", "1").rstrip("pt"))
    height = float(root.get("height", "1").rstrip("pt"))
    return 0.0, 0.0, width, height


def _prefix_svg_ids(root: etree._Element, prefix: str) -> etree._Element:
    root = deepcopy(root)
    id_map: dict[str, str] = {}

    for element in root.iter():
        element_id = element.get("id")
        if element_id:
            new_id = f"{prefix}{element_id}"
            id_map[element_id] = new_id
            element.set("id", new_id)

    if not id_map:
        return root

    def replace_value(value: str) -> str:
        def repl(match: re.Match[str]) -> str:
            old_id = match.group(1)
            return f"url(#{id_map.get(old_id, old_id)})"

        value = URL_REF_RE.sub(repl, value)
        if value.startswith("#"):
            old_id = value[1:]
            if old_id in id_map:
                return f"#{id_map[old_id]}"
        return value

    for element in root.iter():
        for attr_name, attr_value in list(element.attrib.items()):
            element.set(attr_name, replace_value(attr_value))

    return root


def compose_svg_figure(
    panel_files: dict[str, str | Path],
    panel_boxes: dict[str, dict[str, float]],
    output_path: str | Path,
    *,
    figure_width_mm: float,
    figure_height_mm: float,
    panel_labels: dict[str, str] | None = None,
    label_dx_mm: float = 1.4,
    label_dy_mm: float = 3.0,
    label_style: PublicationStyle | None = None,
) -> Path:
    label_style = label_style or PublicationStyle()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap=NSMAP)
    root.set("version", "1.1")
    root.set("width", f"{figure_width_mm}mm")
    root.set("height", f"{figure_height_mm}mm")
    root.set("viewBox", f"0 0 {figure_width_mm} {figure_height_mm}")

    for index, name in enumerate(panel_boxes):
        if name not in panel_files:
            raise KeyError(f"Panel file missing for '{name}'.")

        box = panel_boxes[name]
        panel_root = etree.parse(str(panel_files[name])).getroot()
        panel_root = _prefix_svg_ids(panel_root, prefix=f"panel{index}_")
        view_box = _view_box(panel_root)

        nested = etree.SubElement(root, f"{{{SVG_NS}}}svg")
        nested.set("x", str(box["x_mm"]))
        nested.set("y", str(box["y_mm"]))
        nested.set("width", str(box["width_mm"]))
        nested.set("height", str(box["height_mm"]))
        nested.set("viewBox", " ".join(str(value) for value in view_box))
        nested.set("preserveAspectRatio", "none")

        for child in panel_root:
            nested.append(deepcopy(child))

        if panel_labels and name in panel_labels:
            text = etree.SubElement(root, f"{{{SVG_NS}}}text")
            text.set("x", str(box["x_mm"] + label_dx_mm))
            text.set("y", str(box["y_mm"] + label_dy_mm))
            text.set("font-family", label_style.font_family)
            text.set("font-size", str(label_style.panel_label_size))
            text.set("font-weight", "bold")
            text.text = panel_labels[name]

    tree = etree.ElementTree(root)
    tree.write(str(output_path), encoding="utf-8", xml_declaration=True)
    return output_path
