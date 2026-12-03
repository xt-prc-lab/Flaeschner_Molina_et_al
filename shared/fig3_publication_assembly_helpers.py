from __future__ import annotations

import ast
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde, linregress, mannwhitneyu


def resolve_repo_root(start: Path | None = None) -> Path:
    if start is None:
        start = Path(__file__).resolve().parent
    if start.is_file():
        start = start.parent

    candidates = [start, *start.parents]
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "shared" / "FIG1_publication_helpers.py").exists() and (candidate / "figure_03").exists():
            return candidate
        if (
            (candidate / "Fig1" / "FIG1_publication_helpers.py").exists()
            and (candidate / "Fig2").exists()
            and (candidate / "Fig3").exists()
            and (candidate / "Materials").exists()
        ):
            return candidate
    raise FileNotFoundError("Could not locate the repository root.")


ROOT_DIR = resolve_repo_root()
FIG1_DIR = ROOT_DIR / "figure_01"
FIG2_DIR = ROOT_DIR / "figure_02"
FIG3_DIR = ROOT_DIR / "figure_03"
MATERIALS_DIR = ROOT_DIR / "figure_01" / "outputs"
DUAL_AXIS_STRAIN_DIR = FIG3_DIR / "outputs" / "dual_axis_strain"

for extra_path in (ROOT_DIR / "shared", FIG1_DIR, FIG2_DIR, FIG3_DIR):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import FIG1_publication_helpers as figpub
from nul62_shared_nuisance_fit import (
    cumulative_fraction_radius_table,
    cumulative_population_quantile_curves,
    prepare_observed_conditions,
    smooth_profile_matrix_for_objective,
)
from profile_simulation_fit_helpers import build_simulation_context, resolve_nul62_csv


DEFAULT_FIG3_CACHE_DIR = FIG3_DIR / "outputs" / "multi_experiment_overview"
DEFAULT_FIG2_RESULTS_DIR = (
    FIG2_DIR
    / "Nul62_clean_notebooks"
    / "sg_shared_ss_2x"
    / "intensity"
)


def default_publication_style() -> figpub.PublicationStyle:
    return figpub.PublicationStyle(
        font_family="Arial",
        base_font_size=8.2,
        label_size=8.8,
        tick_size=8.0,
        legend_size=7.3,
        title_size=8.8,
        panel_label_size=6.0,
        axes_linewidth=1.0,
        tick_width=1.0,
        tick_length=3.6,
    )


def default_hypo_material_strain_setting() -> dict[str, object]:
    return {
        "kN_top": 0.10,
        "kT_top": 0.10,
        "drive_top": 0.15,
        "top_shear_half_width": 4.0,
        "kN_bottom": 200.0,
        "kT_bottom": 0.010,
        "drive_bottom": 0.50,
        "bottom_shear_half_width": 7.0,
        "kT_base": 0.050,
        "Ks": 1.0,
        "hoop_level": 0.000,
        "mask_width": 0.22,
        "pref_smooth_width": 0.05,
        "bottom_mode": "soft",
        "bottom_normal_half_width": 7.0,
        "bottom_shear_center_shift": 0.0,
        "symmetrize_nucleus": False,
    }


def default_short_axis_hypo_material_strain_setting() -> dict[str, object]:
    return {
        "npz_before": str(MATERIALS_DIR / "hypoosm n1" / "average_shape_outputs" / "short_axis_spline_before.npz"),
        "npz_after": str(MATERIALS_DIR / "hypoosm n1" / "average_shape_outputs" / "short_axis_spline_after.npz"),
        "kN_bottom": 200.0,
        "kN_top": 0.10,
        "kT_base": 0.20,
        "kT_bottom": 0.80,
        "kT_top": 0.030,
        "Ks": 1.0,
        "hoop_level": 0.0,
        "drive_bottom": 0.0,
        "drive_top": 0.0,
        "mask_width": 0.35,
        "pref_smooth_width": 0.75,
        "bottom_mode": "soft",
        "bottom_normal_half_width": 8.0,
        "bottom_shear_half_width": 8.0,
        "bottom_shear_center_shift": 0.0,
        "top_shear_half_width": 4.0,
        "symmetrize_nucleus": False,
    }


def default_long_axis_hypo_material_strain_setting() -> dict[str, object]:
    return {
        **default_short_axis_hypo_material_strain_setting(),
        "npz_before": str(ROOT_DIR / "figure_01" / "outputs" / "average_shapes" / "hypoosm" / "spline_slice_before.npz"),
        "npz_after": str(ROOT_DIR / "figure_01" / "outputs" / "average_shapes" / "hypoosm" / "spline_slice_after.npz"),
    }


def default_hypo_material_strain_placeholder() -> dict[str, object]:
    base = default_hypo_material_strain_setting()
    return {
        "kind": "hypo_material_strain",
        "title": "",
        "settings": [
            {**base, "label": "strain 1", "color": "#1f77b4", "linestyle": "-", "linewidth": 1.9},
            {**base, "label": "strain 2", "color": "#ff7f0e", "linestyle": "--", "linewidth": 1.7},
            {**base, "label": "strain 3", "color": "#2ca02c", "linestyle": ":", "linewidth": 1.9},
        ],
        "xlabel": "signed arclength (um)",
        "ylabel": "strain",
        "show_title": False,
        "show_legend": True,
        "legend_loc": "upper right",
        "legend_fontsize": 5.0,
        "axis_label_fontsize": 6.7,
        "tick_fontsize": 5.6,
        "x_labelpad": 0.6,
        "y_labelpad": 1.0,
        "show_zero_line": True,
        "zero_line_color": "0.75",
        "zero_line_linewidth": 0.8,
        "ymax": 0.18,
        "ymin_floor": -0.04,
        "spine_linewidth": 1.0,
        "facecolor": "white",
    }


def default_hypo_axis_strain_comparison_placeholder() -> dict[str, object]:
    return {
        "kind": "hypo_axis_strain_compare",
        "title": "",
        "settings": [
            {
                "nucleus": "n1",
                "axis": "long",
                "kN_bottom": 200.0,
                "kN_top": 0.10,
                "kT_base": 0.20,
                "kT_bottom": 0.80,
                "kT_top": 0.030,
                "Ks": 1.0,
                "drive_bottom": 0.0,
                "drive_top": 0.0,
                "mask_width": 0.35,
                "pref_smooth_width": 0.75,
                "bottom_mode": "soft",
                "bottom_normal_half_width_neg": 8.0,
                "bottom_normal_half_width_pos": 8.0,
                "bottom_shear_half_width_neg": 8.0,
                "bottom_shear_half_width_pos": 8.0,
                "bottom_shear_center_shift": 0.0,
                "top_shear_half_width": 4.0,
                "symmetrize_nucleus": False,
                "model_x_shift": 0.0,
                "after_x_shift": 0.0,
                "label": "Long axis",
                "title": "",
                "color": "#1f77b4",
                "linestyle": "-",
                "linewidth": 1.9,
            },
            {
                "nucleus": "n1",
                "axis": "short",
                "kN_bottom": 200.0,
                "kN_top": 0.10,
                "kT_base": 0.20,
                "kT_bottom": 0.80,
                "kT_top": 0.030,
                "Ks": 1.0,
                "drive_bottom": 0.0,
                "drive_top": 0.0,
                "mask_width": 0.35,
                "pref_smooth_width": 0.75,
                "bottom_mode": "soft",
                "bottom_normal_half_width_neg": 8.0,
                "bottom_normal_half_width_pos": 8.0,
                "bottom_shear_half_width_neg": 8.0,
                "bottom_shear_half_width_pos": 8.0,
                "bottom_shear_center_shift": 0.0,
                "top_shear_half_width": 4.0,
                "symmetrize_nucleus": False,
                "model_x_shift": 0.0,
                "after_x_shift": 0.0,
                "label": "Short axis",
                "title": "",
                "color": "#d62728",
                "linestyle": "-",
                "linewidth": 1.9,
            },
        ],
        "normalize_x": False,
        "xlabel": "signed arclength from bottom contact center (um)",
        "ylabel": "strain; positive = dilation",
        "show_title": False,
        "show_legend": True,
        "legend_loc": "upper right",
        "legend_fontsize": 4.8,
        "axis_label_fontsize": 6.2,
        "tick_fontsize": 5.2,
        "title_fontsize": 6.3,
        "x_labelpad": 0.4,
        "y_labelpad": 0.8,
        "show_zero_line": True,
        "zero_line_color": "0.75",
        "zero_line_linewidth": 1.0,
        "x_limits": None,
        "y_limits": (-0.04, 0.18),
        "show_eps_shape": False,
        "show_shear_windows": False,
        "eps_total_label": "eps_total = eps_shape + Dv",
        "eps_shape_label": "eps_shape",
        "spine_linewidth": 1.0,
        "facecolor": "white",
    }


def default_dual_axis_long_material_strain_placeholder() -> dict[str, object]:
    return {
        "kind": "dual_axis_material_strain_exact",
        "title": "",
        "setting": {
            "nucleus": "n1",
            "axis": "long",
            "kN_bottom": 200.0,
            "kN_top": 0.10,
            "kT_base": 0.20,
            "kT_bottom": 0.80,
            "kT_top": 0.030,
            "Ks": 1.0,
            "drive_bottom": 0.0,
            "drive_top": 0.0,
            "mask_width": 0.35,
            "pref_smooth_width": 0.75,
            "bottom_mode": "soft",
            "bottom_normal_half_width_neg": 8.0,
            "bottom_normal_half_width_pos": 8.0,
            "bottom_shear_half_width_neg": 8.0,
            "bottom_shear_half_width_pos": 8.0,
            "bottom_shear_center_shift": 0.0,
            "top_shear_half_width": 4.0,
            "symmetrize_nucleus": False,
            "model_x_shift": 0.0,
            "after_x_shift": 0.0,
        },
        "axis_label_fontsize": 6.2,
        "tick_fontsize": 5.2,
        "legend_fontsize": 4.6,
        "x_labelpad": 0.4,
        "y_labelpad": 0.8,
        "y_limits": (-0.04, 0.18),
        "show_title": False,
        "show_legend": True,
        "legend_loc": "lower right",
        "spine_linewidth": 1.0,
        "facecolor": "white",
    }


def default_dual_axis_long_material_strain_series_placeholder() -> dict[str, object]:
    base_setting = dict(default_dual_axis_long_material_strain_placeholder()["setting"])
    base_setting["inflation_scale"] = 1.0
    return {
        "kind": "dual_axis_material_strain_series",
        "title": "",
        "settings": [
            {**base_setting, "label": "strain 1", "color": "#1f77b4", "linestyle": "-", "linewidth": 1.9},
            {**base_setting, "inflation_scale": 0.8, "label": "strain 2", "color": "#ff7f0e", "linestyle": "--", "linewidth": 1.8},
            {**base_setting, "inflation_scale": 0.6, "label": "strain 3", "color": "#2ca02c", "linestyle": ":", "linewidth": 1.9},
        ],
        "xlabel": "signed arclength from bottom contact center (um)",
        "ylabel": "strain; positive = dilation",
        "y_limits": (-0.04, 0.18),
        "show_title": False,
        "show_legend": True,
        "legend_loc": "upper right",
        "legend_fontsize": 4.6,
        "axis_label_fontsize": 6.2,
        "tick_fontsize": 5.2,
        "x_labelpad": 0.4,
        "y_labelpad": 0.8,
        "show_zero_line": True,
        "zero_line_color": "0.75",
        "zero_line_linewidth": 1.0,
        "spine_linewidth": 1.0,
        "facecolor": "white",
        "show_shear_windows": True,
    }


def default_nup62_osmotic_long_axis_placeholder() -> dict[str, object]:
    return {
        "kind": "axis_profile",
        "dataset_root": str(FIG3_DIR / "Isotonic shocks - Nup62"),
        "axis_key": "b",
        "n_bins": 12,
        "axis_section": (0.0, 1.0),
        "mirror_about_zero": True,
        "strip_half_width_um": None,
        "strip_half_width_norm": None,
        "pixel_size_um": 0.108,
        "agg": "mean",
        "plot_diameter": True,
        "cutoff": 50,
        "max_cluster_size": 5e5,
        "expectation_smooth_window": 1,
        "derivative_smooth_window": 1,
        "exclude_subconditions": ["3.5"],
        "include_subconditions": None,
        "condition_order": ["Condition 1", "Condition 2", "Condition 3"],
        "condition_titles": {
            "Condition 1": "Hyper",
            "Condition 2": "Iso",
            "Condition 3": "Hypo",
        },
        "light_palette": {
            "Condition 1": "#1f77b4",
            "Condition 2": "#7f7f7f",
            "Condition 3": "#d62728",
        },
        "dark_palette": {
            "Condition 1": "#1b4f72",
            "Condition 2": "#424949",
            "Condition 3": "#922b21",
        },
        "xlabel": r"y_local/b",
        "ylabel": "Mean NPC diameter (nm)",
        "show_title": False,
        "title": "Osmotic shocks: along long axis",
        "show_legend": True,
        "legend_loc": "upper right",
        "legend_fontsize": 4.3,
        "show_stats_in_legend": False,
        "axis_label_fontsize": 6.2,
        "tick_fontsize": 5.2,
        "x_labelpad": 0.6,
        "y_labelpad": 1.2,
        "point_size": 16.0,
        "band_alpha": 0.18,
        "y_limits": (43.0, 51.0),
        "spine_linewidth": 1.0,
        "facecolor": "white",
    }


def default_nup62_hypo_long_short_overlay_placeholder() -> dict[str, object]:
    return {
        "kind": "axis_profile_long_short_compare",
        "dataset_root": str(FIG3_DIR / "Isotonic shocks - Nup62"),
        "condition_name": "Condition 3",
        "long_axis_key": "b",
        "short_axis_key": "a",
        "n_bins": 12,
        "axis_section": (0.0, 1.0),
        "mirror_about_zero": True,
        "strip_half_width_um": None,
        "strip_half_width_norm": None,
        "pixel_size_um": 0.108,
        "agg": "mean",
        "plot_diameter": True,
        "cutoff": 50,
        "max_cluster_size": 5e5,
        "expectation_smooth_window": 1,
        "derivative_smooth_window": 1,
        "exclude_subconditions": ["3.5"],
        "include_subconditions": None,
        "xlabel": "Normalized axis position",
        "ylabel": "Nup62 diameter (nm)",
        "show_title": False,
        "show_legend": True,
        "legend_loc": "upper right",
        "legend_fontsize": 4.9,
        "axis_label_fontsize": 6.7,
        "tick_fontsize": 5.6,
        "x_labelpad": 0.6,
        "y_labelpad": 1.4,
        "point_size": 16.0,
        "line_width": 1.8,
        "band_alpha": 0.18,
        "long_label": "Long axis",
        "short_label": "Short axis",
        "long_light_color": "#d14b4b",
        "long_dark_color": "#922b21",
        "short_light_color": "#2d79b5",
        "short_dark_color": "#1b4f72",
        "y_limits": (43.0, 51.0),
        "spine_linewidth": 1.0,
        "facecolor": "white",
    }


def default_selected_fig3_experiments(root_dir: Path | None = None) -> dict[str, dict[str, object]]:
    root_dir = resolve_repo_root(root_dir)
    cache_dir = root_dir / "figure_03" / "outputs" / "multi_experiment_overview"
    return {
        "nup62": {
            "name": "Isotonic shocks - Nup62",
            "output_stub": "isotonic_shocks_nup62",
            "saved_tables_dir": cache_dir,
            "condition_order": ["Condition 1", "Condition 2", "Condition 3"],
            "condition_label_map": {
                "Condition 1": "Hyper",
                "Condition 2": "Iso",
                "Condition 3": "Hypo",
            },
            "violin_color_map": {
                "Condition 1": "#2d79b5",
                "Condition 2": "#8f979d",
                "Condition 3": "#d14b4b",
            },
            "violin_point_color_map": {
                "Condition 1": "#1f5d8b",
                "Condition 2": "#222222",
                "Condition 3": "#b63232",
            },
            "delaunay_point_color_map": {
                "Condition 1": "#1f5d8b",
                "Condition 2": "#4d5358",
                "Condition 3": "#b63232",
            },
            "violin_value_column": "bootstrapped_mean_exp_radius",
            "violin_y_label": "Mean NPC diameter (nm)",
            "violin_y_limits": (40.0, 60.0),
            "panel_title": "Nup62",
            "delaunay_panel_title": "Nup62 Delaunay",
            "delaunay_y_label": "Mean NPC diameter (nm)",
            "delaunay_x_limits": (100.0, 400.0),
            "delaunay_y_limits": (40.0, 60.0),
            "delaunay_legend_title": "Condition",
            "delaunay_settings": {
                "x_column": "group_npc_dist",
                "y_column": "group_mean_expectation_radius",
            },
        },
        "mab414": {
            "name": "Isotonic shocks - Mab414",
            "output_stub": "isotonic_shocks_mab414",
            "saved_tables_dir": cache_dir,
            "condition_order": ["Condition 7", "Condition 2", "Condition 8"],
            "condition_label_map": {
                "Condition 7": "Hyper",
                "Condition 2": "Iso",
                "Condition 8": "Hypo",
            },
            "violin_color_map": {
                "Condition 7": "#2d79b5",
                "Condition 2": "#8f979d",
                "Condition 8": "#f28c8c",
            },
            "violin_point_color_map": {
                "Condition 7": "#1f5d8b",
                "Condition 2": "#222222",
                "Condition 8": "#d63232",
            },
            "delaunay_point_color_map": {
                "Condition 7": "#1f5d8b",
                "Condition 2": "#4d5358",
                "Condition 8": "#d63232",
            },
            "violin_value_column": "bootstrapped_mean_exp_radius",
            "violin_y_label": "Mean NPC diameter (nm)",
            "violin_y_limits": (15.0, 35.0),
            "panel_title": "Mab414",
            "delaunay_panel_title": "Mab414 Delaunay",
            "delaunay_y_label": "Mean NPC diameter (nm)",
            "delaunay_x_limits": (100.0, 400.0),
            "delaunay_y_limits": (15.0, 35.0),
            "delaunay_legend_title": "Condition",
            "delaunay_settings": {
                "x_column": "group_npc_dist",
                "y_column": "group_mean_expectation_radius",
            },
        },
    }


def default_violin_assembly_config(root_dir: Path | None = None) -> dict[str, object]:
    root_dir = resolve_repo_root(root_dir)
    return {
        "figure_width_mm": 100.0,
        "figure_height_mm": 45.0,
        "margins_mm": {"left": 5.0, "right": 3.0, "top": 3.0, "bottom": 6.5},
        "gap_mm": 24.0,
        "panel_ratios": [1.0, 1.0],
        "panel_adjust": {"left": 0.20, "right": 0.98, "bottom": 0.28, "top": 0.88},
        "panel_labels": {
            "violin_nup62": "A",
            "violin_mab414": "B",
        },
        "show_panel_labels": False,
        "panel_label_dx_mm": 1.2,
        "panel_label_dy_mm": 2.5,
        "panel_dir_name": "figure_violin_panels",
        "final_svg_name": "paper_violin_assembly.svg",
        "figure_settings": {
            "panel_title_fontsize": 8.8,
            "axis_label_fontsize": 8.8,
            "tick_fontsize": 8.0,
            "annotation_fontsize": 7.0,
            "violin_point_size": 2.6,
            "violin_jitter": 0.12,
            "violin_plot_mode": "raw_npcs",
            "condition_spacing": 0.70,
            "condition_x_padding": 0.30,
            "npc_violin_halfwidth": 0.38,
            "npc_point_size": 1.8,
            "npc_point_alpha": 0.22,
            "npc_density_seed": 0,
            "nucleus_point_jitter": 0.12,
            "nucleus_point_size": 5.8,
            "nucleus_point_alpha": 0.95,
            "nucleus_point_seed": 123,
            "violin_summary_marker_size": 4.0,
            "violin_width": 0.85,
            "violin_cut": 2.0,
            "violin_bw_adjust": 1.9,
            "violin_preserve_auto_lower": True,
            "violin_density_norm": "width",
            "violin_common_norm": False,
            "violin_capsize": 2.6,
            "violin_bracket_height_fraction": 0.040,
            "violin_bracket_start_fraction": 0.12,
            "violin_bracket_spacing_fraction": 0.080,
            "violin_bracket_scale": "axis",
            "violin_xtick_rotation": 0,
            "show_violin_stats": True,
            "show_panel_titles": False,
            "show_y_label": True,
            "show_x_tick_labels": True,
        },
        "experiments": default_selected_fig3_experiments(root_dir),
    }


def default_multi_panel_assembly_config(root_dir: Path | None = None) -> dict[str, object]:
    root_dir = resolve_repo_root(root_dir)
    violin_defaults = default_violin_assembly_config(root_dir)
    return {
        "figure_width_mm": 175.0,
        "figure_height_mm": 170.0,
        "margins_mm": {"left": 7.0, "right": 4.5, "top": 5.5, "bottom": 6.5},
        "row_gap_mm": 8.0,
        "column_gap_mm": 8.0,
        "row1_column_gap_mm": 10.0,
        "top_column_gap_mm": 14.0,
        "bottom_column_gap_mm": 10.5,
        "row4_column_gap_mm": 10.5,
        "heatmap_gap_mm": 3.0,
        "heatmap_colorbar_ratio": 0.048,
        "row_height_ratios": [0.55, 1.0, 0.9, 0.78],
        "row1_ratios": [0.75, 1.0, 1.0],
        "top_row_height_fraction": 0.53,
        "top_row_ratios": [2.65, 1.25, 0.85],
        "bottom_row_ratios": [0.95, 0.95, 1.25, 1.25],
        "row4_ratios": [1.0, 1.0],
        "panel_labels": {
            "row1_placeholder": "a",
            "violin_nup62": "b",
            "violin_mab414": "c",
            "hyper_heatmaps": "d",
            "profile_overlay": "e",
            "sencyt_violin": "f",
            "row3_leading_placeholder": "g",
            "delaunay_nup62": "h",
            "delaunay_mab414": "i",
            "placeholder_1": "j",
            "placeholder_2": "k",
            "row4_panel_1": "l",
            "row4_panel_2": "m",
            "row4_panel_3": "n",
        },
        "show_panel_labels": False,
        "panel_label_dx_mm": 1.2,
        "panel_label_dy_mm": 2.5,
        "panel_dir_name": "figure_multipanel_panels",
        "final_svg_name": "paper_multipanel_assembly.svg",
        "heatmaps": {
            "condition_name": "Condition 3",
            "panel_titles": ("Experiment", "Simulation"),
            "cmap": "viridis",
            "vmin": 0.0,
            "vmax": 1.0,
            "interpolation": "bicubic",
            "xlabel": "Radius (nm)",
            "xaxis_position": "bottom",
            "ylabel": "Normalized curve index q",
            "radius_bin_to_nm": 1.0,
            "show_y_axis": True,
            "show_y_ticks": False,
            "show_y_tick_labels": False,
            "title_fontsize": 7.0,
            "show_titles": True,
            "show_simulated_y_axis": False,
            "show_colorbars": False,
            "show_shared_colorbar": True,
            "colorbar_label": "",
            "colorbar_fraction": 0.035,
            "colorbar_pad": 0.015,
            "colorbar_tick_size": 5.0,
            "colorbar_tick_length": 0.0,
            "colorbar_tick_position": "left",
            "colorbar_ticks": (0.0, 1.0),
            "colorbar_ticklabels": ("0", "1"),
            "colorbar_title": "intensity",
            "colorbar_title_position": "top",
            "colorbar_title_pad": 1.5,
            "colorbar_title_fontsize": 5.0,
            "x_limits": (0.0, 60.0),
            "show_reference_radius": False,
            "reference_radius_bin": None,
            "cumulative_max_radius_bin": 40.0,
            "quantile_display": "survival",
            "guide_quantiles": (0.25,),
            "guide_color": "white",
            "guide_linestyle": ":",
            "guide_linewidth": 0.8,
            "guide_alpha": 0.65,
            "guide_label": True,
            "guide_label_side": "left",
            "guide_label_dx": 1.1,
            "guide_label_fontsize": 5.6,
            "guide_label_format": "q={percent:.0f}%",
            "highlight_quantile": 0.25,
            "show_highlight_line": False,
            "highlight_condition": "Condition 3",
            "highlight_fractions": (0.30,),
            "show_highlight_marker": False,
            "highlight_color": "#d62728",
            "highlight_marker_size": 18.0,
            "highlight_marker_edgecolor": "white",
            "highlight_marker_linewidth": 0.8,
            "highlight_marker_fill_alpha": 0.62,
            "highlight_simulated_color": "#d946ef",
            "highlight_simulated_marker_edgecolor": "white",
            "highlight_simulated_marker_fill_alpha": 0.62,
            "highlight_fraction_labels": False,
            "highlight_label_fontsize": 5.8,
            "highlight_label_dx": 1.2,
            "highlight_line_linestyle": ":",
            "show_radius_drop_line": False,
            "radius_drop_y": 0.98,
            "radius_drop_line_color": None,
            "radius_drop_linewidth": 0.8,
            "radius_drop_linestyle": "-",
            "show_radius_label": False,
            "radius_label_format": r"$x_{{{fraction_pct}\%}}$={radius:.1f} nm",
            "radius_label_y": 0.96,
            "radius_label_dx": 1.0,
            "radius_label_fontsize": 5.8,
            "radius_label_color": "white",
            "show_profile_inset": True,
            "profile_display_mode": "below",
            "profile_above_height_ratio": 0.34,
            "profile_above_hspace": 0.16,
            "profile_above_facecolor": (1.0, 1.0, 1.0, 0.0),
            "profile_above_ymax": 1.05,
            "profile_above_xlabel_fontsize": 6.0,
            "profile_above_xtick_fontsize": 5.5,
            "profile_above_xlabel_pad": 0.5,
            "profile_overlay_y0": 0.48,
            "profile_overlay_height": 0.24,
            "profile_overlay_band_alpha": 0.12,
            "profile_overlay_curve_linewidth": 2.0,
            "profile_overlay_marker_size": 18.0,
            "profile_inset_bounds": (0.44, 0.27, 0.52, 0.43),
            "profile_inset_x_limits": (0.0, 40.0),
            "profile_inset_row_source": "nearest_enclosing_radius",
            "profile_inset_row_index_shift": 0,
            "profile_inset_row_index_shift_simulated": 3,
            "profile_inset_curve_color": "black",
            "profile_inset_curve_linewidth": 0.8,
            "profile_inset_radius_linewidth": 0.8,
            "profile_inset_shade_alpha": 0.18,
            "profile_inset_facecolor": (1.0, 1.0, 1.0, 0.78),
            "profile_inset_edgecolor": "white",
            "profile_inset_label": r"$I(r)$",
            "profile_inset_title_fontsize": 6.1,
            "profile_inset_fraction_label": "p={fraction_pct}%",
            "profile_inset_show_radius_label": False,
            "profile_inset_radius_label_format": r"$x_{{{fraction_pct}\%}}$={radius:.1f} nm",
            "profile_inset_radius_label_position": "below_inset",
            "profile_inset_radius_label_x": 0.04,
            "profile_inset_radius_label_y_offset": 0.035,
            "profile_inset_label_fontsize": 5.2,
            "profile_inset_fraction_fontsize": 5.2,
            "profile_inset_show_radius_marker_label": True,
            "profile_inset_radius_marker_label": r"$r_e$",
            "profile_inset_radius_marker_fontsize": 5.6,
            "profile_inset_radius_marker_y": -0.06,
            "profile_inset_radius_marker_bbox": {"facecolor": "white", "edgecolor": "none", "alpha": 0.62, "pad": 0.15},
            "profile_inset_hide_ticks": True,
            "adjust": {"left": 0.09, "right": 0.98, "bottom": 0.20, "top": 0.86, "wspace": 0.55},
        },
        "profiles": {
            "selected_conditions": ("Condition 1", "Condition 3"),
            "display_labels": {
                "Condition 1": "Hyper",
                "Condition 3": "Hypo",
            },
            "colors": {
                "Condition 1": "#1f77b4",
                "Condition 3": "#d62728",
            },
            "simulated_colors": {
                "Condition 1": "#17becf",
                "Condition 3": "#d946ef",
            },
            "selected_fractions": (0.10, 0.30),
            "x_label": r"Radius $r_e$ enclosing p% intensity (nm)",
            "y_label": "Larger-radius profiles (%)",
            "radius_bin_to_nm": 1.0,
            "title": "Cumulative radius quantiles",
            "show_title": False,
            "max_radius_bin": 40.0,
            "smoothing_sigma_bins": 1.0,
            "representation": "intensity",
            "quantile_display": "direct",
            "guide_quantiles": (0.75,),
            "boundary_guides": (),
            "boundary_guide_color": "0.80",
            "boundary_guide_alpha": 0.65,
            "boundary_guide_linewidth": 0.6,
            "guide_label": False,
            "guide_color": "0.70",
            "guide_alpha": 0.55,
            "guide_linewidth": 0.7,
            "highlight_quantile": 0.75,
            "highlight_condition": "Condition 3",
            "highlight_fractions": (0.30,),
            "highlight_marker_size": 18.0,
            "highlight_color": "#d62728",
            "highlight_marker_edgecolor": "#7f1d1d",
            "highlight_marker_linewidth": 0.8,
            "highlight_marker_fill_alpha": 0.62,
            "highlight_simulated_color": None,
            "highlight_simulated_marker_edgecolor": None,
            "highlight_simulated_marker_fill_alpha": 0.62,
            "highlight_fraction_labels": False,
            "highlight_label_fontsize": 5.8,
            "highlight_label_dx": 0.8,
            "show_radius_drop_line": True,
            "show_simulated_radius_drop_line": True,
            "radius_drop_y": 0.98,
            "radius_drop_linewidth": 0.8,
            "radius_drop_linestyle": "-",
            "show_radius_label": True,
            "radius_label_format": r"$x_{{{fraction_pct}\%}}$={radius:.1f} nm",
            "radius_label_y": 0.96,
            "radius_label_dx": -0.35,
            "radius_label_ha": "right",
            "radius_label_fontsize": 5.8,
            "y_limits": (1.18, 0.0),
            "x_limits": (3.0, 30.0),
            "y_ticks": (0.0, 0.25, 0.5, 0.75, 1.0),
            "y_tick_labels": ("100", "75", "50", "25", "0"),
            "observed_linewidth": 1.9,
            "simulated_linewidth": 1.7,
            "legend_fontsize": 5.3,
            "legend_ncol": 1,
            "legend_loc": "upper right",
            "legend_handlelength": 1.2,
            "legend_columnspacing": 0.8,
            "legend_labelspacing": 0.18,
            "fraction_legend_suffix": "",
            "include_fraction_legend": False,
            "show_fraction_labels_below": True,
            "fraction_label_y": 1.10,
            "fraction_label_anchor_y": 0.98,
            "fraction_label_fontsize": 6.0,
            "fraction_label_color": "0.15",
            "fraction_label_format": "p={fraction_pct}%",
            "fraction_label_show_span": True,
            "fraction_label_span_y": 1.04,
            "fraction_label_span_color": "0.35",
            "fraction_label_span_linewidth": 0.8,
            "fraction_group_label": "",
            "fraction_group_label_dx": 2.4,
            "fraction_group_label_fontsize": 6.0,
            "fraction_group_label_color": "0.15",
            "fraction_alpha": {
                0.10: 0.50,
                0.30: 0.76,
            },
            "adjust": {"left": 0.18, "right": 0.98, "bottom": 0.20, "top": 0.86},
        },
        "sencyt": {
            "source_mode": "hyperhypo_rows",
            "data_path": root_dir / "Materials" / "HyperHypo_traces.xlsx",
            "hyper_path": root_dir / "Materials" / "Hyperosmotic shocks_quantifications.xlsx",
            "hypo_path": root_dir / "Materials" / "Hypoosmotic shocks_quantifications.xlsx",
            "use_normalized": False,
            "first_timepoint": 0,
            "last_timepoint": -1,
            "hyper_label": "Hyper",
            "iso_label": "Iso",
            "hypo_label": "Hypo",
            "row_name_map": {
                "Hyper": "Hyper_t_end",
                "Iso": ["Hyper_t_0", "Hypo_t_0"],
                "Hypo": "Hypo_t_end",
            },
            "data_layout": "rows",
            "condition_name_column": 0,
            "condition_order": ["Hyper", "Iso", "Hypo"],
            "palette": {
                "Hyper": "#2d79b5",
                "Iso": "#8f979d",
                "Hypo": "#d14b4b",
            },
            "point_palette": {
                "Hyper": "#1f5d8b",
                "Iso": "#4d5358",
                "Hypo": "#b63232",
            },
            "ylabel": "N/C ratio",
            "title": "Hypo/Hyper shocks",
            "show_title": False,
            "y_limits": (0.5, 3.0),
            "plot_mode": "scatter_only",
            "remove_values_above": 3.0,
            "point_size": 2.5,
            "jitter": 0.10,
            "violin_cut": 2.0,
            "violin_bw_adjust": 1.4,
            "violin_preserve_auto_lower": True,
            "violin_linewidth": 1.0,
            "annotation_fontsize": 5.4,
            "stats_pairs": [("Hyper", "Iso"), ("Iso", "Hypo")],
            "adjust": {"left": 0.24, "right": 0.98, "bottom": 0.20, "top": 0.86},
        },
        "delaunay": {
            "panel_adjust": {"left": 0.19, "right": 0.98, "bottom": 0.20, "top": 0.86},
            "figure_settings": {
                "panel_title_fontsize": 7.0,
                "axis_label_fontsize": 7.0,
                "tick_fontsize": 6.4,
                "annotation_fontsize": 5.3,
                "delaunay_point_size": 7.5,
                "legend_marker_size": 5.5,
                "regression_linewidth": 1.3,
                "show_delaunay_stats": True,
                "show_panel_titles": False,
                "delaunay_stats_fields": ("n", "r", "p"),
            },
        },
        "violin_row": {
            "placeholder": {
                "kind": "image",
                "title": "",
                "image_path": None,
            },
            "figure_settings": dict(violin_defaults["figure_settings"]),
        },
        "row3_leading_placeholder": None,
        "placeholders": [
            default_dual_axis_long_material_strain_placeholder(),
            default_nup62_osmotic_long_axis_placeholder(),
        ],
        "row4_panels": [
            default_hypo_axis_strain_comparison_placeholder(),
            default_nup62_hypo_long_short_overlay_placeholder(),
        ],
        "placeholder_style": {
            "facecolor": "#fafafa",
            "edgecolor": "#bbbbbb",
            "text_color": "#666666",
            "linewidth": 1.0,
            "adjust": {"left": 0.06, "right": 0.94, "bottom": 0.10, "top": 0.90},
        },
        "experiments": default_selected_fig3_experiments(root_dir),
    }


def _require_keys(config: dict[str, object], keys: tuple[str, ...], label: str) -> None:
    missing = [key for key in keys if key not in config]
    if missing:
        raise KeyError(f"Missing {label} keys: {missing}")


def _format_p_value(value: float) -> str:
    if not np.isfinite(value):
        return "p=nan"
    if value < 0.001:
        return "p<0.001"
    return f"p={value:.3f}"


def _ensure_float_tuple(values: tuple[float, float] | list[float] | None) -> tuple[float, float] | None:
    if values is None:
        return None
    return (float(values[0]), float(values[1]))


def _color_with_alpha(color: str, alpha: float) -> tuple[float, float, float, float]:
    red, green, blue, _ = mcolors.to_rgba(color)
    return (red, green, blue, float(alpha))


def _interp_curve_at_y(display_y: float, y_values: np.ndarray, x_values: np.ndarray) -> float:
    y_values = np.asarray(y_values, dtype=float)
    x_values = np.asarray(x_values, dtype=float)
    order = np.argsort(y_values)
    return float(np.interp(float(display_y), y_values[order], x_values[order]))


def _display_quantile(values: float | np.ndarray, mode: str) -> float | np.ndarray:
    quantiles = np.asarray(values, dtype=float)
    normalized_mode = str(mode).lower().replace("_", "-")
    if normalized_mode in {"direct", "q", "quantile"}:
        displayed = quantiles
    elif normalized_mode in {"survival", "1-q", "one-minus-q", "row-from-top"}:
        displayed = 1.0 - quantiles
    else:
        raise ValueError("quantile_display must be 'direct' or 'survival'.")
    if np.isscalar(values):
        return float(displayed)
    return displayed


def _analysis_quantile_from_display(values: float | np.ndarray, mode: str) -> float | np.ndarray:
    display_quantiles = np.asarray(values, dtype=float)
    normalized_mode = str(mode).lower().replace("_", "-")
    if normalized_mode in {"direct", "q", "quantile"}:
        analysis_quantiles = display_quantiles
    elif normalized_mode in {"survival", "1-q", "one-minus-q", "row-from-top"}:
        analysis_quantiles = 1.0 - display_quantiles
    else:
        raise ValueError("quantile_display must be 'direct' or 'survival'.")
    if np.isscalar(values):
        return float(analysis_quantiles)
    return analysis_quantiles


def _gridspec_space_fraction(gap_mm: float, span_mm: float, ratios: list[float] | tuple[float, ...]) -> float:
    ratios = [float(value) for value in ratios]
    if not ratios:
        return 0.0
    if len(ratios) == 1:
        return 0.0
    drawable_span = max(float(span_mm) - float(gap_mm) * (len(ratios) - 1), 1.0)
    avg_panel_span = drawable_span / len(ratios)
    return float(gap_mm) / max(avg_panel_span, 1.0)


def _resolve_condition_order(frame: pd.DataFrame, configured_order: list[str]) -> list[str]:
    available = set(frame["condition"].dropna().tolist())
    return [condition for condition in configured_order if condition in available]


def _read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Could not find cached table: {path}")
    return pd.read_csv(path)


def _parse_serialized_numeric_sequence(value: object) -> list[float]:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        numeric = pd.to_numeric(pd.Series(list(value)), errors="coerce").dropna()
        return [float(v) for v in numeric.tolist()]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            parsed_array = np.fromstring(text[1:-1], sep=",", dtype=float)
            parsed_array = parsed_array[np.isfinite(parsed_array)]
            if parsed_array.size:
                return [float(v) for v in parsed_array.tolist()]
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple, np.ndarray)):
            numeric = pd.to_numeric(pd.Series(list(parsed)), errors="coerce").dropna()
            return [float(v) for v in numeric.tolist()]
        numeric = pd.to_numeric(pd.Series([text]), errors="coerce").dropna()
        return [float(v) for v in numeric.tolist()]
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").dropna()
    return [float(v) for v in numeric.tolist()]


def _expand_underlying_violin_values(
    summary_df: pd.DataFrame,
    experiment: dict[str, object],
) -> pd.DataFrame:
    raw_column = str(experiment.get("violin_raw_values_column", "expectation_radius"))
    rows: list[dict[str, object]] = []
    for row in summary_df.itertuples(index=False):
        values = _parse_serialized_numeric_sequence(getattr(row, raw_column, None))
        if not values:
            continue
        for value in values:
            rows.append(
                {
                    "condition": getattr(row, "condition"),
                    "condition_name": getattr(row, "condition_name", getattr(row, "condition")),
                    "sub_condition": getattr(row, "sub_condition", ""),
                    "raw_value": float(value),
                }
            )
    return pd.DataFrame(rows)


def _density_shaped_offsets(y_values: np.ndarray, half_width: float, random_seed: int) -> np.ndarray:
    y_values = np.asarray(y_values, dtype=float)
    if y_values.size == 0:
        return np.array([], dtype=float)

    rng = np.random.default_rng(int(random_seed))
    if y_values.size < 3 or np.allclose(y_values, y_values[0]):
        return rng.uniform(-half_width, half_width, size=y_values.size)

    try:
        density = gaussian_kde(y_values)(y_values)
    except Exception:
        return rng.uniform(-half_width, half_width, size=y_values.size)

    max_density = float(np.nanmax(density))
    if not np.isfinite(max_density) or max_density <= 0.0:
        return rng.uniform(-half_width, half_width, size=y_values.size)

    normalized_widths = np.clip(density / max_density, 0.05, 1.0) * float(half_width)
    return np.array([rng.uniform(-width, width) for width in normalized_widths], dtype=float)


def _recompute_pairwise_stats_from_raw_values(
    raw_df: pd.DataFrame,
    condition_order: list[str],
    template_pairwise_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    if not template_pairwise_df.empty and {"condition_a", "condition_b"}.issubset(template_pairwise_df.columns):
        candidate_pairs = [
            (str(row.condition_a), str(row.condition_b))
            for row in template_pairwise_df.itertuples(index=False)
            if str(row.condition_a) in condition_order and str(row.condition_b) in condition_order
        ]
    else:
        candidate_pairs = [
            (condition_order[index_a], condition_order[index_b])
            for index_a in range(len(condition_order))
            for index_b in range(index_a + 1, len(condition_order))
        ]
    for condition_a, condition_b in candidate_pairs:
        if (condition_a, condition_b) in seen_pairs:
            continue
        seen_pairs.add((condition_a, condition_b))
        values_a = raw_df.loc[raw_df["condition"] == condition_a, "raw_value"].dropna().to_numpy(dtype=float)
        values_b = raw_df.loc[raw_df["condition"] == condition_b, "raw_value"].dropna().to_numpy(dtype=float)
        if values_a.size == 0 or values_b.size == 0:
            continue
        p_value = float(mannwhitneyu(values_a, values_b, alternative="two-sided").pvalue)
        rows.append(
            {
                "condition_a": condition_a,
                "condition_b": condition_b,
                "n_a": int(values_a.size),
                "n_b": int(values_b.size),
                "stat_test": "mann-whitney",
                "p_value": p_value,
                "marker": _significance_marker(p_value),
            }
        )
    return pd.DataFrame(rows)


def load_saved_fig3_experiment_tables(experiment: dict[str, object]) -> dict[str, pd.DataFrame]:
    _require_keys(
        experiment,
        (
            "output_stub",
            "saved_tables_dir",
        ),
        "experiment",
    )
    output_stub = str(experiment["output_stub"])
    saved_tables_dir = Path(experiment["saved_tables_dir"])
    return {
        "summary_df": _read_required_csv(saved_tables_dir / f"{output_stub}_violin_summary.csv"),
        "pairwise_df": _read_required_csv(saved_tables_dir / f"{output_stub}_violin_pairwise_stats.csv"),
        "delaunay_plot_df": _read_required_csv(saved_tables_dir / f"{output_stub}_delaunay_neighbor_groups_points.csv"),
        "delaunay_stats_df": _read_required_csv(saved_tables_dir / f"{output_stub}_delaunay_neighbor_groups_stats.csv"),
    }


def load_selected_fig3_data(
    experiments: dict[str, dict[str, object]],
    *,
    use_saved_fig3_tables: bool = True,
) -> dict[str, dict[str, pd.DataFrame]]:
    if not use_saved_fig3_tables:
        raise RuntimeError(
            "This assembly notebook is wired to the saved Fig3 summary tables. "
            "Refresh those tables from Compare_Fig3_experiments_violin_and_local_delaunay.ipynb first."
        )
    return {
        name: load_saved_fig3_experiment_tables(experiment)
        for name, experiment in experiments.items()
    }


def plot_cached_violin_panel(
    ax: plt.Axes,
    summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    experiment: dict[str, object],
    figure_settings: dict[str, object],
) -> None:
    condition_order = _resolve_condition_order(summary_df, list(experiment["condition_order"]))
    violin_palette = {condition: experiment["violin_color_map"][condition] for condition in condition_order}
    point_palette = {condition: experiment["violin_point_color_map"][condition] for condition in condition_order}
    value_column = str(experiment["violin_value_column"])
    plot_mode = str(figure_settings.get("violin_plot_mode", "raw_npcs")).lower()
    orientation = str(figure_settings.get("violin_orientation", "vertical")).lower()
    horizontal = orientation in {"horizontal", "h"}
    raw_df = _expand_underlying_violin_values(summary_df, experiment)
    using_raw_npcs = plot_mode in {"raw_npcs", "npcs", "points_only", "strip"} and not raw_df.empty

    if using_raw_npcs:
        condition_spacing = float(figure_settings.get("condition_spacing", 0.58))
        center = 0.5 * (len(condition_order) - 1)

        def map_condition(idx: float) -> float:
            mapped_idx = len(condition_order) - 1 - float(idx) if horizontal else float(idx)
            return center + (mapped_idx - center) * condition_spacing

        half_width = float(figure_settings.get("npc_violin_halfwidth", 0.23)) * condition_spacing
        point_size = float(figure_settings.get("npc_point_size", 1.8))
        point_alpha = float(figure_settings.get("npc_point_alpha", 0.22))
        base_seed = int(figure_settings.get("npc_density_seed", 0))
        for condition_index, condition in enumerate(condition_order):
            subset = raw_df.loc[raw_df["condition"] == condition, "raw_value"].dropna()
            if subset.empty:
                continue
            raw_values = subset.to_numpy(dtype=float)
            x_offsets = _density_shaped_offsets(
                raw_values,
                half_width=half_width,
                random_seed=base_seed + condition_index,
            )
            condition_values = np.full(len(raw_values), map_condition(condition_index), dtype=float) + x_offsets
            x_values = raw_values if horizontal else condition_values
            y_values = condition_values if horizontal else raw_values
            ax.scatter(
                x_values,
                y_values,
                s=point_size,
                color=violin_palette[condition],
                alpha=point_alpha,
                linewidths=0.0,
                zorder=1,
            )

        nucleus_jitter = float(figure_settings.get("nucleus_point_jitter", figure_settings.get("violin_jitter", 0.12)))
        nucleus_point_size = float(figure_settings.get("nucleus_point_size", figure_settings.get("violin_point_size", 2.6) + 1.2))
        nucleus_point_alpha = float(figure_settings.get("nucleus_point_alpha", 0.95))
        nucleus_seed = int(figure_settings.get("nucleus_point_seed", 123))
        rng_nucleus = np.random.default_rng(nucleus_seed)
        for condition_index, condition in enumerate(condition_order):
            subset = summary_df.loc[summary_df["condition"] == condition, value_column].dropna()
            if subset.empty:
                continue
            raw_values = subset.to_numpy(dtype=float)
            jitter = rng_nucleus.uniform(-nucleus_jitter, nucleus_jitter, size=len(raw_values)) * condition_spacing
            condition_values = np.full(len(raw_values), map_condition(condition_index), dtype=float) + jitter
            x_values = raw_values if horizontal else condition_values
            y_values = condition_values if horizontal else raw_values
            ax.scatter(
                x_values,
                y_values,
                s=nucleus_point_size,
                color=point_palette[condition],
                alpha=nucleus_point_alpha,
                linewidths=0.0,
                zorder=3,
            )
        grouped = summary_df.groupby("condition")[value_column]
        stats_source_df = summary_df
        stats_value_column = value_column
    else:
        sns.violinplot(
            data=summary_df,
            x=value_column if horizontal else "condition",
            y="condition" if horizontal else value_column,
            hue="condition",
            order=condition_order,
            palette=violin_palette,
            dodge=False,
            cut=float(figure_settings.get("violin_cut", 0.0)),
            bw_adjust=float(figure_settings.get("violin_bw_adjust", 1.0)),
            density_norm=str(figure_settings.get("violin_density_norm", "area")),
            common_norm=bool(figure_settings.get("violin_common_norm", True)),
            width=float(figure_settings.get("violin_width", 0.8)),
            inner=None,
            linewidth=1.0,
            legend=False,
            ax=ax,
        )
        if ax.legend_ is not None:
            ax.legend_.remove()

        sns.stripplot(
            data=summary_df,
            x=value_column if horizontal else "condition",
            y="condition" if horizontal else value_column,
            hue="condition",
            order=condition_order,
            palette=point_palette,
            dodge=False,
            jitter=float(figure_settings["violin_jitter"]),
            size=float(figure_settings["violin_point_size"]),
            alpha=float(figure_settings.get("violin_point_alpha", 0.85)),
            legend=False,
            ax=ax,
        )
        if ax.legend_ is not None:
            ax.legend_.remove()
        grouped = summary_df.groupby("condition")[value_column]
        stats_source_df = summary_df
        stats_value_column = value_column

    means = grouped.mean()
    stds = grouped.std()
    if using_raw_npcs:
        condition_spacing = float(figure_settings.get("condition_spacing", 0.58))
        center = 0.5 * (len(condition_order) - 1)

        def map_condition(idx: float) -> float:
            mapped_idx = len(condition_order) - 1 - float(idx) if horizontal else float(idx)
            return center + (mapped_idx - center) * condition_spacing
    else:
        def map_condition(idx: float) -> float:
            return float(idx)
    for index, condition in enumerate(condition_order):
        if condition not in means.index:
            continue
        if horizontal:
            ax.errorbar(
                means.loc[condition],
                map_condition(index),
                xerr=stds.loc[condition],
                fmt="o",
                color="black",
                capsize=float(figure_settings["violin_capsize"]),
                markerfacecolor="white",
                markeredgewidth=1.2,
                markersize=float(figure_settings.get("violin_summary_marker_size", 4.0)),
                zorder=10,
            )
        else:
            ax.errorbar(
                map_condition(index),
                means.loc[condition],
                yerr=stds.loc[condition],
                fmt="o",
                color="black",
                capsize=float(figure_settings["violin_capsize"]),
                markerfacecolor="white",
                markeredgewidth=1.2,
                markersize=float(figure_settings.get("violin_summary_marker_size", 4.0)),
                zorder=10,
            )

    value_limits = _ensure_float_tuple(experiment.get("violin_y_limits"))
    if horizontal:
        auto_x_lower, auto_x_upper = ax.get_xlim()
        if value_limits is not None:
            lower_limit = float(value_limits[0])
            if bool(figure_settings.get("violin_preserve_auto_lower", True)):
                lower_limit = min(lower_limit, float(auto_x_lower))
            ax.set_xlim((lower_limit, float(value_limits[1])))
    else:
        auto_y_lower, auto_y_upper = ax.get_ylim()
        if value_limits is not None:
            lower_limit = float(value_limits[0])
            if bool(figure_settings.get("violin_preserve_auto_lower", True)):
                lower_limit = min(lower_limit, float(auto_y_lower))
            ax.set_ylim((lower_limit, float(value_limits[1])))

    if bool(figure_settings.get("show_violin_stats", True)) and not pairwise_df.empty:
        y_max = float(stats_source_df[stats_value_column].max())
        value_lower, value_upper = ax.get_xlim() if horizontal else ax.get_ylim()
        value_span = max(float(value_upper) - float(value_lower), 1.0)
        if str(figure_settings.get("violin_bracket_scale", "data")).lower() == "axis":
            spacing_range = value_span
        else:
            y_min = float(stats_source_df[stats_value_column].min())
            spacing_range = max(y_max - y_min, 1.0)
        height = float(figure_settings["violin_bracket_height_fraction"]) * spacing_range
        current_value = y_max + float(figure_settings["violin_bracket_start_fraction"]) * spacing_range

        for row in pairwise_df.itertuples(index=False):
            if row.condition_a not in condition_order or row.condition_b not in condition_order:
                continue
            index_a = condition_order.index(row.condition_a)
            index_b = condition_order.index(row.condition_b)
            p_value = float(row.p_value)
            marker_text = str(row.marker)
            if marker_text == "ns":
                continue
            if horizontal:
                ax.plot(
                    [current_value, current_value + height, current_value + height, current_value],
                    [map_condition(index_a), map_condition(index_a), map_condition(index_b), map_condition(index_b)],
                    lw=1.2,
                    c="black",
                )
                ax.text(
                    current_value + height,
                    0.5 * (map_condition(index_a) + map_condition(index_b)),
                    f"{marker_text} ({_format_p_value(p_value)})",
                    ha="left",
                    va="center",
                    color="black",
                    fontsize=float(figure_settings["annotation_fontsize"]),
                )
            else:
                ax.plot(
                    [map_condition(index_a), map_condition(index_a), map_condition(index_b), map_condition(index_b)],
                    [current_value, current_value + height, current_value + height, current_value],
                    lw=1.2,
                    c="black",
                )
                ax.text(
                    0.5 * (map_condition(index_a) + map_condition(index_b)),
                    current_value + height,
                    f"{marker_text} ({_format_p_value(p_value)})",
                    ha="center",
                    va="bottom",
                    color="black",
                    fontsize=float(figure_settings["annotation_fontsize"]),
                )
            current_value += height + float(figure_settings["violin_bracket_spacing_fraction"]) * spacing_range

    if using_raw_npcs:
        x_padding = float(figure_settings.get("condition_x_padding", 0.12))
        min_pos = map_condition(len(condition_order) - 1 if horizontal else 0)
        max_pos = map_condition(0 if horizontal else len(condition_order) - 1)
        if horizontal:
            ax.set_ylim(min_pos - x_padding, max_pos + x_padding)
            ax.set_yticks([map_condition(i) for i in range(len(condition_order))])
        else:
            ax.set_xlim(min_pos - x_padding, max_pos + x_padding)
            ax.set_xticks([map_condition(i) for i in range(len(condition_order))])
    else:
        if horizontal:
            ax.set_yticks(range(len(condition_order)))
        else:
            ax.set_xticks(range(len(condition_order)))
    if bool(figure_settings.get("show_x_tick_labels", True)):
        condition_labels = [experiment["condition_label_map"][condition] for condition in condition_order]
        if horizontal:
            ax.set_yticklabels(condition_labels)
        else:
            ax.set_xticklabels(
                condition_labels,
                rotation=float(figure_settings["violin_xtick_rotation"]),
            )
    else:
        if horizontal:
            ax.set_yticklabels([])
        else:
            ax.set_xticklabels([])
    ax.set_xlabel(
        str(experiment["violin_y_label"]) if horizontal else "",
        fontsize=float(figure_settings["axis_label_fontsize"]),
    )
    if bool(figure_settings.get("show_y_label", True)) and not horizontal:
        ax.set_ylabel(str(experiment["violin_y_label"]), fontsize=float(figure_settings["axis_label_fontsize"]))
    else:
        ax.set_ylabel("")
    if bool(figure_settings.get("show_panel_titles", True)):
        ax.set_title(str(experiment["panel_title"]), fontsize=float(figure_settings["panel_title_fontsize"]))
    else:
        ax.set_title("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    _apply_compact_numeric_ticks(ax, x=horizontal, y=not horizontal)


def _extract_stats_row(stats_df: pd.DataFrame) -> pd.Series:
    if stats_df.empty:
        return pd.Series(
            {
                "n_points": np.nan,
                "slope": np.nan,
                "intercept": np.nan,
                "r_value": np.nan,
                "r_squared": np.nan,
                "p_value": np.nan,
            }
        )
    return stats_df.iloc[0]


def plot_cached_delaunay_panel(
    ax: plt.Axes,
    points_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    experiment: dict[str, object],
    figure_settings: dict[str, object],
    *,
    title_key: str = "delaunay_panel_title",
) -> None:
    x_column = str(experiment["delaunay_settings"]["x_column"])
    y_column = str(experiment["delaunay_settings"]["y_column"])
    condition_order = _resolve_condition_order(points_df, list(experiment["condition_order"]))
    point_palette = {condition: experiment["delaunay_point_color_map"][condition] for condition in condition_order}

    legend_handles: list[Line2D] = []
    x_values_for_range: list[float] = []
    for condition in condition_order:
        subset = points_df.loc[points_df["condition"] == condition, [x_column, y_column]].dropna()
        if subset.empty:
            continue
        x_values_for_range.extend(subset[x_column].tolist())
        color = point_palette[condition]
        ax.scatter(
            subset[x_column],
            subset[y_column],
            s=float(figure_settings["delaunay_point_size"]),
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
            alpha=0.9,
            zorder=3,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="white",
                label=str(experiment["condition_label_map"][condition]),
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=float(figure_settings["legend_marker_size"]),
                linewidth=0.0,
            )
        )

    stats_row = _extract_stats_row(stats_df)
    slope = pd.to_numeric(stats_row.get("slope"), errors="coerce")
    intercept = pd.to_numeric(stats_row.get("intercept"), errors="coerce")
    if np.isfinite(slope) and np.isfinite(intercept) and x_values_for_range:
        x_limits = _ensure_float_tuple(experiment.get("delaunay_x_limits"))
        x_min = x_limits[0] if x_limits is not None else float(np.nanmin(x_values_for_range))
        x_max = x_limits[1] if x_limits is not None else float(np.nanmax(x_values_for_range))
        line_x = np.linspace(x_min, x_max, 200)
        line_y = intercept + slope * line_x
        ax.plot(
            line_x,
            line_y,
            color="black",
            linewidth=float(figure_settings["regression_linewidth"]),
            zorder=4,
        )

    if bool(figure_settings.get("show_delaunay_stats", True)):
        stats_fields = tuple(figure_settings.get("delaunay_stats_fields", ("n", "r", "p")))
        annotation_lines: list[str] = []
        if "n" in stats_fields:
            n_points = pd.to_numeric(stats_row.get("n_points"), errors="coerce")
            annotation_lines.append(f"n = {int(n_points)}" if np.isfinite(n_points) else "n = nan")
        if "slope" in stats_fields:
            annotation_lines.append(
                f"slope = {float(slope):.3g}" if np.isfinite(slope) else "slope = nan"
            )
        if "r" in stats_fields:
            r_value = pd.to_numeric(stats_row.get("r_value"), errors="coerce")
            annotation_lines.append(f"r = {float(r_value):.3f}" if np.isfinite(r_value) else "r = nan")
        if "r_squared" in stats_fields:
            r_squared = pd.to_numeric(stats_row.get("r_squared"), errors="coerce")
            annotation_lines.append(
                f"R^2 = {float(r_squared):.3f}" if np.isfinite(r_squared) else "R^2 = nan"
            )
        if "p" in stats_fields:
            p_value = pd.to_numeric(stats_row.get("p_value"), errors="coerce")
            annotation_lines.append(_format_p_value(float(p_value)) if np.isfinite(p_value) else "p=nan")

        ax.text(
            0.98,
            0.02,
            "\n".join(annotation_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=float(figure_settings["annotation_fontsize"]),
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
        )

    ax.set_xlabel("NPC distance (nm)", fontsize=float(figure_settings["axis_label_fontsize"]))
    ax.set_ylabel(str(experiment["delaunay_y_label"]), fontsize=float(figure_settings["axis_label_fontsize"]))
    if bool(figure_settings.get("show_panel_titles", True)):
        ax.set_title(str(experiment[title_key]), fontsize=float(figure_settings["panel_title_fontsize"]))
    else:
        ax.set_title("")
    x_limits = _ensure_float_tuple(experiment.get("delaunay_x_limits"))
    if x_limits is not None:
        ax.set_xlim(x_limits)
    y_limits = _ensure_float_tuple(experiment.get("delaunay_y_limits"))
    if y_limits is not None:
        ax.set_ylim(y_limits)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if legend_handles and bool(experiment.get("show_legend", True)):
        ax.legend(
            handles=legend_handles,
            title=str(experiment.get("delaunay_legend_title", "Condition")),
            frameon=False,
            loc="best",
        )
    _apply_compact_numeric_ticks(ax, x=True, y=True)
    _demote_half_ticks_to_minor(ax, x=False, y=True)


def _filter_raw_frame_like_legacy(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.loc[frame["Least_Squares_Radius"] <= 50].copy()
    if "ClusterSize" in frame.columns:
        frame = frame.loc[frame["ClusterSize"] <= 5e5].copy()
    elif "CluserSize" in frame.columns:
        frame = frame.loc[frame["CluserSize"] <= 5e5].copy()
    if "inside_mask" in frame.columns:
        frame = frame.loc[frame["inside_mask"]].copy()
    return frame


def _raw_derivative_from_row(row: pd.Series) -> np.ndarray:
    intensities = np.asarray(row["Least_Squares_Center_Intensity"], dtype=float)
    areas = np.asarray(row["Least_Squares_Center_Area"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.diff(intensities) / np.diff(areas)


def compute_raw_scale_tables(
    raw_pickle_root: Path,
    subconditions_by_condition: dict[str, tuple[str, ...]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_subcondition_rows: list[dict[str, float | int | str]] = []
    per_profile_rows: list[dict[str, float | str]] = []

    for condition_name, subconditions in subconditions_by_condition.items():
        for subcondition in subconditions:
            pickle_path = raw_pickle_root / condition_name / subcondition / "F1.pkl"
            if not pickle_path.exists():
                raise FileNotFoundError(f"Could not find raw pickle at {pickle_path}")

            frame = _filter_raw_frame_like_legacy(pd.read_pickle(pickle_path).copy())
            peak_scales: list[float] = []
            auc_scales: list[float] = []
            for _, row in frame.iterrows():
                derivative = _raw_derivative_from_row(row)
                if derivative.size == 0 or np.all(~np.isfinite(derivative)):
                    continue
                peak_scale = float(np.nanmax(derivative))
                if not np.isfinite(peak_scale) or peak_scale <= 0.0:
                    continue

                derivative_clean = np.nan_to_num(derivative, nan=0.0, posinf=0.0, neginf=0.0)
                auc_scale = float(np.trapz(np.clip(derivative_clean, a_min=0.0, a_max=None)))
                peak_scales.append(peak_scale)
                auc_scales.append(auc_scale)
                per_profile_rows.append(
                    {
                        "condition_name": condition_name,
                        "subcondition": subcondition,
                        "peak_scale": peak_scale,
                        "auc_scale": auc_scale,
                    }
                )

            if peak_scales:
                per_subcondition_rows.append(
                    {
                        "condition_name": condition_name,
                        "subcondition": subcondition,
                        "n_profiles": int(len(peak_scales)),
                        "peak_scale_mean": float(np.mean(peak_scales)),
                        "peak_scale_median": float(np.median(peak_scales)),
                        "auc_scale_mean": float(np.mean(auc_scales)),
                        "auc_scale_median": float(np.median(auc_scales)),
                    }
                )

    return pd.DataFrame(per_subcondition_rows), pd.DataFrame(per_profile_rows)


def load_fig2_single_gaussian_bundle(root_dir: Path | None = None) -> dict[str, object]:
    root_dir = resolve_repo_root(root_dir)
    fit_cache_path = DEFAULT_FIG2_RESULTS_DIR / "fit.pkl"
    if not fit_cache_path.exists():
        raise FileNotFoundError(f"Could not find cached fit at {fit_cache_path}")

    observed_config = SimpleNamespace(
        csv_path=resolve_nul62_csv(root_dir / "figure_02"),
        main_conditions=("Condition 1", "Condition 2", "Condition 3"),
        excluded_subconditions=frozenset({"Condition 3_3.5"}),
        sim_context=build_simulation_context(
            img_size=256,
            spot_size=2,
            max_plot_radius=80,
            threshold_fraction=0.05,
            normalize_each_row=True,
        ),
        row_quantiles=tuple(np.linspace(0.05, 0.95, 10)),
        threshold_quantiles=tuple(np.linspace(0.05, 0.95, 19)),
        peak_smoothing_sigma_bins=1.0,
        observed_drop_top_display_rows=0,
        objective_max_radius_bin=40,
        plot_profile_smoothing_sigma_bins=1.25,
    )

    _, observed_prepared, observed_summary = prepare_observed_conditions(observed_config)
    with fit_cache_path.open("rb") as handle:
        fit_result = pickle.load(handle)

    return {
        "observed_prepared": observed_prepared,
        "observed_summary": observed_summary,
        "fit_result": fit_result,
        "results_dir": DEFAULT_FIG2_RESULTS_DIR,
        "objective_max_radius_bin": 40.0,
        "cumulative_radius_fractions": (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.80),
        "objective_cumulative_smoothing_sigma_bins": 1.0,
        "cumulative_quantile_representation": "intensity",
        "sim_context": observed_config.sim_context,
        "raw_pickle_root": root_dir / "figure_03" / "Isotonic shocks - Nup62",
        "raw_subconditions_by_condition": {
            "Condition 1": ("1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.8"),
            "Condition 3": ("3.1", "3.2", "3.3", "3.4"),
        },
    }


def _resolve_peak_scale_by_condition(bundle: dict[str, object], selected_conditions: tuple[str, ...]) -> dict[str, float]:
    _, raw_scale_per_profile = compute_raw_scale_tables(
        Path(bundle["raw_pickle_root"]),
        dict(bundle["raw_subconditions_by_condition"]),
    )
    return {
        condition_name: float(
            raw_scale_per_profile.loc[
                raw_scale_per_profile["condition_name"] == condition_name,
                "peak_scale",
            ].mean()
        )
        for condition_name in selected_conditions
    }


def plot_hyper_heatmaps_panel(
    fig: plt.Figure,
    axes: list[plt.Axes],
    bundle: dict[str, object],
    config: dict[str, object],
) -> None:
    observed_prepared = bundle["observed_prepared"]
    simulated_prepared = bundle["fit_result"]["best_simulations"]
    condition_name = str(config["condition_name"])
    reference_radius_bin = config.get("reference_radius_bin")
    if reference_radius_bin is None and bool(config.get("show_reference_radius", True)):
        reference_radius_bin = float(bundle["objective_max_radius_bin"])
    cumulative_max_radius_bin = config.get("cumulative_max_radius_bin")

    panel_titles = tuple(config["panel_titles"])
    prepared_pairs = [
        (observed_prepared[condition_name], str(panel_titles[0])),
        (simulated_prepared[condition_name], str(panel_titles[1])),
    ]

    highlight_quantile = config.get("highlight_quantile")
    highlight_fractions = tuple(float(value) for value in config.get("highlight_fractions", ()))
    quantile_display = str(config.get("quantile_display", "direct"))
    radius_scale = float(config.get("radius_bin_to_nm", 1.0))
    profile_display_mode = str(config.get("profile_display_mode", "inset")).lower()
    stacked_profile_modes = {"above", "top", "top-strip", "top_strip", "stacked-above", "below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}
    profile_below_modes = {"below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}
    profile_axes = list(config.get("_profile_axes", []))
    last_image = None
    for panel_index, (ax, (prepared, panel_title)) in enumerate(zip(axes, prepared_pairs, strict=True)):
        profile_ax = profile_axes[panel_index] if panel_index < len(profile_axes) else None
        stacked_profile_active = profile_ax is not None and profile_display_mode in stacked_profile_modes
        x_min = float(prepared.x_positions[0]) * radius_scale
        x_max = float(prepared.x_positions[-1]) * radius_scale
        x_limits = _ensure_float_tuple(config.get("x_limits"))
        if x_limits is not None:
            x_limits = (x_limits[0] * radius_scale, x_limits[1] * radius_scale)
        left_label_x = (float(x_limits[0]) if x_limits is not None else x_min) + float(config.get("guide_label_dx", 1.1)) * radius_scale
        right_label_x = (float(x_limits[1]) if x_limits is not None else x_max) - float(config.get("guide_label_dx", 1.1)) * radius_scale
        guide_label_side = str(config.get("guide_label_side", "right")).lower()
        image = ax.imshow(
            prepared.display_matrix,
            aspect="auto",
            cmap=str(config["cmap"]),
            origin="lower",
            extent=[x_min, x_max, 0.0, 1.0],
            vmin=float(config["vmin"]),
            vmax=float(config["vmax"]),
            interpolation=str(config["interpolation"]),
        )
        last_image = image
        if bool(config.get("show_titles", True)) and (not stacked_profile_active or profile_display_mode in profile_below_modes):
            ax.set_title(str(panel_title), fontsize=float(config["title_fontsize"]))
        else:
            ax.set_title("")
        ax.set_xlabel(str(config["xlabel"]))
        xaxis_position = str(config.get("xaxis_position", "bottom")).lower()
        if stacked_profile_active:
            ax.set_xlabel("")
            ax.tick_params(axis="x", top=False, labeltop=False, bottom=False, labelbottom=False)
        elif xaxis_position == "top":
            ax.xaxis.set_label_position("top")
            ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
        ax.set_ylabel(str(config["ylabel"]))
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        if not bool(config.get("show_y_ticks", True)):
            ax.tick_params(axis="y", left=False)
        if not bool(config.get("show_y_tick_labels", True)):
            ax.set_yticklabels([])
            ax.tick_params(axis="y", labelleft=False)
        for guide_quantile in tuple(config.get("guide_quantiles", ())):
            guide_quantile = float(guide_quantile)
            ax.axhline(
                guide_quantile,
                color=str(config.get("guide_color", "white")),
                linestyle=str(config.get("guide_linestyle", ":")),
                linewidth=float(config.get("guide_linewidth", 0.8)),
                alpha=float(config.get("guide_alpha", 0.65)),
                zorder=4,
            )
            if bool(config.get("guide_label", False)) and ax is axes[0]:
                guide_label = str(config.get("guide_label_format", "q={quantile:.2f}")).format(
                    quantile=guide_quantile,
                    percent=100.0 * guide_quantile,
                )
                ax.text(
                    left_label_x if guide_label_side == "left" else right_label_x,
                    guide_quantile,
                    guide_label,
                    ha="left" if guide_label_side == "left" else "right",
                    va="bottom",
                    color=str(config.get("guide_color", "white")),
                    fontsize=float(config.get("guide_label_fontsize", 5.8)),
                    alpha=0.9,
                    zorder=5,
                )
        if bool(config.get("show_reference_radius", True)):
            ax.axvline(float(reference_radius_bin) * radius_scale, color="white", linestyle=":", linewidth=1.0, alpha=0.85)
        if highlight_quantile is not None and highlight_fractions:
            highlight_quantile = float(highlight_quantile)
            highlight_analysis_quantile = float(_analysis_quantile_from_display(highlight_quantile, quantile_display))
            if bool(config.get("show_highlight_line", True)):
                ax.axhline(
                    highlight_quantile,
                    color=str(config.get("highlight_marker_edgecolor", "white")),
                    linestyle=str(config.get("highlight_line_linestyle", "-")),
                    linewidth=float(config.get("guide_linewidth", 0.8)) + 0.25,
                    alpha=0.9,
                    zorder=5,
                )
            quantile_axis, curves = _cumulative_radius_quantile_curves_for_prepared(
                prepared,
                fractions=highlight_fractions,
                sim_context=bundle["sim_context"],
                max_radius_bin=float(cumulative_max_radius_bin) if cumulative_max_radius_bin is not None else None,
                smoothing_sigma_bins=float(bundle["objective_cumulative_smoothing_sigma_bins"]),
                representation=str(bundle["cumulative_quantile_representation"]),
            )
            for fraction_index, _fraction in enumerate(highlight_fractions):
                radius_at_quantile = float(np.interp(highlight_analysis_quantile, quantile_axis, curves[fraction_index]))
                radius_at_quantile_display = radius_at_quantile * radius_scale
                is_simulated_panel = panel_index == 1
                marker_color = str(
                    config.get(
                        "highlight_simulated_color" if is_simulated_panel else "highlight_color",
                        "#d62728",
                    )
                )
                marker_edgecolor = str(
                    config.get(
                        "highlight_simulated_marker_edgecolor" if is_simulated_panel else "highlight_marker_edgecolor",
                        "white",
                    )
                )
                marker_fill_alpha = float(
                    config.get(
                        "highlight_simulated_marker_fill_alpha"
                        if is_simulated_panel
                        else "highlight_marker_fill_alpha",
                        1.0,
                    )
                )
                if bool(config.get("show_highlight_marker", True)):
                    ax.scatter(
                        [radius_at_quantile_display],
                        [highlight_quantile],
                        s=float(config.get("highlight_marker_size", 18.0)),
                        facecolor=_color_with_alpha(marker_color, marker_fill_alpha),
                        edgecolor=marker_edgecolor,
                        linewidth=float(config.get("highlight_marker_linewidth", 0.8)),
                        zorder=7,
                    )
                if bool(config.get("show_radius_drop_line", True)):
                    radius_drop_line_color = config.get("radius_drop_line_color")
                    if radius_drop_line_color is None:
                        radius_drop_line_color = marker_color
                    ax.plot(
                        [radius_at_quantile_display, radius_at_quantile_display],
                        [highlight_quantile, float(config.get("radius_drop_y", 0.98))],
                        color=str(radius_drop_line_color),
                        linestyle=str(config.get("radius_drop_linestyle", "-")),
                        linewidth=float(config.get("radius_drop_linewidth", 0.8)),
                        alpha=0.95,
                        zorder=6,
                    )
                if bool(config.get("show_radius_label", True)):
                    radius_label = str(config.get("radius_label_format", "r={radius:.1f}")).format(
                        radius=radius_at_quantile_display,
                        fraction=float(_fraction),
                        fraction_pct=int(round(100 * float(_fraction))),
                        quantile=highlight_quantile,
                    )
                    ax.text(
                        radius_at_quantile_display + float(config.get("radius_label_dx", 1.0)) * radius_scale,
                        float(config.get("radius_label_y", 0.96)),
                        radius_label,
                        ha="left",
                        va="bottom",
                        color=str(config.get("radius_label_color", "white")),
                        fontsize=float(config.get("radius_label_fontsize", 5.8)),
                        zorder=8,
                    )
                if bool(config.get("highlight_fraction_labels", False)) and ax is axes[0]:
                    ax.text(
                        radius_at_quantile_display + float(config.get("highlight_label_dx", 1.2)) * radius_scale,
                        highlight_quantile,
                        f"{int(round(100 * float(_fraction)))}%",
                        ha="left",
                        va="center",
                        color=str(config.get("highlight_marker_edgecolor", "white")),
                        fontsize=float(config.get("highlight_label_fontsize", 5.8)),
                        zorder=8,
                    )
                if fraction_index == 0:
                    if profile_display_mode in {"overlay", "top-overlay", "top_overlay", "stacked"}:
                        _plot_heatmap_profile_overlay(
                            ax,
                            prepared,
                            bundle,
                            config,
                            fraction=float(_fraction),
                            target_radius_bin=radius_at_quantile,
                            display_quantile=highlight_quantile,
                            marker_color=marker_color,
                            radius_scale=radius_scale,
                            max_radius_bin=float(cumulative_max_radius_bin) if cumulative_max_radius_bin is not None else None,
                            is_simulated_panel=is_simulated_panel,
                        )
                    elif stacked_profile_active:
                        _plot_heatmap_profile_above(
                            profile_ax,
                            ax,
                            prepared,
                            bundle,
                            config,
                            fraction=float(_fraction),
                            target_radius_bin=radius_at_quantile,
                            display_quantile=highlight_quantile,
                            marker_color=marker_color,
                            radius_scale=radius_scale,
                            max_radius_bin=float(cumulative_max_radius_bin) if cumulative_max_radius_bin is not None else None,
                            is_simulated_panel=is_simulated_panel,
                            panel_title=str(panel_title),
                            strip_position="below" if profile_display_mode in profile_below_modes else "above",
                        )
                    elif bool(config.get("show_profile_inset", False)):
                        _plot_heatmap_profile_inset(
                            ax,
                            prepared,
                            bundle,
                            config,
                            fraction=float(_fraction),
                            target_radius_bin=radius_at_quantile,
                            display_quantile=highlight_quantile,
                            marker_color=marker_color,
                            radius_scale=radius_scale,
                            max_radius_bin=float(cumulative_max_radius_bin) if cumulative_max_radius_bin is not None else None,
                            is_simulated_panel=is_simulated_panel,
                        )
        if x_limits is not None:
            ax.set_xlim(x_limits)
        if bool(config.get("show_colorbars", True)):
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)

    if not bool(config.get("show_y_axis", True)):
        for ax in axes:
            ax.set_ylabel("")
            ax.set_yticklabels([])
            ax.tick_params(axis="y", left=False, labelleft=False)
    if len(axes) > 1 and not bool(config.get("show_simulated_y_axis", True)):
        axes[1].set_ylabel("")
        axes[1].tick_params(axis="y", labelleft=False)
    if len(axes) > 1 and bool(config.get("show_shared_colorbar", False)) and last_image is not None:
        shared_colorbar_ax = config.get("_shared_colorbar_ax")
        if shared_colorbar_ax is not None:
            colorbar = fig.colorbar(last_image, cax=shared_colorbar_ax)
        else:
            colorbar = fig.colorbar(
                last_image,
                ax=axes[1],
                fraction=float(config.get("colorbar_fraction", 0.046)),
                pad=float(config.get("colorbar_pad", 0.03)),
            )
        colorbar_label = str(config.get("colorbar_label", ""))
        if colorbar_label:
            colorbar.set_label(colorbar_label)
        colorbar_tick_position = str(config.get("colorbar_tick_position", "right")).lower()
        if colorbar_tick_position in {"left", "right"}:
            colorbar.ax.yaxis.set_ticks_position(colorbar_tick_position)
            colorbar.ax.yaxis.set_label_position(colorbar_tick_position)
        colorbar_ticks = config.get("colorbar_ticks")
        if colorbar_ticks is not None:
            colorbar.set_ticks([float(value) for value in colorbar_ticks])
            colorbar_ticklabels = config.get("colorbar_ticklabels")
            if colorbar_ticklabels is not None:
                colorbar.set_ticklabels([str(value) for value in colorbar_ticklabels])
        colorbar_title = str(config.get("colorbar_title", "")).strip()
        if colorbar_title:
            colorbar_title_position = str(config.get("colorbar_title_position", "top")).lower()
            colorbar_title_pad = float(config.get("colorbar_title_pad", 2.0))
            colorbar_title_fontsize = float(config.get("colorbar_title_fontsize", config.get("colorbar_tick_size", 6.0)))
            if colorbar_title_position in {"bottom", "x", "xlabel"}:
                colorbar.ax.set_xlabel(colorbar_title, labelpad=colorbar_title_pad, fontsize=colorbar_title_fontsize)
            else:
                colorbar.ax.set_title(colorbar_title, pad=colorbar_title_pad, fontsize=colorbar_title_fontsize)
        colorbar.ax.tick_params(
            labelsize=float(config.get("colorbar_tick_size", plt.rcParams.get("ytick.labelsize", 6.0))),
            length=float(config.get("colorbar_tick_length", 3.0)),
            pad=1.0,
        )


def _cumulative_radius_quantile_curves_for_prepared(
    prepared,
    *,
    fractions: tuple[float, ...],
    sim_context,
    max_radius_bin: float | None,
    smoothing_sigma_bins: float,
    representation: str,
) -> tuple[np.ndarray, np.ndarray]:
    x_positions = np.asarray(prepared.x_positions, dtype=float)
    matrix = np.asarray(prepared.display_matrix, dtype=float)
    if max_radius_bin is not None:
        n_bins = int(np.count_nonzero(x_positions <= float(max_radius_bin)))
        n_bins = max(1, min(n_bins, x_positions.size))
        x_positions = x_positions[:n_bins]
        matrix = matrix[:, :n_bins]

    annulus_areas = sim_context.dA[: x_positions.size]
    radius_table = cumulative_fraction_radius_table(
        matrix,
        x_positions,
        tuple(float(fraction) for fraction in fractions),
        float(smoothing_sigma_bins),
        str(representation),
        annulus_areas,
    )
    curves = cumulative_population_quantile_curves(
        radius_table,
        np.asarray(prepared.threshold_quantile_axis, dtype=float),
    )
    return np.asarray(prepared.threshold_quantile_axis, dtype=float), curves


def _plot_heatmap_profile_overlay(
    ax: plt.Axes,
    prepared,
    bundle: dict[str, object],
    config: dict[str, object],
    *,
    fraction: float,
    target_radius_bin: float,
    display_quantile: float,
    marker_color: str,
    radius_scale: float,
    max_radius_bin: float | None,
    is_simulated_panel: bool = False,
) -> None:
    full_x_positions = np.asarray(prepared.x_positions, dtype=float)
    full_matrix = np.asarray(prepared.display_matrix, dtype=float)

    selection_x_positions = full_x_positions
    selection_matrix = full_matrix
    if max_radius_bin is not None:
        selection_n_bins = int(np.count_nonzero(full_x_positions <= float(max_radius_bin)))
        selection_n_bins = max(1, min(selection_n_bins, full_x_positions.size))
        selection_x_positions = full_x_positions[:selection_n_bins]
        selection_matrix = full_matrix[:, :selection_n_bins]

    smoothing_sigma_bins = float(bundle["objective_cumulative_smoothing_sigma_bins"])
    row_radii = cumulative_fraction_radius_table(
        selection_matrix,
        selection_x_positions,
        (float(fraction),),
        smoothing_sigma_bins,
        str(bundle["cumulative_quantile_representation"]),
        bundle["sim_context"].dA[: selection_x_positions.size],
    )[:, 0]

    row_source = str(config.get("profile_inset_row_source", "nearest_enclosing_radius")).lower()
    if row_source in {"display_quantile", "row_quantile"}:
        row_index = int(round(np.clip(float(display_quantile), 0.0, 1.0) * (selection_matrix.shape[0] - 1)))
    else:
        row_index = int(np.nanargmin(np.abs(row_radii - float(target_radius_bin))))
    row_index_shift_key = "profile_inset_row_index_shift_simulated" if is_simulated_panel else "profile_inset_row_index_shift"
    row_index += int(config.get(row_index_shift_key, config.get("profile_inset_row_index_shift", 0)))
    row_index = int(np.clip(row_index, 0, full_matrix.shape[0] - 1))

    x_limits = _ensure_float_tuple(config.get("x_limits"))
    display_x_positions = full_x_positions
    display_matrix = full_matrix
    if x_limits is not None:
        display_upper = float(x_limits[1]) / radius_scale
        display_n_bins = int(np.count_nonzero(full_x_positions <= display_upper))
        display_n_bins = max(1, min(display_n_bins, full_x_positions.size))
        display_x_positions = full_x_positions[:display_n_bins]
        display_matrix = full_matrix[:, :display_n_bins]

    profile = smooth_profile_matrix_for_objective(display_matrix[[row_index]], smoothing_sigma_bins)[0]
    profile = np.clip(np.asarray(profile, dtype=float), 0.0, None)
    profile_max = float(np.nanmax(profile)) if profile.size else 0.0
    if profile_max > 0.0:
        profile = profile / profile_max

    x_display = display_x_positions * radius_scale
    radius_display = float(row_radii[row_index]) * radius_scale
    band_y0 = float(config.get("profile_overlay_y0", 0.48))
    band_height = float(config.get("profile_overlay_height", 0.24))
    band_y = band_y0 + profile * band_height

    band_alpha = float(config.get("profile_overlay_band_alpha", 0.0))
    if band_alpha > 0.0:
        ax.axhspan(
            band_y0,
            band_y0 + band_height,
            color="white",
            alpha=band_alpha,
            zorder=4.4,
        )

    if x_display.size >= 2:
        points = np.column_stack([x_display, band_y])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        curve_collection = LineCollection(
            segments,
            cmap=plt.get_cmap(str(config.get("cmap", "viridis"))),
            norm=mcolors.Normalize(vmin=float(config.get("vmin", 0.0)), vmax=float(config.get("vmax", 1.0))),
            linewidths=float(config.get("profile_overlay_curve_linewidth", 2.0)),
            zorder=6,
        )
        curve_collection.set_array(0.5 * (profile[:-1] + profile[1:]))
        ax.add_collection(curve_collection)

    ax.fill_between(
        x_display,
        band_y0,
        band_y,
        where=x_display <= radius_display,
        color=_color_with_alpha(marker_color, float(config.get("profile_inset_shade_alpha", 0.18))),
        linewidth=0,
        zorder=5,
    )

    line_y_top = float(np.interp(radius_display, x_display, band_y))
    ax.plot(
        [radius_display, radius_display],
        [highlight_line_base := float(display_quantile), line_y_top],
        color=marker_color,
        linewidth=float(config.get("profile_inset_radius_linewidth", 0.8)),
        zorder=6.5,
    )
    ax.scatter(
        [radius_display],
        [line_y_top],
        s=float(config.get("profile_overlay_marker_size", 18.0)),
        facecolor=_color_with_alpha(marker_color, 0.70),
        edgecolor="white",
        linewidth=0.5,
        zorder=7,
    )

    ax.text(
        0.06,
        band_y0 + band_height - 0.02,
        str(config.get("profile_inset_label", r"$I(r)$")),
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="top",
        fontsize=float(config.get("profile_inset_title_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
        color="black",
        zorder=7,
    )
    fraction_label = str(config.get("profile_inset_fraction_label", "{fraction_pct}%")).format(
        fraction=float(fraction),
        fraction_pct=int(round(100 * float(fraction))),
        radius=radius_display,
        quantile=float(display_quantile),
    )
    if fraction_label:
        ax.text(
            0.94,
            band_y0 + 0.02,
            fraction_label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=float(config.get("profile_inset_fraction_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
            color=marker_color,
            zorder=7,
        )
    if bool(config.get("profile_inset_show_radius_marker_label", False)):
        ax.text(
            radius_display,
            max(0.0, highlight_line_base - 0.012),
            str(config.get("profile_inset_radius_marker_label", r"$r_e$")),
            ha="center",
            va="top",
            fontsize=float(config.get("profile_inset_radius_marker_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
            color=marker_color,
            bbox=dict(config.get("profile_inset_radius_marker_bbox", {})),
            clip_on=False,
            zorder=7,
        )


def _plot_heatmap_profile_above(
    profile_ax: plt.Axes,
    heat_ax: plt.Axes,
    prepared,
    bundle: dict[str, object],
    config: dict[str, object],
    *,
    fraction: float,
    target_radius_bin: float,
    display_quantile: float,
    marker_color: str,
    radius_scale: float,
    max_radius_bin: float | None,
    is_simulated_panel: bool = False,
    panel_title: str = "",
    strip_position: str = "above",
) -> None:
    full_x_positions = np.asarray(prepared.x_positions, dtype=float)
    full_matrix = np.asarray(prepared.display_matrix, dtype=float)

    selection_x_positions = full_x_positions
    selection_matrix = full_matrix
    if max_radius_bin is not None:
        selection_n_bins = int(np.count_nonzero(full_x_positions <= float(max_radius_bin)))
        selection_n_bins = max(1, min(selection_n_bins, full_x_positions.size))
        selection_x_positions = full_x_positions[:selection_n_bins]
        selection_matrix = full_matrix[:, :selection_n_bins]

    smoothing_sigma_bins = float(bundle["objective_cumulative_smoothing_sigma_bins"])
    row_radii = cumulative_fraction_radius_table(
        selection_matrix,
        selection_x_positions,
        (float(fraction),),
        smoothing_sigma_bins,
        str(bundle["cumulative_quantile_representation"]),
        bundle["sim_context"].dA[: selection_x_positions.size],
    )[:, 0]

    row_source = str(config.get("profile_inset_row_source", "nearest_enclosing_radius")).lower()
    if row_source in {"display_quantile", "row_quantile"}:
        row_index = int(round(np.clip(float(display_quantile), 0.0, 1.0) * (selection_matrix.shape[0] - 1)))
    else:
        row_index = int(np.nanargmin(np.abs(row_radii - float(target_radius_bin))))
    row_index_shift_key = "profile_inset_row_index_shift_simulated" if is_simulated_panel else "profile_inset_row_index_shift"
    row_index += int(config.get(row_index_shift_key, config.get("profile_inset_row_index_shift", 0)))
    row_index = int(np.clip(row_index, 0, full_matrix.shape[0] - 1))

    x_limits = _ensure_float_tuple(config.get("x_limits"))
    display_x_positions = full_x_positions
    display_matrix = full_matrix
    if x_limits is not None:
        display_upper = float(x_limits[1]) / radius_scale
        display_n_bins = int(np.count_nonzero(full_x_positions <= display_upper))
        display_n_bins = max(1, min(display_n_bins, full_x_positions.size))
        display_x_positions = full_x_positions[:display_n_bins]
        display_matrix = full_matrix[:, :display_n_bins]

    profile = smooth_profile_matrix_for_objective(display_matrix[[row_index]], smoothing_sigma_bins)[0]
    profile = np.clip(np.asarray(profile, dtype=float), 0.0, None)
    profile_max = float(np.nanmax(profile)) if profile.size else 0.0
    if profile_max > 0.0:
        profile = profile / profile_max

    x_display = display_x_positions * radius_scale
    radius_display = float(row_radii[row_index]) * radius_scale
    y_max = float(config.get("profile_above_ymax", 1.05))
    strip_is_below = str(strip_position).lower() in {"below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}

    profile_ax.set_facecolor(config.get("profile_above_facecolor", (1.0, 1.0, 1.0, 0.0)))
    band_alpha = float(config.get("profile_overlay_band_alpha", 0.0))
    if band_alpha > 0.0:
        profile_ax.axhspan(0.0, y_max, color="white", alpha=band_alpha, zorder=0)

    if x_display.size >= 2:
        points = np.column_stack([x_display, profile])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        curve_collection = LineCollection(
            segments,
            cmap=plt.get_cmap(str(config.get("cmap", "viridis"))),
            norm=mcolors.Normalize(vmin=float(config.get("vmin", 0.0)), vmax=float(config.get("vmax", 1.0))),
            linewidths=float(config.get("profile_overlay_curve_linewidth", 2.0)),
            zorder=2,
        )
        curve_collection.set_array(0.5 * (profile[:-1] + profile[1:]))
        profile_ax.add_collection(curve_collection)

    profile_ax.fill_between(
        x_display,
        0.0,
        profile,
        where=x_display <= radius_display,
        color=_color_with_alpha(marker_color, float(config.get("profile_inset_shade_alpha", 0.18))),
        linewidth=0,
        zorder=1,
    )

    line_y_top = float(np.interp(radius_display, x_display, profile))
    profile_ax.plot(
        [radius_display, radius_display],
        [0.0, line_y_top],
        color=marker_color,
        linewidth=float(config.get("profile_inset_radius_linewidth", 0.8)),
        zorder=3,
    )
    profile_ax.scatter(
        [radius_display],
        [line_y_top],
        s=float(config.get("profile_overlay_marker_size", 18.0)),
        facecolor=_color_with_alpha(marker_color, 0.70),
        edgecolor="white",
        linewidth=0.5,
        zorder=4,
    )

    profile_ax.text(
        0.06,
        0.10,
        str(config.get("profile_inset_label", r"$I(r)$")),
        transform=profile_ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=float(config.get("profile_inset_title_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
        color="black",
        zorder=5,
    )
    fraction_label = str(config.get("profile_inset_fraction_label", "{fraction_pct}%")).format(
        fraction=float(fraction),
        fraction_pct=int(round(100 * float(fraction))),
        radius=radius_display,
        quantile=float(display_quantile),
    )
    if fraction_label:
        profile_ax.text(
            0.94,
            0.12,
            fraction_label,
            transform=profile_ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=float(config.get("profile_inset_fraction_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
            color=marker_color,
            zorder=5,
        )

    if bool(config.get("show_titles", True)) and not strip_is_below:
        profile_ax.set_title(panel_title, fontsize=float(config.get("title_fontsize", plt.rcParams.get("axes.titlesize", 7.0))))
    else:
        profile_ax.set_title("")

    if x_limits is not None:
        profile_ax.set_xlim((x_limits[0] * radius_scale, x_limits[1] * radius_scale))
    else:
        profile_ax.set_xlim(float(x_display[0]), float(x_display[-1]))
    profile_ax.set_ylim(0.0, y_max)
    profile_ax.tick_params(axis="y", left=False, labelleft=False)
    profile_ax.tick_params(
        axis="x",
        top=False,
        labeltop=False,
        bottom=True,
        labelbottom=True,
        pad=0.5,
        labelsize=float(config.get("profile_above_xtick_fontsize", 5.5)),
    )
    profile_ax.set_xlabel(
        str(config.get("xlabel", "Radius (nm)")),
        labelpad=float(config.get("profile_above_xlabel_pad", 0.5)),
        fontsize=float(config.get("profile_above_xlabel_fontsize", 6.0)),
    )
    profile_ax.xaxis.set_label_position("bottom")
    profile_ax.spines["bottom"].set_visible(True)
    profile_ax.spines["bottom"].set_linewidth(1.0)
    for spine_name in ("top", "left", "right"):
        profile_ax.spines[spine_name].set_visible(False)

    heat_line_start = 0.0 if strip_is_below else 1.0
    heat_ax.plot(
        [radius_display, radius_display],
        [heat_line_start, float(display_quantile)],
        color=marker_color,
        linewidth=float(config.get("profile_inset_radius_linewidth", 0.8)),
        zorder=6.5,
    )
    if bool(config.get("profile_inset_show_radius_marker_label", False)):
        heat_ax.text(
            radius_display,
            max(0.0, float(display_quantile) - 0.012),
            str(config.get("profile_inset_radius_marker_label", r"$r_e$")),
            ha="center",
            va="top",
            fontsize=float(config.get("profile_inset_radius_marker_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
            color=marker_color,
            bbox=dict(config.get("profile_inset_radius_marker_bbox", {})),
            clip_on=False,
            zorder=7,
        )


def _plot_heatmap_profile_inset(
    ax: plt.Axes,
    prepared,
    bundle: dict[str, object],
    config: dict[str, object],
    *,
    fraction: float,
    target_radius_bin: float,
    display_quantile: float,
    marker_color: str,
    radius_scale: float,
    max_radius_bin: float | None,
    is_simulated_panel: bool = False,
) -> None:
    x_positions = np.asarray(prepared.x_positions, dtype=float)
    matrix = np.asarray(prepared.display_matrix, dtype=float)
    if max_radius_bin is not None:
        n_bins = int(np.count_nonzero(x_positions <= float(max_radius_bin)))
        n_bins = max(1, min(n_bins, x_positions.size))
        x_positions = x_positions[:n_bins]
        matrix = matrix[:, :n_bins]

    smoothing_sigma_bins = float(bundle["objective_cumulative_smoothing_sigma_bins"])
    row_radii = cumulative_fraction_radius_table(
        matrix,
        x_positions,
        (float(fraction),),
        smoothing_sigma_bins,
        str(bundle["cumulative_quantile_representation"]),
        bundle["sim_context"].dA[: x_positions.size],
    )[:, 0]

    row_source = str(config.get("profile_inset_row_source", "nearest_enclosing_radius")).lower()
    if row_source in {"display_quantile", "row_quantile"}:
        row_index = int(round(np.clip(float(display_quantile), 0.0, 1.0) * (matrix.shape[0] - 1)))
    else:
        row_index = int(np.nanargmin(np.abs(row_radii - float(target_radius_bin))))
    row_index_shift_key = "profile_inset_row_index_shift_simulated" if is_simulated_panel else "profile_inset_row_index_shift"
    row_index += int(config.get(row_index_shift_key, config.get("profile_inset_row_index_shift", 0)))
    row_index = int(np.clip(row_index, 0, matrix.shape[0] - 1))

    profile = smooth_profile_matrix_for_objective(matrix[[row_index]], smoothing_sigma_bins)[0]
    profile = np.clip(np.asarray(profile, dtype=float), 0.0, None)
    profile_max = float(np.nanmax(profile)) if profile.size else 0.0
    if profile_max > 0.0:
        profile = profile / profile_max

    x_display = x_positions * radius_scale
    radius_display = float(row_radii[row_index]) * radius_scale
    inset_bounds = tuple(config.get("profile_inset_bounds", (0.56, 0.58, 0.38, 0.34)))
    inset = ax.inset_axes(inset_bounds)
    inset.set_zorder(20)
    inset.set_facecolor(config.get("profile_inset_facecolor", (1.0, 1.0, 1.0, 0.78)))
    for spine in inset.spines.values():
        spine.set_color(str(config.get("profile_inset_edgecolor", "white")))
        spine.set_linewidth(0.6)

    inset.plot(
        x_display,
        profile,
        color=str(config.get("profile_inset_curve_color", "black")),
        linewidth=float(config.get("profile_inset_curve_linewidth", 0.8)),
        zorder=2,
    )
    inset.fill_between(
        x_display,
        0.0,
        profile,
        where=x_display <= radius_display,
        color=_color_with_alpha(marker_color, float(config.get("profile_inset_shade_alpha", 0.18))),
        linewidth=0,
        zorder=1,
    )
    inset.axvline(
        radius_display,
        color=marker_color,
        linewidth=float(config.get("profile_inset_radius_linewidth", 0.8)),
        zorder=3,
    )
    inset.scatter(
        [radius_display],
        [float(np.interp(radius_display, x_display, profile))],
        s=8.0,
        facecolor=_color_with_alpha(marker_color, 0.70),
        edgecolor="white",
        linewidth=0.4,
        zorder=4,
    )

    inset_x_limits = _ensure_float_tuple(config.get("profile_inset_x_limits"))
    if inset_x_limits is not None:
        inset.set_xlim((inset_x_limits[0] * radius_scale, inset_x_limits[1] * radius_scale))
    else:
        inset.set_xlim(float(x_display[0]), float(x_display[-1]))
    inset.set_ylim(0.0, 1.05)

    inset.text(
        0.06,
        0.86,
        str(config.get("profile_inset_label", r"$I(r)$")),
        transform=inset.transAxes,
        ha="left",
        va="top",
        fontsize=float(config.get("profile_inset_title_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
        color="black",
        zorder=5,
    )
    fraction_label_template = str(config.get("profile_inset_fraction_label", f"{int(round(100 * float(fraction)))}%"))
    fraction_label = fraction_label_template.format(
        fraction=float(fraction),
        fraction_pct=int(round(100 * float(fraction))),
        radius=radius_display,
        quantile=float(display_quantile),
    )
    if fraction_label:
        inset.text(
            0.94,
            0.12,
            fraction_label,
            transform=inset.transAxes,
            ha="right",
            va="bottom",
            fontsize=float(config.get("profile_inset_fraction_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
            color=marker_color,
            zorder=5,
        )
    if bool(config.get("profile_inset_show_radius_marker_label", False)):
        inset_x_limits = inset.get_xlim()
        inset_span = float(inset_x_limits[1] - inset_x_limits[0])
        if inset_span > 0.0:
            radius_fraction = np.clip((radius_display - float(inset_x_limits[0])) / inset_span, 0.0, 1.0)
            inset.text(
                float(radius_fraction),
                float(config.get("profile_inset_radius_marker_y", -0.09)),
                str(config.get("profile_inset_radius_marker_label", r"$r_e$")),
                transform=inset.transAxes,
                ha="center",
                va="top",
                fontsize=float(config.get("profile_inset_radius_marker_fontsize", config.get("profile_inset_label_fontsize", 5.2))),
                color=marker_color,
                bbox=dict(config.get("profile_inset_radius_marker_bbox", {})),
                clip_on=False,
                zorder=5,
            )
    if bool(config.get("profile_inset_show_radius_label", False)):
        radius_label = str(config.get("profile_inset_radius_label_format", "r={radius:.1f}")).format(
            radius=radius_display,
            fraction=float(fraction),
            fraction_pct=int(round(100 * float(fraction))),
            quantile=float(display_quantile),
        )
        radius_label_position = str(config.get("profile_inset_radius_label_position", "inside")).lower()
        if radius_label_position in {"below", "below_inset", "outside"}:
            ax.text(
                float(inset_bounds[0]) + float(config.get("profile_inset_radius_label_x", 0.04)),
                max(0.02, float(inset_bounds[1]) - float(config.get("profile_inset_radius_label_y_offset", 0.035))),
                radius_label,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=float(config.get("profile_inset_label_fontsize", 5.2)),
                color=marker_color,
                zorder=21,
            )
        else:
            inset.text(
                0.06,
                0.10,
                radius_label,
                transform=inset.transAxes,
                ha="left",
                va="bottom",
                fontsize=float(config.get("profile_inset_label_fontsize", 5.2)),
                color=marker_color,
                zorder=5,
            )
    if bool(config.get("profile_inset_hide_ticks", True)):
        inset.set_xticks([])
        inset.set_yticks([])
    else:
        inset.tick_params(axis="both", labelsize=float(config.get("profile_inset_label_fontsize", 5.2)), length=1.5)


def plot_profile_overlay_panel(
    ax: plt.Axes,
    bundle: dict[str, object],
    config: dict[str, object],
) -> None:
    selected_conditions = tuple(config["selected_conditions"])
    selected_fractions = tuple(float(fraction) for fraction in config["selected_fractions"])
    observed_prepared = bundle["observed_prepared"]
    simulated_prepared = bundle["fit_result"]["best_simulations"]
    max_radius_bin = config.get("max_radius_bin", bundle.get("objective_max_radius_bin"))
    smoothing_sigma_bins = float(config.get("smoothing_sigma_bins", bundle["objective_cumulative_smoothing_sigma_bins"]))
    representation = str(config.get("representation", bundle["cumulative_quantile_representation"]))
    quantile_display = str(config.get("quantile_display", "direct"))
    radius_scale = float(config.get("radius_bin_to_nm", 1.0))
    simulated_colors = {str(key): str(value) for key, value in dict(config.get("simulated_colors", {})).items()}
    fraction_label_x_values = {float(fraction): [] for fraction in selected_fractions}
    fraction_label_anchor_y = float(config.get("fraction_label_anchor_y", 0.95))

    for condition_name in selected_conditions:
        observed = observed_prepared[condition_name]
        simulated = simulated_prepared[condition_name]
        display_name = str(config["display_labels"].get(condition_name, condition_name))
        color = str(config["colors"][condition_name])
        simulated_color = simulated_colors.get(condition_name, color)
        observed_quantiles, observed_curves = _cumulative_radius_quantile_curves_for_prepared(
            observed,
            fractions=selected_fractions,
            sim_context=bundle["sim_context"],
            max_radius_bin=float(max_radius_bin) if max_radius_bin is not None else None,
            smoothing_sigma_bins=smoothing_sigma_bins,
            representation=representation,
        )
        simulated_quantiles, simulated_curves = _cumulative_radius_quantile_curves_for_prepared(
            simulated,
            fractions=selected_fractions,
            sim_context=bundle["sim_context"],
            max_radius_bin=float(max_radius_bin) if max_radius_bin is not None else None,
            smoothing_sigma_bins=smoothing_sigma_bins,
            representation=representation,
        )
        observed_display_quantiles = _display_quantile(observed_quantiles, quantile_display)
        simulated_display_quantiles = _display_quantile(simulated_quantiles, quantile_display)
        alpha_by_fraction = {float(k): float(v) for k, v in dict(config.get("fraction_alpha", {})).items()}
        for fraction_index, fraction in enumerate(selected_fractions):
            alpha = alpha_by_fraction.get(float(fraction), 0.9)
            observed_curve_display = np.asarray(observed_curves[fraction_index], dtype=float) * radius_scale
            simulated_curve_display = np.asarray(simulated_curves[fraction_index], dtype=float) * radius_scale
            ax.plot(
                observed_curve_display,
                observed_display_quantiles,
                color=color,
                alpha=alpha,
                linewidth=float(config["observed_linewidth"]),
            )
            ax.plot(
                simulated_curve_display,
                simulated_display_quantiles,
                color=simulated_color,
                alpha=alpha,
                linewidth=float(config["simulated_linewidth"]),
                linestyle="--",
            )
            if bool(config.get("show_fraction_labels_below", False)):
                fraction_label_x_values[float(fraction)].extend(
                    [
                        _interp_curve_at_y(
                            fraction_label_anchor_y,
                            np.asarray(observed_display_quantiles, dtype=float),
                            observed_curve_display,
                        ),
                        _interp_curve_at_y(
                            fraction_label_anchor_y,
                            np.asarray(simulated_display_quantiles, dtype=float),
                            simulated_curve_display,
                        ),
                    ]
                )
            if (
                config.get("highlight_quantile") is not None
                and condition_name == str(config.get("highlight_condition", condition_name))
                and float(fraction) in {float(value) for value in config.get("highlight_fractions", ())}
            ):
                highlight_quantile = float(config["highlight_quantile"])
                highlight_analysis_quantile = float(_analysis_quantile_from_display(highlight_quantile, quantile_display))
                observed_radius = float(
                    np.interp(highlight_analysis_quantile, observed_quantiles, observed_curves[fraction_index])
                )
                simulated_radius = float(
                    np.interp(highlight_analysis_quantile, simulated_quantiles, simulated_curves[fraction_index])
                )
                observed_radius_display = observed_radius * radius_scale
                simulated_radius_display = simulated_radius * radius_scale
                highlight_color = str(config.get("highlight_color", color))
                highlight_edgecolor = str(config.get("highlight_marker_edgecolor", "#7f1d1d"))
                highlight_fill_alpha = float(config.get("highlight_marker_fill_alpha", 1.0))
                simulated_highlight_color = config.get("highlight_simulated_color")
                simulated_highlight_color = simulated_color if simulated_highlight_color is None else str(simulated_highlight_color)
                simulated_highlight_edgecolor = config.get("highlight_simulated_marker_edgecolor")
                simulated_highlight_edgecolor = (
                    simulated_highlight_color if simulated_highlight_edgecolor is None else str(simulated_highlight_edgecolor)
                )
                simulated_highlight_fill_alpha = float(config.get("highlight_simulated_marker_fill_alpha", 1.0))
                ax.scatter(
                    [observed_radius_display],
                    [highlight_quantile],
                    s=float(config.get("highlight_marker_size", 18.0)),
                    facecolor=_color_with_alpha(highlight_color, highlight_fill_alpha),
                    edgecolor=highlight_edgecolor,
                    linewidth=float(config.get("highlight_marker_linewidth", 0.8)),
                    zorder=8,
                )
                if bool(config.get("show_radius_drop_line", True)):
                    ax.plot(
                        [observed_radius_display, observed_radius_display],
                        [highlight_quantile, float(config.get("radius_drop_y", 0.98))],
                        color=highlight_color,
                        linestyle=str(config.get("radius_drop_linestyle", "-")),
                        linewidth=float(config.get("radius_drop_linewidth", 0.8)),
                        alpha=0.95,
                        zorder=7,
                    )
                if bool(config.get("show_radius_label", True)):
                    radius_label = str(config.get("radius_label_format", "r={radius:.1f}")).format(
                        radius=observed_radius_display,
                        fraction=float(fraction),
                        fraction_pct=int(round(100 * float(fraction))),
                        quantile=highlight_quantile,
                    )
                    ax.text(
                        observed_radius_display + float(config.get("radius_label_dx", 0.35)) * radius_scale,
                        float(config.get("radius_label_y", 0.96)),
                        radius_label,
                        ha=str(config.get("radius_label_ha", "left")),
                        va="bottom",
                        fontsize=float(config.get("radius_label_fontsize", 5.8)),
                        color=str(config.get("radius_label_color", highlight_color)),
                        zorder=9,
                    )
                if bool(config.get("highlight_fraction_labels", False)):
                    ax.text(
                        observed_radius_display + float(config.get("highlight_label_dx", 0.8)) * radius_scale,
                        highlight_quantile,
                        f"{int(round(100 * fraction))}%",
                        ha="left",
                        va="center",
                        fontsize=float(config.get("highlight_label_fontsize", 5.8)),
                        color=color,
                        zorder=9,
                    )
                ax.scatter(
                    [simulated_radius_display],
                    [highlight_quantile],
                    s=float(config.get("highlight_marker_size", 18.0)),
                    facecolor=_color_with_alpha(simulated_highlight_color, simulated_highlight_fill_alpha),
                    edgecolor=simulated_highlight_edgecolor,
                    linewidth=float(config.get("highlight_marker_linewidth", 0.8)),
                    zorder=8,
                )
                if bool(config.get("show_simulated_radius_drop_line", config.get("show_radius_drop_line", True))):
                    ax.plot(
                        [simulated_radius_display, simulated_radius_display],
                        [highlight_quantile, float(config.get("radius_drop_y", 0.98))],
                        color=simulated_highlight_color,
                        linestyle=str(config.get("radius_drop_linestyle", "-")),
                        linewidth=float(config.get("radius_drop_linewidth", 0.8)),
                        alpha=0.95,
                        zorder=7,
                    )

    for boundary_guide in tuple(config.get("boundary_guides", ())):
        boundary_guide = float(boundary_guide)
        ax.axhline(
            boundary_guide,
            color=str(config.get("boundary_guide_color", "0.80")),
            linestyle=":",
            linewidth=float(config.get("boundary_guide_linewidth", 0.6)),
            alpha=float(config.get("boundary_guide_alpha", 0.65)),
            zorder=0,
        )

    for guide_quantile in tuple(config.get("guide_quantiles", ())):
        guide_quantile = float(guide_quantile)
        ax.axhline(
            guide_quantile,
            color=str(config.get("guide_color", "0.7")),
            linestyle=":",
            linewidth=float(config.get("guide_linewidth", 0.7)),
            alpha=float(config.get("guide_alpha", 0.55)),
            zorder=0,
        )
        if bool(config.get("guide_label", True)):
            ax.text(
                0.98,
                guide_quantile,
                f"q={guide_quantile:.2f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=5.8,
                color=str(config.get("guide_color", "0.7")),
            )

    if bool(config.get("show_fraction_labels_below", False)):
        label_y = float(config.get("fraction_label_y", 1.10))
        span_y = float(config.get("fraction_label_span_y", 1.04))
        fraction_label_centers: list[float] = []
        for fraction in selected_fractions:
            x_values = [value for value in fraction_label_x_values.get(float(fraction), []) if np.isfinite(value)]
            if not x_values:
                continue
            x_center = float(np.mean(x_values))
            fraction_label_centers.append(x_center)
            if bool(config.get("fraction_label_show_span", True)) and len(x_values) > 1:
                ax.plot(
                    [float(np.min(x_values)), float(np.max(x_values))],
                    [span_y, span_y],
                    color=str(config.get("fraction_label_span_color", "0.35")),
                    linewidth=float(config.get("fraction_label_span_linewidth", 0.8)),
                    solid_capstyle="round",
                    zorder=3,
                )
            ax.text(
                x_center,
                label_y,
                str(config.get("fraction_label_format", "{fraction_pct}%")).format(
                    fraction=float(fraction),
                    fraction_pct=int(round(100 * float(fraction))),
                ),
                ha="center",
                va="center",
                fontsize=float(config.get("fraction_label_fontsize", 6.0)),
                color=str(config.get("fraction_label_color", "0.15")),
                zorder=4,
            )
        fraction_group_label = str(config.get("fraction_group_label", "")).strip()
        if fraction_group_label and fraction_label_centers:
            ax.text(
                max(fraction_label_centers) + float(config.get("fraction_group_label_dx", 1.1)) * radius_scale,
                label_y,
                fraction_group_label,
                ha="left",
                va="center",
                fontsize=float(config.get("fraction_group_label_fontsize", 6.0)),
                color=str(config.get("fraction_group_label_color", "0.15")),
                zorder=4,
            )

    ax.set_xlabel(str(config["x_label"]))
    ax.set_ylabel(str(config["y_label"]))
    if bool(config.get("show_title", True)):
        ax.set_title(str(config["title"]))
    else:
        ax.set_title("")
    y_limits = _ensure_float_tuple(config["y_limits"])
    if y_limits is not None:
        ax.set_ylim(y_limits)
    else:
        ax.set_ylim(1.0, 0.0)
    y_ticks = config.get("y_ticks")
    if y_ticks is not None:
        ax.set_yticks([float(value) for value in y_ticks])
        y_tick_labels = config.get("y_tick_labels")
        if y_tick_labels is not None:
            ax.set_yticklabels([str(value) for value in y_tick_labels])
    else:
        y_tick_step = config.get("y_tick_step")
        if y_tick_step is not None:
            tick_step = float(y_tick_step)
            ax.set_yticks(np.arange(0.0, 1.0 + tick_step * 0.5, tick_step))
    x_limits = _ensure_float_tuple(config.get("x_limits"))
    if x_limits is not None:
        ax.set_xlim((x_limits[0] * radius_scale, x_limits[1] * radius_scale))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if simulated_colors:
        condition_handles = []
        for condition in selected_conditions:
            label = str(config["display_labels"][condition])
            condition_handles.append(
                Line2D([0], [0], color=str(config["colors"][condition]), linewidth=2.0, linestyle="-", label=f"{label} exp")
            )
            condition_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=simulated_colors.get(condition, str(config["colors"][condition])),
                    linewidth=2.0,
                    linestyle="--",
                    label=f"{label} sim",
                )
            )
        source_handles = []
    else:
        condition_handles = [
            Line2D([0], [0], color=str(config["colors"][condition]), linewidth=2.0, label=str(config["display_labels"][condition]))
            for condition in selected_conditions
        ]
        source_handles = [
            Line2D([0], [0], color="black", linewidth=1.8, linestyle="-", label="Exp."),
            Line2D([0], [0], color="black", linewidth=1.8, linestyle="--", label="Sim."),
        ]
    if bool(config.get("include_fraction_legend", True)):
        fraction_handles = [
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=1.8,
                alpha={float(k): float(v) for k, v in dict(config.get("fraction_alpha", {})).items()}.get(float(fraction), 0.9),
                label=f"{int(round(100 * fraction))}%{str(config.get('fraction_legend_suffix', ' signal'))}",
            )
            for fraction in selected_fractions
        ]
    else:
        fraction_handles = []
    ax.legend(
        handles=[*condition_handles, *source_handles, *fraction_handles],
        frameon=False,
        loc=str(config.get("legend_loc", "upper left")),
        ncol=int(config.get("legend_ncol", 1)),
        fontsize=float(config.get("legend_fontsize", plt.rcParams.get("legend.fontsize", 7.0))),
        borderaxespad=0.0,
        handlelength=float(config.get("legend_handlelength", 1.8)),
        columnspacing=float(config.get("legend_columnspacing", 1.0)),
        labelspacing=float(config.get("legend_labelspacing", 0.5)),
    )


def _significance_marker(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "ns"
    if p_value <= 0.001:
        return "***"
    if p_value <= 0.01:
        return "**"
    if p_value <= 0.05:
        return "*"
    return "ns"


def _compact_numeric_tick_formatter(value: float, _pos: int) -> str:
    if not np.isfinite(value):
        return ""
    rounded_int = round(float(value))
    if np.isclose(value, rounded_int, atol=1e-9):
        return f"{int(rounded_int)}"
    if np.isclose(value * 2.0, round(value * 2.0), atol=1e-9):
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _apply_compact_numeric_ticks(ax: plt.Axes, *, x: bool = True, y: bool = True) -> None:
    formatter = FuncFormatter(_compact_numeric_tick_formatter)
    if x:
        ax.xaxis.set_major_formatter(formatter)
    if y:
        ax.yaxis.set_major_formatter(formatter)


def _demote_half_ticks_to_minor(ax: plt.Axes, *, x: bool = False, y: bool = True) -> None:
    def _split_ticks(values: np.ndarray) -> tuple[list[float], list[float]]:
        majors: list[float] = []
        minors: list[float] = []
        for value in values:
            if not np.isfinite(value):
                continue
            rounded = round(float(value))
            if np.isclose(value, rounded, atol=1e-9):
                majors.append(float(value))
            else:
                minors.append(float(value))
        return majors, minors

    if x:
        ticks = np.asarray(ax.get_xticks(), dtype=float)
        majors, minors = _split_ticks(ticks)
        if majors:
            ax.set_xticks(majors)
        if minors:
            ax.set_xticks(minors, minor=True)
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda _value, _pos: ""))
            ax.tick_params(axis="x", which="minor", length=3.0, width=0.8)
    if y:
        ticks = np.asarray(ax.get_yticks(), dtype=float)
        majors, minors = _split_ticks(ticks)
        if majors:
            ax.set_yticks(majors)
        if minors:
            ax.set_yticks(minors, minor=True)
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda _value, _pos: ""))
            ax.tick_params(axis="y", which="minor", length=3.0, width=0.8)


def plot_sencyt_panel(ax: plt.Axes, config: dict[str, object]) -> pd.DataFrame:
    source_mode = str(config.get("source_mode", "workbook_rows")).lower()

    def _load_condition_replicates(workbook_path: Path, use_normalized: bool) -> dict[str, pd.DataFrame]:
        if not workbook_path.exists():
            raise FileNotFoundError(f"Could not find osmotic shock workbook at {workbook_path}")
        sheet_names = pd.ExcelFile(workbook_path).sheet_names
        suffix = "data normalized" if use_normalized else "data"
        sheets = [name for name in sheet_names if str(name).endswith(suffix)]
        if not sheets:
            raise ValueError(f"No sheets ending with {suffix!r} found in {workbook_path.name}")
        replicates: dict[str, pd.DataFrame] = {}
        for sheet in sheets:
            replicate = str(sheet).split()[0]
            df = pd.read_excel(workbook_path, sheet_name=sheet, header=None)
            df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
            df.columns = [f"{replicate}_cell_{index + 1:02d}" for index in range(df.shape[1])]
            replicates[replicate] = df
        return replicates

    if source_mode in {"hyperhypo_rows", "hyper_hypo_rows", "hyperhypo"}:
        data_path = Path(config["data_path"])
        if not data_path.exists():
            raise FileNotFoundError(f"Could not find Hyper/Hypo workbook at {data_path}")
        df = pd.read_excel(data_path, header=None).dropna(how="all")
        name_column = int(config.get("condition_name_column", 0))
        row_names = df.iloc[:, name_column].astype(str).tolist()
        value_df = df.drop(df.columns[name_column], axis=1)
        row_lookup: dict[str, np.ndarray] = {}
        for row_name, (_, row_values) in zip(row_names, value_df.iterrows(), strict=True):
            row_lookup[str(row_name)] = pd.to_numeric(row_values, errors="coerce").dropna().to_numpy(dtype=float)

        hyper_label = str(config.get("hyper_label", "Hyper"))
        iso_label = str(config.get("iso_label", "Iso"))
        hypo_label = str(config.get("hypo_label", "Hypo"))
        row_name_map = dict(config.get("row_name_map", {}))

        def _row_values_for(spec: object) -> np.ndarray:
            if isinstance(spec, (list, tuple)):
                arrays = [row_lookup[str(name)] for name in spec if str(name) in row_lookup]
                return np.concatenate(arrays) if arrays else np.asarray([], dtype=float)
            return np.asarray(row_lookup.get(str(spec), np.asarray([], dtype=float)), dtype=float)

        group_values = {
            hyper_label: _row_values_for(row_name_map.get(hyper_label, "Hyper_t_end")),
            iso_label: _row_values_for(row_name_map.get(iso_label, ["Hyper_t_0", "Hypo_t_0"])),
            hypo_label: _row_values_for(row_name_map.get(hypo_label, "Hypo_t_end")),
        }
        max_allowed = config.get("remove_values_above")
        if max_allowed is not None:
            cutoff = float(max_allowed)
            group_values = {
                name: values[np.isfinite(values) & (values <= cutoff)]
                for name, values in group_values.items()
            }
        row_records = [
            {"Condition": condition_name, "Value": float(value)}
            for condition_name, values in group_values.items()
            for value in values
        ]
        long_df = pd.DataFrame(row_records)
        configured_order = list(config.get("condition_order", []))
        order = [condition for condition in configured_order if condition in group_values]
        if not order:
            order = list(group_values)
    elif source_mode in {"osmotic_time_traces", "time_traces", "shock_first_last"}:
        use_normalized = bool(config.get("use_normalized", False))
        hyper_label = str(config.get("hyper_label", "Hyper"))
        iso_label = str(config.get("iso_label", "Iso"))
        hypo_label = str(config.get("hypo_label", "Hypo"))
        first_timepoint = int(config.get("first_timepoint", 0))
        last_timepoint = int(config.get("last_timepoint", -1))
        hyper_path = Path(config["hyper_path"])
        hypo_path = Path(config["hypo_path"])
        hyper_traces = pd.concat(_load_condition_replicates(hyper_path, use_normalized).values(), axis=1)
        hypo_traces = pd.concat(_load_condition_replicates(hypo_path, use_normalized).values(), axis=1)
        group_values = {
            hyper_label: hyper_traces.iloc[last_timepoint].dropna().to_numpy(dtype=float),
            iso_label: np.concatenate(
                [
                    hyper_traces.iloc[first_timepoint].dropna().to_numpy(dtype=float),
                    hypo_traces.iloc[first_timepoint].dropna().to_numpy(dtype=float),
                ]
            ),
            hypo_label: hypo_traces.iloc[last_timepoint].dropna().to_numpy(dtype=float),
        }
        row_records = [
            {"Condition": condition_name, "Value": float(value)}
            for condition_name, values in group_values.items()
            for value in values
        ]
        long_df = pd.DataFrame(row_records)
        configured_order = list(config.get("condition_order", []))
        order = [condition for condition in configured_order if condition in group_values]
        if not order:
            order = list(group_values)
    else:
        data_path = Path(config["data_path"])
        if not data_path.exists():
            raise FileNotFoundError(f"Could not find sencyt workbook at {data_path}")

        data_layout = str(config.get("data_layout", "columns")).lower()
        read_excel_kwargs = {"header": None} if data_layout in {"rows", "row"} else {}
        df = pd.read_excel(data_path, **read_excel_kwargs).dropna(how="all")
        if data_layout in {"rows", "row"}:
            name_column = config.get("condition_name_column", 0)
            if isinstance(name_column, str):
                condition_names = df[name_column].astype(str).tolist()
                value_df = df.drop(columns=[name_column])
            else:
                name_index = int(name_column)
                condition_names = df.iloc[:, name_index].astype(str).tolist()
                value_df = df.drop(df.columns[name_index], axis=1)
            row_records = []
            for condition_name, (_, row_values) in zip(condition_names, value_df.iterrows(), strict=True):
                numeric_values = pd.to_numeric(row_values, errors="coerce").dropna().to_numpy(dtype=float)
                for value in numeric_values:
                    row_records.append({"Condition": str(condition_name), "Value": float(value)})
            long_df = pd.DataFrame(row_records)
            configured_order = list(config.get("condition_order", []))
            order = [condition for condition in configured_order if condition in set(long_df["Condition"])]
            if not order:
                order = [str(name) for name in condition_names if str(name) in set(long_df["Condition"])]
        else:
            order = [column for column in df.columns if df[column].notna().any()]
            long_df = df[order].melt(var_name="Condition", value_name="Value").dropna()
            configured_order = list(config.get("condition_order", []))
            if configured_order:
                order = [condition for condition in configured_order if condition in order]
    long_df["Condition"] = long_df["Condition"].astype(str)
    long_df["Condition"] = pd.Categorical(long_df["Condition"], categories=order, ordered=True)

    plot_mode = str(config.get("plot_mode", "violin")).lower()
    scatter_only_mode = plot_mode in {"scatter_only", "scatter", "points_only"}
    if not scatter_only_mode:
        sns.violinplot(
            data=long_df,
            x="Condition",
            y="Value",
            hue="Condition",
            order=order,
            hue_order=order,
            palette=dict(config["palette"]),
            dodge=False,
            cut=float(config.get("violin_cut", 0.0)),
            bw_adjust=float(config.get("violin_bw_adjust", 1.0)),
            inner=None,
            linewidth=float(config["violin_linewidth"]),
            legend=False,
            ax=ax,
        )
        if ax.legend_ is not None:
            ax.legend_.remove()
        sns.stripplot(
            data=long_df,
            x="Condition",
            y="Value",
            hue="Condition",
            order=order,
            hue_order=order,
            palette=dict(config.get("point_palette", config["palette"])),
            dodge=False,
            size=float(config["point_size"]),
            jitter=float(config["jitter"]),
            alpha=0.8,
            legend=False,
            ax=ax,
        )
        if ax.legend_ is not None:
            ax.legend_.remove()
    else:
        rng = np.random.default_rng(int(config.get("jitter_seed", 42)))
        point_palette = dict(config.get("point_palette", config["palette"]))
        jitter_sigma = float(config.get("scatter_jitter_sigma", 0.045))
        point_alpha = float(config.get("scatter_alpha", 0.70))
        point_size = float(config.get("scatter_point_size", 22.0))
        for index, condition in enumerate(order):
            values = long_df.loc[long_df["Condition"] == condition, "Value"].to_numpy(dtype=float)
            if values.size == 0:
                continue
            jitter = rng.normal(0.0, jitter_sigma, size=values.size)
            ax.scatter(
                index + jitter,
                values,
                s=point_size,
                color=str(point_palette.get(condition, config["palette"].get(condition, "#222222"))),
                alpha=point_alpha,
                linewidths=0.0,
                zorder=3,
            )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)

    grouped = long_df.groupby("Condition", observed=True)["Value"]
    means = grouped.mean()
    stds = grouped.std()
    for index, condition in enumerate(order):
        ax.errorbar(
            index,
            means[condition],
            yerr=stds[condition],
            fmt="o",
            color="black",
            capsize=3.0,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.2,
            markersize=float(config.get("summary_marker_size", 6.5 if scatter_only_mode else 3.8)),
            zorder=10,
        )

    auto_y_lower, auto_y_upper = ax.get_ylim()
    y_limits = _ensure_float_tuple(config["y_limits"])
    if y_limits is not None:
        lower_limit = float(y_limits[0])
        if bool(config.get("violin_preserve_auto_lower", True)) and not scatter_only_mode:
            lower_limit = min(lower_limit, float(auto_y_lower))
        ax.set_ylim((lower_limit, float(y_limits[1])))
    y_lower, y_upper = ax.get_ylim()
    y_span = y_upper - y_lower
    stats_pairs = list(config.get("stats_pairs", []))
    if not stats_pairs and len(order) >= 2:
        stats_pairs = list(zip(order[:-1], order[1:]))
    pair_records: list[dict[str, object]] = []
    if stats_pairs:
        bracket_height = 0.03 * y_span
        bracket_spacing = 0.08 * y_span
        current_bottom = min(
            float(long_df["Value"].max()) + 0.05 * y_span,
            y_upper - (0.10 + 0.05 * max(len(stats_pairs) - 1, 0)) * y_span,
        )
        order_index = {condition: idx for idx, condition in enumerate(order)}
        for condition_a, condition_b in stats_pairs:
            if condition_a not in order_index or condition_b not in order_index:
                continue
            values_a = long_df.loc[long_df["Condition"] == condition_a, "Value"]
            values_b = long_df.loc[long_df["Condition"] == condition_b, "Value"]
            p_value = float(mannwhitneyu(values_a, values_b, alternative="two-sided").pvalue)
            marker = _significance_marker(p_value)
            if marker == "ns":
                continue
            idx_a = order_index[condition_a]
            idx_b = order_index[condition_b]
            left = min(idx_a, idx_b)
            right = max(idx_a, idx_b)
            bracket_top = current_bottom + bracket_height
            ax.plot([left, left, right, right], [current_bottom, bracket_top, bracket_top, current_bottom], lw=1.2, c="black")
            ax.text(
                0.5 * (left + right),
                bracket_top + 0.01 * y_span,
                f"{marker} ({_format_p_value(p_value)})",
                ha="center",
                va="bottom",
                color="black",
                fontsize=float(config["annotation_fontsize"]),
            )
            pair_records.append(
                {
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "n_a": int(values_a.shape[0]),
                    "n_b": int(values_b.shape[0]),
                    "stat_test": "mann-whitney",
                    "p_value": p_value,
                    "marker": marker,
                }
            )
            current_bottom += bracket_spacing

    ax.set_xlabel("")
    ax.set_ylabel(str(config["ylabel"]))
    if bool(config.get("show_title", True)):
        ax.set_title(str(config["title"]))
    else:
        ax.set_title("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    _apply_compact_numeric_ticks(ax, x=False, y=True)
    _demote_half_ticks_to_minor(ax, x=False, y=True)

    return pd.DataFrame(pair_records)


def plot_placeholder_panel(ax: plt.Axes, placeholder: dict[str, object], style: dict[str, object]) -> None:
    kind = str(placeholder.get("kind", "image")).lower()
    if kind in {"dual_axis_material_strain_exact", "dual-axis-material-strain-exact", "winner_strain_exact"}:
        plot_dual_axis_material_strain_exact_panel(ax, placeholder)
        return
    if kind in {"dual_axis_material_strain_series", "dual-axis-material-strain-series", "winner_strain_series"}:
        plot_dual_axis_material_strain_series_panel(ax, placeholder)
        return
    if kind in {"hypo_material_strain", "hypo-strain", "material_strain"}:
        plot_hypo_material_strain_panel(ax, placeholder)
        return
    if kind in {"hypo_axis_strain_compare", "hypo-axis-strain-compare", "axis_strain_compare"}:
        plot_hypo_axis_strain_comparison_panel(ax, placeholder)
        return
    if kind in {"axis_profile", "osmotic_long_axis", "nup62_axis_profile"}:
        plot_axis_profile_placeholder_panel(ax, placeholder)
        return
    if kind in {"axis_profile_long_short_compare", "long_short_axis_profile", "hypo_axis_profile_compare"}:
        plot_axis_profile_long_short_compare_panel(ax, placeholder)
        return

    image_path = placeholder.get("image_path")
    title = str(placeholder.get("title", "Placeholder"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(str(style["facecolor"]))

    image_loaded = False
    if image_path:
        image_path = Path(image_path)
        if image_path.exists() and image_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            ax.imshow(mpimg.imread(image_path))
            image_loaded = True

    if not image_loaded:
        ax.text(
            0.5,
            0.5,
            title,
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=str(style["text_color"]),
            fontsize=8.0,
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(float(style["linewidth"]))
        spine.set_edgecolor(str(style["edgecolor"]))


def _solve_hypo_material_strain_solution(setting: dict[str, object]) -> dict[str, np.ndarray | float | object]:
    import inspect
    import importlib

    solver_defaults = default_hypo_material_strain_setting()
    solver_args = {**solver_defaults, **setting}

    model = importlib.import_module("FIG1_2_hypo_winner_shear_lag_model")
    helpers = importlib.import_module("FIG1_2_strain_analysis_helpers")
    model.NPZ_BEFORE = str(setting.get("npz_before", MATERIALS_DIR / "spline_slice_before.npz"))
    model.NPZ_AFTER = str(setting.get("npz_after", MATERIALS_DIR / "spline_slice_after.npz"))
    model.SHIFTS = {
        "before_x": float(setting.get("shift_before_x", model.SHIFTS.get("before_x", -13.1))),
        "before_y": float(setting.get("shift_before_y", model.SHIFTS.get("before_y", -2.0))),
        "after_x": float(setting.get("shift_after_x", model.SHIFTS.get("after_x", -13.4))),
        "after_y": float(setting.get("shift_after_y", model.SHIFTS.get("after_y", -2.3))),
    }
    allowed_run_analysis_keys = set(inspect.signature(helpers.run_analysis).parameters)

    def _compatible_run_analysis(**kwargs):
        filtered_kwargs = {key: value for key, value in kwargs.items() if key in allowed_run_analysis_keys}
        return helpers.run_analysis(**filtered_kwargs)

    model.run_analysis = _compatible_run_analysis

    solved = model.solve_hypo_winner_shear_lag(
        kN_bottom=float(solver_args["kN_bottom"]),
        kN_top=float(solver_args["kN_top"]),
        kT_base=float(solver_args["kT_base"]),
        kT_bottom=float(solver_args["kT_bottom"]),
        kT_top=float(solver_args["kT_top"]),
        Ks=float(solver_args["Ks"]),
        hoop_level=float(solver_args["hoop_level"]),
        drive_bottom=float(solver_args["drive_bottom"]),
        drive_top=float(solver_args["drive_top"]),
        mask_width=float(solver_args["mask_width"]),
        pref_smooth_width=float(solver_args["pref_smooth_width"]),
        bottom_mode=str(solver_args["bottom_mode"]),
        bottom_normal_half_width=float(solver_args["bottom_normal_half_width"]),
        bottom_shear_half_width=float(solver_args["bottom_shear_half_width"]),
        bottom_shear_center_shift=float(solver_args["bottom_shear_center_shift"]),
        top_shear_half_width=float(solver_args["top_shear_half_width"]),
        symmetrize_nucleus=bool(solver_args["symmetrize_nucleus"]),
    )
    return solved


def _load_dual_axis_strain_modules() -> tuple[object, object]:
    import importlib
    import sys

    module_dir = DUAL_AXIS_STRAIN_DIR if DUAL_AXIS_STRAIN_DIR.exists() else FIG3_DIR
    module_dir_str = str(module_dir)
    added_path = False
    if module_dir_str not in sys.path:
        sys.path.insert(0, module_dir_str)
        added_path = True
    try:
        sys.modules.pop("FIG1_2_hypo_winner_shear_lag_model", None)
        sys.modules.pop("FIG1_2_strain_analysis_helpers", None)
        helpers_mod = importlib.import_module("FIG1_2_strain_analysis_helpers")
        model_mod = importlib.import_module("FIG1_2_hypo_winner_shear_lag_model")
    finally:
        if added_path and module_dir_str in sys.path:
            sys.path.remove(module_dir_str)
    return model_mod, helpers_mod


def _build_scaled_after_npz(npz_before: str, npz_after: str, scale: float, model: object) -> str:
    temp_dir = FIG3_DIR / "outputs" / "_dual_axis_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    before_path = Path(npz_before)
    after_path = Path(npz_after)
    scale_tag = f"{scale:.3f}".replace(".", "p").replace("-", "m")
    out_path = temp_dir / f"{before_path.stem}__{after_path.stem}__scale_{scale_tag}.npz"
    if out_path.exists():
        return str(out_path)

    with np.load(before_path) as before_npz, np.load(after_path) as after_npz:
        before_dict = {key: before_npz[key] for key in before_npz.files}
        after_dict = {key: after_npz[key] for key in after_npz.files}

    key_y = str(getattr(model, "KEY_Y", "yB"))
    key_z = str(getattr(model, "KEY_Z", "zB"))
    if key_y not in before_dict or key_y not in after_dict or key_z not in before_dict or key_z not in after_dict:
        raise KeyError(f"Missing expected contour keys {key_y!r}/{key_z!r} in NPZ pair.")

    before_y = np.asarray(before_dict[key_y], dtype=float)
    before_z = np.asarray(before_dict[key_z], dtype=float)
    after_y = np.asarray(after_dict[key_y], dtype=float)
    after_z = np.asarray(after_dict[key_z], dtype=float)
    if before_y.shape != after_y.shape:
        t_before = np.linspace(0.0, 1.0, before_y.size)
        t_after = np.linspace(0.0, 1.0, after_y.size)
        after_y = np.interp(t_before, t_after, after_y)
        after_z = np.interp(t_before, t_after, after_z)

    adjusted_after = dict(after_dict)
    adjusted_after[key_y] = before_y + float(scale) * (after_y - before_y)
    adjusted_after[key_z] = before_z + float(scale) * (after_z - before_z)
    np.savez(out_path, **adjusted_after)
    return str(out_path)


def _solve_dual_axis_material_strain_solution(setting: dict[str, object]) -> dict[str, np.ndarray | float | object]:
    import inspect

    model, _helpers = _load_dual_axis_strain_modules()
    solver_args = dict(setting)
    nucleus = str(solver_args.get("nucleus", "n1"))
    axis = str(solver_args.get("axis", "long"))
    dataset = model.discover_axis_npz_pair(nucleus=nucleus, axis=axis)
    npz_before = str(solver_args.get("npz_before", dataset["npz_before"]))
    npz_after = str(solver_args.get("npz_after", dataset["npz_after"]))
    shifts = solver_args.get("shifts", dataset["shifts"])
    inflation_scale = float(solver_args.pop("inflation_scale", 1.0))
    if not np.isclose(inflation_scale, 1.0):
        npz_after = _build_scaled_after_npz(npz_before, npz_after, inflation_scale, model)
    solver_args["npz_before"] = npz_before
    solver_args["npz_after"] = npz_after
    solver_args["shifts"] = shifts
    allowed_keys = set(inspect.signature(model.solve_hypo_winner_shear_lag).parameters)
    solver_call = {key: value for key, value in solver_args.items() if key in allowed_keys}
    return model.solve_hypo_winner_shear_lag(**solver_call)


def _solve_hypo_material_strain_profile(setting: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    solved = _solve_hypo_material_strain_solution(setting)
    s = np.asarray(solved["s"], dtype=float)
    order = np.argsort(s)
    eps_total = np.asarray(solved["eps_total"], dtype=float)
    return s[order], eps_total[order]


def _normalize_signed_coordinate(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    scale = float(np.nanmax(np.abs(values))) if values.size else np.nan
    if not np.isfinite(scale) or scale <= 0.0:
        return values
    return values / scale


def _shade_sign_regions(ax: plt.Axes, xgrid: np.ndarray, ygrid: np.ndarray) -> None:
    xgrid = np.asarray(xgrid, dtype=float)
    ygrid = np.asarray(ygrid, dtype=float)
    sign = np.sign(ygrid)
    edges = np.where(np.diff(sign) != 0)[0]
    starts = np.r_[0, edges + 1]
    ends = np.r_[edges, len(sign) - 1]
    for start, end in zip(starts, ends):
        if sign[start] == 0:
            continue
        x0, x1 = sorted([xgrid[start], xgrid[end]])
        ax.axvspan(x0, x1, color=("#d9edf7" if sign[start] > 0 else "#f6ddcc"), alpha=0.25, lw=0)


def _shade_weight(ax: plt.Axes, x_values: np.ndarray, weight: np.ndarray, color: str, label: str, threshold: float = 0.05) -> None:
    weight = np.asarray(weight, dtype=float)
    if weight.size == 0:
        return
    max_weight = float(np.nanmax(weight))
    if not np.isfinite(max_weight) or max_weight <= 0.0:
        return
    normalized = weight / max_weight
    ax.fill_between(
        x_values,
        0.0,
        1.0,
        where=normalized > threshold,
        transform=ax.get_xaxis_transform(),
        color=color,
        alpha=0.12,
        lw=0.0,
        label=label,
    )


def _plot_single_material_strain_axis(ax: plt.Axes, setting: dict[str, object], panel_config: dict[str, object], *, show_ylabel: bool, show_legend: bool) -> None:
    solved = _solve_hypo_material_strain_solution(setting)
    s = np.asarray(solved["s"], dtype=float)
    order = np.argsort(s)
    ss = s[order]
    x_values = _normalize_signed_coordinate(ss) if bool(panel_config.get("normalize_x", True)) else ss
    eps_shape = np.asarray(solved["eps_shape"], dtype=float)[order]
    eps_total = np.asarray(solved["eps_total"], dtype=float)[order]
    chi_bottom = np.asarray(solved["chi_bottom"], dtype=float)[order]
    chi_top = np.asarray(solved["chi_top"], dtype=float)[order]

    ax.set_facecolor(str(panel_config.get("facecolor", "white")))
    _shade_weight(ax, x_values, chi_bottom, "#d8b365", "bottom shear")
    _shade_weight(ax, x_values, chi_top, "#bdbdbd", "top shear")
    ax.plot(
        x_values,
        eps_total,
        lw=float(panel_config.get("eps_total_linewidth", 2.4)),
        color=str(setting.get("color", "#1f77b4")),
        label=str(panel_config.get("eps_total_label", "eps_total = eps_shape + Dv")),
        zorder=3,
    )
    ax.plot(
        x_values,
        eps_shape,
        lw=float(panel_config.get("eps_shape_linewidth", 1.5)),
        ls=str(panel_config.get("eps_shape_linestyle", ":")),
        color=str(panel_config.get("eps_shape_color", "0.25")),
        label=str(panel_config.get("eps_shape_label", "eps_shape")),
        zorder=2,
    )
    ax.axhline(0.0, color=str(panel_config.get("zero_line_color", "0.70")), lw=float(panel_config.get("zero_line_linewidth", 1.0)), zorder=1)
    x_limits = panel_config.get("x_limits")
    if x_limits is not None:
        ax.set_xlim(float(x_limits[0]), float(x_limits[1]))
    y_limits = panel_config.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))
    else:
        ymin = min(-0.04, float(np.nanmin(eps_total)) * 1.1)
        ymax = max(float(np.nanmax(eps_total)) * 1.08, 0.18)
        ax.set_ylim(ymin, ymax)
    ax.set_title(str(setting.get("title", setting.get("label", ""))), fontsize=float(panel_config.get("title_fontsize", 6.4)))
    ax.set_xlabel(
        str(panel_config.get("xlabel", "Normalized axis position")),
        fontsize=float(panel_config.get("axis_label_fontsize", 6.2)),
        labelpad=float(panel_config.get("x_labelpad", 0.4)),
    )
    if show_ylabel:
        ax.set_ylabel(
            str(panel_config.get("ylabel", "strain; positive = dilation")),
            fontsize=float(panel_config.get("axis_label_fontsize", 6.2)),
            labelpad=float(panel_config.get("y_labelpad", 0.8)),
        )
    else:
        ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=float(panel_config.get("tick_fontsize", 5.4)))
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(panel_config.get("spine_linewidth", 1.0)))
    if show_legend:
        ax.legend(
            frameon=False,
            fontsize=float(panel_config.get("legend_fontsize", 4.8)),
            loc=str(panel_config.get("legend_loc", "lower right")),
        )


def plot_dual_axis_material_strain_exact_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    setting = dict(placeholder.get("setting", {}))
    if not setting:
        ax.text(0.5, 0.5, "No strain setting", ha="center", va="center", transform=ax.transAxes)
        return

    solved = _solve_dual_axis_material_strain_solution(setting)
    s = np.asarray(solved["s"], dtype=float)
    order = np.argsort(s)
    ss = s[order]
    eps_shape = np.asarray(solved["eps_shape"], dtype=float)[order]
    eps_total = np.asarray(solved["eps_total"], dtype=float)[order]
    chi_bottom = np.asarray(solved["chi_bottom"], dtype=float)[order]
    chi_top = np.asarray(solved["chi_top"], dtype=float)[order]

    ax.set_facecolor(str(placeholder.get("facecolor", "white")))
    _shade_sign_regions(ax, ss, eps_total)
    _shade_weight(ax, ss, chi_bottom, "#d8b365", "bottom shear")
    _shade_weight(ax, ss, chi_top, "#bdbdbd", "top shear")
    ax.plot(ss, eps_total, lw=float(placeholder.get("eps_total_linewidth", 2.4)), color="#1f77b4", label="eps_total = eps_shape + Dv")
    ax.plot(ss, eps_shape, lw=float(placeholder.get("eps_shape_linewidth", 1.6)), ls=":", color="0.25", label="eps_shape")
    ax.axhline(0.0, color=str(placeholder.get("zero_line_color", "0.7")), lw=float(placeholder.get("zero_line_linewidth", 1.0)))
    ax.axvline(0.0, color=str(placeholder.get("zero_line_color", "0.7")), lw=float(placeholder.get("zero_line_linewidth", 1.0)))

    x_limits = placeholder.get("x_limits")
    if x_limits is not None:
        ax.set_xlim(float(x_limits[0]), float(x_limits[1]))
    y_limits = placeholder.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))

    if bool(placeholder.get("show_title", False)):
        axis_name = str(setting.get("axis", "long")).capitalize()
        nucleus = str(setting.get("nucleus", "n1"))
        ax.set_title(f"{axis_name} axis material strain ({nucleus})", fontsize=float(placeholder.get("title_fontsize", 6.3)))
    else:
        ax.set_title("")
    ax.set_xlabel(
        str(placeholder.get("xlabel", "signed arclength from bottom contact center (um)")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.2)),
        labelpad=float(placeholder.get("x_labelpad", 0.4)),
    )
    ax.set_ylabel(
        str(placeholder.get("ylabel", "strain; positive = dilation")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.2)),
        labelpad=float(placeholder.get("y_labelpad", 0.8)),
    )
    ax.tick_params(axis="both", labelsize=float(placeholder.get("tick_fontsize", 5.2)))
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(placeholder.get("spine_linewidth", 1.0)))
    if bool(placeholder.get("show_legend", True)):
        ax.legend(
            frameon=False,
            fontsize=float(placeholder.get("legend_fontsize", 4.6)),
            loc=str(placeholder.get("legend_loc", "lower right")),
        )


def plot_dual_axis_material_strain_compare_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    settings = list(placeholder.get("settings", []))
    if not settings:
        ax.text(0.5, 0.5, "No dual-axis settings", ha="center", va="center", transform=ax.transAxes)
        return

    def _normalize_signed_arclength(values: np.ndarray, setting: dict[str, object]) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if not bool(placeholder.get("normalize_x", False)):
            return values
        neg_scale = setting.get("bottom_normal_half_width_neg", setting.get("bottom_normal_half_width", 1.0))
        pos_scale = setting.get("bottom_normal_half_width_pos", setting.get("bottom_normal_half_width", 1.0))
        neg_scale = float(neg_scale) if neg_scale not in (None, 0) else 1.0
        pos_scale = float(pos_scale) if pos_scale not in (None, 0) else 1.0
        out = values.copy()
        neg_mask = out < 0
        pos_mask = out > 0
        out[neg_mask] = out[neg_mask] / neg_scale
        out[pos_mask] = out[pos_mask] / pos_scale
        return out

    solved_entries: list[tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for setting in settings:
        solved = _solve_dual_axis_material_strain_solution(dict(setting))
        s = np.asarray(solved["s"], dtype=float)
        order = np.argsort(s)
        s_sorted = s[order]
        solved_entries.append(
            (
                setting,
                _normalize_signed_arclength(s_sorted, setting),
                np.asarray(solved["eps_total"], dtype=float)[order],
                np.asarray(solved["chi_bottom"], dtype=float)[order],
                np.asarray(solved["chi_top"], dtype=float)[order],
            )
        )

    ax.set_facecolor(str(placeholder.get("facecolor", "white")))
    reference_x = solved_entries[0][1]
    reference_y = solved_entries[0][2]
    if bool(placeholder.get("show_shear_windows", False)):
        _shade_sign_regions(ax, reference_x, reference_y)
        _shade_weight(ax, reference_x, solved_entries[0][3], "#d8b365", "bottom shear")
        _shade_weight(ax, reference_x, solved_entries[0][4], "#bdbdbd", "top shear")
    for setting, ss, eps_total, _chi_bottom, _chi_top in solved_entries:
        ax.plot(
            ss,
            eps_total,
            lw=float(setting.get("linewidth", placeholder.get("line_width", 2.1))),
            ls=str(setting.get("linestyle", "-")),
            color=str(setting.get("color", "#1f77b4")),
            label=str(setting.get("label", str(setting.get("axis", "axis")).capitalize())),
            zorder=3,
        )
    ax.axhline(0.0, color=str(placeholder.get("zero_line_color", "0.7")), lw=float(placeholder.get("zero_line_linewidth", 1.0)))
    ax.axvline(0.0, color=str(placeholder.get("zero_line_color", "0.7")), lw=float(placeholder.get("zero_line_linewidth", 1.0)))

    x_limits = placeholder.get("x_limits")
    if x_limits is not None:
        ax.set_xlim(float(x_limits[0]), float(x_limits[1]))
    else:
        ax.set_xlim(float(np.nanmin(reference_x)), float(np.nanmax(reference_x)))
    y_limits = placeholder.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))
    y_ticks = placeholder.get("y_ticks")
    if y_ticks is not None:
        ax.set_yticks([float(value) for value in y_ticks])
    y_tick_labels = placeholder.get("y_tick_labels")
    if y_tick_labels is not None:
        ax.set_yticklabels([str(value) for value in y_tick_labels])

    ax.set_title("" if not bool(placeholder.get("show_title", False)) else str(placeholder.get("title", "")))
    ax.set_xlabel(
        str(placeholder.get("xlabel", "signed arclength from bottom contact center (um)")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.2)),
        labelpad=float(placeholder.get("x_labelpad", 0.4)),
    )
    ax.set_ylabel(
        str(placeholder.get("ylabel", "strain; positive = dilation")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.2)),
        labelpad=float(placeholder.get("y_labelpad", 0.8)),
    )
    ax.tick_params(axis="both", labelsize=float(placeholder.get("tick_fontsize", 5.2)))
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(placeholder.get("spine_linewidth", 1.0)))
    if bool(placeholder.get("show_legend", True)):
        ax.legend(
            frameon=False,
            fontsize=float(placeholder.get("legend_fontsize", 4.8)),
            loc=str(placeholder.get("legend_loc", "upper right")),
        )
    _apply_compact_numeric_ticks(ax, x=True, y=True)
    if y_ticks is None:
        _demote_half_ticks_to_minor(ax, x=False, y=True)
    _apply_compact_numeric_ticks(ax, x=True, y=True)


def plot_dual_axis_material_strain_series_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    settings = list(placeholder.get("settings", []))
    if not settings:
        ax.text(0.5, 0.5, "No dual-axis strain settings", ha="center", va="center", transform=ax.transAxes)
        return

    solved_entries: list[tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for setting in settings:
        solved = _solve_dual_axis_material_strain_solution(dict(setting))
        s = np.asarray(solved["s"], dtype=float)
        order = np.argsort(s)
        solved_entries.append(
            (
                setting,
                s[order],
                np.asarray(solved["eps_total"], dtype=float)[order],
                np.asarray(solved["chi_bottom"], dtype=float)[order],
                np.asarray(solved["chi_top"], dtype=float)[order],
            )
        )

    ax.set_facecolor(str(placeholder.get("facecolor", "white")))
    if bool(placeholder.get("show_sign_regions", False)):
        reference_x = solved_entries[0][1]
        reference_y = solved_entries[0][2]
        _shade_sign_regions(ax, reference_x, reference_y)
    if bool(placeholder.get("show_shear_windows", True)):
        reference_x = solved_entries[0][1]
        if bool(placeholder.get("show_bottom_shear_window", True)):
            _shade_weight(ax, reference_x, solved_entries[0][3], "#d8b365", "bottom shear")
        if bool(placeholder.get("show_top_shear_window", True)):
            _shade_weight(ax, reference_x, solved_entries[0][4], "#bdbdbd", "top shear")

    x_min = float("inf")
    x_max = float("-inf")
    y_min = float("inf")
    y_max = float("-inf")
    for setting, ss, eps_total, _chi_bottom, _chi_top in solved_entries:
        ax.plot(
            ss,
            eps_total,
            lw=float(setting.get("linewidth", placeholder.get("line_width", 1.9))),
            ls=str(setting.get("linestyle", "-")),
            color=str(setting.get("color", "#1f77b4")),
            label=str(setting.get("label", "strain")),
            zorder=3,
        )
        x_min = min(x_min, float(np.nanmin(ss)))
        x_max = max(x_max, float(np.nanmax(ss)))
        y_min = min(y_min, float(np.nanmin(eps_total)))
        y_max = max(y_max, float(np.nanmax(eps_total)))

    if bool(placeholder.get("show_zero_line", True)):
        ax.axhline(
            0.0,
            color=str(placeholder.get("zero_line_color", "0.75")),
            linewidth=float(placeholder.get("zero_line_linewidth", 1.0)),
            zorder=1,
        )
        ax.axvline(
            0.0,
            color=str(placeholder.get("zero_line_color", "0.75")),
            linewidth=float(placeholder.get("zero_line_linewidth", 1.0)),
            zorder=1,
        )

    x_limits = placeholder.get("x_limits")
    if x_limits is not None:
        ax.set_xlim(float(x_limits[0]), float(x_limits[1]))
    else:
        ax.set_xlim(x_min, x_max)
    y_limits = placeholder.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))
    else:
        ax.set_ylim(min(-0.04, y_min), max(0.18, y_max))

    ax.set_title("" if not bool(placeholder.get("show_title", False)) else str(placeholder.get("title", "")))
    ax.set_xlabel(
        str(placeholder.get("xlabel", "signed arclength from bottom contact center (um)")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.2)),
        labelpad=float(placeholder.get("x_labelpad", 0.4)),
    )
    ax.set_ylabel(
        str(placeholder.get("ylabel", "strain; positive = dilation")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.2)),
        labelpad=float(placeholder.get("y_labelpad", 0.8)),
    )
    ax.tick_params(axis="both", labelsize=float(placeholder.get("tick_fontsize", 5.2)))
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(placeholder.get("spine_linewidth", 1.0)))
    if bool(placeholder.get("show_legend", True)):
        ax.legend(
            frameon=False,
            fontsize=float(placeholder.get("legend_fontsize", 4.6)),
            loc=str(placeholder.get("legend_loc", "upper right")),
        )
    _apply_compact_numeric_ticks(ax, x=True, y=True)


def plot_hypo_material_strain_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    settings = list(placeholder.get("settings", []))
    if not settings:
        ax.text(0.5, 0.5, "No strain settings", ha="center", va="center", transform=ax.transAxes)
        return

    ax.set_facecolor(str(placeholder.get("facecolor", "white")))
    y_curves: list[np.ndarray] = []
    x_curves: list[np.ndarray] = []
    for index, setting in enumerate(settings, start=1):
        s_sorted, eps_total_sorted = _solve_hypo_material_strain_profile(dict(setting))
        x_curves.append(s_sorted)
        y_curves.append(eps_total_sorted)
        ax.plot(
            s_sorted,
            eps_total_sorted,
            color=str(setting.get("color", f"C{(index - 1) % 10}")),
            linestyle=str(setting.get("linestyle", "-")),
            linewidth=float(setting.get("linewidth", placeholder.get("line_width", 1.8))),
            alpha=float(setting.get("alpha", 1.0)),
            label=str(setting.get("label", f"strain {index}")),
        )

    if bool(placeholder.get("show_zero_line", True)):
        ax.axhline(
            0.0,
            color=str(placeholder.get("zero_line_color", "0.75")),
            linewidth=float(placeholder.get("zero_line_linewidth", 0.8)),
            zorder=0,
        )

    x_limits = placeholder.get("x_limits")
    if x_limits is not None:
        ax.set_xlim(float(x_limits[0]), float(x_limits[1]))
    else:
        x_min = min(float(np.nanmin(values)) for values in x_curves)
        x_max = max(float(np.nanmax(values)) for values in x_curves)
        ax.set_xlim(x_min, x_max)

    y_limits = placeholder.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))
    else:
        y_min_floor = float(placeholder.get("ymin_floor", -0.04))
        y_max_target = placeholder.get("ymax")
        y_min = min(y_min_floor, *(float(np.nanmin(values)) * 1.08 for values in y_curves))
        if y_max_target is None:
            y_max = max(float(np.nanmax(values)) * 1.08 for values in y_curves)
        else:
            y_max = float(y_max_target)
        ax.set_ylim(y_min, y_max)

    if bool(placeholder.get("show_title", False)):
        ax.set_title(str(placeholder.get("title", "")), fontsize=float(placeholder.get("title_fontsize", 7.0)))
    else:
        ax.set_title("")
    ax.set_xlabel(
        str(placeholder.get("xlabel", "signed arclength (um)")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.7)),
        labelpad=float(placeholder.get("x_labelpad", 0.6)),
    )
    ax.set_ylabel(
        str(placeholder.get("ylabel", "strain")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.7)),
        labelpad=float(placeholder.get("y_labelpad", -0.8)),
    )
    ax.tick_params(axis="both", labelsize=float(placeholder.get("tick_fontsize", 6.0)))

    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(placeholder.get("spine_linewidth", 1.0)))

    if bool(placeholder.get("show_legend", True)):
        ax.legend(
            frameon=False,
            fontsize=float(placeholder.get("legend_fontsize", 5.4)),
            loc=str(placeholder.get("legend_loc", "upper right")),
        )


def plot_hypo_axis_strain_comparison_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    plot_dual_axis_material_strain_compare_panel(ax, placeholder)


def _find_axis_profile_pickles(directory: Path) -> list[Path]:
    return sorted(directory.glob("Condition */*/F1.pkl"))


def _axis_profile_calculate_derivative(row: pd.Series) -> np.ndarray:
    intensities = np.asarray(row["Intensities"], dtype=float)
    areas = np.asarray(row["Areas"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        derivative = np.diff(intensities) / np.diff(areas)
        peak = np.nanmax(derivative)
        if np.isfinite(peak) and peak != 0:
            derivative = derivative / peak
    return np.nan_to_num(derivative, nan=0.0, posinf=0.0, neginf=0.0)


def _axis_profile_replace_nan_array(arr: np.ndarray, *, smooth: bool = True, window_size: int = 1) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if smooth and window_size and window_size > 1:
        arr = (
            pd.Series(arr)
            .rolling(window=window_size, center=False)
            .mean()
            .shift(-(window_size - 1))
            .fillna(0)
            .to_numpy()
        )
    peak = np.nanmax(arr) if arr.size else np.nan
    if np.isfinite(peak) and peak != 0:
        arr = arr / peak
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _axis_profile_compute_expectation_radius(
    df: pd.DataFrame,
    *,
    column: str = "der",
    smooth_window: int = 5,
    min_total_intensity: float = 0,
    min_index: int = 0,
    max_index: int = 40,
) -> np.ndarray:
    intensities = np.stack(df[column].values)
    if smooth_window is not None and smooth_window > 1:
        intensities = np.vstack(
            [
                pd.Series(row).rolling(window=smooth_window, center=True, min_periods=1).mean().to_numpy()
                for row in intensities
            ]
        )
    if max_index is not None:
        intensities = intensities[:, min_index:max_index]
    indices = np.arange(min_index, min_index + intensities.shape[1])
    total_intensity = intensities.sum(axis=1)
    weighted_sum = (intensities * indices).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        expectation = np.where(
            total_intensity >= min_total_intensity,
            weighted_sum / total_intensity,
            np.nan,
        )
    return expectation


def _axis_profile_process_pickles(
    f1_path: Path,
    *,
    cutoff: float = 50,
    max_cluster_size: float = 100,
    derivative_smooth_window: int = 1,
) -> pd.DataFrame:
    df = pd.read_pickle(f1_path).rename(
        columns={
            "Least_Squares_Center_Intensity": "Intensities",
            "Least_Squares_Center_Area": "Areas",
        }
    )
    df = df[(df["Least_Squares_Radius"] <= cutoff) & (df["ClusterSize"] <= max_cluster_size)].copy()
    if "inside_mask" in df:
        df = df[df["inside_mask"]].copy()
    df["der"] = df.apply(_axis_profile_calculate_derivative, axis=1)
    df["der"] = df["der"].apply(
        lambda x: _axis_profile_replace_nan_array(x, smooth=True, window_size=derivative_smooth_window)
    )
    return df


def _axis_profile_load_dataset(
    dataset_root: Path,
    *,
    cutoff: float = 50,
    max_cluster_size: float = 100,
    expectation_smooth_window: int = 5,
    derivative_smooth_window: int = 1,
    exclude_subconditions: list[str] | tuple[str, ...] | set[str] | None = None,
    include_subconditions: list[str] | tuple[str, ...] | set[str] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    exclude = set(exclude_subconditions or [])
    include = None if include_subconditions is None else set(include_subconditions)

    for f1_path in _find_axis_profile_pickles(dataset_root):
        condition = f1_path.parent.parent.name
        sub_condition = f1_path.parent.name
        if include is not None and sub_condition not in include:
            continue
        if sub_condition in exclude:
            continue

        df = _axis_profile_process_pickles(
            f1_path,
            cutoff=cutoff,
            max_cluster_size=max_cluster_size,
            derivative_smooth_window=derivative_smooth_window,
        )
        if df.empty:
            continue

        expectation_radius = _axis_profile_compute_expectation_radius(
            df,
            smooth_window=expectation_smooth_window,
            min_total_intensity=0,
            min_index=0,
            max_index=40,
        )
        with (f1_path.parent / "ellipse.pkl").open("rb") as handle:
            ellipse = pickle.load(handle)
        # cv2.fitEllipse stores full axis lengths; convert to semi-axes for geometry.
        (_, _), (axis_a_px, axis_b_px), angle = ellipse
        semi_axis_a_px = float(axis_a_px) / 2.0
        semi_axis_b_px = float(axis_b_px) / 2.0

        rows.append(
            {
                "condition_name": f"{condition}_{sub_condition}",
                "condition": condition,
                "sub_condition": sub_condition,
                "n_datapoints": len(df),
                "a": df["a_closeness"].to_numpy(),
                "b": df["b_closeness"].to_numpy(),
                "a_norm_pos": df["a_norm_pos"].to_numpy(),
                "b_norm_pos": df["b_norm_pos"].to_numpy(),
                "semi_axis_a_px": float(semi_axis_a_px),
                "semi_axis_b_px": float(semi_axis_b_px),
                "axis_a_px": float(axis_a_px),
                "axis_b_px": float(axis_b_px),
                "ellipse_angle": angle,
                "expectation_radius": expectation_radius,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["mean_expectation_radius"] = out["expectation_radius"].apply(lambda x: float(np.nanmean(x)))
    return out


def _axis_profile_axis_arrays(
    row: pd.Series,
    *,
    axis_key: str,
    axis_section: tuple[float, float],
    strip_half_width_um: float | None,
    strip_half_width_norm: float | None,
    pixel_size_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    if axis_key == "a":
        along = np.abs(np.asarray(row["a_norm_pos"], dtype=float))
        perp_norm = np.abs(np.asarray(row["b_norm_pos"], dtype=float))
        perp_um = perp_norm * float(row["semi_axis_b_px"]) * pixel_size_um
    elif axis_key == "b":
        along = np.abs(np.asarray(row["b_norm_pos"], dtype=float))
        perp_norm = np.abs(np.asarray(row["a_norm_pos"], dtype=float))
        perp_um = perp_norm * float(row["semi_axis_a_px"]) * pixel_size_um
    else:
        raise ValueError("axis_key must be 'a' or 'b'")

    y = np.asarray(row["expectation_radius"], dtype=float)
    n = min(along.size, perp_norm.size, perp_um.size, y.size)
    along, perp_norm, perp_um, y = along[:n], perp_norm[:n], perp_um[:n], y[:n]

    keep = np.isfinite(along) & np.isfinite(perp_norm) & np.isfinite(perp_um) & np.isfinite(y)
    keep &= (along >= axis_section[0]) & (along <= axis_section[1])
    if strip_half_width_norm is not None:
        keep &= perp_norm <= strip_half_width_norm
    if strip_half_width_um is not None:
        keep &= perp_um <= strip_half_width_um
    return along[keep], y[keep]


def _axis_profile_compute_bin_edges(
    df: pd.DataFrame,
    *,
    axis_key: str,
    n_bins: int,
    axis_section: tuple[float, float],
    strip_half_width_um: float | None,
    strip_half_width_norm: float | None,
    pixel_size_um: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    values: list[np.ndarray] = []
    for _, row in df.iterrows():
        x, _ = _axis_profile_axis_arrays(
            row,
            axis_key=axis_key,
            axis_section=axis_section,
            strip_half_width_um=strip_half_width_um,
            strip_half_width_norm=strip_half_width_norm,
            pixel_size_um=pixel_size_um,
        )
        if x.size:
            values.append(x)
    if not values:
        return None, None
    merged = np.concatenate(values)
    edges = np.linspace(float(np.min(merged)), float(np.max(merged)), int(n_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def _axis_profile_binned_profiles_by_condition(
    df: pd.DataFrame,
    *,
    axis_key: str,
    edges: np.ndarray,
    agg: str,
    axis_section: tuple[float, float],
    strip_half_width_um: float | None,
    strip_half_width_norm: float | None,
    pixel_size_um: float,
) -> dict[str, list[np.ndarray]]:
    profiles = {str(cond): [] for cond in df["condition"].unique()}
    n_bins = len(edges) - 1
    for _, row in df.iterrows():
        condition = str(row["condition"])
        x_vals, y_vals = _axis_profile_axis_arrays(
            row,
            axis_key=axis_key,
            axis_section=axis_section,
            strip_half_width_um=strip_half_width_um,
            strip_half_width_norm=strip_half_width_norm,
            pixel_size_um=pixel_size_um,
        )
        vals = np.full(n_bins, np.nan)
        if x_vals.size:
            for i in range(n_bins):
                if i == n_bins - 1:
                    mask = (x_vals >= edges[i]) & (x_vals <= edges[i + 1])
                else:
                    mask = (x_vals >= edges[i]) & (x_vals < edges[i + 1])
                if np.any(mask):
                    y_sub = y_vals[mask]
                    if agg == "mean":
                        vals[i] = np.nanmean(y_sub)
                    elif agg == "median":
                        vals[i] = np.nanmedian(y_sub)
                    else:
                        raise ValueError("agg must be 'mean' or 'median'")
        profiles[condition].append(vals)
    return profiles


def _axis_profile_mean_se(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=float)
    mean = np.nanmean(matrix, axis=0)
    n = np.sum(np.isfinite(matrix), axis=0).astype(float)
    std = np.nanstd(matrix, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = std / np.sqrt(n)
    valid = np.isfinite(mean) & (n >= 2)
    return mean, se, valid


def plot_axis_profile_placeholder_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    dataset_root = Path(str(placeholder.get("dataset_root", FIG3_DIR / "Isotonic shocks - Nup62")))
    axis_key = str(placeholder.get("axis_key", "b"))
    n_bins = int(placeholder.get("n_bins", 12))
    axis_section = tuple(float(v) for v in placeholder.get("axis_section", (0.0, 1.0)))
    mirror_about_zero = bool(placeholder.get("mirror_about_zero", False))
    plot_diameter = bool(placeholder.get("plot_diameter", True))
    strip_half_width_um = placeholder.get("strip_half_width_um")
    strip_half_width_norm = placeholder.get("strip_half_width_norm")
    pixel_size_um = float(placeholder.get("pixel_size_um", 0.108))
    agg = str(placeholder.get("agg", "mean")).lower()

    df = _axis_profile_load_dataset(
        dataset_root,
        cutoff=float(placeholder.get("cutoff", 50)),
        max_cluster_size=float(placeholder.get("max_cluster_size", 100)),
        expectation_smooth_window=int(placeholder.get("expectation_smooth_window", 5)),
        derivative_smooth_window=int(placeholder.get("derivative_smooth_window", 1)),
        exclude_subconditions=placeholder.get("exclude_subconditions"),
        include_subconditions=placeholder.get("include_subconditions"),
    )
    if df.empty:
        ax.text(0.5, 0.5, "No axis profile data", ha="center", va="center", transform=ax.transAxes)
        return

    edges, centers = _axis_profile_compute_bin_edges(
        df,
        axis_key=axis_key,
        n_bins=n_bins,
        axis_section=axis_section,
        strip_half_width_um=None if strip_half_width_um is None else float(strip_half_width_um),
        strip_half_width_norm=None if strip_half_width_norm is None else float(strip_half_width_norm),
        pixel_size_um=pixel_size_um,
    )
    if edges is None or centers is None:
        ax.text(0.5, 0.5, "No axis profile bins", ha="center", va="center", transform=ax.transAxes)
        return

    condition_order = list(placeholder.get("condition_order", sorted(df["condition"].unique())))
    condition_titles = dict(placeholder.get("condition_titles", {}))
    light_palette = dict(placeholder.get("light_palette", {}))
    dark_palette = dict(placeholder.get("dark_palette", {}))
    profiles = _axis_profile_binned_profiles_by_condition(
        df,
        axis_key=axis_key,
        edges=edges,
        agg=agg,
        axis_section=axis_section,
        strip_half_width_um=None if strip_half_width_um is None else float(strip_half_width_um),
        strip_half_width_norm=None if strip_half_width_norm is None else float(strip_half_width_norm),
        pixel_size_um=pixel_size_um,
    )

    ax.set_facecolor(str(placeholder.get("facecolor", "white")))
    legend_handles: list[tuple[Line2D, str]] = []
    for condition in condition_order:
        if condition not in profiles or not profiles[condition]:
            continue
        matrix = np.vstack(profiles[condition])
        if agg == "mean":
            mean_profile, se_profile, valid = _axis_profile_mean_se(matrix)
        else:
            mean_profile = np.nanmedian(matrix, axis=0)
            se_profile = np.full_like(mean_profile, np.nan, dtype=float)
            valid = np.isfinite(mean_profile)
        x_fit = centers[valid]
        y_fit = mean_profile[valid]
        se_fit = se_profile[valid]
        if x_fit.size < 2:
            continue

        order = np.argsort(x_fit)
        x_fit = x_fit[order]
        y_fit = y_fit[order]
        se_fit = se_fit[order]
        if plot_diameter:
            y_fit = 2.0 * y_fit
            se_fit = 2.0 * se_fit

        if mirror_about_zero:
            plot_x = np.concatenate([-x_fit[::-1], x_fit])
            plot_y = np.concatenate([y_fit[::-1], y_fit])
            plot_se = np.concatenate([se_fit[::-1], se_fit])
        else:
            plot_x = x_fit
            plot_y = y_fit
            plot_se = se_fit

        c_data = str(light_palette.get(condition, "black"))
        c_line = str(dark_palette.get(condition, c_data))
        ax.scatter(plot_x, plot_y, s=float(placeholder.get("point_size", 16.0)), alpha=0.9, color=c_data, zorder=3)
        if agg == "mean":
            ax.fill_between(
                plot_x,
                plot_y - plot_se,
                plot_y + plot_se,
                color=c_data,
                alpha=float(placeholder.get("band_alpha", 0.25)),
                linewidth=0,
                zorder=2,
            )
        if bool(placeholder.get("show_profile_line", True)):
            ax.plot(
                plot_x,
                plot_y,
                color=c_line,
                linewidth=float(placeholder.get("line_width", 1.8)),
                zorder=4,
            )
        slope, intercept, r_value, p_value, _ = linregress(x_fit, y_fit)
        legend_handle = Line2D(
            [0],
            [0],
            color=c_line,
            linewidth=float(placeholder.get("line_width", 1.8)),
            marker=str(placeholder.get("legend_marker", "o")),
            markersize=max(3.0, float(placeholder.get("legend_marker_size", 4.5))),
            markerfacecolor=c_data,
            markeredgewidth=0.0,
        )
        if bool(placeholder.get("show_stats_in_legend", False)):
            legend_label = f"{condition_titles.get(condition, condition)} slope={slope:.2f}, p={p_value:.1e}"
        else:
            legend_label = str(condition_titles.get(condition, condition))
        legend_handles.append((legend_handle, legend_label))

    if mirror_about_zero:
        ax.set_xlim(-float(axis_section[1]), float(axis_section[1]))
    else:
        ax.set_xlim(axis_section)
    y_limits = placeholder.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))
    if bool(placeholder.get("show_title", False)):
        ax.set_title(str(placeholder.get("title", "")), fontsize=float(placeholder.get("title_fontsize", 7.0)))
    else:
        ax.set_title("")
    ax.set_xlabel(
        str(placeholder.get("xlabel", r"y_local/b" if axis_key == "b" else r"x_local/a")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.7)),
        labelpad=float(placeholder.get("x_labelpad", 0.6)),
    )
    ax.set_ylabel(
        str(placeholder.get("ylabel", "Mean NPC diameter (nm)" if plot_diameter else "Mean NPC radius (nm)")).replace("radius", "diameter") if plot_diameter else str(placeholder.get("ylabel", "Mean NPC radius (nm)")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.7)),
        labelpad=float(placeholder.get("y_labelpad", 1.2)),
    )
    ax.tick_params(axis="both", labelsize=float(placeholder.get("tick_fontsize", 5.6)))
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(placeholder.get("spine_linewidth", 1.0)))
    if bool(placeholder.get("show_legend", True)) and legend_handles:
        handles, labels = zip(*legend_handles)
        ax.legend(
            handles,
            labels,
            loc=str(placeholder.get("legend_loc", "lower left")),
            fontsize=float(placeholder.get("legend_fontsize", 4.9)),
            frameon=False,
        )
    _apply_compact_numeric_ticks(ax, x=True, y=True)
    _demote_half_ticks_to_minor(ax, x=False, y=True)


def _axis_profile_condition_profile(
    df: pd.DataFrame,
    *,
    condition: str,
    axis_key: str,
    n_bins: int,
    agg: str,
    axis_section: tuple[float, float],
    strip_half_width_um: float | None,
    strip_half_width_norm: float | None,
    pixel_size_um: float,
    plot_diameter: bool,
) -> dict[str, np.ndarray] | None:
    edges, centers = _axis_profile_compute_bin_edges(
        df,
        axis_key=axis_key,
        n_bins=n_bins,
        axis_section=axis_section,
        strip_half_width_um=strip_half_width_um,
        strip_half_width_norm=strip_half_width_norm,
        pixel_size_um=pixel_size_um,
    )
    if edges is None or centers is None:
        return None
    subset = df.loc[df["condition"] == condition].copy()
    if subset.empty:
        return None
    profiles = _axis_profile_binned_profiles_by_condition(
        subset,
        axis_key=axis_key,
        edges=edges,
        agg=agg,
        axis_section=axis_section,
        strip_half_width_um=strip_half_width_um,
        strip_half_width_norm=strip_half_width_norm,
        pixel_size_um=pixel_size_um,
    )
    rows = profiles.get(condition, [])
    if not rows:
        return None
    matrix = np.vstack(rows)
    if agg == "mean":
        mean_profile, se_profile, valid = _axis_profile_mean_se(matrix)
    else:
        mean_profile = np.nanmedian(matrix, axis=0)
        se_profile = np.full_like(mean_profile, np.nan, dtype=float)
        valid = np.isfinite(mean_profile)
    x_values = centers[valid]
    y_values = mean_profile[valid]
    se_values = se_profile[valid]
    order = np.argsort(x_values)
    x_values = x_values[order]
    y_values = y_values[order]
    se_values = se_values[order]
    if plot_diameter:
        y_values = 2.0 * y_values
        se_values = 2.0 * se_values
    return {
        "x": x_values,
        "y": y_values,
        "se": se_values,
    }


def plot_axis_profile_long_short_compare_panel(ax: plt.Axes, placeholder: dict[str, object]) -> None:
    dataset_root = Path(str(placeholder.get("dataset_root", FIG3_DIR / "Isotonic shocks - Nup62")))
    condition_name = str(placeholder.get("condition_name", "Condition 3"))
    n_bins = int(placeholder.get("n_bins", 12))
    axis_section = tuple(float(v) for v in placeholder.get("axis_section", (0.0, 1.0)))
    mirror_about_zero = bool(placeholder.get("mirror_about_zero", True))
    plot_diameter = bool(placeholder.get("plot_diameter", True))
    strip_half_width_um = placeholder.get("strip_half_width_um")
    strip_half_width_norm = placeholder.get("strip_half_width_norm")
    pixel_size_um = float(placeholder.get("pixel_size_um", 0.108))
    agg = str(placeholder.get("agg", "mean")).lower()

    df = _axis_profile_load_dataset(
        dataset_root,
        cutoff=float(placeholder.get("cutoff", 50)),
        max_cluster_size=float(placeholder.get("max_cluster_size", 100)),
        expectation_smooth_window=int(placeholder.get("expectation_smooth_window", 5)),
        derivative_smooth_window=int(placeholder.get("derivative_smooth_window", 1)),
        exclude_subconditions=placeholder.get("exclude_subconditions"),
        include_subconditions=placeholder.get("include_subconditions"),
    )
    if df.empty:
        ax.text(0.5, 0.5, "No axis profile data", ha="center", va="center", transform=ax.transAxes)
        return

    long_profile = _axis_profile_condition_profile(
        df,
        condition=condition_name,
        axis_key=str(placeholder.get("long_axis_key", "b")),
        n_bins=n_bins,
        agg=agg,
        axis_section=axis_section,
        strip_half_width_um=None if strip_half_width_um is None else float(strip_half_width_um),
        strip_half_width_norm=None if strip_half_width_norm is None else float(strip_half_width_norm),
        pixel_size_um=pixel_size_um,
        plot_diameter=plot_diameter,
    )
    short_profile = _axis_profile_condition_profile(
        df,
        condition=condition_name,
        axis_key=str(placeholder.get("short_axis_key", "a")),
        n_bins=n_bins,
        agg=agg,
        axis_section=axis_section,
        strip_half_width_um=None if strip_half_width_um is None else float(strip_half_width_um),
        strip_half_width_norm=None if strip_half_width_norm is None else float(strip_half_width_norm),
        pixel_size_um=pixel_size_um,
        plot_diameter=plot_diameter,
    )
    if long_profile is None or short_profile is None:
        ax.text(0.5, 0.5, "No hypo long/short profiles", ha="center", va="center", transform=ax.transAxes)
        return

    ax.set_facecolor(str(placeholder.get("facecolor", "white")))
    specs = (
        (
            long_profile,
            str(placeholder.get("long_label", "Long axis")),
            str(placeholder.get("long_light_color", "#d14b4b")),
            str(placeholder.get("long_dark_color", "#922b21")),
            str(placeholder.get("long_marker", "o")),
        ),
        (
            short_profile,
            str(placeholder.get("short_label", "Short axis")),
            str(placeholder.get("short_light_color", "#2d79b5")),
            str(placeholder.get("short_dark_color", "#1b4f72")),
            str(placeholder.get("short_marker", "o")),
        ),
    )
    legend_handles: list[Line2D] = []
    legend_labels: list[str] = []
    for profile, label, point_color, line_color, marker_style in specs:
        plot_x = profile["x"]
        plot_y = profile["y"]
        plot_se = profile["se"]
        if mirror_about_zero:
            plot_x = np.concatenate([-plot_x[::-1], plot_x])
            plot_y = np.concatenate([plot_y[::-1], plot_y])
            plot_se = np.concatenate([plot_se[::-1], plot_se])
        ax.scatter(
            plot_x,
            plot_y,
            s=float(placeholder.get("point_size", 16.0)),
            color=point_color,
            alpha=0.9,
            marker=marker_style,
            zorder=3,
        )
        if agg == "mean":
            ax.fill_between(
                plot_x,
                plot_y - plot_se,
                plot_y + plot_se,
                color=point_color,
                alpha=float(placeholder.get("band_alpha", 0.18)),
                linewidth=0.0,
                zorder=2,
            )
        if bool(placeholder.get("show_profile_line", True)):
            ax.plot(
                plot_x,
                plot_y,
                color=line_color,
                linewidth=float(placeholder.get("line_width", 1.8)),
                zorder=4,
            )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=line_color,
                linewidth=float(placeholder.get("line_width", 1.8)) if bool(placeholder.get("show_profile_line", True)) else 0.0,
                marker=marker_style,
                markersize=max(3.0, float(placeholder.get("legend_marker_size", 4.5))),
                markerfacecolor=point_color,
                markeredgewidth=0.0,
            )
        )
        legend_labels.append(label)

    if mirror_about_zero:
        ax.set_xlim(-float(axis_section[1]), float(axis_section[1]))
    else:
        ax.set_xlim(axis_section)
    y_limits = placeholder.get("y_limits")
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]))
    ax.set_title(str(placeholder.get("title", "")) if bool(placeholder.get("show_title", False)) else "")
    ax.set_xlabel(
        str(placeholder.get("xlabel", "Normalized axis position")),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.7)),
        labelpad=float(placeholder.get("x_labelpad", 0.6)),
    )
    default_ylabel = "Mean NPC diameter (nm)" if plot_diameter else "Mean NPC radius (nm)"
    ax.set_ylabel(
        str(placeholder.get("ylabel", default_ylabel)),
        fontsize=float(placeholder.get("axis_label_fontsize", 6.7)),
        labelpad=float(placeholder.get("y_labelpad", 1.4)),
    )
    ax.tick_params(axis="both", labelsize=float(placeholder.get("tick_fontsize", 5.6)))
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_linewidth(float(placeholder.get("spine_linewidth", 1.0)))
    if bool(placeholder.get("show_legend", True)):
        ax.legend(
            legend_handles,
            legend_labels,
            loc=str(placeholder.get("legend_loc", "upper right")),
            fontsize=float(placeholder.get("legend_fontsize", 4.9)),
            frameon=False,
        )
    _apply_compact_numeric_ticks(ax, x=True, y=True)


def _export_svg(fig: plt.Figure, path: Path, style: figpub.PublicationStyle) -> Path:
    figpub.restyle_figure(fig, style)
    return figpub.export_svg(fig, path, style=style)


def _save_direct_svg(fig: plt.Figure, path: Path, style: figpub.PublicationStyle) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figpub.restyle_figure(fig, style)
    fig.savefig(path, format="svg", transparent=True)
    return path


def _add_panel_labels(
    fig: plt.Figure,
    *,
    label_positions: dict[str, tuple[float, float]],
    panel_labels: dict[str, str] | None,
    style: figpub.PublicationStyle,
    figure_width_mm: float,
    figure_height_mm: float,
    dx_mm: float,
    dy_mm: float,
) -> None:
    if not panel_labels:
        return

    dx = float(dx_mm) / float(figure_width_mm)
    dy = float(dy_mm) / float(figure_height_mm)
    for panel_name, label in panel_labels.items():
        if panel_name not in label_positions:
            continue
        x_pos, y_pos = label_positions[panel_name]
        fig.text(
            x_pos - dx,
            y_pos + dy,
            label,
            fontsize=style.panel_label_size,
            fontfamily=style.font_family,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


def build_violin_assembly(
    *,
    root_dir: Path | None = None,
    output_dir: Path | None = None,
    publication_style: figpub.PublicationStyle | None = None,
    config: dict[str, object] | None = None,
    use_saved_fig3_tables: bool = True,
) -> dict[str, object]:
    root_dir = resolve_repo_root(root_dir)
    output_dir = Path(output_dir) if output_dir is not None else root_dir / "figure_03" / "outputs" / "publication_assembly"
    publication_style = publication_style or default_publication_style()
    config = config or default_violin_assembly_config(root_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = dict(config["experiments"])
    fig3_tables = load_selected_fig3_data(experiments, use_saved_fig3_tables=use_saved_fig3_tables)

    figure_settings = dict(config["figure_settings"])
    figure_width_mm = float(config["figure_width_mm"])
    figure_height_mm = float(config["figure_height_mm"])
    margins = dict(config["margins_mm"])
    gap_mm = float(config["gap_mm"])

    with plt.rc_context(publication_style.rc_params()):
        fig = plt.figure(figsize=(figpub.mm_to_inches(figure_width_mm), figpub.mm_to_inches(figure_height_mm)))
        grid = fig.add_gridspec(
            1,
            2,
            width_ratios=list(config["panel_ratios"]),
            left=float(margins["left"]) / figure_width_mm,
            right=1.0 - float(margins["right"]) / figure_width_mm,
            bottom=float(margins["bottom"]) / figure_height_mm,
            top=1.0 - float(margins["top"]) / figure_height_mm,
            wspace=gap_mm / max(figure_width_mm - float(margins["left"]) - float(margins["right"]), 1.0),
        )
        axes = {
            "violin_nup62": fig.add_subplot(grid[0, 0]),
            "violin_mab414": fig.add_subplot(grid[0, 1]),
        }
        for panel_name, experiment_key in (("violin_nup62", "nup62"), ("violin_mab414", "mab414")):
            plot_cached_violin_panel(
                axes[panel_name],
                fig3_tables[experiment_key]["summary_df"],
                fig3_tables[experiment_key]["pairwise_df"],
                dict(experiments[experiment_key]),
                figure_settings,
            )

        label_positions = {
            panel_name: (ax.get_position().x0, ax.get_position().y1)
            for panel_name, ax in axes.items()
        }
        _add_panel_labels(
            fig,
            label_positions=label_positions,
            panel_labels=dict(config["panel_labels"]) if bool(config.get("show_panel_labels", True)) else None,
            style=publication_style,
            figure_width_mm=figure_width_mm,
            figure_height_mm=figure_height_mm,
            dx_mm=float(config["panel_label_dx_mm"]),
            dy_mm=float(config["panel_label_dy_mm"]),
        )
        final_svg = _save_direct_svg(fig, output_dir / str(config["final_svg_name"]), publication_style)
        plt.close(fig)

    return {
        "final_svg": final_svg,
        "fig3_tables": fig3_tables,
    }


def build_multi_panel_assembly(
    *,
    root_dir: Path | None = None,
    output_dir: Path | None = None,
    publication_style: figpub.PublicationStyle | None = None,
    config: dict[str, object] | None = None,
    use_saved_fig3_tables: bool = True,
) -> dict[str, object]:
    root_dir = resolve_repo_root(root_dir)
    output_dir = Path(output_dir) if output_dir is not None else root_dir / "figure_03" / "outputs" / "publication_assembly"
    publication_style = publication_style or default_publication_style()
    config = config or default_multi_panel_assembly_config(root_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = dict(config["experiments"])
    fig3_tables = load_selected_fig3_data(experiments, use_saved_fig3_tables=use_saved_fig3_tables)
    fig2_bundle = load_fig2_single_gaussian_bundle(root_dir)

    margins = dict(config["margins_mm"])
    row_gap_mm = float(config["row_gap_mm"])
    column_gap_mm = float(config.get("column_gap_mm", row_gap_mm))
    row1_column_gap_mm = float(config.get("row1_column_gap_mm", column_gap_mm))
    top_column_gap_mm = float(config.get("top_column_gap_mm", column_gap_mm))
    bottom_column_gap_mm = float(config.get("bottom_column_gap_mm", column_gap_mm))
    row4_column_gap_mm = float(config.get("row4_column_gap_mm", bottom_column_gap_mm))
    heatmap_gap_mm = float(config.get("heatmap_gap_mm", column_gap_mm))

    figure_width_mm = float(config["figure_width_mm"])
    figure_height_mm = float(config["figure_height_mm"])
    inner_width_mm = figure_width_mm - float(margins["left"]) - float(margins["right"])
    label_positions: dict[str, tuple[float, float]] = {}
    sencyt_stats = None

    with plt.rc_context(publication_style.rc_params()):
        fig = plt.figure(figsize=(figpub.mm_to_inches(figure_width_mm), figpub.mm_to_inches(figure_height_mm)))
        row_height_ratios = config.get("row_height_ratios")
        if row_height_ratios:
            row_height_ratios = [float(value) for value in row_height_ratios]
            total_gap_mm = row_gap_mm * max(len(row_height_ratios) - 1, 0)
            inner_height_mm = figure_height_mm - float(margins["top"]) - float(margins["bottom"]) - total_gap_mm
            row_heights_mm = [inner_height_mm * value / max(sum(row_height_ratios), 1.0) for value in row_height_ratios]
            outer_hspace = _gridspec_space_fraction(row_gap_mm, inner_height_mm + total_gap_mm, row_height_ratios)
            outer = fig.add_gridspec(
                len(row_height_ratios),
                1,
                height_ratios=row_heights_mm,
                left=float(margins["left"]) / figure_width_mm,
                right=1.0 - float(margins["right"]) / figure_width_mm,
                bottom=float(margins["bottom"]) / figure_height_mm,
                top=1.0 - float(margins["top"]) / figure_height_mm,
                hspace=outer_hspace,
            )
            row1_ratios = [float(value) for value in config.get("row1_ratios", [0.75, 1.0, 1.0])]
            row2_ratios = [float(value) for value in config["top_row_ratios"]]
            row3_ratios = [float(value) for value in config["bottom_row_ratios"]]
            row4_ratios = [float(value) for value in config.get("row4_ratios", [1.0, 1.0])]
            row1_wspace = _gridspec_space_fraction(row1_column_gap_mm, inner_width_mm, row1_ratios)
            row2_wspace = _gridspec_space_fraction(top_column_gap_mm, inner_width_mm, row2_ratios)
            row3_wspace = _gridspec_space_fraction(bottom_column_gap_mm, inner_width_mm, row3_ratios)
            row4_wspace = _gridspec_space_fraction(row4_column_gap_mm, inner_width_mm, row4_ratios)
            row1 = outer[0].subgridspec(1, len(row1_ratios), width_ratios=row1_ratios, wspace=row1_wspace)
            row2 = outer[1].subgridspec(1, len(row2_ratios), width_ratios=row2_ratios, wspace=row2_wspace)
            row3 = outer[2].subgridspec(1, len(row3_ratios), width_ratios=row3_ratios, wspace=row3_wspace)
            row4 = outer[3].subgridspec(1, len(row4_ratios), width_ratios=row4_ratios, wspace=row4_wspace)

            violin_row_config = dict(config.get("violin_row", {}))
            violin_figure_settings = dict(
                violin_row_config.get(
                    "figure_settings",
                    default_violin_assembly_config(root_dir)["figure_settings"],
                )
            )
            top_placeholder = dict(violin_row_config.get("placeholder", {"kind": "image", "title": ""}))
            top_placeholder_ax = fig.add_subplot(row1[0, 0])
            plot_placeholder_panel(top_placeholder_ax, top_placeholder, dict(config["placeholder_style"]))
            label_positions["row1_placeholder"] = (top_placeholder_ax.get_position().x0, top_placeholder_ax.get_position().y1)

            violin_nup62_ax = fig.add_subplot(row1[0, 1])
            plot_cached_violin_panel(
                violin_nup62_ax,
                fig3_tables["nup62"]["summary_df"],
                fig3_tables["nup62"]["pairwise_df"],
                dict(experiments["nup62"]),
                violin_figure_settings,
            )
            label_positions["violin_nup62"] = (violin_nup62_ax.get_position().x0, violin_nup62_ax.get_position().y1)

            violin_mab414_ax = fig.add_subplot(row1[0, 2])
            plot_cached_violin_panel(
                violin_mab414_ax,
                fig3_tables["mab414"]["summary_df"],
                fig3_tables["mab414"]["pairwise_df"],
                dict(experiments["mab414"]),
                violin_figure_settings,
            )
            label_positions["violin_mab414"] = (violin_mab414_ax.get_position().x0, violin_mab414_ax.get_position().y1)

            top_available_width_mm = max(inner_width_mm - top_column_gap_mm * (len(row2_ratios) - 1), 1.0)
            heatmap_cell_width_mm = top_available_width_mm * float(row2_ratios[0]) / max(sum(row2_ratios), 1.0)
            heatmap_wspace = _gridspec_space_fraction(heatmap_gap_mm, heatmap_cell_width_mm, [1.0, 1.0])
            heatmap_config = dict(config["heatmaps"])
            heat_profile_mode = str(heatmap_config.get("profile_display_mode", "inset")).lower()
            stacked_profile_modes = {"above", "top", "top-strip", "top_strip", "stacked-above", "below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}
            profile_below_modes = {"below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}
            if heat_profile_mode in stacked_profile_modes:
                profile_height_ratio = float(heatmap_config.get("profile_above_height_ratio", 0.34))
                profile_hspace = float(heatmap_config.get("profile_above_hspace", 0.02))
                profile_is_below = heat_profile_mode in profile_below_modes
                if bool(heatmap_config.get("show_shared_colorbar", False)):
                    heat_grid = row2[0, 0].subgridspec(
                        2,
                        3,
                        height_ratios=[1.0, profile_height_ratio] if profile_is_below else [profile_height_ratio, 1.0],
                        width_ratios=[1.0, 1.0, float(config.get("heatmap_colorbar_ratio", 0.055))],
                        hspace=profile_hspace,
                        wspace=heatmap_wspace,
                    )
                    heat_colorbar_ax = fig.add_subplot(heat_grid[0 if profile_is_below else 1, 2])
                    heatmap_config["_shared_colorbar_ax"] = heat_colorbar_ax
                else:
                    heat_grid = row2[0, 0].subgridspec(
                        2,
                        2,
                        height_ratios=[1.0, profile_height_ratio] if profile_is_below else [profile_height_ratio, 1.0],
                        hspace=profile_hspace,
                        wspace=heatmap_wspace,
                    )
                heat_row = 0 if profile_is_below else 1
                profile_row = 1 if profile_is_below else 0
                heat_ax_obs = fig.add_subplot(heat_grid[heat_row, 0])
                heat_ax_sim = fig.add_subplot(heat_grid[heat_row, 1], sharex=heat_ax_obs)
                heat_profile_obs_ax = fig.add_subplot(heat_grid[profile_row, 0], sharex=heat_ax_obs)
                heat_profile_sim_ax = fig.add_subplot(heat_grid[profile_row, 1], sharex=heat_ax_sim)
                heatmap_config["_profile_axes"] = [heat_profile_obs_ax, heat_profile_sim_ax]
            else:
                if bool(heatmap_config.get("show_shared_colorbar", False)):
                    heat_grid = row2[0, 0].subgridspec(
                        1,
                        3,
                        width_ratios=[1.0, 1.0, float(config.get("heatmap_colorbar_ratio", 0.055))],
                        wspace=heatmap_wspace,
                    )
                    heat_colorbar_ax = fig.add_subplot(heat_grid[0, 2])
                    heatmap_config["_shared_colorbar_ax"] = heat_colorbar_ax
                else:
                    heat_grid = row2[0, 0].subgridspec(1, 2, wspace=heatmap_wspace)
                heat_ax_obs = fig.add_subplot(heat_grid[0, 0])
                heat_ax_sim = fig.add_subplot(heat_grid[0, 1], sharex=heat_ax_obs)
            plot_hyper_heatmaps_panel(fig, [heat_ax_obs, heat_ax_sim], fig2_bundle, heatmap_config)
            label_positions["hyper_heatmaps"] = (
                min(heat_ax_obs.get_position().x0, heat_ax_sim.get_position().x0),
                max(
                    heat_ax_obs.get_position().y1,
                    heat_ax_sim.get_position().y1,
                    *(
                        [axis.get_position().y1 for axis in heatmap_config.get("_profile_axes", [])]
                        if heatmap_config.get("_profile_axes")
                        else [0.0]
                    ),
                ),
            )
            profile_ax = fig.add_subplot(row2[0, 1])
            plot_profile_overlay_panel(profile_ax, fig2_bundle, dict(config["profiles"]))
            label_positions["profile_overlay"] = (profile_ax.get_position().x0, profile_ax.get_position().y1)
            sencyt_ax = fig.add_subplot(row2[0, 2])
            sencyt_stats = plot_sencyt_panel(sencyt_ax, dict(config["sencyt"]))
            label_positions["sencyt_violin"] = (sencyt_ax.get_position().x0, sencyt_ax.get_position().y1)

            delaunay_settings = dict(config["delaunay"]["figure_settings"])
            row3_offset = 0
            placeholder_style = dict(config["placeholder_style"])
            leading_placeholder = config.get("row3_leading_placeholder")
            if leading_placeholder:
                leading_ax = fig.add_subplot(row3[0, 0])
                plot_placeholder_panel(leading_ax, dict(leading_placeholder), placeholder_style)
                label_positions["row3_leading_placeholder"] = (leading_ax.get_position().x0, leading_ax.get_position().y1)
                row3_offset = 1
            delaunay_nup62_ax = fig.add_subplot(row3[0, 0 + row3_offset])
            plot_cached_delaunay_panel(
                delaunay_nup62_ax,
                fig3_tables["nup62"]["delaunay_plot_df"],
                fig3_tables["nup62"]["delaunay_stats_df"],
                dict(experiments["nup62"]),
                delaunay_settings,
            )
            label_positions["delaunay_nup62"] = (delaunay_nup62_ax.get_position().x0, delaunay_nup62_ax.get_position().y1)
            delaunay_mab414_ax = fig.add_subplot(row3[0, 1 + row3_offset])
            plot_cached_delaunay_panel(
                delaunay_mab414_ax,
                fig3_tables["mab414"]["delaunay_plot_df"],
                fig3_tables["mab414"]["delaunay_stats_df"],
                dict(experiments["mab414"]),
                delaunay_settings,
            )
            label_positions["delaunay_mab414"] = (delaunay_mab414_ax.get_position().x0, delaunay_mab414_ax.get_position().y1)
            placeholders = list(config["placeholders"])
            for idx, placeholder in enumerate(placeholders, start=1):
                ax = fig.add_subplot(row3[0, idx + 1 + row3_offset])
                plot_placeholder_panel(ax, dict(placeholder), placeholder_style)
                label_positions[f"placeholder_{idx}"] = (ax.get_position().x0, ax.get_position().y1)
            row4_panels = list(config.get("row4_panels", []))
            for idx, panel in enumerate(row4_panels[: len(row4_ratios)], start=1):
                ax = fig.add_subplot(row4[0, idx - 1])
                plot_placeholder_panel(ax, dict(panel), placeholder_style)
                label_positions[f"row4_panel_{idx}"] = (ax.get_position().x0, ax.get_position().y1)
        else:
            inner_height_mm = figure_height_mm - float(margins["top"]) - float(margins["bottom"]) - row_gap_mm
            top_row_height_mm = inner_height_mm * float(config["top_row_height_fraction"])
            bottom_row_height_mm = inner_height_mm - top_row_height_mm
            top_row_ratios = list(config["top_row_ratios"])
            bottom_row_ratios = list(config["bottom_row_ratios"])
            top_wspace = _gridspec_space_fraction(top_column_gap_mm, inner_width_mm, top_row_ratios)
            bottom_wspace = _gridspec_space_fraction(bottom_column_gap_mm, inner_width_mm, bottom_row_ratios)
            outer_hspace = _gridspec_space_fraction(row_gap_mm, top_row_height_mm + bottom_row_height_mm + row_gap_mm, [1.0, 1.0])
            top_available_width_mm = max(inner_width_mm - top_column_gap_mm * (len(top_row_ratios) - 1), 1.0)
            heatmap_cell_width_mm = top_available_width_mm * float(top_row_ratios[0]) / max(sum(map(float, top_row_ratios)), 1.0)
            heatmap_wspace = _gridspec_space_fraction(heatmap_gap_mm, heatmap_cell_width_mm, [1.0, 1.0])
            outer = fig.add_gridspec(
                2,
                1,
                height_ratios=[top_row_height_mm, bottom_row_height_mm],
                left=float(margins["left"]) / figure_width_mm,
                right=1.0 - float(margins["right"]) / figure_width_mm,
                bottom=float(margins["bottom"]) / figure_height_mm,
                top=1.0 - float(margins["top"]) / figure_height_mm,
                hspace=outer_hspace,
            )
            top = outer[0].subgridspec(1, len(top_row_ratios), width_ratios=top_row_ratios, wspace=top_wspace)
            bottom = outer[1].subgridspec(1, len(bottom_row_ratios), width_ratios=bottom_row_ratios, wspace=bottom_wspace)
            heatmap_config = dict(config["heatmaps"])
            heat_profile_mode = str(heatmap_config.get("profile_display_mode", "inset")).lower()
            stacked_profile_modes = {"above", "top", "top-strip", "top_strip", "stacked-above", "below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}
            profile_below_modes = {"below", "bottom", "bottom-strip", "bottom_strip", "stacked-below"}
            if heat_profile_mode in stacked_profile_modes:
                profile_height_ratio = float(heatmap_config.get("profile_above_height_ratio", 0.34))
                profile_hspace = float(heatmap_config.get("profile_above_hspace", 0.02))
                profile_is_below = heat_profile_mode in profile_below_modes
                if bool(heatmap_config.get("show_shared_colorbar", False)):
                    heat_grid = top[0, 0].subgridspec(
                        2,
                        3,
                        height_ratios=[1.0, profile_height_ratio] if profile_is_below else [profile_height_ratio, 1.0],
                        width_ratios=[1.0, 1.0, float(config.get("heatmap_colorbar_ratio", 0.055))],
                        hspace=profile_hspace,
                        wspace=heatmap_wspace,
                    )
                    heat_colorbar_ax = fig.add_subplot(heat_grid[0 if profile_is_below else 1, 2])
                    heatmap_config["_shared_colorbar_ax"] = heat_colorbar_ax
                else:
                    heat_grid = top[0, 0].subgridspec(
                        2,
                        2,
                        height_ratios=[1.0, profile_height_ratio] if profile_is_below else [profile_height_ratio, 1.0],
                        hspace=profile_hspace,
                        wspace=heatmap_wspace,
                    )
                heat_row = 0 if profile_is_below else 1
                profile_row = 1 if profile_is_below else 0
                heat_ax_obs = fig.add_subplot(heat_grid[heat_row, 0])
                heat_ax_sim = fig.add_subplot(heat_grid[heat_row, 1], sharex=heat_ax_obs)
                heat_profile_obs_ax = fig.add_subplot(heat_grid[profile_row, 0], sharex=heat_ax_obs)
                heat_profile_sim_ax = fig.add_subplot(heat_grid[profile_row, 1], sharex=heat_ax_sim)
                heatmap_config["_profile_axes"] = [heat_profile_obs_ax, heat_profile_sim_ax]
            else:
                if bool(heatmap_config.get("show_shared_colorbar", False)):
                    heat_grid = top[0, 0].subgridspec(
                        1,
                        3,
                        width_ratios=[1.0, 1.0, float(config.get("heatmap_colorbar_ratio", 0.055))],
                        wspace=heatmap_wspace,
                    )
                    heat_colorbar_ax = fig.add_subplot(heat_grid[0, 2])
                    heatmap_config["_shared_colorbar_ax"] = heat_colorbar_ax
                else:
                    heat_grid = top[0, 0].subgridspec(1, 2, wspace=heatmap_wspace)
                heat_ax_obs = fig.add_subplot(heat_grid[0, 0])
                heat_ax_sim = fig.add_subplot(heat_grid[0, 1], sharex=heat_ax_obs)
            plot_hyper_heatmaps_panel(fig, [heat_ax_obs, heat_ax_sim], fig2_bundle, heatmap_config)
            label_positions["hyper_heatmaps"] = (
                min(heat_ax_obs.get_position().x0, heat_ax_sim.get_position().x0),
                max(
                    heat_ax_obs.get_position().y1,
                    heat_ax_sim.get_position().y1,
                    *(
                        [axis.get_position().y1 for axis in heatmap_config.get("_profile_axes", [])]
                        if heatmap_config.get("_profile_axes")
                        else [0.0]
                    ),
                ),
            )
            profile_ax = fig.add_subplot(top[0, 1])
            plot_profile_overlay_panel(profile_ax, fig2_bundle, dict(config["profiles"]))
            label_positions["profile_overlay"] = (profile_ax.get_position().x0, profile_ax.get_position().y1)
            sencyt_ax = fig.add_subplot(top[0, 2])
            sencyt_stats = plot_sencyt_panel(sencyt_ax, dict(config["sencyt"]))
            label_positions["sencyt_violin"] = (sencyt_ax.get_position().x0, sencyt_ax.get_position().y1)
            delaunay_settings = dict(config["delaunay"]["figure_settings"])
            delaunay_nup62_ax = fig.add_subplot(bottom[0, 0])
            plot_cached_delaunay_panel(
                delaunay_nup62_ax,
                fig3_tables["nup62"]["delaunay_plot_df"],
                fig3_tables["nup62"]["delaunay_stats_df"],
                dict(experiments["nup62"]),
                delaunay_settings,
            )
            label_positions["delaunay_nup62"] = (delaunay_nup62_ax.get_position().x0, delaunay_nup62_ax.get_position().y1)
            delaunay_mab414_ax = fig.add_subplot(bottom[0, 1])
            plot_cached_delaunay_panel(
                delaunay_mab414_ax,
                fig3_tables["mab414"]["delaunay_plot_df"],
                fig3_tables["mab414"]["delaunay_stats_df"],
                dict(experiments["mab414"]),
                delaunay_settings,
            )
            label_positions["delaunay_mab414"] = (delaunay_mab414_ax.get_position().x0, delaunay_mab414_ax.get_position().y1)
            placeholder_style = dict(config["placeholder_style"])
            placeholders = list(config["placeholders"])
            placeholder_panel_names = tuple(f"placeholder_{idx + 1}" for idx in range(len(placeholders)))
            placeholder_grid_indices = tuple(range(2, 2 + len(placeholders)))
            for panel_name, placeholder, grid_index in zip(
                placeholder_panel_names,
                placeholders,
                placeholder_grid_indices,
                strict=True,
            ):
                ax = fig.add_subplot(bottom[0, grid_index])
                plot_placeholder_panel(ax, dict(placeholder), placeholder_style)
                label_positions[panel_name] = (ax.get_position().x0, ax.get_position().y1)

        _add_panel_labels(
            fig,
            label_positions=label_positions,
            panel_labels=dict(config["panel_labels"]) if bool(config.get("show_panel_labels", True)) else None,
            style=publication_style,
            figure_width_mm=figure_width_mm,
            figure_height_mm=figure_height_mm,
            dx_mm=float(config["panel_label_dx_mm"]),
            dy_mm=float(config["panel_label_dy_mm"]),
        )
        final_svg = _save_direct_svg(fig, output_dir / str(config["final_svg_name"]), publication_style)
        plt.close(fig)

    return {
        "final_svg": final_svg,
        "fig3_tables": fig3_tables,
        "fig2_bundle": fig2_bundle,
        "sencyt_stats": sencyt_stats,
    }
