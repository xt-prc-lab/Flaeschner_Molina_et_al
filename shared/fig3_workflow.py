"""Active Fig3 workflow helpers.

This module is the single supported Python helper for the current Fig3
workflow:

1. generate the per-sample pickle outputs from the raw dataset
2. summarize and plot the Nup62 radius measurements across conditions

The original helper modules and notebooks are kept under ``Fig3/legacy``.
"""

import itertools
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.stats import kruskal, linregress, mannwhitneyu, t as student_t

import SingleAnalysis_histogramm as legacy_histogramm
from SingleAnalysis_histogramm import (
    add_tile_position,
    extract3dData,
    find_ellipse,
    find_files_with_pattern,
    generate_paths,
    get_image_centers,
    plot_data,
    plot_ellipse_and_data,
    prepare_data,
    scale_and_fill_tiles,
    sort_coordinates_with_bins,
)


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "Double blind tonic shocks hist images2"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_EXCLUDED_SAMPLES = {"Condition 3_3.5"}
DEFAULT_CUTOFF = 50
DEFAULT_MAX_CLUSTER_SIZE = int(5e5)
DEFAULT_BOOTSTRAP_SAMPLE_SIZE = 800
DEFAULT_BOOTSTRAP_SEED = 9
DEFAULT_STAT_TEST = "mannwhitney"
DEFAULT_EXPECTATION_SMOOTH_WINDOW = 5
DEFAULT_EXPECTATION_MIN_TOTAL_INTENSITY = 0
DEFAULT_EXPECTATION_MAX_INDEX = 40
DEFAULT_PEAK_SMOOTH_WINDOW = 15
DEFAULT_PEAK_MIN_INDEX = 5
DEFAULT_PEAK_MAX_INDEX = 50
DEFAULT_MIN_POINTS_PER_TILE = 20
DEFAULT_PIXELS_PER_APPROX_LOCALIZATION = 25.0
DEFAULT_PIPELINE_PROFILE = "osmotic_shocks"
DEFAULT_SEGMENTATION_GRAY_THRESHOLD = 40
DEFAULT_SEGMENTATION_MIN_COMPONENT_SIZE = 1700
DEFAULT_SEGMENTATION_MAX_COMPONENT_SIZE = 16000
DEFAULT_SEGMENTATION_MIN_CLUSTER_INTENSITY = 10
DEFAULT_SEGMENTATION_PRE_BINARIZE_THRESHOLD = None
DEFAULT_SEGMENTATION_PRE_BINARIZE_VALUE = 255
DEFAULT_CLUSTER_IMAGE_MODE = "filtered"

SEGMENTATION_PROFILE_DEFAULTS = {
    "osmotic_shocks": {
        "gray_threshold": 40,
        "min_component_size": 1700,
        "max_component_size": 16000,
        "cluster_image_mode": "filtered",
        "min_cluster_intensity": 10,
        "pre_binarize_threshold": None,
        "pre_binarize_value": 255,
    },
    "gels_binarized": {
        "gray_threshold": 1,
        "min_component_size": 1700,
        "max_component_size": 16000,
        "cluster_image_mode": "filtered",
        "min_cluster_intensity": 12,
        "pre_binarize_threshold": 2,
        "pre_binarize_value": 255,
    },
}

CONDITION_LABELS = {
    "Condition 1": "Hyperosmotic",
    "Condition 2": "Isoosmotic",
    "Condition 3": "Hypoosmotic",
}

VIOLIN_COLORS = {
    "Condition 1": "#1f77b4",
    "Condition 2": "#7f7f7f",
    "Condition 3": "#d62728",
}

POINT_COLORS = {
    "Condition 1": "#1b4f72",
    "Condition 2": "#424949",
    "Condition 3": "#922b21",
}

MAGENTA_LOWER = np.array([150, 0, 150], dtype=np.uint8)
MAGENTA_UPPER = np.array([255, 150, 255], dtype=np.uint8)


def _valid_condition_order(dataframe):
    return [condition for condition in CONDITION_LABELS if condition in dataframe["condition"].dropna().unique()]


def _resolve_condition_order(dataframe, condition_order=None):
    available_conditions = list(dict.fromkeys(dataframe["condition"].dropna().tolist()))
    if condition_order is not None:
        return [condition for condition in condition_order if condition in available_conditions]

    default_order = [condition for condition in CONDITION_LABELS if condition in available_conditions]
    if default_order:
        return default_order

    return available_conditions


def _normalize_stat_test(stat_test):
    if stat_test is None:
        return DEFAULT_STAT_TEST

    normalized = str(stat_test).strip().lower()
    normalized = normalized.replace("_", " ").replace("-", " ")
    normalized = " ".join(normalized.split())

    aliases = {
        "mannwhitney": "mannwhitney",
        "mann whitney": "mannwhitney",
        "mw": "mannwhitney",
        "kruskal": "kruskal",
        "kruskal wallis": "kruskal",
        "os mann whitney": "one_sided_mannwhitney",
        "one sided mann whitney": "one_sided_mannwhitney",
        "one sided mannwhitney": "one_sided_mannwhitney",
        "onesided mann whitney": "one_sided_mannwhitney",
        "onesided mannwhitney": "one_sided_mannwhitney",
        "one sided mw": "one_sided_mannwhitney",
    }
    if normalized in aliases:
        return aliases[normalized]

    allowed = ["kruskal", "mannwhitney", "one_sided_mannwhitney"]
    raise ValueError(
        f"Unsupported stat_test={stat_test!r}. Use one of: {', '.join(allowed)} "
        "(also accepts friendly variants such as 'mann-whitney' and 'os mann-whitney')."
    )


def _compute_pairwise_p_value(values_a, values_b, stat_test):
    values_a = pd.Series(values_a).dropna()
    values_b = pd.Series(values_b).dropna()
    normalized_stat_test = _normalize_stat_test(stat_test)

    if normalized_stat_test == "mannwhitney":
        return mannwhitneyu(values_a, values_b, alternative="two-sided").pvalue, normalized_stat_test, "two-sided"

    if normalized_stat_test == "one_sided_mannwhitney":
        # The condition order encodes the directed biological hypothesis:
        # later conditions are tested as larger than earlier conditions.
        return mannwhitneyu(values_a, values_b, alternative="less").pvalue, normalized_stat_test, "later-greater"

    return kruskal(values_a, values_b).pvalue, normalized_stat_test, "two-sided"


def _resolve_condition_label(condition, condition_labels=None):
    condition_labels = condition_labels or CONDITION_LABELS
    return condition_labels.get(condition, condition)


def _resolve_palette(condition_order, custom_palette=None, fallback_palette=None):
    custom_palette = custom_palette or {}
    fallback_palette = fallback_palette or {}
    default_colors = sns.color_palette("deep", n_colors=max(len(condition_order), 1))

    palette = {}
    for index, condition in enumerate(condition_order):
        if condition in custom_palette:
            palette[condition] = custom_palette[condition]
        elif condition in fallback_palette:
            palette[condition] = fallback_palette[condition]
        else:
            palette[condition] = default_colors[index]

    return palette


def _set_axis_limits(axis, values, padding_fraction=0.08):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return

    lower = values.min()
    upper = values.max()
    span = upper - lower
    padding = max(span * padding_fraction, 1e-6)
    axis.set_xlim(lower - padding, upper + padding)


def _final_trace_value(trace):
    values = np.asarray(trace, dtype=float)
    finite_values = values[np.isfinite(values)]
    if len(finite_values) == 0:
        return np.nan
    return float(finite_values[-1])


def _count_nonzero_cluster_pixels(cluster_pixels):
    if cluster_pixels is None or (isinstance(cluster_pixels, float) and pd.isna(cluster_pixels)):
        return np.nan

    pixel_array = np.asarray(cluster_pixels)
    if pixel_array.size == 0:
        return np.nan

    return float(np.count_nonzero(pixel_array))


def _approx_localization_count(nonzero_pixel_count, pixels_per_localization=DEFAULT_PIXELS_PER_APPROX_LOCALIZATION):
    if pd.isna(nonzero_pixel_count) or pixels_per_localization <= 0:
        return np.nan
    return float(nonzero_pixel_count) / float(pixels_per_localization)


def _plot_condition_scatter(
    axis,
    dataframe,
    x_column,
    y_column,
    point_size,
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    alpha=1.0,
):
    legend_handles = []
    condition_order = _resolve_condition_order(dataframe, condition_order=condition_order)
    palette = _resolve_palette(condition_order, custom_palette=point_colors, fallback_palette=VIOLIN_COLORS)

    for condition in condition_order:
        subset = dataframe.loc[dataframe["condition"] == condition, [x_column, y_column]].dropna()
        if subset.empty:
            continue

        color = palette[condition]
        axis.scatter(
            subset[x_column],
            subset[y_column],
            facecolor=color,
            edgecolor=color,
            linewidth=1.0,
            s=point_size,
            alpha=alpha,
            zorder=3,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label=_resolve_condition_label(condition, condition_labels=condition_labels),
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=8,
                linewidth=0,
            )
        )

    return legend_handles


def _default_overview_crop_bounds(image_shape):
    center_x, center_y = 220, 690
    x_pixels = 160
    y_pixels = 160

    start_x = max(center_x - x_pixels, 0)
    end_x = min(center_x + x_pixels, image_shape[1])
    start_y = max(center_y - y_pixels, 0)
    end_y = min(center_y + y_pixels, image_shape[0])
    return start_x, end_x, start_y, end_y


def _detect_overview_crop_bounds(color_image, margin=20):
    mask = cv2.inRange(color_image, MAGENTA_LOWER, MAGENTA_UPPER)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return _default_overview_crop_bounds(color_image.shape)

    start_x = max(int(xs.min()) - margin, 0)
    end_x = min(int(xs.max()) + margin + 1, color_image.shape[1])
    start_y = max(int(ys.min()) - margin, 0)
    end_y = min(int(ys.max()) + margin + 1, color_image.shape[0])
    return start_x, end_x, start_y, end_y


def _crop_overview_images(path_with_grids, path_without_grids):
    color_image = cv2.imread(str(path_with_grids))
    grayscale_image = cv2.imread(str(path_without_grids), cv2.IMREAD_GRAYSCALE)

    if color_image is None:
        raise FileNotFoundError(f"Could not read overview image with grid: {path_with_grids}")
    if grayscale_image is None:
        raise FileNotFoundError(f"Could not read overview image without grid: {path_without_grids}")

    start_x, end_x, start_y, end_y = _detect_overview_crop_bounds(color_image)
    cropped_color = color_image[start_y:end_y, start_x:end_x].copy()
    cropped_grayscale = grayscale_image[start_y:end_y, start_x:end_x].copy()
    return cropped_color, cropped_grayscale, (start_x, end_x, start_y, end_y)


def _find_contours_compat(mask, mode, method):
    result = cv2.findContours(mask, mode, method)
    if len(result) == 3:
        _, contours, hierarchy = result
    else:
        contours, hierarchy = result
    return contours, hierarchy


def _cluster_axis_levels(values, tolerance=8.0):
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) == 0:
        return []

    groups = [[float(values[0])]]
    for value in values[1:]:
        if abs(value - np.mean(groups[-1])) <= tolerance:
            groups[-1].append(float(value))
        else:
            groups.append([float(value)])

    return [float(np.mean(group)) for group in groups]


def _estimate_axis_spacing(levels, default=66.0):
    levels = np.sort(np.asarray(levels, dtype=float))
    if len(levels) < 2:
        return float(default)

    diffs = np.diff(levels)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(diffs) == 0:
        return float(default)

    return float(np.median(diffs))


def _extend_axis_levels(levels, target_count, axis_size):
    levels = [float(value) for value in sorted(levels)]
    if len(levels) == 0:
        raise ValueError("Cannot extend an empty set of axis levels.")

    spacing = _estimate_axis_spacing(levels)
    max_axis = max(axis_size - 1, 0)

    while len(levels) < target_count:
        left_candidate = levels[0] - spacing
        right_candidate = levels[-1] + spacing

        left_margin_if_added = max(left_candidate, 0.0)
        right_margin_if_added = max(max_axis - levels[-1], 0.0)
        left_balance = abs(left_margin_if_added - right_margin_if_added)

        left_margin_if_right_added = max(levels[0], 0.0)
        right_margin_if_right_added = max(max_axis - right_candidate, 0.0)
        right_balance = abs(left_margin_if_right_added - right_margin_if_right_added)

        choose_left = left_candidate >= 0 and (
            right_candidate > max_axis or left_balance <= right_balance
        )
        if choose_left:
            levels.insert(0, left_candidate)
        else:
            levels.append(min(right_candidate, max_axis))

    return levels


def _infer_completed_grid_centers(raw_centers, expected_count, image_shape):
    if len(raw_centers) == 0:
        return []

    raw_centers = np.asarray(raw_centers, dtype=float)
    x_levels = _cluster_axis_levels(raw_centers[:, 0])
    y_levels = _cluster_axis_levels(raw_centers[:, 1])

    if len(x_levels) * len(y_levels) == expected_count:
        return [(float(x), float(y)) for x in x_levels for y in y_levels]

    candidate_grids = []

    if len(y_levels) > 0 and expected_count % len(y_levels) == 0:
        target_x_count = expected_count // len(y_levels)
        if target_x_count >= len(x_levels):
            completed_x = _extend_axis_levels(x_levels, target_x_count, image_shape[1])
            candidate_grids.append(
                {
                    "score": target_x_count - len(x_levels),
                    "x_levels": completed_x,
                    "y_levels": y_levels,
                }
            )

    if len(x_levels) > 0 and expected_count % len(x_levels) == 0:
        target_y_count = expected_count // len(x_levels)
        if target_y_count >= len(y_levels):
            completed_y = _extend_axis_levels(y_levels, target_y_count, image_shape[0])
            candidate_grids.append(
                {
                    "score": target_y_count - len(y_levels),
                    "x_levels": x_levels,
                    "y_levels": completed_y,
                }
            )

    if not candidate_grids:
        return [tuple(map(float, center)) for center in raw_centers]

    best_grid = min(
        candidate_grids,
        key=lambda item: (
            item["score"],
            abs(len(item["x_levels"]) - len(item["y_levels"])),
        ),
    )
    return [
        (float(x), float(y))
        for x in best_grid["x_levels"]
        for y in best_grid["y_levels"]
    ]


def _save_tile_centers_debug_image(cropped_imagew, centers, output_path):
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(cv2.cvtColor(cropped_imagew, cv2.COLOR_BGR2RGB))
    if centers:
        axis.scatter([center[0] for center in centers], [center[1] for center in centers], c="red", s=10)
    axis.set_axis_off()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _detect_tile_centers(cropped_imagew, output_dir, expected_count=None):
    mask = cv2.inRange(cropped_imagew, MAGENTA_LOWER, MAGENTA_UPPER)
    contours, hierarchy = _find_contours_compat(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    external, _ = _find_contours_compat(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_centers = []
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            if hierarchy[0][index][3] == -1:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue

            center_x = float(moments["m10"] / moments["m00"])
            center_y = float(moments["m01"] / moments["m00"])
            raw_centers.append((center_x, center_y))

    centers = raw_centers
    if expected_count is not None and len(raw_centers) != expected_count:
        centers = _infer_completed_grid_centers(raw_centers, expected_count, cropped_imagew.shape)

    centers = sort_coordinates_with_bins(centers)
    _save_tile_centers_debug_image(cropped_imagew, centers, Path(output_dir) / "tile_centers.png")
    return external, centers, raw_centers


def _save_current_figure(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, format=output_path.suffix.lstrip("."), bbox_inches="tight")
    plt.close("all")


def _positive_correlation_p_value(x_values, y_values):
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    finite_mask = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[finite_mask]
    y_values = y_values[finite_mask]

    if len(x_values) < 3 or np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return np.nan

    regression = linregress(x_values, y_values)
    r_value = regression.rvalue
    if not np.isfinite(r_value):
        return np.nan

    if np.isclose(abs(r_value), 1.0):
        return 0.0 if r_value > 0 else 1.0

    degrees_of_freedom = len(x_values) - 2
    t_statistic = r_value * np.sqrt(degrees_of_freedom / max(1.0 - r_value ** 2, 1e-15))
    return float(student_t.sf(t_statistic, df=degrees_of_freedom))


def _format_scientific(value, digits=2):
    if pd.isna(value):
        return "nan"
    return f"{float(value):.{digits}e}"


def format_table_for_display(
    dataframe,
    scientific_columns=None,
    rounded_columns=None,
    scientific_digits=2,
    round_digits=6,
):
    display_df = dataframe.copy()
    scientific_columns = scientific_columns or []
    rounded_columns = rounded_columns or []

    for column in scientific_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(
                lambda value: _format_scientific(value, digits=scientific_digits)
            )

    for column in rounded_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(
                lambda value: round(float(value), round_digits) if pd.notna(value) else np.nan
            )

    return display_df


def format_regression_stats_for_display(stats_df, digits=2):
    return format_table_for_display(
        stats_df,
        scientific_columns=["p_value", "positive_correlation_p_value", "stderr"],
        rounded_columns=["slope", "intercept", "r_value", "r_squared"],
        scientific_digits=digits,
        round_digits=6,
    )


def _regression_annotation_lines(
    regression,
    n_points,
    positive_corr_p_value=np.nan,
    include_slope=False,
    include_positive_corr_p=True,
):
    stats_lines = [f"n = {n_points}"]
    if regression is None:
        return stats_lines

    if include_slope:
        stats_lines.append(f"slope = {regression.slope:.6g}")

    stats_lines.extend(
        [
            f"r = {regression.rvalue:.3f}",
            f"R^2 = {regression.rvalue ** 2:.3f}",
            f"two-sided p = {_format_scientific(regression.pvalue)}",
        ]
    )
    if include_positive_corr_p:
        stats_lines.append(f"positive-corr p = {_format_scientific(positive_corr_p_value)}")
    return stats_lines


def _linear_regression_details(dataframe, x_column, y_column):
    regression_df = dataframe.loc[:, [x_column, y_column]].dropna().copy()
    positive_corr_p_value = _positive_correlation_p_value(regression_df[x_column], regression_df[y_column])

    if len(regression_df) >= 2 and regression_df[x_column].nunique() >= 2:
        regression = linregress(regression_df[x_column], regression_df[y_column])
    else:
        regression = None

    stats_df = pd.DataFrame(
        [
            {
                "x_column": x_column,
                "y_column": y_column,
                "n_points": int(len(regression_df)),
                "slope": float(regression.slope) if regression is not None else np.nan,
                "intercept": float(regression.intercept) if regression is not None else np.nan,
                "r_value": float(regression.rvalue) if regression is not None else np.nan,
                "r_squared": float(regression.rvalue ** 2) if regression is not None else np.nan,
                "p_value": float(regression.pvalue) if regression is not None else np.nan,
                "positive_correlation_p_value": positive_corr_p_value,
                "stderr": float(regression.stderr) if regression is not None else np.nan,
            }
        ]
    )

    return regression_df, regression, positive_corr_p_value, stats_df


def _coefficient_table_from_model(model_result):
    confidence_intervals = model_result.conf_int()
    table = pd.DataFrame(
        {
            "term": model_result.params.index,
            "coef": model_result.params.values,
            "std_err": model_result.bse.values,
            "statistic": model_result.tvalues.values,
            "p_value": model_result.pvalues.values,
            "ci_low": confidence_intervals.iloc[:, 0].values,
            "ci_high": confidence_intervals.iloc[:, 1].values,
        }
    )
    return table


def regression_diagnostics(
    dataframe,
    x_column,
    y_column,
    condition_column="condition",
    cluster_column="condition_name",
    custom_exclusion_sets=None,
):
    import statsmodels.formula.api as smf

    required_columns = {x_column, y_column, condition_column, cluster_column}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns for diagnostics: {sorted(missing_columns)}")

    analysis_df = dataframe.loc[:, [condition_column, cluster_column, x_column, y_column]].dropna().copy()
    if analysis_df.empty:
        raise ValueError("No rows with complete regression data were available.")

    overall_stats = _linear_regression_details(analysis_df, x_column, y_column)[3]

    within_condition_rows = []
    for condition_name, subset in analysis_df.groupby(condition_column):
        stats_df = _linear_regression_details(subset, x_column, y_column)[3].copy()
        stats_df.insert(0, condition_column, condition_name)
        within_condition_rows.append(stats_df)
    within_condition_stats = pd.concat(within_condition_rows, ignore_index=True)

    formula = f"{y_column} ~ {x_column} + C({condition_column})"
    fixed_effects_model = smf.ols(formula, data=analysis_df).fit()
    fixed_effects_stats = _coefficient_table_from_model(fixed_effects_model)

    clustered_model = smf.ols(formula, data=analysis_df).fit(
        cov_type="cluster",
        cov_kwds={"groups": analysis_df[cluster_column]},
    )
    clustered_fixed_effects_stats = _coefficient_table_from_model(clustered_model)

    subcondition_means = analysis_df.groupby([cluster_column, condition_column], as_index=False).agg(
        {
            x_column: "mean",
            y_column: "mean",
        }
    )
    subcondition_mean_stats = _linear_regression_details(subcondition_means, x_column, y_column)[3]

    leave_one_out_rows = []
    for excluded_name in sorted(analysis_df[cluster_column].unique()):
        subset = analysis_df.loc[analysis_df[cluster_column] != excluded_name]
        stats_df = _linear_regression_details(subset, x_column, y_column)[3].copy()
        stats_df.insert(0, "excluded_subconditions", excluded_name)
        leave_one_out_rows.append(stats_df)
    leave_one_out_stats = pd.concat(leave_one_out_rows, ignore_index=True)

    custom_exclusion_rows = []
    for exclusion_set in custom_exclusion_sets or []:
        exclusion_list = list(exclusion_set)
        subset = analysis_df.loc[~analysis_df[cluster_column].isin(exclusion_list)]
        stats_df = _linear_regression_details(subset, x_column, y_column)[3].copy()
        stats_df.insert(0, "excluded_subconditions", ", ".join(exclusion_list))
        custom_exclusion_rows.append(stats_df)
    custom_exclusion_stats = pd.concat(custom_exclusion_rows, ignore_index=True) if custom_exclusion_rows else pd.DataFrame()

    return {
        "overall_stats": overall_stats,
        "within_condition_stats": within_condition_stats,
        "fixed_effects_stats": fixed_effects_stats,
        "clustered_fixed_effects_stats": clustered_fixed_effects_stats,
        "subcondition_means": subcondition_means,
        "subcondition_mean_stats": subcondition_mean_stats,
        "leave_one_out_stats": leave_one_out_stats,
        "custom_exclusion_stats": custom_exclusion_stats,
    }


def _delaunay_edge_lengths(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return np.array([], dtype=float)

    unique_points = np.unique(points, axis=0)
    if len(unique_points) < 3:
        return np.array([], dtype=float)

    try:
        triangulation = Delaunay(unique_points)
    except QhullError:
        return np.array([], dtype=float)

    edges = np.vstack(
        [
            triangulation.simplices[:, [0, 1]],
            triangulation.simplices[:, [1, 2]],
            triangulation.simplices[:, [2, 0]],
        ]
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return np.linalg.norm(unique_points[edges[:, 0]] - unique_points[edges[:, 1]], axis=1)


def _greedy_neighbor_groups(points, group_size):
    points = np.asarray(points, dtype=float)
    if group_size <= 0:
        raise ValueError("group_size must be positive.")

    remaining = np.arange(len(points))
    groups = []

    while len(remaining) >= group_size:
        remaining_points = points[remaining]
        order = np.lexsort((remaining_points[:, 1], remaining_points[:, 0]))
        seed_pos = int(order[0])

        tree = cKDTree(remaining_points)
        _, neighbor_pos = tree.query(remaining_points[seed_pos], k=group_size)
        neighbor_pos = np.atleast_1d(neighbor_pos).astype(int)
        group_indices = remaining[neighbor_pos]
        groups.append(group_indices)

        keep_mask = ~np.isin(remaining, group_indices)
        remaining = remaining[keep_mask]

    return groups


def find_sample_directories(root_dir):
    sample_paths = []
    root_dir = Path(root_dir)

    for current_root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if not d.endswith("_z") and d not in {"z_analysis_results", "tiling_results"}]
        if any(Path(file_name).match("img_cell_C*_F1.tif") for file_name in files):
            sample_paths.append(Path(current_root))

    return sorted(sample_paths)


def find_processed_samples(base_dir):
    base_dir = Path(base_dir)
    sample_paths = []

    for path in sorted(base_dir.rglob("F1.pkl")):
        if any(part.endswith("_z") or part in {"z_analysis_results", "tiling_results"} for part in path.parts):
            continue
        sample_paths.append(path.parent)

    return sample_paths


def create_directory(path, directory_name="tiling_results"):
    results_directory = Path(path) / directory_name
    results_directory.mkdir(exist_ok=True)
    return results_directory


def assignment(nucleus, output_dir):
    plt.figure(figsize=(10, 8))
    plt.scatter(nucleus["X"], nucleus["Y"])

    for _, row in nucleus.iterrows():
        plt.text(row["X"], row["Y"], row["Label"], fontsize=12, ha="right")

    plt.gca().invert_yaxis()
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.title("Scatter Plot of Coordinates with Labels")
    plt.savefig(Path(output_dir) / "assignment.png")
    plt.close()


def resolve_segmentation_settings(
    pipeline_profile=DEFAULT_PIPELINE_PROFILE,
    gray_threshold=None,
    min_component_size=None,
    max_component_size=None,
    cluster_image_mode=None,
    min_cluster_intensity=None,
    pre_binarize_threshold=None,
    pre_binarize_value=None,
):
    if pipeline_profile not in SEGMENTATION_PROFILE_DEFAULTS:
        allowed_profiles = ", ".join(sorted(SEGMENTATION_PROFILE_DEFAULTS))
        raise ValueError(
            f"Unsupported pipeline_profile '{pipeline_profile}'. "
            f"Choose one of: {allowed_profiles}."
        )

    settings = SEGMENTATION_PROFILE_DEFAULTS[pipeline_profile].copy()
    overrides = {
        "gray_threshold": gray_threshold,
        "min_component_size": min_component_size,
        "max_component_size": max_component_size,
        "cluster_image_mode": cluster_image_mode,
        "min_cluster_intensity": min_cluster_intensity,
        "pre_binarize_threshold": pre_binarize_threshold,
        "pre_binarize_value": pre_binarize_value,
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value

    return settings


def _load_analysis_image(image_path, pre_binarize_threshold=None, pre_binarize_value=255, crop_size=50):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if pre_binarize_threshold is not None:
        image = image.copy()
        image[image > pre_binarize_threshold] = pre_binarize_value

    filename_without_extension = Path(image_path).stem
    image_cropped = image[crop_size:-crop_size, crop_size:-crop_size]
    return image_cropped, filename_without_extension


def _merge_clusters_configurable(
    centroids,
    image_path,
    image,
    dist_threshold=80,
    radius=80,
    min_cluster_intensity=DEFAULT_SEGMENTATION_MIN_CLUSTER_INTENSITY,
):
    if len(centroids) == 0:
        return [], [], []
    if len(centroids) == 1:
        cluster_labels = np.array([1])
    else:
        linkage_matrix = legacy_histogramm.linkage(centroids, method="single")
        cluster_labels = legacy_histogramm.fcluster(linkage_matrix, t=dist_threshold, criterion="distance")

    merged_centroids = []
    merged_sizes = []
    pore_data = []

    for cluster_label in np.unique(cluster_labels):
        cluster_points = np.array(
            [centroids[index] for index in range(len(centroids)) if cluster_labels[index] == cluster_label]
        )
        new_cX = int(np.mean(cluster_points[:, 0]))
        new_cY = int(np.mean(cluster_points[:, 1]))

        mask = np.zeros_like(image, dtype=np.uint8)
        cv2.circle(mask, (new_cX, new_cY), radius, 255, -1)
        cluster_pixels = image[mask == 255]
        cluster_image = image[new_cY - radius : new_cY + radius, new_cX - radius : new_cX + radius]
        cluster_size = int(np.sum(cluster_pixels) / 1000)

        if cluster_size >= min_cluster_intensity and cluster_image.size == 4 * radius * radius:
            merged_centroids.append((new_cX, new_cY))
            merged_sizes.append(cluster_size)
            pore_data.append([image_path, new_cX, new_cY, cluster_size, cluster_image.tolist()])

    return merged_centroids, merged_sizes, pore_data


def analyze_image_new_configurable(
    image_path,
    pipeline_profile=DEFAULT_PIPELINE_PROFILE,
    gray_threshold=None,
    min_component_size=None,
    max_component_size=None,
    cluster_image_mode=None,
    min_cluster_intensity=None,
    pre_binarize_threshold=None,
    pre_binarize_value=None,
):
    """Mirror the legacy histogram pipeline while exposing key segmentation cutoffs."""

    settings = resolve_segmentation_settings(
        pipeline_profile=pipeline_profile,
        gray_threshold=gray_threshold,
        min_component_size=min_component_size,
        max_component_size=max_component_size,
        cluster_image_mode=cluster_image_mode,
        min_cluster_intensity=min_cluster_intensity,
        pre_binarize_threshold=pre_binarize_threshold,
        pre_binarize_value=pre_binarize_value,
    )

    image_cropped, filename_without_extension = _load_analysis_image(
        image_path,
        pre_binarize_threshold=settings["pre_binarize_threshold"],
        pre_binarize_value=settings["pre_binarize_value"],
    )
    dilated_image = legacy_histogramm.dilate_image(image_cropped)
    filtered_image = legacy_histogramm.filter_image(dilated_image, gray_threshold=settings["gray_threshold"])
    binary_image = legacy_histogramm.blur_and_binarize_image(filtered_image)
    cleaned_image = legacy_histogramm.clean_image(binary_image)
    num_labels, labels_im = legacy_histogramm.get_connected_components(cleaned_image)
    _, filtered_image_final, valid_labels = legacy_histogramm.filter_components(
        labels_im,
        num_labels,
        min_size=settings["min_component_size"],
        max_size=settings["max_component_size"],
    )
    centroids = legacy_histogramm.get_centroids(labels_im, valid_labels)
    cluster_image_variants = {
        "filtered": filtered_image,
        "binary": binary_image,
        "cleaned": cleaned_image,
        "valid_components": filtered_image_final,
    }
    if settings["cluster_image_mode"] not in cluster_image_variants:
        allowed_modes = ", ".join(sorted(cluster_image_variants))
        raise ValueError(
            f"Unsupported cluster_image_mode '{settings['cluster_image_mode']}'. "
            f"Choose one of: {allowed_modes}."
        )
    cluster_image = cluster_image_variants[settings["cluster_image_mode"]]
    merged_centroids, merged_sizes, pore_data = _merge_clusters_configurable(
        centroids,
        image_path,
        image=cluster_image,
        min_cluster_intensity=settings["min_cluster_intensity"],
    )

    annotated_image = legacy_histogramm.annotate_image(cluster_image, merged_centroids, merged_sizes)
    df = pd.DataFrame(pore_data, columns=["FileName", "cX", "cY", "ClusterSize", "ClusterPixels"])

    directory_path = os.path.dirname(image_path)
    df["ModifiedFileName"] = df["FileName"].apply(legacy_histogramm.modify_path)
    grouped = df.groupby("ModifiedFileName")

    results_directory = os.path.join(directory_path, "z_analysis_results")
    if not os.path.exists(results_directory):
        os.makedirs(results_directory)

    angles_hull = []
    angles_pca = []
    z_value = []
    z_extend = []

    for file_path, group in grouped:
        image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        image = image[50:-50, 50:-50]
        image[image == 255] = 0

        for index, row in group.iterrows():
            result_name = f"{results_directory}/{index}"

            cx, cy = row["cX"], row["cY"]
            z_crop_image = legacy_histogramm.crop_and_display_image(image, cx, cy, display=False)
            result = legacy_histogramm.filter_xyz_values(
                z_crop_image,
                xy_scaling=1,
                z_scaling=900 / 255,
                sigma_dev=1,
            )

            z_values = result["z_values"]
            filtered_points_centered = result["filtered_points_centered"]
            filtered_points_mean = result["filtered_points_mean"]

            if len(filtered_points_centered) > 10:
                hull_angle_deg, pca_angle_deg = legacy_histogramm.angle_calc(
                    filtered_points_centered,
                    filtered_points_mean,
                    result_name,
                    plotting=False,
                )
                angles_hull.append(hull_angle_deg)
                angles_pca.append(pca_angle_deg)
                z_value.append(np.mean(z_values))
                z_extend.append(np.std(z_values))
            else:
                angles_hull.append(np.nan)
                angles_pca.append(np.nan)
                z_value.append(np.nan)
                z_extend.append(np.nan)

    df["hull_angles"] = angles_hull
    df["pca_angles"] = angles_pca
    df["z_value"] = z_value
    df["z_extend"] = z_extend

    df = legacy_histogramm.process_dataframe(df)

    plt.figure(figsize=(20, 20))
    plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
    plt.title(f"{filename_without_extension}")
    plot_filename = f"{filename_without_extension}_cluster_plot.png"
    full_image_path = os.path.join(directory_path, plot_filename)

    plt.savefig(full_image_path)
    plt.close()
    return df


def run_sample(
    path,
    processes=5,
    skip_existing=False,
    pipeline_profile=DEFAULT_PIPELINE_PROFILE,
    gray_threshold=None,
    min_component_size=None,
    max_component_size=None,
    cluster_image_mode=None,
    min_cluster_intensity=None,
    pre_binarize_threshold=None,
    pre_binarize_value=None,
):
    path = Path(path)
    pickle_path_nucleus = path / "nucleus.pkl"
    pickle_path = path / "F1.pkl"
    ellipse_path = path / "ellipse.pkl"

    if skip_existing and pickle_path.exists() and pickle_path_nucleus.exists() and ellipse_path.exists():
        return f"Skipped {path}"

    files, patterns_found = find_files_with_pattern(str(path), r"C\d{1,2}_F1\.tif")
    if not files:
        return f"No image files found in {path}"

    analysis_args = [
        (
            file_path,
            pipeline_profile,
            gray_threshold,
            min_component_size,
            max_component_size,
            cluster_image_mode,
            min_cluster_intensity,
            pre_binarize_threshold,
            pre_binarize_value,
        )
        for file_path in files
    ]
    if min(processes, len(files)) <= 1:
        results = [analyze_image_new_configurable(*args) for args in analysis_args]
    else:
        with Pool(processes=min(processes, len(files))) as pool:
            results = pool.starmap(analyze_image_new_configurable, analysis_args, chunksize=2)

    pores = pd.concat(results, ignore_index=True)

    results_directory_tiling = create_directory(path)
    path_with_grids, path_without_grids = generate_paths(str(path))
    cropped_imagew, cropped_imagewo, crop_bounds = _crop_overview_images(
        path_with_grids,
        path_without_grids,
    )
    contours, centers, raw_centers = _detect_tile_centers(
        cropped_imagew,
        str(results_directory_tiling),
        expected_count=len(patterns_found),
    )
    ellipse = find_ellipse(cropped_imagewo, contours, str(results_directory_tiling))

    nucleus = pd.DataFrame(centers, columns=["X", "Y"])
    if len(nucleus) != len(patterns_found):
        raise RuntimeError(
            "Grid-center detection did not match the number of tile images in "
            f"{path}. Found {len(patterns_found)} tile files but detected {len(nucleus)} tile centers "
            f"after cropping bounds {crop_bounds}. Raw contour centers before grid completion: {len(raw_centers)}."
        )
    nucleus["Label"] = sorted(patterns_found, key=int)

    pores, nucleus, center_offset_x, center_offset_y, scaled_ellipse_axes = add_tile_position(
        pores, nucleus, ellipse
    )
    scale_and_fill_tiles(pores, nucleus, ellipse)
    pores, _, x_syn, y_syn = plot_ellipse_and_data(
        pores,
        [center_offset_x, center_offset_y, scaled_ellipse_axes, ellipse[2], 1.0],
        str(path),
    )
    extract3dData(pores, x_syn, y_syn, str(path))
    point_path = path / "3Dpoints.npy"
    points, vertices, faces, surface_normals, clamped_z_coords, angles = prepare_data(str(point_path))
    plot_data(points, vertices, faces, surface_normals, clamped_z_coords, str(path))

    mask_with_nan = pores.isna().any(axis=1)
    pores.loc[~mask_with_nan, "surface_angles"] = angles[:-100]

    pores.to_pickle(pickle_path)
    nucleus.to_pickle(pickle_path_nucleus)
    assignment(nucleus, results_directory_tiling)

    with open(ellipse_path, "wb") as file:
        pickle.dump(ellipse, file)

    resolved_settings = resolve_segmentation_settings(
        pipeline_profile=pipeline_profile,
        gray_threshold=gray_threshold,
        min_component_size=min_component_size,
        max_component_size=max_component_size,
        cluster_image_mode=cluster_image_mode,
        min_cluster_intensity=min_cluster_intensity,
        pre_binarize_threshold=pre_binarize_threshold,
        pre_binarize_value=pre_binarize_value,
    )

    return (
        f"Processed {path} "
        f"(pipeline_profile={pipeline_profile}, gray_threshold={resolved_settings['gray_threshold']}, "
        f"min_component_size={resolved_settings['min_component_size']}, "
        f"cluster_image_mode={resolved_settings['cluster_image_mode']}, "
        f"min_cluster_intensity={resolved_settings['min_cluster_intensity']})"
    )


def run_dataset(
    root_dir=DEFAULT_DATA_DIR,
    processes=5,
    skip_existing=False,
    pipeline_profile=DEFAULT_PIPELINE_PROFILE,
    gray_threshold=None,
    min_component_size=None,
    max_component_size=None,
    cluster_image_mode=None,
    min_cluster_intensity=None,
    pre_binarize_threshold=None,
    pre_binarize_value=None,
):
    statuses = []
    for sample_path in find_sample_directories(root_dir):
        statuses.append(
            run_sample(
                sample_path,
                processes=processes,
                skip_existing=skip_existing,
                pipeline_profile=pipeline_profile,
                gray_threshold=gray_threshold,
                min_component_size=min_component_size,
                max_component_size=max_component_size,
                cluster_image_mode=cluster_image_mode,
                min_cluster_intensity=min_cluster_intensity,
                pre_binarize_threshold=pre_binarize_threshold,
                pre_binarize_value=pre_binarize_value,
            )
        )
    return statuses


def calculate_derivative(row):
    intensities = np.asarray(row["Least_Squares_Center_Intensity"], dtype=float)
    areas = np.asarray(row["Least_Squares_Center_Area"], dtype=float)
    return _calculate_normalized_derivative_from_arrays(intensities, areas)


def _calculate_normalized_derivative_from_arrays(intensities, areas):
    intensities = np.asarray(intensities, dtype=float)
    areas = np.asarray(areas, dtype=float)
    delta_area = np.diff(areas)
    derivative = np.divide(
        np.diff(intensities),
        delta_area,
        out=np.zeros_like(delta_area, dtype=float),
        where=delta_area != 0,
    )

    max_value = np.nanmax(derivative)
    if not np.isfinite(max_value) or max_value <= 0:
        return np.zeros_like(derivative)

    return derivative / max_value


def _load_raw_grayscale_image(image_path, crop_size=50):
    with Image.open(image_path) as handle:
        image = np.asarray(handle)

    if image.ndim == 3:
        image = image[..., :3]
        if np.array_equal(image[..., 0], image[..., 1]) and np.array_equal(image[..., 0], image[..., 2]):
            image = image[..., 0]
        else:
            image = image.mean(axis=2)

    image = image.astype(float, copy=False)
    if crop_size and crop_size > 0:
        image = image[crop_size:-crop_size, crop_size:-crop_size]

    return image


def _extract_raw_cluster_image(image, center_x, center_y, radius=80):
    center_x = int(round(float(center_x)))
    center_y = int(round(float(center_y)))
    cluster_image = image[center_y - radius : center_y + radius, center_x - radius : center_x + radius]
    expected_shape = (2 * radius, 2 * radius)
    if cluster_image.shape != expected_shape:
        return None
    return cluster_image


def _raw_center_intensity_trace(
    row,
    image_cache,
    crop_size=50,
    cluster_crop_radius=80,
):
    image_path = row["FileName"]
    if image_path not in image_cache:
        image_cache[image_path] = _load_raw_grayscale_image(image_path, crop_size=crop_size)

    cluster_image = _extract_raw_cluster_image(
        image_cache[image_path],
        row["cX"],
        row["cY"],
        radius=cluster_crop_radius,
    )
    if cluster_image is None:
        return None

    least_squares_center_x = row.get("Least_Squares_Center_X", np.nan)
    least_squares_center_y = row.get("Least_Squares_Center_Y", np.nan)
    if not np.isfinite(least_squares_center_x) or not np.isfinite(least_squares_center_y):
        return None

    radii = np.arange(len(row["Least_Squares_Center_Area"]), dtype=float)
    intensity_sums, _ = legacy_histogramm.calculate_intensity_area_sums(
        cluster_image,
        (least_squares_center_x, least_squares_center_y),
        radii,
    )
    return np.asarray(intensity_sums, dtype=float)


def load_sample_dataframe(sample_dir, cutoff=DEFAULT_CUTOFF, max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE):
    sample_dir = Path(sample_dir)
    dataframe = pd.read_pickle(sample_dir / "F1.pkl").copy()
    dataframe["der"] = dataframe.apply(calculate_derivative, axis=1)
    dataframe = dataframe[dataframe["Least_Squares_Radius"] <= cutoff]
    dataframe = dataframe[dataframe["ClusterSize"] <= max_cluster_size]
    dataframe = dataframe[dataframe["inside_mask"]]
    return dataframe


def detect_peak_radii(
    dataframe,
    column="der",
    smooth_window=DEFAULT_PEAK_SMOOTH_WINDOW,
    min_index=DEFAULT_PEAK_MIN_INDEX,
    max_index=DEFAULT_PEAK_MAX_INDEX,
):
    radii = []

    for array in dataframe[column]:
        array = np.asarray(array, dtype=float)
        if not np.any(np.isfinite(array)):
            radii.append(np.nan)
            continue

        smoothed = (
            pd.Series(array).rolling(window=smooth_window, center=True, min_periods=1).mean().fillna(0).to_numpy()
        )
        x_values = np.arange(len(smoothed))
        mask = (x_values >= min_index) & (x_values <= max_index)
        if not np.any(mask):
            radii.append(np.nan)
            continue
        if np.nanmax(smoothed[mask]) <= 0:
            radii.append(np.nan)
            continue

        radii.append(int(np.argmax(smoothed[mask]) + min_index))

    return np.array(radii, dtype=float)


def compute_expectation_radius(dataframe, column="der", smooth_window=5, min_total_intensity=0, max_index=40):
    if dataframe.empty:
        return np.array([], dtype=float)

    intensities = np.stack(dataframe[column].values)

    if smooth_window is not None and smooth_window > 1:
        smoothed = []
        for row in intensities:
            smoothed_row = (
                pd.Series(row).rolling(window=smooth_window, center=True, min_periods=1).mean().to_numpy()
            )
            smoothed.append(smoothed_row)
        intensities = np.vstack(smoothed)

    if max_index is not None:
        intensities = intensities[:, :max_index]

    indices = np.arange(intensities.shape[1])
    total_intensity = intensities.sum(axis=1)
    weighted_sum = (intensities * indices).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        expectation = np.where(total_intensity >= min_total_intensity, weighted_sum / total_intensity, np.nan)

    return expectation


def summarize_samples(
    base_dir=DEFAULT_DATA_DIR,
    excluded_samples=None,
    cutoff=DEFAULT_CUTOFF,
    max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE,
    bootstrap_sample_size=DEFAULT_BOOTSTRAP_SAMPLE_SIZE,
    bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
    expectation_smooth_window=DEFAULT_EXPECTATION_SMOOTH_WINDOW,
    expectation_min_total_intensity=DEFAULT_EXPECTATION_MIN_TOTAL_INTENSITY,
    expectation_max_index=DEFAULT_EXPECTATION_MAX_INDEX,
    peak_smooth_window=DEFAULT_PEAK_SMOOTH_WINDOW,
    peak_min_index=DEFAULT_PEAK_MIN_INDEX,
    peak_max_index=DEFAULT_PEAK_MAX_INDEX,
):
    excluded_samples = set(excluded_samples or [])
    rows = []
    rng = np.random.default_rng(seed=bootstrap_seed)

    for sample_dir in find_processed_samples(base_dir):
        condition_name = sample_dir.parent.name
        sub_condition = sample_dir.name
        sample_id = f"{condition_name}_{sub_condition}"
        if sample_id in excluded_samples:
            continue

        dataframe = load_sample_dataframe(
            sample_dir,
            cutoff=cutoff,
            max_cluster_size=max_cluster_size,
        )
        peak_radii = detect_peak_radii(
            dataframe,
            smooth_window=peak_smooth_window,
            min_index=peak_min_index,
            max_index=peak_max_index,
        )
        expectation_radius = compute_expectation_radius(
            dataframe,
            smooth_window=expectation_smooth_window,
            min_total_intensity=expectation_min_total_intensity,
            max_index=expectation_max_index,
        )
        if len(expectation_radius):
            bootstrapped_mean_exp_radius = float(
                np.nanmean(rng.choice(expectation_radius, size=bootstrap_sample_size, replace=True))
            )
            mean_expectation_radius = float(np.nanmean(expectation_radius))
        else:
            bootstrapped_mean_exp_radius = np.nan
            mean_expectation_radius = np.nan

        rows.append(
            {
                "condition_name": sample_id,
                "condition": condition_name,
                "sub_condition": sub_condition,
                "n_pores": len(dataframe),
                "mean_peak_radius": float(np.nanmean(peak_radii)) if len(peak_radii) else np.nan,
                "std_peak_radius": float(np.nanstd(peak_radii)) if len(peak_radii) else np.nan,
                "mean_expectation_radius": mean_expectation_radius,
                "bootstrapped_mean_exp_radius": bootstrapped_mean_exp_radius,
                "peak_radii": peak_radii.tolist(),
                "expectation_radius": expectation_radius.tolist(),
            }
        )

    return pd.DataFrame(rows)


def summarize_delaunay_radius_relationship(
    base_dir=DEFAULT_DATA_DIR,
    excluded_samples=None,
    cutoff=DEFAULT_CUTOFF,
    max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE,
    bootstrap_sample_size=DEFAULT_BOOTSTRAP_SAMPLE_SIZE,
    bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
    min_points_per_tile=DEFAULT_MIN_POINTS_PER_TILE,
    expectation_smooth_window=DEFAULT_EXPECTATION_SMOOTH_WINDOW,
    expectation_min_total_intensity=DEFAULT_EXPECTATION_MIN_TOTAL_INTENSITY,
    expectation_max_index=DEFAULT_EXPECTATION_MAX_INDEX,
    peak_smooth_window=DEFAULT_PEAK_SMOOTH_WINDOW,
    peak_min_index=DEFAULT_PEAK_MIN_INDEX,
    peak_max_index=DEFAULT_PEAK_MAX_INDEX,
):
    summary_df = summarize_samples(
        base_dir=base_dir,
        excluded_samples=excluded_samples,
        cutoff=cutoff,
        max_cluster_size=max_cluster_size,
        bootstrap_sample_size=bootstrap_sample_size,
        bootstrap_seed=bootstrap_seed,
        expectation_smooth_window=expectation_smooth_window,
        expectation_min_total_intensity=expectation_min_total_intensity,
        expectation_max_index=expectation_max_index,
        peak_smooth_window=peak_smooth_window,
        peak_min_index=peak_min_index,
        peak_max_index=peak_max_index,
    )

    excluded_samples = set(excluded_samples or [])
    sample_rows = []
    tile_rows = []

    for sample_dir in find_processed_samples(base_dir):
        condition_name = sample_dir.parent.name
        sub_condition = sample_dir.name
        sample_id = f"{condition_name}_{sub_condition}"
        if sample_id in excluded_samples:
            continue

        dataframe = load_sample_dataframe(
            sample_dir,
            cutoff=cutoff,
            max_cluster_size=max_cluster_size,
        ).copy()
        expectation_radius = compute_expectation_radius(
            dataframe,
            smooth_window=expectation_smooth_window,
            min_total_intensity=expectation_min_total_intensity,
            max_index=expectation_max_index,
        )
        peak_radii = detect_peak_radii(
            dataframe,
            smooth_window=peak_smooth_window,
            min_index=peak_min_index,
            max_index=peak_max_index,
        )
        dataframe["expectation_radius"] = expectation_radius
        dataframe["peak_radius"] = peak_radii

        weighted_sum = 0.0
        weighted_sum_std = 0.0
        datapoints = 0
        tiles_used = 0

        for tile, group in dataframe.groupby("Tile"):
            points = (
                group[["cX", "cY"]]
                .apply(pd.to_numeric, errors="coerce")
                .dropna()
                .to_numpy(dtype=float)
            )
            if len(points) < min_points_per_tile:
                continue

            edge_lengths = _delaunay_edge_lengths(points)
            if len(edge_lengths) == 0:
                continue

            tile_median_distance = float(np.nanmedian(edge_lengths))
            tile_distance_std = float(np.nanstd(edge_lengths))
            group_expectation = group["expectation_radius"].to_numpy(dtype=float)
            group_peak = group["peak_radius"].to_numpy(dtype=float)

            tile_rows.append(
                {
                    "condition_name": sample_id,
                    "condition": condition_name,
                    "sub_condition": sub_condition,
                    "tile": tile,
                    "tile_n_pores": int(len(points)),
                    "tile_npc_dist": tile_median_distance,
                    "tile_npc_dist_std": tile_distance_std,
                    "tile_mean_expectation_radius": float(np.nanmean(group_expectation)),
                    "tile_mean_peak_radius": float(np.nanmean(group_peak)) if len(group_peak) else np.nan,
                }
            )

            weighted_sum += tile_median_distance * len(points)
            weighted_sum_std += tile_distance_std * len(points)
            datapoints += len(points)
            tiles_used += 1

        sample_rows.append(
            {
                "condition_name": sample_id,
                "condition": condition_name,
                "sub_condition": sub_condition,
                "NPC_dist": weighted_sum / datapoints if datapoints else np.nan,
                "NPC_dist_var": weighted_sum_std / datapoints if datapoints else np.nan,
                "n_tiles_used_for_npc_dist": tiles_used,
            }
        )

    delaunay_df = pd.DataFrame(sample_rows)
    tile_df = pd.DataFrame(tile_rows)
    summary_with_delaunay = summary_df.merge(
        delaunay_df,
        on=["condition_name", "condition", "sub_condition"],
        how="left",
    )

    return summary_with_delaunay, tile_df


def summarize_pore_intensity_radius_relationship(
    base_dir=DEFAULT_DATA_DIR,
    excluded_samples=None,
    cutoff=DEFAULT_CUTOFF,
    max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE,
    expectation_smooth_window=DEFAULT_EXPECTATION_SMOOTH_WINDOW,
    expectation_min_total_intensity=DEFAULT_EXPECTATION_MIN_TOTAL_INTENSITY,
    expectation_max_index=DEFAULT_EXPECTATION_MAX_INDEX,
    peak_smooth_window=DEFAULT_PEAK_SMOOTH_WINDOW,
    peak_min_index=DEFAULT_PEAK_MIN_INDEX,
    peak_max_index=DEFAULT_PEAK_MAX_INDEX,
    include_raw_metrics=False,
    raw_image_crop_size=50,
    raw_cluster_crop_radius=80,
):
    excluded_samples = set(excluded_samples or [])
    rows = []

    for sample_dir in find_processed_samples(base_dir):
        condition_name = sample_dir.parent.name
        sub_condition = sample_dir.name
        sample_id = f"{condition_name}_{sub_condition}"
        if sample_id in excluded_samples:
            continue

        dataframe = load_sample_dataframe(
            sample_dir,
            cutoff=cutoff,
            max_cluster_size=max_cluster_size,
        ).copy()
        expectation_radius = compute_expectation_radius(
            dataframe,
            smooth_window=expectation_smooth_window,
            min_total_intensity=expectation_min_total_intensity,
            max_index=expectation_max_index,
        )
        peak_radii = detect_peak_radii(
            dataframe,
            smooth_window=peak_smooth_window,
            min_index=peak_min_index,
            max_index=peak_max_index,
        )

        dataframe["expectation_radius"] = expectation_radius
        dataframe["peak_radius"] = peak_radii
        dataframe["total_intensity"] = dataframe["Least_Squares_Center_Intensity"].apply(_final_trace_value)
        dataframe["nonzero_pixel_count"] = dataframe["ClusterPixels"].apply(_count_nonzero_cluster_pixels)
        dataframe["approx_localization_count"] = dataframe["nonzero_pixel_count"].apply(_approx_localization_count)
        if include_raw_metrics:
            image_cache = {}
            raw_intensity_traces = []
            raw_derivatives = []
            for _, raw_row in dataframe.iterrows():
                raw_trace = _raw_center_intensity_trace(
                    raw_row,
                    image_cache=image_cache,
                    crop_size=raw_image_crop_size,
                    cluster_crop_radius=raw_cluster_crop_radius,
                )
                raw_intensity_traces.append(raw_trace)
                if raw_trace is None:
                    raw_derivatives.append(np.full(len(raw_row["Least_Squares_Center_Area"]) - 1, np.nan))
                else:
                    raw_derivatives.append(
                        _calculate_normalized_derivative_from_arrays(
                            raw_trace,
                            raw_row["Least_Squares_Center_Area"],
                        )
                    )

            dataframe["raw_intensity_trace"] = raw_intensity_traces
            dataframe["raw_der"] = raw_derivatives
            dataframe["raw_total_intensity"] = dataframe["raw_intensity_trace"].apply(
                lambda trace: _final_trace_value(trace) if trace is not None else np.nan
            )
            dataframe["raw_expectation_radius"] = compute_expectation_radius(
                dataframe,
                column="raw_der",
                smooth_window=expectation_smooth_window,
                min_total_intensity=expectation_min_total_intensity,
                max_index=expectation_max_index,
            )
            dataframe["raw_peak_radius"] = detect_peak_radii(
                dataframe,
                column="raw_der",
                smooth_window=peak_smooth_window,
                min_index=peak_min_index,
                max_index=peak_max_index,
            )

        for pore_index, row in dataframe.reset_index(drop=True).iterrows():
            row_data = {
                "condition_name": sample_id,
                "condition": condition_name,
                "sub_condition": sub_condition,
                "pore_id": f"{sample_id}_pore_{pore_index:05d}",
                "tile": row.get("Tile", np.nan),
                "total_intensity": float(row["total_intensity"]),
                "nonzero_pixel_count": float(row["nonzero_pixel_count"])
                if pd.notna(row["nonzero_pixel_count"])
                else np.nan,
                "approx_localization_count": float(row["approx_localization_count"])
                if pd.notna(row["approx_localization_count"])
                else np.nan,
                "expectation_radius": float(row["expectation_radius"]) if pd.notna(row["expectation_radius"]) else np.nan,
                "peak_radius": float(row["peak_radius"]) if pd.notna(row["peak_radius"]) else np.nan,
                "least_squares_radius": float(row["Least_Squares_Radius"]) if pd.notna(row["Least_Squares_Radius"]) else np.nan,
                "cluster_size": float(row["ClusterSize"]) if pd.notna(row["ClusterSize"]) else np.nan,
            }
            if include_raw_metrics:
                row_data.update(
                    {
                        "raw_total_intensity": float(row["raw_total_intensity"])
                        if pd.notna(row["raw_total_intensity"])
                        else np.nan,
                        "raw_expectation_radius": float(row["raw_expectation_radius"])
                        if pd.notna(row["raw_expectation_radius"])
                        else np.nan,
                        "raw_peak_radius": float(row["raw_peak_radius"])
                        if pd.notna(row["raw_peak_radius"])
                        else np.nan,
                    }
                )
            rows.append(row_data)

    return pd.DataFrame(rows)


def summarize_condition_average_pore_intensity_radius(
    pore_df,
    intensity_column="total_intensity",
    radius_column="expectation_radius",
):
    required_columns = {"condition", intensity_column, radius_column}
    missing_columns = required_columns.difference(pore_df.columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns for condition-average pore intensity/radius "
            f"summary: {sorted(missing_columns)}"
        )

    summary_df = (
        pore_df.loc[:, ["condition", intensity_column, radius_column]]
        .dropna()
        .groupby("condition", as_index=False)
        .agg(
            n_pores=(intensity_column, "size"),
            sum_intensity=(intensity_column, "sum"),
            mean_intensity=(intensity_column, "mean"),
            std_intensity=(intensity_column, "std"),
            mean_radius=(radius_column, "mean"),
            std_radius=(radius_column, "std"),
        )
    )

    if summary_df.empty:
        raise ValueError("No valid condition-average pore intensity/radius points were available.")

    return summary_df


def summarize_subcondition_average_pore_intensity_radius(
    pore_df,
    intensity_column="total_intensity",
    radius_column="expectation_radius",
):
    required_columns = {"condition_name", "condition", "sub_condition", intensity_column, radius_column}
    missing_columns = required_columns.difference(pore_df.columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns for subcondition-average pore intensity/radius "
            f"summary: {sorted(missing_columns)}"
        )

    summary_df = (
        pore_df.loc[:, ["condition_name", "condition", "sub_condition", intensity_column, radius_column]]
        .dropna()
        .groupby(["condition_name", "condition", "sub_condition"], as_index=False)
        .agg(
            n_pores=(intensity_column, "size"),
            sum_intensity=(intensity_column, "sum"),
            mean_intensity=(intensity_column, "mean"),
            std_intensity=(intensity_column, "std"),
            mean_radius=(radius_column, "mean"),
            std_radius=(radius_column, "std"),
        )
    )

    if summary_df.empty:
        raise ValueError("No valid subcondition-average pore intensity/radius points were available.")

    return summary_df


def summarize_neighbor_group_delaunay_radius_relationship(
    base_dir=DEFAULT_DATA_DIR,
    excluded_samples=None,
    cutoff=DEFAULT_CUTOFF,
    max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE,
    group_size=10,
    expectation_smooth_window=DEFAULT_EXPECTATION_SMOOTH_WINDOW,
    expectation_min_total_intensity=DEFAULT_EXPECTATION_MIN_TOTAL_INTENSITY,
    expectation_max_index=DEFAULT_EXPECTATION_MAX_INDEX,
    peak_smooth_window=DEFAULT_PEAK_SMOOTH_WINDOW,
    peak_min_index=DEFAULT_PEAK_MIN_INDEX,
    peak_max_index=DEFAULT_PEAK_MAX_INDEX,
):
    excluded_samples = set(excluded_samples or [])
    rows = []

    for sample_dir in find_processed_samples(base_dir):
        condition_name = sample_dir.parent.name
        sub_condition = sample_dir.name
        sample_id = f"{condition_name}_{sub_condition}"
        if sample_id in excluded_samples:
            continue

        dataframe = load_sample_dataframe(
            sample_dir,
            cutoff=cutoff,
            max_cluster_size=max_cluster_size,
        ).copy()
        expectation_radius = compute_expectation_radius(
            dataframe,
            smooth_window=expectation_smooth_window,
            min_total_intensity=expectation_min_total_intensity,
            max_index=expectation_max_index,
        )
        peak_radii = detect_peak_radii(
            dataframe,
            smooth_window=peak_smooth_window,
            min_index=peak_min_index,
            max_index=peak_max_index,
        )
        dataframe["expectation_radius"] = expectation_radius
        dataframe["peak_radius"] = peak_radii

        numeric_coords = dataframe[["cX", "cY"]].apply(pd.to_numeric, errors="coerce")
        valid_mask = (
            numeric_coords.notna().all(axis=1)
            & np.isfinite(dataframe["expectation_radius"].to_numpy(dtype=float))
        )
        valid_df = dataframe.loc[valid_mask].copy()
        if len(valid_df) < group_size:
            continue

        points = valid_df[["cX", "cY"]].to_numpy(dtype=float)
        group_indices = _greedy_neighbor_groups(points, group_size=group_size)

        for group_number, group_index_array in enumerate(group_indices, start=1):
            group = valid_df.iloc[group_index_array].copy()
            group_points = group[["cX", "cY"]].to_numpy(dtype=float)
            edge_lengths = _delaunay_edge_lengths(group_points)
            if len(edge_lengths) == 0:
                continue

            rows.append(
                {
                    "condition_name": sample_id,
                    "condition": condition_name,
                    "sub_condition": sub_condition,
                    "group_id": f"{sample_id}_neighbors_{group_number:03d}",
                    "group_size": int(len(group)),
                    "group_npc_dist": float(np.nanmedian(edge_lengths)),
                    "group_npc_dist_std": float(np.nanstd(edge_lengths)),
                    "group_mean_expectation_radius": float(np.nanmean(group["expectation_radius"])),
                    "group_mean_peak_radius": float(np.nanmean(group["peak_radius"])),
                }
            )

    return pd.DataFrame(rows)


def _normalize_delaunay_balance_mode(balance_mode):
    normalized = str(balance_mode or "random").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "random": "random",
        "tertile_by_diameter": "tertile_by_diameter",
        "diameter_tertiles": "tertile_by_diameter",
        "tertiles_by_diameter": "tertile_by_diameter",
        "tertile_by_radius": "tertile_by_diameter",
        "radius_tertiles": "tertile_by_diameter",
        "tertile_by_distance": "tertile_by_distance",
        "distance_tertiles": "tertile_by_distance",
        "tertiles_by_distance": "tertile_by_distance",
    }
    if normalized not in aliases:
        raise ValueError(
            "Unsupported Delaunay balance mode: "
            f"{balance_mode}. Expected one of: random, tertile_by_diameter, tertile_by_distance."
        )
    return aliases[normalized]


def _resolve_tertile_target_count(requested_count, available_count, strict, condition_name, balance_mode):
    if requested_count <= 0:
        raise ValueError("The requested tertile-balanced group count must be positive.")

    if strict:
        if available_count < requested_count:
            raise ValueError(
                f"{condition_name} has only {available_count} groups, which is fewer than the requested "
                f"{requested_count} for {balance_mode}."
            )
        if requested_count % 3 != 0:
            raise ValueError(
                f"{balance_mode} requires groups_per_subcondition to be divisible by 3. "
                f"Received {requested_count}."
            )
        return requested_count

    adjusted_count = min(int(requested_count), int(available_count))
    adjusted_count -= adjusted_count % 3
    if adjusted_count <= 0:
        raise ValueError(
            f"{condition_name} does not have enough groups for {balance_mode}. "
            f"Available groups: {available_count}."
        )
    return adjusted_count


def _sample_neighbor_groups_from_tertiles(subset, target_count, sort_column, random_seed):
    if target_count % 3 != 0:
        raise ValueError(
            f"Tertile-balanced sampling requires a target count divisible by 3. Received {target_count}."
        )

    working = subset.dropna(subset=[sort_column]).sort_values([sort_column, "group_id"]).reset_index()
    if len(working) < target_count:
        raise ValueError(
            f"Not enough groups with finite {sort_column} values to sample {target_count} tertile-balanced groups."
        )

    working["_balance_tertile_index"] = np.minimum((np.arange(len(working)) * 3) // len(working), 2).astype(int)
    per_tertile_target = target_count // 3

    tertile_counts = working["_balance_tertile_index"].value_counts().to_dict()
    too_small = [
        tertile_index
        for tertile_index in range(3)
        if int(tertile_counts.get(tertile_index, 0)) < per_tertile_target
    ]
    if too_small:
        raise ValueError(
            "Could not draw the requested tertile-balanced sample because at least one tertile "
            f"contains fewer than {per_tertile_target} groups."
        )

    label_map = {0: "low", 1: "middle", 2: "high"}
    sampled_parts = []
    for tertile_index in range(3):
        tertile_df = working.loc[working["_balance_tertile_index"] == tertile_index].copy()
        sampled_tertile = tertile_df.sample(
            n=per_tertile_target,
            random_state=random_seed + tertile_index,
        ).copy()
        sampled_tertile["balance_tertile_index"] = tertile_index + 1
        sampled_tertile["balance_tertile_label"] = label_map[tertile_index]
        sampled_parts.append(sampled_tertile)

    sampled = pd.concat(sampled_parts, ignore_index=True)
    sampled = sampled.sort_values("index").reset_index(drop=True)
    selected = subset.loc[sampled["index"]].copy()
    selected["balance_tertile_index"] = sampled["balance_tertile_index"].to_numpy()
    selected["balance_tertile_label"] = sampled["balance_tertile_label"].to_numpy()
    return selected


def balance_neighbor_groups_per_subcondition(
    group_df,
    n_groups_per_subcondition=None,
    random_seed=0,
    strict=False,
    balance_mode="random",
):
    if group_df.empty:
        raise ValueError("group_df is empty; there are no neighbor groups to balance.")

    normalized_balance_mode = _normalize_delaunay_balance_mode(balance_mode)
    counts = group_df.groupby("condition_name").size()
    if counts.empty:
        raise ValueError("No subconditions were found in group_df.")

    if n_groups_per_subcondition is None:
        requested_count = int(counts.min())
        target_per_subcondition = {name: requested_count for name in counts.index}
        balancing_mode = "equal_minimum"
    else:
        requested_count = int(n_groups_per_subcondition)
        if requested_count <= 0:
            raise ValueError("n_groups_per_subcondition must be positive.")
        if strict:
            too_small = counts[counts < requested_count]
            if not too_small.empty:
                raise ValueError(
                    "Some subconditions do not contain enough neighbor groups for the requested balance: "
                    + ", ".join(f"{name} ({count})" for name, count in too_small.items())
                )
            target_per_subcondition = {name: requested_count for name in counts.index}
            balancing_mode = "strict_requested"
        else:
            target_per_subcondition = {
                name: min(requested_count, int(counts[name]))
                for name in counts.index
            }
            balancing_mode = "cap_to_available"

    balanced_parts = []
    for offset, condition_name in enumerate(sorted(counts.index)):
        subset = group_df.loc[group_df["condition_name"] == condition_name]
        target_count = target_per_subcondition[condition_name]
        if normalized_balance_mode == "random":
            sampled = subset.sample(n=target_count, random_state=random_seed + offset).copy()
            sampled["balance_tertile_index"] = np.nan
            sampled["balance_tertile_label"] = ""
            balance_sort_column = ""
        else:
            if normalized_balance_mode == "tertile_by_diameter":
                balance_sort_column = "group_mean_expectation_radius"
            else:
                balance_sort_column = "group_npc_dist"

            target_count = _resolve_tertile_target_count(
                requested_count=target_count,
                available_count=int(subset[balance_sort_column].notna().sum()),
                strict=strict,
                condition_name=condition_name,
                balance_mode=normalized_balance_mode,
            )
            sampled = _sample_neighbor_groups_from_tertiles(
                subset,
                target_count=target_count,
                sort_column=balance_sort_column,
                random_seed=random_seed + offset * 10,
            )

        sampled["requested_groups_per_subcondition"] = requested_count
        sampled["used_groups_per_subcondition"] = target_count
        sampled["available_groups_per_subcondition"] = int(counts[condition_name])
        sampled["balancing_mode"] = balancing_mode
        sampled["balancing_selection_mode"] = normalized_balance_mode
        sampled["balancing_sort_column"] = balance_sort_column
        balanced_parts.append(sampled)

    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    balanced_df = balanced_df.sort_values(["condition", "condition_name", "group_id"]).reset_index(drop=True)
    return balanced_df


def _significance_marker(p_value):
    if pd.isna(p_value):
        return "ns"
    if p_value <= 0.001 or np.isclose(p_value, 0.001):
        return "***"
    if p_value <= 0.01 or np.isclose(p_value, 0.01):
        return "**"
    if p_value <= 0.05 or np.isclose(p_value, 0.05):
        return "*"
    return "ns"


def pairwise_p_values(
    summary_df,
    value_column="bootstrapped_mean_exp_radius",
    stat_test=DEFAULT_STAT_TEST,
    condition_order=None,
    condition_labels=None,
):
    normalized_stat_test = _normalize_stat_test(stat_test)
    condition_order = _resolve_condition_order(summary_df, condition_order=condition_order)
    pairs = list(itertools.combinations(condition_order, 2))
    results = []

    for condition_a, condition_b in pairs:
        values_a = summary_df.loc[summary_df["condition"] == condition_a, value_column]
        values_b = summary_df.loc[summary_df["condition"] == condition_b, value_column]
        p_value, normalized_stat_test, alternative = _compute_pairwise_p_value(
            values_a,
            values_b,
            normalized_stat_test,
        )
        results.append(
            {
                "condition_a": condition_a,
                "condition_b": condition_b,
                "label_a": _resolve_condition_label(condition_a, condition_labels=condition_labels),
                "label_b": _resolve_condition_label(condition_b, condition_labels=condition_labels),
                "stat_test": normalized_stat_test,
                "alternative": alternative,
                "p_value": float(p_value),
                "marker": _significance_marker(p_value),
            }
        )

    return pd.DataFrame(results)


def plot_condition_radii(
    summary_df,
    output_path,
    value_column="bootstrapped_mean_exp_radius",
    stat_test=DEFAULT_STAT_TEST,
    condition_order=None,
    condition_labels=None,
    violin_colors=None,
    point_colors=None,
    y_label="Mean NPC radius (nm)",
    y_limits=None,
    figure_size=(6, 6),
):
    if summary_df.empty:
        raise ValueError("No processed samples were found for plotting.")

    summary_df = summary_df.copy()
    condition_order = _resolve_condition_order(summary_df, condition_order=condition_order)
    violin_palette = _resolve_palette(condition_order, custom_palette=violin_colors, fallback_palette=VIOLIN_COLORS)
    point_palette = _resolve_palette(condition_order, custom_palette=point_colors, fallback_palette=POINT_COLORS)

    plt.figure(figsize=figure_size)
    sns.violinplot(
        data=summary_df,
        x="condition",
        y=value_column,
        hue="condition",
        order=condition_order,
        palette=violin_palette,
        inner=None,
        legend=False,
    )
    sns.stripplot(
        data=summary_df,
        x="condition",
        y=value_column,
        hue="condition",
        order=condition_order,
        palette=point_palette,
        jitter=0.15,
        size=7,
        legend=False,
    )
    sns.despine(top=True, right=True)

    means = summary_df.groupby("condition")[value_column].mean()
    stds = summary_df.groupby("condition")[value_column].std()
    for condition in condition_order:
        plt.errorbar(
            condition,
            means[condition],
            yerr=stds[condition],
            fmt="o",
            color="black",
            capsize=5,
            markerfacecolor="white",
            markeredgewidth=1.5,
            zorder=10,
        )

    pairwise_df = pairwise_p_values(
        summary_df,
        value_column=value_column,
        stat_test=stat_test,
        condition_order=condition_order,
        condition_labels=condition_labels,
    )
    y_max = summary_df[value_column].max()
    y_min = summary_df[value_column].min()
    y_range = max(y_max - y_min, 1)
    height = 0.08 * y_range
    current_y = y_max + 0.2 * y_range

    for row in pairwise_df.itertuples(index=False):
        index_a = condition_order.index(row.condition_a)
        index_b = condition_order.index(row.condition_b)
        plt.plot(
            [index_a, index_a, index_b, index_b],
            [current_y, current_y + height, current_y + height, current_y],
            lw=1.5,
            c="k",
        )
        plt.text(
            (index_a + index_b) * 0.5,
            current_y + height,
            f"{row.marker} (p={row.p_value:.3f})",
            ha="center",
            va="bottom",
            color="k",
            fontsize=11,
        )
        current_y += height + 0.08 * y_range

    plt.xticks(
        ticks=range(len(condition_order)),
        labels=[_resolve_condition_label(condition, condition_labels=condition_labels) for condition in condition_order],
        fontsize=14,
    )
    plt.yticks(fontsize=14)
    plt.xlabel("")
    plt.ylabel(y_label, fontsize=14)
    if y_limits is not None:
        plt.ylim(y_limits)
    elif value_column == "bootstrapped_mean_exp_radius":
        plt.ylim([21, 27])
    plt.tight_layout()
    _save_current_figure(output_path)

    return pairwise_df


def _plot_delaunay_relationship(
    dataframe,
    output_path,
    x_column,
    y_column,
    point_size,
    title=None,
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
):
    plot_df = dataframe.loc[:, ["condition", x_column, y_column]].dropna().copy()
    if plot_df.empty:
        raise ValueError("No valid Delaunay/radius points were available for plotting.")

    _, regression, positive_corr_p_value, stats_df = _linear_regression_details(plot_df, x_column, y_column)

    plt.figure(figsize=(6, 6))
    axis = plt.gca()
    legend_handles = _plot_condition_scatter(
        axis,
        plot_df,
        x_column,
        y_column,
        point_size=point_size,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
    )

    if len(plot_df) >= 2 and plot_df[x_column].nunique() >= 2:
        regression = linregress(plot_df[x_column], plot_df[y_column])
        x_fit = np.linspace(plot_df[x_column].min(), plot_df[x_column].max(), 200)
        y_fit = regression.intercept + regression.slope * x_fit
        axis.plot(x_fit, y_fit, color="black", linestyle="-", linewidth=1.5, zorder=2)
    else:
        regression = None

    axis.set_xlabel("NPC distance (nm)", fontsize=14)
    axis.set_ylabel("Mean NPC radius (nm)", fontsize=14)
    if title:
        axis.set_title(title, fontsize=14)
    axis.tick_params(axis="both", labelsize=14)
    sns.despine(top=True, right=True)
    if legend_handles:
        axis.legend(handles=legend_handles, title=legend_title, fontsize=11, title_fontsize=12, loc="upper left")

    if x_limits is not None:
        axis.set_xlim(x_limits)
    elif x_column == "NPC_dist":
        axis.set_xlim([250, 600])
    else:
        _set_axis_limits(axis, plot_df[x_column])

    if y_limits is not None:
        axis.set_ylim(y_limits)
    elif y_column in {"bootstrapped_mean_exp_radius", "tile_mean_expectation_radius"}:
        axis.set_ylim([21, 27])
    else:
        y_values = plot_df[y_column].to_numpy(dtype=float)
        y_values = y_values[np.isfinite(y_values)]
        if len(y_values):
            lower = y_values.min()
            upper = y_values.max()
            padding = max((upper - lower) * 0.08, 1e-6)
            axis.set_ylim(lower - padding, upper + padding)

    stats_lines = [f"n = {len(plot_df)}"]
    if regression is not None:
        stats_lines.extend(
            [
                f"r = {regression.rvalue:.3f}",
                f"R^2 = {regression.rvalue ** 2:.3f}",
                f"two-sided p = {_format_scientific(regression.pvalue)}",
                f"positive-corr p = {_format_scientific(positive_corr_p_value)}",
            ]
        )
    axis.text(
        0.98,
        0.02,
        "\n".join(stats_lines),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()
    _save_current_figure(output_path)

    return stats_df


def plot_delaunay_distance_vs_radius(
    summary_df,
    output_path,
    distance_column="NPC_dist",
    value_column="bootstrapped_mean_exp_radius",
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
):
    return _plot_delaunay_relationship(
        summary_df,
        output_path,
        x_column=distance_column,
        y_column=value_column,
        point_size=60,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
        legend_title=legend_title,
        x_limits=x_limits,
        y_limits=y_limits,
    )


def plot_tile_delaunay_distance_vs_radius(
    tile_df,
    output_path,
    distance_column="tile_npc_dist",
    value_column="tile_mean_expectation_radius",
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
):
    return _plot_delaunay_relationship(
        tile_df,
        output_path,
        x_column=distance_column,
        y_column=value_column,
        point_size=22,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
        legend_title=legend_title,
        x_limits=x_limits,
        y_limits=y_limits,
    )


def plot_neighbor_group_delaunay_distance_vs_radius(
    group_df,
    output_path,
    distance_column="group_npc_dist",
    value_column="group_mean_expectation_radius",
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
):
    return _plot_delaunay_relationship(
        group_df,
        output_path,
        x_column=distance_column,
        y_column=value_column,
        point_size=22,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
        legend_title=legend_title,
        x_limits=x_limits,
        y_limits=y_limits,
    )


def plot_pore_total_intensity_vs_radius(
    pore_df,
    output_path,
    intensity_column="total_intensity",
    radius_column="expectation_radius",
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
    x_label="Total pore intensity (a.u.)",
    y_label="Calculated opening radius (nm)",
    show_slope_in_annotation=False,
    show_positive_corr_p=True,
):
    plot_df = pore_df.loc[:, ["condition", intensity_column, radius_column]].dropna().copy()
    if plot_df.empty:
        raise ValueError("No valid pore intensity/radius points were available for plotting.")

    _, regression, positive_corr_p_value, stats_df = _linear_regression_details(
        plot_df,
        intensity_column,
        radius_column,
    )

    plt.figure(figsize=(6, 6))
    axis = plt.gca()
    legend_handles = _plot_condition_scatter(
        axis,
        plot_df,
        intensity_column,
        radius_column,
        point_size=16,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
        alpha=0.75,
    )

    if regression is not None:
        x_fit = np.linspace(plot_df[intensity_column].min(), plot_df[intensity_column].max(), 200)
        y_fit = regression.intercept + regression.slope * x_fit
        axis.plot(x_fit, y_fit, color="black", linestyle="-", linewidth=1.5, zorder=2)

    axis.set_xlabel(x_label, fontsize=14)
    axis.set_ylabel(y_label, fontsize=14)
    axis.tick_params(axis="both", labelsize=14)
    sns.despine(top=True, right=True)
    if legend_handles:
        axis.legend(handles=legend_handles, title=legend_title, fontsize=11, title_fontsize=12, loc="upper left")

    if x_limits is not None:
        axis.set_xlim(x_limits)
    else:
        _set_axis_limits(axis, plot_df[intensity_column])

    if y_limits is not None:
        axis.set_ylim(y_limits)
    elif radius_column in {"expectation_radius", "peak_radius"}:
        axis.set_ylim([21, 27])
    else:
        y_values = plot_df[radius_column].to_numpy(dtype=float)
        y_values = y_values[np.isfinite(y_values)]
        if len(y_values):
            lower = y_values.min()
            upper = y_values.max()
            padding = max((upper - lower) * 0.08, 1e-6)
            axis.set_ylim(lower - padding, upper + padding)

    stats_lines = _regression_annotation_lines(
        regression,
        len(plot_df),
        positive_corr_p_value=positive_corr_p_value,
        include_slope=show_slope_in_annotation,
        include_positive_corr_p=show_positive_corr_p,
    )
    axis.text(
        0.98,
        0.02,
        "\n".join(stats_lines),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()
    _save_current_figure(output_path)

    return stats_df


def plot_condition_average_pore_intensity_vs_radius(
    condition_df,
    output_path,
    intensity_column="mean_intensity",
    radius_column="mean_radius",
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
    x_label="Condition-averaged total pore intensity (a.u.)",
    y_label="Condition-averaged opening radius (nm)",
    show_slope_in_annotation=False,
    show_positive_corr_p=True,
):
    plot_df = condition_df.loc[:, ["condition", intensity_column, radius_column]].dropna().copy()
    if plot_df.empty:
        raise ValueError(
            "No valid condition-average pore intensity/radius points were available for plotting."
        )

    _, regression, positive_corr_p_value, stats_df = _linear_regression_details(
        plot_df,
        intensity_column,
        radius_column,
    )
    if len(plot_df) < 3:
        regression = None
        positive_corr_p_value = np.nan
        stats_df.loc[
            :,
            [
                "slope",
                "intercept",
                "r_value",
                "r_squared",
                "p_value",
                "positive_correlation_p_value",
                "stderr",
            ],
        ] = np.nan

    plt.figure(figsize=(6, 6))
    axis = plt.gca()
    legend_handles = _plot_condition_scatter(
        axis,
        plot_df,
        intensity_column,
        radius_column,
        point_size=90,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
        alpha=1.0,
    )

    if regression is not None:
        x_fit = np.linspace(plot_df[intensity_column].min(), plot_df[intensity_column].max(), 200)
        y_fit = regression.intercept + regression.slope * x_fit
        axis.plot(x_fit, y_fit, color="black", linestyle="-", linewidth=1.5, zorder=2)

    axis.set_xlabel(x_label, fontsize=14)
    axis.set_ylabel(y_label, fontsize=14)
    axis.tick_params(axis="both", labelsize=14)
    sns.despine(top=True, right=True)
    if legend_handles:
        axis.legend(handles=legend_handles, title=legend_title, fontsize=11, title_fontsize=12, loc="upper left")

    if x_limits is not None:
        axis.set_xlim(x_limits)
    else:
        _set_axis_limits(axis, plot_df[intensity_column])

    if y_limits is not None:
        axis.set_ylim(y_limits)
    else:
        y_values = plot_df[radius_column].to_numpy(dtype=float)
        y_values = y_values[np.isfinite(y_values)]
        if len(y_values):
            lower = y_values.min()
            upper = y_values.max()
            padding = max((upper - lower) * 0.08, 1e-6)
            axis.set_ylim(lower - padding, upper + padding)

    stats_lines = _regression_annotation_lines(
        regression,
        len(plot_df),
        positive_corr_p_value=positive_corr_p_value,
        include_slope=show_slope_in_annotation,
        include_positive_corr_p=show_positive_corr_p,
    )
    axis.text(
        0.98,
        0.02,
        "\n".join(stats_lines),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()
    _save_current_figure(output_path)

    return stats_df


def plot_subcondition_average_pore_intensity_vs_radius(
    subcondition_df,
    output_path,
    intensity_column="mean_intensity",
    radius_column="mean_radius",
    condition_order=None,
    condition_labels=None,
    point_colors=None,
    legend_title="Condition",
    x_limits=None,
    y_limits=None,
    x_label="Subcondition-averaged total pore intensity (a.u.)",
    y_label="Subcondition-averaged opening radius (nm)",
    show_slope_in_annotation=False,
    show_positive_corr_p=True,
):
    plot_df = subcondition_df.loc[:, ["condition", intensity_column, radius_column]].dropna().copy()
    if plot_df.empty:
        raise ValueError(
            "No valid subcondition-average pore intensity/radius points were available for plotting."
        )

    _, regression, positive_corr_p_value, stats_df = _linear_regression_details(
        plot_df,
        intensity_column,
        radius_column,
    )
    if len(plot_df) < 3:
        regression = None
        positive_corr_p_value = np.nan
        stats_df.loc[
            :,
            [
                "slope",
                "intercept",
                "r_value",
                "r_squared",
                "p_value",
                "positive_correlation_p_value",
                "stderr",
            ],
        ] = np.nan

    plt.figure(figsize=(6, 6))
    axis = plt.gca()
    legend_handles = _plot_condition_scatter(
        axis,
        plot_df,
        intensity_column,
        radius_column,
        point_size=60,
        condition_order=condition_order,
        condition_labels=condition_labels,
        point_colors=point_colors,
        alpha=1.0,
    )

    if regression is not None:
        x_fit = np.linspace(plot_df[intensity_column].min(), plot_df[intensity_column].max(), 200)
        y_fit = regression.intercept + regression.slope * x_fit
        axis.plot(x_fit, y_fit, color="black", linestyle="-", linewidth=1.5, zorder=2)

    axis.set_xlabel(x_label, fontsize=14)
    axis.set_ylabel(y_label, fontsize=14)
    axis.tick_params(axis="both", labelsize=14)
    sns.despine(top=True, right=True)
    if legend_handles:
        axis.legend(handles=legend_handles, title=legend_title, fontsize=11, title_fontsize=12, loc="upper left")

    if x_limits is not None:
        axis.set_xlim(x_limits)
    else:
        _set_axis_limits(axis, plot_df[intensity_column])

    if y_limits is not None:
        axis.set_ylim(y_limits)
    else:
        y_values = plot_df[radius_column].to_numpy(dtype=float)
        y_values = y_values[np.isfinite(y_values)]
        if len(y_values):
            lower = y_values.min()
            upper = y_values.max()
            padding = max((upper - lower) * 0.08, 1e-6)
            axis.set_ylim(lower - padding, upper + padding)

    stats_lines = _regression_annotation_lines(
        regression,
        len(plot_df),
        positive_corr_p_value=positive_corr_p_value,
        include_slope=show_slope_in_annotation,
        include_positive_corr_p=show_positive_corr_p,
    )
    axis.text(
        0.98,
        0.02,
        "\n".join(stats_lines),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()
    _save_current_figure(output_path)

    return stats_df
