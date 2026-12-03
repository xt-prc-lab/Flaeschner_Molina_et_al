"""Helpers for combined multi-experiment Fig3 overview plots.

This module is used by the multi-experiment notebook where all settings are
defined explicitly in the notebook itself. The helper only executes the
requested analysis and draws subplots from the supplied configuration.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde, linregress

from fig3_workflow import (
    balance_neighbor_groups_per_subcondition,
    compute_expectation_radius,
    detect_peak_radii,
    find_processed_samples,
    load_sample_dataframe,
    pairwise_p_values,
    summarize_neighbor_group_delaunay_radius_relationship,
    summarize_samples,
)


DELAUNAY_AXIS_LABELS = {
    "group_npc_dist": "NPC distance (nm)",
    "group_npc_dist_std": "NPC distance SD (nm)",
    "group_mean_expectation_radius": "Mean NPC radius (nm)",
    "group_mean_peak_radius": "Mean peak radius (nm)",
}


def _format_scientific(value, digits=2):
    if pd.isna(value):
        return "nan"
    return f"{float(value):.{digits}e}"


def _positive_correlation_p_value(x_values, y_values):
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    finite_mask = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[finite_mask]
    y_values = y_values[finite_mask]
    if len(x_values) < 3:
        return np.nan

    regression = linregress(x_values, y_values)
    if not np.isfinite(regression.rvalue):
        return np.nan
    if regression.rvalue >= 0:
        return regression.pvalue / 2
    return 1 - regression.pvalue / 2


def _resolve_condition_order(dataframe, configured_order):
    available = list(dict.fromkeys(dataframe["condition"].dropna().tolist()))
    if configured_order is None:
        return available
    return [condition for condition in configured_order if condition in available]


def _resolve_label(condition, condition_label_map):
    return condition_label_map.get(condition, condition)


def _require_palette(condition_order, palette_map, palette_name):
    missing = [condition for condition in condition_order if condition not in palette_map]
    if missing:
        raise ValueError(f"Missing {palette_name} entries for conditions: {missing}")
    return {condition: palette_map[condition] for condition in condition_order}


def _neighbor_group_regression_stats(group_df, x_column, y_column):
    plot_df = group_df.loc[:, [x_column, y_column, "condition"]].dropna().copy()
    if plot_df.empty:
        stats_df = pd.DataFrame(
            [
                {
                    "x_column": x_column,
                    "y_column": y_column,
                    "n_points": 0,
                    "slope": np.nan,
                    "intercept": np.nan,
                    "r_value": np.nan,
                    "r_squared": np.nan,
                    "p_value": np.nan,
                    "positive_correlation_p_value": np.nan,
                    "stderr": np.nan,
                }
            ]
        )
        return plot_df, None, stats_df

    positive_corr_p_value = _positive_correlation_p_value(plot_df[x_column], plot_df[y_column])
    if len(plot_df) >= 2 and plot_df[x_column].nunique() >= 2:
        regression = linregress(plot_df[x_column], plot_df[y_column])
    else:
        regression = None

    stats_df = pd.DataFrame(
        [
            {
                "x_column": x_column,
                "y_column": y_column,
                "n_points": int(len(plot_df)),
                "slope": float(regression.slope) if regression is not None else np.nan,
                "intercept": float(regression.intercept) if regression is not None else np.nan,
                "r_value": float(regression.rvalue) if regression is not None else np.nan,
                "r_squared": float(regression.rvalue ** 2) if regression is not None else np.nan,
                "p_value": float(regression.pvalue) if regression is not None else np.nan,
                "positive_correlation_p_value": float(positive_corr_p_value)
                if pd.notna(positive_corr_p_value)
                else np.nan,
                "stderr": float(regression.stderr) if regression is not None else np.nan,
            }
        ]
    )
    return plot_df, regression, stats_df


def _npc_radius_list_column_for_value_column(value_column):
    if "peak" in str(value_column).lower():
        return "peak_radii"
    return "expectation_radius"


def _explode_npc_radius_points(summary_df, value_column):
    list_column = _npc_radius_list_column_for_value_column(value_column)
    if list_column not in summary_df.columns:
        return pd.DataFrame(columns=["condition", "npc_radius"])

    rows = []
    for _, row in summary_df.loc[:, ["condition", list_column]].iterrows():
        values = row[list_column]
        if not isinstance(values, list):
            continue
        for value in values:
            if pd.notna(value):
                rows.append(
                    {
                        "condition": row["condition"],
                        "npc_radius": float(value),
                    }
                )
    return pd.DataFrame(rows)


def _density_shaped_offsets(y_values, half_width, random_seed):
    y_values = np.asarray(y_values, dtype=float)
    if len(y_values) == 0:
        return np.array([], dtype=float)

    if len(y_values) < 3 or np.allclose(y_values, y_values[0]):
        rng = np.random.default_rng(random_seed)
        return rng.uniform(-half_width, half_width, size=len(y_values))

    try:
        density = gaussian_kde(y_values)(y_values)
    except Exception:
        rng = np.random.default_rng(random_seed)
        return rng.uniform(-half_width, half_width, size=len(y_values))

    max_density = float(np.nanmax(density))
    if not np.isfinite(max_density) or max_density <= 0:
        rng = np.random.default_rng(random_seed)
        return rng.uniform(-half_width, half_width, size=len(y_values))

    normalized_widths = np.clip(density / max_density, 0.05, 1.0) * half_width
    rng = np.random.default_rng(random_seed)
    return np.array(
        [rng.uniform(-width, width) for width in normalized_widths],
        dtype=float,
    )


def _plot_density_shaped_npc_points(axis, npc_radius_df, condition_order, palette, figure_settings):
    if npc_radius_df.empty:
        return

    half_width = figure_settings.get("npc_violin_halfwidth", 0.22)
    point_size = figure_settings.get("npc_point_size", 3.0)
    point_alpha = figure_settings.get("npc_point_alpha", 0.22)
    base_seed = int(figure_settings.get("npc_density_seed", 0))

    for condition_index, condition in enumerate(condition_order):
        subset = npc_radius_df.loc[npc_radius_df["condition"] == condition, "npc_radius"].dropna()
        if subset.empty:
            continue

        y_values = subset.to_numpy(dtype=float)
        x_offsets = _density_shaped_offsets(
            y_values,
            half_width=half_width,
            random_seed=base_seed + condition_index,
        )
        x_values = np.full(len(y_values), float(condition_index)) + x_offsets
        axis.scatter(
            x_values,
            y_values,
            s=point_size,
            color=palette[condition],
            alpha=point_alpha,
            linewidths=0,
            zorder=1,
        )


def validate_experiment_configs(experiments):
    required_top_level = {
        "name",
        "base_dir",
        "output_stub",
        "excluded_samples",
        "condition_order",
        "condition_label_map",
        "violin_color_map",
        "violin_point_color_map",
        "delaunay_point_color_map",
        "violin_value_column",
        "violin_stat_test",
        "violin_y_label",
        "violin_y_limits",
        "delaunay_x_limits",
        "delaunay_y_limits",
        "delaunay_legend_title",
        "delaunay_show_positive_corr_p",
        "radius_settings",
        "delaunay_settings",
    }
    required_radius_settings = {
        "cutoff",
        "max_cluster_size",
        "bootstrap_sample_size",
        "bootstrap_seed",
        "expectation_smooth_window",
        "expectation_min_total_intensity",
        "expectation_max_index",
        "peak_smooth_window",
        "peak_min_index",
        "peak_max_index",
    }
    required_delaunay_settings = {
        "cutoff",
        "max_cluster_size",
        "group_size",
        "balance_per_subcondition",
        "groups_per_subcondition",
        "balance_mode",
        "random_seed",
        "strict_balance",
        "x_column",
        "y_column",
        "expectation_smooth_window",
        "expectation_min_total_intensity",
        "expectation_max_index",
        "peak_smooth_window",
        "peak_min_index",
        "peak_max_index",
    }

    for experiment in experiments:
        missing_top = required_top_level.difference(experiment)
        if missing_top:
            raise ValueError(f"Experiment {experiment.get('name', '<unnamed>')} is missing keys: {sorted(missing_top)}")

        base_dir = Path(experiment["base_dir"])
        if not base_dir.exists():
            raise FileNotFoundError(f"BASE_DIR does not exist for {experiment['name']}: {base_dir}")

        missing_radius = required_radius_settings.difference(experiment["radius_settings"])
        if missing_radius:
            raise ValueError(
                f"Experiment {experiment['name']} is missing radius settings: {sorted(missing_radius)}"
            )

        missing_delaunay = required_delaunay_settings.difference(experiment["delaunay_settings"])
        if missing_delaunay:
            raise ValueError(
                f"Experiment {experiment['name']} is missing Delaunay settings: {sorted(missing_delaunay)}"
            )


def summarize_neighbor_groups_explicit(
    *,
    base_dir,
    excluded_samples,
    cutoff,
    max_cluster_size,
    group_size,
    expectation_smooth_window,
    expectation_min_total_intensity,
    expectation_max_index,
    peak_smooth_window,
    peak_min_index,
    peak_max_index,
):
    return summarize_neighbor_group_delaunay_radius_relationship(
        base_dir=base_dir,
        excluded_samples=excluded_samples,
        cutoff=cutoff,
        max_cluster_size=max_cluster_size,
        group_size=group_size,
        expectation_smooth_window=expectation_smooth_window,
        expectation_min_total_intensity=expectation_min_total_intensity,
        expectation_max_index=expectation_max_index,
        peak_smooth_window=peak_smooth_window,
        peak_min_index=peak_min_index,
        peak_max_index=peak_max_index,
    )


def run_experiment_analysis(experiment):
    summary_df = summarize_samples(
        base_dir=experiment["base_dir"],
        excluded_samples=experiment["excluded_samples"],
        cutoff=experiment["radius_settings"]["cutoff"],
        max_cluster_size=experiment["radius_settings"]["max_cluster_size"],
        bootstrap_sample_size=experiment["radius_settings"]["bootstrap_sample_size"],
        bootstrap_seed=experiment["radius_settings"]["bootstrap_seed"],
        expectation_smooth_window=experiment["radius_settings"]["expectation_smooth_window"],
        expectation_min_total_intensity=experiment["radius_settings"]["expectation_min_total_intensity"],
        expectation_max_index=experiment["radius_settings"]["expectation_max_index"],
        peak_smooth_window=experiment["radius_settings"]["peak_smooth_window"],
        peak_min_index=experiment["radius_settings"]["peak_min_index"],
        peak_max_index=experiment["radius_settings"]["peak_max_index"],
    )

    pairwise_df = pairwise_p_values(
        summary_df,
        value_column=experiment["violin_value_column"],
        stat_test=experiment["violin_stat_test"],
        condition_order=experiment["condition_order"],
        condition_labels=experiment["condition_label_map"],
    )

    delaunay_df = summarize_neighbor_groups_explicit(
        base_dir=experiment["base_dir"],
        excluded_samples=experiment["excluded_samples"],
        cutoff=experiment["delaunay_settings"]["cutoff"],
        max_cluster_size=experiment["delaunay_settings"]["max_cluster_size"],
        group_size=experiment["delaunay_settings"]["group_size"],
        expectation_smooth_window=experiment["delaunay_settings"]["expectation_smooth_window"],
        expectation_min_total_intensity=experiment["delaunay_settings"]["expectation_min_total_intensity"],
        expectation_max_index=experiment["delaunay_settings"]["expectation_max_index"],
        peak_smooth_window=experiment["delaunay_settings"]["peak_smooth_window"],
        peak_min_index=experiment["delaunay_settings"]["peak_min_index"],
        peak_max_index=experiment["delaunay_settings"]["peak_max_index"],
    )

    if experiment["delaunay_settings"]["balance_per_subcondition"]:
        delaunay_plot_df = balance_neighbor_groups_per_subcondition(
            delaunay_df,
            n_groups_per_subcondition=experiment["delaunay_settings"]["groups_per_subcondition"],
            random_seed=experiment["delaunay_settings"]["random_seed"],
            strict=experiment["delaunay_settings"]["strict_balance"],
            balance_mode=experiment["delaunay_settings"]["balance_mode"],
        )
    else:
        delaunay_plot_df = delaunay_df.copy()

    _, _, delaunay_stats_df = _neighbor_group_regression_stats(
        delaunay_plot_df,
        experiment["delaunay_settings"]["x_column"],
        experiment["delaunay_settings"]["y_column"],
    )

    return {
        "summary_df": summary_df,
        "pairwise_df": pairwise_df,
        "delaunay_raw_df": delaunay_df,
        "delaunay_plot_df": delaunay_plot_df,
        "delaunay_stats_df": delaunay_stats_df,
    }


def plot_violin_panel(axis, summary_df, pairwise_df, experiment, figure_settings):
    condition_order = _resolve_condition_order(summary_df, experiment["condition_order"])
    violin_palette = _require_palette(condition_order, experiment["violin_color_map"], "violin colors")
    point_palette = _require_palette(condition_order, experiment["violin_point_color_map"], "violin point colors")
    value_column = experiment["violin_value_column"]
    npc_radius_df = _explode_npc_radius_points(summary_df, value_column)

    if not npc_radius_df.empty:
        _plot_density_shaped_npc_points(
            axis,
            npc_radius_df,
            condition_order,
            violin_palette,
            figure_settings,
        )

    sns.stripplot(
        data=summary_df,
        x="condition",
        y=value_column,
        hue="condition",
        order=condition_order,
        palette=point_palette,
        jitter=figure_settings.get("nucleus_point_jitter", figure_settings["violin_jitter"]),
        size=figure_settings.get("nucleus_point_size", figure_settings["violin_point_size"] + 1.5),
        alpha=figure_settings.get("nucleus_point_alpha", 0.95),
        legend=False,
        ax=axis,
        zorder=3,
    )
    sns.despine(ax=axis, top=True, right=True)

    means = summary_df.groupby("condition")[value_column].mean()
    stds = summary_df.groupby("condition")[value_column].std()
    for index, condition in enumerate(condition_order):
        axis.errorbar(
            index,
            means[condition],
            yerr=stds[condition],
            fmt="o",
            color="black",
            capsize=figure_settings["violin_capsize"],
            markerfacecolor="white",
            markeredgewidth=1.5,
            zorder=10,
        )

    valid_stds = stds.fillna(0.0)
    summary_top = max(float(means[condition] + valid_stds[condition]) for condition in condition_order)
    summary_bottom = min(float(means[condition] - valid_stds[condition]) for condition in condition_order)
    y_range = max(summary_top - summary_bottom, 1.0)
    height = figure_settings["violin_bracket_height_fraction"] * y_range
    spacing = figure_settings["violin_bracket_spacing_fraction"] * y_range
    significant_rows = [row for row in pairwise_df.itertuples(index=False) if row.marker != "ns"]
    current_y = summary_top + figure_settings["violin_bracket_start_fraction"] * y_range

    if experiment["violin_y_limits"] is not None and significant_rows:
        y_limit_top = float(experiment["violin_y_limits"][1])
        total_stack_height = len(significant_rows) * height + max(len(significant_rows) - 1, 0) * spacing
        max_allowed_start = y_limit_top - total_stack_height - 0.02 * y_range
        current_y = min(current_y, max_allowed_start)
        current_y = max(current_y, summary_top + 0.02 * y_range)

    for row in significant_rows:
        if row.condition_a not in condition_order or row.condition_b not in condition_order:
            continue
        index_a = condition_order.index(row.condition_a)
        index_b = condition_order.index(row.condition_b)
        axis.plot(
            [index_a, index_a, index_b, index_b],
            [current_y, current_y + height, current_y + height, current_y],
            lw=1.5,
            c="k",
        )
        axis.text(
            (index_a + index_b) * 0.5,
            current_y + height,
            f"{row.marker} (p={row.p_value:.3f})",
            ha="center",
            va="bottom",
            color="k",
            fontsize=figure_settings["annotation_fontsize"],
        )
        current_y += height + spacing

    axis.set_xticks(range(len(condition_order)))
    axis.set_xticklabels(
        [_resolve_label(condition, experiment["condition_label_map"]) for condition in condition_order],
        fontsize=figure_settings["tick_fontsize"],
        rotation=figure_settings["violin_xtick_rotation"],
    )
    axis.tick_params(axis="y", labelsize=figure_settings["tick_fontsize"])
    axis.set_xlabel("")
    axis.set_ylabel(experiment["violin_y_label"], fontsize=figure_settings["axis_label_fontsize"])
    axis.set_title(experiment["name"], fontsize=figure_settings["panel_title_fontsize"])
    if experiment["violin_y_limits"] is not None:
        axis.set_ylim(experiment["violin_y_limits"])


def plot_delaunay_panel(axis, group_df, stats_df, experiment, figure_settings):
    x_column = experiment["delaunay_settings"]["x_column"]
    y_column = experiment["delaunay_settings"]["y_column"]
    plot_df, regression, stats_df = _neighbor_group_regression_stats(group_df, x_column, y_column)

    condition_order = _resolve_condition_order(group_df, experiment["condition_order"])
    point_palette = _require_palette(
        condition_order,
        experiment["delaunay_point_color_map"],
        "Delaunay point colors",
    )

    legend_handles = []
    for condition in condition_order:
        subset = group_df.loc[group_df["condition"] == condition, [x_column, y_column]].dropna()
        if subset.empty:
            continue

        color = point_palette[condition]
        axis.scatter(
            subset[x_column],
            subset[y_column],
            s=figure_settings["delaunay_point_size"],
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            alpha=0.9,
            zorder=3,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label=_resolve_label(condition, experiment["condition_label_map"]),
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=7,
                linewidth=0,
            )
        )

    if regression is not None:
        x_values = plot_df[x_column].to_numpy(dtype=float)
        x_range = np.linspace(float(np.nanmin(x_values)), float(np.nanmax(x_values)), 200)
        y_range = regression.intercept + regression.slope * x_range
        axis.plot(x_range, y_range, color="black", linewidth=1.6, zorder=4)

    stats_row = stats_df.iloc[0]
    annotation_lines = [
        f"n = {int(stats_row['n_points'])}",
        f"slope = {stats_row['slope']:.6g}" if pd.notna(stats_row["slope"]) else "slope = nan",
        f"r = {stats_row['r_value']:.3f}" if pd.notna(stats_row["r_value"]) else "r = nan",
        f"R^2 = {stats_row['r_squared']:.3f}" if pd.notna(stats_row["r_squared"]) else "R^2 = nan",
        f"two-sided p = {_format_scientific(stats_row['p_value'])}",
    ]
    if experiment["delaunay_show_positive_corr_p"]:
        annotation_lines.append(
            f"positive-corr p = {_format_scientific(stats_row['positive_correlation_p_value'])}"
        )

    axis.text(
        0.98,
        0.02,
        "\n".join(annotation_lines),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=figure_settings["annotation_fontsize"],
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.6"},
    )

    axis.set_xlabel(
        DELAUNAY_AXIS_LABELS.get(x_column, x_column.replace("_", " ").title()),
        fontsize=figure_settings["axis_label_fontsize"],
    )
    y_label = experiment.get(
        "delaunay_y_label",
        DELAUNAY_AXIS_LABELS.get(y_column, y_column.replace("_", " ").title()),
    )
    axis.set_ylabel(
        y_label,
        fontsize=figure_settings["axis_label_fontsize"],
    )
    axis.set_title(f"{experiment['name']} Delaunay", fontsize=figure_settings["panel_title_fontsize"])
    axis.tick_params(axis="both", labelsize=figure_settings["tick_fontsize"])
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if legend_handles:
        axis.legend(handles=legend_handles, title=experiment["delaunay_legend_title"], loc="best")
    if experiment["delaunay_x_limits"] is not None:
        axis.set_xlim(experiment["delaunay_x_limits"])
    if experiment["delaunay_y_limits"] is not None:
        axis.set_ylim(experiment["delaunay_y_limits"])


def _violin_panel_width_ratio(experiment, figure_settings):
    condition_count = len(experiment.get("condition_order") or [])
    if condition_count <= 2:
        return float(figure_settings.get("violin_two_condition_width_ratio", 2.0 / 3.0))
    return 1.0


def build_violin_overview_figure(results_by_experiment, experiments, output_path, figure_settings):
    width_ratios = [_violin_panel_width_ratio(experiment, figure_settings) for experiment in experiments]
    total_width_ratio = float(np.sum(width_ratios)) if width_ratios else 1.0

    figure = plt.figure(
        figsize=(
            figure_settings["panel_width"] * total_width_ratio,
            figure_settings["panel_height"],
        )
    )
    grid_spec = figure.add_gridspec(1, len(experiments), width_ratios=width_ratios)
    axes = [figure.add_subplot(grid_spec[0, column_index]) for column_index in range(len(experiments))]

    for axis, experiment in zip(axes, experiments):
        results = results_by_experiment[experiment["name"]]
        plot_violin_panel(
            axis,
            results["summary_df"],
            results["pairwise_df"],
            experiment,
            figure_settings,
        )

    violin_suptitle = figure_settings.get("violin_suptitle", figure_settings.get("suptitle"))
    if violin_suptitle:
        figure.suptitle(violin_suptitle, fontsize=figure_settings["suptitle_fontsize"])
    figure.tight_layout(rect=(0, 0, 1, 0.96 if violin_suptitle else 1))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=figure_settings["dpi"], bbox_inches="tight")
    plt.close(figure)
    return output_path


def build_delaunay_overview_figure(results_by_experiment, experiments, output_path, figure_settings):
    n_experiments = len(experiments)
    figure, axes = plt.subplots(
        1,
        n_experiments,
        figsize=(
            figure_settings["panel_width"] * n_experiments,
            figure_settings["panel_height"],
        ),
        squeeze=False,
    )

    for column_index, experiment in enumerate(experiments):
        results = results_by_experiment[experiment["name"]]
        plot_delaunay_panel(
            axes[0, column_index],
            results["delaunay_plot_df"],
            results["delaunay_stats_df"],
            experiment,
            figure_settings,
        )

    delaunay_suptitle = figure_settings.get("delaunay_suptitle", figure_settings.get("suptitle"))
    if delaunay_suptitle:
        figure.suptitle(delaunay_suptitle, fontsize=figure_settings["suptitle_fontsize"])
    figure.tight_layout(rect=(0, 0, 1, 0.96 if delaunay_suptitle else 1))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=figure_settings["dpi"], bbox_inches="tight")
    plt.close(figure)
    return output_path


def build_multi_experiment_figure(results_by_experiment, experiments, output_path, figure_settings):
    n_experiments = len(experiments)
    figure, axes = plt.subplots(
        2,
        n_experiments,
        figsize=(
            figure_settings["panel_width"] * n_experiments,
            figure_settings["panel_height"] * 2,
        ),
        squeeze=False,
    )

    for column_index, experiment in enumerate(experiments):
        results = results_by_experiment[experiment["name"]]
        plot_violin_panel(
            axes[0, column_index],
            results["summary_df"],
            results["pairwise_df"],
            experiment,
            figure_settings,
        )
        plot_delaunay_panel(
            axes[1, column_index],
            results["delaunay_plot_df"],
            results["delaunay_stats_df"],
            experiment,
            figure_settings,
        )

    if figure_settings["suptitle"]:
        figure.suptitle(figure_settings["suptitle"], fontsize=figure_settings["suptitle_fontsize"])
    figure.tight_layout(rect=(0, 0, 1, 0.98 if figure_settings["suptitle"] else 1))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=figure_settings["dpi"], bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_experiment_tables(results_by_experiment, experiments, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_tables = []
    pairwise_tables = []
    delaunay_stats_tables = []
    delaunay_count_tables = []

    for experiment in experiments:
        results = results_by_experiment[experiment["name"]]
        stub = experiment["output_stub"]

        summary_df = results["summary_df"].copy()
        summary_df.insert(0, "experiment", experiment["name"])
        summary_df.to_csv(output_dir / f"{stub}_violin_summary.csv", index=False)
        summary_tables.append(summary_df)

        pairwise_df = results["pairwise_df"].copy()
        pairwise_df.insert(0, "experiment", experiment["name"])
        pairwise_df.to_csv(output_dir / f"{stub}_violin_pairwise_stats.csv", index=False)
        pairwise_tables.append(pairwise_df)

        delaunay_plot_df = results["delaunay_plot_df"].copy()
        delaunay_plot_df.insert(0, "experiment", experiment["name"])
        delaunay_plot_df.to_csv(output_dir / f"{stub}_delaunay_neighbor_groups_points.csv", index=False)
        delaunay_count_tables.append(
            delaunay_plot_df.groupby("condition").size().rename("n_delaunay_groups").reset_index().assign(
                experiment=experiment["name"]
            )
        )

        delaunay_stats_df = results["delaunay_stats_df"].copy()
        delaunay_stats_df.insert(0, "experiment", experiment["name"])
        delaunay_stats_df.to_csv(output_dir / f"{stub}_delaunay_neighbor_groups_stats.csv", index=False)
        delaunay_stats_tables.append(delaunay_stats_df)

    combined = {
        "summary": pd.concat(summary_tables, ignore_index=True) if summary_tables else pd.DataFrame(),
        "pairwise": pd.concat(pairwise_tables, ignore_index=True) if pairwise_tables else pd.DataFrame(),
        "delaunay_stats": pd.concat(delaunay_stats_tables, ignore_index=True)
        if delaunay_stats_tables
        else pd.DataFrame(),
        "delaunay_counts": pd.concat(delaunay_count_tables, ignore_index=True)
        if delaunay_count_tables
        else pd.DataFrame(),
    }

    if not combined["summary"].empty:
        combined["summary"].to_csv(output_dir / "all_experiments_violin_summary.csv", index=False)
    if not combined["pairwise"].empty:
        combined["pairwise"].to_csv(output_dir / "all_experiments_violin_pairwise_stats.csv", index=False)
    if not combined["delaunay_stats"].empty:
        combined["delaunay_stats"].to_csv(output_dir / "all_experiments_delaunay_neighbor_groups_stats.csv", index=False)
    if not combined["delaunay_counts"].empty:
        combined["delaunay_counts"].to_csv(
            output_dir / "all_experiments_delaunay_neighbor_groups_counts.csv", index=False
        )

    return combined
