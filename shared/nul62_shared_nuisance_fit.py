from __future__ import annotations

from dataclasses import dataclass
import pickle
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import differential_evolution, minimize

from profile_simulation_fit_helpers import (
    PreparedHeatmapData,
    SimulationContext,
    _compute_row_shape_statistics,
    compare_prepared_heatmaps,
    compute_thresholds,
    load_nul62_condition_profiles,
    prepare_heatmap_features,
    simulate_prepared_heatmap,
    summarize_observed_conditions,
    trim_prepared_heatmap_display,
)


@dataclass(frozen=True)
class SharedNuisanceFitConfig:
    fig2_dir: Path
    csv_path: Path
    main_conditions: tuple[str, ...]
    excluded_subconditions: frozenset[str]
    sim_context: SimulationContext
    row_quantiles: tuple[float, ...]
    threshold_quantiles: tuple[float, ...]
    cumulative_radius_fractions: tuple[float, ...]
    peak_smoothing_sigma_bins: float
    sim_image_smoothing_sigma_px: float
    plot_profile_smoothing_sigma_bins: float
    objective_cumulative_smoothing_sigma_bins: float
    cumulative_quantile_representation: str
    objective_max_radius_bin: int
    observed_drop_top_display_rows: int
    sim_trim_lowest_onset_fraction: float
    fixed_n_spots: int
    fixed_closed_radius: float
    fixed_open_radius: float
    sigma_bounds: tuple[float, float]
    state_radius_sd_bounds: tuple[float, float]
    center_jitter_sd_bounds: tuple[float, float]
    p_open_bounds: tuple[float, float]
    objective_target_display_n: int
    n_repeats_objective: int
    objective_seed_base: int
    de_maxiter: int
    de_popsize: int
    de_tol: float
    de_polish: bool
    de_seed: int
    powell_maxiter: int
    powell_maxfev: int
    powell_xtol: float
    powell_ftol: float
    print_every_n_evals: int
    match_observed_count_after_sim_trim_in_report: bool
    report_target_display_n: int | None
    best_simulation_seed_base: int
    base_loss_weights: dict[str, float]
    cumulative_loss_weights: dict[str, float]
    results_dir: Path
    profile_sigma_px_bounds: tuple[float, float] | None = None

    @property
    def fixed_parameters(self) -> dict[str, float]:
        fixed = {
            "n_spots": float(self.fixed_n_spots),
            "closed_radius_mean": float(self.fixed_closed_radius),
            "open_radius_mean": float(self.fixed_open_radius),
            "max_offset": 100.0,
        }
        if self.profile_sigma_px_bounds is None:
            fixed["profile_sigma_px"] = float(self.sim_image_smoothing_sigma_px)
        return fixed

    @property
    def full_loss_weights(self) -> dict[str, float]:
        return {
            **self.base_loss_weights,
            **self.cumulative_loss_weights,
        }

    @property
    def parameter_names(self) -> tuple[str, ...]:
        p_open_names = tuple(_condition_p_open_name(condition) for condition in self.main_conditions)
        names: list[str] = ["sigma", "state_radius_sd"]
        if self.profile_sigma_px_bounds is not None:
            names.append("profile_sigma_px")
        names.append("center_jitter_sd")
        names.extend(p_open_names)
        return tuple(names)

    @property
    def vector_bounds(self) -> list[tuple[float, float]]:
        bounds = [
            tuple(map(float, self.sigma_bounds)),
            tuple(map(float, self.state_radius_sd_bounds)),
        ]
        if self.profile_sigma_px_bounds is not None:
            bounds.append(tuple(map(float, self.profile_sigma_px_bounds)))
        bounds.append(tuple(map(float, self.center_jitter_sd_bounds)))
        bounds.extend(tuple(map(float, self.p_open_bounds)) for _ in self.main_conditions)
        return bounds

    @property
    def objective_untrimmed_n(self) -> int:
        return compute_simulation_counts_after_low_onset_trim(
            target_display_n=int(self.objective_target_display_n),
            trim_fraction=float(self.sim_trim_lowest_onset_fraction),
        )[0]

    @property
    def objective_drop_bottom_display_rows(self) -> int:
        return compute_simulation_counts_after_low_onset_trim(
            target_display_n=int(self.objective_target_display_n),
            trim_fraction=float(self.sim_trim_lowest_onset_fraction),
        )[1]

    @property
    def max_evaluations(self) -> int:
        n_parameters = len(self.parameter_names)
        de_eval_upper = (int(self.de_maxiter) + 1) * int(self.de_popsize) * n_parameters
        return int(de_eval_upper + int(self.powell_maxfev))


def _condition_p_open_name(condition_name: str) -> str:
    return "p_open_" + condition_name.lower().replace(" ", "_")


def prepare_observed_conditions(
    config: SharedNuisanceFitConfig,
) -> tuple[dict[str, np.ndarray], dict[str, PreparedHeatmapData], pd.DataFrame]:
    observed_profiles = load_nul62_condition_profiles(
        config.csv_path,
        main_conditions=list(config.main_conditions),
        excluded_subconditions=set(config.excluded_subconditions),
    )
    observed_prepared = {
        condition: prepare_heatmap_features(
            profiles,
            condition_name=condition,
            threshold_fraction=config.sim_context.threshold_fraction,
            normalize_each_row=config.sim_context.normalize_each_row,
            drop_first_sorted_rows=int(config.observed_drop_top_display_rows),
            row_quantiles=config.row_quantiles,
            threshold_quantiles=config.threshold_quantiles,
            peak_smoothing_sigma_bins=float(config.peak_smoothing_sigma_bins),
        )
        for condition, profiles in observed_profiles.items()
    }
    observed_summary = summarize_observed_conditions(observed_prepared)
    return observed_profiles, observed_prepared, observed_summary


def compute_simulation_counts_after_low_onset_trim(target_display_n: int, trim_fraction: float) -> tuple[int, int]:
    target_display_n = int(target_display_n)
    trim_fraction = float(trim_fraction)
    if target_display_n <= 0:
        raise ValueError("target_display_n must be positive.")
    if not (0.0 <= trim_fraction < 1.0):
        raise ValueError("trim_fraction must be between 0 and 1.")
    if trim_fraction == 0.0:
        return target_display_n, 0
    n_untrimmed = int(np.ceil(target_display_n / (1.0 - trim_fraction)))
    drop_bottom_display_rows = n_untrimmed - target_display_n
    return n_untrimmed, drop_bottom_display_rows


def simulate_low_onset_trimmed_two_center(
    *,
    parameters: Mapping[str, float],
    target_display_n: int,
    seed: int,
    condition_name: str,
    config: SharedNuisanceFitConfig,
) -> tuple[PreparedHeatmapData, dict[str, int | float]]:
    n_untrimmed, drop_bottom_display_rows = compute_simulation_counts_after_low_onset_trim(
        target_display_n=target_display_n,
        trim_fraction=config.sim_trim_lowest_onset_fraction,
    )
    simulated_untrimmed = simulate_prepared_heatmap(
        model_family="two_state_gaussian",
        parameters=parameters,
        context=config.sim_context,
        n_runs=n_untrimmed,
        seed=seed,
        condition_name=condition_name,
        drop_first_sorted_rows=0,
        row_quantiles=config.row_quantiles,
        threshold_quantiles=config.threshold_quantiles,
        peak_smoothing_sigma_bins=config.peak_smoothing_sigma_bins,
    )
    simulated_trimmed = trim_prepared_heatmap_display(
        simulated_untrimmed,
        drop_top_display_rows=0,
        drop_bottom_display_rows=drop_bottom_display_rows,
    )
    meta = {
        "target_display_n": int(target_display_n),
        "n_untrimmed": int(n_untrimmed),
        "drop_bottom_display_rows": int(drop_bottom_display_rows),
        "trim_fraction": float(config.sim_trim_lowest_onset_fraction),
    }
    return simulated_trimmed, meta


def _select_quantile_rows_local(matrix: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D.")
    if matrix.shape[0] == 0:
        raise ValueError("matrix must contain at least one row.")
    indices = np.clip(np.round(quantiles * (matrix.shape[0] - 1)).astype(int), 0, matrix.shape[0] - 1)
    return matrix[indices]


def truncate_prepared_heatmap_to_radius_bin(
    prepared: PreparedHeatmapData,
    max_radius_bin: float,
    *,
    threshold_fraction: float,
) -> PreparedHeatmapData:
    max_radius_bin = float(max_radius_bin)
    n_bins = int(np.count_nonzero(prepared.x_positions <= max_radius_bin))
    if n_bins <= 0:
        raise ValueError("max_radius_bin leaves no bins for comparison.")
    if n_bins >= prepared.x_positions.size:
        return prepared

    display_matrix = prepared.display_matrix[:, :n_bins]
    x_positions = prepared.x_positions[:n_bins]
    row_quantiles_array = np.asarray(prepared.row_quantiles, dtype=float)
    threshold_quantiles_array = np.asarray(prepared.threshold_quantile_axis, dtype=float)
    thresholds, _ = compute_thresholds(display_matrix, threshold_fraction=threshold_fraction)
    quantile_profiles = _select_quantile_rows_local(display_matrix, row_quantiles_array)
    row_shape_stats = _compute_row_shape_statistics(
        display_matrix,
        x_positions,
        peak_smoothing_sigma_bins=prepared.peak_smoothing_sigma_bins,
    )

    return PreparedHeatmapData(
        condition_name=prepared.condition_name,
        raw_profiles=prepared.raw_profiles[:, :n_bins],
        display_matrix=display_matrix,
        thresholds=thresholds,
        threshold_quantile_axis=threshold_quantiles_array,
        threshold_quantiles=np.quantile(thresholds, threshold_quantiles_array),
        peak_quantiles=np.quantile(row_shape_stats["peak_positions"], threshold_quantiles_array),
        x_positions=x_positions,
        peak_positions=row_shape_stats["peak_positions"],
        row_area=row_shape_stats["row_area"],
        halfmax_left_radii=row_shape_stats["halfmax_left_radii"],
        halfmax_right_radii=row_shape_stats["halfmax_right_radii"],
        fwhm=row_shape_stats["fwhm"],
        left_half_width=row_shape_stats["left_half_width"],
        right_half_width=row_shape_stats["right_half_width"],
        row_quantiles=row_quantiles_array,
        quantile_profiles=quantile_profiles,
        mean_profile=display_matrix.mean(axis=0),
        std_profile=display_matrix.std(axis=0),
        peak_smoothing_sigma_bins=float(prepared.peak_smoothing_sigma_bins),
    )


def smooth_profile_for_plot(profile: np.ndarray, smoothing_sigma_bins: float) -> np.ndarray:
    profile = np.asarray(profile, dtype=float)
    if float(smoothing_sigma_bins) <= 0.0:
        return profile
    return gaussian_filter1d(profile, sigma=float(smoothing_sigma_bins), mode="nearest")


def smooth_profile_matrix_for_objective(matrix: np.ndarray, smoothing_sigma_bins: float) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if float(smoothing_sigma_bins) <= 0.0:
        return matrix
    return gaussian_filter1d(matrix, sigma=float(smoothing_sigma_bins), axis=1, mode="nearest")


def cumulative_fraction_radius_table(
    matrix: np.ndarray,
    x_positions: np.ndarray,
    cumulative_fractions: tuple[float, ...],
    smoothing_sigma_bins: float,
    representation: str,
    annulus_areas: np.ndarray | None = None,
) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    x_positions = np.asarray(x_positions, dtype=float)
    cumulative_fractions = np.asarray(cumulative_fractions, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D.")
    if matrix.shape[1] != x_positions.size:
        raise ValueError("matrix and x_positions must align.")

    smoothed = smooth_profile_matrix_for_objective(matrix, smoothing_sigma_bins)
    if representation == "intensity":
        cumulative_signal = np.clip(smoothed, 0.0, None)
    elif representation == "radial_mass":
        if annulus_areas is None:
            raise ValueError("annulus_areas are required for radial_mass cumulative quantiles.")
        annulus_areas = np.asarray(annulus_areas, dtype=float)
        if annulus_areas.size != x_positions.size:
            raise ValueError("annulus_areas and x_positions must align.")
        cumulative_signal = np.clip(smoothed, 0.0, None) * annulus_areas[None, :]
    else:
        raise ValueError("representation must be 'intensity' or 'radial_mass'.")

    total_signal = cumulative_signal.sum(axis=1, keepdims=True)
    valid_rows = total_signal[:, 0] > 0.0
    total_signal[~valid_rows, :] = 1.0
    cumulative = np.cumsum(cumulative_signal, axis=1) / total_signal

    radii = np.full((matrix.shape[0], cumulative_fractions.size), float(x_positions[-1]), dtype=float)
    for row_index in range(matrix.shape[0]):
        if not valid_rows[row_index]:
            continue
        cdf_row = np.maximum.accumulate(cumulative[row_index])
        cdf_aug = np.concatenate(([0.0], cdf_row))
        x_aug = np.concatenate(([x_positions[0]], x_positions))
        cdf_unique, unique_indices = np.unique(cdf_aug, return_index=True)
        x_unique = x_aug[unique_indices]
        radii[row_index, :] = np.interp(
            cumulative_fractions,
            cdf_unique,
            x_unique,
            left=float(x_unique[0]),
            right=float(x_unique[-1]),
        )
    return radii


def cumulative_population_quantile_curves(
    radius_table: np.ndarray,
    population_quantiles: np.ndarray,
) -> np.ndarray:
    radius_table = np.asarray(radius_table, dtype=float)
    population_quantiles = np.asarray(population_quantiles, dtype=float)
    if radius_table.ndim != 2:
        raise ValueError("radius_table must be 2D.")
    return np.quantile(radius_table, population_quantiles, axis=0).T


def active_cumulative_radius_fractions(config: SharedNuisanceFitConfig) -> tuple[float, ...]:
    active_fractions = []
    for fraction in config.cumulative_radius_fractions:
        fraction_pct = int(round(float(fraction) * 100))
        key = f"cumulative_radius_quantile_mse_{fraction_pct:02d}"
        if float(config.full_loss_weights.get(key, 0.0)) > 0.0:
            active_fractions.append(float(fraction))
    if active_fractions:
        return tuple(active_fractions)
    return tuple(float(fraction) for fraction in config.cumulative_radius_fractions)


def condition_display_name_and_color(condition_name: str) -> tuple[str, str]:
    condition_map = {
        "Condition 1": ("Hyper", "#1f77b4"),
        "Condition 2": ("Iso", "#7f7f7f"),
        "Condition 3": ("Hypo", "#d62728"),
    }
    return condition_map.get(condition_name, (condition_name, "black"))


def shared_fit_cache_path(config: SharedNuisanceFitConfig) -> Path:
    return config.results_dir / "shared_fit_result.pkl"


def save_shared_fit_cache(result: Mapping[str, Any], config: SharedNuisanceFitConfig) -> Path:
    cache_path = shared_fit_cache_path(config)
    cache_payload = {
        "best_stage": result["best_stage"],
        "best_fun": result["best_fun"],
        "best_joint_parameters": result["best_joint_parameters"],
        "best_simulations": result["best_simulations"],
        "best_metrics_by_condition": result["best_metrics_by_condition"],
        "best_sim_meta_by_condition": result["best_sim_meta_by_condition"],
        "objective_history": result["objective_history"],
        "optimization_summary": result["optimization_summary"],
        "condition_summary": result.get("condition_summary", result["best_condition_summary"]),
    }
    with cache_path.open("wb") as handle:
        pickle.dump(cache_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return cache_path


def load_shared_fit_cache(config: SharedNuisanceFitConfig) -> dict[str, Any]:
    cache_path = shared_fit_cache_path(config)
    with cache_path.open("rb") as handle:
        cached_result = pickle.load(handle)
    if "condition_summary" not in cached_result and "best_condition_summary" in cached_result:
        cached_result["condition_summary"] = cached_result["best_condition_summary"]
    if "best_condition_summary" not in cached_result and "condition_summary" in cached_result:
        cached_result["best_condition_summary"] = cached_result["condition_summary"]
    return cached_result


def compare_prepared_heatmaps_up_to_radius_bin(
    observed: PreparedHeatmapData,
    simulated: PreparedHeatmapData,
    *,
    config: SharedNuisanceFitConfig,
) -> dict[str, float]:
    observed_truncated = truncate_prepared_heatmap_to_radius_bin(
        observed,
        config.objective_max_radius_bin,
        threshold_fraction=config.sim_context.threshold_fraction,
    )
    simulated_truncated = truncate_prepared_heatmap_to_radius_bin(
        simulated,
        config.objective_max_radius_bin,
        threshold_fraction=config.sim_context.threshold_fraction,
    )

    base_metrics = compare_prepared_heatmaps(
        observed_truncated,
        simulated_truncated,
        weights=config.base_loss_weights,
    )
    metrics = {key: value for key, value in base_metrics.items() if key != "total_loss"}

    annulus_areas = config.sim_context.dA[: observed_truncated.x_positions.size]
    observed_radius_table = cumulative_fraction_radius_table(
        observed_truncated.display_matrix,
        observed_truncated.x_positions,
        config.cumulative_radius_fractions,
        config.objective_cumulative_smoothing_sigma_bins,
        config.cumulative_quantile_representation,
        annulus_areas,
    )
    simulated_radius_table = cumulative_fraction_radius_table(
        simulated_truncated.display_matrix,
        simulated_truncated.x_positions,
        config.cumulative_radius_fractions,
        config.objective_cumulative_smoothing_sigma_bins,
        config.cumulative_quantile_representation,
        annulus_areas,
    )

    observed_cumulative_curves = cumulative_population_quantile_curves(
        observed_radius_table,
        observed_truncated.threshold_quantile_axis,
    )
    simulated_cumulative_curves = cumulative_population_quantile_curves(
        simulated_radius_table,
        observed_truncated.threshold_quantile_axis,
    )

    radius_scale = float(observed_truncated.x_positions[-1]) if observed_truncated.x_positions.size else 1.0
    for fraction_index, fraction in enumerate(config.cumulative_radius_fractions):
        key = f"cumulative_radius_quantile_mse_{int(round(float(fraction) * 100)):02d}"
        metrics[key] = float(
            np.mean(
                (
                    (simulated_cumulative_curves[fraction_index] - observed_cumulative_curves[fraction_index])
                    / radius_scale
                ) ** 2
            )
        )

    metrics["total_loss"] = float(
        sum(float(config.full_loss_weights[name]) * metrics[name] for name in config.full_loss_weights)
    )
    return metrics


def unpack_joint_parameter_vector(x: np.ndarray, config: SharedNuisanceFitConfig) -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    if x.shape[0] != len(config.parameter_names):
        raise ValueError("Unexpected parameter vector length.")
    cursor = 0
    shared_parameters = {
        **config.fixed_parameters,
        "sigma": float(x[cursor]),
        "state_radius_sd": float(x[cursor + 1]),
    }
    cursor += 2
    if config.profile_sigma_px_bounds is not None:
        shared_parameters["profile_sigma_px"] = float(x[cursor])
        cursor += 1
    shared_parameters["center_jitter_sd"] = float(x[cursor])
    cursor += 1
    p_open_by_condition = {
        condition: float(value)
        for condition, value in zip(config.main_conditions, x[cursor:], strict=True)
    }
    return {
        "shared_parameters": shared_parameters,
        "p_open_by_condition": p_open_by_condition,
    }


def build_condition_parameters(
    joint_parameters: Mapping[str, Any],
    condition_name: str,
) -> dict[str, float]:
    return {
        **joint_parameters["shared_parameters"],
        "p_open": float(joint_parameters["p_open_by_condition"][condition_name]),
    }


def optimize_shared_nuisance_fit(
    observed_prepared: Mapping[str, PreparedHeatmapData],
    config: SharedNuisanceFitConfig,
) -> dict[str, Any]:
    condition_target_display_n = {
        condition: min(int(config.objective_target_display_n), int(observed_prepared[condition].n_profiles))
        for condition in config.main_conditions
    }
    objective_state: dict[str, Any] = {
        "n_eval": 0,
        "best_loss": np.inf,
        "start_time": time.perf_counter(),
        "history": [],
    }

    def objective(x: np.ndarray) -> float:
        joint_parameters = unpack_joint_parameter_vector(x, config)
        per_condition_losses: dict[str, float] = {}

        for condition_index, condition_name in enumerate(config.main_conditions):
            repeat_metrics = []
            for repeat_index in range(int(config.n_repeats_objective)):
                simulated, _ = simulate_low_onset_trimmed_two_center(
                    parameters=build_condition_parameters(joint_parameters, condition_name),
                    target_display_n=condition_target_display_n[condition_name],
                    seed=int(config.objective_seed_base) + condition_index * 1000 + repeat_index,
                    condition_name=condition_name,
                    config=config,
                )
                repeat_metrics.append(
                    compare_prepared_heatmaps_up_to_radius_bin(
                        observed_prepared[condition_name],
                        simulated,
                        config=config,
                    )
                )
            averaged_metrics = {
                key: float(np.mean([metrics[key] for metrics in repeat_metrics]))
                for key in repeat_metrics[0]
            }
            per_condition_losses[condition_name] = float(averaged_metrics["total_loss"])

        joint_loss = float(np.mean(list(per_condition_losses.values())))
        objective_state["n_eval"] += 1
        objective_state["best_loss"] = min(float(objective_state["best_loss"]), joint_loss)

        history_row: dict[str, Any] = {
            "evaluation": int(objective_state["n_eval"]),
            "joint_loss": joint_loss,
            "best_loss_so_far": float(objective_state["best_loss"]),
            "sigma": float(joint_parameters["shared_parameters"]["sigma"]),
            "state_radius_sd": float(joint_parameters["shared_parameters"]["state_radius_sd"]),
            "profile_sigma_px": float(
                joint_parameters["shared_parameters"].get("profile_sigma_px", config.sim_image_smoothing_sigma_px)
            ),
            "center_jitter_sd": float(joint_parameters["shared_parameters"]["center_jitter_sd"]),
        }
        for condition_name in config.main_conditions:
            history_row[_condition_p_open_name(condition_name)] = float(
                joint_parameters["p_open_by_condition"][condition_name]
            )
            history_row[f"{condition_name.lower().replace(' ', '_')}_loss"] = float(
                per_condition_losses[condition_name]
            )
        objective_state["history"].append(history_row)

        if config.print_every_n_evals and (
            objective_state["n_eval"] % int(config.print_every_n_evals) == 0 or objective_state["n_eval"] == 1
        ):
            elapsed = time.perf_counter() - float(objective_state["start_time"])
            print(
                f"[shared] eval {objective_state['n_eval']}/{config.max_evaluations} | "
                f"current_loss {joint_loss:.4f} | best_loss {objective_state['best_loss']:.4f} | elapsed {elapsed:.1f}s",
                flush=True,
            )

        return joint_loss

    de_result = differential_evolution(
        func=objective,
        bounds=config.vector_bounds,
        maxiter=int(config.de_maxiter),
        popsize=int(config.de_popsize),
        tol=float(config.de_tol),
        seed=int(config.de_seed),
        polish=bool(config.de_polish),
        disp=True,
        updating="deferred",
        workers=1,
    )

    powell_result = minimize(
        fun=objective,
        x0=np.asarray(de_result.x, dtype=float),
        method="Powell",
        bounds=config.vector_bounds,
        options={
            "maxiter": int(config.powell_maxiter),
            "maxfev": int(config.powell_maxfev),
            "xtol": float(config.powell_xtol),
            "ftol": float(config.powell_ftol),
            "disp": True,
        },
    )

    if float(powell_result.fun) <= float(de_result.fun):
        best_stage = "powell"
        best_vector = np.asarray(powell_result.x, dtype=float)
        best_fun = float(powell_result.fun)
    else:
        best_stage = "differential_evolution"
        best_vector = np.asarray(de_result.x, dtype=float)
        best_fun = float(de_result.fun)

    best_joint_parameters = unpack_joint_parameter_vector(best_vector, config)

    best_simulations: dict[str, PreparedHeatmapData] = {}
    best_metrics_by_condition: dict[str, dict[str, float]] = {}
    best_sim_meta_by_condition: dict[str, dict[str, int | float]] = {}
    best_condition_rows: list[dict[str, float | str | int]] = []

    for condition_index, condition_name in enumerate(config.main_conditions):
        observed = observed_prepared[condition_name]
        if config.match_observed_count_after_sim_trim_in_report:
            report_target_display_n = int(observed.n_profiles)
        else:
            report_target_display_n = (
                int(config.objective_target_display_n)
                if config.report_target_display_n is None
                else int(config.report_target_display_n)
            )
            report_target_display_n = min(report_target_display_n, int(observed.n_profiles))

        simulation, sim_meta = simulate_low_onset_trimmed_two_center(
            parameters=build_condition_parameters(best_joint_parameters, condition_name),
            target_display_n=report_target_display_n,
            seed=int(config.best_simulation_seed_base) + condition_index,
            condition_name=condition_name,
            config=config,
        )
        fit_metrics = compare_prepared_heatmaps_up_to_radius_bin(
            observed,
            simulation,
            config=config,
        )
        best_simulations[condition_name] = simulation
        best_metrics_by_condition[condition_name] = fit_metrics
        best_sim_meta_by_condition[condition_name] = sim_meta
        best_condition_rows.append(
            {
                "condition_name": condition_name,
                "best_stage": best_stage,
                "optimized_fun": float(best_fun),
                "closed_radius_mean": float(config.fixed_closed_radius),
                "open_radius_mean": float(config.fixed_open_radius),
                "sigma": float(best_joint_parameters["shared_parameters"]["sigma"]),
                "state_radius_sd": float(best_joint_parameters["shared_parameters"]["state_radius_sd"]),
                "profile_sigma_px": float(
                    best_joint_parameters["shared_parameters"].get("profile_sigma_px", config.sim_image_smoothing_sigma_px)
                ),
                "center_jitter_sd": float(best_joint_parameters["shared_parameters"]["center_jitter_sd"]),
                "p_open": float(best_joint_parameters["p_open_by_condition"][condition_name]),
                "p_closed": 1.0 - float(best_joint_parameters["p_open_by_condition"][condition_name]),
                "condition_total_loss": float(fit_metrics["total_loss"]),
                "n_observed": int(observed.n_profiles),
                "n_sim_runs_report": int(sim_meta["target_display_n"]),
                "sim_n_untrimmed": int(sim_meta["n_untrimmed"]),
                "sim_drop_bottom_display_rows": int(sim_meta["drop_bottom_display_rows"]),
            }
        )

    optimization_summary = pd.DataFrame(
        [
            {
                "stage": "differential_evolution",
                "fun": float(de_result.fun),
                **{name: float(value) for name, value in zip(config.parameter_names, de_result.x, strict=True)},
            },
            {
                "stage": "powell",
                "fun": float(powell_result.fun),
                **{name: float(value) for name, value in zip(config.parameter_names, powell_result.x, strict=True)},
            },
        ]
    )
    condition_summary = pd.DataFrame(best_condition_rows)

    return {
        "best_stage": best_stage,
        "best_fun": best_fun,
        "best_joint_parameters": best_joint_parameters,
        "best_simulations": best_simulations,
        "best_metrics_by_condition": best_metrics_by_condition,
        "best_sim_meta_by_condition": best_sim_meta_by_condition,
        "objective_history": pd.DataFrame(objective_state["history"]),
        "optimization_summary": optimization_summary,
        "condition_summary": condition_summary,
        "best_condition_summary": condition_summary,
        "de_result": de_result,
        "powell_result": powell_result,
    }


def plot_fit_report(
    observed: PreparedHeatmapData,
    simulated: PreparedHeatmapData,
    *,
    config: SharedNuisanceFitConfig,
    metrics: Mapping[str, float] | None = None,
    title: str | None = None,
    cmap: str = "viridis",
) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    cumulative_fractions_for_plot = active_cumulative_radius_fractions(config)
    observed_truncated = truncate_prepared_heatmap_to_radius_bin(
        observed,
        config.objective_max_radius_bin,
        threshold_fraction=config.sim_context.threshold_fraction,
    )
    simulated_truncated = truncate_prepared_heatmap_to_radius_bin(
        simulated,
        config.objective_max_radius_bin,
        threshold_fraction=config.sim_context.threshold_fraction,
    )

    for ax, prepared, panel_title in [
        (axes[0], observed, f"{observed.condition_name} observed (n={observed.n_profiles})"),
        (axes[1], simulated, f"{observed.condition_name} simulated (n={simulated.n_profiles})"),
    ]:
        image = ax.imshow(
            prepared.display_matrix,
            aspect="auto",
            cmap=cmap,
            origin="upper",
            extent=[float(prepared.x_positions[0]), float(prepared.x_positions[-1]), 1, prepared.n_profiles],
            vmin=0.0,
            vmax=1.0,
            interpolation="bicubic",
        )
        ax.invert_yaxis()
        ax.set_title(panel_title)
        ax.set_xlabel("Radius bin")
        ax.set_ylabel("Sorted row")
        ax.axvline(float(config.objective_max_radius_bin), color="white", linestyle=":", linewidth=1.25, alpha=0.8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    axes[2].plot(
        observed_truncated.x_positions,
        smooth_profile_for_plot(observed_truncated.mean_profile, config.plot_profile_smoothing_sigma_bins),
        label="Observed mean",
        linewidth=2.0,
    )
    axes[2].plot(
        simulated_truncated.x_positions,
        smooth_profile_for_plot(simulated_truncated.mean_profile, config.plot_profile_smoothing_sigma_bins),
        label="Simulated mean",
        linewidth=2.0,
    )
    axes[2].set_title("Profile summary")
    axes[2].set_xlabel("Radius bin")
    axes[2].set_ylabel("Row-normalized intensity")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].axvline(float(config.objective_max_radius_bin), color="black", linestyle=":", linewidth=1.25, alpha=0.7)
    axes[2].set_xlim(float(observed_truncated.x_positions[0]), float(observed_truncated.x_positions[-1]))
    axes[2].legend(frameon=False)

    common_n_bins = min(int(observed_truncated.x_positions.size), int(simulated_truncated.x_positions.size))
    observed_x = observed_truncated.x_positions[:common_n_bins]
    simulated_x = simulated_truncated.x_positions[:common_n_bins]
    if observed_x.shape != simulated_x.shape or not np.allclose(observed_x, simulated_x):
        raise ValueError("Observed and simulated x positions do not align over the shared radius range.")

    quantile_axis = observed_truncated.threshold_quantile_axis
    annulus_areas = config.sim_context.dA[:common_n_bins]
    observed_cumulative_table = cumulative_fraction_radius_table(
        observed_truncated.display_matrix[:, :common_n_bins],
        observed_x,
        cumulative_fractions_for_plot,
        config.objective_cumulative_smoothing_sigma_bins,
        config.cumulative_quantile_representation,
        annulus_areas,
    )
    simulated_cumulative_table = cumulative_fraction_radius_table(
        simulated_truncated.display_matrix[:, :common_n_bins],
        observed_x,
        cumulative_fractions_for_plot,
        config.objective_cumulative_smoothing_sigma_bins,
        config.cumulative_quantile_representation,
        annulus_areas,
    )
    observed_cumulative_curves = cumulative_population_quantile_curves(
        observed_cumulative_table,
        quantile_axis,
    )
    simulated_cumulative_curves = cumulative_population_quantile_curves(
        simulated_cumulative_table,
        quantile_axis,
    )

    curve_colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(cumulative_fractions_for_plot)))
    for fraction_index, fraction in enumerate(cumulative_fractions_for_plot):
        axes[3].plot(
            quantile_axis,
            observed_cumulative_curves[fraction_index],
            color=curve_colors[fraction_index],
            linestyle="-",
            linewidth=2.0,
        )
        axes[3].plot(
            quantile_axis,
            simulated_cumulative_curves[fraction_index],
            color=curve_colors[fraction_index],
            linestyle="--",
            linewidth=2.0,
        )

    fraction_handles = [
        Line2D(
            [0],
            [0],
            color=curve_colors[idx],
            linewidth=2.2,
            label=f"Cum {int(round(float(fraction) * 100))}%",
        )
        for idx, fraction in enumerate(cumulative_fractions_for_plot)
    ]
    style_handles = [
        Line2D([0], [0], color="black", linestyle="-", linewidth=2.2, label="Experimental"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=2.2, label="Fitted"),
    ]

    axes[3].set_title("Cumulative radius quantiles")
    axes[3].set_xlabel("Quantile")
    axes[3].set_ylabel("Radius bin")
    quantile_legend = axes[3].legend(handles=fraction_handles, title="Quantile", frameon=False, fontsize=8, loc="upper left")
    axes[3].add_artist(quantile_legend)
    axes[3].legend(handles=style_handles, title="Line type", frameon=False, fontsize=8, loc="lower right")

    if title:
        fig.suptitle(title, y=1.02)
    if metrics is not None and "total_loss" in metrics:
        fig.text(0.5, -0.02, f"total_loss = {float(metrics['total_loss']):.4f}", ha="center")

    fig.tight_layout()
    return fig


def plot_observed_cumulative_quantile_overview(
    observed_prepared: Mapping[str, PreparedHeatmapData],
    *,
    config: SharedNuisanceFitConfig,
    title: str = "Experimental cumulative radius quantiles across osmotic conditions",
) -> plt.Figure:
    cumulative_fractions_for_plot = active_cumulative_radius_fractions(config)
    fig, ax = plt.subplots(figsize=(8.4, 5.6))

    fraction_styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 1))]
    condition_display = [condition_display_name_and_color(condition_name) for condition_name in config.main_conditions]

    for condition_index, condition_name in enumerate(config.main_conditions):
        observed = observed_prepared[condition_name]
        annulus_areas = config.sim_context.dA[: observed.x_positions.size]
        observed_cumulative_table = cumulative_fraction_radius_table(
            observed.display_matrix,
            observed.x_positions,
            cumulative_fractions_for_plot,
            config.objective_cumulative_smoothing_sigma_bins,
            config.cumulative_quantile_representation,
            annulus_areas,
        )
        observed_cumulative_curves = cumulative_population_quantile_curves(
            observed_cumulative_table,
            observed.threshold_quantile_axis,
        )

        for fraction_index, _fraction in enumerate(cumulative_fractions_for_plot):
            ax.plot(
                observed.threshold_quantile_axis,
                observed_cumulative_curves[fraction_index],
                color=condition_display[condition_index][1],
                linestyle=fraction_styles[fraction_index % len(fraction_styles)],
                linewidth=2.0,
                alpha=0.95,
            )

    condition_handles = [
        Line2D([0], [0], color=display_color, linewidth=2.5, label=display_name)
        for display_name, display_color in condition_display
    ]
    fraction_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle=fraction_styles[idx % len(fraction_styles)],
            linewidth=2.0,
            label=f"Cum {int(round(float(fraction) * 100))}%",
        )
        for idx, fraction in enumerate(cumulative_fractions_for_plot)
    ]

    legend_conditions = ax.legend(handles=condition_handles, title="Condition", frameon=False, loc="upper left")
    ax.add_artist(legend_conditions)
    ax.legend(handles=fraction_handles, title="Fraction", frameon=False, loc="lower right")

    ax.set_title(title)
    ax.set_xlabel("Quantile")
    ax.set_ylabel("Radius bin")
    fig.tight_layout()
    return fig


def save_shared_fit_outputs(
    result: Mapping[str, Any],
    observed_prepared: Mapping[str, PreparedHeatmapData],
    config: SharedNuisanceFitConfig,
) -> None:
    config.results_dir.mkdir(parents=True, exist_ok=True)
    condition_summary = result.get("condition_summary", result["best_condition_summary"])
    save_shared_fit_cache(result, config)
    result["optimization_summary"].to_csv(config.results_dir / "optimization_stage_summary.csv", index=False)
    result["objective_history"].to_csv(config.results_dir / "objective_history.csv", index=False)
    condition_summary.to_csv(config.results_dir / "condition_summary.csv", index=False)

    for condition_name in config.main_conditions:
        fig = plot_fit_report(
            observed_prepared[condition_name],
            result["best_simulations"][condition_name],
            config=config,
            metrics={"total_loss": float(result["best_metrics_by_condition"][condition_name]["total_loss"])},
            title=f"{condition_name} shared-nuisance two-center comparison",
        )
        fig.savefig(
            config.results_dir / f"{condition_name.replace(' ', '_').lower()}_fit.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    overview_fig = plot_observed_cumulative_quantile_overview(observed_prepared, config=config)
    overview_fig.savefig(
        config.results_dir / "observed_cumulative_quantile_overview.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(overview_fig)
