from __future__ import annotations

from dataclasses import dataclass
import pickle
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from profile_simulation_fit_helpers import simulate_prepared_heatmap_with_supersampling, trim_prepared_heatmap_display
from nul62_shared_nuisance_fit import (
    compare_prepared_heatmaps_up_to_radius_bin,
    compute_simulation_counts_after_low_onset_trim,
    plot_fit_report,
    plot_observed_cumulative_quantile_overview,
    prepare_observed_conditions,
)


@dataclass(frozen=True)
class SingleGaussianSharedFitConfig:
    fig2_dir: Path
    csv_path: Path
    main_conditions: tuple[str, ...]
    excluded_subconditions: frozenset[str]
    sim_context: Any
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
    ring_radius_mean_bounds: tuple[float, float]
    radius_sd_bounds: tuple[float, float]
    center_jitter_sd_bounds: tuple[float, float]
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
    supersample_factor: int = 1
    profile_sigma_bounds: tuple[float, float] | None = None
    profile_sigma_px_bounds: tuple[float, float] | None = None

    @property
    def fixed_parameters(self) -> dict[str, float]:
        return {
            "n_spots": float(self.fixed_n_spots),
            "max_offset": 100.0,
            "render_smoothing_sigma_px": float(self.sim_image_smoothing_sigma_px),
        }

    @property
    def full_loss_weights(self) -> dict[str, float]:
        return {
            **self.base_loss_weights,
            **self.cumulative_loss_weights,
        }

    @property
    def parameter_names(self) -> tuple[str, ...]:
        radius_mean_names = tuple(_condition_ring_radius_mean_name(condition) for condition in self.main_conditions)
        radius_sd_names = tuple(_condition_radius_sd_name(condition) for condition in self.main_conditions)
        names: list[str] = []
        if self.shared_profile_sigma_bounds is not None:
            names.append("profile_sigma")
        names.append("center_jitter_sd")
        for radius_mean_name, radius_sd_name in zip(radius_mean_names, radius_sd_names, strict=True):
            names.extend([radius_mean_name, radius_sd_name])
        return tuple(names)

    @property
    def vector_bounds(self) -> list[tuple[float, float]]:
        bounds: list[tuple[float, float]] = []
        if self.shared_profile_sigma_bounds is not None:
            bounds.append(tuple(map(float, self.shared_profile_sigma_bounds)))
        bounds.append(tuple(map(float, self.center_jitter_sd_bounds)))
        for _ in self.main_conditions:
            bounds.extend(
                [
                    tuple(map(float, self.ring_radius_mean_bounds)),
                    tuple(map(float, self.radius_sd_bounds)),
                ]
            )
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

    @property
    def shared_profile_sigma_bounds(self) -> tuple[float, float] | None:
        if self.profile_sigma_bounds is not None:
            return self.profile_sigma_bounds
        return self.profile_sigma_px_bounds


def _condition_ring_radius_mean_name(condition_name: str) -> str:
    return "ring_radius_mean_" + condition_name.lower().replace(" ", "_")


def _condition_radius_sd_name(condition_name: str) -> str:
    return "radius_sd_" + condition_name.lower().replace(" ", "_")


def single_gaussian_shared_fit_cache_path(config: SingleGaussianSharedFitConfig) -> Path:
    return config.results_dir / "fit.pkl"


def save_single_gaussian_shared_fit_cache(
    result: Mapping[str, Any],
    config: SingleGaussianSharedFitConfig,
) -> Path:
    cache_path = single_gaussian_shared_fit_cache_path(config)
    cache_payload = {
        "best_stage": result["best_stage"],
        "best_fun": result["best_fun"],
        "best_joint_parameters": result["best_joint_parameters"],
        "best_simulations": result["best_simulations"],
        "best_metrics_by_condition": result["best_metrics_by_condition"],
        "best_sim_meta_by_condition": result["best_sim_meta_by_condition"],
        "objective_history": result["objective_history"],
        "optimization_summary": result["optimization_summary"],
        "condition_summary": result["condition_summary"],
    }
    with cache_path.open("wb") as handle:
        pickle.dump(cache_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return cache_path


def load_single_gaussian_shared_fit_cache(config: SingleGaussianSharedFitConfig) -> dict[str, Any]:
    cache_path = single_gaussian_shared_fit_cache_path(config)
    with cache_path.open("rb") as handle:
        return pickle.load(handle)


def simulate_low_onset_trimmed_single_gaussian(
    *,
    parameters: Mapping[str, float],
    target_display_n: int,
    seed: int,
    condition_name: str,
    config: SingleGaussianSharedFitConfig,
) -> tuple[Any, dict[str, int | float]]:
    n_untrimmed, drop_bottom_display_rows = compute_simulation_counts_after_low_onset_trim(
        target_display_n=target_display_n,
        trim_fraction=config.sim_trim_lowest_onset_fraction,
    )
    simulated_untrimmed = simulate_prepared_heatmap_with_supersampling(
        model_family="gaussian_radius_distribution",
        parameters=parameters,
        context=config.sim_context,
        n_runs=n_untrimmed,
        seed=seed,
        condition_name=condition_name,
        drop_first_sorted_rows=0,
        row_quantiles=config.row_quantiles,
        threshold_quantiles=config.threshold_quantiles,
        peak_smoothing_sigma_bins=config.peak_smoothing_sigma_bins,
        supersample_factor=config.supersample_factor,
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


def unpack_joint_parameter_vector(
    x: np.ndarray,
    config: SingleGaussianSharedFitConfig,
) -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    if x.shape[0] != len(config.parameter_names):
        raise ValueError("Unexpected parameter vector length.")
    cursor = 0
    shared_parameters = {
        **config.fixed_parameters,
    }
    if config.shared_profile_sigma_bounds is not None:
        shared_parameters["profile_sigma"] = float(x[cursor])
        cursor += 1
    shared_parameters["center_jitter_sd"] = float(x[cursor])
    cursor += 1
    ring_radius_mean_by_condition: dict[str, float] = {}
    radius_sd_by_condition: dict[str, float] = {}
    for condition in config.main_conditions:
        ring_radius_mean_by_condition[condition] = float(x[cursor])
        radius_sd_by_condition[condition] = float(x[cursor + 1])
        cursor += 2
    return {
        "shared_parameters": shared_parameters,
        "ring_radius_mean_by_condition": ring_radius_mean_by_condition,
        "radius_sd_by_condition": radius_sd_by_condition,
    }


def build_condition_parameters(
    joint_parameters: Mapping[str, Any],
    condition_name: str,
) -> dict[str, float]:
    return {
        **joint_parameters["shared_parameters"],
        "ring_radius_mean": float(joint_parameters["ring_radius_mean_by_condition"][condition_name]),
        "radius_sd": float(joint_parameters["radius_sd_by_condition"][condition_name]),
    }


def optimize_single_gaussian_shared_fit(
    observed_prepared: Mapping[str, Any],
    config: SingleGaussianSharedFitConfig,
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
                simulated, _ = simulate_low_onset_trimmed_single_gaussian(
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
            "profile_sigma": float(joint_parameters["shared_parameters"].get("profile_sigma", np.nan)),
            "center_jitter_sd": float(joint_parameters["shared_parameters"]["center_jitter_sd"]),
        }
        for condition_name in config.main_conditions:
            history_row[_condition_ring_radius_mean_name(condition_name)] = float(
                joint_parameters["ring_radius_mean_by_condition"][condition_name]
            )
            history_row[_condition_radius_sd_name(condition_name)] = float(
                joint_parameters["radius_sd_by_condition"][condition_name]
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
                f"[single-gaussian-shared] eval {objective_state['n_eval']}/{config.max_evaluations} | "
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

    best_simulations: dict[str, Any] = {}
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

        simulation, sim_meta = simulate_low_onset_trimmed_single_gaussian(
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
                "ring_radius_mean": float(best_joint_parameters["ring_radius_mean_by_condition"][condition_name]),
                "radius_sd": float(best_joint_parameters["radius_sd_by_condition"][condition_name]),
                "profile_sigma": float(best_joint_parameters["shared_parameters"].get("profile_sigma", np.nan)),
                "center_jitter_sd": float(best_joint_parameters["shared_parameters"]["center_jitter_sd"]),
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
        "de_result": de_result,
        "powell_result": powell_result,
    }


def save_single_gaussian_shared_fit_outputs(
    result: Mapping[str, Any],
    observed_prepared: Mapping[str, Any],
    config: SingleGaussianSharedFitConfig,
) -> None:
    config.results_dir.mkdir(parents=True, exist_ok=True)
    save_single_gaussian_shared_fit_cache(result, config)
    result["optimization_summary"].to_csv(config.results_dir / "optimization_stage_summary.csv", index=False)
    result["objective_history"].to_csv(config.results_dir / "objective_history.csv", index=False)
    result["condition_summary"].to_csv(config.results_dir / "condition_summary.csv", index=False)

    for condition_name in config.main_conditions:
        fig = plot_fit_report(
            observed_prepared[condition_name],
            result["best_simulations"][condition_name],
            config=config,
            metrics={"total_loss": float(result["best_metrics_by_condition"][condition_name]["total_loss"])},
            title=f"{condition_name} single-Gaussian radius-distribution fit",
        )
        fig.savefig(
            config.results_dir / f"{condition_name.replace(' ', '_').lower()}_fit.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    overview_fig = plot_observed_cumulative_quantile_overview(
        observed_prepared,
        config=config,
        title="Experimental cumulative radius quantiles across osmotic conditions",
    )
    overview_fig.savefig(
        config.results_dir / "observed_cumulative_quantile_overview.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(overview_fig)
