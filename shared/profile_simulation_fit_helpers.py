from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Callable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d, shift as ndimage_shift
from scipy.stats import gennorm


DEFAULT_ROW_QUANTILES = tuple(float(q) for q in np.linspace(0.05, 0.95, 10))
DEFAULT_THRESHOLD_QUANTILES = tuple(float(q) for q in np.linspace(0.05, 0.95, 19))


@dataclass(frozen=True)
class SimulationContext:
    img_size: int
    spot_size: int
    max_plot_radius: int
    threshold_fraction: float
    normalize_each_row: bool
    center: int
    r_bin: np.ndarray
    r_mid: np.ndarray
    dA: np.ndarray
    spot_offsets: np.ndarray
    bincount_length: int
    disc_sort_order: np.ndarray
    disc_stop_indices: np.ndarray


@dataclass(frozen=True)
class PreparedHeatmapData:
    condition_name: str
    raw_profiles: np.ndarray
    display_matrix: np.ndarray
    thresholds: np.ndarray
    threshold_quantile_axis: np.ndarray
    threshold_quantiles: np.ndarray
    peak_quantiles: np.ndarray
    x_positions: np.ndarray
    peak_positions: np.ndarray
    row_area: np.ndarray
    halfmax_left_radii: np.ndarray
    halfmax_right_radii: np.ndarray
    fwhm: np.ndarray
    left_half_width: np.ndarray
    right_half_width: np.ndarray
    row_quantiles: np.ndarray
    quantile_profiles: np.ndarray
    mean_profile: np.ndarray
    std_profile: np.ndarray
    peak_smoothing_sigma_bins: float = 0.0

    @property
    def n_profiles(self) -> int:
        return int(self.display_matrix.shape[0])


def resolve_fig2_dir(start: Path | None = None) -> Path:
    if start is None:
        start = Path.cwd()
    candidates = [start, start / "Fig2", *start.parents]
    candidates.extend(parent / "Fig2" for parent in start.parents)
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "SingleTiltedPore_publication.ipynb").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate the Fig2 directory. Run from the repository root or the Fig2 directory."
    )


def resolve_nul62_csv(fig2_dir: Path | None = None, filename: str = "Nul62_osmoticShocks.csv") -> Path:
    if fig2_dir is None:
        fig2_dir = resolve_fig2_dir()
    fig2_dir = fig2_dir.resolve()
    candidates = [
        fig2_dir / filename,
        fig2_dir.parent / "Materials" / "osmoticShocks" / filename,
        Path.cwd() / filename,
        Path.cwd() / "Materials" / "osmoticShocks" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not locate {filename}.")


def build_simulation_context(
    *,
    img_size: int = 256,
    spot_size: int = 2,
    max_plot_radius: int = 80,
    threshold_fraction: float = 0.05,
    normalize_each_row: bool = True,
) -> SimulationContext:
    center = img_size // 2
    yy, xx = np.indices((img_size, img_size))
    r_pix = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    r_bin = np.floor(r_pix).astype(int)

    max_possible_radius = img_size // 2
    max_plot_radius = min(max_plot_radius, max_possible_radius - 1)

    radii = np.arange(max_possible_radius)
    r_mid = radii + 0.5
    dA = np.pi * ((radii + 1) ** 2 - radii**2)
    r_pix_flat = r_pix.ravel()
    disc_sort_order = np.argsort(r_pix_flat, kind="stable")
    sorted_radii = r_pix_flat[disc_sort_order]
    disc_edge_radii = np.arange(1, max_plot_radius + 1, dtype=float)
    disc_stop_indices = np.searchsorted(sorted_radii, disc_edge_radii, side="right") - 1

    offsets = np.arange(-spot_size, spot_size + 1)
    dy_grid, dx_grid = np.meshgrid(offsets, offsets, indexing="ij")
    spot_mask = dx_grid**2 + dy_grid**2 <= spot_size**2
    spot_offsets = np.column_stack([dy_grid[spot_mask], dx_grid[spot_mask]])

    return SimulationContext(
        img_size=img_size,
        spot_size=spot_size,
        max_plot_radius=max_plot_radius,
        threshold_fraction=threshold_fraction,
        normalize_each_row=normalize_each_row,
        center=center,
        r_bin=r_bin,
        r_mid=r_mid[:max_plot_radius],
        dA=dA,
        spot_offsets=spot_offsets,
        bincount_length=int(r_bin.max()) + 1,
        disc_sort_order=disc_sort_order,
        disc_stop_indices=disc_stop_indices.astype(int),
    )


_SPATIALLY_SCALED_PARAMETER_NAMES = frozenset(
    {
        "sigma",
        "radius_sigma",
        "profile_sigma",
        "profile_sigma_px",
        "render_smoothing_sigma_px",
        "ring_radius",
        "ring_radius_mean",
        "radius_sd",
        "closed_radius_mean",
        "open_radius_mean",
        "closed_radius_sd",
        "open_radius_sd",
        "state_radius_sd",
        "center_jitter_sd",
        "outer_ring_radius",
        "outer_ring_sigma",
        "max_offset",
    }
)


def build_supersampled_context_from_base(
    context: SimulationContext,
    *,
    factor: int,
) -> SimulationContext:
    factor = int(max(1, factor))
    if factor == 1:
        return context

    return build_simulation_context(
        img_size=int(context.img_size) * factor,
        spot_size=max(1, int(round(float(context.spot_size) * factor))),
        max_plot_radius=int(context.max_plot_radius) * factor,
        threshold_fraction=float(context.threshold_fraction),
        normalize_each_row=bool(context.normalize_each_row),
    )


def scale_spatial_parameters(
    parameters: Mapping[str, float],
    *,
    factor: int | float,
) -> dict[str, float]:
    factor = float(factor)
    if factor <= 0.0:
        raise ValueError("factor must be positive.")

    scaled = dict(parameters)
    if abs(factor - 1.0) < 1e-12:
        return scaled

    for name in _SPATIALLY_SCALED_PARAMETER_NAMES:
        if name in scaled:
            scaled[name] = float(scaled[name]) * factor
    return scaled


def collapse_supersampled_profiles_to_base_bins(
    supersampled_profiles: np.ndarray,
    *,
    supersampled_context: SimulationContext,
    base_context: SimulationContext,
    factor: int,
) -> np.ndarray:
    factor = int(max(1, factor))
    supersampled_profiles = np.asarray(supersampled_profiles, dtype=float)
    if supersampled_profiles.ndim != 2:
        raise ValueError("supersampled_profiles must be a 2D array.")
    if factor == 1:
        return supersampled_profiles.copy()

    target_n_bins = int(base_context.max_plot_radius)
    required_sup_bins = target_n_bins * factor
    if supersampled_profiles.shape[1] < required_sup_bins:
        raise ValueError("Supersampled profiles do not contain enough bins to collapse to the base context.")

    fine_profiles = supersampled_profiles[:, :required_sup_bins]
    fine_dA = np.asarray(supersampled_context.dA[:required_sup_bins], dtype=float)
    fine_mass = fine_profiles * fine_dA[None, :]
    coarse_mass = fine_mass.reshape(fine_profiles.shape[0], target_n_bins, factor).sum(axis=2)
    coarse_area = fine_dA.reshape(target_n_bins, factor).sum(axis=1)
    return coarse_mass / coarse_area[None, :]


def extract_main_condition(name: str) -> str | None:
    match = re.match(r"^(Condition\s+\d+)", str(name))
    return match.group(1) if match else None


def slugify_name(name: str) -> str:
    value = re.sub(r"[^0-9A-Za-z]+", "_", str(name).strip()).strip("_").lower()
    return value or "item"


def load_nul62_condition_profiles(
    csv_path: str | Path,
    *,
    main_conditions: tuple[str, ...] | list[str],
    excluded_subconditions: tuple[str, ...] | list[str] | set[str] = (),
) -> dict[str, np.ndarray]:
    frame = pd.read_csv(csv_path)
    value_cols = sorted(
        [col for col in frame.columns if col.startswith("der_")],
        key=lambda name: int(name.split("_")[1]),
    )
    frame["main_condition"] = frame["condition_name"].map(extract_main_condition)
    mask = frame["main_condition"].isin(main_conditions) & ~frame["condition_name"].isin(excluded_subconditions)
    filtered = frame.loc[mask].copy()

    result: dict[str, np.ndarray] = {}
    for condition in main_conditions:
        profiles = filtered.loc[filtered["main_condition"] == condition, value_cols].to_numpy(dtype=float)
        if profiles.size == 0:
            raise ValueError(f"No rows found for {condition}.")
        result[str(condition)] = profiles
    return result


def sample_truncated_gaussian(
    n: int,
    sigma: float,
    max_offset: float,
    rng: np.random.Generator,
) -> np.ndarray:
    samples: list[float] = []
    while len(samples) < n:
        m = int((n - len(samples)) * 2) + 100
        x = rng.normal(loc=0.0, scale=sigma, size=m)
        x = x[np.abs(x) <= max_offset]
        samples.extend(x.tolist())
    return np.asarray(samples[:n], dtype=float)


def sample_truncated_gennorm(
    n: int,
    beta: float,
    scale: float,
    max_offset: float,
    rng: np.random.Generator,
) -> np.ndarray:
    samples: list[float] = []
    while len(samples) < n:
        m = int((n - len(samples)) * 2) + 100
        x = gennorm.rvs(beta=beta, scale=scale, size=m, random_state=rng)
        x = np.asarray(x, dtype=float)
        x = x[np.abs(x) <= max_offset]
        samples.extend(x.tolist())
    return np.asarray(samples[:n], dtype=float)


def sample_spot_count(
    parameters: Mapping[str, float],
    rng: np.random.Generator,
) -> int:
    if "n_spots_mean" in parameters:
        mean = max(1e-6, float(parameters["n_spots_mean"]))
        if "n_spots_dispersion" in parameters:
            dispersion = max(1e-6, float(parameters["n_spots_dispersion"]))
            rate = rng.gamma(shape=dispersion, scale=mean / dispersion)
        else:
            rate = mean

        sampled = int(rng.poisson(rate))
        min_spots = max(1, int(round(float(parameters.get("n_spots_min", 1.0)))))
        if "n_spots_max" in parameters:
            max_spots = max(min_spots, int(round(float(parameters["n_spots_max"]))))
            sampled = min(sampled, max_spots)
        return max(min_spots, sampled)

    if "n_spots" not in parameters:
        raise KeyError("parameters must include either 'n_spots' or 'n_spots_mean'.")
    return max(1, int(round(float(parameters["n_spots"]))))


def get_radius_sigma(parameters: Mapping[str, float]) -> float:
    if "radius_sigma" in parameters:
        return max(1e-6, float(parameters["radius_sigma"]))
    if "sigma" in parameters:
        return max(1e-6, float(parameters["sigma"]))
    raise KeyError("parameters must include 'radius_sigma' or the legacy name 'sigma'.")


def get_profile_sigma_px(parameters: Mapping[str, float]) -> float:
    if "profile_sigma_px" in parameters:
        return max(0.0, float(parameters["profile_sigma_px"]))
    return max(0.0, float(parameters.get("render_smoothing_sigma_px", 0.0)))


def get_profile_sigma(parameters: Mapping[str, float]) -> float:
    if "profile_sigma" in parameters:
        return max(1e-6, float(parameters["profile_sigma"]))
    if "profile_sigma_px" in parameters:
        return max(1e-6, float(parameters["profile_sigma_px"]))
    if "sigma" in parameters:
        return max(1e-6, float(parameters["sigma"]))
    raise KeyError("parameters must include 'profile_sigma' or a compatible legacy alias.")


def sample_outer_spot_count(
    parameters: Mapping[str, float],
    rng: np.random.Generator,
) -> int:
    if "outer_n_spots_mean" in parameters:
        mean = max(0.0, float(parameters["outer_n_spots_mean"]))
        sd = max(0.0, float(parameters.get("outer_n_spots_sd", 0.0)))
        sampled = int(round(rng.normal(loc=mean, scale=sd))) if sd > 0.0 else int(round(mean))
        min_spots = max(0, int(round(float(parameters.get("outer_n_spots_min", 0.0)))))
        if "outer_n_spots_max" in parameters:
            max_spots = max(min_spots, int(round(float(parameters["outer_n_spots_max"]))))
            sampled = min(sampled, max_spots)
        return max(min_spots, sampled)

    if "outer_n_spots" in parameters:
        return max(0, int(round(float(parameters["outer_n_spots"]))))
    return 0


def sample_single_pore_localizations(
    *,
    model_family: str,
    parameters: Mapping[str, float],
    context: SimulationContext,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str]]:
    n_spots = sample_spot_count(parameters, rng)
    angles = rng.uniform(0.0, 2.0 * np.pi, n_spots)
    max_offset = float(parameters.get("max_offset", 100.0))

    if model_family == "gaussian":
        ring_radius = float(parameters["ring_radius"])
        radius_sigma = get_radius_sigma(parameters)
        delta_r = sample_truncated_gaussian(n=n_spots, sigma=radius_sigma, max_offset=max_offset, rng=rng)
        state_name = "single"
    elif model_family == "gaussian_plus_outer_ring":
        ring_radius = float(parameters["ring_radius"])
        radius_sigma = get_radius_sigma(parameters)
        delta_r = sample_truncated_gaussian(n=n_spots, sigma=radius_sigma, max_offset=max_offset, rng=rng)

        inner_radius = ring_radius + delta_r
        inner_x = context.center + inner_radius * np.cos(angles)
        inner_y = context.center + inner_radius * np.sin(angles)

        outer_n_spots = sample_outer_spot_count(parameters, rng)
        outer_ring_radius = float(parameters["outer_ring_radius"])
        outer_ring_sigma = max(1e-6, float(parameters["outer_ring_sigma"]))
        if outer_n_spots > 0:
            outer_angles = rng.uniform(0.0, 2.0 * np.pi, outer_n_spots)
            outer_delta_r = sample_truncated_gaussian(
                n=outer_n_spots,
                sigma=outer_ring_sigma,
                max_offset=max_offset,
                rng=rng,
            )
            outer_radius = outer_ring_radius + outer_delta_r
            outer_x = context.center + outer_radius * np.cos(outer_angles)
            outer_y = context.center + outer_radius * np.sin(outer_angles)
        else:
            outer_x = np.empty(0, dtype=float)
            outer_y = np.empty(0, dtype=float)

        x = np.concatenate([inner_x, outer_x])
        y = np.concatenate([inner_y, outer_y])
        total_n_spots = n_spots + outer_n_spots
        state_name = "single_plus_outer_ring"
    elif model_family == "gaussian_radius_distribution":
        ring_radius_mean = float(parameters["ring_radius_mean"])
        radius_sd = max(0.0, float(parameters["radius_sd"]))
        if radius_sd <= 0.0:
            ring_radius = float(ring_radius_mean)
        else:
            ring_radius = max(0.0, float(rng.normal(ring_radius_mean, radius_sd)))
        profile_sigma = get_profile_sigma(parameters)
        radius_sigma = profile_sigma
        delta_r = sample_truncated_gaussian(n=n_spots, sigma=profile_sigma, max_offset=max_offset, rng=rng)
        state_name = "single"
    elif model_family == "two_state_gaussian":
        p_open = float(np.clip(parameters["p_open"], 0.0, 1.0))
        closed_radius_mean = float(parameters["closed_radius_mean"])
        open_radius_mean = float(parameters["open_radius_mean"])
        shared_state_radius_sd = parameters.get("state_radius_sd")
        closed_radius_sd = max(
            1e-6,
            float(parameters["closed_radius_sd"] if "closed_radius_sd" in parameters else shared_state_radius_sd),
        )
        open_radius_sd = max(
            1e-6,
            float(parameters["open_radius_sd"] if "open_radius_sd" in parameters else shared_state_radius_sd),
        )
        radius_sigma = get_radius_sigma(parameters)

        if rng.uniform() < p_open:
            ring_radius = rng.normal(open_radius_mean, open_radius_sd)
            state_name = "open"
        else:
            ring_radius = rng.normal(closed_radius_mean, closed_radius_sd)
            state_name = "closed"

        delta_r = sample_truncated_gaussian(n=n_spots, sigma=radius_sigma, max_offset=max_offset, rng=rng)
    elif model_family == "gennorm":
        ring_radius = float(parameters["ring_radius"])
        beta = max(0.2, float(parameters["beta"]))
        scale = max(1e-6, float(parameters["scale"]))
        radius_sigma = scale
        delta_r = sample_truncated_gennorm(
            n=n_spots,
            beta=beta,
            scale=scale,
            max_offset=max_offset,
            rng=rng,
        )
        state_name = "single"
    else:
        raise ValueError(
            "model_family must be 'gaussian', 'gaussian_plus_outer_ring', 'gaussian_radius_distribution', "
            "'two_state_gaussian', or 'gennorm'."
        )

    if model_family != "gaussian_plus_outer_ring":
        radius = ring_radius + delta_r
        x = context.center + radius * np.cos(angles)
        y = context.center + radius * np.sin(angles)
        total_n_spots = n_spots
    metadata: dict[str, float | int | str] = {
        "n_spots": int(total_n_spots),
        "ring_radius": float(ring_radius),
        "state_name": state_name,
        "sigma": float(radius_sigma),
        "radius_sigma": float(radius_sigma),
        "profile_sigma_px": float(get_profile_sigma_px(parameters)),
    }
    if model_family == "gaussian_plus_outer_ring":
        metadata["inner_n_spots"] = int(n_spots)
        metadata["outer_n_spots"] = int(outer_n_spots)
        metadata["outer_ring_radius"] = float(outer_ring_radius)
        metadata["outer_ring_sigma"] = float(outer_ring_sigma)
    if model_family == "gaussian_radius_distribution":
        metadata["ring_radius_mean"] = float(ring_radius_mean)
        metadata["radius_sd"] = float(radius_sd)
        metadata["profile_sigma"] = float(profile_sigma)
    return x.astype(float), y.astype(float), metadata


def render_localizations_to_image(
    x: np.ndarray,
    y: np.ndarray,
    context: SimulationContext,
) -> np.ndarray:
    xi = np.round(np.asarray(x, dtype=float)).astype(int)
    yi = np.round(np.asarray(y, dtype=float)).astype(int)

    image = np.zeros((context.img_size, context.img_size), dtype=float)
    for dy, dx in context.spot_offsets:
        xj = xi + dx
        yj = yi + dy
        valid = (xj >= 0) & (xj < context.img_size) & (yj >= 0) & (yj < context.img_size)
        np.add.at(image, (yj[valid], xj[valid]), 1.0)
    return image


def fit_circle_to_points(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("x and y must have the same length.")
    if x.size < 3:
        raise ValueError("At least 3 points are required to fit a circle.")

    design = np.column_stack([x, y, np.ones_like(x)])
    rhs = -(x**2 + y**2)
    coeffs, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    a, b, c = coeffs

    center_x = -0.5 * float(a)
    center_y = -0.5 * float(b)
    radius_sq = center_x**2 + center_y**2 - float(c)
    radius = np.sqrt(max(radius_sq, 0.0))
    return center_x, center_y, float(radius)


def compute_thresholds(
    profiles: np.ndarray,
    threshold_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    profiles = np.asarray(profiles, dtype=float)
    if profiles.ndim == 1:
        profiles = profiles[None, :]
    x_positions = np.arange(profiles.shape[1], dtype=float) + 0.5
    cumulative = np.cumsum(profiles, axis=1)
    totals = cumulative[:, -1]

    thresholds = np.full(profiles.shape[0], x_positions[-1], dtype=float)
    nonzero = totals > 0
    if np.any(nonzero):
        fractions = cumulative[nonzero] / totals[nonzero, None]
        indices = np.argmax(fractions >= threshold_fraction, axis=1)
        thresholds[nonzero] = x_positions[indices]
    return thresholds, x_positions


def normalize_rows(profiles: np.ndarray) -> np.ndarray:
    profiles = np.asarray(profiles, dtype=float)
    row_max = profiles.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    return profiles / row_max


def _select_quantile_rows(matrix: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D.")
    if matrix.shape[0] == 0:
        raise ValueError("matrix must contain at least one row.")
    indices = np.clip(np.round(quantiles * (matrix.shape[0] - 1)).astype(int), 0, matrix.shape[0] - 1)
    return matrix[indices]


def _smooth_profiles_for_peak_detection(
    matrix: np.ndarray,
    peak_smoothing_sigma_bins: float,
) -> np.ndarray:
    peak_smoothing_sigma_bins = float(peak_smoothing_sigma_bins)
    if peak_smoothing_sigma_bins <= 0.0:
        return matrix
    return gaussian_filter1d(matrix, sigma=peak_smoothing_sigma_bins, axis=1, mode="nearest")


def _compute_row_shape_statistics(
    matrix: np.ndarray,
    x_positions: np.ndarray,
    *,
    peak_smoothing_sigma_bins: float = 0.0,
) -> dict[str, np.ndarray]:
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D.")
    if matrix.shape[1] != x_positions.shape[0]:
        raise ValueError("matrix width must match the length of x_positions.")

    # Smooth only for peak detection so peak quantiles are less sensitive to
    # one-bin noise, while the stored profiles and row areas remain unchanged.
    peak_detection_matrix = _smooth_profiles_for_peak_detection(
        matrix,
        peak_smoothing_sigma_bins=peak_smoothing_sigma_bins,
    )
    peak_indices = np.argmax(peak_detection_matrix, axis=1)
    peak_positions = x_positions[peak_indices]
    row_area = np.trapz(matrix, x=x_positions, axis=1)

    row_max = matrix.max(axis=1)
    positive = row_max > 0
    halfmax_left_indices = peak_indices.copy()
    halfmax_right_indices = peak_indices.copy()

    if np.any(positive):
        halfmax_mask = matrix[positive] >= (0.5 * row_max[positive])[:, None]
        halfmax_left_indices[positive] = np.argmax(halfmax_mask, axis=1)
        halfmax_right_indices[positive] = matrix.shape[1] - 1 - np.argmax(halfmax_mask[:, ::-1], axis=1)

    halfmax_left_radii = x_positions[halfmax_left_indices]
    halfmax_right_radii = x_positions[halfmax_right_indices]
    fwhm = halfmax_right_radii - halfmax_left_radii
    left_half_width = peak_positions - halfmax_left_radii
    right_half_width = halfmax_right_radii - peak_positions

    return {
        "peak_positions": peak_positions,
        "row_area": row_area,
        "halfmax_left_radii": halfmax_left_radii,
        "halfmax_right_radii": halfmax_right_radii,
        "fwhm": fwhm,
        "left_half_width": left_half_width,
        "right_half_width": right_half_width,
    }


def compute_profile_radius_metrics(
    profiles: np.ndarray,
    *,
    threshold_fraction: float,
    peak_smoothing_sigma_bins: float = 0.0,
) -> dict[str, np.ndarray]:
    thresholds, x_positions = compute_thresholds(profiles, threshold_fraction=threshold_fraction)
    row_shape_stats = _compute_row_shape_statistics(
        np.asarray(profiles, dtype=float),
        x_positions,
        peak_smoothing_sigma_bins=peak_smoothing_sigma_bins,
    )
    return {
        "thresholds": thresholds,
        "x_positions": x_positions,
        **row_shape_stats,
    }


def prepare_heatmap_features(
    profiles: np.ndarray,
    *,
    condition_name: str,
    threshold_fraction: float,
    normalize_each_row: bool = True,
    drop_first_sorted_rows: int = 0,
    row_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_ROW_QUANTILES,
    threshold_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLD_QUANTILES,
    peak_smoothing_sigma_bins: float = 0.0,
) -> PreparedHeatmapData:
    profiles = np.asarray(profiles, dtype=float)
    if profiles.ndim != 2 or profiles.shape[0] == 0:
        raise ValueError("profiles must be a non-empty 2D array.")

    thresholds, x_positions = compute_thresholds(profiles, threshold_fraction=threshold_fraction)
    order = np.argsort(thresholds)
    sorted_profiles = profiles[order]
    sorted_thresholds = thresholds[order]

    display_matrix = sorted_profiles[::-1]
    thresholds_plot = sorted_thresholds[::-1]
    if normalize_each_row:
        display_matrix = normalize_rows(display_matrix)

    drop_first_sorted_rows = int(max(drop_first_sorted_rows, 0))
    if drop_first_sorted_rows:
        if drop_first_sorted_rows >= display_matrix.shape[0]:
            raise ValueError("drop_first_sorted_rows must be smaller than the number of rows.")
        display_matrix = display_matrix[drop_first_sorted_rows:]
        thresholds_plot = thresholds_plot[drop_first_sorted_rows:]

    row_quantiles_array = np.asarray(row_quantiles, dtype=float)
    threshold_quantiles_array = np.asarray(threshold_quantiles, dtype=float)
    quantile_profiles = _select_quantile_rows(display_matrix, row_quantiles_array)
    row_shape_stats = _compute_row_shape_statistics(
        display_matrix,
        x_positions,
        peak_smoothing_sigma_bins=peak_smoothing_sigma_bins,
    )

    return PreparedHeatmapData(
        condition_name=condition_name,
        raw_profiles=profiles,
        display_matrix=display_matrix,
        thresholds=thresholds_plot,
        threshold_quantile_axis=threshold_quantiles_array,
        threshold_quantiles=np.quantile(thresholds_plot, threshold_quantiles_array),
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
        peak_smoothing_sigma_bins=float(peak_smoothing_sigma_bins),
    )


def trim_prepared_heatmap_display(
    prepared: PreparedHeatmapData,
    *,
    drop_top_display_rows: int = 0,
    drop_bottom_display_rows: int = 0,
) -> PreparedHeatmapData:
    drop_top_display_rows = int(max(drop_top_display_rows, 0))
    drop_bottom_display_rows = int(max(drop_bottom_display_rows, 0))

    n_rows = prepared.display_matrix.shape[0]
    if drop_top_display_rows + drop_bottom_display_rows >= n_rows:
        raise ValueError("The requested display-row trim removes all rows.")

    start = drop_top_display_rows
    stop = n_rows - drop_bottom_display_rows if drop_bottom_display_rows else n_rows

    display_matrix = prepared.display_matrix[start:stop]
    thresholds_plot = prepared.thresholds[start:stop]
    row_quantiles_array = prepared.row_quantiles
    threshold_quantiles_array = prepared.threshold_quantile_axis
    quantile_profiles = _select_quantile_rows(display_matrix, row_quantiles_array)
    row_shape_stats = _compute_row_shape_statistics(
        display_matrix,
        prepared.x_positions,
        peak_smoothing_sigma_bins=prepared.peak_smoothing_sigma_bins,
    )

    return PreparedHeatmapData(
        condition_name=prepared.condition_name,
        raw_profiles=prepared.raw_profiles,
        display_matrix=display_matrix,
        thresholds=thresholds_plot,
        threshold_quantile_axis=threshold_quantiles_array,
        threshold_quantiles=np.quantile(thresholds_plot, threshold_quantiles_array),
        peak_quantiles=np.quantile(row_shape_stats["peak_positions"], threshold_quantiles_array),
        x_positions=prepared.x_positions,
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
        peak_smoothing_sigma_bins=prepared.peak_smoothing_sigma_bins,
    )


def extract_profile_from_image_via_growing_discs(
    image: np.ndarray,
    context: SimulationContext,
) -> np.ndarray:
    flat_sorted = image.ravel()[context.disc_sort_order]
    cumulative_sorted = np.cumsum(flat_sorted, dtype=float)
    disc_sums = np.zeros(context.max_plot_radius, dtype=float)
    valid = context.disc_stop_indices >= 0
    if np.any(valid):
        disc_sums[valid] = cumulative_sorted[context.disc_stop_indices[valid]]

    annulus_sum = np.diff(np.concatenate(([0.0], disc_sums)))
    intensity = annulus_sum / context.dA[: context.max_plot_radius]
    return intensity


def extract_profile_from_image_around_center(
    image: np.ndarray,
    context: SimulationContext,
    *,
    center_y: float,
    center_x: float,
) -> np.ndarray:
    shift_y = float(context.center) - float(center_y)
    shift_x = float(context.center) - float(center_x)
    if abs(shift_y) < 1e-12 and abs(shift_x) < 1e-12:
        return extract_profile_from_image_via_growing_discs(image, context)

    shifted_image = ndimage_shift(
        image,
        shift=(shift_y, shift_x),
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    return extract_profile_from_image_via_growing_discs(shifted_image, context)


def apply_center_jitter_to_image(
    image: np.ndarray,
    *,
    center_jitter_sd: float,
    rng: np.random.Generator,
) -> np.ndarray:
    center_jitter_sd = float(center_jitter_sd)
    if center_jitter_sd <= 0.0:
        return image

    # Interpret center jitter as an offset between the true pore center and the
    # center used for radial extraction. Re-extracting around an offset center
    # is equivalent to shifting the image before using the fixed extraction
    # center stored in the simulation context.
    estimated_center_offset_yx = rng.normal(loc=0.0, scale=center_jitter_sd, size=2)
    return ndimage_shift(
        image,
        shift=-estimated_center_offset_yx,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )


def apply_render_smoothing_to_image(
    image: np.ndarray,
    *,
    render_smoothing_sigma_px: float,
) -> np.ndarray:
    render_smoothing_sigma_px = float(render_smoothing_sigma_px)
    if render_smoothing_sigma_px <= 0.0:
        return image

    original_sum = float(np.sum(image))
    smoothed = gaussian_filter(
        image,
        sigma=render_smoothing_sigma_px,
        mode="constant",
        cval=0.0,
        truncate=4.0,
    )
    smoothed_sum = float(np.sum(smoothed))
    if original_sum > 0.0 and smoothed_sum > 0.0:
        smoothed *= original_sum / smoothed_sum
    return smoothed


def simulate_profiles(
    *,
    model_family: str,
    parameters: Mapping[str, float],
    context: SimulationContext,
    n_runs: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    max_offset = float(parameters.get("max_offset", 100.0))
    center_jitter_sd = max(0.0, float(parameters.get("center_jitter_sd", 0.0)))
    profile_sigma_px = get_profile_sigma_px(parameters)

    profiles = np.zeros((n_runs, context.max_plot_radius), dtype=float)

    for run in range(n_runs):
        n_spots = sample_spot_count(parameters, rng)
        angles = rng.uniform(0.0, 2.0 * np.pi, n_spots)
        if model_family == "gaussian":
            ring_radius = float(parameters["ring_radius"])
            radius_sigma = get_radius_sigma(parameters)
            delta_r = sample_truncated_gaussian(n=n_spots, sigma=radius_sigma, max_offset=max_offset, rng=rng)
        elif model_family == "gaussian_plus_outer_ring":
            ring_radius = float(parameters["ring_radius"])
            radius_sigma = get_radius_sigma(parameters)
            delta_r = sample_truncated_gaussian(n=n_spots, sigma=radius_sigma, max_offset=max_offset, rng=rng)

            inner_radius = ring_radius + delta_r
            inner_x = context.center + inner_radius * np.cos(angles)
            inner_y = context.center + inner_radius * np.sin(angles)

            outer_n_spots = sample_outer_spot_count(parameters, rng)
            outer_ring_radius = float(parameters["outer_ring_radius"])
            outer_ring_sigma = max(1e-6, float(parameters["outer_ring_sigma"]))
            if outer_n_spots > 0:
                outer_angles = rng.uniform(0.0, 2.0 * np.pi, outer_n_spots)
                outer_delta_r = sample_truncated_gaussian(
                    n=outer_n_spots,
                    sigma=outer_ring_sigma,
                    max_offset=max_offset,
                    rng=rng,
                )
                outer_radius = outer_ring_radius + outer_delta_r
                outer_x = context.center + outer_radius * np.cos(outer_angles)
                outer_y = context.center + outer_radius * np.sin(outer_angles)
            else:
                outer_x = np.empty(0, dtype=float)
                outer_y = np.empty(0, dtype=float)
            x = np.concatenate([inner_x, outer_x])
            y = np.concatenate([inner_y, outer_y])
        elif model_family == "gaussian_radius_distribution":
            ring_radius_mean = float(parameters["ring_radius_mean"])
            radius_sd = max(0.0, float(parameters["radius_sd"]))
            if radius_sd <= 0.0:
                ring_radius = float(ring_radius_mean)
            else:
                ring_radius = max(0.0, float(rng.normal(ring_radius_mean, radius_sd)))
            profile_sigma = get_profile_sigma(parameters)
            delta_r = sample_truncated_gaussian(n=n_spots, sigma=profile_sigma, max_offset=max_offset, rng=rng)
        elif model_family == "two_state_gaussian":
            p_open = float(np.clip(parameters["p_open"], 0.0, 1.0))
            closed_radius_mean = float(parameters["closed_radius_mean"])
            open_radius_mean = float(parameters["open_radius_mean"])
            shared_state_radius_sd = parameters.get("state_radius_sd")
            closed_radius_sd = max(
                1e-6,
                float(parameters["closed_radius_sd"] if "closed_radius_sd" in parameters else shared_state_radius_sd),
            )
            open_radius_sd = max(
                1e-6,
                float(parameters["open_radius_sd"] if "open_radius_sd" in parameters else shared_state_radius_sd),
            )
            radius_sigma = get_radius_sigma(parameters)

            if rng.uniform() < p_open:
                ring_radius = rng.normal(open_radius_mean, open_radius_sd)
            else:
                ring_radius = rng.normal(closed_radius_mean, closed_radius_sd)

            delta_r = sample_truncated_gaussian(n=n_spots, sigma=radius_sigma, max_offset=max_offset, rng=rng)
        elif model_family == "gennorm":
            ring_radius = float(parameters["ring_radius"])
            beta = max(0.2, float(parameters["beta"]))
            scale = max(1e-6, float(parameters["scale"]))
            delta_r = sample_truncated_gennorm(
                n=n_spots,
                beta=beta,
                scale=scale,
                max_offset=max_offset,
                rng=rng,
            )
        else:
            raise ValueError(
                "model_family must be 'gaussian', 'gaussian_plus_outer_ring', 'gaussian_radius_distribution', "
                "'two_state_gaussian', or 'gennorm'."
            )

        if model_family != "gaussian_plus_outer_ring":
            radius = ring_radius + delta_r
            x = context.center + radius * np.cos(angles)
            y = context.center + radius * np.sin(angles)
        xi = np.round(x).astype(int)
        yi = np.round(y).astype(int)

        image = np.zeros((context.img_size, context.img_size), dtype=float)
        for dy, dx in context.spot_offsets:
            xj = xi + dx
            yj = yi + dy
            valid = (xj >= 0) & (xj < context.img_size) & (yj >= 0) & (yj < context.img_size)
            np.add.at(image, (yj[valid], xj[valid]), 1.0)

        rendered_image = apply_render_smoothing_to_image(
            image,
            render_smoothing_sigma_px=profile_sigma_px,
        )
        extracted_image = apply_center_jitter_to_image(
            rendered_image,
            center_jitter_sd=center_jitter_sd,
            rng=rng,
        )
        profiles[run] = extract_profile_from_image_via_growing_discs(extracted_image, context)

    return profiles


def simulate_prepared_heatmap(
    *,
    model_family: str,
    parameters: Mapping[str, float],
    context: SimulationContext,
    n_runs: int,
    seed: int,
    condition_name: str = "simulation",
    drop_first_sorted_rows: int = 0,
    row_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_ROW_QUANTILES,
    threshold_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLD_QUANTILES,
    peak_smoothing_sigma_bins: float = 0.0,
) -> PreparedHeatmapData:
    profiles = simulate_profiles(
        model_family=model_family,
        parameters=parameters,
        context=context,
        n_runs=n_runs,
        seed=seed,
    )
    return prepare_heatmap_features(
        profiles,
        condition_name=condition_name,
        threshold_fraction=context.threshold_fraction,
        normalize_each_row=context.normalize_each_row,
        drop_first_sorted_rows=drop_first_sorted_rows,
        row_quantiles=row_quantiles,
        threshold_quantiles=threshold_quantiles,
        peak_smoothing_sigma_bins=peak_smoothing_sigma_bins,
    )


def simulate_prepared_heatmap_with_supersampling(
    *,
    model_family: str,
    parameters: Mapping[str, float],
    context: SimulationContext,
    n_runs: int,
    seed: int,
    condition_name: str = "simulation",
    drop_first_sorted_rows: int = 0,
    row_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_ROW_QUANTILES,
    threshold_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLD_QUANTILES,
    peak_smoothing_sigma_bins: float = 0.0,
    supersample_factor: int = 1,
) -> PreparedHeatmapData:
    supersample_factor = int(max(1, supersample_factor))
    if supersample_factor == 1:
        return simulate_prepared_heatmap(
            model_family=model_family,
            parameters=parameters,
            context=context,
            n_runs=n_runs,
            seed=seed,
            condition_name=condition_name,
            drop_first_sorted_rows=drop_first_sorted_rows,
            row_quantiles=row_quantiles,
            threshold_quantiles=threshold_quantiles,
            peak_smoothing_sigma_bins=peak_smoothing_sigma_bins,
        )

    supersampled_context = build_supersampled_context_from_base(
        context,
        factor=supersample_factor,
    )
    supersampled_parameters = scale_spatial_parameters(
        parameters,
        factor=supersample_factor,
    )
    supersampled_profiles = simulate_profiles(
        model_family=model_family,
        parameters=supersampled_parameters,
        context=supersampled_context,
        n_runs=n_runs,
        seed=seed,
    )
    collapsed_profiles = collapse_supersampled_profiles_to_base_bins(
        supersampled_profiles,
        supersampled_context=supersampled_context,
        base_context=context,
        factor=supersample_factor,
    )
    return prepare_heatmap_features(
        collapsed_profiles,
        condition_name=condition_name,
        threshold_fraction=context.threshold_fraction,
        normalize_each_row=context.normalize_each_row,
        drop_first_sorted_rows=drop_first_sorted_rows,
        row_quantiles=row_quantiles,
        threshold_quantiles=threshold_quantiles,
        peak_smoothing_sigma_bins=peak_smoothing_sigma_bins,
    )


def compare_prepared_heatmaps(
    observed: PreparedHeatmapData,
    simulated: PreparedHeatmapData,
    *,
    weights: Mapping[str, float] | None = None,
) -> dict[str, float]:
    if weights is None:
        weights = {
            "quantile_profile_mse": 1.0,
            "mean_profile_mse": 0.5,
            "std_profile_mse": 0.25,
            "threshold_quantile_mse": 0.75,
            "peak_quantile_mse": 0.50,
        }

    common_n_bins = min(int(observed.x_positions.size), int(simulated.x_positions.size))
    if common_n_bins <= 0:
        raise ValueError("Observed and simulated profiles must both contain at least one radius bin.")

    observed_x = observed.x_positions[:common_n_bins]
    simulated_x = simulated.x_positions[:common_n_bins]
    if not np.allclose(observed_x, simulated_x):
        raise ValueError("Observed and simulated x positions must align over the shared comparison range.")

    observed_quantile_profiles = observed.quantile_profiles[:, :common_n_bins]
    simulated_quantile_profiles = simulated.quantile_profiles[:, :common_n_bins]
    observed_mean_profile = observed.mean_profile[:common_n_bins]
    simulated_mean_profile = simulated.mean_profile[:common_n_bins]
    observed_std_profile = observed.std_profile[:common_n_bins]
    simulated_std_profile = simulated.std_profile[:common_n_bins]

    radius_scale = float(observed_x[-1]) if observed_x.size else 1.0
    metrics = {
        "quantile_profile_mse": float(np.mean((simulated_quantile_profiles - observed_quantile_profiles) ** 2)),
        "mean_profile_mse": float(np.mean((simulated_mean_profile - observed_mean_profile) ** 2)),
        "std_profile_mse": float(np.mean((simulated_std_profile - observed_std_profile) ** 2)),
        "threshold_quantile_mse": float(
            np.mean(((simulated.threshold_quantiles - observed.threshold_quantiles) / radius_scale) ** 2)
        ),
        "peak_quantile_mse": float(
            np.mean(((simulated.peak_quantiles - observed.peak_quantiles) / radius_scale) ** 2)
        ),
    }
    metrics["total_loss"] = float(sum(float(weights[name]) * metrics[name] for name in weights))
    return metrics


def default_bounds_for_model(model_family: str) -> dict[str, tuple[float, float]]:
    if model_family == "gaussian":
        return {
            "ring_radius": (20.0, 50.0),
            "sigma": (1.0, 20.0),
            "profile_sigma_px": (0.0, 2.0),
            "center_jitter_sd": (0.0, 12.0),
            "n_spots": (10.0, 90.0),
        }
    if model_family == "gaussian_plus_outer_ring":
        return {
            "ring_radius": (20.0, 50.0),
            "sigma": (1.0, 20.0),
            "outer_ring_radius": (30.0, 60.0),
            "outer_ring_sigma": (0.5, 8.0),
            "outer_n_spots_mean": (0.0, 30.0),
            "outer_n_spots_sd": (0.0, 5.0),
            "profile_sigma_px": (0.0, 2.0),
            "center_jitter_sd": (0.0, 12.0),
            "n_spots": (10.0, 90.0),
        }
    if model_family == "gaussian_radius_distribution":
        return {
            "ring_radius_mean": (20.0, 50.0),
            "radius_sd": (0.0, 8.0),
            "profile_sigma": (1.0, 20.0),
            "profile_sigma_px": (0.0, 2.0),
            "center_jitter_sd": (0.0, 12.0),
            "n_spots": (10.0, 90.0),
        }
    if model_family == "two_state_gaussian":
        return {
            "closed_radius_mean": (20.0, 40.0),
            "open_radius_mean": (20.0, 45.0),
            "closed_radius_sd": (0.5, 8.0),
            "open_radius_sd": (0.5, 8.0),
            "sigma": (1.0, 20.0),
            "profile_sigma_px": (0.0, 2.0),
            "center_jitter_sd": (0.0, 12.0),
            "p_open": (0.01, 0.99),
            "n_spots": (10.0, 90.0),
        }
    if model_family == "gennorm":
        return {
            "ring_radius": (20.0, 50.0),
            "beta": (0.5, 8.0),
            "scale": (1.0, 20.0),
            "n_spots": (10.0, 90.0),
        }
    raise ValueError(
        "model_family must be 'gaussian', 'gaussian_plus_outer_ring', 'gaussian_radius_distribution', "
        "'two_state_gaussian', or 'gennorm'."
    )


def random_parameter_search(
    *,
    observed: PreparedHeatmapData,
    model_family: str,
    context: SimulationContext,
    bounds: Mapping[str, tuple[float, float]],
    n_candidates: int,
    n_sim_runs: int,
    seed: int,
    n_repeats: int = 1,
    fixed_parameters: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
    drop_first_sorted_rows: int = 0,
    row_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_ROW_QUANTILES,
    threshold_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLD_QUANTILES,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fixed_parameters = {} if fixed_parameters is None else dict(fixed_parameters)
    free_bounds = {
        name: interval
        for name, interval in bounds.items()
        if name not in fixed_parameters
    }
    parameter_names = list(dict.fromkeys([*bounds.keys(), *fixed_parameters.keys()]))

    records: list[dict[str, float | int | str]] = []
    for candidate_index in range(n_candidates):
        parameters = {
            name: float(rng.uniform(low, high))
            for name, (low, high) in free_bounds.items()
        }
        parameters.update(fixed_parameters)

        metric_history: list[dict[str, float]] = []
        for repeat_index in range(n_repeats):
            simulated = simulate_prepared_heatmap(
                model_family=model_family,
                parameters=parameters,
                context=context,
                n_runs=n_sim_runs,
                seed=seed + candidate_index * 1000 + repeat_index,
                condition_name=observed.condition_name,
                drop_first_sorted_rows=drop_first_sorted_rows,
                row_quantiles=row_quantiles,
                threshold_quantiles=threshold_quantiles,
            )
            metric_history.append(compare_prepared_heatmaps(observed, simulated, weights=weights))

        averaged_metrics = {
            key: float(np.mean([metrics[key] for metrics in metric_history]))
            for key in metric_history[0]
        }
        record: dict[str, float | int | str] = {
            "condition_name": observed.condition_name,
            "model_family": model_family,
            "candidate_index": candidate_index,
            "n_sim_runs": int(n_sim_runs),
            "n_repeats": int(n_repeats),
        }
        for name in parameter_names:
            record[name] = float(parameters[name])
        if "n_spots" in parameters:
            record["n_spots_rounded"] = int(round(float(parameters["n_spots"])))
        if "n_spots_mean" in parameters:
            record["n_spots_mean_rounded"] = int(round(float(parameters["n_spots_mean"])))
        record.update(averaged_metrics)
        records.append(record)

    results = pd.DataFrame.from_records(records)
    return results.sort_values("total_loss", ascending=True).reset_index(drop=True)


def row_to_parameter_dict(row: pd.Series, model_family: str) -> dict[str, float]:
    if model_family == "gaussian":
        names = [
            name
            for name in [
                "ring_radius",
                "sigma",
                "radius_sigma",
                "center_jitter_sd",
                "profile_sigma_px",
                "render_smoothing_sigma_px",
                "n_spots",
                "n_spots_mean",
                "n_spots_dispersion",
            ]
            if name in row
        ]
    elif model_family == "gaussian_plus_outer_ring":
        names = [
            name
            for name in [
                "ring_radius",
                "sigma",
                "radius_sigma",
                "outer_ring_radius",
                "outer_ring_sigma",
                "outer_n_spots",
                "outer_n_spots_mean",
                "outer_n_spots_sd",
                "center_jitter_sd",
                "profile_sigma_px",
                "render_smoothing_sigma_px",
                "n_spots",
                "n_spots_mean",
                "n_spots_dispersion",
            ]
            if name in row
        ]
    elif model_family == "gaussian_radius_distribution":
        names = [
            name
            for name in [
                "ring_radius_mean",
                "radius_sd",
                "profile_sigma",
                "profile_sigma_px",
                "center_jitter_sd",
                "n_spots",
                "n_spots_mean",
                "n_spots_dispersion",
            ]
            if name in row
        ]
    elif model_family == "two_state_gaussian":
        names = [
            name
            for name in [
                "closed_radius_mean",
                "open_radius_mean",
                "closed_radius_sd",
                "open_radius_sd",
                "state_radius_sd",
                "sigma",
                "radius_sigma",
                "center_jitter_sd",
                "profile_sigma_px",
                "render_smoothing_sigma_px",
                "p_open",
                "n_spots",
                "n_spots_mean",
                "n_spots_dispersion",
                "n_spots_min",
                "n_spots_max",
            ]
            if name in row
        ]
    elif model_family == "gennorm":
        names = [name for name in ["ring_radius", "beta", "scale", "n_spots", "n_spots_mean", "n_spots_dispersion"] if name in row]
    else:
        raise ValueError(
            "model_family must be 'gaussian', 'gaussian_plus_outer_ring', 'gaussian_radius_distribution', "
            "'two_state_gaussian', or 'gennorm'."
        )
    parameters = {name: float(row[name]) for name in names}
    if "n_spots" in parameters:
        parameters["n_spots"] = float(round(parameters["n_spots"]))
    return parameters


def gaussian_prior_penalty(
    parameters: Mapping[str, float],
    priors: Mapping[str, tuple[float, float] | tuple[float, float, float]],
) -> float:
    total = 0.0
    for name, values in priors.items():
        if len(values) == 2:
            mean, sd = values
            weight = 1.0
        elif len(values) == 3:
            mean, sd, weight = values
        else:
            raise ValueError("Each prior must be (mean, sd) or (mean, sd, weight).")
        sd = max(float(sd), 1e-12)
        weight = float(weight)
        total += weight * ((float(parameters[name]) - float(mean)) / sd) ** 2
    return float(total)


def _expand_condition_spec(
    conditions: list[str],
    spec: Mapping[str, object] | None,
) -> dict[str, dict[str, object]]:
    if spec is None:
        return {condition: {} for condition in conditions}
    if all(isinstance(value, Mapping) for value in spec.values()):
        return {
            condition: dict(spec.get(condition, {}))  # type: ignore[arg-type]
            for condition in conditions
        }
    return {condition: dict(spec) for condition in conditions}  # type: ignore[arg-type]


def random_joint_parameter_search(
    *,
    observed_by_condition: Mapping[str, PreparedHeatmapData],
    model_family: str,
    context: SimulationContext,
    shared_bounds: Mapping[str, tuple[float, float]],
    condition_bounds: Mapping[str, object] | None,
    n_candidates: int,
    n_sim_runs: int,
    seed: int,
    n_repeats: int = 1,
    fixed_shared_parameters: Mapping[str, float] | None = None,
    fixed_condition_parameters: Mapping[str, object] | None = None,
    weights: Mapping[str, float] | None = None,
    drop_first_sorted_rows: int = 0,
    row_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_ROW_QUANTILES,
    threshold_quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLD_QUANTILES,
    shared_prior_penalty_fn: Callable[[Mapping[str, float]], float] | None = None,
    progress_every: int | None = None,
    progress_label: str | None = None,
) -> pd.DataFrame:
    conditions = list(observed_by_condition.keys())
    rng = np.random.default_rng(seed)
    progress_every = None if progress_every is None else max(1, int(progress_every))
    progress_label = "joint search" if progress_label is None else str(progress_label)
    start_time = time.perf_counter()
    best_joint_loss = np.inf

    fixed_shared_parameters = {} if fixed_shared_parameters is None else dict(fixed_shared_parameters)
    fixed_condition_map = _expand_condition_spec(conditions, fixed_condition_parameters)
    condition_bounds_map = _expand_condition_spec(conditions, condition_bounds)

    shared_free_bounds = {
        name: interval
        for name, interval in shared_bounds.items()
        if name not in fixed_shared_parameters
    }

    condition_free_bounds_map: dict[str, dict[str, tuple[float, float]]] = {}
    for condition in conditions:
        fixed_for_condition = {
            name: float(value)
            for name, value in fixed_condition_map[condition].items()
        }
        condition_free_bounds_map[condition] = {
            name: interval
            for name, interval in condition_bounds_map[condition].items()
            if name not in fixed_for_condition
        }

    records: list[dict[str, float | int | str]] = []
    for candidate_index in range(n_candidates):
        shared_parameters = {
            name: float(rng.uniform(low, high))
            for name, (low, high) in shared_free_bounds.items()
        }
        shared_parameters.update({name: float(value) for name, value in fixed_shared_parameters.items()})

        condition_parameters: dict[str, dict[str, float]] = {}
        for condition in conditions:
            sampled = {
                name: float(rng.uniform(low, high))
                for name, (low, high) in condition_free_bounds_map[condition].items()
            }
            sampled.update({name: float(value) for name, value in fixed_condition_map[condition].items()})
            condition_parameters[condition] = sampled

        aggregate_metrics_by_name: dict[str, list[float]] = {}
        repeat_joint_losses: list[float] = []

        per_condition_metric_history: dict[str, list[dict[str, float]]] = {condition: [] for condition in conditions}
        for repeat_index in range(n_repeats):
            repeat_condition_losses: list[float] = []
            for condition in conditions:
                observed = observed_by_condition[condition]
                parameters = {**shared_parameters, **condition_parameters[condition]}
                simulated = simulate_prepared_heatmap(
                    model_family=model_family,
                    parameters=parameters,
                    context=context,
                    n_runs=n_sim_runs,
                    seed=seed + candidate_index * 1000 + repeat_index * 100 + conditions.index(condition),
                    condition_name=condition,
                    drop_first_sorted_rows=drop_first_sorted_rows,
                    row_quantiles=row_quantiles,
                    threshold_quantiles=threshold_quantiles,
                )
                metrics = compare_prepared_heatmaps(observed, simulated, weights=weights)
                per_condition_metric_history[condition].append(metrics)
                repeat_condition_losses.append(metrics["total_loss"])
                for metric_name, metric_value in metrics.items():
                    aggregate_metrics_by_name.setdefault(metric_name, []).append(float(metric_value))

            prior_penalty = 0.0 if shared_prior_penalty_fn is None else float(shared_prior_penalty_fn(shared_parameters))
            repeat_joint_losses.append(float(np.mean(repeat_condition_losses)) + prior_penalty)

        record: dict[str, float | int | str] = {
            "model_family": model_family,
            "candidate_index": candidate_index,
            "n_sim_runs": int(n_sim_runs),
            "n_repeats": int(n_repeats),
            "joint_total_loss": float(np.mean(repeat_joint_losses)),
            "mean_condition_total_loss": float(np.mean(aggregate_metrics_by_name["total_loss"])),
            "prior_penalty": 0.0
            if shared_prior_penalty_fn is None
            else float(shared_prior_penalty_fn(shared_parameters)),
        }

        for name, value in shared_parameters.items():
            record[name] = float(value)
        if "n_spots" in shared_parameters:
            record["n_spots_rounded"] = int(round(float(shared_parameters["n_spots"])))
        if "n_spots_mean" in shared_parameters:
            record["n_spots_mean_rounded"] = int(round(float(shared_parameters["n_spots_mean"])))

        for condition in conditions:
            prefix = slugify_name(condition)
            for name, value in condition_parameters[condition].items():
                record[f"{prefix}__{name}"] = float(value)
            averaged_metrics = {
                key: float(np.mean([metrics[key] for metrics in per_condition_metric_history[condition]]))
                for key in per_condition_metric_history[condition][0]
            }
            for metric_name, metric_value in averaged_metrics.items():
                record[f"{prefix}__{metric_name}"] = float(metric_value)

        records.append(record)
        best_joint_loss = min(best_joint_loss, float(record["joint_total_loss"]))

        completed = candidate_index + 1
        should_report = progress_every is not None and (
            completed % progress_every == 0 or completed == n_candidates
        )
        if should_report:
            elapsed = time.perf_counter() - start_time
            average_per_candidate = elapsed / max(completed, 1)
            remaining = max(n_candidates - completed, 0) * average_per_candidate
            percent = 100.0 * completed / max(n_candidates, 1)
            print(
                f"[{progress_label}] {completed}/{n_candidates} candidates ({percent:.1f}%) | "
                f"elapsed {elapsed:.1f}s | ETA {remaining:.1f}s | "
                f"best_joint_loss {best_joint_loss:.4f}",
                flush=True,
            )

    results = pd.DataFrame.from_records(records)
    return results.sort_values("joint_total_loss", ascending=True).reset_index(drop=True)


def summarize_observed_conditions(observed_by_condition: Mapping[str, PreparedHeatmapData]) -> pd.DataFrame:
    rows = []
    for condition, prepared in observed_by_condition.items():
        rows.append(
            {
                "condition_name": condition,
                "n_profiles": prepared.n_profiles,
                "n_bins": int(prepared.display_matrix.shape[1]),
                "threshold_min": float(np.min(prepared.thresholds)),
                "threshold_median": float(np.median(prepared.thresholds)),
                "threshold_max": float(np.max(prepared.thresholds)),
                "row_area_median": float(np.median(prepared.row_area)),
                "fwhm_median": float(np.median(prepared.fwhm)),
            }
        )
    return pd.DataFrame(rows)


def plot_prepared_heatmap(
    ax: plt.Axes,
    prepared: PreparedHeatmapData,
    *,
    cmap: str = "viridis",
    title: str | None = None,
) -> None:
    image = ax.imshow(
        prepared.display_matrix,
        aspect="auto",
        cmap=cmap,
        origin="upper",
        extent=[float(prepared.x_positions[0]), float(prepared.x_positions[-1]), 1, prepared.n_profiles],
        vmin=0.0,
        vmax=1.0,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Radius bin")
    ax.set_ylabel("Sorted row")
    if title:
        ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def plot_fit_report(
    observed: PreparedHeatmapData,
    simulated: PreparedHeatmapData,
    *,
    metrics: Mapping[str, float] | None = None,
    title: str | None = None,
    cmap: str = "viridis",
) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))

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
        )
        ax.invert_yaxis()
        ax.set_title(panel_title)
        ax.set_xlabel("Radius bin")
        ax.set_ylabel("Sorted row")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    median_index = len(observed.row_quantiles) // 2
    median_quantile = float(observed.row_quantiles[median_index])
    axes[2].plot(observed.x_positions, observed.mean_profile, label="Observed mean", linewidth=2.0)
    axes[2].plot(simulated.x_positions, simulated.mean_profile, label="Simulated mean", linewidth=2.0)
    axes[2].plot(
        observed.x_positions,
        observed.quantile_profiles[median_index],
        "--",
        alpha=0.75,
        label=f"Observed q={median_quantile:.2f} row",
    )
    axes[2].plot(
        simulated.x_positions,
        simulated.quantile_profiles[median_index],
        "--",
        alpha=0.75,
        label=f"Simulated q={median_quantile:.2f} row",
    )
    axes[2].set_title("Profile summary")
    axes[2].set_xlabel("Radius bin")
    axes[2].set_ylabel("Row-normalized intensity")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend(frameon=False)

    quantile_axis = observed.threshold_quantile_axis
    axes[3].plot(quantile_axis, observed.threshold_quantiles, label="Observed 5% onset radius", linewidth=2.0)
    axes[3].plot(quantile_axis, simulated.threshold_quantiles, label="Simulated 5% onset radius", linewidth=2.0)
    axes[3].plot(quantile_axis, observed.peak_quantiles, label="Observed peak radius", linewidth=2.0)
    axes[3].plot(quantile_axis, simulated.peak_quantiles, label="Simulated peak radius", linewidth=2.0)
    axes[3].set_title("Radius quantiles")
    axes[3].set_xlabel("Quantile")
    axes[3].set_ylabel("Radius bin")
    axes[3].legend(frameon=False)

    if title:
        fig.suptitle(title, y=1.02)
    if metrics is not None:
        fig.text(0.5, -0.02, f"total_loss = {float(metrics['total_loss']):.4f}", ha="center")

    fig.tight_layout()
    return fig


def plot_row_shape_diagnostics(
    observed: PreparedHeatmapData,
    simulated: PreparedHeatmapData,
    *,
    quantiles: tuple[float, ...] | list[float] | np.ndarray = DEFAULT_THRESHOLD_QUANTILES,
    title: str | None = None,
) -> plt.Figure:
    quantile_axis = np.asarray(quantiles, dtype=float)
    metric_specs = [
        ("row_area", "Row area", "Normalized-area units"),
        ("fwhm", "FWHM", "Radius bin"),
        ("left_half_width", "Left half-width", "Radius bin"),
        ("right_half_width", "Right half-width", "Radius bin"),
    ]

    fig, axes = plt.subplots(1, len(metric_specs), figsize=(15.5, 3.8))
    for ax, (metric_name, panel_title, y_label) in zip(axes, metric_specs):
        observed_values = getattr(observed, metric_name)
        simulated_values = getattr(simulated, metric_name)
        ax.plot(quantile_axis, np.quantile(observed_values, quantile_axis), label="Observed", linewidth=2.0)
        ax.plot(quantile_axis, np.quantile(simulated_values, quantile_axis), label="Simulated", linewidth=2.0)
        ax.set_title(panel_title)
        ax.set_xlabel("Quantile")
        ax.set_ylabel(y_label)
        ax.legend(frameon=False)

    if title:
        fig.suptitle(title, y=1.04)
    fig.tight_layout()
    return fig
