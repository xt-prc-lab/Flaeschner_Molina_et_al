"""Test how pore tilt affects the Fig. 3 expectation-radius estimator.

The simulated pore matches ``SingleTiltedPore.ipynb``: a 50 nm ring carries
ten randomly positioned labels and each label contributes 15 localizations
with 5 nm isotropic localization uncertainty.  Each simulated localization
cloud is rasterized at 1 nm per pixel and evaluated with the same annular
normalization, five-bin rolling mean, and 40 nm cutoff used by
``Fig3.fig3_workflow.compute_expectation_radius``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SimulationConfig:
    diameter_nm: float = 50.0
    localization_sigma_nm: float = 5.0
    n_label_sites: int = 10
    localizations_per_site: int = 15
    image_size_px: int = 160
    pixel_size_nm: float = 1.0
    max_profile_radius_px: int = 80
    expectation_max_index: int = 40
    expectation_smooth_window: int = 5
    n_repeats: int = 1000
    seed: int = 4


def _simulate_cloud(rng: np.random.Generator, config: SimulationConfig) -> np.ndarray:
    radius = config.diameter_nm / 2.0
    angles = rng.uniform(0.0, 2.0 * np.pi, config.n_label_sites)
    centers = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    noise = rng.normal(
        0.0,
        config.localization_sigma_nm,
        size=(config.n_label_sites, config.localizations_per_site, 2),
    )
    return (centers[:, None, :] + noise).reshape(-1, 2)


def _project_cloud(points_nm: np.ndarray, tilt_deg: float, phase_deg: float = 0.0) -> np.ndarray:
    """Rotate in-plane by ``phase_deg``, then tilt about the x axis."""
    phase = np.deg2rad(phase_deg)
    rotation = np.array(
        [[np.cos(phase), -np.sin(phase)], [np.sin(phase), np.cos(phase)]],
        dtype=float,
    )
    projected = np.asarray(points_nm, dtype=float) @ rotation.T
    projected[:, 1] *= np.cos(np.deg2rad(tilt_deg))
    return projected


def _rasterize(points_nm: np.ndarray, config: SimulationConfig) -> np.ndarray:
    center = config.image_size_px / 2.0
    pixels = np.rint(points_nm / config.pixel_size_nm + center).astype(int)
    valid = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < config.image_size_px)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < config.image_size_px)
    )
    image = np.zeros((config.image_size_px, config.image_size_px), dtype=float)
    np.add.at(image, (pixels[valid, 1], pixels[valid, 0]), 1.0)
    return image


def _fit_pipeline_circle_center(image: np.ndarray) -> tuple[float, float]:
    """Match the unweighted nonzero-pixel circle fit in SingleAnalysis."""
    y_indices, x_indices = np.nonzero(image)
    if x_indices.size < 3:
        raise ValueError("At least three nonzero pixels are required for the circle fit.")

    def residual(center: np.ndarray) -> np.ndarray:
        radii = np.hypot(x_indices - center[0], y_indices - center[1])
        return radii - radii.mean()

    initial = np.array([x_indices.mean(), y_indices.mean()], dtype=float)
    result = least_squares(residual, initial)
    return float(result.x[0]), float(result.x[1])


def _pipeline_radial_trace(
    image: np.ndarray,
    center_xy: tuple[float, float],
    config: SimulationConfig,
) -> np.ndarray:
    """Return d(cumulative intensity)/d(area), as in Fig3 workflow."""
    yy, xx = np.indices(image.shape)
    distances = np.hypot(xx - center_xy[0], yy - center_xy[1])

    # diff of cumulative disks at integer radii corresponds to k < r <= k+1.
    annulus_index = np.floor(distances).astype(int)
    count = config.max_profile_radius_px
    intensity = np.bincount(
        annulus_index.ravel(), weights=image.ravel(), minlength=count
    )[:count]
    area = np.bincount(annulus_index.ravel(), minlength=count)[:count].astype(float)
    trace = np.divide(intensity, area, out=np.zeros_like(intensity), where=area > 0)
    maximum = np.nanmax(trace)
    return trace / maximum if np.isfinite(maximum) and maximum > 0 else np.zeros_like(trace)


def expectation_radius_nm(points_nm: np.ndarray, config: SimulationConfig) -> float:
    """Measure one localization cloud with the Fig. 3 expectation estimator."""
    image = _rasterize(points_nm, config)
    center = _fit_pipeline_circle_center(image)
    trace = _pipeline_radial_trace(image, center, config)
    smoothed = (
        pd.Series(trace)
        .rolling(
            window=config.expectation_smooth_window,
            center=True,
            min_periods=1,
        )
        .mean()
        .to_numpy()
    )[: config.expectation_max_index]
    total = np.nansum(smoothed)
    if not np.isfinite(total) or total <= 0:
        return np.nan
    radius_px = np.nansum(smoothed * np.arange(smoothed.size, dtype=float)) / total
    return float(radius_px * config.pixel_size_nm)


def simulate_paired_expectation_diameters(
    config: SimulationConfig,
    tilt_angles_deg: tuple[float, ...] = (0.0, 20.0),
) -> pd.DataFrame:
    """Use the identical random pore for every angle within each repeat."""
    rng = np.random.default_rng(config.seed)
    rows = []
    for repeat in range(config.n_repeats):
        cloud = _simulate_cloud(rng, config)
        phase_deg = rng.uniform(0.0, 180.0)
        for tilt_deg in tilt_angles_deg:
            projected = _project_cloud(cloud, tilt_deg=tilt_deg, phase_deg=phase_deg)
            rows.append(
                {
                    "repeat": repeat,
                    "phase_deg": phase_deg,
                    "tilt_deg": float(tilt_deg),
                    "expectation_radius_nm": expectation_radius_nm(projected, config),
                }
            )
    result = pd.DataFrame(rows)
    result["expectation_diameter_nm"] = 2.0 * result["expectation_radius_nm"]
    return result


def scan_exemplar_phase(
    config: SimulationConfig,
    tilt_deg: float = 20.0,
    phase_step_deg: float = 1.0,
) -> pd.DataFrame:
    """Rotate the notebook's seed-4 cloud relative to the tilt axis."""
    cloud = _simulate_cloud(np.random.default_rng(config.seed), config)
    phases = np.arange(0.0, 180.0 + 0.5 * phase_step_deg, phase_step_deg)
    rows = []
    for phase_deg in phases:
        untilted = expectation_radius_nm(
            _project_cloud(cloud, tilt_deg=0.0, phase_deg=phase_deg), config
        )
        tilted = expectation_radius_nm(
            _project_cloud(cloud, tilt_deg=tilt_deg, phase_deg=phase_deg), config
        )
        rows.append(
            {
                "phase_deg": phase_deg,
                "untilted_expectation_diameter_nm": 2.0 * untilted,
                "tilted_expectation_diameter_nm": 2.0 * tilted,
                "paired_change_nm": 2.0 * (tilted - untilted),
            }
        )
    return pd.DataFrame(rows)


def _summary_table(samples: pd.DataFrame) -> pd.DataFrame:
    return (
        samples.groupby("tilt_deg")["expectation_diameter_nm"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )


def make_figure(
    output_dir: str | Path | None = None,
    config: SimulationConfig | None = None,
    show: bool = False,
) -> dict:
    config = config or SimulationConfig()
    output_dir = Path(output_dir or Path(__file__).resolve().parent / "outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = simulate_paired_expectation_diameters(config)
    phase_scan = scan_exemplar_phase(config)
    summary = _summary_table(samples)

    pivot = samples.pivot(index="repeat", columns="tilt_deg", values="expectation_diameter_nm")
    paired_change = pivot[20.0] - pivot[0.0]

    exemplar = _simulate_cloud(np.random.default_rng(config.seed), config)
    projected_clouds = {
        angle: _project_cloud(exemplar, tilt_deg=angle, phase_deg=0.0)
        for angle in (0.0, 20.0)
    }

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    radius = config.diameter_nm / 2.0
    outline_angle = np.linspace(0, 2 * np.pi, 600)

    for ax, tilt_deg, label in zip(axes[0], (0.0, 20.0), ("a", "b")):
        cloud = projected_clouds[tilt_deg]
        compression = np.cos(np.deg2rad(tilt_deg))
        ax.plot(
            radius * np.cos(outline_angle),
            radius * compression * np.sin(outline_angle),
            color="#2468a2",
            lw=1.5,
        )
        ax.scatter(cloud[:, 0], cloud[:, 1], s=6, color="#4c9bd3", alpha=0.55, linewidths=0)
        ax.axhline(0, color="#d6274f", lw=1.3)
        ax.set_title(f"Tilt = {tilt_deg:.0f} degrees")
        ax.set_aspect("equal")
        ax.set_xlim(-38, 38)
        ax.set_ylim(-38, 38)
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("y (nm)")
        ax.text(-0.16, 1.05, label, transform=ax.transAxes, fontsize=11, fontweight="bold")

    ax = axes[1, 0]
    colors = {0.0: "#7f7f7f", 20.0: "#4c9bd3"}
    bins = np.linspace(
        samples["expectation_diameter_nm"].min() - 0.5,
        samples["expectation_diameter_nm"].max() + 0.5,
        32,
    )
    for tilt_deg in (0.0, 20.0):
        values = samples.loc[samples["tilt_deg"] == tilt_deg, "expectation_diameter_nm"]
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            lw=1.6,
            color=colors[tilt_deg],
            label=f"{tilt_deg:.0f} degrees",
        )
        ax.axvline(values.mean(), color=colors[tilt_deg], lw=1.2, linestyle="--")
    ax.axvline(
        config.diameter_nm,
        color="0.2",
        lw=1.0,
        linestyle=":",
        label="True diameter",
    )
    ax.set_xlabel("Expectation diameter (nm)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.text(-0.16, 1.05, "c", transform=ax.transAxes, fontsize=11, fontweight="bold")

    ax = axes[1, 1]
    ax.plot(
        phase_scan["phase_deg"],
        phase_scan["paired_change_nm"],
        color="#303030",
        lw=1.3,
    )
    ax.scatter([0.0], [phase_scan.iloc[0]["paired_change_nm"]], s=24, color="#d6274f", zorder=3)
    theoretical_max_change = config.diameter_nm * (np.cos(np.deg2rad(20.0)) - 1.0)
    ax.axhline(0.0, color="0.6", lw=0.8, linestyle=":")
    ax.axhline(theoretical_max_change, color="#d6274f", lw=0.9, linestyle="--")
    ax.set_xlabel("Pattern angle to rotation axis (degrees)")
    ax.set_ylabel("20-degree change in\nexpectation diameter (nm)")
    ax.text(-0.16, 1.05, "d", transform=ax.transAxes, fontsize=11, fontweight="bold")

    stem = output_dir / "tilted_pore_expectation_radius_control"
    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    samples_path = stem.with_name(stem.name + "_repeats.csv")
    phase_path = stem.with_name(stem.name + "_phase_scan.csv")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    samples.to_csv(samples_path, index=False)
    phase_scan.to_csv(phase_path, index=False)
    if show:
        plt.show()
    else:
        plt.close(fig)

    phase_changes = phase_scan["paired_change_nm"]
    exemplar_change = float(phase_changes.iloc[0])
    percentile = float(100.0 * np.mean(phase_changes <= exemplar_change))
    result = {
        "config": asdict(config),
        "summary": summary.to_dict(orient="records"),
        "paired_mean_change_nm": float(paired_change.mean()),
        "paired_sd_change_nm": float(paired_change.std(ddof=1)),
        "phase_scan_min_change_nm": float(phase_changes.min()),
        "phase_scan_max_change_nm": float(phase_changes.max()),
        "exemplar_phase_0_change_nm": exemplar_change,
        "exemplar_phase_0_percentile": percentile,
        "theoretical_max_compression_change_nm": float(theoretical_max_change),
        "files": [str(png_path), str(svg_path), str(samples_path), str(phase_path)],
    }

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(
        f"Paired 20-degree change: {result['paired_mean_change_nm']:.3f} +/- "
        f"{result['paired_sd_change_nm']:.3f} nm (mean +/- SD)"
    )
    print(
        "Seed-4 phase scan: "
        f"{result['phase_scan_min_change_nm']:.3f} to {result['phase_scan_max_change_nm']:.3f} nm; "
        f"displayed phase = {exemplar_change:.3f} nm ({percentile:.1f}th percentile)."
    )
    print(f"Absolute geometric bound at 20 degrees: {theoretical_max_change:.3f} nm.")
    return result


if __name__ == "__main__":
    make_figure()
