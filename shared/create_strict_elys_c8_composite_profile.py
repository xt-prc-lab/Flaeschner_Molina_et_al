"""Create the Figure-2-style composite/profile with strictly processed C8 ELYS."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d



ROOT = Path(__file__).resolve().parents[1]
FIG2 = ROOT / "Fig2"
OUT = FIG2 / "publication_outputs"
TARGET_SHAPE = (221, 221)
SMOOTH_SIGMA = 1.5

COLORS = {
    "ELYS": "#00CFEF",
    "NUP62": "#F2A500",
    "FGNups": "#F22BA6",
}


def figure2_profile(image: np.ndarray, max_radius: int = 100) -> np.ndarray:
    """Apply the Figure 2 smoothing, scaling, and annular averaging."""
    image = np.asarray(image, dtype=float)
    target = max(221, image.shape[0], image.shape[1])
    dy, dx = target - image.shape[0], target - image.shape[1]
    image = np.pad(image, ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2)))
    image = gaussian_filter(image, sigma=1.5)
    image -= image.min()
    if image.max() > 0:
        image /= image.max()
    yy, xx = np.indices(image.shape)
    centre = np.array(image.shape) // 2
    bins = np.hypot(xx - centre[1], yy - centre[0]).astype(np.int32)
    sums = np.bincount(bins.ravel(), weights=image.ravel())
    counts = np.bincount(bins.ravel())
    profile = gaussian_filter1d(sums / counts, sigma=1.0)
    profile /= profile.max()
    return profile[: max_radius + 1]


def load_average(path: Path) -> np.ndarray:
    array = np.load(path)
    return np.asarray(array, dtype=float).mean(axis=0) if array.ndim == 3 else np.asarray(array, dtype=float)


def pad_to_target(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=float)
    dy = TARGET_SHAPE[0] - image.shape[0]
    dx = TARGET_SHAPE[1] - image.shape[1]
    if dy < 0 or dx < 0:
        raise ValueError(f"Cannot pad {image.shape} into {TARGET_SHAPE}")
    return np.pad(image, ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2)))


def display_normalize(image: np.ndarray) -> np.ndarray:
    shown = gaussian_filter(np.asarray(image, dtype=float), sigma=SMOOTH_SIGMA)
    shown -= shown.min()
    if shown.max() > 0:
        shown /= shown.max()
    return shown


def radial_profile(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=float)
    yy, xx = np.indices(image.shape)
    centre_y, centre_x = np.asarray(image.shape) // 2
    radius = np.hypot(xx - centre_x, yy - centre_y).astype(np.int32)
    sums = np.bincount(radius.ravel(), weights=image.ravel())
    counts = np.bincount(radius.ravel())
    profile = gaussian_filter1d(sums / counts, sigma=1.0)
    if profile.max() > 0:
        profile /= profile.max()
    return profile[:101]


def compose_cmy(elys: np.ndarray, nup62: np.ndarray, fgnups: np.ndarray) -> np.ndarray:
    alpha = 0.72
    red = alpha * (nup62 + fgnups)
    green = alpha * (elys + nup62)
    blue = alpha * (elys + fgnups)
    return np.clip(np.stack([red, green, blue], axis=-1), 0.0, 1.0)


def plot_profiles(profile_axis, radius, experimental, simulated) -> None:
    """Draw the profile panel so it can also be exported independently as vector art."""
    for marker in ("ELYS", "NUP62", "FGNups"):
        profile_axis.plot(
            radius,
            experimental[marker],
            color=COLORS[marker],
            linewidth=3.0,
        )
    for marker in ("ELYS", "NUP62"):
        profile_axis.plot(
            radius,
            simulated[marker],
            color=COLORS[marker],
            linewidth=2.4,
            linestyle="--",
        )

    profile_axis.set(
        xlim=(0, 100),
        ylim=(0, 1.05),
        xlabel="Radius (nm)",
        ylabel="Mean Intensity (a.u.)",
    )
    profile_axis.set_xticks(np.arange(0, 101, 20))
    profile_axis.set_yticks(np.arange(0, 1.01, 0.2))
    profile_axis.spines[["top", "right"]].set_visible(False)
    profile_axis.spines[["left", "bottom"]].set_linewidth(1.5)
    profile_axis.tick_params(width=1.4, length=5, direction="out")

    color_legend = profile_axis.legend(
        handles=[
            Line2D([0], [0], color=COLORS["ELYS"], lw=3, label="ELYS"),
            Line2D([0], [0], color=COLORS["NUP62"], lw=3, label="NUP62"),
            Line2D([0], [0], color=COLORS["FGNups"], lw=3, label="FGNups"),
        ],
        frameon=False,
        loc="upper right",
        fontsize=9,
        handlelength=1.8,
        labelspacing=0.2,
    )
    profile_axis.add_artist(color_legend)
    profile_axis.legend(
        handles=[
            Line2D([0], [0], color="0.25", lw=3, label="experiment"),
            Line2D([0], [0], color="0.25", lw=2.4, ls="--", label="simulation"),
        ],
        frameon=False,
        loc="lower left",
        fontsize=9,
        handlelength=2.0,
        labelspacing=0.2,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    raw = {
        "ELYS": load_average(OUT / "ELYS_manual_strict_nup62_binary5_phase_aligned_raw_weight.npy"),
        "NUP62": load_average(OUT / "NUP62_fitted_center_phase_aligned_raw_weight.npy"),
        "FGNups": load_average(FIG2 / "153_cond2.npy"),
    }
    displayed = {name: display_normalize(pad_to_target(image)) for name, image in raw.items()}
    composite = compose_cmy(displayed["ELYS"], displayed["NUP62"], displayed["FGNups"])

    experimental = {
        "ELYS": figure2_profile(
            np.load(OUT / "ELYS_manual_strict_nup62_binary5_unrotated_equal.npy")
        ),
        "NUP62": figure2_profile(
            np.load(OUT / "NUP62_centered_equal_pore_no_rotation.npy")
        ),
        "FGNups": radial_profile(displayed["FGNups"]),
    }
    supplied = pd.read_csv(OUT / "NUP62_ELYS_manual_annular_mean_profiles.csv")
    simulated = {
        "ELYS": supplied["ELYS supplied graph"].to_numpy(dtype=float),
        "NUP62": supplied["NUP62 supplied graph"].to_numpy(dtype=float),
    }

    radius = np.arange(101)
    figure, (image_axis, profile_axis) = plt.subplots(
        1,
        2,
        figsize=(8.3, 4.0),
        gridspec_kw={"width_ratios": (0.78, 1.42)},
    )
    figure.subplots_adjust(left=0.025, right=0.985, bottom=0.18, top=0.98, wspace=0.28)

    image_axis.imshow(composite, origin="lower")
    image_axis.set_box_aspect(1)
    image_axis.axis("off")

    plot_profiles(profile_axis, radius, experimental, simulated)

    base = OUT / "FIG2_strict_ELYS_C8_composite_profile"
    figure.savefig(base.with_suffix(".png"), dpi=300)
    figure.savefig(base.with_suffix(".svg"))
    figure.savefig(base.with_suffix(".tif"), dpi=300)
    plt.close(figure)

    profile_figure, profile_only_axis = plt.subplots(figsize=(5.25, 4.0))
    profile_figure.subplots_adjust(left=0.17, right=0.98, bottom=0.18, top=0.98)
    plot_profiles(profile_only_axis, radius, experimental, simulated)
    profile_base = OUT / "FIG2_strict_ELYS_C8_radial_profiles_vector"
    profile_figure.savefig(profile_base.with_suffix(".svg"))
    profile_figure.savefig(profile_base.with_suffix(".pdf"))
    plt.close(profile_figure)

    table = pd.DataFrame(
        {
            "radius_nm": radius,
            "ELYS experiment fitted center unrotated": experimental["ELYS"],
            "NUP62 experiment fitted center unrotated": experimental["NUP62"],
            "FGNups experiment": experimental["FGNups"],
            "ELYS supplied simulation": simulated["ELYS"],
            "NUP62 supplied simulation": simulated["NUP62"],
        }
    )
    table.to_csv(base.with_suffix(".csv"), index=False)
    print(f"Saved {base}.png/.svg/.tif, profile CSV, and {profile_base}.svg/.pdf")


if __name__ == "__main__":
    main()
