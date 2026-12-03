from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import FIG1_2_strain_analysis_helpers as strain_helpers


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def materials_dir() -> Path:
    return project_root() / "Materials"


def _scalar(value):
    arr = np.asarray(value)
    return arr.item() if arr.ndim == 0 else arr


def load_spline(path: str | Path) -> dict[str, object]:
    path = Path(path)
    data = np.load(path, allow_pickle=True)
    out = {key: _scalar(data[key]) for key in data.files}
    out["path"] = path
    out["x"] = np.asarray(out["yB"], dtype=float)
    out["z"] = np.asarray(out["zB"], dtype=float)
    out["closed"] = bool(np.asarray(out.get("closed", False)).item())
    return out


def prepare_curve(spline, *, center_by_midrange=True, flip_x=False):
    x = np.asarray(spline["x"], dtype=float)
    z = np.asarray(spline["z"], dtype=float)
    if flip_x:
        x = -x
    x, z = strain_helpers.close_curve(x, z)
    x, z = strain_helpers.ensure_ccw(x, z)
    z = z - float(np.min(z))
    if center_by_midrange:
        x = x - 0.5 * (float(np.max(x)) + float(np.min(x)))
    else:
        x = x - float(np.mean(x))
    x, z = strain_helpers.close_curve(x, z)
    return np.asarray(x, float), np.asarray(z, float)


def close_for_plot(x, z):
    return strain_helpers.close_curve(np.asarray(x, float), np.asarray(z, float))


def deform_with_regional_springs(
    yA,
    zA,
    yB,
    zB,
    n_resample=800,
    kappa_floor=1e-4,
    z_bot_min=None,
    z_bot_max=None,
    bottom_mode="hard",
    kN_bot=200.0,
    kT_bot=None,
    z_top_min=None,
    z_top_max=None,
    kN_top=0.0,
    kT_top=0.0,
    side_springs=None,
    use_tangential=True,
    n_iter=2,
):
    y0, z0, _ = strain_helpers.resample_uniform_arclength_3(yA, zA, n=n_resample)
    yB_u, zB_u, _ = strain_helpers.resample_uniform_arclength_3(yB, zB, n=n_resample)

    areaA = strain_helpers.polygon_area(y0, z0)
    areaB = strain_helpers.polygon_area(yB_u, zB_u)
    dA_target = abs(areaB) - abs(areaA)
    n_pts = len(y0) - 1
    empty_side_masks = []
    if abs(dA_target) <= 1e-12:
        info = {
            "note": "Areas already match.",
            "areaA": areaA,
            "areaB": areaB,
            "area_new": areaA,
            "mask_bot": np.zeros(n_pts, bool),
            "mask_top": np.zeros(n_pts, bool),
            "mask_sides": empty_side_masks,
            "u": np.zeros(n_pts),
            "v": np.zeros(n_pts),
        }
        return y0, z0, y0, z0, info

    ty, tz, ny, nz, kappa, ds = strain_helpers.tangent_normal_curvature(y0, z0)
    z_open = z0[:-1]
    y_open = y0[:-1]

    eps = 1e-3 * max(np.ptp(y0), np.ptp(z0), 1.0)
    area_test = strain_helpers.polygon_area(y0 + eps * ny, z0 + eps * nz)
    if abs(area_test) < abs(areaA):
        ny, nz = -ny, -nz

    m_bot = strain_helpers.mask_largest_block_in_band(z_open, z_bot_min, z_bot_max)
    m_top = strain_helpers.mask_largest_block_in_band(z_open, z_top_min, z_top_max)
    side_bands = strain_helpers._normalize_side_springs(side_springs)
    side_masks = [strain_helpers.mask_in_band(y_open, band["y_min"], band["y_max"]) for band in side_bands]

    k2 = np.maximum(kappa[:-1] ** 2, float(kappa_floor) ** 2)
    inv_ds2 = 1.0 / (ds * ds)

    bottom_mode = str(bottom_mode).lower().strip()
    if bottom_mode not in ("hard", "soft", "none"):
        raise ValueError("bottom_mode must be 'hard', 'soft', or 'none'.")

    normal_weights = np.zeros(n_pts, float)
    tangent_weights = np.zeros(n_pts, float)

    if bottom_mode == "soft" and kN_bot is not None:
        normal_weights[m_bot] += float(kN_bot)
    if kT_bot is not None:
        tangent_weights[m_bot] += float(kT_bot)
    if kN_top is not None:
        normal_weights[m_top] += float(kN_top)
    if kT_top is not None:
        tangent_weights[m_top] += float(kT_top)

    for band, mask in zip(side_bands, side_masks):
        if not np.any(mask):
            continue
        if band["kN"] != 0.0:
            normal_weights[mask] += band["kN"]
        if band["kT"] != 0.0:
            tangent_weights[mask] += band["kT"]

    if bottom_mode == "hard":
        free_mask = ~m_bot
        if not free_mask.any():
            raise ValueError("All points pinned by bottom band. Adjust Z_BOT_MIN/MAX.")

        free_idx = np.where(free_mask)[0]
        idx_map = {i: k for k, i in enumerate(free_idx)}
        a = np.zeros((len(free_idx), len(free_idx)), float)
        b = np.ones(len(free_idx), float)

        for row, i in enumerate(free_idx):
            im1 = (i - 1) % n_pts
            ip1 = (i + 1) % n_pts
            a[row, row] += (2.0 * inv_ds2) + k2[i] + normal_weights[i]
            if free_mask[im1]:
                a[row, idx_map[im1]] += -inv_ds2
            if free_mask[ip1]:
                a[row, idx_map[ip1]] += -inv_ds2

        u1_free = np.linalg.solve(a, b)
        u1 = np.zeros(n_pts, float)
        u1[free_idx] = u1_free
        u1[m_bot] = 0.0
    else:
        lmat = strain_helpers._DtD_periodic(n_pts, ds)
        a = lmat + np.diag(k2 + normal_weights)
        b = np.ones(n_pts, float)
        u1 = np.linalg.solve(a, b)

    denom = np.sum(u1) * ds
    if denom <= 0:
        raise ValueError("Unexpected: integral(u1 ds) <= 0.")

    c = dA_target / denom
    u = c * u1
    l_v = strain_helpers._DtD_periodic(n_pts, ds)

    def solve_v_for_u(u_local):
        if not use_tangential:
            return np.zeros(n_pts, float)
        if np.allclose(tangent_weights, 0.0):
            return np.zeros(n_pts, float)

        g = u_local * kappa[:-1]
        w = tangent_weights.copy()
        bottom_tangential_clamped = (bottom_mode == "hard") and (kT_bot is None)
        if bottom_tangential_clamped:
            w[m_bot] += 1e12

        a = l_v + np.diag(w)
        b = strain_helpers._Dt_g_periodic(g, ds)
        v_local = np.linalg.solve(a, b)
        if bottom_tangential_clamped:
            v_local[m_bot] = 0.0
        v_local -= float(np.mean(v_local))
        return v_local

    v = np.zeros(n_pts, float)
    for _ in range(max(1, int(n_iter))):
        v = solve_v_for_u(u)
        y_new0 = y0[:-1] + u * ny[:-1] + v * ty[:-1]
        z_new0 = z0[:-1] + u * nz[:-1] + v * tz[:-1]
        if bottom_mode == "hard" and kT_bot is None:
            y_new0[m_bot] = y0[:-1][m_bot]
            z_new0[m_bot] = z0[:-1][m_bot]
        y_new = np.r_[y_new0, y_new0[0]]
        z_new = np.r_[z_new0, z_new0[0]]
        area_new = strain_helpers.polygon_area(y_new, z_new)
        dA_now = abs(area_new) - abs(areaA)
        if abs(dA_target) <= 1e-12 or abs(dA_now) <= 1e-12:
            break
        c *= dA_target / dA_now
        u = c * u1

    y_new0 = y0[:-1] + u * ny[:-1] + v * ty[:-1]
    z_new0 = z0[:-1] + u * nz[:-1] + v * tz[:-1]
    if bottom_mode == "hard" and kT_bot is None:
        y_new0[m_bot] = y0[:-1][m_bot]
        z_new0[m_bot] = z0[:-1][m_bot]

    y_new = np.r_[y_new0, y_new0[0]]
    z_new = np.r_[z_new0, z_new0[0]]
    info = {
        "areaA": areaA,
        "areaB": areaB,
        "area_new": strain_helpers.polygon_area(y_new, z_new),
        "mask_bot": m_bot,
        "mask_top": m_top,
        "mask_sides": side_masks,
        "normal_weights": normal_weights,
        "tangent_weights": tangent_weights,
        "u": u,
        "v": v,
    }
    return y0, z0, y_new, z_new, info


def compute_residual_profile(label, y_after, z_after, y_model, z_model, *, z_bot_min, z_bot_max):
    analysis = {
        "y_after": np.asarray(y_after, float),
        "z_after": np.asarray(z_after, float),
        "z_bot_min": float(z_bot_min),
        "z_bot_max": float(z_bot_max),
        "results": [
            {
                "cfg": {"label": label},
                "yInfl": np.asarray(y_model, float),
                "zInfl": np.asarray(z_model, float),
            }
        ],
    }
    return strain_helpers.compute_residual_profiles(analysis)[0]


def build_case(
    folder_name="hyperosm n3",
    *,
    spline_dir=None,
    center_by_midrange=True,
    flip_x_before=False,
    flip_x_after=True,
    x_shift_before=0.0,
    x_shift_after=-0.5,
    n_resample=500,
    kappa_floor=1e-4,
    z_bot_min=0.0,
    z_bot_max=0.5,
    bottom_mode="hard",
    k_n_bot=1.0,
    k_t_bot=0.0,
    z_top_min=7.0,
    z_top_max=8.1,
    k_n_top=0.0,
    k_t_top=0.0,
    use_tangential=True,
    n_iter=2,
):
    output_dir = Path(spline_dir) if spline_dir is not None else materials_dir() / folder_name / "average_shape_outputs"
    before = load_spline(output_dir / "spline_slice_before.npz")
    after = load_spline(output_dir / "spline_slice_after.npz")

    y_before, z_before = prepare_curve(before, center_by_midrange=center_by_midrange, flip_x=flip_x_before)
    y_after, z_after = prepare_curve(after, center_by_midrange=center_by_midrange, flip_x=flip_x_after)
    y_before = np.asarray(y_before, float) + float(x_shift_before)
    y_after = np.asarray(y_after, float) + float(x_shift_after)

    y0, z0, y_model, z_model, info = deform_with_regional_springs(
        y_before,
        z_before,
        y_after,
        z_after,
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        kN_bot=k_n_bot,
        kT_bot=k_t_bot,
        z_top_min=z_top_min,
        z_top_max=z_top_max,
        kN_top=k_n_top,
        kT_top=k_t_top,
        side_springs=[],
        use_tangential=use_tangential,
        n_iter=n_iter,
    )
    strain = strain_helpers.segment_strain_same_mesh(
        y0,
        z0,
        y_model,
        z_model,
        z_bot_min,
        z_bot_max,
        enforce_pinned_zero=(str(bottom_mode).lower() == "hard"),
    )
    area_before = abs(strain_helpers.polygon_area(y_before, z_before))
    area_after = abs(strain_helpers.polygon_area(y_after, z_after))
    area_model = abs(strain_helpers.polygon_area(y_model, z_model))
    direction = "inflate" if area_after >= area_before else "deflate"
    residual_profile = compute_residual_profile(
        "baseline deflation",
        y_after,
        z_after,
        y_model,
        z_model,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
    )
    return {
        "folder_name": folder_name,
        "condition": "hyperosm",
        "flip_x_before": bool(flip_x_before),
        "flip_x_after": bool(flip_x_after),
        "x_shift_before_um": float(x_shift_before),
        "x_shift_after_um": float(x_shift_after),
        "before": {"x": y_before, "z": z_before, "raw": before},
        "after": {"x": y_after, "z": z_after, "raw": after},
        "model": {"x": y_model, "z": z_model},
        "reference_mesh": {"x": y0, "z": z0},
        "info": info,
        "strain": strain,
        "residual_profile": residual_profile,
        "area_before": area_before,
        "area_after": area_after,
        "area_model": area_model,
        "direction": direction,
    }


def build_effective_tension_case(
    case,
    *,
    source_key="before",
    target_key="after",
    n_resample=305,
    kappa_floor=1e-4,
    z_pin_max=2.0,
    lam_smooth=1e-4,
    gauge_mean_sigma=1.0,
    enforce_area_match=True,
    z_taper=0.3,
):
    source = case[source_key]
    target = case[target_key]
    effective_tension = strain_helpers.run_effective_tension_from_curves(
        source["x"],
        source["z"],
        target["x"],
        target["z"],
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_pin_max=z_pin_max,
        lam_smooth=lam_smooth,
        gauge_mean_sigma=gauge_mean_sigma,
        enforce_area_match=enforce_area_match,
        z_taper=z_taper,
    )
    s_signed, sigma_signed = strain_helpers._signed_profile_from_full_scalar(
        effective_tension["y0"],
        effective_tension["z0"],
        effective_tension["sigma_full"],
        z_pin_max=z_pin_max,
    )
    return {
        "case": case,
        "source_key": source_key,
        "target_key": target_key,
        "effective_tension": effective_tension,
        "s_signed": np.asarray(s_signed, float),
        "sigma_signed": np.asarray(sigma_signed, float),
    }


def fit_forward_top_force_case(
    case,
    *,
    n_resample=500,
    kappa_floor=1e-4,
    z_bot_min=0.0,
    z_bot_max=0.5,
    bottom_mode="hard",
    k_n_bot=1.0,
    k_t_bot=0.0,
    use_tangential=True,
    n_iter=2,
    z_top_min=7.0,
    z_top_max=8.1,
    k_t_top=0.0,
    metric="normal_rms",
    k_bounds=(0.0, 0.6),
    top_offset_bounds=(0.0, 0.35),
    band_thickness_bounds=(0.6, 2.4),
    maxiter=30,
    popsize=10,
    seed=0,
):
    return fit_top_force_case(
        case,
        deform_solver=deform_with_regional_springs,
        source_key="before",
        target_key="after",
        anchor_key="before",
        k_bounds_override=k_bounds,
        result_key="forward_top_force",
        label="forward top spring fit",
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        k_n_bot=k_n_bot,
        k_t_bot=k_t_bot,
        use_tangential=use_tangential,
        n_iter=n_iter,
        z_top_min=z_top_min,
        z_top_max=z_top_max,
        k_t_top=k_t_top,
        metric=metric,
        top_bounds_hypo=k_bounds,
        top_bounds_hyper=k_bounds,
        top_offset_bounds=top_offset_bounds,
        band_thickness_bounds=band_thickness_bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
    )


def aligned_closed_curve(x, z, *, align_display=False, center_by_midrange=True):
    x_c, z_c = strain_helpers.close_curve(np.asarray(x, float), np.asarray(z, float))
    if align_display:
        offsets = strain_helpers._display_offsets(x_c, z_c, center_by_midrange)
        x_c, z_c = strain_helpers._apply_display_offsets(x_c, z_c, offsets)
    return np.asarray(x_c, float), np.asarray(z_c, float)


def residual_curve_from_profile(
    profile,
    *,
    residual_key="normal_residual",
    residual_z_min=3.0,
    align_display=False,
    center_by_midrange=True,
):
    x_vals = np.asarray(profile["s_signed"], float)
    z_vals = np.asarray(profile["z_ref"], float)
    values = np.asarray(profile[residual_key], float)
    keep = np.isfinite(x_vals) & np.isfinite(z_vals) & np.isfinite(values) & (z_vals >= float(residual_z_min))
    if not np.any(keep):
        return np.array([], float), np.array([], float)
    x_plot = x_vals[keep]
    y_plot = values[keep]
    return np.asarray(x_plot, float), np.asarray(y_plot, float)


def plot_dual_geometry_residual_panel(
    top_spec,
    bottom_spec,
    residual_specs,
    *,
    figsize,
    xlim=(-12, 12),
    geom_ylim=(-0.1, 10.0),
    geometry_height_ratios=(1.0, 1.0, 0.55),
    geom_ylabel="z (um)",
    residual_xlabel="x (um)",
    residual_ylabel="residual (um)",
    geometry_legend_loc="upper right",
    residual_legend_loc="upper right",
):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=figsize,
        gridspec_kw={"height_ratios": list(geometry_height_ratios)},
    )
    ax_top, ax_mid, ax_resid = axes

    for ax, spec in ((ax_top, top_spec), (ax_mid, bottom_spec)):
        for band in spec.get("bands_h", []):
            ax.axhspan(
                float(band["z_min"]),
                float(band["z_max"]),
                color=band.get("color", "0.85"),
                alpha=float(band.get("alpha", 0.15)),
                label=band.get("label"),
                zorder=0,
            )
        for curve in spec.get("curves", []):
            ax.plot(
                curve["x"],
                curve["z"],
                color=curve.get("color", "0.2"),
                lw=float(curve.get("lw", 2.0)),
                ls=curve.get("ls", "-"),
                label=curve.get("label"),
            )
        ax.set_xlim(list(xlim))
        ax.set_ylim(list(geom_ylim))
        ax.set_aspect("equal", adjustable="box")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc=geometry_legend_loc)

    ax_top.set_ylabel(geom_ylabel)
    ax_mid.set_ylabel(geom_ylabel)
    ax_top.set_xlabel("")
    ax_mid.set_xlabel("")

    ax_resid.axhline(0.0, lw=1.0, color="0.6", alpha=0.8)
    for spec in residual_specs:
        ax_resid.plot(
            spec["x"],
            spec["y"],
            color=spec.get("color", "0.2"),
            lw=float(spec.get("lw", 1.8)),
            ls=spec.get("ls", "-"),
            label=spec.get("label"),
        )
    ax_resid.set_xlim(list(xlim))
    ax_resid.spines["top"].set_visible(False)
    ax_resid.spines["right"].set_visible(False)
    ax_resid.set_xlabel(residual_xlabel)
    ax_resid.set_ylabel(residual_ylabel)
    ax_resid.legend(frameon=False, loc=residual_legend_loc)

    return fig, axes


def plot_dual_effective_sigma_panel(
    profiles,
    *,
    figsize,
    xlabel="signed arclength from apex (um)",
    ylabel="eff. sigma (a.u.)",
    zero_line_lw=0.8,
):
    fig, ax = plt.subplots(figsize=figsize)
    s_values = []
    for item in profiles:
        s = np.asarray(item["s_signed"], float)
        v = np.asarray(item["sigma_signed"], float)
        order = np.argsort(s)
        s = s[order]
        v = v[order]
        s_values.append(s)
        ax.plot(
            s,
            v,
            color=item.get("color", "0.2"),
            lw=float(item.get("lw", 1.8)),
            ls=item.get("ls", "-"),
            label=item.get("label"),
        )
    if s_values:
        xlim = max(float(np.max(np.abs(s))) for s in s_values if s.size)
        ax.set_xlim(-xlim, xlim)
    ax.axvline(0.0, lw=zero_line_lw, color="0.75", zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig, ax


# Top-force fitting implementation used above.

import pandas as pd



def _residual_metric_value(profile, metric):
    metric_map = {
        "normal_rms": float(profile["normal_rms"]),
        "distance_rmse": float(profile["rmse"]),
        "apex_normal_abs": abs(float(profile["apex_normal_residual"])),
        "apex_distance": float(profile["apex_distance_residual"]),
    }
    if metric not in metric_map:
        raise ValueError(
            "metric must be one of 'normal_rms', 'distance_rmse', 'apex_normal_abs', or 'apex_distance'."
        )
    return metric_map[metric]


def _residual_profile_from_model(label, y_after, z_after, y_model, z_model, z_bot_min, z_bot_max):
    analysis = {
        "y_after": np.asarray(y_after, float),
        "z_after": np.asarray(z_after, float),
        "z_bot_min": float(z_bot_min),
        "z_bot_max": float(z_bot_max),
        "results": [
            {
                "cfg": {"label": label},
                "yInfl": np.asarray(y_model, float),
                "zInfl": np.asarray(z_model, float),
            }
        ],
    }
    return strain_helpers.compute_residual_profiles(analysis)[0]


def _default_top_bounds(
    case,
    z_top_min,
    z_top_max,
    k_bounds_hypo,
    k_bounds_hyper,
    top_offset_bounds=None,
    band_thickness_bounds=None,
    anchor_key="before",
    k_bounds_override=None,
):
    if k_bounds_override is not None:
        k_bounds = tuple(float(v) for v in k_bounds_override)
    else:
        condition = str(case["condition"]).lower()
        if condition == "hypoosm":
            k_bounds = tuple(float(v) for v in k_bounds_hypo)
        elif condition == "hyperosm":
            k_bounds = tuple(float(v) for v in k_bounds_hyper)
        else:
            raise ValueError(f"Unknown condition '{condition}'.")

    if top_offset_bounds is not None or band_thickness_bounds is not None:
        z_apex = float(np.max(np.asarray(case[anchor_key]["z"], float)))
        if top_offset_bounds is None:
            top_offset_bounds = (0.0, 0.35)
        if band_thickness_bounds is None:
            ref_thickness = max(float(z_top_max) - float(z_top_min), 0.6)
            band_thickness_bounds = (max(0.35, 0.6 * ref_thickness), ref_thickness + 1.2)
        return {
            "mode": "apex_anchored",
            "z_apex": z_apex,
            "top_offset": tuple(float(v) for v in top_offset_bounds),
            "band_thickness": tuple(float(v) for v in band_thickness_bounds),
            "kN_top": k_bounds,
        }

    z_center = 0.5 * (float(z_top_min) + float(z_top_max))
    z_half_width = 0.5 * (float(z_top_max) - float(z_top_min))
    return {
        "mode": "absolute_center",
        "z_center": (max(0.0, z_center - 1.0), z_center + 1.0),
        "z_half_width": (0.25, max(0.3, z_half_width + 0.7)),
        "kN_top": k_bounds,
    }


def fit_top_force_case(
    case,
    *,
    deform_solver=None,
    source_key="before",
    target_key="after",
    anchor_key=None,
    k_bounds_override=None,
    result_key="top_force",
    label="top spring fit",
    n_resample,
    kappa_floor,
    z_bot_min,
    z_bot_max,
    bottom_mode,
    k_n_bot,
    k_t_bot,
    use_tangential,
    n_iter,
    z_top_min,
    z_top_max,
    k_t_top=0.0,
    metric="normal_rms",
    top_bounds_hypo=(0.0, 0.6),
    top_bounds_hyper=(-0.3, 0.0),
    top_offset_bounds=None,
    band_thickness_bounds=None,
    maxiter=30,
    popsize=10,
    seed=0,
):
    if anchor_key is None:
        anchor_key = source_key
    bounds = _default_top_bounds(
        case,
        z_top_min,
        z_top_max,
        k_bounds_hypo=top_bounds_hypo,
        k_bounds_hyper=top_bounds_hyper,
        top_offset_bounds=top_offset_bounds,
        band_thickness_bounds=band_thickness_bounds,
        anchor_key=anchor_key,
        k_bounds_override=k_bounds_override,
    )
    if deform_solver is None:
        deform_solver = strain_helpers.inflate_with_regional_springs
    source = case[source_key]
    target = case[target_key]

    def case_from_vector(x):
        a, b, k_n_top = [float(v) for v in x]
        if bounds["mode"] == "apex_anchored":
            top_offset = max(a, 0.0)
            thickness = max(b, 1e-3)
            z_top_max_fit = float(bounds["z_apex"]) + top_offset
            z_top_min_fit = z_top_max_fit - thickness
            return {
                "label": label,
                "z_top_min": z_top_min_fit,
                "z_top_max": z_top_max_fit,
                "kN_top": k_n_top,
                "kT_top": float(k_t_top),
                "z_apex_source": float(bounds["z_apex"]),
                "top_offset": top_offset,
                "band_thickness": thickness,
            }

        z_center, z_half_width = a, max(b, 1e-3)
        source_apex = float(np.max(np.asarray(source["z"], float)))
        return {
            "label": label,
            "z_top_min": z_center - z_half_width,
            "z_top_max": z_center + z_half_width,
            "kN_top": k_n_top,
            "kT_top": float(k_t_top),
            "z_apex_source": source_apex,
            "top_offset": float(z_center + z_half_width - source_apex),
            "band_thickness": 2.0 * z_half_width,
        }

    def objective(x):
        cfg = case_from_vector(x)
        try:
            y0, z0, y_model, z_model, _ = deform_solver(
                source["x"],
                source["z"],
                target["x"],
                target["z"],
                n_resample=n_resample,
                kappa_floor=kappa_floor,
                z_bot_min=z_bot_min,
                z_bot_max=z_bot_max,
                bottom_mode=bottom_mode,
                kN_bot=k_n_bot,
                kT_bot=k_t_bot,
                z_top_min=cfg["z_top_min"],
                z_top_max=cfg["z_top_max"],
                kN_top=cfg["kN_top"],
                kT_top=cfg["kT_top"],
                side_springs=[],
                use_tangential=use_tangential,
                n_iter=n_iter,
            )
            profile = _residual_profile_from_model(
                cfg["label"],
                target["x"],
                target["z"],
                y_model,
                z_model,
                z_bot_min=z_bot_min,
                z_bot_max=z_bot_max,
            )
            return _residual_metric_value(profile, metric)
        except (ValueError, np.linalg.LinAlgError):
            return 1e6

    opt = strain_helpers.differential_evolution(
        objective,
        bounds=[
            bounds["top_offset"] if bounds["mode"] == "apex_anchored" else bounds["z_center"],
            bounds["band_thickness"] if bounds["mode"] == "apex_anchored" else bounds["z_half_width"],
            bounds["kN_top"],
        ],
        maxiter=int(maxiter),
        popsize=int(popsize),
        seed=int(seed),
        polish=True,
    )

    cfg = case_from_vector(opt.x)
    y0, z0, y_model, z_model, info = deform_solver(
        source["x"],
        source["z"],
        target["x"],
        target["z"],
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        kN_bot=k_n_bot,
        kT_bot=k_t_bot,
        z_top_min=cfg["z_top_min"],
        z_top_max=cfg["z_top_max"],
        kN_top=cfg["kN_top"],
        kT_top=cfg["kT_top"],
        side_springs=[],
        use_tangential=use_tangential,
        n_iter=n_iter,
    )
    strain = strain_helpers.segment_strain_same_mesh(
        y0,
        z0,
        y_model,
        z_model,
        z_bot_min,
        z_bot_max,
        enforce_pinned_zero=(str(bottom_mode).lower() == "hard"),
    )
    profile = _residual_profile_from_model(
        cfg["label"],
        target["x"],
        target["z"],
        y_model,
        z_model,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
    )
    _, _, y_base, z_base, info_base = deform_solver(
        source["x"],
        source["z"],
        target["x"],
        target["z"],
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        kN_bot=k_n_bot,
        kT_bot=k_t_bot,
        z_top_min=cfg["z_top_min"],
        z_top_max=cfg["z_top_max"],
        kN_top=0.0,
        kT_top=0.0,
        side_springs=[],
        use_tangential=use_tangential,
        n_iter=n_iter,
    )
    baseline_profile = _residual_profile_from_model(
        "no top force",
        target["x"],
        target["z"],
        y_base,
        z_base,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
    )

    fitted = dict(case)
    fitted[result_key] = {
        "cfg": cfg,
        "source_key": source_key,
        "target_key": target_key,
        "anchor_key": anchor_key,
        "reference_mesh": {"x": y0, "z": z0},
        "baseline_model": {"x": y_base, "z": z_base},
        "baseline_info": info_base,
        "baseline_profile": baseline_profile,
        "baseline_metric_value": _residual_metric_value(baseline_profile, metric),
        "model": {"x": y_model, "z": z_model},
        "info": info,
        "strain": strain,
        "profile": profile,
        "metric": metric,
        "metric_value": _residual_metric_value(profile, metric),
        "optimizer": opt,
        "area_model": abs(strain_helpers.polygon_area(y_model, z_model)),
    }
    return fitted


def fit_top_force_cases(
    cases,
    *,
    deform_solver=None,
    source_key="before",
    target_key="after",
    anchor_key=None,
    k_bounds_override=None,
    result_key="top_force",
    label="top spring fit",
    n_resample,
    kappa_floor,
    z_bot_min,
    z_bot_max,
    bottom_mode,
    k_n_bot,
    k_t_bot,
    use_tangential,
    n_iter,
    z_top_min,
    z_top_max,
    k_t_top=0.0,
    metric="normal_rms",
    top_bounds_hypo=(0.0, 0.6),
    top_bounds_hyper=(-0.3, 0.0),
    top_offset_bounds=None,
    band_thickness_bounds=None,
    maxiter=30,
    popsize=10,
    seed=0,
):
    fitted_cases = []
    for idx, case in enumerate(cases):
        case_seed = int(seed) + idx
        fitted_cases.append(
            fit_top_force_case(
                case,
                deform_solver=deform_solver,
                source_key=source_key,
                target_key=target_key,
                anchor_key=anchor_key,
                k_bounds_override=k_bounds_override,
                result_key=result_key,
                label=label,
                n_resample=n_resample,
                kappa_floor=kappa_floor,
                z_bot_min=z_bot_min,
                z_bot_max=z_bot_max,
                bottom_mode=bottom_mode,
                k_n_bot=k_n_bot,
                k_t_bot=k_t_bot,
                use_tangential=use_tangential,
                n_iter=n_iter,
                z_top_min=z_top_min,
                z_top_max=z_top_max,
                k_t_top=k_t_top,
                metric=metric,
                top_bounds_hypo=top_bounds_hypo,
                top_bounds_hyper=top_bounds_hyper,
                top_offset_bounds=top_offset_bounds,
                band_thickness_bounds=band_thickness_bounds,
                maxiter=maxiter,
                popsize=popsize,
                seed=case_seed,
            )
        )
    return fitted_cases


def fit_hyper_reverse_top_force_cases(
    cases,
    *,
    deform_solver=None,
    n_resample,
    kappa_floor,
    z_bot_min,
    z_bot_max,
    bottom_mode,
    k_n_bot,
    k_t_bot,
    use_tangential,
    n_iter,
    z_top_min,
    z_top_max,
    k_t_top=0.0,
    metric="normal_rms",
    k_bounds=(0.0, 0.6),
    top_offset_bounds=None,
    band_thickness_bounds=None,
    maxiter=30,
    popsize=10,
    seed=0,
):
    hyper_cases = [case for case in cases if str(case["condition"]).lower() == "hyperosm"]
    return fit_top_force_cases(
        hyper_cases,
        deform_solver=deform_solver,
        source_key="after",
        target_key="before",
        anchor_key="after",
        k_bounds_override=k_bounds,
        result_key="reverse_top_force",
        label="reverse top spring fit",
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        k_n_bot=k_n_bot,
        k_t_bot=k_t_bot,
        use_tangential=use_tangential,
        n_iter=n_iter,
        z_top_min=z_top_min,
        z_top_max=z_top_max,
        k_t_top=k_t_top,
        metric=metric,
        top_bounds_hypo=k_bounds,
        top_bounds_hyper=k_bounds,
        top_offset_bounds=top_offset_bounds,
        band_thickness_bounds=band_thickness_bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
    )


def summarize_top_force_cases(cases, result_key="top_force"):
    rows = []
    for case in cases:
        tf = case[result_key]
        cfg = tf["cfg"]
        profile = tf["profile"]
        rows.append(
            {
                "run": case["folder_name"],
                "condition": case["condition"],
                "direction": case["direction"],
                "source_key": tf.get("source_key", "before"),
                "target_key": tf.get("target_key", "after"),
                "z_top_min": float(cfg["z_top_min"]),
                "z_top_max": float(cfg["z_top_max"]),
                "z_apex_source": float(cfg.get("z_apex_source", np.nan)),
                "top_offset": float(cfg.get("top_offset", np.nan)),
                "band_thickness": float(cfg.get("band_thickness", np.nan)),
                "kN_top": float(cfg["kN_top"]),
                "metric": tf["metric"],
                "metric_value": float(tf["metric_value"]),
                "normal_rms": float(profile["normal_rms"]),
                "distance_rmse": float(profile["rmse"]),
                "apex_normal": float(profile["apex_normal_residual"]),
                "area_model_change_pct": 100.0
                * (tf["area_model"] / max(case["area_before"], 1e-12) - 1.0),
            }
        )
    return pd.DataFrame(rows)


def plot_top_force_geometry_cases(
    cases,
    *,
    geom_figsize=(12, 8),
    z_bot_min=0.0,
    z_bot_max=2.0,
    result_key="top_force",
    before_color="#4d4d4d",
    condition_colors=None,
    no_top_color="0.35",
    top_force_color="#6a3d9a",
    suptitle="Condition-specific top-spring deformation model",
):
    condition_colors = condition_colors or {"hyperosm": "#1f77b4", "hypoosm": "#d62728"}

    all_x = []
    all_z = []
    for case in cases:
        fit = case[result_key]
        baseline_model = fit.get("baseline_model", case["model"])
        for x, z in (
            strain_helpers.close_curve(case["before"]["x"], case["before"]["z"]),
            strain_helpers.close_curve(case["after"]["x"], case["after"]["z"]),
            strain_helpers.close_curve(baseline_model["x"], baseline_model["z"]),
            strain_helpers.close_curve(fit["model"]["x"], fit["model"]["z"]),
        ):
            all_x.append(x)
            all_z.append(z)

    xmin = min(float(np.min(x)) for x in all_x)
    xmax = max(float(np.max(x)) for x in all_x)
    zmin = min(float(np.min(z)) for z in all_z)
    zmax = max(float(np.max(z)) for z in all_z)
    xpad = max(0.05 * (xmax - xmin), 0.3)
    zpad = max(0.08 * (zmax - zmin), 0.3)

    fig, axes = plt.subplots(2, 3, figsize=geom_figsize, sharex=True, sharey=True)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, case in zip(axes.ravel(), cases):
        fit = case[result_key]
        baseline_model = fit.get("baseline_model", case["model"])
        xb, zb = strain_helpers.close_curve(case["before"]["x"], case["before"]["z"])
        xa, za = strain_helpers.close_curve(case["after"]["x"], case["after"]["z"])
        xm0, zm0 = strain_helpers.close_curve(baseline_model["x"], baseline_model["z"])
        xmt, zmt = strain_helpers.close_curve(fit["model"]["x"], fit["model"]["z"])
        cfg = fit["cfg"]

        ax.axis("on")
        ax.axhspan(float(z_bot_min), float(z_bot_max), color="0.85", alpha=0.45, zorder=0)
        ax.axhspan(float(cfg["z_top_min"]), float(cfg["z_top_max"]), color=top_force_color, alpha=0.10, zorder=0)
        ax.plot(xb, zb, color=before_color, lw=2.0, label="before")
        ax.plot(xa, za, color=condition_colors[case["condition"]], lw=2.0, label="after")
        ax.plot(xm0, zm0, color=no_top_color, lw=1.8, ls="--", label="no top force")
        ax.plot(xmt, zmt, color=top_force_color, lw=2.2, ls="-", label="top spring fit")

        flip_parts = []
        if case.get("flip_x_before"):
            flip_parts.append("before-x")
        if case.get("flip_x_after"):
            flip_parts.append("after-x")
        flip_tag = f" | flipped {','.join(flip_parts)}" if flip_parts else ""
        ax.set_title(
            f"{case['folder_name']} | {case['direction']}{flip_tag}\n"
            f"kN={cfg['kN_top']:.3f}, z=[{cfg['z_top_min']:.2f}, {cfg['z_top_max']:.2f}]"
        )
        ax.set_aspect("equal")
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(zmin - zpad, zmax + zpad)
        ax.grid(alpha=0.2)

    for ax in axes[1, :]:
        ax.set_xlabel("aligned X (um)")
    for ax in axes[:, 0]:
        ax.set_ylabel("bottom-aligned Z (um)")

    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.text(0.02, 0.74, "hyperosm", rotation=90, va="center", ha="center", fontsize=12)
    fig.text(0.02, 0.29, "hypoosm", rotation=90, va="center", ha="center", fontsize=12)
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def plot_top_force_geometry_row(
    cases,
    *,
    geom_figsize=(18, 4.5),
    z_bot_min=0.0,
    z_bot_max=2.0,
    result_key="top_force",
    before_color="#4d4d4d",
    after_color="#1f77b4",
    no_top_color="0.35",
    top_force_color="#6a3d9a",
    before_label="before",
    after_label="after",
    no_top_label="no top force",
    top_force_label="top spring fit",
    suptitle="Top-spring deformation model",
):
    if not cases:
        raise ValueError("No cases provided.")

    all_x = []
    all_z = []
    for case in cases:
        fit = case[result_key]
        baseline_model = fit.get("baseline_model", case["model"])
        for x, z in (
            strain_helpers.close_curve(case["before"]["x"], case["before"]["z"]),
            strain_helpers.close_curve(case["after"]["x"], case["after"]["z"]),
            strain_helpers.close_curve(baseline_model["x"], baseline_model["z"]),
            strain_helpers.close_curve(fit["model"]["x"], fit["model"]["z"]),
        ):
            all_x.append(x)
            all_z.append(z)

    xmin = min(float(np.min(x)) for x in all_x)
    xmax = max(float(np.max(x)) for x in all_x)
    zmin = min(float(np.min(z)) for z in all_z)
    zmax = max(float(np.max(z)) for z in all_z)
    xpad = max(0.05 * (xmax - xmin), 0.3)
    zpad = max(0.08 * (zmax - zmin), 0.3)

    fig, axes = plt.subplots(1, len(cases), figsize=geom_figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, case in zip(axes, cases):
        fit = case[result_key]
        baseline_model = fit.get("baseline_model", case["model"])
        xb, zb = strain_helpers.close_curve(case["before"]["x"], case["before"]["z"])
        xa, za = strain_helpers.close_curve(case["after"]["x"], case["after"]["z"])
        xm0, zm0 = strain_helpers.close_curve(baseline_model["x"], baseline_model["z"])
        xmt, zmt = strain_helpers.close_curve(fit["model"]["x"], fit["model"]["z"])
        cfg = fit["cfg"]

        ax.axhspan(float(z_bot_min), float(z_bot_max), color="0.85", alpha=0.45, zorder=0)
        ax.axhspan(float(cfg["z_top_min"]), float(cfg["z_top_max"]), color=top_force_color, alpha=0.10, zorder=0)
        ax.plot(xb, zb, color=before_color, lw=2.0, label=before_label)
        ax.plot(xa, za, color=after_color, lw=2.0, label=after_label)
        ax.plot(xm0, zm0, color=no_top_color, lw=1.8, ls="--", label=no_top_label)
        ax.plot(xmt, zmt, color=top_force_color, lw=2.2, ls="-", label=top_force_label)

        ax.set_title(
            f"{case['folder_name']} | {case['direction']}\n"
            f"kN={cfg['kN_top']:.3f}, z=[{cfg['z_top_min']:.2f}, {cfg['z_top_max']:.2f}]"
        )
        ax.set_aspect("equal")
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(zmin - zpad, zmax + zpad)
        ax.grid(alpha=0.2)

    for ax in axes:
        ax.set_xlabel("aligned X (um)")
    axes[0].set_ylabel("bottom-aligned Z (um)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def plot_hyper_bidirectional_geometry(
    reverse_cases,
    forward_cases,
    *,
    geom_figsize=(18, 9),
    z_bot_min=0.0,
    z_bot_max=2.0,
    reverse_result_key="reverse_top_force",
    forward_result_key="forward_top_force",
    before_color="#4d4d4d",
    after_color="#1f77b4",
    no_top_color="0.35",
    top_force_color="#6a3d9a",
    suptitle="Hyper top-spring fits: reverse inflation vs forward deflation",
):
    reverse_map = {case["folder_name"]: case for case in reverse_cases}
    forward_map = {case["folder_name"]: case for case in forward_cases}
    folder_names = [case["folder_name"] for case in reverse_cases if case["folder_name"] in forward_map]
    if not folder_names:
        raise ValueError("No matching hyper cases found between reverse and forward fits.")

    all_x = []
    all_z = []
    for folder_name in folder_names:
        reverse_case = reverse_map[folder_name]
        forward_case = forward_map[folder_name]
        reverse_fit = reverse_case[reverse_result_key]
        forward_fit = forward_case[forward_result_key]
        for fit_case, fit, baseline_model in (
            (reverse_case, reverse_fit, reverse_fit.get("baseline_model", reverse_case["model"])),
            (forward_case, forward_fit, forward_fit.get("baseline_model", forward_case["model"])),
        ):
            for x, z in (
                strain_helpers.close_curve(fit_case["before"]["x"], fit_case["before"]["z"]),
                strain_helpers.close_curve(fit_case["after"]["x"], fit_case["after"]["z"]),
                strain_helpers.close_curve(baseline_model["x"], baseline_model["z"]),
                strain_helpers.close_curve(fit["model"]["x"], fit["model"]["z"]),
            ):
                all_x.append(x)
                all_z.append(z)

    xmin = min(float(np.min(x)) for x in all_x)
    xmax = max(float(np.max(x)) for x in all_x)
    zmin = min(float(np.min(z)) for z in all_z)
    zmax = max(float(np.max(z)) for z in all_z)
    xpad = max(0.05 * (xmax - xmin), 0.3)
    zpad = max(0.08 * (zmax - zmin), 0.3)

    fig, axes = plt.subplots(2, len(folder_names), figsize=geom_figsize, sharex=True, sharey=True)
    axes = np.asarray(axes)

    for col, folder_name in enumerate(folder_names):
        reverse_case = reverse_map[folder_name]
        forward_case = forward_map[folder_name]
        panel_specs = [
            (
                axes[0, col],
                reverse_case,
                reverse_case[reverse_result_key],
                reverse_case[reverse_result_key].get("baseline_model", reverse_case["model"]),
                "inflate after -> before",
            ),
            (
                axes[1, col],
                forward_case,
                forward_case[forward_result_key],
                forward_case[forward_result_key].get("baseline_model", forward_case["model"]),
                "deflate before -> after",
            ),
        ]

        for ax, case, fit, baseline_model, mode_label in panel_specs:
            xb, zb = strain_helpers.close_curve(case["before"]["x"], case["before"]["z"])
            xa, za = strain_helpers.close_curve(case["after"]["x"], case["after"]["z"])
            xm0, zm0 = strain_helpers.close_curve(baseline_model["x"], baseline_model["z"])
            xmt, zmt = strain_helpers.close_curve(fit["model"]["x"], fit["model"]["z"])
            cfg = fit["cfg"]

            ax.axhspan(float(z_bot_min), float(z_bot_max), color="0.85", alpha=0.45, zorder=0)
            ax.axhspan(float(cfg["z_top_min"]), float(cfg["z_top_max"]), color=top_force_color, alpha=0.10, zorder=0)
            ax.plot(xb, zb, color=before_color, lw=2.0, label="iso (actual before)")
            ax.plot(xa, za, color=after_color, lw=2.0, label="hyper (actual after)")
            ax.plot(xm0, zm0, color=no_top_color, lw=1.8, ls="--", label="no top force")
            ax.plot(xmt, zmt, color=top_force_color, lw=2.2, ls="-", label="top spring fit")
            ax.set_title(
                f"{folder_name} | {mode_label}\n"
                f"kN={cfg['kN_top']:.3f}, z=[{cfg['z_top_min']:.2f}, {cfg['z_top_max']:.2f}]"
            )
            ax.set_aspect("equal")
            ax.set_xlim(xmin - xpad, xmax + xpad)
            ax.set_ylim(zmin - zpad, zmax + zpad)
            ax.grid(alpha=0.2)

    for ax in axes[1, :]:
        ax.set_xlabel("aligned X (um)")
    for ax in axes[:, 0]:
        ax.set_ylabel("bottom-aligned Z (um)")

    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def _effective_sigma_profile_from_case_fit(
    case,
    fit,
    *,
    target_kind="fit",
    n_resample=305,
    kappa_floor=1e-4,
    z_pin_max=2.0,
    lam_smooth=1e-4,
    gauge_mean_sigma=1.0,
    enforce_area_match=True,
    z_taper=0.3,
):
    source_key = fit.get("source_key", "before")
    source = case[source_key]
    if target_kind == "fit":
        target = fit["model"]
    elif target_kind == "baseline":
        target = fit.get("baseline_model", case["model"])
    else:
        raise ValueError("target_kind must be 'fit' or 'baseline'.")

    effective_tension = strain_helpers.run_effective_tension_from_curves(
        source["x"],
        source["z"],
        target["x"],
        target["z"],
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_pin_max=z_pin_max,
        lam_smooth=lam_smooth,
        gauge_mean_sigma=gauge_mean_sigma,
        enforce_area_match=enforce_area_match,
        z_taper=z_taper,
    )
    s_signed, sigma_signed = strain_helpers._signed_profile_from_full_scalar(
        effective_tension["y0"],
        effective_tension["z0"],
        effective_tension["sigma_full"],
        z_pin_max=z_pin_max,
    )
    return {
        "effective_tension": effective_tension,
        "s_signed": np.asarray(s_signed, float),
        "sigma_signed": np.asarray(sigma_signed, float),
    }


def plot_hyper_bidirectional_effective_sigma(
    reverse_cases,
    forward_cases,
    *,
    sigma_figsize=(18, 7.5),
    reverse_result_key="reverse_top_force",
    forward_result_key="forward_top_force",
    n_resample=305,
    kappa_floor=1e-4,
    z_pin_max=2.0,
    lam_smooth=1e-4,
    gauge_mean_sigma=1.0,
    enforce_area_match=True,
    z_taper=0.3,
    no_top_color="0.35",
    top_force_color="#6a3d9a",
    suptitle="Effective sigma(s) for reverse inflation vs forward deflation",
):
    reverse_map = {case["folder_name"]: case for case in reverse_cases}
    forward_map = {case["folder_name"]: case for case in forward_cases}
    folder_names = [case["folder_name"] for case in reverse_cases if case["folder_name"] in forward_map]
    if not folder_names:
        raise ValueError("No matching hyper cases found between reverse and forward fits.")

    profile_store = []
    sigma_values = []
    s_values = []

    for folder_name in folder_names:
        reverse_case = reverse_map[folder_name]
        forward_case = forward_map[folder_name]
        reverse_fit = reverse_case[reverse_result_key]
        forward_fit = forward_case[forward_result_key]

        reverse_baseline = _effective_sigma_profile_from_case_fit(
            reverse_case,
            reverse_fit,
            target_kind="baseline",
            n_resample=n_resample,
            kappa_floor=kappa_floor,
            z_pin_max=z_pin_max,
            lam_smooth=lam_smooth,
            gauge_mean_sigma=gauge_mean_sigma,
            enforce_area_match=enforce_area_match,
            z_taper=z_taper,
        )
        reverse_top = _effective_sigma_profile_from_case_fit(
            reverse_case,
            reverse_fit,
            target_kind="fit",
            n_resample=n_resample,
            kappa_floor=kappa_floor,
            z_pin_max=z_pin_max,
            lam_smooth=lam_smooth,
            gauge_mean_sigma=gauge_mean_sigma,
            enforce_area_match=enforce_area_match,
            z_taper=z_taper,
        )
        forward_baseline = _effective_sigma_profile_from_case_fit(
            forward_case,
            forward_fit,
            target_kind="baseline",
            n_resample=n_resample,
            kappa_floor=kappa_floor,
            z_pin_max=z_pin_max,
            lam_smooth=lam_smooth,
            gauge_mean_sigma=gauge_mean_sigma,
            enforce_area_match=enforce_area_match,
            z_taper=z_taper,
        )
        forward_top = _effective_sigma_profile_from_case_fit(
            forward_case,
            forward_fit,
            target_kind="fit",
            n_resample=n_resample,
            kappa_floor=kappa_floor,
            z_pin_max=z_pin_max,
            lam_smooth=lam_smooth,
            gauge_mean_sigma=gauge_mean_sigma,
            enforce_area_match=enforce_area_match,
            z_taper=z_taper,
        )

        profile_store.append((folder_name, reverse_fit, forward_fit, reverse_baseline, reverse_top, forward_baseline, forward_top))
        for profile in (reverse_baseline, reverse_top, forward_baseline, forward_top):
            sigma_values.append(profile["sigma_signed"])
            s_values.append(profile["s_signed"])

    smin = min(float(np.min(s)) for s in s_values)
    smax = max(float(np.max(s)) for s in s_values)
    ymin = min(float(np.min(v)) for v in sigma_values)
    ymax = max(float(np.max(v)) for v in sigma_values)
    ypad = max(0.10 * (ymax - ymin), 0.05)

    fig, axes = plt.subplots(2, len(folder_names), figsize=sigma_figsize, sharex=True, sharey=True)
    axes = np.asarray(axes)

    for col, (folder_name, reverse_fit, forward_fit, reverse_baseline, reverse_top, forward_baseline, forward_top) in enumerate(profile_store):
        panel_specs = [
            (axes[0, col], reverse_fit, reverse_baseline, reverse_top, "inflate after -> before"),
            (axes[1, col], forward_fit, forward_baseline, forward_top, "deflate before -> after"),
        ]
        for ax, fit, baseline_profile, top_profile, mode_label in panel_specs:
            ax.axhline(0.0, color="0.6", lw=1.0, alpha=0.8)
            ax.plot(
                baseline_profile["s_signed"],
                baseline_profile["sigma_signed"],
                color=no_top_color,
                lw=1.8,
                ls="--",
                label="no top force",
            )
            ax.plot(
                top_profile["s_signed"],
                top_profile["sigma_signed"],
                color=top_force_color,
                lw=2.2,
                ls="-",
                label="top spring fit",
            )
            cfg = fit["cfg"]
            ax.set_title(
                f"{folder_name} | {mode_label}\n"
                f"kN={cfg['kN_top']:.3f}"
            )
            ax.set_xlim(smin, smax)
            ax.set_ylim(ymin - ypad, ymax + ypad)
            ax.grid(alpha=0.2)

    for ax in axes[1, :]:
        ax.set_xlabel("signed arclength from apex (um)")
    for ax in axes[:, 0]:
        ax.set_ylabel("effective sigma(s) (a.u.)")

    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def plot_top_force_strain_cases(
    cases,
    *,
    strain_figsize=(12, 7.5),
    condition_colors=None,
    no_top_color="0.35",
):
    condition_colors = condition_colors or {"hyperosm": "#1f77b4", "hypoosm": "#d62728"}

    all_s = []
    all_e = []
    for case in cases:
        all_s.append(np.asarray(case["strain"]["s_signed"], float))
        all_e.append(np.asarray(case["strain"]["strain_meas"], float))
        all_s.append(np.asarray(case["top_force"]["strain"]["s_signed"], float))
        all_e.append(np.asarray(case["top_force"]["strain"]["strain_meas"], float))

    smin = min(float(np.min(s)) for s in all_s)
    smax = max(float(np.max(s)) for s in all_s)
    emin = min(float(np.min(e)) for e in all_e)
    emax = max(float(np.max(e)) for e in all_e)
    epad = max(0.10 * (emax - emin), 0.02)

    fig, axes = plt.subplots(2, 3, figsize=strain_figsize, sharex=True, sharey=True)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, case in zip(axes.ravel(), cases):
        s0 = np.asarray(case["strain"]["s_signed"], float)
        e0 = np.asarray(case["strain"]["strain_meas"], float)
        s1 = np.asarray(case["top_force"]["strain"]["s_signed"], float)
        e1 = np.asarray(case["top_force"]["strain"]["strain_meas"], float)
        pinned = np.asarray(case["top_force"]["strain"]["pinned_signed"], bool)
        cfg = case["top_force"]["cfg"]

        ax.axis("on")
        ax.axhline(0.0, color="0.6", lw=1.0, alpha=0.8)
        ax.plot(s0, e0, color=no_top_color, lw=1.8, ls="--", label="no top force")
        ax.plot(s1, e1, color=condition_colors[case["condition"]], lw=2.0, ls="-", label="top spring fit")
        if np.any(pinned):
            ax.scatter(s1[pinned], e1[pinned], s=14, color="black", zorder=3)

        flip_parts = []
        if case.get("flip_x_before"):
            flip_parts.append("before-x")
        if case.get("flip_x_after"):
            flip_parts.append("after-x")
        flip_tag = f" | flipped {','.join(flip_parts)}" if flip_parts else ""
        ax.set_title(f"{case['folder_name']} | {case['direction']}{flip_tag}\nkN={cfg['kN_top']:.3f}")
        ax.set_xlim(smin, smax)
        ax.set_ylim(emin - epad, emax + epad)
        ax.grid(alpha=0.2)

    for ax in axes[1, :]:
        ax.set_xlabel("signed arclength from apex (um)")
    for ax in axes[:, 0]:
        ax.set_ylabel("model strain")

    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.text(0.02, 0.74, "hyperosm", rotation=90, va="center", ha="center", fontsize=12)
    fig.text(0.02, 0.29, "hypoosm", rotation=90, va="center", ha="center", fontsize=12)
    fig.suptitle("Condition-specific top-spring strain profiles")
    fig.tight_layout()
    return fig, axes
