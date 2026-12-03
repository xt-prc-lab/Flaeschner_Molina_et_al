from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.optimize import differential_evolution


def apply_shift(x, y, dx=0.0, dy=0.0):
    return np.asarray(x, float) + float(dx), np.asarray(y, float) + float(dy)


def close_curve(y, z):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    if len(y) >= 2 and (np.isclose(y[0], y[-1]) and np.isclose(z[0], z[-1])):
        return y, z
    return np.r_[y, y[0]], np.r_[z, z[0]]


def drop_dup(y, z, atol=1e-12):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    if len(y) >= 2 and np.isclose(y[0], y[-1], atol=atol) and np.isclose(z[0], z[-1], atol=atol):
        return y[:-1], z[:-1]
    return y, z


def prepare_curve(y, z, center_by_midrange=True):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    y, z = close_curve(y, z)
    y, z = ensure_ccw(y, z)
    z = z - float(np.min(z))
    if center_by_midrange:
        y = y - 0.5 * (float(np.max(y)) + float(np.min(y)))
    else:
        y = y - float(np.mean(y))
    y, z = close_curve(y, z)
    return y, z


def _display_offsets(y, z, center_by_midrange=True):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    z_shift = -float(np.min(z))
    if center_by_midrange:
        y_shift = -0.5 * (float(np.max(y)) + float(np.min(y)))
    else:
        y_shift = -float(np.mean(y))
    return y_shift, z_shift


def _apply_display_offsets(y, z, offsets):
    y_shift, z_shift = offsets
    return np.asarray(y, float) + float(y_shift), np.asarray(z, float) + float(z_shift)


def polygon_area(y, z):
    y, z = close_curve(y, z)
    return 0.5 * np.sum(y[:-1] * z[1:] - y[1:] * z[:-1])


def resample_uniform_arclength_3(y, z, n=800):
    y, z = close_curve(y, z)
    ds = np.hypot(np.diff(y), np.diff(z))
    s = np.r_[0.0, np.cumsum(ds)]
    length = float(s[-1])
    if length <= 0:
        raise ValueError("Curve length is zero.")
    su = np.linspace(0.0, length, int(n) + 1)
    yu = np.interp(su, s, y)
    zu = np.interp(su, s, z)
    return yu, zu, su


def outward_unit_normals_closed(y, z):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    dy = np.roll(y, -1) - np.roll(y, 1)
    dz = np.roll(z, -1) - np.roll(z, 1)
    length = np.hypot(dy, dz)
    length[length == 0] = 1.0
    ty, tz = dy / length, dz / length
    ny, nz = -tz, ty

    yc, zc = float(np.mean(y)), float(np.mean(z))
    flip = (ny * (y - yc) + nz * (z - zc)) < 0
    ny[flip] *= -1
    nz[flip] *= -1

    n_length = np.hypot(ny, nz)
    n_length[n_length == 0] = 1.0
    return ny / n_length, nz / n_length


def branch_from_apex(y, z, ny, nz, idx_apex, direction, stop_mask):
    n_pts = len(y)
    idxs = [idx_apex]
    i = idx_apex
    for _ in range(n_pts - 1):
        i = (i + direction) % n_pts
        idxs.append(i)
        if stop_mask[i]:
            break
    idxs = np.asarray(idxs, int)
    yb, zb = y[idxs], z[idxs]
    nyb, nzb = ny[idxs], nz[idxs]
    ds = np.hypot(np.diff(yb), np.diff(zb))
    sb = np.r_[0.0, np.cumsum(ds)]
    return sb, yb, zb, nyb, nzb, idxs


def interp_branch(t, s, y, z, ny, nz):
    t = np.asarray(t, float)
    t = np.clip(t, 0.0, float(s[-1]))

    yi = np.interp(t, s, y)
    zi = np.interp(t, s, z)
    nyi = np.interp(t, s, ny)
    nzi = np.interp(t, s, nz)

    n_length = np.hypot(nyi, nzi)
    if np.isscalar(n_length) or n_length.shape == ():
        if n_length == 0:
            n_length = 1.0
        return yi, zi, nyi / n_length, nzi / n_length

    n_length[n_length == 0] = 1.0
    return yi, zi, nyi / n_length, nzi / n_length


def _DtD_periodic(n_pts, ds):
    ds2 = float(ds) * float(ds)
    a = np.zeros((n_pts, n_pts), float)
    for i in range(n_pts):
        a[i, i] += 2.0 / ds2
        a[i, (i - 1) % n_pts] += -1.0 / ds2
        a[i, (i + 1) % n_pts] += -1.0 / ds2
    return a


def _Dt_g_periodic(g, ds):
    g = np.asarray(g, float)
    return (np.roll(g, -1) - np.roll(g, 1)) / (2.0 * float(ds))


def tangent_normal_curvature(y, z):
    y, z = close_curve(y, z)
    y0, z0 = y[:-1], z[:-1]

    ds = float(np.mean(np.hypot(np.diff(y), np.diff(z))))
    if ds <= 0:
        ds = 1.0

    dy = np.roll(y0, -1) - np.roll(y0, 1)
    dz = np.roll(z0, -1) - np.roll(z0, 1)
    length = np.hypot(dy, dz)
    length[length == 0] = 1.0
    ty, tz = dy / length, dz / length
    ny, nz = -tz, ty

    dty = (np.roll(ty, -1) - np.roll(ty, 1)) / (2.0 * ds)
    dtz = (np.roll(tz, -1) - np.roll(tz, 1)) / (2.0 * ds)
    kappa = np.hypot(dty, dtz)

    return (
        np.r_[ty, ty[0]],
        np.r_[tz, tz[0]],
        np.r_[ny, ny[0]],
        np.r_[nz, nz[0]],
        np.r_[kappa, kappa[0]],
        ds,
    )


def mask_largest_block_in_band(values, vmin, vmax):
    values = np.asarray(values, float)
    n_pts = len(values)
    if vmin is None or vmax is None:
        return np.zeros(n_pts, bool)

    in_band = (values >= float(vmin)) & (values <= float(vmax))
    if not np.any(in_band):
        return np.zeros(n_pts, bool)

    doubled = np.r_[in_band, in_band]
    best_len, best_start = 0, 0
    cur_len, cur_start = 0, 0

    for i, val in enumerate(doubled):
        if val and cur_len == 0:
            cur_start, cur_len = i, 1
        elif val:
            cur_len += 1
        else:
            if cur_len > best_len and cur_start < n_pts:
                best_len, best_start = cur_len, cur_start
            cur_len = 0

    if cur_len > best_len and cur_start < n_pts:
        best_len, best_start = cur_len, cur_start

    best_len = min(best_len, n_pts)
    idx = (np.arange(best_start, best_start + best_len) % n_pts).astype(int)
    mask = np.zeros(n_pts, bool)
    mask[idx] = True
    return mask


def mask_in_band(values, vmin, vmax):
    values = np.asarray(values, float)
    if vmin is None or vmax is None:
        return np.zeros(len(values), bool)
    return (values >= float(vmin)) & (values <= float(vmax))


def make_symmetric_side_bands(abs_y_min, abs_y_max, k_normal, k_tangent=0.0):
    abs_y_min = float(abs_y_min)
    abs_y_max = float(abs_y_max)
    if abs_y_min < 0 or abs_y_max <= abs_y_min:
        raise ValueError("Use positive side-band magnitudes with abs_y_max > abs_y_min.")

    return [
        {
            "label": "left side pull",
            "y_min": -abs_y_max,
            "y_max": -abs_y_min,
            "kN": float(k_normal),
            "kT": float(k_tangent),
        },
        {
            "label": "right side pull",
            "y_min": abs_y_min,
            "y_max": abs_y_max,
            "kN": float(k_normal),
            "kT": float(k_tangent),
        },
    ]


def _normalize_side_springs(side_springs):
    normalized = []
    for idx, band in enumerate(side_springs or []):
        if band is None:
            continue
        y_min = band.get("y_min")
        y_max = band.get("y_max")
        if y_min is None or y_max is None:
            raise ValueError(f"Side spring band {idx} needs both 'y_min' and 'y_max'.")
        normalized.append(
            {
                "label": band.get("label", f"side band {idx + 1}"),
                "y_min": float(y_min),
                "y_max": float(y_max),
                "kN": float(band.get("kN", band.get("k_normal", 0.0))),
                "kT": float(band.get("kT", band.get("k_tangent", 0.0))),
            }
        )
    return normalized


def inflate_with_regional_springs(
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
    y0, z0, _ = resample_uniform_arclength_3(yA, zA, n=n_resample)
    yB_u, zB_u, _ = resample_uniform_arclength_3(yB, zB, n=n_resample)

    areaA = polygon_area(y0, z0)
    areaB = polygon_area(yB_u, zB_u)
    dA_target = abs(areaB) - abs(areaA)
    n_pts = len(y0) - 1
    empty_side_masks = []
    if dA_target <= 0:
        info = {
            "note": "Before already >= After (abs area).",
            "areaA": areaA,
            "areaB": areaB,
            "mask_bot": np.zeros(n_pts, bool),
            "mask_top": np.zeros(n_pts, bool),
            "mask_sides": empty_side_masks,
            "u": np.zeros(n_pts),
            "v": np.zeros(n_pts),
        }
        return y0, z0, y0, z0, info

    ty, tz, ny, nz, kappa, ds = tangent_normal_curvature(y0, z0)
    z_open = z0[:-1]
    y_open = y0[:-1]

    eps = 1e-3 * max(np.ptp(y0), np.ptp(z0), 1.0)
    area_test = polygon_area(y0 + eps * ny, z0 + eps * nz)
    if abs(area_test) < abs(areaA):
        ny, nz = -ny, -nz

    m_bot = mask_largest_block_in_band(z_open, z_bot_min, z_bot_max)
    m_top = mask_largest_block_in_band(z_open, z_top_min, z_top_max)
    side_bands = _normalize_side_springs(side_springs)
    side_masks = [mask_in_band(y_open, band["y_min"], band["y_max"]) for band in side_bands]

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

        try:
            u1_free = np.linalg.solve(a, b)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "Normal spring setup is singular. Reduce the magnitude of negative spring constants."
            ) from exc

        u1 = np.zeros(n_pts, float)
        u1[free_idx] = u1_free
        u1[m_bot] = 0.0
    else:
        lmat = _DtD_periodic(n_pts, ds)
        a = lmat + np.diag(k2 + normal_weights)
        b = np.ones(n_pts, float)
        try:
            u1 = np.linalg.solve(a, b)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "Normal spring setup is singular. Reduce the magnitude of negative spring constants."
            ) from exc

    denom = np.sum(u1) * ds
    if denom <= 0:
        raise ValueError("Unexpected: integral(u1 ds) <= 0. Reduce negative spring magnitudes.")

    c = dA_target / denom
    u = c * u1
    l_v = _DtD_periodic(n_pts, ds)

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
        b = _Dt_g_periodic(g, ds)
        try:
            v_local = np.linalg.solve(a, b)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "Tangential spring setup is singular. Reduce the magnitude of negative spring constants."
            ) from exc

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
        area_new = polygon_area(y_new, z_new)

        dA_now = abs(area_new) - abs(areaA)
        if dA_now <= 1e-12:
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
        "area_new": polygon_area(y_new, z_new),
        "mask_bot": m_bot,
        "mask_top": m_top,
        "mask_sides": side_masks,
        "normal_weights": normal_weights,
        "tangent_weights": tangent_weights,
        "u": u,
        "v": v,
    }
    return y0, z0, y_new, z_new, info


def inflate_bottom_pin_top_cap_two_springs(*args, **kwargs):
    return inflate_with_regional_springs(*args, **kwargs)


def segment_strain_same_mesh(y0, z0, y_new, z_new, z_bot_min, z_bot_max, enforce_pinned_zero=True):
    y0, z0 = drop_dup(y0, z0)
    y1, z1 = drop_dup(y_new, z_new)
    if len(y0) != len(y1):
        raise ValueError("Expected same mesh size for before and inflated curves.")

    n_pts = len(y0)
    idx_apex = int(np.argmax(z0))

    mask_bot = (z0 >= float(z_bot_min)) & (z0 <= float(z_bot_max))
    if not np.any(mask_bot):
        mask_bot = z0 <= (np.min(z0) + 0.05)

    def walk(direction):
        idxs = [idx_apex]
        i = idx_apex
        for _ in range(n_pts - 1):
            i = (i + direction) % n_pts
            idxs.append(i)
            if mask_bot[i]:
                break
        idxs = np.asarray(idxs, int)

        yy0, zz0 = y0[idxs], z0[idxs]
        yy1, zz1 = y1[idxs], z1[idxs]

        ds0 = np.hypot(np.diff(yy0), np.diff(zz0))
        ds1 = np.hypot(np.diff(yy1), np.diff(zz1))

        s = np.r_[0.0, np.cumsum(ds0)]
        e_seg = (ds1 / np.maximum(ds0, 1e-12)) - 1.0
        e = np.r_[e_seg, e_seg[-1] if len(e_seg) else 0.0]

        pinned = mask_bot[idxs].copy()
        return s, e, pinned

    sL, eL, pL = walk(direction=-1)
    sR, eR, pR = walk(direction=+1)

    s_left = -sL[::-1]
    e_left = eL[::-1]
    p_left = pL[::-1]

    s_right = sR[1:]
    e_right = eR[1:]
    p_right = pR[1:]

    s_signed = np.r_[s_left, s_right]
    strain = np.r_[e_left, e_right]
    pinned_signed = np.r_[p_left, p_right]

    if enforce_pinned_zero:
        strain[pinned_signed] = 0.0

    return {"s_signed": s_signed, "strain_meas": strain, "pinned_signed": pinned_signed}


def load_shifted_curves(npz_before, npz_after, key_y, key_z, shifts, align_curves=False, center_by_midrange=True):
    before = np.load(npz_before)
    after = np.load(npz_after)

    y_before, z_before = before[key_y], before[key_z]
    y_after, z_after = after[key_y], after[key_z]

    y_before, z_before = apply_shift(
        y_before,
        z_before,
        dx=shifts.get("before_x", 0.0),
        dy=shifts.get("before_y", 0.0),
    )
    y_after, z_after = apply_shift(
        y_after,
        z_after,
        dx=shifts.get("after_x", 0.0),
        dy=shifts.get("after_y", 0.0),
    )
    if align_curves:
        y_before, z_before = prepare_curve(y_before, z_before, center_by_midrange=center_by_midrange)
        y_after, z_after = prepare_curve(y_after, z_after, center_by_midrange=center_by_midrange)
    return y_before, z_before, y_after, z_after


def run_analysis(
    npz_before,
    npz_after,
    key_y,
    key_z,
    shifts,
    n_resample,
    kappa_floor,
    z_bot_min,
    z_bot_max,
    bottom_mode,
    k_n_bot,
    z_top_min,
    z_top_max,
    spring_sets,
    k_t_bot=None,
    side_springs=None,
    use_tangential=False,
    n_iter=2,
    align_curves=False,
    center_by_midrange=True,
):
    y_before, z_before, y_after, z_after = load_shifted_curves(
        npz_before=npz_before,
        npz_after=npz_after,
        key_y=key_y,
        key_z=key_z,
        shifts=shifts,
        align_curves=align_curves,
        center_by_midrange=center_by_midrange,
    )

    default_side_springs = _normalize_side_springs(side_springs)
    results = []
    all_side_springs = []
    all_top_bands = []
    for spring_cfg in spring_sets:
        case_side_springs = _normalize_side_springs(spring_cfg.get("side_springs", default_side_springs))
        case_z_top_min = float(spring_cfg.get("z_top_min", z_top_min))
        case_z_top_max = float(spring_cfg.get("z_top_max", z_top_max))
        y0, z0, y_infl, z_infl, info = inflate_with_regional_springs(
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
            z_top_min=case_z_top_min,
            z_top_max=case_z_top_max,
            kN_top=float(spring_cfg.get("kN_top", 0.0)),
            kT_top=float(spring_cfg.get("kT_top", 0.0)),
            side_springs=case_side_springs,
            use_tangential=use_tangential,
            n_iter=n_iter,
        )
        strain = segment_strain_same_mesh(
            y0,
            z0,
            y_infl,
            z_infl,
            z_bot_min,
            z_bot_max,
            enforce_pinned_zero=(str(bottom_mode).lower() == "hard"),
        )
        results.append(
            {
                "cfg": {**spring_cfg, "side_springs": case_side_springs},
                "y0": y0,
                "z0": z0,
                "yInfl": y_infl,
                "zInfl": z_infl,
                "info": info,
                "S": strain,
            }
        )
        for band in case_side_springs:
            if band not in all_side_springs:
                all_side_springs.append(band)
        top_band = {"z_min": case_z_top_min, "z_max": case_z_top_max}
        if top_band not in all_top_bands:
            all_top_bands.append(top_band)

    y0b, z0b = drop_dup(results[0]["y0"], results[0]["z0"])
    idx_apex_bef = int(np.argmax(z0b))
    mask_bot_bef = (z0b >= z_bot_min) & (z0b <= z_bot_max)
    if not np.any(mask_bot_bef):
        mask_bot_bef = z0b <= (np.min(z0b) + 0.05)

    ny0b, nz0b = outward_unit_normals_closed(y0b, z0b)
    sL_bef, _, _, _, _, _ = branch_from_apex(
        y0b, z0b, ny0b, nz0b, idx_apex_bef, direction=-1, stop_mask=mask_bot_bef
    )
    sR_bef, _, _, _, _, _ = branch_from_apex(
        y0b, z0b, ny0b, nz0b, idx_apex_bef, direction=+1, stop_mask=mask_bot_bef
    )
    l_left_bef = float(sL_bef[-1])
    l_right_bef = float(sR_bef[-1])

    y_ref, z_ref, _ = resample_uniform_arclength_3(y_after, z_after, n=n_resample)
    y_ref, z_ref = drop_dup(y_ref, z_ref)
    idx_apex_ref = int(np.argmax(z_ref))
    mask_bot_ref = (z_ref >= z_bot_min) & (z_ref <= z_bot_max)
    if not np.any(mask_bot_ref):
        mask_bot_ref = z_ref <= (np.min(z_ref) + 0.05)

    ny_ref, nz_ref = outward_unit_normals_closed(y_ref, z_ref)
    sL_ref, yL, zL, nyL, nzL, _ = branch_from_apex(
        y_ref, z_ref, ny_ref, nz_ref, idx_apex_ref, direction=-1, stop_mask=mask_bot_ref
    )
    sR_ref, yR, zR, nyR, nzR, _ = branch_from_apex(
        y_ref, z_ref, ny_ref, nz_ref, idx_apex_ref, direction=+1, stop_mask=mask_bot_ref
    )
    l_left_ref = float(sL_ref[-1])
    l_right_ref = float(sR_ref[-1])

    scaleL = (l_left_ref / l_left_bef) if l_left_bef > 1e-9 else 1.0
    scaleR = (l_right_ref / l_right_bef) if l_right_bef > 1e-9 else 1.0
    left_limit_bef = -l_left_ref / scaleL
    right_limit_bef = l_right_ref / scaleR

    return {
        "y_before": y_before,
        "z_before": z_before,
        "y_after": y_after,
        "z_after": z_after,
        "results": results,
        "yRef": y_ref,
        "zRef": z_ref,
        "ref_left": (sL_ref, yL, zL, nyL, nzL),
        "ref_right": (sR_ref, yR, zR, nyR, nzR),
        "scaleL": scaleL,
        "scaleR": scaleR,
        "left_limit_bef": left_limit_bef,
        "right_limit_bef": right_limit_bef,
        "side_springs_template": default_side_springs,
        "all_side_springs": all_side_springs,
        "all_top_bands": all_top_bands,
        "bottom_mode": str(bottom_mode).lower(),
        "z_bot_min": z_bot_min,
        "z_bot_max": z_bot_max,
        "k_t_bot": k_t_bot,
        "z_top_min": z_top_min,
        "z_top_max": z_top_max,
    }


def print_case_summary(analysis):
    for result in analysis["results"]:
        strain = result["S"]["strain_meas"]
        pinned = result["S"]["pinned_signed"]
        print(
            result["cfg"]["label"],
            "pinned points:",
            int(np.sum(pinned)),
            "min/max strain:",
            float(np.min(strain)),
            float(np.max(strain)),
        )


def select_case_analysis(analysis, case_index):
    result = analysis["results"][case_index]
    cfg = result["cfg"]
    case_side_springs = _normalize_side_springs(cfg.get("side_springs", []))
    case_top_band = {
        "z_min": float(cfg.get("z_top_min", analysis["z_top_min"])),
        "z_max": float(cfg.get("z_top_max", analysis["z_top_max"])),
    }

    subset = dict(analysis)
    subset["results"] = [result]
    subset["all_side_springs"] = case_side_springs
    subset["all_top_bands"] = [case_top_band] if float(cfg.get("kN_top", 0.0)) != 0.0 else []
    subset["residual_profiles"] = [analysis["residual_profiles"][case_index]] if "residual_profiles" in analysis else None
    return subset


def plot_geometry_and_crown(
    analysis,
    strain_amp_um,
    spoke_stride,
    crown_colors,
    crown_styles,
    xlim,
    ylim,
    col_before,
    col_after,
    show_visible_band=False,
    visible_band_min=None,
    visible_band_max=None,
    show_top_band=True,
    show_side_bands=True,
    align_display=False,
    center_by_midrange=True,
):
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 9.3), gridspec_kw={"height_ratios": [1.0, 1.05]})
    plt.subplots_adjust(hspace=0.35)

    y_before_c, z_before_c = close_curve(analysis["y_before"], analysis["z_before"])
    y_after_c, z_after_c = close_curve(analysis["y_after"], analysis["z_after"])
    before_offsets = _display_offsets(y_before_c, z_before_c, center_by_midrange) if align_display else (0.0, 0.0)
    after_offsets = _display_offsets(y_after_c, z_after_c, center_by_midrange) if align_display else (0.0, 0.0)
    y_before_c, z_before_c = _apply_display_offsets(y_before_c, z_before_c, before_offsets)
    y_after_c, z_after_c = _apply_display_offsets(y_after_c, z_after_c, after_offsets)

    ax0.plot(y_before_c, z_before_c, lw=2.5, color=col_before, label="Iso")
    ax0.plot(y_after_c, z_after_c, lw=2.5, color=col_after, label="Hypo")

    for i, result in enumerate(analysis["results"]):
        y_infl, z_infl = close_curve(result["yInfl"], result["zInfl"])
        infl_offsets = _display_offsets(y_infl, z_infl, center_by_midrange) if align_display else (0.0, 0.0)
        y_infl, z_infl = _apply_display_offsets(y_infl, z_infl, infl_offsets)
        ax0.plot(
            y_infl,
            z_infl,
            lw=3.0,
            ls=crown_styles[i % len(crown_styles)],
            color=crown_colors[i % len(crown_colors)],
            label=result["cfg"]["label"],
        )

    ax0.axhspan(analysis["z_bot_min"] + after_offsets[1], analysis["z_bot_max"] + after_offsets[1], alpha=0.10, label="pinned")
    if show_top_band:
        for i, band in enumerate(analysis["all_top_bands"]):
            label = "top band" if i == 0 else None
            ax0.axhspan(
                band["z_min"] + after_offsets[1],
                band["z_max"] + after_offsets[1],
                alpha=0.10,
                color="purple",
                label=label,
            )
    if show_side_bands:
        for i, band in enumerate(analysis["all_side_springs"]):
            label = "side pull band" if i == 0 else None
            ax0.axvspan(
                band["y_min"] + after_offsets[0],
                band["y_max"] + after_offsets[0],
                alpha=0.08,
                color="#1f77b4",
                label=label,
            )

    ax0.set_xlabel("y (µm)")
    ax0.set_ylabel("z (µm)")
    ax0.set_aspect("equal", adjustable="box")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_xlim(list(xlim))
    ax0.set_ylim(list(ylim))
    ax0.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)

    ref_offsets = _display_offsets(analysis["yRef"], analysis["zRef"], center_by_midrange) if align_display else (0.0, 0.0)
    y_ref_plot, z_ref_plot = _apply_display_offsets(analysis["yRef"], analysis["zRef"], ref_offsets)
    ax1.plot(y_ref_plot, z_ref_plot, lw=3, color=col_after, label="After (ref, ε=0)")
    ax1.axhspan(analysis["z_bot_min"] + ref_offsets[1], analysis["z_bot_max"] + ref_offsets[1], alpha=0.10, label="pinned")
    if show_top_band:
        for i, band in enumerate(analysis["all_top_bands"]):
            label = "top band" if i == 0 else None
            ax1.axhspan(
                band["z_min"] + ref_offsets[1],
                band["z_max"] + ref_offsets[1],
                alpha=0.10,
                color="purple",
                label=label,
            )
    if show_side_bands:
        for i, band in enumerate(analysis["all_side_springs"]):
            label = "side pull band" if i == 0 else None
            ax1.axvspan(
                band["y_min"] + ref_offsets[0],
                band["y_max"] + ref_offsets[0],
                alpha=0.08,
                color="#1f77b4",
                label=label,
            )
    if show_visible_band:
        ax1.axhspan(
            visible_band_min + ref_offsets[1],
            visible_band_max + ref_offsets[1],
            alpha=0.20,
            color="red",
            label="visible band",
        )

    x_full = np.asarray(analysis["results"][0]["S"]["s_signed"], float)
    ok_full = (x_full >= analysis["left_limit_bef"]) & (x_full <= analysis["right_limit_bef"])
    sL_ref, yL, zL, nyL, nzL = analysis["ref_left"]
    sR_ref, yR, zR, nyR, nzR = analysis["ref_right"]

    for i, result in enumerate(analysis["results"]):
        xs = x_full[ok_full]
        es = np.asarray(result["S"]["strain_meas"], float)[ok_full].copy()
        pin_ok = np.asarray(result["S"]["pinned_signed"], bool)[ok_full].copy()

        pos = xs >= 0
        tpos = xs[pos] * analysis["scaleR"]
        tneg = (-xs[~pos]) * analysis["scaleL"]

        y_map = np.empty_like(xs)
        z_map = np.empty_like(xs)
        ny_map = np.empty_like(xs)
        nz_map = np.empty_like(xs)

        if np.any(pos):
            yp, zp, nyp, nzp = interp_branch(tpos, sR_ref, yR, zR, nyR, nzR)
            y_map[pos], z_map[pos], ny_map[pos], nz_map[pos] = yp, zp, nyp, nzp
        if np.any(~pos):
            yn, zn, nyn, nzn = interp_branch(tneg, sL_ref, yL, zL, nyL, nzL)
            y_map[~pos], z_map[~pos], ny_map[~pos], nz_map[~pos] = yn, zn, nyn, nzn

        if analysis["bottom_mode"] == "hard":
            es[pin_ok] = 0.0

        y_tip = y_map + strain_amp_um * es * ny_map
        z_tip = z_map + strain_amp_um * es * nz_map
        y_map_plot, z_map_plot = _apply_display_offsets(y_map, z_map, ref_offsets)
        y_tip_plot, z_tip_plot = _apply_display_offsets(y_tip, z_tip, ref_offsets)
        ax1.plot(
            y_tip_plot,
            z_tip_plot,
            lw=2.2,
            ls=crown_styles[i % len(crown_styles)],
            color=crown_colors[i % len(crown_colors)],
            label=f"{result['cfg']['label']} strain",
        )

        if spoke_stride and spoke_stride > 0:
            for k in range(0, len(xs), int(spoke_stride)):
                if analysis["bottom_mode"] == "hard" and pin_ok[k]:
                    continue
                ax1.plot(
                    [y_map_plot[k], y_tip_plot[k]],
                    [z_map_plot[k], z_tip_plot[k]],
                    lw=0.7,
                    alpha=0.18,
                    color="0.70",
                )

    ax1.set_xlabel("y (µm)")
    ax1.set_ylabel("z (µm)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(list(xlim))
    ax1.set_ylim(list(ylim))
    ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    return fig, (ax0, ax1)


def plot_strain_profiles(analysis, crown_colors, crown_styles, s_gap):
    fig, ax = plt.subplots(figsize=(7.8, 4.8))

    for i, result in enumerate(analysis["results"]):
        xs_all = np.asarray(result["S"]["s_signed"], float)
        es_all = np.asarray(result["S"]["strain_meas"], float)
        ok = (xs_all >= analysis["left_limit_bef"]) & (xs_all <= analysis["right_limit_bef"])

        xs = xs_all[ok]
        es = es_all[ok]
        mL = xs < -s_gap
        mR = xs > s_gap

        color = crown_colors[i % len(crown_colors)]
        linestyle = crown_styles[i % len(crown_styles)]
        label = result["cfg"]["label"]

        if np.any(mL):
            order = np.argsort(xs[mL])
            ax.plot(xs[mL][order], es[mL][order], lw=2.2, ls=linestyle, color=color, label=label)
        if np.any(mR):
            order = np.argsort(xs[mR])
            ax.plot(xs[mR][order], es[mR][order], lw=2.2, ls=linestyle, color=color)

    ax.set_xlabel("signed arclength from apex (µm)")
    ax.set_ylabel("strain ε")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=1)
    fig.tight_layout()
    return fig, ax


def _curve_branches_from_apex(y, z, z_bot_min, z_bot_max):
    y_open, z_open = drop_dup(y, z)
    idx_apex = int(np.argmax(z_open))
    mask_bot = (z_open >= float(z_bot_min)) & (z_open <= float(z_bot_max))
    if not np.any(mask_bot):
        mask_bot = z_open <= (np.min(z_open) + 0.05)

    ny, nz = outward_unit_normals_closed(y_open, z_open)
    left = branch_from_apex(y_open, z_open, ny, nz, idx_apex, direction=-1, stop_mask=mask_bot)
    right = branch_from_apex(y_open, z_open, ny, nz, idx_apex, direction=+1, stop_mask=mask_bot)
    return left, right


def _interpolate_signed_curve(branch_left, branch_right, s_signed):
    s_signed = np.asarray(s_signed, float)
    sL, yL, zL, _, _, _ = branch_left
    sR, yR, zR, _, _, _ = branch_right

    y_interp = np.empty_like(s_signed)
    z_interp = np.empty_like(s_signed)
    left_mask = s_signed < 0
    right_mask = ~left_mask

    if np.any(left_mask):
        y_interp[left_mask] = np.interp(-s_signed[left_mask], sL, yL)
        z_interp[left_mask] = np.interp(-s_signed[left_mask], sL, zL)
    if np.any(right_mask):
        y_interp[right_mask] = np.interp(s_signed[right_mask], sR, yR)
        z_interp[right_mask] = np.interp(s_signed[right_mask], sR, zR)

    return y_interp, z_interp


def compute_residual_profiles(analysis):
    ref_left, ref_right = _curve_branches_from_apex(
        analysis["y_after"],
        analysis["z_after"],
        analysis["z_bot_min"],
        analysis["z_bot_max"],
    )
    sL_ref, _, _, nyL_ref, nzL_ref, _ = ref_left
    sR_ref, _, _, nyR_ref, nzR_ref, _ = ref_right

    left_limit = -float(sL_ref[-1])
    right_limit = float(sR_ref[-1])
    residual_profiles = []

    for result in analysis["results"]:
        model_left, model_right = _curve_branches_from_apex(
            result["yInfl"],
            result["zInfl"],
            analysis["z_bot_min"],
            analysis["z_bot_max"],
        )
        model_left_limit = -float(model_left[0][-1])
        model_right_limit = float(model_right[0][-1])

        overlap_left = max(left_limit, model_left_limit)
        overlap_right = min(right_limit, model_right_limit)
        if overlap_right <= overlap_left:
            raise ValueError(f"No overlapping residual range for case '{result['cfg']['label']}'.")

        s_signed = np.linspace(overlap_left, overlap_right, 500)
        y_ref, z_ref = _interpolate_signed_curve(ref_left, ref_right, s_signed)
        y_model, z_model = _interpolate_signed_curve(model_left, model_right, s_signed)

        ny_ref = np.empty_like(s_signed)
        nz_ref = np.empty_like(s_signed)
        left_mask = s_signed < 0
        right_mask = ~left_mask
        if np.any(left_mask):
            ny_ref[left_mask] = np.interp(-s_signed[left_mask], sL_ref, nyL_ref)
            nz_ref[left_mask] = np.interp(-s_signed[left_mask], sL_ref, nzL_ref)
        if np.any(right_mask):
            ny_ref[right_mask] = np.interp(s_signed[right_mask], sR_ref, nyR_ref)
            nz_ref[right_mask] = np.interp(s_signed[right_mask], sR_ref, nzR_ref)

        residual_y = y_model - y_ref
        residual_z = z_model - z_ref
        normal_residual = residual_y * ny_ref + residual_z * nz_ref
        distance_residual = np.hypot(residual_y, residual_z)

        residual_profiles.append(
            {
                "label": result["cfg"]["label"],
                "s_signed": s_signed,
                "y_ref": y_ref,
                "z_ref": z_ref,
                "y_model": y_model,
                "z_model": z_model,
                "residual_y": residual_y,
                "residual_z": residual_z,
                "normal_residual": normal_residual,
                "distance_residual": distance_residual,
                "rmse": float(np.sqrt(np.mean(distance_residual ** 2))),
                "normal_rms": float(np.sqrt(np.mean(normal_residual ** 2))),
                "apex_normal_residual": float(normal_residual[np.argmin(np.abs(s_signed))]),
                "apex_distance_residual": float(distance_residual[np.argmin(np.abs(s_signed))]),
            }
        )

    analysis["residual_profiles"] = residual_profiles
    return residual_profiles


def plot_residual_profiles(analysis, crown_colors, crown_styles, use_normal_residual=False, residual_window=None):
    residual_profiles = analysis.get("residual_profiles")
    if residual_profiles is None:
        residual_profiles = compute_residual_profiles(analysis)

    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    key = "normal_residual" if use_normal_residual else "distance_residual"
    ylabel = "signed normal residual to hypo (um)" if use_normal_residual else "distance residual to hypo (um)"

    for i, profile in enumerate(residual_profiles):
        s_signed = np.asarray(profile["s_signed"], float)
        values = np.asarray(profile[key], float)
        normal_values = np.asarray(profile["normal_residual"], float)
        distance_values = np.asarray(profile["distance_residual"], float)

        if residual_window is not None:
            xmin, xmax = residual_window
            mask = (s_signed >= float(xmin)) & (s_signed <= float(xmax))
            if not np.any(mask):
                continue
            s_plot = s_signed[mask]
            values = values[mask]
            normal_values = normal_values[mask]
            distance_values = distance_values[mask]
        else:
            s_plot = s_signed

        apex_idx = int(np.argmin(np.abs(s_plot)))
        window_normal_rms = float(np.sqrt(np.mean(normal_values ** 2)))
        window_distance_rmse = float(np.sqrt(np.mean(distance_values ** 2)))
        apex_normal = float(normal_values[apex_idx])
        apex_distance = float(distance_values[apex_idx])
        cumulative_normal_abs = float(np.trapz(np.abs(normal_values), s_plot))
        cumulative_distance = float(np.trapz(distance_values, s_plot))
        metric_label = (
            f"normal RMS={window_normal_rms:.3f} um, cum|r|={cumulative_normal_abs:.3f} um^2, apex={apex_normal:.3f} um"
            if use_normal_residual
            else f"RMSE={window_distance_rmse:.3f} um, cumulative={cumulative_distance:.3f} um^2, apex={apex_distance:.3f} um"
        )
        ax.plot(
            s_plot,
            values,
            lw=2.2,
            ls=crown_styles[i % len(crown_styles)],
            color=crown_colors[i % len(crown_colors)],
            label=f"{profile['label']} ({metric_label})",
        )

    if use_normal_residual:
        ax.axhline(0.0, lw=1.0, color="0.5", alpha=0.7)

    ax.set_xlabel("signed arclength from apex (um)")
    ax.set_ylabel(ylabel)
    if residual_window is not None:
        ax.set_xlim([float(residual_window[0]), float(residual_window[1])])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    fig.subplots_adjust(right=0.68)
    return fig, ax


def plot_geometry_with_residual_x_panel(
    analysis,
    geometry_labels,
    residual_labels,
    crown_colors,
    crown_styles,
    xlim,
    ylim,
    col_before,
    col_after,
    use_normal_residual=False,
    residual_z_min=6.0,
    residual_panel_height=0.32,
    show_visible_band=False,
    visible_band_min=None,
    visible_band_max=None,
    show_top_band=True,
    show_side_bands=True,
    align_display=False,
    center_by_midrange=True,
):
    residual_profiles = analysis.get("residual_profiles")
    if residual_profiles is None or any(("y_ref" not in profile) or ("z_ref" not in profile) for profile in residual_profiles):
        residual_profiles = compute_residual_profiles(analysis)

    style_lookup = {}
    for i, result in enumerate(analysis["results"]):
        style_lookup[result["cfg"]["label"]] = {
            "result": result,
            "color": crown_colors[i % len(crown_colors)],
            "linestyle": crown_styles[i % len(crown_styles)],
        }

    profile_lookup = {profile["label"]: profile for profile in residual_profiles}

    def resolve_case_entries(labels, source_lookup, kind):
        entries = []
        for label in labels:
            if label not in source_lookup:
                raise KeyError(f"{kind} label '{label}' not found in analysis results.")
            entries.append((label, source_lookup[label]))
        return entries

    geometry_entries = resolve_case_entries(geometry_labels, style_lookup, "geometry")
    residual_entries = resolve_case_entries(residual_labels, style_lookup, "residual")
    selected_side_bands = []
    selected_top_bands = []
    for _, entry in geometry_entries:
        cfg = entry["result"]["cfg"]
        for band in _normalize_side_springs(cfg.get("side_springs", [])):
            if band not in selected_side_bands:
                selected_side_bands.append(band)
        if float(cfg.get("kN_top", 0.0)) != 0.0:
            top_band = {
                "z_min": float(cfg.get("z_top_min", analysis["z_top_min"])),
                "z_max": float(cfg.get("z_top_max", analysis["z_top_max"])),
            }
            if top_band not in selected_top_bands:
                selected_top_bands.append(top_band)

    fig, (ax0, ax1) = plt.subplots(
        2,
        1,
        figsize=(11.0, 7.3),
        gridspec_kw={"height_ratios": [1.0, float(residual_panel_height)]},
    )
    fig.subplots_adjust(hspace=0.18, right=0.78)

    y_before_c, z_before_c = close_curve(analysis["y_before"], analysis["z_before"])
    y_after_c, z_after_c = close_curve(analysis["y_after"], analysis["z_after"])
    before_offsets = _display_offsets(y_before_c, z_before_c, center_by_midrange) if align_display else (0.0, 0.0)
    after_offsets = _display_offsets(y_after_c, z_after_c, center_by_midrange) if align_display else (0.0, 0.0)
    y_before_c, z_before_c = _apply_display_offsets(y_before_c, z_before_c, before_offsets)
    y_after_c, z_after_c = _apply_display_offsets(y_after_c, z_after_c, after_offsets)

    ax0.plot(y_before_c, z_before_c, lw=2.5, color=col_before, label="Iso")
    ax0.plot(y_after_c, z_after_c, lw=2.5, color=col_after, label="Hypo")

    for label, entry in geometry_entries:
        result = entry["result"]
        y_infl, z_infl = close_curve(result["yInfl"], result["zInfl"])
        infl_offsets = _display_offsets(y_infl, z_infl, center_by_midrange) if align_display else (0.0, 0.0)
        y_infl, z_infl = _apply_display_offsets(y_infl, z_infl, infl_offsets)
        ax0.plot(
            y_infl,
            z_infl,
            lw=3.0,
            ls=entry["linestyle"],
            color=entry["color"],
            label=label,
        )

    ax0.axhspan(analysis["z_bot_min"] + after_offsets[1], analysis["z_bot_max"] + after_offsets[1], alpha=0.10, label="pinned")
    if show_top_band:
        for i, band in enumerate(selected_top_bands):
            label = "top band" if i == 0 else None
            ax0.axhspan(
                band["z_min"] + after_offsets[1],
                band["z_max"] + after_offsets[1],
                alpha=0.10,
                color="purple",
                label=label,
            )
    if show_side_bands:
        for i, band in enumerate(selected_side_bands):
            label = "side pull band" if i == 0 else None
            ax0.axvspan(
                band["y_min"] + after_offsets[0],
                band["y_max"] + after_offsets[0],
                alpha=0.08,
                color="#1f77b4",
                label=label,
            )
    if show_visible_band:
        ax0.axhspan(
            visible_band_min + after_offsets[1],
            visible_band_max + after_offsets[1],
            alpha=0.20,
            color="red",
            label="visible band",
        )

    ax0.set_ylabel("z (µm)")
    ax0.set_aspect("equal", adjustable="box")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_xlim(list(xlim))
    ax0.set_ylim(list(ylim))
    ax0.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)

    key = "normal_residual" if use_normal_residual else "distance_residual"
    ylabel = "normal residual\n(um)" if use_normal_residual else "distance residual\n(um)"

    for label, entry in residual_entries:
        profile = profile_lookup.get(label)
        if profile is None:
            raise KeyError(f"Residual label '{label}' not found in residual profiles.")

        x_vals = np.asarray(profile["y_ref"], float)
        z_vals = np.asarray(profile["z_ref"], float)
        values = np.asarray(profile[key], float)
        if align_display:
            ref_offsets = _display_offsets(x_vals, z_vals, center_by_midrange)
            x_vals, z_vals = _apply_display_offsets(x_vals, z_vals, ref_offsets)
        keep = np.isfinite(x_vals) & np.isfinite(z_vals) & np.isfinite(values) & (z_vals >= float(residual_z_min))
        if not np.any(keep):
            continue

        x_plot = x_vals[keep]
        values_plot = values[keep]
        order = np.argsort(x_plot)
        ax1.plot(
            x_plot[order],
            values_plot[order],
            lw=2.2,
            ls=entry["linestyle"],
            color=entry["color"],
            label=label,
        )

    if use_normal_residual:
        ax1.axhline(0.0, lw=1.0, color="0.5", alpha=0.7)

    ax1.set_xlabel("x coordinate (um)")
    ax1.set_ylabel(ylabel)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(list(xlim))
    ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    return fig, (ax0, ax1)


def ensure_ccw(y, z):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    if polygon_area(y, z) < 0:
        return y[::-1].copy(), z[::-1].copy()
    return y, z


def rotate_to_apex(y, z):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    idx_apex = int(np.argmax(z))
    return np.r_[y[idx_apex:], y[:idx_apex]], np.r_[z[idx_apex:], z[:idx_apex]]


def resample_uniform_arclength_open(y, z, n=500):
    y, z = close_curve(y, z)
    ds = np.hypot(np.diff(y), np.diff(z))
    s = np.r_[0.0, np.cumsum(ds)]
    length = float(s[-1])
    if length <= 0:
        raise ValueError("Curve length is zero.")
    su = np.linspace(0.0, length, int(n) + 1)
    yu = np.interp(su, s, y)
    zu = np.interp(su, s, z)
    yu, zu = drop_dup(yu, zu)
    if len(yu) != n:
        yu = yu[:n]
        zu = zu[:n]
    return yu, zu, length / float(n)


def curvature_closed(y, z, ds):
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    dy = np.roll(y, -1) - np.roll(y, 1)
    dz = np.roll(z, -1) - np.roll(z, 1)
    length = np.hypot(dy, dz)
    length[length == 0] = 1.0
    ty, tz = dy / length, dz / length
    dty = (np.roll(ty, -1) - np.roll(ty, 1)) / (2.0 * ds)
    dtz = (np.roll(tz, -1) - np.roll(tz, 1)) / (2.0 * ds)
    return np.hypot(dty, dtz)


def largest_contiguous_block(mask):
    mask = np.asarray(mask, bool)
    n_pts = len(mask)
    if not np.any(mask):
        return np.array([], dtype=int)

    doubled = np.r_[mask, mask]
    best_len = 0
    best_start = None
    cur_len = 0
    cur_start = 0

    for i, value in enumerate(doubled):
        if value and cur_len == 0:
            cur_start = i
            cur_len = 1
        elif value:
            cur_len += 1
        else:
            if cur_len > best_len and cur_start < n_pts:
                best_len = cur_len
                best_start = cur_start
            cur_len = 0

    if cur_len > best_len and cur_start < n_pts:
        best_len = cur_len
        best_start = cur_start

    if best_start is None:
        return np.array([], dtype=int)

    best_len = min(best_len, n_pts)
    return (np.arange(best_start, best_start + best_len) % n_pts).astype(int)


def second_derivative_matrix_open(n_pts, ds):
    ds2 = float(ds) * float(ds)
    d2 = np.zeros((n_pts, n_pts), float)
    for i in range(n_pts):
        d2[i, i] += -2.0 / ds2
        if i - 1 >= 0:
            d2[i, i - 1] += 1.0 / ds2
        if i + 1 < n_pts:
            d2[i, i + 1] += 1.0 / ds2
    return d2


def preprocess_and_resample_apex(y, z, n=500):
    y, z = drop_dup(*close_curve(y, z))
    y, z = ensure_ccw(y, z)
    y, z = rotate_to_apex(y, z)
    return resample_uniform_arclength_open(y, z, n=n)


def compute_u_from_arclength_correspondence(y_before, z_before, y_after, z_after, n=500, kappa_floor=1e-4, enforce_area_match=True):
    y0, z0, ds = preprocess_and_resample_apex(y_before, z_before, n=n)
    y1, z1, _ = preprocess_and_resample_apex(y_after, z_after, n=n)

    ny, nz = outward_unit_normals_closed(y0, z0)
    kappa = np.maximum(curvature_closed(y0, z0, ds), float(kappa_floor))
    k2 = kappa ** 2

    dy = y1 - y0
    dz = z1 - z0
    u = dy * ny + dz * nz

    area0 = polygon_area(y0, z0)
    area1 = polygon_area(y1, z1)
    dA = area1 - area0

    if enforce_area_match:
        denom = float(np.sum(u) * ds)
        if abs(denom) > 1e-12:
            u = u * (dA / denom)

    return {
        "y0": y0,
        "z0": z0,
        "y1": y1,
        "z1": z1,
        "u": u,
        "ny": ny,
        "nz": nz,
        "kappa": kappa,
        "k2": k2,
        "ds": ds,
        "dA": dA,
    }


def infer_sigma_on_free_arc_with_gauge(y0, z0, u_full, k2_full, ds, z_pin_max=2.0, lam_smooth=1e-3, gauge_mean_sigma=1.0):
    n_pts = len(y0)
    free_mask = z0 >= float(z_pin_max)
    idx_free = largest_contiguous_block(free_mask)
    if idx_free.size < 10:
        raise ValueError("Free arc too small. Lower Z_PIN_MAX or check coordinates.")

    idx_set = set(idx_free.tolist())
    start = idx_free[0]
    ordered = [start]
    cur = start
    for _ in range(n_pts - 1):
        nxt = (cur + 1) % n_pts
        if nxt in idx_set:
            ordered.append(nxt)
            cur = nxt
        else:
            break
    idx = np.asarray(ordered, dtype=int)
    m_pts = len(idx)

    y_arc = y0[idx]
    z_arc = z0[idx]
    u_arc = u_full[idx]
    k2_arc = k2_full[idx]
    ds_seg = np.hypot(np.diff(y_arc), np.diff(z_arc))
    s_arc = np.r_[0.0, np.cumsum(ds_seg)]
    ds_eff = float(np.mean(ds_seg)) if np.all(ds_seg > 0) else float(ds)

    du_fwd = (u_arc[1:] - u_arc[:-1]) / ds_eff
    a = np.zeros((m_pts, m_pts), float)
    one = np.ones(m_pts, float)

    for i in range(m_pts):
        if i < m_pts - 1:
            a[i, i] += -(0.5 * du_fwd[i]) / ds_eff
            a[i, i + 1] += -(0.5 * du_fwd[i]) / ds_eff
        if i > 0:
            a[i, i - 1] += +(0.5 * du_fwd[i - 1]) / ds_eff
            a[i, i] += +(0.5 * du_fwd[i - 1]) / ds_eff
        a[i, i] += k2_arc[i] * u_arc[i]

    d2 = second_derivative_matrix_open(m_pts, ds_eff)
    reg = float(lam_smooth) * (d2.T @ d2)
    ata = a.T @ a + reg
    at1 = a.T @ one
    g = np.ones(m_pts, float)
    rhs_g = float(m_pts) * float(gauge_mean_sigma)

    kkt = np.zeros((m_pts + 2, m_pts + 2), float)
    rhs = np.zeros(m_pts + 2, float)
    kkt[:m_pts, :m_pts] = ata
    kkt[:m_pts, m_pts] = -at1
    kkt[:m_pts, m_pts + 1] = g
    kkt[m_pts, :m_pts] = -at1
    kkt[m_pts, m_pts] = one @ one
    kkt[m_pts + 1, :m_pts] = g
    rhs[m_pts + 1] = rhs_g

    sol = np.linalg.solve(kkt, rhs)
    sigma_arc = sol[:m_pts]
    delta_p = float(sol[m_pts])
    lam_gauge = float(sol[m_pts + 1])

    sigma_full = np.full(n_pts, np.nan, float)
    sigma_full[idx] = sigma_arc
    res_arc = a @ sigma_arc - delta_p * one
    return {
        "sigma_full": sigma_full,
        "sigma_arc": sigma_arc,
        "delta_p": delta_p,
        "idx_free": idx,
        "s_arc": s_arc,
        "ds_eff": ds_eff,
        "u_arc": u_arc,
        "k2_arc": k2_arc,
        "res_arc": res_arc,
        "lam_gauge": lam_gauge,
    }


def run_effective_tension_analysis(
    npz_before,
    npz_after,
    key_y,
    key_z,
    shifts,
    n_resample=305,
    kappa_floor=1e-4,
    z_pin_max=2.0,
    lam_smooth=1e-4,
    gauge_mean_sigma=1.0,
    enforce_area_match=True,
    z_taper=0.3,
    align_curves=False,
    center_by_midrange=True,
):
    y_before, z_before, y_after, z_after = load_shifted_curves(
        npz_before=npz_before,
        npz_after=npz_after,
        key_y=key_y,
        key_z=key_z,
        shifts=shifts,
        align_curves=align_curves,
        center_by_midrange=center_by_midrange,
    )
    return run_effective_tension_from_curves(
        y_before,
        z_before,
        y_after,
        z_after,
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_pin_max=z_pin_max,
        lam_smooth=lam_smooth,
        gauge_mean_sigma=gauge_mean_sigma,
        enforce_area_match=enforce_area_match,
        z_taper=z_taper,
    )


def run_effective_tension_from_curves(
    y_before,
    z_before,
    y_after,
    z_after,
    n_resample=305,
    kappa_floor=1e-4,
    z_pin_max=2.0,
    lam_smooth=1e-4,
    gauge_mean_sigma=1.0,
    enforce_area_match=True,
    z_taper=0.3,
):

    corr = compute_u_from_arclength_correspondence(
        y_before,
        z_before,
        y_after,
        z_after,
        n=n_resample,
        kappa_floor=kappa_floor,
        enforce_area_match=enforce_area_match,
    )
    sigma = infer_sigma_on_free_arc_with_gauge(
        corr["y0"],
        corr["z0"],
        corr["u"],
        corr["k2"],
        corr["ds"],
        z_pin_max=z_pin_max,
        lam_smooth=lam_smooth,
        gauge_mean_sigma=gauge_mean_sigma,
    )

    u_for_pred = corr["u"].copy()
    w = (corr["z0"] - float(z_pin_max)) / max(float(z_taper), 1e-9)
    w = np.clip(w, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    u_for_pred *= w

    y_pred = corr["y0"] + u_for_pred * corr["ny"]
    z_pred = corr["z0"] + u_for_pred * corr["nz"]
    free = w > 1e-6
    rmse = float(np.sqrt(np.mean((y_pred[free] - corr["y1"][free]) ** 2 + (z_pred[free] - corr["z1"][free]) ** 2)))

    return {
        **corr,
        **sigma,
        "y_before": y_before,
        "z_before": z_before,
        "y_after_raw": y_after,
        "z_after_raw": z_after,
        "z_pin_max": float(z_pin_max),
        "lam_smooth": float(lam_smooth),
        "gauge_mean_sigma": float(gauge_mean_sigma),
        "enforce_area_match": bool(enforce_area_match),
        "z_taper": float(z_taper),
        "u_for_pred": u_for_pred,
        "y_pred": y_pred,
        "z_pred": z_pred,
        "free_mask_pred": free,
        "rmse": rmse,
    }


def _signed_profile_from_full_scalar(y, z, scalar_full, z_pin_max):
    z_bot_min = float(np.min(z)) - 1.0
    left, right = _curve_branches_from_apex(y, z, z_bot_min, z_pin_max)
    sL, _, _, _, _, idxL = left
    sR, _, _, _, _, idxR = right

    s_signed = np.r_[-sL[::-1], sR[1:]]
    values = np.r_[np.asarray(scalar_full)[idxL][::-1], np.asarray(scalar_full)[idxR][1:]]
    finite = np.isfinite(values)
    return s_signed[finite], values[finite]


def compute_material_strain_profiles(
    analysis,
    n_resample=305,
    kappa_floor=1e-4,
    z_pin_max=2.0,
    lam_smooth=1e-4,
    gauge_mean_sigma=1.0,
    enforce_area_match=True,
    z_taper=0.3,
    material_mode="delta_sigma_vs_baseline",
    material_modulus=1.0,
    material_reference_label=None,
):
    raw_profiles = []
    effective_tensions = []

    for result in analysis["results"]:
        effective_tension = run_effective_tension_from_curves(
            analysis["y_before"],
            analysis["z_before"],
            result["yInfl"],
            result["zInfl"],
            n_resample=n_resample,
            kappa_floor=kappa_floor,
            z_pin_max=z_pin_max,
            lam_smooth=lam_smooth,
            gauge_mean_sigma=gauge_mean_sigma,
            enforce_area_match=enforce_area_match,
            z_taper=z_taper,
        )
        effective_tensions.append(effective_tension)

        s_signed, sigma_signed = _signed_profile_from_full_scalar(
            effective_tension["y0"],
            effective_tension["z0"],
            effective_tension["sigma_full"],
            z_pin_max=z_pin_max,
        )
        sigma_mean = float(np.mean(effective_tension["sigma_arc"]))

        raw_profiles.append(
            {
                "label": result["cfg"]["label"],
                "s_signed": s_signed,
                "sigma_signed": sigma_signed,
                "delta_p": float(effective_tension["delta_p"]),
                "sigma_mean": sigma_mean,
                "sigma_min": float(np.min(effective_tension["sigma_arc"])),
                "sigma_max": float(np.max(effective_tension["sigma_arc"])),
                "rmse": float(effective_tension["rmse"]),
            }
        )

    if material_reference_label is None:
        reference_index = 0
    else:
        matches = [i for i, profile in enumerate(raw_profiles) if profile["label"] == material_reference_label]
        if not matches:
            raise ValueError(f"material_reference_label '{material_reference_label}' not found in results.")
        reference_index = matches[0]

    reference_profile = raw_profiles[reference_index]
    s_ref = np.asarray(reference_profile["s_signed"], float)
    sigma_ref = np.asarray(reference_profile["sigma_signed"], float)
    sigma_ref_mean = float(reference_profile["sigma_mean"])

    profiles = []
    for raw_profile in raw_profiles:
        s_signed = np.asarray(raw_profile["s_signed"], float)
        sigma_signed = np.asarray(raw_profile["sigma_signed"], float)
        sigma_ref_interp = np.interp(s_signed, s_ref, sigma_ref)

        if material_mode == "relative_sigma":
            material_strain = sigma_signed / raw_profile["sigma_mean"] - 1.0
        elif material_mode == "sigma_over_E":
            material_strain = sigma_signed / float(material_modulus)
        elif material_mode == "delta_sigma_vs_baseline":
            material_strain = (sigma_signed - sigma_ref_interp) / max(abs(sigma_ref_mean), 1e-12)
        else:
            raise ValueError(
                "material_mode must be 'relative_sigma', 'sigma_over_E', or 'delta_sigma_vs_baseline'."
            )

        profiles.append(
            {
                **raw_profile,
                "material_mode": material_mode,
                "reference_label": reference_profile["label"],
                "material_strain": material_strain,
            }
        )

    analysis["mode_effective_tensions"] = effective_tensions
    analysis["material_strain_profiles"] = profiles
    return profiles


def plot_material_strain_profiles(
    analysis,
    crown_colors,
    crown_styles,
    material_profiles=None,
    material_window=None,
):
    if material_profiles is None:
        material_profiles = analysis.get("material_strain_profiles")
    if material_profiles is None:
        raise ValueError("material_profiles not found. Run compute_material_strain_profiles first.")

    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    material_mode = material_profiles[0].get("material_mode", "relative_sigma")
    reference_label = material_profiles[0].get("reference_label")

    for i, profile in enumerate(material_profiles):
        s_signed = np.asarray(profile["s_signed"], float)
        values = np.asarray(profile["material_strain"], float)
        if material_window is not None:
            xmin, xmax = material_window
            mask = (s_signed >= float(xmin)) & (s_signed <= float(xmax))
            if not np.any(mask):
                continue
            s_plot = s_signed[mask]
            values = values[mask]
        else:
            s_plot = s_signed

        rms = float(np.sqrt(np.mean(values ** 2)))
        ax.plot(
            s_plot,
            values,
            lw=2.2,
            ls=crown_styles[i % len(crown_styles)],
            color=crown_colors[i % len(crown_colors)],
            label=f"{profile['label']} (proxy RMS={rms:.3f}, dp={profile['delta_p']:.3f})",
        )

    ax.axhline(0.0, lw=1.0, color="0.5", alpha=0.7)
    ax.set_xlabel("signed arclength from apex (um)")
    if material_mode == "delta_sigma_vs_baseline":
        ax.set_ylabel(f"material strain proxy vs {reference_label}")
    elif material_mode == "sigma_over_E":
        ax.set_ylabel("material strain proxy (sigma/E)")
    else:
        ax.set_ylabel("relative material strain proxy")
    if material_window is not None:
        ax.set_xlim([float(material_window[0]), float(material_window[1])])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    fig.subplots_adjust(right=0.68)
    return fig, ax


def _gaussian_smooth_open(values, sigma_pts):
    values = np.asarray(values, float)
    sigma_pts = float(sigma_pts)
    if sigma_pts <= 1e-9:
        return values.copy()

    radius = max(1, int(np.ceil(3.0 * sigma_pts)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma_pts) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _curve_xy_on_signed_axis(y, z, s_signed, z_bot_min, z_bot_max):
    branch_left, branch_right = _curve_branches_from_apex(y, z, z_bot_min, z_bot_max)
    return _interpolate_signed_curve(branch_left, branch_right, s_signed)


def _window_mask(s_signed, window):
    s_signed = np.asarray(s_signed, float)
    if window is None:
        return np.ones_like(s_signed, dtype=bool)
    xmin, xmax = window
    return (s_signed >= float(xmin)) & (s_signed <= float(xmax))


def _window_integral(s_signed, values, window=None):
    s_signed = np.asarray(s_signed, float)
    values = np.asarray(values, float)
    mask = _window_mask(s_signed, window)
    if np.count_nonzero(mask) < 2:
        return 0.0
    return float(np.trapz(values[mask], s_signed[mask]))


def compute_force_informed_material_strain_profiles(
    analysis,
    smooth_sigma_pts=10.0,
    redistribution_gain=4.0,
    material_window=None,
):
    profiles = []

    for result in analysis["results"]:
        s_signed = np.asarray(result["S"]["s_signed"], float)
        geometric_strain = np.asarray(result["S"]["strain_meas"], float)
        y_signed, z_signed = _curve_xy_on_signed_axis(
            result["yInfl"],
            result["zInfl"],
            s_signed,
            analysis["z_bot_min"],
            analysis["z_bot_max"],
        )

        source = np.zeros_like(s_signed, float)
        cfg = result["cfg"]
        kN_top = float(cfg.get("kN_top", 0.0))
        side_bands = _normalize_side_springs(cfg.get("side_springs", []))
        active_strength = max(abs(kN_top), max([abs(float(b["kN"])) for b in side_bands] + [0.0]))
        if kN_top != 0.0:
            z_top_min = float(cfg.get("z_top_min", analysis["z_top_min"]))
            z_top_max = float(cfg.get("z_top_max", analysis["z_top_max"]))
            top_mask = (z_signed >= z_top_min) & (z_signed <= z_top_max)
            source[top_mask] += -kN_top

        if side_bands:
            side_strength = max(abs(float(band["kN"])) for band in side_bands)
            inner_edge = min(min(abs(float(band["y_min"])), abs(float(band["y_max"]))) for band in side_bands)
            crown_mask = (np.abs(y_signed) <= inner_edge) & (z_signed >= analysis["z_bot_max"])
            crown_weight = np.zeros_like(source)
            if np.any(crown_mask):
                crown_weight[crown_mask] = 1.0 - np.abs(y_signed[crown_mask]) / max(inner_edge, 1e-9)
            source += side_strength * crown_weight

        if np.allclose(source, 0.0):
            redistribution = np.zeros_like(source)
        else:
            redistribution = _gaussian_smooth_open(source, sigma_pts=smooth_sigma_pts)
            mask_window = _window_mask(s_signed, material_window)
            if np.count_nonzero(mask_window) >= 2:
                window_span = float(s_signed[mask_window][-1] - s_signed[mask_window][0])
                if abs(window_span) > 1e-12:
                    window_mean = _window_integral(s_signed, redistribution, material_window) / window_span
                    redistribution -= window_mean
                else:
                    redistribution -= float(np.mean(redistribution[mask_window]))
            else:
                redistribution -= float(np.mean(redistribution))
            max_abs = float(np.max(np.abs(redistribution)))
            if max_abs > 1e-12:
                redistribution = redistribution / max_abs
            redistribution = float(redistribution_gain) * active_strength * redistribution

        total_material_strain = geometric_strain + redistribution
        geometric_integral = _window_integral(s_signed, geometric_strain, material_window)
        redistribution_integral = _window_integral(s_signed, redistribution, material_window)
        total_integral = _window_integral(s_signed, total_material_strain, material_window)
        profiles.append(
            {
                "label": cfg["label"],
                "s_signed": s_signed,
                "geometric_strain": geometric_strain,
                "redistribution": redistribution,
                "material_strain": total_material_strain,
                "active_strength": float(active_strength),
                "redistribution_scale": float(redistribution_gain) * active_strength,
                "geometric_integral_window": geometric_integral,
                "redistribution_integral_window": redistribution_integral,
                "total_integral_window": total_integral,
            }
        )

    analysis["force_material_strain_profiles"] = profiles
    return profiles


def plot_force_informed_material_strain_profiles(
    analysis,
    crown_colors,
    crown_styles,
    material_profiles=None,
    material_window=None,
):
    if material_profiles is None:
        material_profiles = analysis.get("force_material_strain_profiles")
    if material_profiles is None:
        raise ValueError("material_profiles not found. Run compute_force_informed_material_strain_profiles first.")

    fig, ax = plt.subplots(figsize=(11.2, 4.8))

    for i, profile in enumerate(material_profiles):
        s_signed = np.asarray(profile["s_signed"], float)
        values = np.asarray(profile["material_strain"], float)
        if material_window is not None:
            xmin, xmax = material_window
            mask = (s_signed >= float(xmin)) & (s_signed <= float(xmax))
            if not np.any(mask):
                continue
            s_plot = s_signed[mask]
            values = values[mask]
        else:
            s_plot = s_signed

        rms = float(np.sqrt(np.mean(values ** 2)))
        apex = float(values[np.argmin(np.abs(s_plot))])
        ax.plot(
            s_plot,
            values,
            lw=2.2,
            ls=crown_styles[i % len(crown_styles)],
            color=crown_colors[i % len(crown_colors)],
            label=f"{profile['label']} (RMS={rms:.3f}, apex={apex:.3f})",
        )

    ax.axhline(0.0, lw=1.0, color="0.5", alpha=0.7)
    ax.set_xlabel("signed arclength from apex (um)")
    ax.set_ylabel("force-informed total strain prototype")
    if material_window is not None:
        ax.set_xlim([float(material_window[0]), float(material_window[1])])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    fig.subplots_adjust(right=0.68)
    return fig, ax


def plot_effective_tension_report(
    effective_tension,
    xlim=(-12, 12),
    ylim=(-0.1, 12),
    col_before="#0072B2",
    col_after="#D55E00",
):
    figures = []

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(*close_curve(effective_tension["y0"], effective_tension["z0"]), lw=2.5, color=col_before, label="Iso")
    ax.plot(*close_curve(effective_tension["y1"], effective_tension["z1"]), lw=2.5, color=col_after, label="Hypo")
    ax.plot(*close_curve(effective_tension["y_pred"], effective_tension["z_pred"]), lw=2.5, ls="--", color="k", label="Inflated (theory)")
    ax.axhspan(-1e9, effective_tension["z_pin_max"], alpha=0.08, color="k", label="pinned")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(list(xlim))
    ax.set_ylim(list(ylim))
    ax.set_xlabel("y (um)")
    ax.set_ylabel("z (um)")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    figures.append((fig, ax))

    s_full = effective_tension["ds"] * np.arange(len(effective_tension["y0"]))
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.plot(s_full, effective_tension["u"], lw=2)
    ax.set_xlabel("arclength s (um)")
    ax.set_ylabel("u(s) (um)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    figures.append((fig, ax))

    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.plot(effective_tension["s_arc"], effective_tension["sigma_arc"], lw=2)
    ax.set_xlabel("arc arclength s (um)")
    ax.set_ylabel("effective sigma(s) (a.u.)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    figures.append((fig, ax))

    fig, ax = plt.subplots(figsize=(10, 10))
    valid = np.isfinite(effective_tension["sigma_full"])
    sc = ax.scatter(effective_tension["y0"][valid], effective_tension["z0"][valid], c=effective_tension["sigma_full"][valid], s=22)
    ax.plot(*close_curve(effective_tension["y0"], effective_tension["z0"]), lw=1.0, color="0.65", alpha=0.6)
    ax.axhspan(-1e9, effective_tension["z_pin_max"], alpha=0.08, color="k")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(list(xlim))
    ax.set_ylim(list(ylim))
    ax.set_xlabel("y (um)")
    ax.set_ylabel("z (um)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.08)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("effective sigma(s) (a.u.)")
    fig.tight_layout()
    figures.append((fig, ax))

    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.plot(effective_tension["s_arc"], effective_tension["res_arc"], lw=2)
    ax.set_xlabel("arc arclength s (um)")
    ax.set_ylabel("EL residual on free arc")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    figures.append((fig, ax))

    return figures


def _profile_metric_value(profile, metric):
    metric_map = {
        "normal_rms": profile["normal_rms"],
        "distance_rmse": profile["rmse"],
        "apex_normal_abs": abs(profile["apex_normal_residual"]),
        "apex_distance": profile["apex_distance_residual"],
    }
    if metric not in metric_map:
        raise ValueError(
            "metric must be one of 'normal_rms', 'distance_rmse', 'apex_normal_abs', or 'apex_distance'."
        )
    return float(metric_map[metric])


def evaluate_case_against_hypo(
    npz_before,
    npz_after,
    key_y,
    key_z,
    shifts,
    n_resample,
    kappa_floor,
    z_bot_min,
    z_bot_max,
    bottom_mode,
    k_n_bot,
    z_top_min,
    z_top_max,
    case_cfg,
    k_t_bot=None,
    side_springs=None,
    use_tangential=False,
    n_iter=2,
    metric="normal_rms",
    align_curves=False,
    center_by_midrange=True,
):
    analysis = run_analysis(
        npz_before=npz_before,
        npz_after=npz_after,
        key_y=key_y,
        key_z=key_z,
        shifts=shifts,
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        k_n_bot=k_n_bot,
        k_t_bot=k_t_bot,
        z_top_min=z_top_min,
        z_top_max=z_top_max,
        spring_sets=[case_cfg],
        side_springs=side_springs,
        use_tangential=use_tangential,
        n_iter=n_iter,
        align_curves=align_curves,
        center_by_midrange=center_by_midrange,
    )
    profile = compute_residual_profiles(analysis)[0]
    return analysis, profile, _profile_metric_value(profile, metric)


def optimize_mode_parameters(
    npz_before,
    npz_after,
    key_y,
    key_z,
    shifts,
    n_resample,
    kappa_floor,
    z_bot_min,
    z_bot_max,
    bottom_mode,
    k_n_bot,
    z_top_min,
    z_top_max,
    k_t_bot=None,
    metric="normal_rms",
    use_tangential=False,
    n_iter=2,
    top_bounds=None,
    side_bounds=None,
    top_case_label="top resistance",
    side_case_label="side pulling",
    top_kT=0.0,
    side_kT=0.0,
    maxiter=35,
    popsize=12,
    seed=0,
    align_curves=False,
    center_by_midrange=True,
):
    top_bounds = top_bounds or {
        "z_center": (0.5 * (z_top_min + z_top_max), 0.5 * (z_top_min + z_top_max)),
        "z_half_width": (0.5 * (z_top_max - z_top_min), 0.5 * (z_top_max - z_top_min)),
        "kN_top": (0.0, 0.5),
    }
    side_bounds = side_bounds or {
        "abs_y_center": (0.5 * (7.5 + 10.8), 0.5 * (7.5 + 10.8)),
        "abs_y_half_width": (0.5 * (10.8 - 7.5), 0.5 * (10.8 - 7.5)),
        "kN_side": (-0.5, 0.0),
    }

    common = dict(
        npz_before=npz_before,
        npz_after=npz_after,
        key_y=key_y,
        key_z=key_z,
        shifts=shifts,
        n_resample=n_resample,
        kappa_floor=kappa_floor,
        z_bot_min=z_bot_min,
        z_bot_max=z_bot_max,
        bottom_mode=bottom_mode,
        k_n_bot=k_n_bot,
        k_t_bot=k_t_bot,
        use_tangential=use_tangential,
        n_iter=n_iter,
        align_curves=align_curves,
        center_by_midrange=center_by_midrange,
        metric=metric,
    )

    def top_case_from_vector(x):
        z_center, z_half_width, kN_top = x
        z_half_width = max(float(z_half_width), 1e-3)
        return {
            "label": top_case_label,
            "z_top_min": float(z_center - z_half_width),
            "z_top_max": float(z_center + z_half_width),
            "kN_top": float(kN_top),
            "kT_top": float(top_kT),
            "side_springs": [],
        }

    def side_case_from_vector(x):
        abs_y_center, abs_y_half_width, kN_side = x
        abs_y_half_width = max(float(abs_y_half_width), 1e-3)
        side_springs_local = make_symmetric_side_bands(
            abs_y_min=max(abs_y_center - abs_y_half_width, 1e-3),
            abs_y_max=abs_y_center + abs_y_half_width,
            k_normal=float(kN_side),
            k_tangent=float(side_kT),
        )
        return {
            "label": side_case_label,
            "kN_top": 0.0,
            "kT_top": 0.0,
            "side_springs": side_springs_local,
        }

    def top_objective(x):
        case_cfg = top_case_from_vector(x)
        try:
            _, _, metric_value = evaluate_case_against_hypo(
                **common,
                z_top_min=case_cfg["z_top_min"],
                z_top_max=case_cfg["z_top_max"],
                case_cfg=case_cfg,
                side_springs=[],
            )
            return metric_value
        except (ValueError, np.linalg.LinAlgError):
            return 1e6

    def side_objective(x):
        case_cfg = side_case_from_vector(x)
        try:
            _, _, metric_value = evaluate_case_against_hypo(
                **common,
                z_top_min=z_top_min,
                z_top_max=z_top_max,
                case_cfg=case_cfg,
                side_springs=case_cfg["side_springs"],
            )
            return metric_value
        except (ValueError, np.linalg.LinAlgError):
            return 1e6

    top_result = differential_evolution(
        top_objective,
        bounds=[
            top_bounds["z_center"],
            top_bounds["z_half_width"],
            top_bounds["kN_top"],
        ],
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        polish=True,
    )
    side_result = differential_evolution(
        side_objective,
        bounds=[
            side_bounds["abs_y_center"],
            side_bounds["abs_y_half_width"],
            side_bounds["kN_side"],
        ],
        maxiter=maxiter,
        popsize=popsize,
        seed=seed + 1,
        polish=True,
    )

    top_case = top_case_from_vector(top_result.x)
    _, top_profile, _ = evaluate_case_against_hypo(
        **common,
        z_top_min=top_case["z_top_min"],
        z_top_max=top_case["z_top_max"],
        case_cfg=top_case,
        side_springs=[],
    )

    side_case = side_case_from_vector(side_result.x)
    _, side_profile, _ = evaluate_case_against_hypo(
        **common,
        z_top_min=z_top_min,
        z_top_max=z_top_max,
        case_cfg=side_case,
        side_springs=side_case["side_springs"],
    )

    return {
        "metric": metric,
        "top": {
            "case": top_case,
            "profile": top_profile,
            "result": top_result,
        },
        "side": {
            "case": side_case,
            "profile": side_profile,
            "result": side_result,
        },
    }
