from pathlib import Path
import inspect
import sys

import numpy as np

NOTEBOOK_DIR = Path(__file__).resolve().parent
REPO_ROOT = NOTEBOOK_DIR.parent
FIG1_DIR = REPO_ROOT / "figure_01"
for path_entry in (NOTEBOOK_DIR, FIG1_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from FIG1_2_strain_analysis_helpers import (
    _DtD_periodic,
    run_analysis,
    polygon_area,
    drop_dup,
    load_shifted_curves,
    resample_uniform_arclength_3,
    tangent_normal_curvature,
)


NPZ_BEFORE = str(REPO_ROOT / "figure_01" / "outputs" / "average_shapes" / "hypoosm" / "spline_slice_before.npz")
NPZ_AFTER = str(REPO_ROOT / "figure_01" / "outputs" / "average_shapes" / "hypoosm" / "spline_slice_after.npz")
KEY_Y = "yB"
KEY_Z = "zB"

SHIFTS = {
    "before_x": -13.1,
    "before_y": -2.0,
    "after_x": -13.4,
    "after_y": -2.3,
}

N_RESAMPLE = 500
KAPPA_FLOOR = 1e-4
N_ITER_NORMAL = 2

Z_BOT_MIN, Z_BOT_MAX = 0.0, 2.0
Z_TOP_MIN, Z_TOP_MAX = 7.0, 8.1

BOTTOM_MODE = "soft"
K_N_BOTTOM = 200.0
K_N_TOP = 0.1

SYMMETRIZE_CONTACT_MASKS = True
CONTACT_SYMMETRY_CENTER = 0.0
SYMMETRIZE_NUCLEUS_DEFAULT = False
NUCLEUS_SYMMETRY_CENTER = 0.0

K_S = 1.0
K_T_BASE = 0.2
K_T_BOTTOM = 0.8
K_T_TOP = 0.03
HOOP_LEVEL = 0.0
DRIVE_BOTTOM = 0.0
DRIVE_TOP = 0.0
MASK_WIDTH = 0.35
PREF_SMOOTH_WIDTH = 0.75

BOTTOM_NORMAL_HALF_WIDTH_DEFAULT = 8.0
BOTTOM_NORMAL_CENTER_SHIFT_DEFAULT = 0.0
BOTTOM_SHEAR_HALF_WIDTH_DEFAULT = 8.0
BOTTOM_SHEAR_CENTER_SHIFT_DEFAULT = 0.0
TOP_SHEAR_HALF_WIDTH_DEFAULT = 4.0


def perimeter(y_closed, z_closed):
    y, z = drop_dup(y_closed, z_closed)
    return float(np.sum(np.hypot(np.roll(y, -1) - y, np.roll(z, -1) - z)))


def direct_node_arc_strain(y_ref_closed, z_ref_closed, y_new_closed, z_new_closed):
    y0, z0 = drop_dup(y_ref_closed, z_ref_closed)
    y1, z1 = drop_dup(y_new_closed, z_new_closed)
    ds0 = np.hypot(np.roll(y0, -1) - y0, np.roll(z0, -1) - z0)
    ds1 = np.hypot(np.roll(y1, -1) - y1, np.roll(z1, -1) - z1)
    eps_seg = (ds1 - ds0) / ds0
    return 0.5 * (eps_seg + np.roll(eps_seg, 1)), float(np.sum(ds0)), float(np.sum(ds1))


def measured_perimeter_strain():
    y_before, z_before, y_after, z_after = load_shifted_curves(
        npz_before=NPZ_BEFORE,
        npz_after=NPZ_AFTER,
        key_y=KEY_Y,
        key_z=KEY_Z,
        shifts=SHIFTS,
    )
    yb, zb, _ = resample_uniform_arclength_3(y_before, z_before, n=N_RESAMPLE)
    ya, za, _ = resample_uniform_arclength_3(y_after, z_after, n=N_RESAMPLE)
    L_before = perimeter(yb, zb)
    L_after = perimeter(ya, za)
    return (L_after - L_before) / L_before, L_before, L_after


def shifted_resampled_after_contour():
    _, _, y_after, z_after = load_shifted_curves(
        npz_before=NPZ_BEFORE,
        npz_after=NPZ_AFTER,
        key_y=KEY_Y,
        key_z=KEY_Z,
        shifts=SHIFTS,
    )
    ya, za, _ = resample_uniform_arclength_3(y_after, z_after, n=N_RESAMPLE)
    return ya, za


def solve_normal_baseline(
    kN_bottom=K_N_BOTTOM,
    kN_top=K_N_TOP,
    bottom_mode=BOTTOM_MODE,
    bottom_normal_half_width=None,
    bottom_normal_center_shift=BOTTOM_NORMAL_CENTER_SHIFT_DEFAULT,
    symmetrize_nucleus=SYMMETRIZE_NUCLEUS_DEFAULT,
):
    kwargs = dict(
        npz_before=NPZ_BEFORE,
        npz_after=NPZ_AFTER,
        key_y=KEY_Y,
        key_z=KEY_Z,
        shifts=SHIFTS,
        n_resample=N_RESAMPLE,
        kappa_floor=KAPPA_FLOOR,
        z_bot_min=Z_BOT_MIN,
        z_bot_max=Z_BOT_MAX,
        bottom_mode=bottom_mode,
        k_n_bot=float(kN_bottom),
        z_top_min=Z_TOP_MIN,
        z_top_max=Z_TOP_MAX,
        spring_sets=[{"label": "normal-only baseline", "kN_top": float(kN_top), "kT_top": 0.0, "side_springs": []}],
        k_t_bot=0.0,
        k_t_base=0.0,
        eps_bar_mode="none",
        eps_bar_value=None,
        side_springs=[],
        use_tangential=False,
        n_iter=N_ITER_NORMAL,
        symmetrize_contact_masks=SYMMETRIZE_CONTACT_MASKS,
        contact_symmetry_center=CONTACT_SYMMETRY_CENTER,
        bottom_arclength_half_width=bottom_normal_half_width,
        bottom_arclength_center_shift=bottom_normal_center_shift,
        symmetrize_nucleus=bool(symmetrize_nucleus),
        nucleus_symmetry_center=NUCLEUS_SYMMETRY_CENTER,
    )
    allowed_keys = set(inspect.signature(run_analysis).parameters)
    analysis = run_analysis(**{key: value for key, value in kwargs.items() if key in allowed_keys})
    return analysis, analysis["results"][0]


def tangent_outward_normal_signed_curvature(y_closed, z_closed):
    y, z = drop_dup(y_closed, z_closed)
    ds = float(np.mean(np.hypot(np.roll(y, -1) - y, np.roll(z, -1) - z)))
    dy = np.roll(y, -1) - np.roll(y, 1)
    dz = np.roll(z, -1) - np.roll(z, 1)
    length = np.hypot(dy, dz)
    length[length == 0.0] = 1.0
    ty = dy / length
    tz = dz / length
    ny = -tz.copy()
    nz = ty.copy()
    area0 = polygon_area(y, z)
    eps = 1e-3 * max(np.ptp(y), np.ptp(z), 1.0)
    if abs(polygon_area(y + eps * ny, z + eps * nz)) < abs(area0):
        ny = -ny
        nz = -nz
    dty = (np.roll(ty, -1) - np.roll(ty, 1)) / (2.0 * ds)
    dtz = (np.roll(tz, -1) - np.roll(tz, 1)) / (2.0 * ds)
    return ty, tz, ny, nz, dty * ny + dtz * nz, ds


def mask_center_index(mask):
    mask = np.asarray(mask, bool)
    if not np.any(mask):
        return 0
    n = len(mask)
    idx = np.arange(n, dtype=float)
    theta = 2.0 * np.pi * idx / float(n)
    c = float(np.mean(np.cos(theta[mask])))
    s = float(np.mean(np.sin(theta[mask])))
    theta_c = np.arctan2(s, c) % (2.0 * np.pi)
    return int(np.round(theta_c / (2.0 * np.pi) * n)) % n


def contact_edge_indices(mask):
    mask = np.asarray(mask, bool)
    if not np.any(mask):
        return np.array([], dtype=int)
    starts = np.where(mask & ~np.roll(mask, 1))[0]
    ends = np.where(mask & ~np.roll(mask, -1))[0]
    return np.unique(np.r_[starts, ends]).astype(int)


def signed_arclength_from_index(y_closed, z_closed, center_idx):
    y, z = drop_dup(y_closed, z_closed)
    n = len(y)
    ds_seg = np.hypot(np.roll(y, -1) - y, np.roll(z, -1) - z)
    L = float(np.sum(ds_seg))
    s_forward = np.zeros(n, float)
    for k in range(1, n):
        prev = (center_idx + k - 1) % n
        cur = (center_idx + k) % n
        s_forward[cur] = s_forward[prev] + ds_seg[prev]
    return ((s_forward + 0.5 * L) % L) - 0.5 * L


_DERIVATIVE_MATRIX_CACHE = {}


def spectral_derivative_matrix(n, ds, order):
    key = (int(n), float(ds), int(order))
    if key in _DERIVATIVE_MATRIX_CACHE:
        return _DERIVATIVE_MATRIX_CACHE[key]
    freqs = 2.0 * np.pi * np.fft.fftfreq(n, d=ds)
    eye = np.eye(n)
    eye_hat = np.fft.fft(eye, axis=0)
    mat = np.fft.ifft(((1j * freqs) ** order)[:, None] * eye_hat, axis=0).real
    _DERIVATIVE_MATRIX_CACHE[key] = mat
    return mat


def force_balance_derivative_matrices(n, ds):
    D = spectral_derivative_matrix(n, ds, order=1)
    return D, D @ D


def spectral_antiderivative_zero_mean(derivative, ds):
    f = np.asarray(derivative, float)
    n = len(f)
    freqs = 2.0 * np.pi * np.fft.fftfreq(n, d=ds)
    f_hat = np.fft.fft(f - np.mean(f))
    v_hat = np.zeros(n, dtype=complex)
    ok = np.abs(freqs) > 1e-14
    v_hat[ok] = f_hat[ok] / (1j * freqs[ok])
    return np.fft.ifft(v_hat).real


def sigmoid(q):
    q = np.asarray(q, float)
    return 1.0 / (1.0 + np.exp(-np.clip(q, -60.0, 60.0)))


def smooth_interval_mask(s_local, half_width, mask_width):
    hw = float(max(0.0, half_width))
    w = float(mask_width)
    if w <= 1e-12:
        return (np.abs(s_local) <= hw).astype(float)
    return sigmoid((s_local + hw) / w) * sigmoid((hw - s_local) / w)


def infer_contact_half_width(s_local, mask_reference):
    mask_reference = np.asarray(mask_reference, bool)
    if not np.any(mask_reference):
        return 0.0
    return float(np.max(np.abs(np.asarray(s_local)[mask_reference])))


def build_contact_windows(
    y0c,
    z0c,
    mask_bot_ref,
    mask_top_ref,
    bottom_shear_half_width=None,
    bottom_shear_center_shift=0.0,
    top_shear_half_width=None,
    mask_width=MASK_WIDTH,
):
    y0, z0 = drop_dup(y0c, z0c)
    mask_bot_ref = np.asarray(mask_bot_ref, bool)
    mask_top_ref = np.asarray(mask_top_ref, bool)
    bot_center = mask_center_index(mask_bot_ref)
    s_bot_native = signed_arclength_from_index(y0c, z0c, bot_center)
    ds_seg = np.hypot(np.roll(y0, -1) - y0, np.roll(z0, -1) - z0)
    period = float(np.sum(ds_seg))
    s_bot = ((s_bot_native - float(bottom_shear_center_shift) + 0.5 * period) % period) - 0.5 * period
    if bottom_shear_half_width is None:
        bottom_shear_half_width = infer_contact_half_width(s_bot_native, mask_bot_ref)
    chi_bottom = smooth_interval_mask(s_bot, bottom_shear_half_width, mask_width)
    mask_bottom_core = np.abs(s_bot) <= float(bottom_shear_half_width)

    top_center = mask_center_index(mask_top_ref)
    s_top = signed_arclength_from_index(y0c, z0c, top_center)
    if top_shear_half_width is None:
        top_shear_half_width = infer_contact_half_width(s_top, mask_top_ref)
    chi_top = smooth_interval_mask(s_top, top_shear_half_width, mask_width)
    mask_top_core = np.abs(s_top) <= float(top_shear_half_width)
    return {
        "s_bot": s_bot,
        "s_top": s_top,
        "chi_bottom": chi_bottom,
        "chi_top": chi_top,
        "mask_bottom_core": mask_bottom_core,
        "mask_top_core": mask_top_core,
        "bot_center": bot_center,
        "top_center": top_center,
        "bottom_half_width": float(bottom_shear_half_width),
        "top_half_width": float(top_shear_half_width),
        "period": period,
    }


def _smooth_density_by_half(density, chi_contact, s_contact, smooth_width):
    density = np.maximum(np.asarray(density, float), 0.0)
    chi_contact = np.asarray(chi_contact, float)
    s_contact = np.asarray(s_contact, float)
    smooth_width = float(max(smooth_width, 1e-9))
    out = np.zeros_like(density)
    for side_sign, side_mask in [(-1.0, s_contact <= 0.0), (1.0, s_contact >= 0.0)]:
        mask = side_mask & (chi_contact > 1e-6)
        if not np.any(mask):
            continue
        idx = np.where(mask)[0]
        r = np.abs(s_contact[idx])
        order = np.argsort(r)
        idx_sorted = idx[order]
        r_sorted = r[order]
        d_sorted = density[idx_sorted] * chi_contact[idx_sorted]
        diff = r_sorted[:, None] - r_sorted[None, :]
        kernel = np.exp(-0.5 * (diff / smooth_width) ** 2)
        denom = np.sum(kernel, axis=1)
        denom[denom <= 1e-12] = 1.0
        out[idx_sorted] = (kernel @ d_sorted) / denom
    return out


def accumulated_preferred_slip_from_density(density, chi_contact, s_contact, amplitude, smooth_width):
    """Accumulate a physical mismatch density from center to rim.

    density is strain-like. Its partial integral has displacement units and is
    the preferred outward slip. We do not normalize it: drive_amp remains a
    transmission factor, while the free-minus-constrained normal solve sets the
    physical scale.
    """
    chi_contact = np.asarray(chi_contact, float)
    s_contact = np.asarray(s_contact, float)
    density_smooth = _smooth_density_by_half(density, chi_contact, s_contact, smooth_width)
    pref_shape = np.zeros_like(density_smooth)
    ds_unique = np.unique(np.sort(s_contact))
    ds_local = float(np.median(np.diff(ds_unique))) if len(ds_unique) > 1 else 1.0

    for side_sign, side_mask in [(-1.0, s_contact <= 0.0), (1.0, s_contact >= 0.0)]:
        mask = side_mask & (chi_contact > 1e-6)
        if not np.any(mask):
            continue
        idx = np.where(mask)[0]
        r = np.abs(s_contact[idx])
        order = np.argsort(r)
        idx_sorted = idx[order]
        r_sorted = r[order]
        d_sorted = density_smooth[idx_sorted]
        cum = np.zeros_like(r_sorted)
        if len(r_sorted) > 1:
            dr = np.diff(r_sorted)
            cum[1:] = np.cumsum(0.5 * (d_sorted[1:] + d_sorted[:-1]) * dr)
        # Avoid a discrete sign kink at the exact center; the accumulated shape
        # is already zero there, this just keeps the first grid point calm.
        cum[r_sorted < ds_local] = 0.0
        pref_shape[idx_sorted] = side_sign * cum * chi_contact[idx_sorted]

    v_pref = float(amplitude) * pref_shape
    return v_pref, np.abs(pref_shape), density_smooth


def preferred_slip_from_missing_normal(
    u_con,
    u_free,
    chi_contact,
    s_contact,
    drive_amp,
    smooth_width=PREF_SMOOTH_WIDTH,
):
    """Preferred slip from a partial integral of blocked normal inflation.

    The normal solve provides the scale:

        blocked_normal = max(u_free - u_con, 0)
        q = blocked_normal / contact_half_width

    q is gently smoothed inside each half-contact and integrated from the
    contact center to each rim. This gives an odd outward preferred slip without
    imposing a separate ramp or force mode.
    """
    du = np.maximum(np.asarray(u_free) - np.asarray(u_con), 0.0)
    chi_contact = np.asarray(chi_contact, float)
    s_contact = np.asarray(s_contact, float)
    max_chi = float(np.max(chi_contact)) if chi_contact.size else 0.0
    active = chi_contact > 0.5 * max_chi
    if np.any(active):
        contact_half_width = float(np.max(np.abs(s_contact[active])))
    else:
        contact_half_width = 1.0
    contact_half_width = max(contact_half_width, 1e-6)

    mismatch_density = du * chi_contact / contact_half_width

    v_pref, pref_shape, total_smooth = accumulated_preferred_slip_from_density(
        mismatch_density, chi_contact, s_contact, drive_amp, smooth_width
    )
    return {
        "v_pref": v_pref,
        "f_t": np.zeros_like(v_pref),
        "pref_shape": pref_shape,
        "shape_block": pref_shape,
        "shape_flow": np.zeros_like(v_pref),
        "total_density": mismatch_density,
        "total_density_smooth": total_smooth,
        "block_density": mismatch_density,
        "block_density_smooth": total_smooth,
        "flow_density": np.zeros_like(v_pref),
        "flow_density_smooth": np.zeros_like(v_pref),
        "du": du,
        "contact_half_width": contact_half_width,
    }


def normal_reference_operator_from_result(y_closed, z_closed, normal_weights):
    y_closed = np.asarray(y_closed, dtype=float)
    z_closed = np.asarray(z_closed, dtype=float)
    normal_weights = np.asarray(normal_weights, dtype=float)
    _, _, _, _, kappa, ds = tangent_normal_curvature(y_closed, z_closed)
    k2 = np.maximum(kappa[:-1] ** 2, float(KAPPA_FLOOR) ** 2)
    return _DtD_periodic(len(normal_weights), ds) + np.diag(k2 + normal_weights), float(ds)


def preferred_slip_from_reaction(
    u_con,
    u_free,
    y_ref_closed,
    z_ref_closed,
    normal_weights_free,
    bottom_mode_free,
    mask_bot_free,
    chi_contact,
    s_contact,
    drive_amp,
    smooth_width=PREF_SMOOTH_WIDTH,
    gamma=1.0,
    transfer_length=None,
):
    """Preferred slip from a reaction-equivalent missing normal displacement."""
    chi_contact = np.asarray(chi_contact, dtype=float)
    s_contact = np.asarray(s_contact, dtype=float)
    u_con = np.asarray(u_con, dtype=float)
    u_free = np.asarray(u_free, dtype=float)
    max_chi = float(np.max(chi_contact)) if chi_contact.size else 0.0
    active = chi_contact > 0.5 * max_chi
    contact_half_width = float(np.max(np.abs(s_contact[active]))) if np.any(active) else 1.0
    transfer_length = contact_half_width if transfer_length is None else float(transfer_length)
    transfer_length = max(float(transfer_length), 1e-6)

    l0_full, _ = normal_reference_operator_from_result(y_ref_closed, z_ref_closed, normal_weights_free)
    bottom_mode_free = str(bottom_mode_free).lower().strip()
    mask_bot_free = np.asarray(mask_bot_free, dtype=bool)
    if bottom_mode_free == "hard" and np.any(mask_bot_free):
        free_idx = np.where(~mask_bot_free)[0]
        l0 = l0_full[np.ix_(free_idx, free_idx)]
        f_inflation = l0 @ u_free[free_idx]
        reaction = f_inflation - l0 @ u_con[free_idx]
        driver = reaction_to_driver(
            l0,
            reaction,
            gamma=gamma,
            transfer_length=transfer_length,
            positive_only=True,
        )
        du_equiv = np.zeros_like(u_free)
        du_equiv[free_idx] = driver["du_equiv"]
        q_raw = np.zeros_like(u_free)
        q_raw[free_idx] = driver["q_raw"]
    else:
        f_inflation = l0_full @ u_free
        reaction = f_inflation - l0_full @ u_con
        driver = reaction_to_driver(
            l0_full,
            reaction,
            gamma=gamma,
            transfer_length=transfer_length,
            positive_only=True,
        )
        du_equiv = driver["du_equiv"]
        q_raw = driver["q_raw"]

    mismatch_density = q_raw * chi_contact
    v_pref, pref_shape, total_smooth = accumulated_preferred_slip_from_density(
        mismatch_density,
        chi_contact,
        s_contact,
        drive_amp,
        smooth_width,
    )
    return {
        "v_pref": v_pref,
        "f_t": np.zeros_like(v_pref),
        "pref_shape": pref_shape,
        "shape_block": pref_shape,
        "shape_flow": np.zeros_like(v_pref),
        "total_density": mismatch_density,
        "total_density_smooth": total_smooth,
        "block_density": mismatch_density,
        "block_density_smooth": total_smooth,
        "flow_density": np.zeros_like(v_pref),
        "flow_density_smooth": np.zeros_like(v_pref),
        "du": np.maximum(du_equiv, 0.0),
        "du_reaction_equiv": du_equiv,
        "reaction": reaction,
        "f_inflation": f_inflation,
        "contact_half_width": contact_half_width,
        "transfer_length": transfer_length,
        "gamma": float(gamma),
    }


def solve_tangential_force_balance(eps0, kT, v_pref, ds, Ks=K_S, f_t=None):
    eps0 = np.asarray(eps0, float)
    kT = np.asarray(kT, float)
    v_pref = np.asarray(v_pref, float)
    if f_t is None:
        f_t = np.zeros_like(eps0)
    else:
        f_t = np.asarray(f_t, float)
    n = eps0.size
    D, D2 = force_balance_derivative_matrices(n, ds)
    if np.max(np.abs(kT)) <= 1e-14:
        eps_total = np.full(n, float(np.mean(eps0)))
        v_prime = eps_total - eps0
        v = spectral_antiderivative_zero_mean(v_prime, ds)
        T = float(Ks) * eps_total
        return eps_total, v, T, D @ T
    A = float(Ks) * D2 - np.diag(kT)
    rhs = -float(Ks) * (D @ eps0) - kT * v_pref - f_t
    v = np.linalg.solve(A, rhs)
    eps_total = eps0 + D @ v
    T = float(Ks) * eps_total
    residual = D @ T - kT * (v - v_pref) + f_t
    return eps_total, v, T, residual


def bottom_patch_anchor(y_closed, z_closed, mask):
    y, z = drop_dup(y_closed, z_closed)
    mask = np.asarray(mask, bool)
    if np.any(mask):
        return float(np.mean(y[mask])), float(np.mean(z[mask]))
    idx = int(np.argmin(z))
    return float(y[idx]), float(z[idx])


def bottom_align_curve_to_before(y_before_closed, z_before_closed, y_curve_closed, z_curve_closed, mask):
    y_ref_anchor, z_ref_anchor = bottom_patch_anchor(y_before_closed, z_before_closed, mask)
    y_curve_anchor, z_curve_anchor = bottom_patch_anchor(y_curve_closed, z_curve_closed, mask)
    dy = y_ref_anchor - y_curve_anchor
    dz = z_ref_anchor - z_curve_anchor
    return np.asarray(y_curve_closed, float) + dy, np.asarray(z_curve_closed, float) + dz


def bottom_anchor_low_band(y_closed, z_closed, frac=0.12):
    y, z = drop_dup(y_closed, z_closed)
    cutoff = float(np.min(z) + float(frac) * max(np.ptp(z), 1e-9))
    mask = z <= cutoff
    if not np.any(mask):
        mask = z == np.min(z)
    return float(np.mean(y[mask])), float(np.mean(z[mask]))


def bottom_align_curve_low_band(y_before_closed, z_before_closed, y_curve_closed, z_curve_closed, frac=0.12):
    y_ref_anchor, z_ref_anchor = bottom_anchor_low_band(y_before_closed, z_before_closed, frac=frac)
    y_curve_anchor, z_curve_anchor = bottom_anchor_low_band(y_curve_closed, z_curve_closed, frac=frac)
    dy = y_ref_anchor - y_curve_anchor
    dz = z_ref_anchor - z_curve_anchor
    return np.asarray(y_curve_closed, float) + dy, np.asarray(z_curve_closed, float) + dz


def solve_hypo_winner_shear_lag(
    kN_bottom=K_N_BOTTOM,
    kN_top=K_N_TOP,
    kT_base=K_T_BASE,
    kT_bottom=K_T_BOTTOM,
    kT_top=K_T_TOP,
    Ks=K_S,
    hoop_level=HOOP_LEVEL,
    drive_bottom=DRIVE_BOTTOM,
    drive_top=DRIVE_TOP,
    mask_width=MASK_WIDTH,
    pref_smooth_width=PREF_SMOOTH_WIDTH,
    bottom_mode=BOTTOM_MODE,
    bottom_normal_half_width=BOTTOM_NORMAL_HALF_WIDTH_DEFAULT,
    bottom_shear_half_width=BOTTOM_SHEAR_HALF_WIDTH_DEFAULT,
    bottom_shear_center_shift=BOTTOM_SHEAR_CENTER_SHIFT_DEFAULT,
    top_shear_half_width=TOP_SHEAR_HALF_WIDTH_DEFAULT,
    symmetrize_nucleus=SYMMETRIZE_NUCLEUS_DEFAULT,
):
    analysis, result = solve_normal_baseline(
        kN_bottom=kN_bottom,
        kN_top=kN_top,
        bottom_mode=bottom_mode,
        bottom_normal_half_width=bottom_normal_half_width,
        symmetrize_nucleus=symmetrize_nucleus,
    )
    # Winner has one normal contact, so its free reference removes that one
    # contact only. In the real hypo geometry top and bottom are independent:
    # bottom drive should see only bottom-release displacement, and top drive
    # should see only top-release displacement.
    _, result_bottom_free = solve_normal_baseline(
        kN_bottom=0.0,
        kN_top=kN_top,
        bottom_mode="none",
        bottom_normal_half_width=bottom_normal_half_width,
        symmetrize_nucleus=symmetrize_nucleus,
    )
    _, result_top_free = solve_normal_baseline(
        kN_bottom=kN_bottom,
        kN_top=0.0,
        bottom_mode=bottom_mode,
        bottom_normal_half_width=bottom_normal_half_width,
        symmetrize_nucleus=symmetrize_nucleus,
    )

    y0c, z0c = result["y0"], result["z0"]
    y_infl, z_infl = result["yInfl"], result["zInfl"]
    y_free, z_free = result_bottom_free["yInfl"], result_bottom_free["zInfl"]
    info = result["info"]
    info_bottom_free = result_bottom_free["info"]
    info_top_free = result_top_free["info"]
    y0, z0 = drop_dup(y0c, z0c)
    mask_bot_normal = np.asarray(info["mask_bot"], bool)
    mask_top_ref = np.asarray(info["mask_top"], bool)
    contacts = build_contact_windows(
        y0c,
        z0c,
        mask_bot_normal,
        mask_top_ref,
        bottom_shear_half_width=bottom_shear_half_width,
        bottom_shear_center_shift=bottom_shear_center_shift,
        top_shear_half_width=top_shear_half_width,
        mask_width=mask_width,
    )
    ty, tz, ny, nz, kappa, ds = tangent_outward_normal_signed_curvature(y0c, z0c)
    eps_shape, L_before, L_inflated = direct_node_arc_strain(y0c, z0c, y_infl, z_infl)
    eps0 = eps_shape + float(hoop_level)
    u_con = np.asarray(info["u"], float)
    u_bottom_free = np.asarray(info_bottom_free["u"], float)
    u_top_free = np.asarray(info_top_free["u"], float)
    pref_bottom_old = preferred_slip_from_missing_normal(
        u_con,
        u_bottom_free,
        contacts["chi_bottom"],
        contacts["s_bot"],
        drive_bottom,
        smooth_width=pref_smooth_width,
    )
    pref_top_old = preferred_slip_from_missing_normal(
        u_con,
        u_top_free,
        contacts["chi_top"],
        contacts["s_top"],
        drive_top,
        smooth_width=pref_smooth_width,
    )
    pref_bottom = preferred_slip_from_reaction(
        u_con,
        u_bottom_free,
        result_bottom_free["y0"],
        result_bottom_free["z0"],
        info_bottom_free["normal_weights"],
        "none",
        info_bottom_free["mask_bot"],
        contacts["chi_bottom"],
        contacts["s_bot"],
        drive_bottom,
        smooth_width=pref_smooth_width,
        gamma=1.0,
        transfer_length=pref_bottom_old["contact_half_width"],
    )
    pref_top = preferred_slip_from_reaction(
        u_con,
        u_top_free,
        result_top_free["y0"],
        result_top_free["z0"],
        info_top_free["normal_weights"],
        bottom_mode,
        info_top_free["mask_bot"],
        contacts["chi_top"],
        contacts["s_top"],
        drive_top,
        smooth_width=pref_smooth_width,
        gamma=1.0,
        transfer_length=pref_top_old["contact_half_width"],
    )
    v_pref_bottom = pref_bottom["v_pref"]
    v_pref_top = pref_top["v_pref"]
    v_pref = v_pref_bottom + v_pref_top
    f_t_bottom = pref_bottom["f_t"]
    f_t_top = pref_top["f_t"]
    f_t = f_t_bottom + f_t_top
    kT = float(kT_base) + float(kT_bottom) * contacts["chi_bottom"] + float(kT_top) * contacts["chi_top"]
    eps_total, v, T, residual = solve_tangential_force_balance(eps0, kT, v_pref, ds, Ks, f_t=f_t)
    v_pref_old = pref_bottom_old["v_pref"] + pref_top_old["v_pref"]
    f_t_old = pref_bottom_old["f_t"] + pref_top_old["f_t"]
    eps_total_old, v_old, T_old, residual_old = solve_tangential_force_balance(eps0, kT, v_pref_old, ds, Ks, f_t=f_t_old)
    y_after, z_after = shifted_resampled_after_contour()
    y_aligned, z_aligned = bottom_align_curve_low_band(y0c, z0c, y_infl, z_infl)
    y_after_aligned, z_after_aligned = bottom_align_curve_low_band(y0c, z0c, y_after, z_after)
    eps_measured, _, _ = measured_perimeter_strain()
    du_release_bottom_raw = np.asarray(u_bottom_free, float) - u_con
    du_release_top_raw = np.asarray(u_top_free, float) - u_con
    du_equiv_total = pref_bottom["du"] + pref_top["du"]
    du_old_total = pref_bottom_old["du"] + pref_top_old["du"]
    return {
        "analysis": analysis,
        "result": result,
        "y0": y0,
        "z0": z0,
        "y_infl": drop_dup(y_infl, z_infl)[0],
        "z_infl": drop_dup(y_infl, z_infl)[1],
        "y_infl_aligned": drop_dup(y_aligned, z_aligned)[0],
        "z_infl_aligned": drop_dup(y_aligned, z_aligned)[1],
        "y_after": drop_dup(y_after_aligned, z_after_aligned)[0],
        "z_after": drop_dup(y_after_aligned, z_after_aligned)[1],
        "ty": ty,
        "tz": tz,
        "ny": ny,
        "nz": nz,
        "kappa": kappa,
        "ds": ds,
        "s": contacts["s_bot"],
        "s_top": contacts["s_top"],
        "mask_bot_normal": mask_bot_normal,
        "mask_top_ref": mask_top_ref,
        "mask_bottom_core": contacts["mask_bottom_core"],
        "mask_top_core": contacts["mask_top_core"],
        "chi_bottom": contacts["chi_bottom"],
        "chi_top": contacts["chi_top"],
        "eps_shape": eps_shape,
        "eps0": eps0,
        "eps_total": eps_total,
        "v": v,
        "v_prime": eps_total - eps0,
        "T": T,
        "kT": kT,
        "v_pref": v_pref,
        "v_pref_bottom": v_pref_bottom,
        "v_pref_top": v_pref_top,
        "v_pref_old": v_pref_old,
        "v_old": v_old,
        "T_old": T_old,
        "eps_total_old": eps_total_old,
        "residual_old": residual_old,
        "f_t": f_t,
        "f_t_bottom": f_t_bottom,
        "f_t_top": f_t_top,
        "v_pref_bottom_mag": pref_bottom["pref_shape"],
        "v_pref_top_mag": pref_top["pref_shape"],
        "block_density_bottom": pref_bottom["block_density"],
        "block_density_bottom_smooth": pref_bottom["block_density_smooth"],
        "flow_density_bottom": pref_bottom["flow_density"],
        "flow_density_bottom_smooth": pref_bottom["flow_density_smooth"],
        "total_density_bottom": pref_bottom["total_density"],
        "total_density_bottom_smooth": pref_bottom["total_density_smooth"],
        "block_density_top": pref_top["block_density"],
        "block_density_top_smooth": pref_top["block_density_smooth"],
        "flow_density_top": pref_top["flow_density"],
        "flow_density_top_smooth": pref_top["flow_density_smooth"],
        "total_density_top": pref_top["total_density"],
        "total_density_top_smooth": pref_top["total_density_smooth"],
        "du_miss": pref_bottom["du"],
        "du_miss_bottom": pref_bottom["du"],
        "du_miss_top": pref_top["du"],
        "du_miss_bottom_old": pref_bottom_old["du"],
        "du_miss_top_old": pref_top_old["du"],
        "du_release_bottom_raw": du_release_bottom_raw,
        "du_release_top_raw": du_release_top_raw,
        "du_reaction_equiv_bottom": pref_bottom["du_reaction_equiv"],
        "du_reaction_equiv_top": pref_top["du_reaction_equiv"],
        "du_reaction_equiv_total": du_equiv_total,
        "du_miss_total_old": du_old_total,
        "du_reaction_minus_old_total": du_equiv_total - du_old_total,
        "du_reaction_minus_release_bottom": pref_bottom["du_reaction_equiv"] - du_release_bottom_raw,
        "du_reaction_minus_release_top": pref_top["du_reaction_equiv"] - du_release_top_raw,
        "reaction_bottom": pref_bottom["reaction"],
        "reaction_top": pref_top["reaction"],
        "f_inflation_bottom": pref_bottom["f_inflation"],
        "f_inflation_top": pref_top["f_inflation"],
        "residual": residual,
        "force_residual_rms": float(np.sqrt(np.mean(residual**2))),
        "force_residual_max": float(np.max(np.abs(residual))),
        "eps_total_old_diff": eps_total - eps_total_old,
        "eps_total_old_rms_diff": float(np.sqrt(np.mean((eps_total - eps_total_old) ** 2))),
        "eps_total_old_max_diff": float(np.max(np.abs(eps_total - eps_total_old))),
        "du_equiv_old_rms_diff": float(np.sqrt(np.mean((du_equiv_total - du_old_total) ** 2))),
        "du_equiv_old_max_diff": float(np.max(np.abs(du_equiv_total - du_old_total))),
        "L_before": L_before,
        "L_inflated": L_inflated,
        "inflated_perimeter_strain": float((L_inflated - L_before) / L_before),
        "measured_perimeter_strain": float(eps_measured),
        "bottom_shear_half_width": contacts["bottom_half_width"],
        "top_shear_half_width": contacts["top_half_width"],
        "mask_width": float(mask_width),
        "kT_base": float(kT_base),
        "kT_bottom": float(kT_bottom),
        "kT_top": float(kT_top),
        "kN_bottom": float(kN_bottom),
        "kN_top": float(kN_top),
        "Ks": float(Ks),
        "hoop_level": float(hoop_level),
        "drive_bottom": float(drive_bottom),
        "drive_top": float(drive_top),
        "pref_smooth_width": float(pref_smooth_width),
        "bottom_contact_half_width_for_driver": float(pref_bottom["contact_half_width"]),
        "top_contact_half_width_for_driver": float(pref_top["contact_half_width"]),
    }





def reaction_to_driver(
    normal_operator,
    reaction,
    *,
    contact_mask=None,
    gamma=1.0,
    transfer_length=1.0,
    positive_only=False,
    smooth_fn=None,
    projector=None,
):
    """Convert a normal reaction density into a shear-lag driver.

    Parameters
    ----------
    normal_operator:
        Linear normal-compliance operator ``L0``.
    reaction:
        Generalized normal reaction in the same discretization as ``L0``.
    contact_mask:
        Optional contact window multiplier.
    gamma:
        Dimensionless transmission coefficient.
    transfer_length:
        Characteristic transfer length.
    positive_only:
        If true, clamp the reaction-equivalent displacement to compression-only.
        Figure 3 uses this; Figure 4 keeps the signed field.
    smooth_fn:
        Optional callable applied to the raw driver density.
    projector:
        Optional compatibility projector, e.g. subtracting the mean.
    """
    l0 = np.asarray(normal_operator, dtype=float)
    reaction = np.asarray(reaction, dtype=float)
    du_equiv = np.linalg.solve(l0, reaction)
    du_active = np.maximum(du_equiv, 0.0) if bool(positive_only) else du_equiv.copy()

    q = float(gamma) * du_active / max(float(transfer_length), 1e-12)
    if contact_mask is not None:
        q = q * np.asarray(contact_mask, dtype=float)

    q_smooth = np.asarray(smooth_fn(q), dtype=float) if smooth_fn is not None else q.copy()
    q_projected = np.asarray(projector(q_smooth), dtype=float) if projector is not None else q_smooth.copy()

    return {
        "du_equiv": du_equiv,
        "du_active": du_active,
        "q_raw": q,
        "q_smooth": q_smooth,
        "q": q_projected,
    }
