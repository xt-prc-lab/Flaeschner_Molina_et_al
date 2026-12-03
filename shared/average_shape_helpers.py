from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import splprep, splev
from scipy.ndimage import affine_transform, center_of_mass, gaussian_filter, zoom
from tifffile import imread

try:
    import imagecodecs as _imagecodecs

    for _codec_name in ("DEFLATE", "ZLIB", "LZMA"):
        if hasattr(_imagecodecs, _codec_name):
            _codec = getattr(_imagecodecs, _codec_name)
            if not hasattr(_codec, "available"):
                setattr(_codec, "available", True)
except Exception:
    _imagecodecs = None

ACQ_NUMBER_RE = re.compile(r"_(\d+)\.vsi\b", re.IGNORECASE)


def nuclei_to_dataframe(
    mask_path: str | Path,
    nucleus_path: str | Path,
    background_labels: tuple[int, ...] = (-1, 0),
) -> pd.DataFrame:
    """
    Load a 3D label mask + 3D intensity stack and return a per-label DataFrame with:
      - centroid (intensity-weighted)
      - axes (sqrt of eigenvalues of second central-moment matrix / M000)
      - R (principal directions; columns correspond to axes)
      - bbox (tight bounding box in index coordinates)
      - region_intensity (cropped intensity subvolume masked to the label)

    Assumptions:
      - background labels are excluded
      - nucleus intensities are meaningful for weighting (M000 > 0)
    """
    lab = imread(mask_path)
    nuc = imread(nucleus_path)

    if lab.shape != nuc.shape:
        raise ValueError(f"Shape mismatch: mask {lab.shape} vs nucleus {nuc.shape}")

    lab = lab.astype(np.int64, copy=False)
    nuc = nuc.astype(np.float64, copy=True)
    for bg in background_labels:
        nuc[lab == bg] = 0.0

    label_ids = np.unique(lab)
    for bg in background_labels:
        label_ids = label_ids[label_ids != bg]

    rows = []
    for k in label_ids:
        m = lab == k
        if not np.any(m):
            continue

        zz, yy, xx = np.where(m)
        I = nuc[zz, yy, xx]
        M000 = float(I.sum())
        if M000 <= 0:
            continue

        cx = float((I * xx).sum() / M000)
        cy = float((I * yy).sum() / M000)
        cz = float((I * zz).sum() / M000)

        dx = xx.astype(np.float64) - cx
        dy = yy.astype(np.float64) - cy
        dz = zz.astype(np.float64) - cz

        mu200 = float((I * dx * dx).sum())
        mu020 = float((I * dy * dy).sum())
        mu002 = float((I * dz * dz).sum())
        mu110 = float((I * dx * dy).sum())
        mu101 = float((I * dx * dz).sum())
        mu011 = float((I * dy * dz).sum())

        S = np.array(
            [
                [mu200, mu110, mu101],
                [mu110, mu020, mu011],
                [mu101, mu011, mu002],
            ],
            dtype=np.float64,
        ) / M000

        w, V = np.linalg.eigh(S)
        idx = np.argsort(w)[::-1]
        w = np.clip(w[idx], 0.0, None)
        V = V[:, idx]
        axes = np.sqrt(w)
        R = V

        z0, z1 = int(zz.min()), int(zz.max()) + 1
        y0, y1 = int(yy.min()), int(yy.max()) + 1
        x0, x1 = int(xx.min()), int(xx.max()) + 1
        bbox = (z0, z1, y0, y1, x0, x1)

        sub = nuc[z0:z1, y0:y1, x0:x1]
        subm = lab[z0:z1, y0:y1, x0:x1] == k
        region_intensity = sub * subm

        rows.append(
            {
                "label": int(k),
                "centroid": np.array([cx, cy, cz], dtype=np.float64),
                "axes": axes.astype(np.float64),
                "R": R.astype(np.float64),
                "bbox": bbox,
                "region_intensity": region_intensity,
            }
        )

    return pd.DataFrame(rows).set_index("label").sort_index()


def axis_differences(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    axes_col: str = "axes",
    label_col: str | None = None,
    how: str = "inner",
    eps: float = 1e-12,
) -> pd.DataFrame:
    """
    Match nuclei by label and compute per-axis differences between two DataFrames.

    Assumes df[axes_col] contains length-3 array-like (a,b,c).
    Returns a tidy DataFrame with columns:
      a_before,b_before,c_before, a_after,b_after,c_after,
      da,db,dc, dnorm, da_pct,db_pct,dc_pct
    """
    b = df_before.copy()
    a = df_after.copy()

    if label_col is not None:
        if label_col not in b.columns or label_col not in a.columns:
            raise KeyError(f"label_col='{label_col}' not found in both dataframes")
        b = b.set_index(label_col)
        a = a.set_index(label_col)

    b = b[[axes_col]].rename(columns={axes_col: "axes_before"})
    a = a[[axes_col]].rename(columns={axes_col: "axes_after"})
    m = b.join(a, how=how).sort_index()

    def _to_3vec(x: Any) -> np.ndarray:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.array([np.nan, np.nan, np.nan], dtype=float)
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size != 3:
            raise ValueError(f"Expected 3 elements in '{axes_col}', got {v.size}: {x}")
        return v

    before = np.vstack([_to_3vec(v) for v in m["axes_before"].to_numpy()])
    after = np.vstack([_to_3vec(v) for v in m["axes_after"].to_numpy()])

    d = after - before
    dnorm = np.linalg.norm(d, axis=1)
    denom = np.where(np.abs(before) < eps, np.nan, before)
    d_pct = d / denom * 100.0

    out = pd.DataFrame(
        {
            "a_before": before[:, 0],
            "b_before": before[:, 1],
            "c_before": before[:, 2],
            "a_after": after[:, 0],
            "b_after": after[:, 1],
            "c_after": after[:, 2],
            "da": d[:, 0],
            "db": d[:, 1],
            "dc": d[:, 2],
            "dnorm": dnorm,
            "da_pct": d_pct[:, 0],
            "db_pct": d_pct[:, 1],
            "dc_pct": d_pct[:, 2],
        },
        index=m.index,
    )
    out.index.name = df_before.index.name or "label"
    return out


def _sorted_index_values(df: pd.DataFrame) -> list[Any]:
    keys = list(df.index)
    try:
        return sorted(keys, key=lambda x: int(x))
    except Exception:
        return sorted(keys, key=str)


def _centroid_matrix(df: pd.DataFrame, dims: str = "xy") -> np.ndarray:
    axes = {"x": 0, "y": 1, "z": 2}
    use = [axes[ch] for ch in dims.lower()]
    return np.vstack([np.asarray(df.at[idx, "centroid"], dtype=float)[use] for idx in _sorted_index_values(df)])


def match_nucleus_labels(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    strategy: str = "auto",
    dims: str = "xy",
    max_distance: float | None = None,
    auto_ratio_threshold: float = 1.5,
    auto_distance_buffer: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    strategy = str(strategy).lower()
    before_ids = _sorted_index_values(df_before)
    after_ids = _sorted_index_values(df_after)

    if not before_ids or not after_ids:
        raise ValueError("No nuclei available to match.")

    before_pts = np.vstack([np.asarray(df_before.at[idx, "centroid"], dtype=float) for idx in before_ids])
    after_pts = np.vstack([np.asarray(df_after.at[idx, "centroid"], dtype=float) for idx in after_ids])

    axes = {"x": 0, "y": 1, "z": 2}
    use = [axes[ch] for ch in dims.lower()]
    before_use = before_pts[:, use]
    after_use = after_pts[:, use]

    dist = np.linalg.norm(before_use[:, None, :] - after_use[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(dist)
    optimal_pairs = [
        {
            "before_label": before_ids[int(i)],
            "after_label": after_ids[int(j)],
            "distance": float(dist[int(i), int(j)]),
        }
        for i, j in zip(row_ind, col_ind)
    ]
    optimal_pairs = sorted(optimal_pairs, key=lambda rec: before_ids.index(rec["before_label"]))

    label_pairs = []
    common_ids = [idx for idx in before_ids if idx in set(after_ids)]
    after_pos = {idx: pos for pos, idx in enumerate(after_ids)}
    before_pos = {idx: pos for pos, idx in enumerate(before_ids)}
    for idx in common_ids:
        d = float(dist[before_pos[idx], after_pos[idx]])
        label_pairs.append({"before_label": idx, "after_label": idx, "distance": d})

    if strategy == "label":
        chosen_strategy = "label"
        chosen_pairs = label_pairs
    elif strategy == "centroid":
        chosen_strategy = "centroid"
        chosen_pairs = optimal_pairs
    elif strategy == "auto":
        use_label = False
        if len(label_pairs) == min(len(before_ids), len(after_ids)) and label_pairs:
            label_d = np.array([rec["distance"] for rec in label_pairs], dtype=float)
            optimal_d = np.array([rec["distance"] for rec in optimal_pairs], dtype=float)
            if np.median(label_d) <= (auto_ratio_threshold * np.median(optimal_d) + auto_distance_buffer):
                use_label = True
        chosen_strategy = "label" if use_label else "centroid"
        chosen_pairs = label_pairs if use_label else optimal_pairs
    else:
        raise ValueError("strategy must be 'auto', 'label', or 'centroid'")

    if max_distance is not None:
        chosen_pairs = [rec for rec in chosen_pairs if rec["distance"] <= float(max_distance)]

    pairing = pd.DataFrame(chosen_pairs)
    if pairing.empty:
        raise ValueError("No matched nucleus pairs remain after applying the matching settings.")

    pairing["pair_label"] = pairing["before_label"]
    pairing = pairing[["pair_label", "before_label", "after_label", "distance"]]
    pairing = pairing.sort_values("pair_label").reset_index(drop=True)

    info = {
        "strategy_requested": strategy,
        "strategy_used": chosen_strategy,
        "dims": dims,
        "n_before": int(len(before_ids)),
        "n_after": int(len(after_ids)),
        "n_pairs": int(len(pairing)),
        "max_distance": None if max_distance is None else float(max_distance),
    }
    if label_pairs:
        info["median_label_distance"] = float(np.median([rec["distance"] for rec in label_pairs]))
    if optimal_pairs:
        info["median_optimal_distance"] = float(np.median([rec["distance"] for rec in optimal_pairs]))
    return pairing, info


def reindex_matched_dataframes(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    pairing: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    before_rows = []
    after_rows = []
    pair_labels = []

    for _, row in pairing.iterrows():
        pair_label = row["pair_label"]
        before_label = row["before_label"]
        after_label = row["after_label"]

        b = df_before.loc[[before_label]].copy()
        a = df_after.loc[[after_label]].copy()
        b["source_label"] = before_label
        a["source_label"] = after_label
        b.index = [pair_label]
        a.index = [pair_label]
        before_rows.append(b)
        after_rows.append(a)
        pair_labels.append(pair_label)

    out_before = pd.concat(before_rows, axis=0)
    out_after = pd.concat(after_rows, axis=0)
    out_before.index.name = "pair_label"
    out_after.index.name = "pair_label"
    return out_before.sort_index(), out_after.sort_index()


def _valid(v: Any) -> bool:
    return (v is not None) and hasattr(v, "size") and (v.size > 0)


def target_shape(vols: list[np.ndarray]) -> tuple[int, int, int]:
    z = max(v.shape[0] for v in vols)
    y = max(v.shape[1] for v in vols)
    x = max(v.shape[2] for v in vols)
    return (z, y, x)


def pad_to_shape(v: np.ndarray, shape: tuple[int, int, int], cval: float = 0.0) -> np.ndarray:
    pads = []
    for d in range(3):
        need = shape[d] - v.shape[d]
        if need < 0:
            raise ValueError("Found volume larger than target shape; unify shapes first or adjust code to crop.")
        a = need // 2
        b = need - a
        pads.append((a, b))
    return np.pad(v, pads, mode="constant", constant_values=cval)


def robust_clims(*arrays: np.ndarray) -> tuple[float, float]:
    vals = np.concatenate([a.ravel() for a in arrays])
    vals = vals[vals > 0]
    if vals.size:
        p0, p99 = np.percentile(vals, [0.5, 99.5])
    else:
        p0, p99 = 0.0, 1.0
    return float(p0), float(p99)


def grid_positions(n: int, ncols: int) -> list[tuple[int, int]]:
    return [(i // ncols, i % ncols) for i in range(n)]


def shift_z_to_plane(vol: np.ndarray, z0: int, z_target: int) -> np.ndarray:
    dz = int(z_target - z0)
    if dz == 0:
        return vol

    if dz > 0:
        pad = ((dz, 0), (0, 0), (0, 0))
        vol_p = np.pad(vol, pad_width=pad, mode="constant", constant_values=0)
        return vol_p[: vol.shape[0], :, :]

    dz = -dz
    pad = ((0, dz), (0, 0), (0, 0))
    vol_p = np.pad(vol, pad_width=pad, mode="constant", constant_values=0)
    return vol_p[-vol.shape[0] :, :, :]


def pad_to_same_shape(A: np.ndarray, B: np.ndarray, fill: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Pad A and B with 'fill' so they have identical shape.
    Anchors both at index (0,0,0), pads only on the positive side in each dimension.
    """
    zA, yA, xA = A.shape
    zB, yB, xB = B.shape

    Z = max(zA, zB)
    Y = max(yA, yB)
    X = max(xA, xB)

    A_pad = np.full((Z, Y, X), fill, dtype=A.dtype)
    B_pad = np.full((Z, Y, X), fill, dtype=B.dtype)

    A_pad[:zA, :yA, :xA] = A
    B_pad[:zB, :yB, :xB] = B
    return A_pad, B_pad


def upsample_linear(I: np.ndarray, s: int) -> np.ndarray:
    try:
        return zoom(I, zoom=s, order=1, mode="nearest", grid_mode=True)
    except TypeError:
        return zoom(I, zoom=s, order=1, mode="nearest")


def intensity_contour(I2: np.ndarray, level: float) -> np.ndarray | None:
    try:
        from skimage import measure

        ctrs = measure.find_contours(I2, level=level)
    except Exception:
        tmp = plt.figure()
        cs = plt.contour(I2, levels=[level])
        ctrs = [p.vertices[:, ::-1] for p in cs.collections[0].get_paths()]
        plt.close(tmp)
    if not ctrs:
        return None
    H, W = I2.shape

    def touches(v: np.ndarray) -> bool:
        r, c = v[:, 0], v[:, 1]
        return (r <= 1).any() or (r >= H - 2).any() or (c <= 1).any() or (c >= W - 2).any()

    cand = [v for v in ctrs if not touches(v)] or ctrs
    return max(cand, key=lambda v: v.shape[0])


def spline_and_curv(
    hp: np.ndarray,
    vp: np.ndarray,
    smooth: float = 0.002,
    n_samp: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    closed = np.hypot(hp[0] - hp[-1], vp[0] - vp[-1]) < 1e-3
    if closed and (np.hypot(hp[0] - hp[-1], vp[0] - vp[-1]) > 1e-9):
        hp = np.r_[hp, hp[0]]
        vp = np.r_[vp, vp[0]]
    tck, u = splprep([hp, vp], s=smooth * len(hp), per=closed, k=3)
    uu = np.linspace(u.min(), u.max(), int(n_samp), endpoint=False)
    x, y = splev(uu, tck, der=0)
    x1, y1 = splev(uu, tck, der=1)
    x2, y2 = splev(uu, tck, der=2)
    kappa = np.abs(x1 * y2 - y1 * x2) / ((x1 * x1 + y1 * y1) ** 1.5 + 1e-12)
    return np.asarray(x), np.asarray(y), np.asarray(kappa), bool(closed)


def infer_output_dir(
    paths: list[str | Path],
    output_dir: str | Path | None = None,
    output_subdir: str = "average_shape_outputs",
) -> Path:
    if output_dir is not None:
        out = Path(output_dir)
    else:
        parents = [str(Path(p).expanduser().resolve().parent) for p in paths]
        common_parent = Path(os.path.commonpath(parents))
        out = common_parent / output_subdir
    out.mkdir(parents=True, exist_ok=True)
    return out


def align_dataframe_volumes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if df.empty:
        raise ValueError("No nuclei left after filtering.")

    abar, bbar, cbar = np.vstack(df["axes"].to_numpy()).mean(0)
    # Fig4 drug-treated nuclei can be taller after principal-axis alignment.
    # Keep a wider canonical canvas than the Fig1 default so transformed
    # volumes do not clip against the output boundary.
    alignment_extent_sigma = 8.0
    nx = int(np.ceil(alignment_extent_sigma * abar))
    ny = int(np.ceil(alignment_extent_sigma * bbar))
    nz = int(np.ceil(alignment_extent_sigma * cbar))
    shape_ref = (nz, ny, nx)
    center_ref = np.array(shape_ref, float) / 2.0

    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float)

    aligned = []
    for _, row in df.iterrows():
        cut = row["region_intensity"]
        if cut is None or cut.size == 0:
            aligned.append(None)
            continue

        a, b, c = row["axes"].astype(float)
        Rxyz = row["R"].astype(float)
        cxyz = row["centroid"].astype(float)
        z0, z1, y0, y1, x0, x1 = row["bbox"]
        clocal_zyx = cxyz[[2, 1, 0]] - np.array([z0, y0, x0], float)

        S_inv = np.diag([a / abar, b / bbar, c / cbar])
        A_xyz = Rxyz @ S_inv
        A_zyx = P @ A_xyz @ np.linalg.inv(P)
        b_zyx = clocal_zyx

        M = A_zyx
        off = b_zyx + M @ (-center_ref)

        canon = affine_transform(
            input=cut,
            matrix=M,
            offset=off,
            output_shape=shape_ref,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=True,
        )
        aligned.append(canon)

    df_aligned = pd.DataFrame(index=df.index)
    df_aligned["region_aligned"] = aligned
    info = {
        "mean_axes": [float(abar), float(bbar), float(cbar)],
        "reference_shape": list(shape_ref),
        "alignment_extent_sigma": float(alignment_extent_sigma),
    }
    return df_aligned, info


def collect_volume_stacks(df: pd.DataFrame, df_aligned: pd.DataFrame) -> dict[str, Any]:
    keys = []
    for k, val_al in df_aligned["region_aligned"].items():
        if not _valid(val_al):
            continue
        if k in df.index and _valid(df.at[k, "region_intensity"]):
            keys.append(k)

    try:
        keys = sorted(keys, key=lambda x: int(x))
    except Exception:
        keys = sorted(keys, key=str)

    vols_raw = [np.asarray(df.at[k, "region_intensity"], dtype=float) for k in keys]
    vols_aligned = [np.asarray(df_aligned.at[k, "region_aligned"], dtype=float) for k in keys]
    t_raw = target_shape(vols_raw)
    t_al = target_shape(vols_aligned)
    vols_raw_pad = [pad_to_shape(v, t_raw, 0.0) for v in vols_raw]
    vols_aligned_pad = [pad_to_shape(v, t_al, 0.0) for v in vols_aligned]

    raw_stack = np.stack(vols_raw_pad, axis=0)
    aligned_stack = np.stack(vols_aligned_pad, axis=0)
    p0, p99 = robust_clims(raw_stack, aligned_stack)

    source_labels = [df.at[k, "source_label"] if "source_label" in df.columns else k for k in keys]
    display_labels = [
        str(k) if source == k else f"{k}<-{source}"
        for k, source in zip(keys, source_labels)
    ]

    return {
        "labels": np.asarray(keys, dtype=object),
        "source_labels": np.asarray(source_labels, dtype=object),
        "display_labels": np.asarray(display_labels, dtype=object),
        "raw_stack": raw_stack.astype(np.float32),
        "aligned_stack": aligned_stack.astype(np.float32),
        "raw_target_shape": list(t_raw),
        "aligned_target_shape": list(t_al),
        "contrast_limits": [float(p0), float(p99)],
    }


def compute_average_volume(
    df_aligned: pd.DataFrame,
    random_half_turn: bool = True,
    flip_seed: int | None = 0,
    positive_only: bool = True,
) -> np.ndarray:
    vols = [
        np.asarray(v, dtype=float)
        for v in df_aligned["region_aligned"].to_list()
        if v is not None and np.size(v) > 0
    ]
    if not vols:
        raise ValueError("No aligned volumes available for averaging.")

    rng = np.random.default_rng(flip_seed)
    if random_half_turn:
        vols = [(v if rng.random() >= 0.5 else v[:, ::-1, ::-1]) for v in vols]

    sums = [(v[v > 0].sum() if positive_only else v.sum()) for v in vols]
    eps = 1e-12
    max_sum = max(sums) if sums else 1.0
    vols_scaled = [v * (max_sum / max(s, eps)) for v, s in zip(vols, sums)]
    stack = np.stack(vols_scaled, axis=0)
    return stack.mean(axis=0).astype(np.float32)


def align_average_pair(reference: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    com_reference = np.array(center_of_mass(reference))
    com_moving = np.array(center_of_mass(moving))
    shift_vox = com_reference - com_moving

    moving_centered = affine_transform(
        input=moving,
        matrix=np.eye(3),
        offset=-shift_vox,
        output_shape=moving.shape,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )
    info = {
        "reference_com": com_reference.tolist(),
        "moving_com": com_moving.tolist(),
        "shift_vox": shift_vox.tolist(),
    }
    return reference.copy().astype(np.float32), moving_centered.astype(np.float32), info


def compute_default_indices(volm: np.ndarray) -> dict[str, int]:
    mask = volm > 0
    if np.any(mask):
        iz_f, iy_f, ix_f = np.argwhere(mask).mean(axis=0)
    else:
        Z, Y, X = volm.shape
        iz_f, iy_f, ix_f = (Z - 1) / 2.0, (Y - 1) / 2.0, (X - 1) / 2.0
    Z, Y, X = volm.shape
    iz, iy, ix = [
        int(np.clip(np.round(v), 0, s - 1))
        for v, s in zip((iz_f, iy_f, ix_f), (Z, Y, X))
    ]
    return {"ix": ix, "iy": iy, "iz": iz}


def extract_spline_slice(
    vol: np.ndarray,
    scale_zyx: tuple[float, float, float],
    panel: str = "XZ",
    slice_index: int | None = None,
    threshold: float | None = None,
    auto_pct: float = 98.0,
    scale: int = 8,
    smooth: float = 0.01,
    n_samp: int = 200,
    contour_sigma: float = 0.0,
    contour_pad: int = 2,
) -> dict[str, Any]:
    dz, dy, dx = map(float, scale_zyx)
    volm = vol.max(axis=-1) if vol.ndim == 4 else vol
    Z, Y, X = volm.shape
    indices = compute_default_indices(volm)
    ix, iy, iz = indices["ix"], indices["iy"], indices["iz"]

    panel = str(panel).upper()
    if panel == "XZ":
        if slice_index is not None:
            iy = int(slice_index)
        img = volm[:, iy, :]
        img_for_plot = img
        h_len, v_len = X * dx, Z * dz
        h_label, v_label = "X (um)", "Z (um)"
    elif panel == "YZ":
        if slice_index is not None:
            ix = int(slice_index)
        img = volm[:, :, ix]
        img_for_plot = img.T
        h_len, v_len = Z * dz, Y * dy
        h_label, v_label = "Z (um)", "Y (um)"
    elif panel == "XY":
        if slice_index is not None:
            iz = int(slice_index)
        img = volm[iz, :, :]
        img_for_plot = img
        h_len, v_len = X * dx, Y * dy
        h_label, v_label = "X (um)", "Y (um)"
    else:
        raise ValueError("panel must be 'XZ', 'YZ', or 'XY'")

    img_up = upsample_linear(img_for_plot, int(scale))
    contour_sigma = float(contour_sigma)
    contour_pad = max(0, int(contour_pad))
    if contour_sigma > 0:
        img_for_contour = gaussian_filter(img_up, sigma=contour_sigma)
    else:
        img_for_contour = img_up
    if threshold is None:
        vals = img_for_contour[img_for_contour > 0]
        threshold = float(np.percentile(vals, auto_pct)) if vals.size else float(img_for_contour.mean())

    H, W = img_for_contour.shape
    contour_img = (
        np.pad(img_for_contour, pad_width=contour_pad, mode="constant", constant_values=0.0)
        if contour_pad > 0
        else img_for_contour
    )
    ctr = intensity_contour(contour_img, level=float(threshold))
    if ctr is None:
        raise RuntimeError("No contour found at this threshold.")
    if contour_pad > 0:
        ctr = ctr - float(contour_pad)

    v_idx, h_idx = ctr[:, 0], ctr[:, 1]
    h_ct = np.zeros_like(h_idx) if W <= 1 else (h_idx / (W - 1)) * h_len
    v_ct = np.zeros_like(v_idx) if H <= 1 else (v_idx / (H - 1)) * v_len
    h_curve, v_curve, kappa, closed = spline_and_curv(
        h_ct,
        v_ct,
        smooth=float(smooth),
        n_samp=int(n_samp),
    )
    uu = np.linspace(0, 1, int(n_samp), endpoint=False)

    return {
        "panel": panel,
        "img": img,
        "img_for_plot": img_for_plot,
        "img_up": img_up,
        "img_for_contour": img_for_contour,
        "threshold": float(threshold),
        "auto_pct": float(auto_pct),
        "scale": int(scale),
        "smooth": float(smooth),
        "n_samp": int(n_samp),
        "contour_sigma": contour_sigma,
        "contour_pad": contour_pad,
        "uu": uu.astype(np.float32),
        "h_curve": h_curve.astype(np.float32),
        "v_curve": v_curve.astype(np.float32),
        "kappa": kappa.astype(np.float32),
        "ix": int(ix),
        "iy": int(iy),
        "iz": int(iz),
        "h_label": h_label,
        "v_label": v_label,
        "h_len": float(h_len),
        "v_len": float(v_len),
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "closed": bool(closed),
    }


def extract_acquisition_number(path: str | Path) -> int | None:
    match = ACQ_NUMBER_RE.search(Path(path).name)
    return int(match.group(1)) if match else None


def discover_input_files(folder: str | Path) -> dict[str, Any]:
    root = Path(folder)
    files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".tif"]

    records = []
    for path in files:
        number = extract_acquisition_number(path)
        records.append(
            {
                "path": path,
                "name": path.name,
                "number": number,
                "size": path.stat().st_size,
            }
        )

    masks = [
        rec
        for rec in records
        if rec["number"] is not None and rec["name"].startswith("LblImg")
    ]
    stacks = [
        rec
        for rec in records
        if rec["number"] is not None
        and "LblImg" not in rec["name"]
        and not rec["name"].startswith("MAX_")
    ]

    if len(masks) < 2:
        raise ValueError(
            f"Expected at least 2 mask TIFFs starting with 'LblImg' in {root}, found {len(masks)}."
        )
    if len(stacks) < 2:
        raise ValueError(
            f"Expected at least 2 stack TIFFs (non-MAX, non-LblImg) in {root}, found {len(stacks)}."
        )

    def _best_stack(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return sorted(
            candidates,
            key=lambda rec: (
                not rec["name"].startswith("_Z"),
                -rec["size"],
                rec["name"],
            ),
        )[0]

    masks_sorted = sorted(masks, key=lambda rec: (rec["number"], rec["name"]))
    before_mask = masks_sorted[0]
    after_mask = masks_sorted[-1]

    exact_before = [rec for rec in stacks if rec["number"] == before_mask["number"]]
    exact_after = [rec for rec in stacks if rec["number"] == after_mask["number"]]
    stack_numbers_sorted = sorted(stacks, key=lambda rec: (rec["number"], rec["name"]))

    if exact_before:
        before_stack = _best_stack(exact_before)
        before_method = "exact_number"
    else:
        before_stack = stack_numbers_sorted[0]
        before_method = "sorted_order_fallback"

    if exact_after:
        after_stack = _best_stack(exact_after)
        after_method = "exact_number"
    else:
        remaining = [rec for rec in stack_numbers_sorted if rec["path"] != before_stack["path"]]
        after_stack = remaining[-1] if remaining else stack_numbers_sorted[-1]
        after_method = "sorted_order_fallback"

    return {
        "folder": str(root),
        "before_mask_path": before_mask["path"],
        "before_nucleus_path": before_stack["path"],
        "after_mask_path": after_mask["path"],
        "after_nucleus_path": after_stack["path"],
        "before_mask_number": before_mask["number"],
        "after_mask_number": after_mask["number"],
        "before_stack_number": before_stack["number"],
        "after_stack_number": after_stack["number"],
        "before_stack_match": before_method,
        "after_stack_match": after_method,
        "all_mask_files": [str(rec["path"]) for rec in masks_sorted],
        "all_stack_files": [str(rec["path"]) for rec in stack_numbers_sorted],
    }


def plot_stack_grid(
    stack: np.ndarray,
    labels: np.ndarray,
    title: str,
    projection_axis: int = 0,
    cmap: str = "inferno",
) -> plt.Figure:
    n = int(stack.shape[0])
    ncols = int(math.ceil(math.sqrt(n)))
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.0 * nrows), squeeze=False)
    positive = stack[stack > 0]
    if positive.size:
        vmin, vmax = np.percentile(positive, [1, 99])
    else:
        vmin, vmax = 0.0, 1.0

    for ax in axes.ravel():
        ax.axis("off")

    for i, (vol, label) in enumerate(zip(stack, labels)):
        ax = axes.ravel()[i]
        mip = vol.max(axis=projection_axis)
        ax.imshow(mip, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"label {label}", fontsize=9)
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_average_orthoviews(
    before_vol: np.ndarray,
    after_vol: np.ndarray,
    scale_zyx: tuple[float, float, float],
) -> plt.Figure:
    dz, dy, dx = map(float, scale_zyx)
    before_pad, after_pad = pad_to_same_shape(before_vol, after_vol, fill=0)
    volumes = [("before", before_pad), ("after", after_pad)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    positive = np.concatenate([before_pad[before_pad > 0], after_pad[after_pad > 0]])
    if positive.size:
        vmin, vmax = np.percentile(positive, [1, 99])
    else:
        vmin, vmax = 0.0, 1.0

    for row, (name, vol) in enumerate(volumes):
        indices = compute_default_indices(vol)
        iz, iy, ix = indices["iz"], indices["iy"], indices["ix"]
        planes = [
            (vol[iz, :, :], f"{name} XY @ z={iz}", [0, vol.shape[2] * dx, 0, vol.shape[1] * dy], "X (um)", "Y (um)"),
            (vol[:, :, ix].T, f"{name} YZ @ x={ix}", [0, vol.shape[0] * dz, 0, vol.shape[1] * dy], "Z (um)", "Y (um)"),
            (vol[:, iy, :], f"{name} XZ @ y={iy}", [0, vol.shape[2] * dx, 0, vol.shape[0] * dz], "X (um)", "Z (um)"),
        ]
        for col, (img, title, extent, xlabel, ylabel) in enumerate(planes):
            ax = axes[row, col]
            ax.imshow(img, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

    fig.tight_layout()
    return fig


def plot_spline_overlay(result: dict[str, Any], title: str) -> plt.Figure:
    positive = result["img"][result["img"] > 0]
    if positive.size:
        vmin, vmax = np.percentile(positive, [1, 99])
    else:
        vmin, vmax = None, None

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    ax.imshow(
        result["img_up"],
        origin="lower",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        extent=(0, result["h_len"], 0, result["v_len"]),
        aspect="equal",
    )
    h_curve = result["h_curve"]
    v_curve = result["v_curve"]
    if result.get("closed", False) and len(h_curve) > 1:
        h_curve = np.r_[h_curve, h_curve[0]]
        v_curve = np.r_[v_curve, v_curve[0]]
    ax.plot(h_curve, v_curve, color="white", lw=1.4)
    pad_x = max(0.02 * float(result["h_len"]), 0.25)
    pad_y = max(0.04 * float(result["v_len"]), 0.25)
    ax.set_xlim(-pad_x, float(result["h_len"]) + pad_x)
    ax.set_ylim(-pad_y, float(result["v_len"]) + pad_y)
    ax.set_xlabel(result["h_label"])
    ax.set_ylabel(result["v_label"])
    ax.set_title(f"{title} | panel={result['panel']} thr={result['threshold']:.3f}")
    fig.tight_layout()
    return fig


def save_spline_npz(path: str | Path, result: dict[str, Any]) -> Path:
    out = Path(path)
    np.savez_compressed(
        out,
        yB=result["h_curve"],
        zB=result["v_curve"],
        uu=result["uu"],
        thr=np.float32(result["threshold"]),
        panel=np.asarray(result["panel"]),
        dx=np.float32(result["dx"]),
        dy=np.float32(result["dy"]),
        dz=np.float32(result["dz"]),
        ix=np.int32(result["ix"]),
        iy=np.int32(result["iy"]),
        iz=np.int32(result["iz"]),
        h_label=np.asarray(result["h_label"]),
        v_label=np.asarray(result["v_label"]),
        h_len=np.float32(result["h_len"]),
        v_len=np.float32(result["v_len"]),
        scale=np.int32(result["scale"]),
        n_samp=np.int32(result["n_samp"]),
        smooth=np.float32(result["smooth"]),
        contour_sigma=np.float32(result.get("contour_sigma", 0.0)),
        contour_pad=np.int32(result.get("contour_pad", 0)),
        closed=np.asarray(result["closed"]),
    )
    return out


def run_average_shape_pipeline(
    *,
    before_mask_path: str | Path,
    before_nucleus_path: str | Path,
    after_mask_path: str | Path,
    after_nucleus_path: str | Path,
    scale_zyx: tuple[float, float, float],
    background_labels: tuple[int, ...] = (-1, 0),
    drop_labels: list[int] | tuple[int, ...] | dict[str, list[int] | tuple[int, ...]] = (),
    output_dir: str | Path | None = None,
    output_subdir: str = "average_shape_outputs",
    average_cfg: dict[str, Any] | None = None,
    z_align_cfg: dict[str, Any] | None = None,
    spline_before_cfg: dict[str, Any] | None = None,
    spline_after_cfg: dict[str, Any] | None = None,
    matching_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    average_cfg = {
        "random_half_turn": True,
        "flip_seed": 0,
        "positive_only": True,
        **(average_cfg or {}),
    }
    z_align_cfg = {
        "before_anchor": None,
        "after_anchor": None,
        "target": None,
        **(z_align_cfg or {}),
    }
    spline_before_cfg = {
        "panel": "XZ",
        "slice_index": None,
        "threshold": None,
        "auto_pct": 45.0,
        "scale": 8,
        "smooth": 0.02,
        "n_samp": 2000,
        "contour_sigma": 0.0,
        "contour_pad": 2,
        **(spline_before_cfg or {}),
    }
    spline_after_cfg = {
        "panel": "XZ",
        "slice_index": None,
        "threshold": None,
        "auto_pct": 45.0,
        "scale": 8,
        "smooth": 0.01,
        "n_samp": 200,
        "contour_sigma": 0.0,
        "contour_pad": 2,
        **(spline_after_cfg or {}),
    }
    matching_cfg = {
        "strategy": "auto",
        "dims": "xy",
        "max_distance": None,
        "auto_ratio_threshold": 1.5,
        "auto_distance_buffer": 5.0,
        **(matching_cfg or {}),
    }

    output_root = infer_output_dir(
        [before_mask_path, before_nucleus_path, after_mask_path, after_nucleus_path],
        output_dir=output_dir,
        output_subdir=output_subdir,
    )

    before_mask_path = Path(before_mask_path)
    before_nucleus_path = Path(before_nucleus_path)
    after_mask_path = Path(after_mask_path)
    after_nucleus_path = Path(after_nucleus_path)

    df_before_raw = nuclei_to_dataframe(before_mask_path, before_nucleus_path, background_labels=background_labels)
    df_after_raw = nuclei_to_dataframe(after_mask_path, after_nucleus_path, background_labels=background_labels)

    pairing, matching_info = match_nucleus_labels(
        df_before_raw,
        df_after_raw,
        **matching_cfg,
    )
    if drop_labels:
        if isinstance(drop_labels, dict):
            drop_pair = set(drop_labels.get("pair", []) or drop_labels.get("pairs", []))
            drop_before = set(drop_labels.get("before", []) or [])
            drop_after = set(drop_labels.get("after", []) or [])
            drop_mask = (
                pairing["pair_label"].isin(drop_pair)
                | pairing["before_label"].isin(drop_before)
                | pairing["after_label"].isin(drop_after)
            )
        else:
            drop = set(drop_labels)
            drop_mask = pairing["pair_label"].isin(drop)
        pairing = pairing[~drop_mask].reset_index(drop=True)
    if pairing.empty:
        raise ValueError("No matched nucleus pairs remain after applying drop_labels.")

    pairing_path = output_root / "pairing.csv"
    pairing.to_csv(pairing_path, index=False)

    df_before, df_after = reindex_matched_dataframes(df_before_raw, df_after_raw, pairing)

    diffs = axis_differences(df_before, df_after)
    diffs_path = output_root / "axis_differences.csv"
    diffs.to_csv(diffs_path)

    df_before_aligned, before_align_info = align_dataframe_volumes(df_before)
    df_after_aligned, after_align_info = align_dataframe_volumes(df_after)
    before_stacks = collect_volume_stacks(df_before, df_before_aligned)
    after_stacks = collect_volume_stacks(df_after, df_after_aligned)

    avg_before = compute_average_volume(df_before_aligned, **average_cfg)
    avg_after = compute_average_volume(df_after_aligned, **average_cfg)
    avg_before_centered, avg_after_centered, com_info = align_average_pair(avg_before, avg_after)
    if (
        z_align_cfg.get("before_anchor") is None
        or z_align_cfg.get("after_anchor") is None
        or z_align_cfg.get("target") is None
    ):
        avg_before_zshifted = avg_before_centered.astype(np.float32)
        avg_after_zshifted = avg_after_centered.astype(np.float32)
    else:
        avg_before_zshifted = shift_z_to_plane(
            avg_before_centered,
            int(z_align_cfg["before_anchor"]),
            int(z_align_cfg["target"]),
        ).astype(np.float32)
        avg_after_zshifted = shift_z_to_plane(
            avg_after_centered,
            int(z_align_cfg["after_anchor"]),
            int(z_align_cfg["target"]),
        ).astype(np.float32)

    spline_before = extract_spline_slice(avg_before_zshifted, scale_zyx, **spline_before_cfg)
    spline_after = extract_spline_slice(avg_after_zshifted, scale_zyx, **spline_after_cfg)

    control_grids_path = output_root / "control_grids.npz"
    np.savez_compressed(
        control_grids_path,
        before_raw_stack=before_stacks["raw_stack"],
        before_aligned_stack=before_stacks["aligned_stack"],
        before_labels=before_stacks["display_labels"],
        before_pair_labels=before_stacks["labels"],
        before_source_labels=before_stacks["source_labels"],
        after_raw_stack=after_stacks["raw_stack"],
        after_aligned_stack=after_stacks["aligned_stack"],
        after_labels=after_stacks["display_labels"],
        after_pair_labels=after_stacks["labels"],
        after_source_labels=after_stacks["source_labels"],
        dz=np.float32(scale_zyx[0]),
        dy=np.float32(scale_zyx[1]),
        dx=np.float32(scale_zyx[2]),
    )

    average_shapes_path = output_root / "average_shapes.npz"
    np.savez_compressed(
        average_shapes_path,
        avg_before=avg_before,
        avg_after=avg_after,
        avg_before_centered=avg_before_centered,
        avg_after_centered=avg_after_centered,
        avg_before_zshifted=avg_before_zshifted,
        avg_after_zshifted=avg_after_zshifted,
        dz=np.float32(scale_zyx[0]),
        dy=np.float32(scale_zyx[1]),
        dx=np.float32(scale_zyx[2]),
    )

    spline_before_path = save_spline_npz(output_root / "spline_slice_before.npz", spline_before)
    spline_after_path = save_spline_npz(output_root / "spline_slice_after.npz", spline_after)

    png_paths = {
        "before_raw_grid": output_root / "before_raw_grid.png",
        "before_aligned_grid": output_root / "before_aligned_grid.png",
        "after_raw_grid": output_root / "after_raw_grid.png",
        "after_aligned_grid": output_root / "after_aligned_grid.png",
        "average_shapes": output_root / "average_shapes_orthoviews.png",
        "before_spline": output_root / "before_spline_overlay.png",
        "after_spline": output_root / "after_spline_overlay.png",
    }
    figures = [
        (plot_stack_grid(before_stacks["raw_stack"], before_stacks["display_labels"], "before raw"), png_paths["before_raw_grid"]),
        (plot_stack_grid(before_stacks["aligned_stack"], before_stacks["display_labels"], "before aligned"), png_paths["before_aligned_grid"]),
        (plot_stack_grid(after_stacks["raw_stack"], after_stacks["display_labels"], "after raw"), png_paths["after_raw_grid"]),
        (plot_stack_grid(after_stacks["aligned_stack"], after_stacks["display_labels"], "after aligned"), png_paths["after_aligned_grid"]),
        (plot_average_orthoviews(avg_before_zshifted, avg_after_zshifted, scale_zyx), png_paths["average_shapes"]),
        (plot_spline_overlay(spline_before, "before spline"), png_paths["before_spline"]),
        (plot_spline_overlay(spline_after, "after spline"), png_paths["after_spline"]),
    ]
    for fig, path in figures:
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    summary = {
        "files": {
            "before_mask_path": str(before_mask_path),
            "before_nucleus_path": str(before_nucleus_path),
            "after_mask_path": str(after_mask_path),
            "after_nucleus_path": str(after_nucleus_path),
        },
        "drop_labels": (
            {str(k): [str(v) for v in vals] for k, vals in drop_labels.items()}
            if isinstance(drop_labels, dict)
            else [str(v) for v in drop_labels]
        ),
        "background_labels": [int(v) for v in background_labels],
        "scale_zyx": {
            "dz": float(scale_zyx[0]),
            "dy": float(scale_zyx[1]),
            "dx": float(scale_zyx[2]),
        },
        "average_cfg": average_cfg,
        "z_align_cfg": z_align_cfg,
        "spline_before_cfg": spline_before_cfg,
        "spline_after_cfg": spline_after_cfg,
        "matching_cfg": matching_cfg,
        "matching_runtime": matching_info,
        "pairing": pairing.to_dict(orient="records"),
        "before": {
            "n_labels": int(len(before_stacks["labels"])),
            "pair_labels": [str(v) for v in before_stacks["labels"].tolist()],
            "source_labels": [str(v) for v in before_stacks["source_labels"].tolist()],
            "display_labels": before_stacks["display_labels"].tolist(),
            "alignment": before_align_info,
        },
        "after": {
            "n_labels": int(len(after_stacks["labels"])),
            "pair_labels": [str(v) for v in after_stacks["labels"].tolist()],
            "source_labels": [str(v) for v in after_stacks["source_labels"].tolist()],
            "display_labels": after_stacks["display_labels"].tolist(),
            "alignment": after_align_info,
        },
        "center_of_mass_alignment": com_info,
        "spline_before_runtime": {
            "threshold_used": spline_before["threshold"],
            "panel": spline_before["panel"],
            "ix": spline_before["ix"],
            "iy": spline_before["iy"],
            "iz": spline_before["iz"],
        },
        "spline_after_runtime": {
            "threshold_used": spline_after["threshold"],
            "panel": spline_after["panel"],
            "ix": spline_after["ix"],
            "iy": spline_after["iy"],
            "iz": spline_after["iz"],
        },
        "outputs": {
            "pairing_csv": pairing_path.name,
            "axis_differences_csv": diffs_path.name,
            "control_grids_npz": control_grids_path.name,
            "average_shapes_npz": average_shapes_path.name,
            "spline_before_npz": spline_before_path.name,
            "spline_after_npz": spline_after_path.name,
            "pngs": {key: value.name for key, value in png_paths.items()},
        },
    }
    summary_path = output_root / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "output_dir": str(output_root),
        "summary": summary,
        "summary_path": str(summary_path),
        "pairing_csv": str(pairing_path),
        "axis_differences_csv": str(diffs_path),
        "control_grids_npz": str(control_grids_path),
        "average_shapes_npz": str(average_shapes_path),
        "spline_before_npz": str(spline_before_path),
        "spline_after_npz": str(spline_after_path),
        "pngs": {key: str(value) for key, value in png_paths.items()},
    }
