from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import ball, binary_closing, disk, remove_small_objects
from tifffile import imread, imwrite

ACQ_NUMBER_RE = re.compile(r"_(\d+)\.vsi\b", re.IGNORECASE)


def extract_acquisition_number(path: str | Path) -> int | None:
    match = ACQ_NUMBER_RE.search(Path(path).name)
    return int(match.group(1)) if match else None


def discover_raw_stacks(folder: str | Path) -> list[dict[str, Any]]:
    root = Path(folder)
    records = []
    for path in sorted(root.glob("*.tif")):
        name = path.name
        number = extract_acquisition_number(path)
        if number is None:
            continue
        if "LblImg" in name or name.startswith("MAX_"):
            continue
        if not name.startswith("_Z-Stack"):
            continue
        records.append(
            {
                "path": str(path.resolve()),
                "name": name,
                "number": int(number),
                "size": int(path.stat().st_size),
            }
        )

    if len(records) < 2:
        raise ValueError(f"Expected at least 2 raw '_Z-Stack' TIFFs in {root}, found {len(records)}.")

    return sorted(records, key=lambda rec: (rec["number"], rec["name"]))


def select_before_after_stacks(
    records: list[dict[str, Any]],
    before_name: str | None = None,
    after_name: str | None = None,
) -> dict[str, Any]:
    by_name = {rec["name"]: rec for rec in records}

    if before_name is None:
        before = records[0]
    else:
        if before_name not in by_name:
            raise KeyError(f"before_name '{before_name}' not found in discovered stacks.")
        before = by_name[before_name]

    if after_name is None:
        after = records[-1]
    else:
        if after_name not in by_name:
            raise KeyError(f"after_name '{after_name}' not found in discovered stacks.")
        after = by_name[after_name]

    if before["path"] == after["path"]:
        raise ValueError("Before and after stacks resolve to the same file.")

    return {
        "before": before,
        "after": after,
        "all": records,
    }


def relabel_sequential(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    labels = np.unique(mask)
    labels = labels[labels > 0]
    out = np.zeros(mask.shape, dtype=np.int32)
    for new_id, old_id in enumerate(labels, start=1):
        out[mask == old_id] = new_id
    return out


def remove_xy_border_labels(mask: np.ndarray, margin: int = 3) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 3 or mask.max() <= 0 or margin <= 0:
        return relabel_sequential(mask)

    border = np.zeros(mask.shape, dtype=bool)
    border[:, :margin, :] = True
    border[:, -margin:, :] = True
    border[:, :, :margin] = True
    border[:, :, -margin:] = True

    bad_ids = np.unique(mask[border])
    bad_ids = bad_ids[bad_ids > 0]
    if bad_ids.size == 0:
        return relabel_sequential(mask)

    out = np.asarray(mask, dtype=np.int32).copy()
    for bad_id in bad_ids:
        out[out == int(bad_id)] = 0
    return relabel_sequential(out)


def _largest_true_block(mask_1d: np.ndarray) -> tuple[int, int] | None:
    mask_1d = np.asarray(mask_1d, dtype=bool).reshape(-1)
    if not mask_1d.any():
        return None

    padded = np.r_[False, mask_1d, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    lengths = ends - starts
    idx = int(np.argmax(lengths))
    return int(starts[idx]), int(ends[idx])


def segment_volume_xy_cylinder(
    volume: np.ndarray,
    *,
    gaussian_sigma_zyx: tuple[float, float, float] = (1.0, 2.0, 2.0),
    threshold_scale: float = 1.0,
    close_radius: int = 1,
    fill_holes: bool = True,
    min_size: int = 30000,
    exclude_xy_border: bool = True,
    border_margin_xy: int = 3,
    xy_threshold_scale: float | None = None,
    xy_close_radius: int | None = None,
    xy_min_area: int | None = None,
    z_profile_fraction: float = 0.12,
    z_pad: int = 1,
) -> np.ndarray:
    vol = np.asarray(volume, dtype=np.float32)
    smoothed = ndi.gaussian_filter(vol, sigma=tuple(float(v) for v in gaussian_sigma_zyx))
    positive = smoothed[smoothed > 0]
    if positive.size == 0:
        return np.zeros(vol.shape, dtype=np.int32)

    threshold = float(threshold_otsu(positive)) * float(threshold_scale)

    xy_projection = smoothed.max(axis=0)
    xy_positive = xy_projection[xy_projection > 0]
    if xy_positive.size == 0:
        return np.zeros(vol.shape, dtype=np.int32)
    xy_scale = float(threshold_scale if xy_threshold_scale is None else xy_threshold_scale)
    xy_threshold = float(threshold_otsu(xy_positive)) * xy_scale
    xy_foreground = xy_projection > xy_threshold

    xy_radius = int(close_radius if xy_close_radius is None else xy_close_radius)
    if xy_radius > 0:
        xy_foreground = binary_closing(xy_foreground, footprint=disk(xy_radius))
    if fill_holes:
        xy_foreground = ndi.binary_fill_holes(xy_foreground)

    area_min = int(max(1, xy_min_area if xy_min_area is not None else round(min_size / max(vol.shape[0], 1))))
    xy_foreground = remove_small_objects(xy_foreground, min_size=area_min)
    xy_labels = label(xy_foreground).astype(np.int32, copy=False)

    if exclude_xy_border and border_margin_xy > 0 and xy_labels.max() > 0:
        border = np.zeros(xy_labels.shape, dtype=bool)
        m = int(border_margin_xy)
        border[:m, :] = True
        border[-m:, :] = True
        border[:, :m] = True
        border[:, -m:] = True
        bad_ids = np.unique(xy_labels[border])
        bad_ids = bad_ids[bad_ids > 0]
        for bad_id in bad_ids:
            xy_labels[xy_labels == int(bad_id)] = 0
        xy_labels = relabel_sequential(xy_labels)

    out = np.zeros(vol.shape, dtype=np.int32)
    z_pad = max(0, int(z_pad))
    frac = float(z_profile_fraction)

    for label_id in np.unique(xy_labels):
        if label_id <= 0:
            continue
        footprint = xy_labels == int(label_id)
        z_profile = smoothed[:, footprint].max(axis=1)
        if z_profile.size == 0 or z_profile.max() <= 0:
            continue
        local_cut = float(z_profile.min() + frac * (z_profile.max() - z_profile.min()))
        z_mask = z_profile > min(local_cut, threshold)
        block = _largest_true_block(z_mask)
        if block is None:
            z0, z1 = 0, vol.shape[0]
        else:
            z0 = max(0, block[0] - z_pad)
            z1 = min(vol.shape[0], block[1] + z_pad)
        out[z0:z1, footprint] = int(label_id)

    return relabel_sequential(out)


def segment_volume(
    volume: np.ndarray,
    *,
    gaussian_sigma_zyx: tuple[float, float, float] = (1.0, 2.0, 2.0),
    threshold_scale: float = 1.0,
    close_radius: int = 1,
    fill_holes: bool = True,
    min_size: int = 30000,
    exclude_xy_border: bool = True,
    border_margin_xy: int = 3,
    mask_mode: str = "3d",
    xy_threshold_scale: float | None = None,
    xy_close_radius: int | None = None,
    xy_min_area: int | None = None,
    z_profile_fraction: float = 0.12,
    z_pad: int = 1,
) -> np.ndarray:
    if str(mask_mode).lower() in {"xy", "xy_cylinder", "cylinder", "extruded_xy"}:
        return segment_volume_xy_cylinder(
            volume,
            gaussian_sigma_zyx=gaussian_sigma_zyx,
            threshold_scale=threshold_scale,
            close_radius=close_radius,
            fill_holes=fill_holes,
            min_size=min_size,
            exclude_xy_border=exclude_xy_border,
            border_margin_xy=border_margin_xy,
            xy_threshold_scale=xy_threshold_scale,
            xy_close_radius=xy_close_radius,
            xy_min_area=xy_min_area,
            z_profile_fraction=z_profile_fraction,
            z_pad=z_pad,
        )

    vol = np.asarray(volume, dtype=np.float32)
    smoothed = ndi.gaussian_filter(vol, sigma=tuple(float(v) for v in gaussian_sigma_zyx))
    positive = smoothed[smoothed > 0]
    if positive.size == 0:
        return np.zeros(vol.shape, dtype=np.int32)

    threshold = float(threshold_otsu(positive)) * float(threshold_scale)
    foreground = smoothed > threshold
    if close_radius > 0:
        foreground = binary_closing(foreground, footprint=ball(int(close_radius)))
    if fill_holes:
        foreground = ndi.binary_fill_holes(foreground)
    foreground = remove_small_objects(foreground, min_size=int(min_size))

    labels = label(foreground)
    if exclude_xy_border:
        labels = remove_xy_border_labels(labels, margin=int(border_margin_xy))
    else:
        labels = relabel_sequential(labels)
    return labels.astype(np.int32, copy=False)


def backup_existing_lblimg_files(
    folder: str | Path,
    backup_dir_name: str = "_original_lblimg_backup",
) -> dict[str, Any]:
    root = Path(folder)
    backup_dir = root / backup_dir_name
    marker = backup_dir / "backup_manifest.json"

    if marker.exists():
        summary = json.loads(marker.read_text(encoding="utf-8"))
        summary["already_backed_up"] = True
        return summary

    candidates = sorted(
        p
        for p in root.glob("*.tif")
        if p.name.startswith("LblImg") or p.name.startswith("MAX_LblImg")
    )
    backup_dir.mkdir(parents=True, exist_ok=True)

    moved_files = []
    for path in candidates:
        dest = backup_dir / path.name
        path.replace(dest)
        moved_files.append(str(dest))

    summary = {
        "backup_dir": str(backup_dir),
        "moved_files": moved_files,
        "already_backed_up": False,
    }
    marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_mask_path(mask_output_dir: str | Path, stack_path: str | Path) -> Path:
    stack_name = Path(stack_path).name
    if stack_name.startswith("_"):
        mask_name = f"LblImg_{stack_name}"
    else:
        mask_name = f"LblImg__{stack_name}"
    return Path(mask_output_dir) / mask_name


def save_mask_tiff(path: str | Path, mask: np.ndarray) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imwrite(out, np.asarray(mask, dtype=np.int32))
    return out


def mask_summary(mask: np.ndarray) -> dict[str, Any]:
    labels, counts = np.unique(mask, return_counts=True)
    keep = labels > 0
    labels = labels[keep]
    counts = counts[keep]
    return {
        "n_labels": int(labels.size),
        "labels": labels.astype(int).tolist(),
        "voxel_counts": counts.astype(int).tolist(),
    }


def _mask_xy_projection(mask: np.ndarray) -> np.ndarray:
    return mask.max(axis=0).astype(float)


def _mask_xz_projection(mask: np.ndarray) -> np.ndarray:
    return mask.max(axis=1).astype(float)


def plot_segmentation_qc(
    volume: np.ndarray,
    mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
    title: str,
) -> plt.Figure:
    dz, dy, dx = map(float, scale_zyx)
    mip_xy = volume.max(axis=0)
    mip_xz = volume.max(axis=1)
    mask_xy = _mask_xy_projection(mask)
    mask_xz = _mask_xz_projection(mask)

    positive = np.concatenate([mip_xy[mip_xy > 0], mip_xz[mip_xz > 0]])
    if positive.size:
        vmin, vmax = np.percentile(positive, [1, 99.8])
    else:
        vmin, vmax = None, None

    y_len = mip_xy.shape[0] * dy
    x_len = mip_xy.shape[1] * dx
    z_len = mip_xz.shape[0] * dz

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    axes[0, 0].imshow(mip_xy, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, extent=(0, x_len, 0, y_len))
    axes[0, 0].set_title("raw XY")
    axes[0, 1].imshow(mask_xy, cmap="tab20", origin="lower", extent=(0, x_len, 0, y_len))
    axes[0, 1].set_title("mask XY")
    axes[0, 2].imshow(mip_xy, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, extent=(0, x_len, 0, y_len))
    axes[0, 2].imshow(
        np.ma.masked_where(mask_xy <= 0, mask_xy),
        cmap="tab20",
        origin="lower",
        alpha=0.35,
        extent=(0, x_len, 0, y_len),
    )
    axes[0, 2].set_title("overlay XY")

    axes[1, 0].imshow(mip_xz, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, extent=(0, x_len, 0, z_len), aspect="equal")
    axes[1, 0].set_title("raw XZ")
    axes[1, 1].imshow(mask_xz, cmap="tab20", origin="lower", extent=(0, x_len, 0, z_len), aspect="equal")
    axes[1, 1].set_title("mask XZ")
    axes[1, 2].imshow(mip_xz, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, extent=(0, x_len, 0, z_len), aspect="equal")
    axes[1, 2].imshow(
        np.ma.masked_where(mask_xz <= 0, mask_xz),
        cmap="tab20",
        origin="lower",
        alpha=0.35,
        extent=(0, x_len, 0, z_len),
        aspect="equal",
    )
    axes[1, 2].set_title("overlay XZ")

    for ax in axes[0]:
        ax.set_xlabel("X (um)")
        ax.set_ylabel("Y (um)")
    for ax in axes[1]:
        ax.set_xlabel("X (um)")
        ax.set_ylabel("Z (um)")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def run_mask_generation_pipeline(
    *,
    before_stack_path: str | Path,
    after_stack_path: str | Path,
    scale_zyx: tuple[float, float, float],
    mask_output_dir: str | Path,
    qc_output_dir: str | Path | None = None,
    before_label: str = "before",
    after_label: str = "after",
    backup_existing_lblimg: bool = False,
    backup_dir_name: str = "_original_lblimg_backup",
    segmentation_cfg: dict[str, Any] | None = None,
    before_segmentation_cfg: dict[str, Any] | None = None,
    after_segmentation_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    segmentation_defaults = {
        "gaussian_sigma_zyx": (1.0, 2.0, 2.0),
        "threshold_scale": 1.0,
        "close_radius": 1,
        "fill_holes": True,
        "min_size": 30000,
        "exclude_xy_border": True,
        "border_margin_xy": 3,
        "mask_mode": "3d",
        "xy_threshold_scale": None,
        "xy_close_radius": None,
        "xy_min_area": None,
        "z_profile_fraction": 0.12,
        "z_pad": 1,
    }
    segmentation_cfg = {
        **segmentation_defaults,
        **(segmentation_cfg or {}),
    }
    before_segmentation_cfg = {
        **segmentation_cfg,
        **(before_segmentation_cfg or {}),
    }
    after_segmentation_cfg = {
        **segmentation_cfg,
        **(after_segmentation_cfg or {}),
    }

    before_stack_path = Path(before_stack_path)
    after_stack_path = Path(after_stack_path)
    mask_output_dir = Path(mask_output_dir)
    qc_output_dir = Path(qc_output_dir) if qc_output_dir is not None else mask_output_dir
    mask_output_dir.mkdir(parents=True, exist_ok=True)
    qc_output_dir.mkdir(parents=True, exist_ok=True)

    backup_summary = None
    if backup_existing_lblimg:
        backup_summary = backup_existing_lblimg_files(
            mask_output_dir,
            backup_dir_name=backup_dir_name,
        )

    before_vol = imread(before_stack_path)
    after_vol = imread(after_stack_path)

    before_mask = segment_volume(before_vol, **before_segmentation_cfg)
    after_mask = segment_volume(after_vol, **after_segmentation_cfg)

    before_mask_path = save_mask_tiff(build_mask_path(mask_output_dir, before_stack_path), before_mask)
    after_mask_path = save_mask_tiff(build_mask_path(mask_output_dir, after_stack_path), after_mask)

    before_qc_path = qc_output_dir / f"{before_label}_mask_qc.png"
    after_qc_path = qc_output_dir / f"{after_label}_mask_qc.png"

    before_fig = plot_segmentation_qc(before_vol, before_mask, scale_zyx, f"{before_label} segmentation")
    before_fig.savefig(before_qc_path, dpi=180, bbox_inches="tight")
    plt.close(before_fig)

    after_fig = plot_segmentation_qc(after_vol, after_mask, scale_zyx, f"{after_label} segmentation")
    after_fig.savefig(after_qc_path, dpi=180, bbox_inches="tight")
    plt.close(after_fig)

    summary = {
        "before_stack_path": str(before_stack_path),
        "after_stack_path": str(after_stack_path),
        "before_mask_path": str(before_mask_path),
        "after_mask_path": str(after_mask_path),
        "scale_zyx": {
            "dz": float(scale_zyx[0]),
            "dy": float(scale_zyx[1]),
            "dx": float(scale_zyx[2]),
        },
        "segmentation_cfg": segmentation_cfg,
        "before_segmentation_cfg": before_segmentation_cfg,
        "after_segmentation_cfg": after_segmentation_cfg,
        "backup_summary": backup_summary,
        "before_mask_summary": mask_summary(before_mask),
        "after_mask_summary": mask_summary(after_mask),
        "qc_pngs": {
            "before": str(before_qc_path),
            "after": str(after_qc_path),
        },
    }
    summary_path = qc_output_dir / "mask_generation_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        **summary,
        "summary_path": str(summary_path),
    }
