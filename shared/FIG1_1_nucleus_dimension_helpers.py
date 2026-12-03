from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

EPS = 1e-12


def guess_excel_file(pattern="*.xlsx", default=None):
    matches = sorted(Path.cwd().glob(pattern))
    if matches:
        return matches[0]
    return Path(default) if default else None


def standardize_columns(df):
    clean = {c: " ".join(str(c).strip().split()).lower() for c in df.columns}
    return df.rename(columns=clean)


def load_nucleus_table(path, r3_scale=0.5):
    path = Path(path)
    df = pd.read_excel(path)
    df = standardize_columns(df)

    need = ["condition", "n", "label", "height", "ellipse radius 1", "ellipse radius 2"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    df = df[need].copy()
    df["condition"] = df["condition"].astype(str).str.lower()
    df["n"] = df["n"].astype(str)
    df["label"] = df["label"].astype(str)
    for col in ["height", "ellipse radius 1", "ellipse radius 2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["ellipse radius 3"] = df["height"] * float(r3_scale)
    return df


def ellipsoid_volume(r1, r2, r3):
    r1 = np.asarray(r1, float)
    r2 = np.asarray(r2, float)
    r3 = np.asarray(r3, float)
    return (4.0 / 3.0) * math.pi * r1 * r2 * r3


def pct_change(new, old):
    new = np.asarray(new, float)
    old = np.asarray(old, float)
    return (new - old) / old * 100.0


def rankdata_average(a):
    a = np.asarray(a)
    n = a.size
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearmanr_approx(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    n = x.size
    if n < 4:
        return np.nan, np.nan, n

    rx = rankdata_average(x)
    ry = rankdata_average(y)
    rxm = rx - rx.mean()
    rym = ry - ry.mean()
    denom = np.sqrt(np.sum(rxm**2) * np.sum(rym**2))
    if denom <= 0:
        return np.nan, np.nan, n

    rho = float(np.sum(rxm * rym) / denom)
    rho = float(np.clip(rho, -0.999999, 0.999999))
    z = np.arctanh(rho) * np.sqrt(max(n - 3, 1))
    p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
    return rho, p, n


def build_pairs(df, cond_a, cond_b, sort_axes=True):
    cond_a = str(cond_a).lower()
    cond_b = str(cond_b).lower()
    sub = df[df["condition"].isin([cond_a, cond_b])].copy()
    a = sub[sub["condition"] == cond_a].copy()
    b = sub[sub["condition"] == cond_b].copy()
    pair = a.merge(b, on=["n", "label"], suffixes=("_a", "_b"))
    if pair.empty:
        raise ValueError(f"No matched pairs for {cond_a} vs {cond_b}.")

    if sort_axes:
        swap = pair["ellipse radius 1_a"].to_numpy(float) < pair["ellipse radius 2_a"].to_numpy(float)
        for suf in ["_a", "_b"]:
            r1 = pair[f"ellipse radius 1{suf}"].to_numpy(float)
            r2 = pair[f"ellipse radius 2{suf}"].to_numpy(float)
            r1_new = r1.copy()
            r2_new = r2.copy()
            r1_new[swap], r2_new[swap] = r2[swap], r1[swap]
            pair.loc[:, f"ellipse radius 1{suf}"] = r1_new
            pair.loc[:, f"ellipse radius 2{suf}"] = r2_new

    return pair.reset_index(drop=True)


def compute_transition(
    df,
    name,
    cond_a,
    cond_b,
    axis_rule,
    axis_cut,
    m_exp=0.5,
    s3_fix=1.0,
    w_min=0.02,
    w_max=0.96,
):
    pair = build_pairs(df, cond_a, cond_b, sort_axes=True)

    obs_r1_pct = pct_change(pair["ellipse radius 1_b"], pair["ellipse radius 1_a"])
    obs_r2_pct = pct_change(pair["ellipse radius 2_b"], pair["ellipse radius 2_a"])
    obs_r3_pct = pct_change(pair["ellipse radius 3_b"], pair["ellipse radius 3_a"])

    vol_a = ellipsoid_volume(pair["ellipse radius 1_a"], pair["ellipse radius 2_a"], pair["ellipse radius 3_a"])
    vol_b = ellipsoid_volume(pair["ellipse radius 1_b"], pair["ellipse radius 2_b"], pair["ellipse radius 3_b"])
    delta = pct_change(vol_b, vol_a) / 100.0

    if axis_rule == "leq":
        keep = (
            (obs_r1_pct <= axis_cut["r1"])
            & (obs_r2_pct <= axis_cut["r2"])
            & (obs_r3_pct <= axis_cut["r3"])
        )
    elif axis_rule == "geq":
        keep = (
            (obs_r1_pct >= axis_cut["r1"])
            & (obs_r2_pct >= axis_cut["r2"])
            & (obs_r3_pct >= axis_cut["r3"])
        )
    else:
        raise ValueError("axis_rule must be 'leq' or 'geq'.")

    if not np.any(keep):
        raise ValueError(f"All cells removed for {name}. Relax axis_cut.")

    pair = pair.loc[keep].reset_index(drop=True)
    obs_r1_pct = np.asarray(obs_r1_pct[keep], float)
    obs_r2_pct = np.asarray(obs_r2_pct[keep], float)
    obs_r3_pct = np.asarray(obs_r3_pct[keep], float)
    delta = np.asarray(delta[keep], float)

    a0 = pair["ellipse radius 1_a"].to_numpy(float)
    b0 = pair["ellipse radius 2_a"].to_numpy(float)
    c0 = pair["ellipse radius 3_a"].to_numpy(float)
    ae = np.clip(a0, EPS, None)
    be = np.clip(b0, EPS, None)
    ce = np.clip(c0, EPS, None)

    g1 = ae**3 * (1 / np.maximum(be, EPS) ** 4 + 1 / np.maximum(ce, EPS) ** 4)
    g2 = be**3 * (1 / np.maximum(ae, EPS) ** 4 + 1 / np.maximum(ce, EPS) ** 4)
    g3 = ce**3 * (1 / np.maximum(ae, EPS) ** 4 + 1 / np.maximum(be, EPS) ** 4)

    k1_nofit = np.power(np.maximum(g1, EPS), m_exp)
    k2_nofit = np.power(np.maximum(g2, EPS), m_exp)
    k3_nofit = np.power(np.maximum(g3, EPS), m_exp)
    inv1 = 1.0 / np.maximum(k1_nofit, EPS)
    inv2 = 1.0 / np.maximum(k2_nofit, EPS)
    inv3 = 1.0 / np.maximum(k3_nofit, EPS)
    inv_sum = np.maximum(inv1 + inv2 + inv3, EPS)
    w1_base = inv1 / inv_sum
    w2_base = inv2 / inv_sum
    w3_base = inv3 / inv_sum

    pred_r1_pct_nofit = 100.0 * w1_base * delta
    pred_r2_pct_nofit = 100.0 * w2_base * delta
    pred_r3_pct_nofit = 100.0 * w3_base * delta

    delta_safe = np.where(np.abs(delta) > EPS, delta, np.where(delta >= 0, EPS, -EPS))
    raw_w1 = (obs_r1_pct / 100.0) / delta_safe
    raw_w2 = (obs_r2_pct / 100.0) / delta_safe
    raw_w3 = (obs_r3_pct / 100.0) / delta_safe

    w1_hat = np.clip(np.where(raw_w1 > 0, raw_w1, w_min), w_min, w_max)
    w2_hat = np.clip(np.where(raw_w2 > 0, raw_w2, w_min), w_min, w_max)
    w3_hat = np.clip(np.where(raw_w3 > 0, raw_w3, w_min), w_min, w_max)
    w_sum = np.maximum(w1_hat + w2_hat + w3_hat, EPS)
    w1_hat /= w_sum
    w2_hat /= w_sum
    w3_hat /= w_sum

    s1 = s3_fix * np.power(np.maximum(g3, EPS) / np.maximum(g1, EPS), m_exp) * (w3_hat / np.maximum(w1_hat, EPS))
    s2 = s3_fix * np.power(np.maximum(g3, EPS) / np.maximum(g2, EPS), m_exp) * (w3_hat / np.maximum(w2_hat, EPS))
    s3 = np.full_like(s1, s3_fix, dtype=float)

    k1 = s1 * np.power(np.maximum(g1, EPS), m_exp)
    k2 = s2 * np.power(np.maximum(g2, EPS), m_exp)
    k3 = s3 * np.power(np.maximum(g3, EPS), m_exp)
    inv1 = 1.0 / np.maximum(k1, EPS)
    inv2 = 1.0 / np.maximum(k2, EPS)
    inv3 = 1.0 / np.maximum(k3, EPS)
    inv_sum = np.maximum(inv1 + inv2 + inv3, EPS)

    pred_r1_pct = 100.0 * (inv1 / inv_sum) * delta
    pred_r2_pct = 100.0 * (inv2 / inv_sum) * delta
    pred_r3_pct = 100.0 * (inv3 / inv_sum) * delta

    w1_pos = np.where(raw_w1 > 0, raw_w1, np.nan)
    w2_pos = np.where(raw_w2 > 0, raw_w2, np.nan)
    w3_pos = np.where(raw_w3 > 0, raw_w3, np.nan)
    pos_sum = w1_pos + w2_pos + w3_pos
    good = np.isfinite(pos_sum) & (pos_sum > EPS)
    w1n = np.full_like(w1_pos, np.nan, float)
    w2n = np.full_like(w2_pos, np.nan, float)
    w3n = np.full_like(w3_pos, np.nan, float)
    w1n[good] = w1_pos[good] / pos_sum[good]
    w2n[good] = w2_pos[good] / pos_sum[good]
    w3n[good] = w3_pos[good] / pos_sum[good]

    lam_x = (g1 * w3n) / np.maximum(g3 * w1n, EPS)
    lam_y = (g2 * w3n) / np.maximum(g3 * w2n, EPS)
    oblateness = 1.0 - ce / np.maximum(0.5 * (ae + be), EPS)

    return {
        "name": name,
        "cond_a": cond_a,
        "cond_b": cond_b,
        "n": len(pair),
        "pair": pair,
        "obs": {"r1": obs_r1_pct, "r2": obs_r2_pct, "r3": obs_r3_pct},
        "pred_nofit": {"r1": pred_r1_pct_nofit, "r2": pred_r2_pct_nofit, "r3": pred_r3_pct_nofit},
        "pred_fit": {"r1": pred_r1_pct, "r2": pred_r2_pct, "r3": pred_r3_pct},
        "s": {"s1": s1, "s2": s2, "s3": s3},
        "sigma_ratio": {"r1": 1.0 / np.maximum(s1, EPS), "r2": 1.0 / np.maximum(s2, EPS)},
        "q_ratio": {"lx": lam_x, "ly": lam_y},
        "oblateness": oblateness,
    }


def compute_transitions(df, runs, **kwargs):
    return [compute_transition(df=df, **run, **kwargs) for run in runs]


def paired_style(**overrides):
    style = {
        "figsize": (7.8, 7.8),
        "font_size": 16,
        "label_size": 28,
        "tick_size": 24,
        "legend_size": 15,
        "title_size": 20,
        "marker_size": 60,
        "alpha": 0.9,
        "jitter": 0.05,
        "offset": 0.18,
        "spine_lw": 3.0,
        "tick_lw": 3.0,
        "tick_len": 8,
        "mean_marker_size": 7,
        "err_capsize": 6,
        "err_lw": 3.0,
        "color_a": "#7f7f7f",
        "color_b": "#d62728",
        "mean_color": "black",
        "legend_loc": "upper right",
        "legend_bbox": None,
        "legend_frame": True,
        "legend_ncol": 1,
        "legend_markerscale": 1.0,
        "xlabel": "Semi-axis",
        "ylabel": r"Extend ($\mu$m)",
        "ylim": None,
        "seed": 0,
        "sharey": True,
        "wspace": 0.12,
    }
    style.update(overrides)
    return style


def log_style(**overrides):
    style = {
        "figsize": (7.5, 5.6),
        "font_size": 14,
        "label_size": 16,
        "tick_size": 14,
        "legend_size": 11,
        "marker_size": 60,
        "alpha": 0.85,
        "spine_lw": 2.2,
        "tick_lw": 2.2,
        "tick_len": 7,
        "edgecolor": "0.15",
        "edgewidth": 0.7,
        "fit_lw": 2.2,
        "fit_color": "0.2",
        "color_hypo": "#d62728",
        "color_hyper": "#1f77b4",
        "legend_shape_loc": "upper left",
        "legend_shape_anchor": (0.02, 0.98),
        "legend_cond_loc": "upper left",
        "legend_cond_anchor": (0.02, 0.86),
        "legend_fit_loc": "upper left",
        "legend_fit_anchor": (0.22, 0.98),
        "legend_marker_size": 8,
        "legend_fit_lw": None,
        "y_ticks": (0.1, 1.0, 10.0),
        "y_lim": None,
        "left": 0.16,
        "right": 0.98,
        "bottom": 0.16,
        "top": 0.98,
    }
    style.update(overrides)
    return style


def parity_style(**overrides):
    style = {
        "figsize": (7.1, 6.8),
        "font_size": 18,
        "label_size": 22,
        "tick_size": 18,
        "legend_size": 12,
        "marker_size": 55,
        "alpha": 0.85,
        "spine_lw": 3.0,
        "tick_lw": 3.0,
        "tick_len": 8,
        "edgecolor": "0.15",
        "edgewidth": 0.8,
        "identity_lw": 1.8,
        "identity_color": "0.5",
        "color_hypo": "#d62728",
        "color_hyper": "#1f77b4",
        "marker_r1": "o",
        "marker_r2": "X",
        "marker_r3": "s",
        "xlabel": "Theoretical change (%)",
        "ylabel": "Observed change (%)",
        "legend_loc": "upper left",
        "legend_ncol": 2,
        "legend_handletextpad": 0.6,
        "legend_columnspacing": 1.2,
        "legend_marker_size": 8,
        "equal": True,
        "pad": 0.05,
        "xlim": None,
        "ylim": None,
        "left": 0.16,
        "right": 0.98,
        "bottom": 0.16,
        "top": 0.98,
    }
    style.update(overrides)
    return style


def _rc_params(style, with_minor=False):
    params = {
        "font.size": style["font_size"],
        "axes.linewidth": style["spine_lw"],
        "xtick.major.width": style["tick_lw"],
        "ytick.major.width": style["tick_lw"],
        "xtick.major.size": style["tick_len"],
        "ytick.major.size": style["tick_len"],
    }
    if with_minor:
        params["xtick.minor.width"] = style["tick_lw"] * 0.75
        params["ytick.minor.width"] = style["tick_lw"] * 0.75
        params["xtick.minor.size"] = style["tick_len"] * 0.75
        params["ytick.minor.size"] = style["tick_len"] * 0.75
    return params


def _mean_sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0, np.nan, np.nan
    return x.size, float(np.mean(x)), float(np.std(x, ddof=1) if x.size > 1 else 0.0)


def _condition_color(name, style):
    return {
        "hypo": style["color_hypo"],
        "hyper": style["color_hyper"],
    }.get(str(name).lower(), "0.3")


def _parity_limits(pairs, pad):
    xs = np.concatenate([np.asarray(p[0], float) for p in pairs])
    ys = np.concatenate([np.asarray(p[1], float) for p in pairs])
    m = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[m]
    ys = ys[m]
    lo = np.min(np.r_[xs, ys])
    hi = np.max(np.r_[xs, ys])
    extra = pad * (hi - lo if hi > lo else 1.0)
    return lo - extra, hi + extra


def _log_tick_formatter(y_ticks):
    def fmt(val, _):
        for tick in y_ticks:
            if np.isclose(val, tick):
                return f"{tick:g}"
        return ""

    return FuncFormatter(fmt)


def plot_axes_by_condition(
    df,
    cond_a,
    cond_b,
    labels=("Iso-osmotic", "Hypo"),
    third_axis="c",
    third_label="h=2*c",
    sort_axes=True,
    style=None,
):
    cfg = paired_style(**(style or {}))
    transitions = [
        dict(
            name=labels[1],
            cond_a=cond_a,
            cond_b=cond_b,
            labels=labels,
            colors=(cfg["color_a"], cfg["color_b"]),
            title=None,
        )
    ]
    fig, axes, stats = plot_axes_transitions(
        df=df,
        transitions=transitions,
        third_axis=third_axis,
        third_label=third_label,
        sort_axes=sort_axes,
        style=style,
    )
    return fig, axes[0], stats.drop(columns=["panel"])


def _axes_series(third_axis, third_label):
    if third_axis == "height":
        third_a, third_b = "height_a", "height_b"
    elif third_axis in {"c", "r3", "ellipse radius 3"}:
        third_a, third_b = "ellipse radius 3_a", "ellipse radius 3_b"
    else:
        raise ValueError("third_axis must be 'height' or 'c'.")
    return [
        ("ellipse radius 1_a", "ellipse radius 1_b", "a"),
        ("ellipse radius 2_a", "ellipse radius 2_b", "b"),
        (third_a, third_b, third_label),
    ]


def _plot_axes_panel(ax, pair, series, labels, colors, cfg, rng, panel_name=None, title=None, show_ylabel=True):
    pos = np.arange(len(series), dtype=float)
    summary_rows = []
    for i, (col_a, col_b, xtick) in enumerate(series):
        xa = pos[i] - cfg["offset"]
        xb = pos[i] + cfg["offset"]
        va = pair[col_a].to_numpy(float)
        vb = pair[col_b].to_numpy(float)
        ja = (rng.random(va.size) - 0.5) * cfg["jitter"]
        jb = (rng.random(vb.size) - 0.5) * cfg["jitter"]

        ax.scatter(
            np.full(va.size, xa) + ja,
            va,
            s=cfg["marker_size"],
            alpha=cfg["alpha"],
            color=colors[0],
            label=f"{labels[0]} (n={len(va)})" if i == 0 else None,
        )
        ax.scatter(
            np.full(vb.size, xb) + jb,
            vb,
            s=cfg["marker_size"],
            alpha=cfg["alpha"],
            color=colors[1],
            label=f"{labels[1]} (n={len(vb)})" if i == 0 else None,
        )

        n_a, m_a, s_a = _mean_sd(va)
        n_b, m_b, s_b = _mean_sd(vb)
        ax.errorbar(
            [xa],
            [m_a],
            yerr=[s_a],
            fmt="o",
            markersize=cfg["mean_marker_size"],
            capsize=cfg["err_capsize"],
            elinewidth=cfg["err_lw"],
            color=cfg["mean_color"],
            zorder=5,
        )
        ax.errorbar(
            [xb],
            [m_b],
            yerr=[s_b],
            fmt="o",
            markersize=cfg["mean_marker_size"],
            capsize=cfg["err_capsize"],
            elinewidth=cfg["err_lw"],
            color=cfg["mean_color"],
            zorder=5,
        )

        summary_rows.extend(
            [
                {"panel": panel_name, "axis": xtick, "group": labels[0], "n": n_a, "mean": m_a, "sd": s_a},
                {"panel": panel_name, "axis": xtick, "group": labels[1], "n": n_b, "mean": m_b, "sd": s_b},
            ]
        )

    ax.set_xticks(pos)
    ax.set_xticklabels([row[2] for row in series])
    ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"])
    if show_ylabel:
        ax.set_ylabel(cfg["ylabel"], fontsize=cfg["label_size"])
    ax.tick_params(axis="both", which="major", width=cfg["tick_lw"], length=cfg["tick_len"], labelsize=cfg["tick_size"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(cfg["spine_lw"])
    ax.spines["bottom"].set_linewidth(cfg["spine_lw"])
    if cfg["ylim"] is not None:
        ax.set_ylim(cfg["ylim"])
    if title:
        ax.set_title(title, fontsize=cfg["title_size"])
    ax.legend(
        loc=cfg["legend_loc"],
        bbox_to_anchor=cfg["legend_bbox"],
        frameon=cfg["legend_frame"],
        fontsize=cfg["legend_size"],
        ncol=cfg["legend_ncol"],
        markerscale=cfg["legend_markerscale"],
    )
    return summary_rows


def plot_axes_transitions(
    df,
    transitions,
    third_axis="c",
    third_label="h=2*c",
    sort_axes=True,
    style=None,
):
    cfg = paired_style(**(style or {}))
    series = _axes_series(third_axis, third_label)
    transitions = list(transitions)
    if not transitions:
        raise ValueError("transitions must not be empty.")

    with plt.rc_context(_rc_params(cfg)):
        fig, axes = plt.subplots(
            1,
            len(transitions),
            figsize=cfg["figsize"],
            sharey=cfg["sharey"],
            squeeze=False,
        )
        axes = axes.ravel()
        rng = np.random.default_rng(cfg["seed"])
        summary_rows = []

        for idx, (ax, transition) in enumerate(zip(axes, transitions)):
            pair = build_pairs(df, transition["cond_a"], transition["cond_b"], sort_axes=sort_axes)
            labels = transition.get("labels", ("Control", transition.get("name", "Shock")))
            colors = transition.get("colors", (cfg["color_a"], cfg["color_b"]))
            title = transition.get("title")
            panel_name = transition.get("name", title or f"panel_{idx+1}")
            summary_rows.extend(
                _plot_axes_panel(
                    ax=ax,
                    pair=pair,
                    series=series,
                    labels=labels,
                    colors=colors,
                    cfg=cfg,
                    rng=rng,
                    panel_name=panel_name,
                    title=title,
                    show_ylabel=(idx == 0 or not cfg["sharey"]),
                )
            )

        fig.subplots_adjust(wspace=cfg["wspace"])
        fig.tight_layout()
    return fig, axes, pd.DataFrame(summary_rows)


def _stack_oblateness_series(results, source_key, axis_keys):
    rows = []
    for res in results:
        ob = np.asarray(res["oblateness"], float)
        for key in axis_keys:
            ratio = np.asarray(res[source_key][key], float)
            m = np.isfinite(ob) & np.isfinite(ratio) & (ratio > 0)
            if np.any(m):
                rows.append(
                    (
                        ob[m],
                        ratio[m],
                        np.full(np.sum(m), res["name"], object),
                        np.full(np.sum(m), key, object),
                    )
                )
    if not rows:
        raise ValueError("No finite positive points to plot.")
    return (
        np.concatenate([r[0] for r in rows]),
        np.concatenate([r[1] for r in rows]),
        np.concatenate([r[2] for r in rows]),
        np.concatenate([r[3] for r in rows]),
    )


def _plot_oblateness_log(results, source_key, axis_keys, axis_labels, ylabel, markers, style=None):
    cfg = log_style(**(style or {}))
    ob_all, ratio_all, cond_all, axis_all = _stack_oblateness_series(results, source_key, axis_keys)

    ylog = np.log10(ratio_all)
    mfit = np.isfinite(ob_all) & np.isfinite(ylog)
    x_fit = ob_all[mfit]
    y_fit = ylog[mfit]
    if x_fit.size >= 2:
        slope, intercept = np.polyfit(x_fit, y_fit, deg=1)
        xgrid = np.linspace(np.min(x_fit), np.max(x_fit), 200)
        ygrid = 10 ** (intercept + slope * xgrid)
    else:
        slope = np.nan
        intercept = np.nan
        xgrid = np.array([])
        ygrid = np.array([])

    rho, p, n = spearmanr_approx(x_fit, y_fit)
    fit_text = "Fit unavailable" if np.isnan(rho) else f"Fit: rho={rho:.2f}, p={p:.2g}"

    with plt.rc_context(_rc_params(cfg, with_minor=True)):
        fig, ax = plt.subplots(figsize=cfg["figsize"])
        fig.subplots_adjust(left=cfg["left"], right=cfg["right"], bottom=cfg["bottom"], top=cfg["top"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(cfg["spine_lw"])
        ax.spines["bottom"].set_linewidth(cfg["spine_lw"])

        for cond in [res["name"] for res in results]:
            for key in axis_keys:
                m = (cond_all == cond) & (axis_all == key)
                if np.any(m):
                    ax.scatter(
                        ob_all[m],
                        ratio_all[m],
                        s=cfg["marker_size"],
                        alpha=cfg["alpha"],
                        c=_condition_color(cond, cfg),
                        marker=markers[key],
                        edgecolors=cfg["edgecolor"],
                        linewidths=cfg["edgewidth"],
                        zorder=2,
                    )

        if xgrid.size:
            ax.plot(xgrid, ygrid, lw=cfg["fit_lw"], color=cfg["fit_color"], zorder=3)

        ax.set_xlabel("Oblateness", fontsize=cfg["label_size"])
        ax.set_ylabel(ylabel, fontsize=cfg["label_size"])
        ax.tick_params(axis="both", which="major", labelsize=cfg["tick_size"])
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(cfg["y_ticks"])
        ax.yaxis.set_major_formatter(_log_tick_formatter(cfg["y_ticks"]))

        if cfg["y_lim"] is not None:
            ax.set_ylim(cfg["y_lim"])
        else:
            ymin = min(cfg["y_ticks"][0], np.nanmin(ratio_all) * 0.85)
            ymax = max(cfg["y_ticks"][-1], np.nanmax(ratio_all) * 1.15)
            ax.set_ylim(max(ymin, 1e-4), ymax)

        shape_handles = [
            Line2D(
                [0],
                [0],
                marker=markers[key],
                linestyle="None",
                color="0.2",
                markerfacecolor="0.2",
                markersize=cfg["legend_marker_size"],
                label=axis_labels[key],
            )
            for key in axis_keys
        ]
        leg1 = ax.legend(
            handles=shape_handles,
            frameon=False,
            fontsize=cfg["legend_size"],
            loc=cfg["legend_shape_loc"],
            bbox_to_anchor=cfg["legend_shape_anchor"],
            borderaxespad=0.0,
        )
        ax.add_artist(leg1)

        cond_handles = []
        for cond in ["hypo", "hyper"]:
            cond_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    color=_condition_color(cond, cfg),
                    markerfacecolor=_condition_color(cond, cfg),
                    markersize=cfg["legend_marker_size"],
                    label=cond.capitalize(),
                )
            )
        leg2 = ax.legend(
            handles=cond_handles,
            frameon=False,
            fontsize=cfg["legend_size"],
            loc=cfg["legend_cond_loc"],
            bbox_to_anchor=cfg["legend_cond_anchor"],
            borderaxespad=0.0,
        )
        ax.add_artist(leg2)

        leg3 = ax.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color=cfg["fit_color"],
                    lw=cfg["fit_lw"] if cfg["legend_fit_lw"] is None else cfg["legend_fit_lw"],
                    label=fit_text,
                )
            ],
            frameon=False,
            fontsize=cfg["legend_size"],
            loc=cfg["legend_fit_loc"],
            bbox_to_anchor=cfg["legend_fit_anchor"],
            borderaxespad=0.0,
        )
        ax.add_artist(leg3)
        fig.tight_layout()

    stats = {"rho": rho, "p": p, "n": n, "slope": slope, "intercept": intercept}
    return fig, ax, stats


def plot_sigma_vs_oblateness(results, style=None):
    return _plot_oblateness_log(
        results=results,
        source_key="sigma_ratio",
        axis_keys=("r1", "r2"),
        axis_labels={"r1": r"$\sigma_z/\sigma_x$", "r2": r"$\sigma_z/\sigma_y$"},
        ylabel=r"$\sigma_z/\sigma_{x,y}$",
        markers={"r1": "o", "r2": "s"},
        style=style,
    )


def plot_q_vs_oblateness(results, style=None):
    return _plot_oblateness_log(
        results=results,
        source_key="q_ratio",
        axis_keys=("lx", "ly"),
        axis_labels={"lx": r"$Q_x/Q_z$", "ly": r"$Q_y/Q_z$"},
        ylabel=r"$Q_{x,y}/Q_z$",
        markers={"lx": "o", "ly": "s"},
        style=style,
    )


def plot_theoretical_vs_observed(results, source="pred_fit", style=None):
    cfg = parity_style(**(style or {}))
    pairs = []
    for res in results:
        for key in ["r1", "r2", "r3"]:
            pairs.append((res[source][key], res["obs"][key]))
    lo, hi = _parity_limits(pairs, cfg["pad"])

    with plt.rc_context(_rc_params(cfg)):
        fig, ax = plt.subplots(figsize=cfg["figsize"])
        fig.subplots_adjust(left=cfg["left"], right=cfg["right"], bottom=cfg["bottom"], top=cfg["top"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(cfg["spine_lw"])
        ax.spines["bottom"].set_linewidth(cfg["spine_lw"])

        xlim = cfg["xlim"] or (lo, hi)
        ylim = cfg["ylim"] or (lo, hi)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if cfg["equal"]:
            ax.set_aspect("equal", adjustable="box")

        ax.plot([lo, hi], [lo, hi], color=cfg["identity_color"], lw=cfg["identity_lw"], zorder=1)

        marker_map = {"r1": cfg["marker_r1"], "r2": cfg["marker_r2"], "r3": cfg["marker_r3"]}
        for res in results:
            color = _condition_color(res["name"], cfg)
            for key in ["r1", "r2", "r3"]:
                x = np.asarray(res[source][key], float)
                y = np.asarray(res["obs"][key], float)
                m = np.isfinite(x) & np.isfinite(y)
                if np.any(m):
                    ax.scatter(
                        x[m],
                        y[m],
                        s=cfg["marker_size"],
                        alpha=cfg["alpha"],
                        marker=marker_map[key],
                        c=color,
                        edgecolors=cfg["edgecolor"],
                        linewidths=cfg["edgewidth"],
                        zorder=2,
                    )

        ax.set_xlabel(cfg["xlabel"], fontsize=cfg["label_size"])
        ax.set_ylabel(cfg["ylabel"], fontsize=cfg["label_size"])
        ax.tick_params(axis="both", which="major", labelsize=cfg["tick_size"])

        axis_handles = [
            Line2D([0], [0], marker=cfg["marker_r1"], linestyle="None", color="0.2", markerfacecolor="0.2", markersize=cfg["legend_marker_size"], label="a"),
            Line2D([0], [0], marker=cfg["marker_r2"], linestyle="None", color="0.2", markerfacecolor="0.2", markersize=cfg["legend_marker_size"], label="b"),
            Line2D([0], [0], marker=cfg["marker_r3"], linestyle="None", color="0.2", markerfacecolor="0.2", markersize=cfg["legend_marker_size"], label="c"),
            Line2D([0], [0], marker="o", linestyle="None", color=cfg["color_hypo"], markerfacecolor=cfg["color_hypo"], markersize=cfg["legend_marker_size"], label="Hypo"),
            Line2D([0], [0], marker="o", linestyle="None", color=cfg["color_hyper"], markerfacecolor=cfg["color_hyper"], markersize=cfg["legend_marker_size"], label="Hyper"),
        ]
        ax.legend(
            handles=axis_handles,
            ncol=cfg["legend_ncol"],
            frameon=False,
            fontsize=cfg["legend_size"],
            loc=cfg["legend_loc"],
            handletextpad=cfg["legend_handletextpad"],
            columnspacing=cfg["legend_columnspacing"],
        )
        fig.tight_layout()

    return fig, ax


__all__ = [
    "build_pairs",
    "compute_transition",
    "compute_transitions",
    "guess_excel_file",
    "load_nucleus_table",
    "log_style",
    "paired_style",
    "parity_style",
    "plot_axes_by_condition",
    "plot_axes_transitions",
    "plot_q_vs_oblateness",
    "plot_sigma_vs_oblateness",
    "plot_theoretical_vs_observed",
    "spearmanr_approx",
    "standardize_columns",
]
