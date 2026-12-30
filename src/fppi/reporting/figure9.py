"""FPPI paper Figure 9 (COCO 2017 key ablation), adapted to shared plotting helpers."""
from __future__ import annotations

from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from .plot import early_area, font_stack, math_face, save_figure

WIDTH = 190.0
HEIGHT = 134.0
INK = "#23333A"
MUTED = "#52646A"
GRID = "#CFD9DB"
TEAL = "#227C81"
PURPLE = "#74528B"

EPOCHS = np.arange(1, 51)
ARMS = ("A", "B", "C_default")
STYLES = {
    "A": dict(label="Warm-start", short="Warm-start", color=INK, ls=(0, (4, 2)), marker="o", lw=1.15),
    "B": dict(label="FPPI", short="FPPI", color=TEAL, ls="-", marker="D", lw=1.80),
    "C_default": dict(
        label="Random frozen / restore",
        short="Random / restore",
        color=PURPLE,
        ls=(0, (6, 2, 1, 2, 1, 2)),
        marker="s",
        lw=0.95,
    ),
}
ARCHS = (
    ("EfficientNetV2-S", "EfficientNetV2", "a", 17.5),
    ("MobileNetV2", "MobileNetV2", "b", 75.5),
)


def _inset_box(main, bounds, name):
    ax = main.inset_axes(bounds, zorder=7)
    ax.set_gid(name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], facecolor="white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set(color="#A1B8B9", linewidth=0.6)
    return ax


def _style_inset_axes(ax, yticks, ylabels):
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([STYLES[a]["short"] for a in ARMS], fontsize=6.3, color=MUTED)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6.3, color=MUTED)
    ax.tick_params(axis="x", length=0, pad=2.0)
    ax.tick_params(axis="y", length=1.8, width=0.5, pad=1.8)
    for sp_name, sp in ax.spines.items():
        if sp_name in ("top", "right"):
            sp.set_visible(False)
        else:
            sp.set(color="#8FA1A6", linewidth=0.55)


def _draw_stem_marker(ax, x, y_base, val, style, halo_s=130):
    ax.vlines(x, y_base, val, color=to_rgba(style["color"], 0.42), lw=1.6, zorder=1.5)
    ax.scatter(
        [x], [val], s=halo_s, facecolors=[to_rgba(style["color"], 0.13)],
        edgecolors=[to_rgba(style["color"], 0.58)], lw=0.60, clip_on=False, zorder=2.2,
    )
    ax.scatter(
        [x], [val], s=23, marker=style["marker"], facecolors="white",
        edgecolors=style["color"], linewidths=0.95, clip_on=False, zorder=3.2,
    )
    ax.scatter([x], [val], s=5.0, c=style["color"], edgecolors="none", clip_on=False, zorder=4.0)


def _draw_aulc_inset(main, traces, bb):
    frame = _inset_box(main, (0.205, 0.028, 0.405, 0.420), f"coco-{bb}-aulc-inset")
    frame.text(
        0.035, 0.895, "AULC, epochs 1\u201310", transform=frame.transAxes,
        fontsize=7.2, weight="semibold", va="center", color=MUTED,
    )
    ax = frame.inset_axes([0.135, 0.175, 0.815, 0.550], zorder=2)
    ax.set_gid(f"coco-{bb}-aulc-axes")
    ax.set(xlim=(-0.55, 2.55), ylim=(0.14, 0.455), facecolor="white")
    _style_inset_axes(ax, [0.2, 0.3, 0.4], ["0.2", "0.3", "0.4"])
    for y_g in (0.2, 0.3, 0.4):
        ax.hlines(y_g, -0.50, 2.50, color=GRID, lw=0.45, zorder=0)
    for x, arm in enumerate(ARMS):
        st = STYLES[arm]
        val = float(early_area(np.asarray([traces[(bb, arm)]]))[0])
        _draw_stem_marker(ax, x, 0.14, val, st)
        ax.text(
            x, val + 0.044, f"{val:.4f}", ha="center", va="bottom",
            fontsize=6.45, weight="semibold" if arm == "B" else "normal",
            color=TEAL if arm == "B" else INK, zorder=4.5,
        )


def _draw_epoch0_inset(main, ep0, bb, threshold):
    frame = _inset_box(main, (0.624, 0.028, 0.368, 0.420), f"coco-{bb}-ep0-inset")
    frame.text(
        0.038, 0.895, "Epoch 0 (before fine-tuning)", transform=frame.transAxes,
        fontsize=7.0, weight="semibold", va="center", color=MUTED,
    )
    ax = frame.inset_axes([0.145, 0.175, 0.805, 0.550], zorder=2)
    ax.set_gid(f"coco-{bb}-ep0-axes")
    ax.set(xlim=(-0.55, 2.55), ylim=(-0.085, 0.445), facecolor="white")
    _style_inset_axes(ax, [0.0, 0.28, 0.4], ["0", "0.28", "0.4"])
    for y_g in (0.0, 0.4):
        ax.hlines(y_g, -0.50, 2.50, color=GRID, lw=0.45, zorder=0)
    ax.hlines(threshold, -0.50, 2.50, color="#889A9D", lw=0.65, ls=(0, (2, 3)), zorder=0.9)
    for x, arm in enumerate(ARMS):
        st = STYLES[arm]
        val = float(ep0[(bb, arm)])
        _draw_stem_marker(ax, x, 0.0, val, st, halo_s=115)
        if val >= 0.0001:
            ax.text(
                x + 0.18, val, f"{val:.4f}", ha="left", va="center",
                fontsize=6.45, weight="semibold", color=TEAL, zorder=4.5,
            )
        else:
            ax.text(
                x, 0.072, "<0.0001", ha="center", va="bottom",
                fontsize=6.25, color=MUTED, zorder=4.5,
            )


def _draw_main_panel(ax, traces, bb, show_xlabel, threshold):
    ax.set(
        xlim=(1, 50), ylim=(0, 0.48), xticks=[1, 10, 20, 30, 40, 50],
        yticks=[0, 0.1, 0.2, 0.28, 0.4, 0.48],
    )
    ax.set_yticklabels(["0", "0.1", "0.2", "0.28", "0.4", "0.48"])
    ax.grid(axis="y")
    ax.set_ylabel(r"Validation $\mathrm{mAP}_{50–95}$", fontsize=8.6, labelpad=3.0)
    ax.tick_params(labelsize=7.6)
    ax.set_xlabel("Supervised epoch" if show_xlabel else "", fontsize=8.4, labelpad=2.6)
    ax.axvspan(1, 10, color="#EBF6F5", lw=0, zorder=0)
    ax.text(1.8, 0.440, "Epochs 1\u201310", color=MUTED, fontsize=8.0, va="center", ha="left", zorder=2)
    ax.axhline(threshold, color="#889A9D", lw=0.72, ls=(0, (2, 3)), zorder=0.9)

    for idx, arm in enumerate(("C_default", "A", "B")):
        st = STYLES[arm]
        y = np.asarray(traces[(bb, arm)], dtype=float)
        ax.plot(EPOCHS, y, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=3, gid=f"coco-{bb}-curve-{arm}")
        marks = slice(idx * 2, None, 10)
        ax.plot(
            EPOCHS[marks], y[marks], color=st["color"], ls="none", marker=st["marker"],
            ms=3.6, mfc="white", mew=0.9, clip_on=False, zorder=3.2, gid=f"coco-{bb}-marks-{arm}",
        )
        hit_idx = int(np.flatnonzero(y >= threshold)[0])
        ax.scatter(
            EPOCHS[hit_idx], y[hit_idx], marker=st["marker"], color=st["color"],
            s=26, edgecolor="white", lw=0.65, clip_on=False, zorder=4.2,
        )


def render(ep0, traces, threshold, out, dpi):
    face = math_face()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": font_stack,
        "font.size": 7.8, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#586B71", "axes.linewidth": 0.65,
        "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
        "axes.labelpad": 3.5, "grid.color": GRID, "grid.linewidth": 0.42,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "fppi-fig9-coco-puredata-190mm",
        "path.simplify": False, "axes.unicode_minus": False, "savefig.facecolor": "white",
        "mathtext.fontset": "custom", "mathtext.rm": face,
        "mathtext.it": face, "mathtext.bf": face, "mathtext.default": "rm",
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    keys = [
        Line2D(
            [], [], color=STYLES[a]["color"], ls=STYLES[a]["ls"], marker=STYLES[a]["marker"],
            ms=4.0, markerfacecolor="white", markeredgewidth=0.9, lw=STYLES[a]["lw"],
            label=STYLES[a]["label"],
        )
        for a in ARMS
    ]
    fig.legend(
        handles=keys, loc="center", bbox_to_anchor=(0.515, 1.0 - 5.6 / HEIGHT),
        ncol=3, frameon=False, fontsize=7.9, handlelength=2.2,
        handletextpad=0.45, columnspacing=2.2, borderaxespad=0,
    )
    for bb, arch_name, letter, top in ARCHS:
        fig.text(
            4.0 / WIDTH, 1.0 - (top - 5.0) / HEIGHT, f"({letter})  {arch_name}",
            va="center", weight="bold", fontsize=10.3, color=INK,
        )
        main = fig.add_axes([15.5 / WIDTH, 1.0 - (top + 46.5) / HEIGHT, 169.0 / WIDTH, 46.5 / HEIGHT])
        main.set_gid(f"coco-{bb}-main")
        _draw_main_panel(main, traces, bb, show_xlabel=(letter == "b"), threshold=threshold)
        _draw_aulc_inset(main, traces, bb)
        _draw_epoch0_inset(main, ep0, bb, threshold)
    save_figure(fig, out, 9, dpi)
