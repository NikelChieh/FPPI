"""FPPI paper Figure 6, adapted from the author's camera-ready plotting code."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .plot import math_face, font_stack, save_figure, early_area

import matplotlib
from typing import NamedTuple
from matplotlib.colors import to_rgba
from matplotlib.ticker import FormatStrFormatter

ARCHS = {"effv2": "EfficientNetV2", "mbv2": "MobileNetV2"}
SEEDS = (1, 2, 3)
EPOCHS = np.arange(1, 51)
WARM = "warm7_keep"
FPPI = "frozen7_keep"
RESTORE = "joint7_common_keep"
RETAIN = "joint7_update"
RANDOM = "random7_default_bn"
INK = "#23333A"
MUTED = "#52646A"
GRID = "#CFD9DB"


class Style(NamedTuple):
    label: str
    color: str
    dash: object
    marker: str
    linewidth: float


STYLES = {
    WARM: Style("Warm-start", INK, (0, (4, 2)), "o", 1.15),
    FPPI: Style("FPPI", "#227C81", "-", "D", 1.8),
    RESTORE: Style("Joint / restore", "#263F88", (0, (4, 1.4, 1, 1.4)), "^", .90),
    RETAIN: Style("Joint / retain", "#B25C15", (0, (2.0, 1.25)), "v", .90),
    RANDOM: Style("Random frozen / restore", "#74528B", (0, (6, 2, 1, 2, 1, 2)), "s", .90),
}
BAND_ARMS = (WARM, FPPI)


def accuracy_panel(ax, traces, arch):
    ax.set(xlim=(1, 50), ylim=(0, .64), xticks=[1, 10, 20, 30, 40, 50],
           yticks=[0, .2, .4, .6, .64], xlabel="Supervised epoch", ylabel=r"Validation $\mathrm{mAP}_{50–95}$")
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.64"])
    ax.grid(axis="y")
    ax.axvspan(1, 10, color="#EBF6F5", lw=0, zorder=0)
    for index, arm in enumerate((RANDOM, RETAIN, RESTORE, WARM, FPPI)):
        values = traces[arch, arm]
        mean = values.mean(axis=0)
        style = STYLES[arm]
        if arm in BAND_ARMS:
            sd = values.std(axis=0, ddof=1)
            ax.fill_between(EPOCHS, mean - sd, mean + sd, color=style.color, alpha=.15,
                            lw=0, zorder=1, gid=f"{arch}-band-{arm}")
        ax.plot(EPOCHS, mean, color=style.color, ls=style.dash, lw=style.linewidth, zorder=3,
                gid=f"{arch}-absolute-{arm}")
        # Show the complete symbol at valid samples close to the bounds (notably FPPI at epoch 49).
        marks = slice(index * 2, None, 10)
        ax.plot(EPOCHS[marks], mean[marks], color=style.color, linestyle="none",
                marker=style.marker, ms=3.6, markerfacecolor="white", markeredgewidth=.9,
                clip_on=False, zorder=3.2, gid=f"{arch}-curve-marks-{arm}")
    ax.axhline(.5, color="#889A9D", lw=.7, ls=(0, (2, 3)), zorder=0.9)
    ax.text(.018, .842, "Epochs 1–10", transform=ax.transAxes, color=MUTED, fontsize=8.0)
    for arm in (FPPI, WARM):
        mean = traces[arch, arm].mean(axis=0)
        crossing = np.flatnonzero(mean >= .5)[0]
        epoch = EPOCHS[crossing]
        style = STYLES[arm]
        ax.scatter(epoch, mean[crossing], marker=style.marker, color=style.color, s=25,
                   edgecolor="white", lw=.65, zorder=4)


def inset_axes(main, bounds, name, xlim, ylim):
    ax = main.inset_axes(bounds, zorder=7)
    ax.set_gid(name)
    ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[], facecolor="white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set(color="#A1B8B9", linewidth=.6)
    return ax


def endpoint_panel(main, traces, arch):
    """Show paired epoch-50 mAP vertically across two categorical conditions."""
    lower = .613 if arch == "effv2" else .568
    span = .026
    ticks = [.615, .625, .635] if arch == "effv2" else [.570, .580, .590]
    frame = inset_axes(main, (.658, .028, .334, .445), f"{arch}-paired-endpoint",
                       (0, 1), (0, 1))
    frame.text(.035, .89, "Epoch 50", transform=frame.transAxes, fontsize=7.2,
               weight="semibold", va="center", color=MUTED)
    before, after = traces[arch, RESTORE][:, -1], traces[arch, FPPI][:, -1]
    delta = 100 * (after - before).mean()
    frame.text(.97, .89, rf"Mean $\Delta$ ${delta:+.2f}$ pp", ha="right",
               va="center", color=MUTED, fontsize=6.7, gid=f"{arch}-endpoint-difference")

    ax = frame.inset_axes([.23, .248, .715, .50], zorder=2)
    ax.set_gid(f"{arch}-paired-endpoint-axes")
    ax.set(xlim=(-.23, 1.23), ylim=(lower, lower + span), xticks=[0, 1],
           xticklabels=[STYLES[RESTORE].label, STYLES[FPPI].label], yticks=ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.tick_params(axis="both", labelsize=6.5, length=1.5, width=.5, pad=1.6)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)
    # Offset each seed identically at both conditions so nearby endpoints stay visible.
    offsets = np.array([0., -.055, .055])
    for seed, joint, fppi, offset in zip(SEEDS, before, after, offsets):
        ax.plot(np.array([0., 1.]) + offset, [joint, fppi], lw=.72, color=MUTED,
                zorder=2, gid=f"{arch}-endpoint-seed-{seed}")
    for x, arm, values in zip((0., 1.), (RESTORE, FPPI), (before, after)):
        style = STYLES[arm]
        ax.scatter(x + offsets, values, marker=style.marker, s=9., facecolors="white",
                   edgecolors=style.color, linewidths=.65, zorder=3, gid=f"{arch}-endpoint-points-{arm}")


SEED_RADIUS_PT = 1.9
SEED_STROKE_PT = .66
RIM_WIDTH_PT = .60
CENTER_DIAMETER_PT = 2.65


def absolute_panel(main, traces, arch):
    """Show the five conditions in legend order. Only y encodes an AULC value."""
    ax = inset_axes(main, (.205, .028, .440, .445), f"{arch}-absolute-aulc",
                    (-1.04, 4.57), (.080, .645))
    ax.text(.035, .90, "AULC, epochs 1–10", transform=ax.transAxes,
            fontsize=7.2, weight="semibold", va="center", color=MUTED)
    for y in (.20, .30, .40):
        ax.hlines(y, -.53, 4.48, color=GRID, lw=.46, zorder=0)
        ax.text(-.58, y, f"{y:.1f}", ha="right", va="center", color=MUTED, fontsize=6.6)
    scale = ax.get_window_extent().size * 72 / ax.figure.dpi
    pt_per_x, pt_per_y = scale / np.array([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())])
    for x, (arm, style) in enumerate(STYLES.items()):
        values = early_area(traces[arch, arm])
        mean = values.mean()
        dy = (values - mean) * pt_per_y
        extent = 8.25 + 1.65 * np.ptp(dy)
        dx = np.empty(len(SEEDS))
        dx[np.argsort(abs(dy), kind="stable")] = [-extent, extent, 3.90]
        # Set the seed glyphs to the same circumradius for the five marker shapes.
        # A circle has diameter 2r; square, diamond and triangle use sqrt(2)r.
        diameter = SEED_RADIUS_PT * (2 if style.marker == "o" else np.sqrt(2))
        # Measure the actual glyph outline, then add a small common printing margin.
        # Round markers have an analytic radius; the four polygonal markers have vertices.
        if style.marker == "o":
            outer_distance = np.max(np.hypot(dx, dy)) + SEED_RADIUS_PT
        else:
            marker = matplotlib.markers.MarkerStyle(style.marker)
            shape = marker.get_path().transformed(marker.get_transform()).vertices * diameter
            distances = np.column_stack((dx, dy))[:, None, :] + shape[None, :, :]
            outer_distance = np.linalg.norm(distances, axis=2).max()
        radius = outer_distance + SEED_STROKE_PT / 2 + .86 + RIM_WIDTH_PT / 2
        gid = f"absolute-aulc-{arch}-{arm}"
        ax.scatter([x], [mean], s=(2 * radius)**2, facecolors=[to_rgba(style.color, .14)],
                   edgecolors=[to_rgba(style.color, .62)], lw=RIM_WIDTH_PT,
                   zorder=2, gid=gid + "-halo")
        ax.scatter(x + dx / pt_per_x, values, s=diameter**2, marker=style.marker,
                   facecolors="white", edgecolors=style.color, lw=SEED_STROKE_PT,
                   joinstyle="round", zorder=3, gid=gid + "-seeds")
        ax.scatter([x], [mean], s=CENTER_DIAMETER_PT**2, c=style.color,
                   edgecolors="none", zorder=4, gid=gid + "-center")


def configure_style():
    face = math_face()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": font_stack,
        "font.size": 7.8, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#586B71", "axes.linewidth": .65,
        "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2, "axes.labelpad": 3.5, "grid.color": GRID, "grid.linewidth": .42,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "fppi-fig6-print-190mm",
        "path.simplify": False, "axes.unicode_minus": False, "savefig.facecolor": "white",
        "mathtext.fontset": "custom", "mathtext.rm": face,
        "mathtext.it": face, "mathtext.bf": face,
        "mathtext.default": "rm",
    })


def render(traces, out, dpi):
    configure_style()
    # Neurocomputing 190.0 mm double-column width with ~4.0 mm balanced margins.
    width, height = 190.0, 134.0
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    keys = [Line2D([], [], color=s.color, ls=s.dash, marker=s.marker, ms=4.0,
                   markerfacecolor="white", markeredgewidth=.9,
                   lw=s.linewidth, label=s.label)
            for s in STYLES.values()]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(.525, 1 - 5.6 / height),
               ncol=5, frameon=False, fontsize=7.9, handlelength=2.2,
               handletextpad=.42, columnspacing=1.65, borderaxespad=0)

    for arch, letter, top in (("effv2", "a", 17.5), ("mbv2", "b", 75.5)):
        fig.text(4.0 / width, 1 - (top - 5.0) / height, f"({letter})  {ARCHS[arch]}",
                 va="center", weight="bold", fontsize=10.3)
        main = fig.add_axes([15.5 / width, 1 - (top + 46.5) / height, 169.0 / width, 46.5 / height])
        main.set_gid(f"{arch}-accuracy")
        accuracy_panel(main, traces, arch)
        main.set_ylabel(r"Validation $\mathrm{mAP}_{50–95}$", fontsize=8.6, labelpad=3.0)
        main.tick_params(labelsize=7.6)
        main.set_xlabel("Supervised epoch" if letter == "b" else "", fontsize=8.4, labelpad=2.6)
        absolute_panel(main, traces, arch)
        endpoint_panel(main, traces, arch)

    save_figure(fig, out, 6, dpi)
