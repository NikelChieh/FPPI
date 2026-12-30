"""FPPI paper Figure 8, adapted from the author's camera-ready plotting code."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .plot import math_face, font_stack, save_figure

from math import isfinite
from matplotlib.patches import Patch
from .wall_clock import ARCHITECTURES, CONDITIONS

ARCH_NAMES = {"effv2": "EfficientNetV2", "mbv2": "MobileNetV2"}
WIDTH, HEIGHT = 190.0, 112.0  # mm at full double-column print size
OUTER_MARGIN = 4.0
# The end tick projects about 2 mm beyond its axes. Align header edges to the visible ink.
HEADER_LEFT, HEADER_RIGHT = OUTER_MARGIN + .09, WIDTH - OUTER_MARGIN - .09

# Top row: (a) EfficientNetV2 left, (b) MobileNetV2 right
TOP_Y, CURVE_H, STRIP_OFFSET, STRIP_H = 15.9, 24.0, 25.1, 8.6
PANEL_W = 78.0
PANEL_X = {"effv2": 14.5, "mbv2": 106.0}

# Bottom panel: (c) merged vertical stacked-bar comparison across 9 conditions
BAR_X, BAR_Y, BAR_W, BAR_H = 14.5, 71.7, 169.5, 28.0
GROUP_PT, CONDITION_PT, BACKBONE_TAG_PT = 7.1, 6.4, 6.0  # at 190.0 mm

MINUTE_TICKS = [0, 40, 80, 120, 160]
BAR_MINUTE_TICKS = [0, 40, 80, 120, 160, 200]
INK, MUTED, GRID = "#23333A", "#4E6065", "#D4DDDE"
TEAL = "#227C81"
# Four canonical Fig. 3 / Fig. 5b / Table 4 groups: No pre-alignment | Output matching without GT loss | GT-supervised init. | Continual distillation
GROUP_BREAKS = {1, 5, 7}
CURVES = {
    "warm": dict(label="Warm-start", color=INK, marker="o", mfc="white",
                 ls=(0, (4.7, 2.0)), lw=1.06),
    "online": dict(label="FPPI · cached start", color=TEAL, marker="D", mfc=TEAL,
                   ls="-", lw=1.36),
    "cumulative": dict(label="FPPI · including Stage 1", color=TEAL, marker="D",
                       mfc="white", ls=(0, (2.1, 1.6)), lw=1.02),
}
# Stagger Warm-start's sparse markers so its open circle never collides with FPPI's epoch-50 diamond.
MARKERS = {
    "warm": [0, 9, 20, 32, 43],
    "cumulative": [0, 12, 24, 36, 49],
    "online": [0, 12, 24, 36, 49],
}
SEGMENTS = {
    "Stage 1": dict(facecolor="#7895AB", edgecolor="#506D80"),
    "Stage 2 (GT only)": dict(facecolor="#CBD6DB", edgecolor="#889AA2"),
    "Stage 2 (GT + KD)": dict(facecolor="#F2F5F6", edgecolor="#71858F", hatch="////"),
}


def axes(fig, x, top, width, height, name):
    ax = fig.add_axes((x / WIDTH, 1 - (top + height) / HEIGHT,
                       width / WIDTH, height / HEIGHT))
    ax.set_gid(name)
    return ax


def text_mm(fig, x, y, text, **kwargs):
    fig.text(x / WIDTH, 1 - y / HEIGHT, text, va="center", **kwargs)


def add_top_header(fig):
    text_mm(fig, HEADER_LEFT, 5.65, "Wall-clock convergence", fontsize=10.1, weight="semibold")
    curves = [Line2D([], [], ms=3.1, mew=.7, **style) for style in CURVES.values()]
    fig.legend(handles=curves, loc="center right",
               bbox_to_anchor=(HEADER_RIGHT / WIDTH, 1 - 5.65 / HEIGHT),
               ncol=3, frameon=False, borderpad=0, borderaxespad=0,
               handletextpad=.42, handlelength=2.8, columnspacing=1.2,
               fontsize=7.2)
    fig.add_artist(Line2D([HEADER_LEFT / WIDTH, HEADER_RIGHT / WIDTH], [1 - 8.95 / HEIGHT] * 2,
                          transform=fig.transFigure, lw=.5, color=GRID))


def trajectories(fig, arch, row):
    ax = axes(fig, PANEL_X[arch], TOP_Y, PANEL_W, CURVE_H, arch + "-trajectories")
    ax.set(xlim=(0, 160), ylim=(0, .7))
    if arch == "effv2":
        ax.set_ylabel(r"Validation $\mathrm{mAP}_{50–95}$")
    ax.set_yticks([0, .2, .4, .5, .6, .7], ["0", "0.2", "0.4", "0.50", "0.6", "0.7"])
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    if row is None:
        ax.set_yticks([])
    else:
        for level in (.2, .4, .6):
            ax.axhline(level, color=GRID, lw=.44, zorder=.5)
        ax.axhline(.5, color="#7E8C8F", lw=.68, ls=(0, (1.4, 2.2)), zorder=1)
        for key in ("warm", "cumulative", "online"):
            t, accuracy = row["curves"][key]
            ax.plot(t, accuracy, markevery=MARKERS[key], ms=2.85, mew=.68,
                    **CURVES[key], gid=arch + "-mean-" + key)
    return ax


def first_hit_strip(fig, arch, row):
    strip = axes(fig, PANEL_X[arch], TOP_Y + STRIP_OFFSET, PANEL_W, STRIP_H, arch + "-first-hits")
    strip.set(xlim=(0, 160), ylim=(0, 1), yticks=[])
    strip.set_facecolor("#F3F7F7")
    strip.spines["left"].set_visible(False)
    strip.text(.981, .76, "Time to 0.50 (min)", transform=strip.transAxes, ha="right",
               va="center", fontsize=7.0, color=MUTED)
    strip.set_xlabel("Wall-clock time (min)")
    if row is None:
        strip.set_xticks([])
        return
    strip.set_xticks(MINUTE_TICKS)
    strip.axhline(.45, lw=.5, color="#B1C2C5", zorder=1)
    for key, minute in row["hits"].items():
        if not isfinite(minute):
            continue
        style = CURVES[key]
        strip.plot(minute, .45, ls="none", marker=style["marker"], color=style["color"],
                   mfc=style["mfc"], ms=4.0, mew=.82, gid=arch + "-hit-" + key)
        label_y = .17 if key == "warm" else .76
        strip.text(minute, label_y, f"{minute:.1f}", color=style["color"], ha="center",
                   va="center", fontsize=7.2, weight="semibold", gid=arch + "-value-" + key)


def duration_panel(fig, data, seed_label):
    text_mm(fig, HEADER_LEFT, 59.25, "c", fontsize=10.9, weight="bold")
    text_mm(fig, HEADER_LEFT + 5.3, 59.25, "Stage durations", fontsize=10.1, weight="semibold")
    segments = [Patch(label=label, lw=.55, **style) for label, style in SEGMENTS.items()]
    fig.legend(handles=segments, loc="center right",
               bbox_to_anchor=(HEADER_RIGHT / WIDTH, 1 - 59.25 / HEIGHT),
               ncol=3, frameon=False, borderpad=0, borderaxespad=0,
               handletextpad=.42, handlelength=1.45, columnspacing=1.1,
               fontsize=7.1)
    seed_handle = Line2D([], [], ls="none", marker="o", ms=2.4, mew=.42,
                         color=INK, mfc="white", mec=INK,
                         label=seed_label)
    fig.legend(handles=[seed_handle], loc="center right",
               bbox_to_anchor=((HEADER_RIGHT - 47.5) / WIDTH, 1 - 63.15 / HEIGHT),
               ncol=1, frameon=False, borderpad=0, borderaxespad=0,
               handletextpad=.35, handlelength=.8,
               fontsize=7.0)
    text_mm(fig, HEADER_RIGHT, 63.15, "E = EfficientNetV2     M = MobileNetV2",
            ha="right", fontsize=7.0, color=MUTED)
    fig.add_artist(Line2D([HEADER_LEFT / WIDTH, HEADER_RIGHT / WIDTH], [1 - 65.95 / HEIGHT] * 2,
                          transform=fig.transFigure, lw=.5, color=GRID))

    ax = axes(fig, BAR_X, BAR_Y, BAR_W, BAR_H, "stage-durations")
    ax.set(xlim=(-0.82, 10.10), ylim=(0, 200), ylabel="Recorded duration (min)")
    ax.set_yticks(BAR_MINUTE_TICKS)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    if data is not None:
        ax.grid(axis="y", color=GRID, lw=.44)
    else:
        ax.set_yticks([])

    x = 0.0
    separators = []
    centers = []
    dx = 0.20
    bar_w = 0.34
    for i, (arm, _, wrapped_label) in enumerate(CONDITIONS):
        if i in GROUP_BREAKS:
            x += 1.40
            separators.append(x - 0.70)
        elif i > 0:
            x += 1.0
        centers.append(x)

        # Sub-labels identifying left (E) and right (M) bars directly beneath the baseline.
        for arch, offset, tag in (("effv2", -dx, "E"), ("mbv2", dx, "M")):
            ax.text(x + offset, -0.045, tag, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=BACKBONE_TAG_PT, color=MUTED,
                    clip_on=False, gid=f"backbone-tag-{arm}-{arch}")
        ax.text(x, -0.145, wrapped_label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", linespacing=1.08,
                fontsize=CONDITION_PT, color=INK, clip_on=False,
                gid="condition-name-" + arm)

        if data is None:
            continue
        by_call = arm in ("direct", "cross")
        for arch, offset in (("effv2", -dx), ("mbv2", dx)):
            init, stage2, sd = data[arch]["bars"][arm]
            if init > 0:
                ax.bar(x + offset, init, width=bar_w, lw=.42, **SEGMENTS["Stage 1"],
                       gid=arch + "-" + arm + "-initialization", zorder=2)
            segment = "Stage 2 (GT + KD)" if by_call else "Stage 2 (GT only)"
            ax.bar(x + offset, stage2, bottom=init, width=bar_w, lw=.42, **SEGMENTS[segment],
                   gid=arch + "-" + arm + "-stage2", zorder=2)
            bar_x = x + offset
            ax.errorbar(bar_x, init + stage2, yerr=sd, fmt="none", ecolor=INK,
                        elinewidth=.55, capsize=1.35, capthick=.45, zorder=5)
            seeds = sorted(data[arch]["bar_details"][arm]["seed_totals"])
            for j, seed_total in enumerate(seeds):
                ax.plot(bar_x + (j - 1) * 0.068, seed_total, ls="none", marker="o",
                        ms=1.7, mew=.38, color=INK, mfc="white", mec=INK,
                        zorder=6, gid=f"{arch}-{arm}-seed-{j + 1}")

    for sep_x in separators:
        ax.plot([sep_x, sep_x], [-0.295, 1.0], transform=ax.get_xaxis_transform(),
                clip_on=False, ls=(0, (2.6, 2.0)), lw=.52, color="#9FB0B4", zorder=1)
    for first, last, x_pos, heading in (
        (0, 0, (-0.82 + separators[0]) / 2, "No pre-alignment"),
        (1, 4, (centers[1] + centers[4]) / 2, "Output matching without GT loss"),
        (5, 6, (centers[5] + centers[6]) / 2, "GT-supervised init."),
        (7, 8, (centers[7] + centers[8]) / 2, "Continual distillation"),
    ):
        ax.text(x_pos, 1.09, heading,
                transform=ax.get_xaxis_transform(), ha="center", va="center",
                fontsize=GROUP_PT, weight="semibold", color=INK,
                clip_on=False, gid=f"protocol-group-{first + 1}")


def build(data=None, seed_label="Individual seed $(𝑛 = 3)$"):
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    add_top_header(fig)
    for arch, letter in (("effv2", "a"), ("mbv2", "b")):
        row = None if data is None else data[arch]
        x0 = HEADER_LEFT if arch == "effv2" else 98.0
        text_mm(fig, x0, 12.4, letter, fontsize=10.9, weight="bold")
        text_mm(fig, x0 + 5.3, 12.4, ARCH_NAMES[arch], fontsize=9.1, weight="semibold")
        trajectories(fig, arch, row)
        first_hit_strip(fig, arch, row)
    duration_panel(fig, data, seed_label)
    return fig


def render(data, out, dpi):
    face = math_face()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": font_stack,
        "font.size": 7.4, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 7.8,
        "axes.labelpad": 2.5, "axes.edgecolor": MUTED, "axes.linewidth": .55,
        "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.1, "ytick.labelsize": 7.1,
        "xtick.major.size": 2.1, "ytick.major.size": 2.1, "xtick.major.width": .55,
        "ytick.major.width": .55, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "hatch.linewidth": .48, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "fppi-fig8-wallclock",
        "path.simplify": False, "axes.unicode_minus": False,
        "mathtext.fontset": "custom", "mathtext.rm": face,
        "mathtext.it": "STIXGeneral:italic", "mathtext.bf": face,
        "mathtext.default": "rm",
    })
    fig = build(data, seed_label=r"Individual seed $(\mathit{n} = 3)$")
    save_figure(fig, out, 8, dpi)
