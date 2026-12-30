"""FPPI paper Figure 7, adapted from the author's camera-ready plotting code."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .plot import math_face, font_stack, save_figure, early_area

from matplotlib import ticker

WIDTH = 190.0  # Neurocomputing double-column width in mm
HEIGHT = 125.0
INK = "#23333A"
MUTED = "#4E6065"
GRID = "#D4DDDE"
EPOCHS = np.arange(1, 51)
FPPI = "frozen7_keep"
INIT = (FPPI, "gt_kd7", "gt_gt7")
ROUTING = ("warm7_keep", "direct", "cross")
ROUTING_WITH_REFERENCE = ROUTING + (FPPI,)
ARCHITECTURES = {"effv2": "EfficientNetV2", "mbv2": "MobileNetV2"}

# Both columns use the same style for each training condition.
STYLES = {
    "frozen7_keep": ("FPPI", "#227C81", "D"),
    "gt_kd7": ("GT+KD init.", "#B25C15", "s"),
    "gt_gt7": ("GT-only init.", "#4D536C", "^"),
    "warm7_keep": ("Warm-start", INK, "o"),
    "direct": ("Direct KD", "#945A86", "s"),
    "cross": ("Cross-head KD", "#34569A", "^"),
}
DASH = {
    "frozen7_keep": "-", "gt_kd7": (0, (4, 1.5)), "gt_gt7": (0, (1.4, 1.5)),
    "warm7_keep": (0, (4, 2)), "direct": (0, (1.5, 1.3)), "cross": "-",
}


def curve_style(panel, arm):
    label, color, marker = STYLES[arm]
    style = dict(label=label, color=color, marker=marker, ls=DASH[arm],
                 lw=1.42 if arm == FPPI else .90,
                 ms=3.1, mew=.75, mfc="white")
    if panel == "b":
        if arm == FPPI:
            style.update(label="FPPI Stage-2 (Reference)", lw=.86, alpha=.68, ms=2.8, mew=.6)
        elif arm == "direct":
            style.update(color="#82476F", lw=1.20, ls=(0, (2.5, 1.2)))
        else:
            style.update(lw=1.25)
    return style


def add_axes(fig, x, top, w, h, name):
    height = fig.get_figheight() * 25.4
    ax = fig.add_axes((x / WIDTH, 1 - (top + h) / height, w / WIDTH, h / height))
    ax.set_gid(name)
    return ax


def header(fig, x, top, letter, title):
    yn = 1 - top / (fig.get_figheight() * 25.4)
    fig.text(x / WIDTH, yn, letter, va="center", fontsize=10.9, weight="bold")
    fig.text((x + 5.5) / WIDTH, yn, title, va="center", fontsize=10.1, weight="semibold")


def legend_at(fig, xs, top, handles, columns, loc="center right",
              handlelength=2.4, columnspacing=1.2, fontsize=7.6):
    fig.legend(handles=handles, ncol=columns, loc=loc,
               bbox_to_anchor=(xs / WIDTH, 1 - top / (fig.get_figheight() * 25.4)),
               frameon=False, handlelength=handlelength, columnspacing=columnspacing,
               handletextpad=.45, borderaxespad=0, borderpad=0, fontsize=fontsize)


def curve_panel(fig, traces, panel, top, standalone=False):
    init = panel == "a"
    arms = INIT if init else ROUTING_WITH_REFERENCE
    title = "Initialization protocols" if init else "Continual distillation"
    header(fig, 4.0, top + 5.2, panel, title)
    method_keys = [Line2D([], [], **curve_style(panel, arm)) for arm in arms]
    if init:
        legend_at(fig, 186.0, top + 5.2, method_keys, 3, handlelength=2.5, columnspacing=1.3)
    else:
        legend_at(fig, 186.0, top + 5.2, method_keys, 4,
                  handlelength=2.1, columnspacing=1.0, fontsize=7.4)

    draw_column_titles = init or standalone
    for arch, left in (("effv2", 14.5), ("mbv2", 106.0)):
        ax = add_axes(fig, left, top + (15.2 if draw_column_titles else 9.8),
                      78.0, 31.5, f"panel-{panel}-{arch}")
        if draw_column_titles:
            ax.set_title(ARCHITECTURES[arch], fontsize=9.1, weight="semibold", pad=3.2)
        for i, arm in enumerate(arms):
            ax.plot(EPOCHS, traces[arch, arm].mean(axis=0),
                    markevery=(1 if arm == FPPI else 3 * i + 1, 11),
                    gid=f"{panel}-{arch}-{arm}-mean", **curve_style(panel, arm))
        ax.set(xlim=(.5, 50.7), xticks=[1, 10, 20, 30, 40, 50])
        if standalone or not init:
            ax.set_xlabel("Supervised epoch")
        if arch == "effv2":
            ax.set_ylabel(r"Validation $\mathrm{mAP}_{50–95}$", fontsize=8.6)
        ax.grid(axis="y")
        if init:
            ax.set(ylim=(.25, .70), yticks=[.3, .4, .5, .6, .7])
            ax.axvspan(1, 10, color="#EBF5F3", lw=0, zorder=0)
            paired = traces[arch, "frozen7_keep"][:, -1] - traces[arch, "gt_kd7"][:, -1]
            ax.text(.965, .276, "Epoch 50 · FPPI $-$ GT+KD", transform=ax.transAxes,
                    va="center", ha="right", color=MUTED, fontsize=7.0)
            ax.text(.965, .165, f"{100 * paired.mean():+.2f} pp", transform=ax.transAxes,
                    va="center", ha="right", color=INK, fontsize=8.4, weight="semibold")
        else:
            ax.set(ylim=(0, .66), yticks=[0, .2, .4, .5, .6])
            ax.axhline(.50, color="#788887", ls=(0, (1, 2.1)), lw=.85, zorder=1.65)


def paired_panel(fig, traces):
    header(fig, 4.0, 99.6, "c", "Early AULC · cross-head minus direct KD")
    seed_symbol = dict(marker="o", ls="none", mfc="white", mec=INK, mew=.9, ms=4.1)
    mean_symbol = dict(marker="D", ls="none", mfc=INK, mec="white", mew=.48, ms=5.8)
    legend_at(fig, 186.0, 99.6, [Line2D([], [], label="Seed", **seed_symbol),
                                 Line2D([], [], label="Mean", **mean_symbol)], 2,
              columnspacing=1.4)
    ax = add_axes(fig, 34.0, 103.8, 150.0, 9.0, "paired-routing-differences")
    ax.axvline(0, lw=.88, color=MUTED, zorder=1)
    xlim = (-.003, .0212)
    for arch, y in [("effv2", 1), ("mbv2", 0)]:
        paired = early_area(traces[arch, "cross"]) - early_area(traces[arch, "direct"])
        ax.hlines(y, *xlim, color=GRID, lw=.62, zorder=0)
        ax.plot(paired, y + np.array([.18, -.18, .18]), gid=f"{arch}-paired-seeds",
                **seed_symbol)
        ax.plot(paired.mean(), y, gid=f"{arch}-paired-mean", **mean_symbol)
    ax.set(xlim=xlim, ylim=(-.47, 1.47), yticks=[0, 1],
           yticklabels=["MobileNetV2", "EfficientNetV2"],
           xticks=[0, .005, .010, .015, .020], xlabel=r"Paired $\Delta\mathrm{AULC}$ (epochs 1–10)")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:+.3f}"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)


def render(traces, out, dpi):
    face = math_face()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": font_stack,
        "font.size": 7.8, "axes.labelsize": 8.4, "axes.labelpad": 2.5,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .48,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "svg.fonttype": "none",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
        "svg.hashsalt": "fppi-fig7-190mm", "path.simplify": False,
        "mathtext.fontset": "custom", "mathtext.rm": face,
        "mathtext.it": face, "mathtext.bf": face,
        "mathtext.default": "rm",
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    curve_panel(fig, traces, "a", top=0.5)
    curve_panel(fig, traces, "b", top=47.7)
    paired_panel(fig, traces)
    save_figure(fig, out, 7, dpi)
