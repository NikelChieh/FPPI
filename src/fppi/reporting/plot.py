"""Plot only when requested. Numeric reproduction requires no plotting packages."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

font_stack = ["Arial", "Liberation Sans", "DejaVu Sans"]


def early_area(traces):
    return ((traces[:, :9] + traces[:, 1:10]) * 0.5).mean(axis=1)


def math_face():
    """Prefer Cambria Math where installed. Otherwise use Matplotlib's STIX."""
    # Matplotlib 3.11's Agg renderer drops some numeric glyphs with the
    # Windows Cambria TTC, including the endpoint deltas. Use bundled STIX.
    if tuple(map(int, matplotlib.__version__.split(".")[:2])) >= (3, 11):
        return "STIXGeneral"
    try:
        font_manager.findfont("Cambria Math", fallback_to_default=False)
        return "Cambria Math"
    except ValueError:
        pass

    if not os.environ.get("WINDIR"):
        return "STIXGeneral"
    ttc = Path(os.environ["WINDIR"]) / "Fonts" / "cambria.ttc"
    if not ttc.is_file():
        return "STIXGeneral"
    from fontTools.ttLib import TTCollection

    cache = Path(matplotlib.get_cachedir()) / f"CambriaMath-{ttc.stat().st_mtime_ns}.ttf"
    if not cache.is_file():
        # Use a local cache. Each worker publishes a complete font atomically.
        with TTCollection(ttc) as faces, TemporaryDirectory(dir=cache.parent) as temporary:
            face = next(f for f in faces.fonts if f["name"].getDebugName(6) == "CambriaMath")
            extracted = Path(temporary) / "CambriaMath.ttf"
            face.save(extracted)
            try:
                os.link(extracted, cache)
            except FileExistsError:
                pass
    font_manager.fontManager.addfont(cache)
    return "Cambria Math"


def save_figure(fig, out, number, dpi):
    path = out / f"Figure_{number}"
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None}, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None}, facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=dpi, facecolor="white")
    plt.close(fig)


def render(out, runs, wall_clock, dpi):
    import numpy as np
    from . import figure6, figure7, figure8

    traces = {(arch, arm): np.asarray([[runs[arch, arm, s][ep][1] for ep in range(1, 51)]
                                        for s in (1, 2, 3)]) for arch, arm, _ in runs}
    for module in (figure6, figure7, figure8):
        with matplotlib.rc_context():
            module.render(wall_clock if module is figure8 else traces, out, dpi)
