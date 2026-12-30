"""Public reporting entry points. No torch, CUDA, network or dataset required."""
from pathlib import Path
from tempfile import TemporaryDirectory

from fppi.core import ROOT, atomic

from . import coco_paper, paper
from .summary import summarize

__all__ = ["reproduce", "summarize"]


def reproduce(out, *, figures=False, dpi=180, dataset="all"):
    """Recompute archived KITTI and/or COCO paper results, then publish checked outputs."""
    if dataset not in ("all", "kitti", "coco"):
        raise ValueError(f"Unsupported dataset scope for reproduce: {dataset!r}")
    ref_kitti = (ROOT / "reproduction" / "reference").resolve()
    ref_coco = (ROOT / "reproduction" / "coco").resolve()
    out = Path(out).resolve()
    if out.is_relative_to(ref_kitti) or out.is_relative_to(ref_coco):
        raise ValueError("Reports cannot overwrite archived reproduction inputs")
    if not isinstance(dpi, int) or not 72 <= dpi <= 1200:
        raise ValueError("PNG dpi must be between 72 and 1200")

    include_kitti = dataset in ("all", "kitti")
    include_coco = dataset in ("all", "coco")

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        checked_rows: dict[str, int] = {}
        figs: list[int] = []
        result: dict[str, object] = {}

        if include_kitti:
            runs, costs, ap50 = paper.load(ref_kitti)
            areas = paper.scores(runs)
            clocks = paper.wc.observations(runs, costs)
            paper.paper_tables(stage, runs, ap50, areas, clocks)
            paper.paired_tables(stage, areas)
            paper.figure_tables(stage, runs, areas, clocks)
            checked_rows.update(paper.compare(stage, ref_kitti / "expected"))
            if figures:
                from .plot import render
                render(stage, runs, clocks, dpi)
                figs.extend([6, 7, 8])
            result.update(
                snapshot="KITTI 2026-12-24 v2",
                source_runs=len(runs),
                supervised_epochs=sum(len(r) for r in runs.values()),
                cached_online_savings_pct={a: r["online_savings"] for a, r in clocks.items()},
            )

        if include_coco:
            teacher, coco_runs = coco_paper.load(ref_coco)
            ep0, traces, threshold = coco_paper.coco_tables(stage, teacher, coco_runs)
            coco_checked = coco_paper.compare(stage, ref_coco / "expected")
            checked_rows.update(coco_checked)
            if figures:
                from .figure9 import render as render_fig9
                render_fig9(ep0, traces, threshold, stage, dpi)
                figs.append(9)
            result["coco"] = {
                "snapshot": "COCO 2017 Seed 1 (2026-12-26)",
                "source_records": len(coco_runs),
                "teacher_ap": teacher["ap"],
                "threshold": threshold,
                "checked_rows": coco_checked,
            }

        result.update(checked_rows=checked_rows, figures=figs, out=str(out))
        for file in sorted(stage.iterdir()):
            file.replace(out / file.name)
        atomic(out / "reproduction.json", result)
    return result
