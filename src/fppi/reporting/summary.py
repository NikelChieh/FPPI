"""Summarize FPPI done.json files without reading intermediate or historical results.

AP is stored on [0, 1]. TTA is in seconds. Empty cells are unobserved values.
Only groups and contrasts with exactly the three paired seeds are aggregated.
"""
from __future__ import annotations

import csv
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile, TemporaryDirectory

from fppi.core import ROOT, TEACHER, all_jobs, atomic, read
from . import paper


SEEDS = (1, 2, 3)
KEYS = ("dataset", "arch", "source", "arm")
SCORES = ("ap_ep0", "ap_ep1", "ap_ep10", "ap_ep50", "aulc_1_10")
TIMES = ("online_tta_s", "total_tta_s")


def _number(value, field, limit=float("inf")):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= limit:
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def _load(work, plan):
    records, generations = {}, {}
    known = {job["id"]: job for job in plan}
    if len(known) != len(plan):
        raise ValueError("Duplicate job id in plan")
    for path in sorted(work.glob("*/done.json")):
        row = read(path)
        jid = path.parent.name
        if row.get("smoke", False):
            raise ValueError(f"Smoke-test outputs are excluded from formal metrics: {path}")
        if jid not in known or row.get("job") != known[jid] or type(row["job"]["seed"]) is not int:
            raise ValueError(f"Unexpected or duplicated job identity at {path}")
        gen = row.get("generation")
        dataset = row["job"]["dataset"]
        if not isinstance(gen, str) or not gen.strip() or generations.get(dataset, gen) != gen:
            raise ValueError(f"Missing or inconsistent generation at {path}")
        generations[dataset] = gen
        if row["job"]["stage"] in ("S1", "S2"):
            _number(row.get("seconds"), jid + " seconds")
        records[jid] = row
    return records, generations


def _history(record):
    job = record["job"]
    first = 0 if job["dataset"] == "COCO" else 1
    raw = record.get("history")
    if not isinstance(raw, list) or len(raw) != 51 - first:
        raise ValueError(f"Expected epochs {first}..50 for {job['id']}")
    curve = {}
    for e, row in enumerate(raw, start=first):
        if type(row.get("epoch")) is not int or row["epoch"] != e:
            raise ValueError(f"Missing, duplicate or reordered epoch {e} in {job['id']}")
        _number(row["ap"], "ap", 1)
        _number(row["seconds"], "seconds")
        if e > first and row["seconds"] < curve[e-1]["seconds"]:
            raise ValueError(f"Supervised time went backwards in {job['id']}")
        for optional in ("ap50", "ap75"):
            if row.get(optional) is not None:
                _number(row[optional], optional, 1)
        curve[e] = row
    return curve


def _seed_row(job, curve, tau, prep):
    ap = {e: row["ap"] for e, row in curve.items()}
    hit = next((e for e in range(1, 51) if ap[e] >= tau), None)
    elapsed = curve[hit]["seconds"] if hit is not None else None
    return dict(
        **{k: job[k] for k in KEYS}, seed=job["seed"], job=job["id"], tau=tau,
        ap_ep0=ap.get(0), ap_ep1=ap[1], ap_ep10=ap[10], ap_ep50=ap[50],
        aulc_1_10=mean((ap[e] + ap[e+1])/2 for e in range(1, 10)),
        met_ep0=int(ap[0] >= tau) if 0 in ap else None, first_hit_epoch=hit,
        censor_epoch=50 if hit is None else None, prep_s=prep,
        online_tta_s=elapsed, total_tta_s=None if elapsed is None else elapsed + prep,
        s2_end_s=curve[50]["seconds"],
    )


def _group_row(key, seeds, curves):
    rows = [seeds[s] for s in SEEDS]
    tau = rows[0]["tau"]
    hit = next((e for e in range(1, 51)
                if mean(curves[r["job"]][e]["ap"] for r in rows) >= tau), None)
    result = dict(zip(KEYS, key))
    result.update(n=3, tau=tau, mean_curve_e2a=hit, hits=sum(r["first_hit_epoch"] is not None for r in rows),
                  met_ep0_count=sum(r["met_ep0"] for r in rows) if key[0] == "COCO" else None)
    for metric in SCORES + TIMES:
        values = [r[metric] for r in rows]
        if None not in values:
            result[metric + "_mean"] = mean(values)
            result[metric + "_sd"] = stdev(values)
    return result


def _pairs(complete):
    for dataset, arch, source in sorted({k[:3] for k in complete}):
        if dataset == "COCO":
            contrasts = ("B-A", "B-C", "D-E", "B-D", "B-C_default", "C_default-A", "C_default-C")
        elif source == "random":
            contrasts = (
                "frozen7_keep-warm7_keep", "frozen7_keep-joint7_common_keep",
                "frozen7_keep-C_default", "joint7_common_keep-joint7_update",
                "frozen7_keep-gt_kd7", "frozen7_keep-gt_gt7", "gt_kd7-gt_gt7",
                "cross-direct", "C_default-warm7_keep", "C_default-random7_matched_bn",
            )
        else:
            contrasts = ("B-A",)
        for label in contrasts:
            left, right = (complete.get((dataset, arch, source, a)) for a in label.split("-"))
            if not left or not right:
                continue
            for metric in SCORES:
                if metric == "ap_ep0" and dataset == "KITTI":
                    continue
                diff = [left[s][metric] - right[s][metric] for s in SEEDS]
                yield dict(dataset=dataset, arch=arch, source=source, contrast=label, metric=metric,
                           n=3, seed1=diff[0], seed2=diff[1], seed3=diff[2],
                           delta_mean=mean(diff), delta_sd=stdev(diff))


def _csv(out, name, columns, rows):
    with NamedTemporaryFile("w", dir=out, newline="", encoding="utf-8-sig", delete=False) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / name)


def _paper_report(out, records, detail, curves):
    """Build paper-layout tables only from new, fully observed KITTI runs."""
    runs, costs, ap50 = {}, {}, {}
    for seed_row in detail:
        jid = seed_row["job"]
        record = records[jid]
        job = record["job"]
        if job["priority"] != "KITTI_PAPER":
            continue
        if not seed_row["complete_timing"] or any(v.get("ap50") is None for v in curves[jid].values()):
            return None
        arm = paper.RANDOM if job["arm"] == "C_default" else job["arm"]
        key = job["arch"], arm, job["seed"]
        runs[key] = {e: (v["seconds"] / 60, v["ap"]) for e, v in curves[jid].items()}
        costs[key] = (seed_row["prep_s"] / 60, record["seconds"] / 60)
        for e, v in curves[jid].items():
            ap50[key, e] = v["ap50"]
    if len(runs) != len(paper.ARCHS) * len(paper.ARMS) * len(SEEDS):
        return None
    areas = paper.scores(runs)
    clocks = paper.wc.observations(runs, costs)
    target = out / "kitti_paper"
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        paper.paper_tables(staging, runs, ap50, areas, clocks)
        paper.paired_tables(staging, areas)
        paper.figure_tables(staging, runs, areas, clocks)
        target.mkdir(exist_ok=True)
        for file in sorted(staging.iterdir()):
            file.replace(target / file.name)
    return str(target)


def summarize(work: Path, out: Path):
    """Validate metadata and trajectories before replacing any reports."""
    work, out, plan = Path(work), Path(out), all_jobs()
    if not work.is_dir():
        raise FileNotFoundError(work)
    if out.resolve().is_relative_to((ROOT / "reproduction" / "reference").resolve()):
        raise ValueError("Reports cannot overwrite the archived KITTI inputs")
    records, generations = _load(work, plan)
    thresholds = {"KITTI": .50}
    if TEACHER["id"] in records:
        teacher = records[TEACHER["id"]]
        tau = _number(teacher["threshold"], "teacher threshold", .75)
        if tau <= 0 or ("ap" in teacher and not math.isclose(tau, .75*_number(teacher["ap"], "teacher AP", 1),
                                                            rel_tol=1e-12)):
            raise ValueError("Invalid or rounded teacher threshold")
        thresholds["COCO"] = tau
    groups, curves, detail, trajectory = defaultdict(dict), {}, [], []
    for job in plan:
        if job["stage"] != "S2":
            continue
        key = tuple(job[k] for k in KEYS)
        seeds = groups[key]
        jid, dep, s = job["id"], job["depends"], job["seed"]
        if jid not in records:
            continue
        if s not in SEEDS or s in seeds or (dep and dep not in records):
            raise ValueError(f"Unexpected seed or missing dependency for {jid}")
        if dep:
            entry = records[jid].get("phase1_sha256") or records[jid].get("entry", {}).get("upstream")
            if entry and entry != records[dep].get("checkpoint_sha256"):
                raise ValueError(f"Checkpoint dependency mismatch for {jid}")
        if job["dataset"] not in thresholds:
            raise ValueError("Missing COCO teacher threshold")
        curve = curves[jid] = _history(records[jid])
        prep = records[dep]["seconds"] if dep else 0.0
        seeds[s] = _seed_row(job, curve, thresholds[job["dataset"]], prep)
        row = seeds[s]
        gaps = bool(records[jid].get('timing_gaps'))
        prev_gaps = bool(dep and records[dep].get('timing_gaps'))
        row['complete_timing'] = int(not (gaps or prev_gaps))
        if gaps:
            row['online_tta_s'] = row['s2_end_s'] = None
        if prev_gaps:
            row['prep_s'] = None
        if gaps or prev_gaps:
            row['total_tta_s'] = None
        detail.append(seeds[s])
        for row in curve.values():
            trajectory.append(dict(job=jid, **dict(zip(KEYS, key)), seed=s,
                                   **{k: row.get(k) for k in ("epoch", "ap", "ap50", "ap75", "seconds")}))
    complete = {k: group for k, group in groups.items() if set(group) == set(SEEDS)}
    summary = [_group_row(k, group, curves) for k, group in complete.items()]
    paired = list(_pairs(complete))
    coverage = [dict(**dict(zip(KEYS, k)), n=len(group),
                     missing_seeds=" ".join(str(s) for s in SEEDS if s not in group)) for k, group in groups.items()]
    out.mkdir(parents=True, exist_ok=True)
    _csv(out, "coverage.csv", [*KEYS, "n", "missing_seeds"], coverage)
    _csv(out, "curves.csv", ["job", *KEYS, "seed", "epoch", "ap", "ap50", "ap75", "seconds"], trajectory)
    _csv(out, "seeds.csv", [*KEYS, "seed", "job", "tau", *SCORES, "met_ep0", "first_hit_epoch",
                            "censor_epoch", "complete_timing", "prep_s", *TIMES, "s2_end_s"], detail)
    _csv(out, "groups.csv", [*KEYS, "n", "tau", "mean_curve_e2a", "hits", "met_ep0_count",
                             *(m + suffix for m in SCORES + TIMES for suffix in ("_mean", "_sd"))], summary)
    _csv(out, "paired.csv", [*KEYS[:3], "contrast", "metric", "n", "seed1", "seed2", "seed3",
                             "delta_mean", "delta_sd"], paired)
    result = dict(generations=generations, completed_s2=len(detail), complete_groups=len(complete),
                kitti_paper=_paper_report(out, records, detail, curves),
                planned_groups=len(groups), paired_contrasts=sum(r["metric"] == "aulc_1_10" for r in paired),
                completed_s1_seconds=sum(r["seconds"] for r in records.values() if r["job"]["stage"] == "S1"),
                out=str(out))
    atomic(out / "summary.json", result)
    return result
