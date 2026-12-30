"""Exact paper comparison on the COCO 2017 Seed-1 benchmark runs.

Only sanitized run logs are read as inputs. Golden outputs are checked after
all Table 5, 4-arm summary, paired contrast, and Figure 9 values are recomputed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from . import wall_clock as wc

ARCHS = (("effv2", "EfficientNetV2-S"), ("mbv2", "MobileNetV2"))
ARMS = ("A", "B", "C_default", "C")
PAPER_ARMS = ("A", "B", "C_default")
CONTRASTS = (("B", "A"), ("B", "C_default"), ("C_default", "A"), ("C_default", "C"), ("B", "C"), ("C", "A"))
MANIFEST_SHA = "4a38a5c0c0f357cca6aa0f957642874f572cc033463f06c9d955543d4a3f9d65"
EPOCHS = range(1, 51)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write(path: Path, columns: list[str], values: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(values)


def load(coco_ref: Path):
    manifest = coco_ref / "manifest.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Archived COCO source manifest changed")
    records = {}
    for row in _rows(manifest):
        jid = row["id"]
        rel = row["source"]
        path = coco_ref / rel
        if jid in records or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Duplicate or altered COCO archive record: {rel}")
        data = json.loads(path.read_text(encoding="utf-8"))
        job = data["job"]
        if job["id"] != jid or job["dataset"] != "COCO":
            raise ValueError(f"Unexpected COCO job identity in {rel}")
        if data.get("smoke", False):
            raise ValueError(f"Smoke-test output rejected from formal COCO archive: {rel}")
        stage = row["stage"]
        if stage == "eval":
            if not math.isclose(data["threshold"], 0.75 * data["ap"], rel_tol=0, abs_tol=1e-12):
                raise ValueError("Invalid COCO teacher threshold")
        else:
            expected_epochs = 30 if stage == "S1" else 50
            expected_steps = 221790 if stage == "S1" else 97649
            first_epoch = 1 if stage == "S1" else 0
            if (job["seed"] != 1 or job["stage"] != stage or job["epochs"] != expected_epochs
                    or data["optimizer_steps"] != expected_steps):
                raise ValueError(f"Invalid schedule in {rel}")
            hist = data["history"]
            if [r["epoch"] for r in hist] != list(range(first_epoch, expected_epochs + 1)):
                raise ValueError(f"Discontinuous epochs in {rel}")
            prev_t = -1.0
            for r in hist:
                sec = float(r["seconds"])
                if not (sec > prev_t and math.isfinite(sec)):
                    raise ValueError(f"Non-monotonic seconds in {rel}")
                if stage == "S2":
                    for k in ("ap", "ap50", "ap75"):
                        val = float(r[k])
                        if not (0.0 <= val <= 1.0 and math.isfinite(val)):
                            raise ValueError(f"Invalid {k} in {rel}")
                prev_t = sec
        records[jid] = data
    if len(records) != 15 or "COCO_teacher" not in records:
        raise ValueError("Expected 15 archived COCO records (1 teacher + 14 stage runs)")
    return records["COCO_teacher"], records


def _summarize_arm(arch: str, name: str, arm: str, s1: dict | None, s2: dict, tau: float) -> dict[str, object]:
    h = {int(r["epoch"]): r for r in s2["history"]}
    ap = {e: float(h[e]["ap"]) for e in range(0, 51)}
    hit = next((e for e in EPOCHS if ap[e] >= tau), None)
    best = max(EPOCHS, key=ap.__getitem__)
    prep = float(s1["seconds"]) if s1 is not None else 0.0
    online_s = float(h[hit]["seconds"]) if hit is not None else None
    total_s = (prep + online_s) if online_s is not None else None
    return {
        "dataset": "COCO",
        "arch": arch,
        "backbone": name,
        "arm": arm,
        "seed": 1,
        "ap_ep0": ap[0],
        "ap_ep1": ap[1],
        "ap_ep10": ap[10],
        "ap_ep50": ap[50],
        "aulc_1_10": sum((ap[e] + ap[e + 1]) / 2.0 for e in range(1, 10)) / 9.0,
        "ap50_last": float(h[50]["ap50"]),
        "ap75_last": float(h[50]["ap75"]),
        "ap_best": ap[best],
        "best_epoch": best,
        "tau": tau,
        "met_ep0": int(ap[0] >= tau),
        "first_hit_epoch": "" if hit is None else hit,
        "censor_epoch": 50 if hit is None else "",
        "prep_s": prep,
        "online_tta_s": "" if online_s is None else online_s,
        "total_tta_s": "" if total_s is None else total_s,
        "s2_end_s": float(h[50]["seconds"]),
        "_ap1_50": [ap[e] for e in EPOCHS],
        "_ap0": ap[0],
        "_ep1_ap50": float(h[1]["ap50"]),
    }


def _compare_pair(name: str, left: str, right: str, stats: dict) -> list[object]:
    a, b = stats[left], stats[right]
    diff = [x - y for x, y in zip(a["_ap1_50"], b["_ap1_50"])]
    deltas = [(a[k] - b[k]) * 100.0 for k in ("ap_ep1", "ap_ep10", "aulc_1_10", "ap_ep50")]
    rel = (a["aulc_1_10"] / b["aulc_1_10"] - 1.0) * 100.0
    first_low = next((i for i, d in enumerate(diff, 1) if d < 0), "")
    last_high = max((i for i, d in enumerate(diff, 1) if d > 0), default="")
    return [
        name, 1, left, right, *deltas, rel,
        sum(d > 0 for d in diff[:10]), sum(d > 0 for d in diff),
        first_low, last_high,
    ]


def coco_tables(out: Path, teacher: dict, records: dict):
    tau = float(teacher["threshold"])
    summary_rows, comp_rows, table5_rows, fig9_rows = [], [], [], []
    summary_cols = [
        "dataset", "arch", "backbone", "arm", "seed", "ap_ep0", "ap_ep1", "ap_ep10",
        "ap_ep50", "aulc_1_10", "ap50_last", "ap75_last", "ap_best", "best_epoch",
        "tau", "met_ep0", "first_hit_epoch", "censor_epoch", "prep_s",
        "online_tta_s", "total_tta_s", "s2_end_s",
    ]
    traces_for_fig = {}
    ep0_for_fig = {}

    b_paths = {records["EfficientNetV2_s1_B_S1"]["path"], records["MobileNetV2_s1_B_S1"]["path"]}
    if len(b_paths) != 1 or not next(iter(b_paths)):
        raise ValueError("COCO frozen teacher path digest mismatch across backbones")

    for arch, name in ARCHS:
        prefix = "EfficientNetV2_s1_" if arch == "effv2" else "MobileNetV2_s1_"
        per_arm = {}
        for arm in ARMS:
            s1_id = "" if arm == "A" else f"{prefix}{arm}_S1"
            s1 = None if arm == "A" else records[s1_id]
            s2 = records[f"{prefix}{arm}_S2"]
            if s2["job"]["arch"] != arch or s2["job"]["arm"] != arm or s2["job"]["depends"] != s1_id:
                raise ValueError(f"COCO S2 metadata or dependency mismatch for {arch} {arm}")
            if s1 is not None and (s1["job"]["arch"] != arch or s1["job"]["arm"] != arm or s1["job"]["depends"]):
                raise ValueError(f"COCO S1 metadata mismatch for {arch} {arm}")
            row = _summarize_arm(arch, name, arm, s1, s2, tau)
            per_arm[arm] = row
            summary_rows.append([row[c] for c in summary_cols])

        ref_aulc = per_arm["A"]["aulc_1_10"]
        for arm in PAPER_ARMS:
            row = per_arm[arm]
            ep0_for_fig[(name, arm)] = row["_ap0"]
            traces_for_fig[(name, arm)] = row["_ap1_50"]
            ep0_fmt = "<0.0001" if row["ap_ep0"] < 0.0001 else f"{row['ap_ep0']:.4f}"
            delta_fmt = "Reference" if arm == "A" else f"{row['aulc_1_10'] - ref_aulc:+.4f}"
            hit = str(row["first_hit_epoch"]) + ("*" if row["met_ep0"] else "")
            table5_rows.append([
                arch, arm, ep0_fmt, f"{row['_ep1_ap50']:.4f}", f"{row['ap_ep1']:.4f}",
                f"{row['aulc_1_10']:.4f}", delta_fmt, hit,
                f"{row['ap50_last']:.4f}", f"{row['ap_ep50']:.4f}",
            ])
            fig9_rows.append([name, arm, 0, row["_ap0"], row["_ap0"] - per_arm["A"]["_ap0"]])
            for e, y, ya in zip(EPOCHS, row["_ap1_50"], per_arm["A"]["_ap1_50"]):
                fig9_rows.append([name, arm, e, y, y - ya])

        for left, right in CONTRASTS:
            comp_rows.append(_compare_pair(name, left, right, per_arm))

    _write(out / "table5.csv",
           ["arch", "arm", "ep0_ap", "ep1_ap50", "ep1_ap", "aulc", "delta_aulc", "e2a", "ep50_ap50", "ep50_ap"],
           table5_rows)
    _write(out / "coco_summary.csv", summary_cols, summary_rows)
    _write(out / "coco_comparisons.csv",
           ["backbone", "seed", "left", "right", "ap_ep1_delta_pp", "ap_ep10_delta_pp",
            "aulc_1_10_delta_pp", "ap_ep50_delta_pp", "aulc_relative_pct",
            "wins_ep1_10", "wins_ep1_50", "first_lower_epoch", "last_higher_epoch"],
           comp_rows)
    _write(out / "figure9_curve_values.csv",
           ["backbone", "arm", "epoch", "mAP50_95", "delta_vs_warmstart"],
           fig9_rows)
    return ep0_for_fig, traces_for_fig, tau


def compare(out: Path, expected: Path) -> dict[str, int]:
    validated: dict[str, int] = {}
    for baseline in sorted(expected.glob("*.csv")):
        actual = _rows(out / baseline.name)
        target = _rows(baseline)
        if not target or len(target) != len(actual):
            raise ValueError(f"Unexpected row count in {baseline.name}")
        for index, (a, b) in enumerate(zip(actual, target), 2):
            if a.keys() != b.keys():
                raise ValueError(f"Header mismatch in {baseline.name}")
            for field in a:
                if a[field] == b[field]:
                    continue
                if baseline.name != "table5.csv":
                    try:
                        if math.isclose(float(a[field]), float(b[field]), rel_tol=0, abs_tol=1e-12):
                            continue
                    except ValueError:
                        pass
                raise ValueError(f"{baseline.name}:{index} {field}: {a[field]!r} != {b[field]!r}")
        validated[baseline.name] = len(actual)
    if len(validated) != 4:
        raise ValueError("Missing COCO validation tables")
    return validated
