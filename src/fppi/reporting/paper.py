"""Exact paper comparison on the KITTI seven-class validation split.

Only CSV logs and stage timing records are inputs. Golden outputs are read for
comparison *after* all reported numbers are recomputed. No model loading.
"""
import csv
import hashlib
import math
from itertools import product
from statistics import mean, stdev

from . import wall_clock as wc

ARCHS, SEEDS, EPOCHS = wc.ARCHITECTURES, wc.SEEDS, wc.EPOCHS
ARMS = wc.JOB_ARMS + wc.CALL_ARMS
WARM, FPPI, RESTORE, RETAIN, RANDOM, GT_KD, GT, DIRECT, CROSS = ARMS
LABEL = {arm: name for arm, name, _ in wc.CONDITIONS}
PAIRS = {
    "S1": [(FPPI, WARM), (FPPI, RESTORE), (FPPI, RANDOM), (RESTORE, RETAIN)],
    "S2": [(FPPI, GT_KD), (FPPI, GT), (GT_KD, GT)],
    "S3": [(CROSS, DIRECT)],
}
# The archived KITTI times come from separate records, not the last CSV row.
MANIFEST_SHA = "67477fffc046231287642212e1de297ae50d6030ab937548df1da6325257a1af"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, columns, values):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(values)


def load(reference):
    manifest = reference / "manifest.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Archived KITTI source/timing manifest changed")
    runs, costs, ap50 = {}, {}, {}
    for row in rows(manifest):
        arch, arm, seed = key = row["arch"], row["arm"], int(row["seed"])
        file = reference / "runs" / arch / arm / f"seed{seed}.csv"
        if (key in runs or file.relative_to(reference).as_posix() != row["source"] or
                hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(f"Duplicate or changed KITTI source: {file}")
        a, b = float(row["s1_seconds"]) / 60, float(row["s2_seconds"]) / 60
        if (not 0 <= a < math.inf or not 0 < b < math.inf or
                (a == 0) != (arm in (WARM, DIRECT, CROSS))):
            raise ValueError(f"Invalid stage time for {key}")
        costs[key] = a, b
        records = rows(file)
        if [int(v["epoch"]) for v in records] != list(EPOCHS):
            raise ValueError(f"Expected 50 ordered epochs for {key}")
        runs[key] = {}
        previous = 0
        for epoch, v in enumerate(records, 1):
            seconds = float(v["time"])
            ap, ap_50 = float(v["metrics/mAP50-95(B)"]), float(v["metrics/mAP50(B)"])
            if not (previous < seconds < math.inf and 0 <= ap <= 1 and 0 <= ap_50 <= 1):
                raise ValueError(f"Invalid AP or time for {key} at epoch {epoch}")
            ap50[key, epoch] = ap_50
            runs[key][epoch] = (seconds / 60, ap)
            previous = seconds
    if set(runs) != set(product(ARCHS, ARMS, SEEDS)):
        raise ValueError("Expected 54 runs on two backbones, nine conditions and three seeds")
    return runs, costs, ap50


def scores(runs):
    return {k: mean((curve[e][1] + curve[e+1][1]) / 2 for e in range(1, 10))
            for k, curve in runs.items()}


def paired(areas, arch, left, right):
    return [areas[arch, left, s] - areas[arch, right, s] for s in SEEDS]


def paired_tables(out, areas):
    for name, contrasts in PAIRS.items():
        records = []
        for arch, (left, right) in product(ARCHS, contrasts):
            d = paired(areas, arch, left, right)
            records.append([name, arch, LABEL[left], LABEL[right], left, right, *d, mean(d), stdev(d)])
        write(out / f"{name}_paired_aulc.csv",
              "table architecture left right left_arm right_arm seed1_delta seed2_delta seed3_delta paired_mean paired_sample_sd",
              records)


def _minutes(t):
    return f"{t:.1f}" if math.isfinite(t) else "--"


def paper_tables(out, runs, ap50, areas, clocks):
    t3, t4, ts, seeds = [], [], [], []
    for arch, arm in product(ARCHS, ARMS):
        keys = [(arch, arm, s) for s in SEEDS]
        series = {ep: mean(runs[k][ep][1] for k in keys) for ep in EPOCHS}
        hit = next((ep for ep in EPOCHS if series[ep] >= wc.THRESHOLD), "--")
        start, end = f"{series[1]:.4f}", f"{series[50]:.4f}"
        area = f"{mean(areas[k] for k in keys):.4f}"
        a, b, _ = clocks[arch]["bars"][arm]
        detail = clocks[arch]["bar_details"][arm]
        if arm in ARMS[:5]:
            delta = "Reference" if arm == WARM else f"{mean(paired(areas, arch, arm, WARM)):+.4f}"
            t3.append([arch, arm, f"{mean(ap50[k, 1] for k in keys):.4f}", start,
                       area, delta, hit, f"{mean(ap50[k, 50] for k in keys):.4f}", end])
        t4.append([arch, arm, "30+50" if a else "0+50", start, area, hit, end])
        ts.append([arch, arm, _minutes(a), _minutes(b), f"{detail['reached_seeds']}/3",
                   _minutes(detail["online_hit_mean"]), _minutes(detail["cum_hit_mean"])])
        for index, k in enumerate(keys):
            seeds.append([*k, None, runs[k][1][1], runs[k][10][1], runs[k][50][1], areas[k],
                          detail["hit_epochs"][index],
                          *(t if math.isfinite(t) else None
                            for t in (detail["online_hits"][index], detail["cum_hits"][index]))])
    write(out / "table3.csv", "arch arm ep1_ap50 ep1_ap aulc delta_aulc e2a ep50_ap50 ep50_ap", t3)
    write(out / "table4.csv", "arch arm budget ep1_ap aulc e2a ep50_ap", t4)
    write(out / "tableS2.csv", "arch arm stage1_min stage2_min hit_rate online_tta_min total_tta_min", ts)
    write(out / "paper_seeds.csv",
          "arch arm seed ap_ep0 ap_ep1 ap_ep10 ap_ep50 aulc_1_10 first_hit_epoch online_tta_min total_tta_min", seeds)


def figure_tables(out, runs, areas, clocks):
    curves, absolute, endpoints = [], [], []
    for arch, arm in product(ARCHS, ARMS[:5]):
        keys = [(arch, arm, s) for s in SEEDS]
        vals = [areas[k] for k in keys]
        absolute.append([arch, arm, *vals, mean(vals), stdev(vals)])
        for ep in EPOCHS:
            points = [runs[k][ep][1] for k in keys]
            m, sd = mean(points), stdev(points)
            curves.append([arch, arm, ep, 3, m, sd, m-sd, m+sd, arm in (WARM, FPPI)])
    for arch, s in product(ARCHS, SEEDS):
        j, b = (runs[arch, arm, s][50][1] for arm in (RESTORE, FPPI))
        endpoints.append([arch, s, 50, j, b, 100*(b-j)])
    write(out / "figure6_curve_values.csv",
          "architecture arm epoch n mAP50_95_mean mAP50_95_sample_sd mean_minus_sd mean_plus_sd band_drawn", curves)
    write(out / "figure6_absolute_aulc.csv", "architecture condition seed1 seed2 seed3 mean sample_sd", absolute)
    write(out / "figure6_endpoint_pairs.csv",
          "architecture seed epoch joint_restore_mAP50_95 FPPI_mAP50_95 FPPI_minus_joint_restore_pp", endpoints)
    curves = []
    for panel, arms in (("a", (FPPI, GT_KD, GT)), ("b", (WARM, DIRECT, CROSS, FPPI))):
        for arch, arm, ep in product(ARCHS, arms, EPOCHS):
            samples = [runs[arch, arm, s][ep][1] for s in SEEDS]
            label = "FPPI Stage-2 (Reference)" if panel == "b" and arm == FPPI else LABEL[arm]
            curves.append([panel, arch, label, arm, ep, *samples, mean(samples)])
    write(out / "figure7_curve_values.csv",
          "panel architecture condition arm supervised_epoch seed1_mAP50_95 seed2_mAP50_95 seed3_mAP50_95 mean_mAP50_95",
          curves)
    wc.export_tables(out, clocks)


def compare(out, expected):
    """Check rounded table text exactly and unrounded companion CSVs to 1e-12."""
    validated = {}
    for baseline in sorted(expected.glob("*.csv")):
        actual = rows(out / baseline.name)
        target = rows(baseline)
        if not target or len(target) != len(actual):
            raise ValueError(f"Unexpected row count in {baseline.name}")
        for index, (a, b) in enumerate(zip(actual, target), 2):
            if a.keys() != b.keys():
                raise ValueError(f"Header mismatch in {baseline.name}")
            for field in a:
                if a[field] == b[field]:
                    continue
                if not baseline.name.startswith("table"):
                    try:
                        if math.isclose(float(a[field]), float(b[field]), rel_tol=0, abs_tol=1e-12):
                            continue
                    except ValueError:
                        pass
                raise ValueError(f"{baseline.name}:{index} {field}: {a[field]!r} != {b[field]!r}")
        validated[baseline.name] = len(actual)
    if len(validated) != 13:
        raise ValueError("Missing KITTI validation tables")
    return validated
