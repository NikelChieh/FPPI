"""Plotting data for Figure 8 and per-seed time to target, in minutes."""
import csv
from math import isfinite, nan
from statistics import mean, stdev

ARCHITECTURES = ("effv2", "mbv2")
JOB_ARMS = (
    "warm7_keep", "frozen7_keep", "joint7_common_keep", "joint7_update",
    "random7_default_bn", "gt_kd7", "gt_gt7",
)
CALL_ARMS = ("direct", "cross")
SEEDS = (1, 2, 3)
EPOCHS = range(1, 51)
THRESHOLD = 0.50


ARCH_NAMES = {"effv2": "EfficientNetV2", "mbv2": "MobileNetV2"}
CONDITIONS = [
    ("warm7_keep", "Warm-start", "Warm-start"),
    ("frozen7_keep", "FPPI", "FPPI"),
    ("joint7_common_keep", "Joint / restore", "Joint / restore"),
    ("joint7_update", "Joint / retain", "Joint / retain"),
    ("random7_default_bn", "Random frozen / restore", "Random\nfrozen / restore"),
    ("gt_kd7", "GT+KD init.", "GT+KD init."),
    ("gt_gt7", "GT-only init.", "GT-only init."),
    ("direct", "Direct KD", "Direct KD"),
    ("cross", "Cross-head KD", "Cross-head KD"),
]


def trajectory(keys, runs, offsets):
    times, accuracies = [], []
    for epoch in EPOCHS:
        times.append(mean(runs[key][epoch][0] + offsets[key] for key in keys))
        accuracies.append(mean(runs[key][epoch][1] for key in keys))
    # A missing first hit must remain missing in the three-seed mean.
    first_hit_epochs = [
        next((epoch for epoch in EPOCHS if runs[key][epoch][1] >= THRESHOLD), None)
        for key in keys
    ]
    first_hits = [
        nan if hit_ep is None else runs[key][hit_ep][0] + offsets[key]
        for key, hit_ep in zip(keys, first_hit_epochs)
    ]
    return (times, accuracies), mean(first_hits), first_hit_epochs, first_hits


def observations(runs, costs):
    """Both inputs are in minutes. Check all seeds before estimating time to target."""
    result = {}
    for arch in ARCHITECTURES:
        bars, bar_details = {}, {}
        for arm in JOB_ARMS + CALL_ARMS:
            durations = [costs[arch, arm, seed] for seed in SEEDS]
            init, stage2 = zip(*durations)
            totals = [a + b for a, b in durations]
            hit_epochs = [
                next((epoch for epoch in EPOCHS if runs[arch, arm, seed][epoch][1] >= THRESHOLD), None)
                for seed in SEEDS
            ]
            online_hits = [
                nan if hit_ep is None else runs[arch, arm, seed][hit_ep][0]
                for seed, hit_ep in zip(SEEDS, hit_epochs)
            ]
            cum_hits = [
                nan if hit_ep is None else runs[arch, arm, seed][hit_ep][0] + costs[arch, arm, seed][0]
                for seed, hit_ep in zip(SEEDS, hit_epochs)
            ]
            reached = sum(hit_ep is not None for hit_ep in hit_epochs)
            all_reached = reached == len(SEEDS)
            bars[arm] = (mean(init), mean(stage2), stdev(totals))
            bar_details[arm] = {
                "timing_source": "call" if arm in CALL_ARMS else "job",
                "reached_seeds": reached,
                "seed_totals": totals,
                "hit_epochs": hit_epochs,
                "online_hits": online_hits,
                "cum_hits": cum_hits,
                "online_hit_mean": mean(online_hits) if all_reached else nan,
                "online_hit_sd": stdev(online_hits) if all_reached else nan,
                "cum_hit_mean": mean(cum_hits) if all_reached else nan,
                "cum_hit_sd": stdev(cum_hits) if all_reached else nan,
            }

        curves, hits, hit_details, curve_details = {}, {}, {}, {}
        for name, arm in (("warm", "warm7_keep"), ("online", "frozen7_keep"),
                          ("cumulative", "frozen7_keep")):
            keys = [(arch, arm, seed) for seed in SEEDS]
            offsets = {key: costs[key][0] if name == "cumulative" else 0. for key in keys}
            curves[name], hits[name], hit_eps, hit_mins = trajectory(keys, runs, offsets)
            hit_details[name] = {
                "arm": arm,
                "seed_epochs": hit_eps,
                "seed_minutes": hit_mins,
                "sample_sd": stdev(hit_mins) if all(isfinite(t) for t in hit_mins) else nan,
            }
            curve_details[name] = {
                "arm": arm,
                "seed_times": [[runs[k][ep][0] + offsets[k] for k in keys] for ep in EPOCHS],
                "seed_maps": [[runs[k][ep][1] for k in keys] for ep in EPOCHS],
            }

        warm_ep50 = curves["warm"][1][-1]
        cum_times, cum_maps = curves["cumulative"]
        crossover = next(((ep, t, m) for ep, (t, m) in zip(EPOCHS, zip(cum_times, cum_maps))
                          if m > warm_ep50), (None, None, None))
        result[arch] = {
            "curves": curves,
            "hits": hits,
            "bars": bars,
            "online_savings": 100 * (1 - hits["online"] / hits["warm"]) if hits["warm"] > 0 else nan,
            "bar_details": bar_details,
            "hit_details": hit_details,
            "curve_details": curve_details,
            "crossover": crossover,
        }
    return result


def export_tables(out_dir, data):
    """Write companion source-traceable CSV tables matching all plotted values."""
    panel_curve = {"effv2": "a", "mbv2": "b"}

    with (out_dir / "figure8_curve_values.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "panel", "architecture", "backbone", "series", "arm", "supervised_epoch", "n",
            "seed1_time_min", "seed2_time_min", "seed3_time_min", "mean_time_min",
            "seed1_mAP50_95", "seed2_mAP50_95", "seed3_mAP50_95", "mean_mAP50_95",
        ])
        for arch in ARCHITECTURES:
            row = data[arch]
            for key in ("warm", "online", "cumulative"):
                times, maps = row["curves"][key]
                detail = row["curve_details"][key]
                for ep, mt, mm, st, sm in zip(
                    EPOCHS, times, maps, detail["seed_times"], detail["seed_maps"]
                ):
                    writer.writerow([
                        panel_curve[arch], arch, ARCH_NAMES[arch], LABELS[key],
                        detail["arm"], ep, len(SEEDS), *st, mt, *sm, mm,
                    ])

    with (out_dir / "figure8_first_hits.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "panel", "architecture", "backbone", "series", "arm", "n",
            "seed1_hit_epoch", "seed2_hit_epoch", "seed3_hit_epoch",
            "seed1_hit_min", "seed2_hit_min", "seed3_hit_min",
            "mean_hit_min", "sample_sd_min",
            "online_time_reduction_pct_vs_warm",
            "cumulative_exceeds_warm_ep50_epoch", "cumulative_exceeds_warm_ep50_min",
        ])
        for arch in ARCHITECTURES:
            row = data[arch]
            cross_ep, cross_min, _ = row["crossover"]
            for key in ("warm", "online", "cumulative"):
                hd = row["hit_details"][key]
                savings = row["online_savings"] if key == "online" else None
                c_ep = cross_ep if key == "cumulative" else ""
                c_min = cross_min if key == "cumulative" else ""
                writer.writerow([v if not isinstance(v, float) or isfinite(v) else None for v in [
                    panel_curve[arch], arch, ARCH_NAMES[arch], LABELS[key],
                    hd["arm"], len(SEEDS), *hd["seed_epochs"], *hd["seed_minutes"],
                    row["hits"][key], hd["sample_sd"], savings, c_ep, c_min,
                ]])

    with (out_dir / "figure8_stage_durations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "panel", "architecture", "backbone", "order", "arm", "condition",
            "timing_source", "n", "reached_0_50_seeds",
            "stage1_mean_min", "stage2_mean_min", "total_mean_min", "total_sample_sd_min",
            "seed1_total_min", "seed2_total_min", "seed3_total_min",
            "online_hit_mean_min", "online_hit_sd_min", "cum_hit_mean_min", "cum_hit_sd_min",
        ])
        for arch in ARCHITECTURES:
            row = data[arch]
            for order, (arm, label, _) in enumerate(CONDITIONS, start=1):
                init, stage2, sd = row["bars"][arm]
                bd = row["bar_details"][arm]
                hit_cols = [
                    val if isfinite(val) else ""
                    for val in (
                        bd["online_hit_mean"], bd["online_hit_sd"],
                        bd["cum_hit_mean"], bd["cum_hit_sd"],
                    )
                ]
                writer.writerow([
                    "c", arch, ARCH_NAMES[arch], order, arm, label,
                    bd["timing_source"], len(SEEDS), bd["reached_seeds"],
                    init, stage2, init + stage2, sd, *bd["seed_totals"], *hit_cols,
                ])



LABELS = {"warm": "Warm-start", "online": "FPPI · cached start", "cumulative": "FPPI · including Stage 1"}
