#!/usr/bin/env python3
"""Additional-date/site evaluation of the handover penalty.

Calibration: OneWeb, Mila, 2026-10-15, seeds 2026--2030, Skyfield/SGP4.
Selection rule (defined after inspecting the alpha-sweep table and curve, not
preregistered): among the candidate alphas whose calibration mean Sat-HO is
below that of TEG-DP + BO, choose the one with the largest calibration mean
rate. The earlier rule (largest alpha with calibration mean rate >= the
Nearest+BO mean) is also computed and reported for comparison.
Evaluation: freeze alpha; seeds 2031--2035; next day; Mila and Nairobi;
both OneWeb and Iridium TLE geometries. No evaluation result is used to
select alpha.
"""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import numpy as np
import leo_sim as L
import published_style_baselines as PB
import real_geometry_experiments as E
import tle_geometry as TG

TRAIN_SEEDS = list(range(2026, 2031))
TEST_SEEDS = list(range(2031, 2036))
TEST_START = dt.datetime(2026, 10, 16, 12, 0, tzinfo=dt.timezone.utc)
TEST_SITES = {
    "Mila_next_day": (36.45, 6.26),
    "Nairobi_heldout_region": (-1.2921, 36.8219),
}
ALPHAS = list(E.ALPHAS)


def summary(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}


def bootstrap_ci(values, seed=20261016, n_boot=20000):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(lo), float(hi)]


def main():
    oneweb_cfg = E.CONSTELLATIONS["OneWeb"]
    oneweb_sats = TG.select_active(TG.read_tle(oneweb_cfg["file"]),
                                   tol=oneweb_cfg["tol"])
    calibration = {"Nearest + BO": [], "MVT + BO": [], "TEG-DP + BO": [],
                   **{f"alpha={a}": [] for a in ALPHAS}}
    for seed in TRAIN_SEEDS:
        world = E.make_world(oneweb_sats, oneweb_cfg["mask"], seed,
                             backend="skyfield", start=E.START)
        calibration["Nearest + BO"].append(E.metrics(
            L.run_policy(world, E.with_backoff(L.policy_nearest_visible))))
        calibration["MVT + BO"].append(E.metrics(
            L.run_policy(world, E.with_backoff(PB.policy_mvt))))
        calibration["TEG-DP + BO"].append(E.metrics(
            L.run_policy(world, E.with_backoff(PB.policy_teg))))
        for alpha in ALPHAS:
            calibration[f"alpha={alpha}"].append(E.metrics(
                L.run_policy(world, L.policy_proposed,
                             alpha=alpha, horizon=E.H_MAIN)))
    ref_rate = float(np.mean([x["rate"] for x in calibration["Nearest + BO"]]))
    OLD_GRID = [0, 2, 4, 10, 20, 50, 100]   # grid on which the earlier rule was defined
    feasible_old = [a for a in OLD_GRID
                    if np.mean([x["rate"] for x in calibration[f"alpha={a}"]]) >= ref_rate]
    earlier_alpha = max(feasible_old) if feasible_old else min(OLD_GRID)
    feasible_old_fine = [a for a in ALPHAS
                         if np.mean([x["rate"] for x in calibration[f"alpha={a}"]]) >= ref_rate]
    earlier_alpha_on_fine_grid = max(feasible_old_fine) if feasible_old_fine else min(ALPHAS)
    teg_ho = float(np.mean([x["sat_ho"] for x in calibration["TEG-DP + BO"]]))
    feasible = [a for a in ALPHAS
                if np.mean([x["sat_ho"] for x in calibration[f"alpha={a}"]]) < teg_ho]
    selected_alpha = max(feasible, key=lambda a: np.mean(
        [x["rate"] for x in calibration[f"alpha={a}"]])) if feasible else min(ALPHAS)
    assert selected_alpha == E.ALPHA_MAIN, (selected_alpha, E.ALPHA_MAIN)
    assert earlier_alpha == E.ALPHA_EARLIER, (earlier_alpha, E.ALPHA_EARLIER)

    out = {
        "protocol": {
            "backend": "Skyfield SGP4",
            "calibration_site": "Mila",
            "calibration_start_utc": E.START.isoformat(),
            "calibration_seeds": TRAIN_SEEDS,
            "test_start_utc": TEST_START.isoformat(),
            "test_seeds": TEST_SEEDS,
            "test_sites": {k: list(v) for k, v in TEST_SITES.items()},
            "alpha_candidates": ALPHAS,
            "selection_rule": "largest calibration mean rate among alphas whose calibration mean Sat-HO is below that of TEG-DP+BO (defined after inspecting the sweep table and curve; not preregistered)",
            "calibration_teg_dp_bo_mean_sat_ho": teg_ho,
            "earlier_rule": "largest alpha with calibration mean rate >= Nearest+BO calibration mean rate",
            "calibration_reference_mean_rate_mbps": ref_rate,
            "earlier_rule_alpha": earlier_alpha,
            "earlier_rule_alpha_if_applied_to_fine_grid": earlier_alpha_on_fine_grid,
            "selected_alpha": selected_alpha,
            "horizon": E.H_MAIN,
            "note": "The held-out set varies seeds, date and region, but uses the same downloaded TLE snapshot; it is not a full constellation/TLE external validation.",
        },
        "calibration": {},
        "heldout": {},
    }
    for name, runs in calibration.items():
        out["calibration"][name] = {
            key: summary([x[key] for x in runs])
            for key in ("rate", "p5", "sat_ho", "energy", "jain", "availability",
                        "unserved_runs_per_user", "mean_unserved_run_slots",
                        "max_unserved_run_slots", "post_outage_reassoc")
        }

    for constellation, cfg in E.CONSTELLATIONS.items():
        sats = TG.select_active(TG.read_tle(cfg["file"]), tol=cfg["tol"])
        out["heldout"][constellation] = {}
        for site, (lat, lon) in TEST_SITES.items():
            policies = {"Nearest + BO": [], "Max C/N0 + BO": [],
                        "MVT + BO": [], "TEG-DP + BO": [],
                        f"Proposed alpha={earlier_alpha}": [],
                        f"Proposed alpha={selected_alpha}": []}
            for seed in TEST_SEEDS:
                world = E.make_world(sats, cfg["mask"], seed,
                                     backend="skyfield", lat0=lat, lon0=lon,
                                     start=TEST_START)
                policies["Nearest + BO"].append(E.metrics(
                    L.run_policy(world, E.with_backoff(L.policy_nearest_visible))))
                policies["Max C/N0 + BO"].append(E.metrics(
                    L.run_policy(world, E.with_backoff(L.policy_max_cn0))))
                policies["MVT + BO"].append(E.metrics(
                    L.run_policy(world, E.with_backoff(PB.policy_mvt))))
                policies["TEG-DP + BO"].append(E.metrics(
                    L.run_policy(world, E.with_backoff(PB.policy_teg))))
                for a_ in (earlier_alpha, selected_alpha):
                    policies[f"Proposed alpha={a_}"].append(E.metrics(
                        L.run_policy(world, L.policy_proposed,
                                     alpha=a_, horizon=E.H_MAIN)))
            summarized = {}
            for policy, runs in policies.items():
                summarized[policy] = {
                    key: summary([x[key] for x in runs])
                    for key in ("rate", "p5", "sat_ho", "energy", "jain", "availability",
                                "unserved_runs_per_user", "mean_unserved_run_slots",
                                "max_unserved_run_slots", "post_outage_reassoc")
                }
            proposed_key = f"Proposed alpha={selected_alpha}"
            paired = {}
            for metric in ("rate", "p5", "sat_ho", "availability", "energy", "jain"):
                differences = [
                    p[metric] - n[metric]
                    for p, n in zip(policies[proposed_key], policies["Nearest + BO"])
                ]
                paired[metric] = summary(differences)
                paired[metric]["bootstrap_95_ci"] = bootstrap_ci(
                    differences, seed=20261016 + len(metric) + len(site))
            paired_teg = {}
            for metric in ("rate", "p5", "sat_ho", "availability", "energy", "jain"):
                differences = [
                    p[metric] - n[metric]
                    for p, n in zip(policies[proposed_key], policies["TEG-DP + BO"])
                ]
                paired_teg[metric] = summary(differences)
                paired_teg[metric]["bootstrap_95_ci"] = bootstrap_ci(
                    differences, seed=20261016 + len(metric) + len(site) + 7)
            earlier_key = f"Proposed alpha={earlier_alpha}"
            paired_early = {}
            for ref_name, tag in (("Nearest + BO", "nearest_bo"), ("TEG-DP + BO", "teg_dp_bo")):
                paired_early[tag] = {}
                for metric in ("rate", "p5", "sat_ho", "availability"):
                    differences = [p_[metric] - n_[metric] for p_, n_ in
                                   zip(policies[earlier_key], policies[ref_name])]
                    paired_early[tag][metric] = summary(differences)
                    paired_early[tag][metric]["bootstrap_95_ci"] = bootstrap_ci(
                        differences, seed=20261016 + len(metric) + len(site) + len(tag))
            out["heldout"][constellation][site] = {
                "policies": summarized,
                "paired_proposed_minus_nearest_bo": paired,
                "paired_proposed_minus_teg_dp_bo": paired_teg,
                "paired_earlier_alpha": paired_early,
            }

    Path("holdout_validation.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["Penalty calibration and additional-date/site evaluation (Skyfield/SGP4)",
             f"Selection criterion: {out['protocol']['selection_rule']}",
             f"Calibration TEG-DP+BO mean Sat-HO: {teg_ho:.1f}",
             f"Selected alpha: {selected_alpha}",
             f"Earlier rule (rate >= Nearest+BO, ref {ref_rate:.3f} Mbps) alpha on the original grid: {earlier_alpha}; "
             f"on the finer grid it would give {earlier_alpha_on_fine_grid}",
             f"Calibration seeds: {TRAIN_SEEDS}; evaluation seeds: {TEST_SEEDS}",
             f"Evaluation start: {TEST_START.isoformat()}; sites: {list(TEST_SITES)}",
             "Calibration means (rate, Sat-HO):"] + [
             f"  {k}: {np.mean([x['rate'] for x in v]):.2f}, {np.mean([x['sat_ho'] for x in v]):.1f}"
             for k, v in calibration.items()] + [
             "All statistics below are mean ± sample SD across five seeds.", ""]
    for constellation, sites in out["heldout"].items():
        lines.append(f"=== {constellation} ===")
        for site, data in sites.items():
            lines.append(f"-- {site} --")
            for policy, stats in data["policies"].items():
                lines.append(f"{policy}: rate {stats['rate']['mean']:.2f}±{stats['rate']['sd']:.2f} Mbps; "
                             f"Sat-HO {stats['sat_ho']['mean']:.1f}±{stats['sat_ho']['sd']:.1f}; "
                             f"availability {100*stats['availability']['mean']:.1f}±{100*stats['availability']['sd']:.1f}%; "
                             f"P5 {stats['p5']['mean']:.2f}±{stats['p5']['sd']:.2f} Mbps")
            d = data["paired_proposed_minus_nearest_bo"]
            rci = d["rate"]["bootstrap_95_ci"]
            hci = d["sat_ho"]["bootstrap_95_ci"]
            aci = d["availability"]["bootstrap_95_ci"]
            dt_ = data["paired_proposed_minus_teg_dp_bo"]
            tr, th = dt_["rate"]["bootstrap_95_ci"], dt_["sat_ho"]["bootstrap_95_ci"]
            lines.append(f"Paired Proposed−TEG-DP+BO: rate {dt_['rate']['mean']:+.2f} Mbps "
                         f"[{tr[0]:+.2f}, {tr[1]:+.2f}]; Sat-HO {dt_['sat_ho']['mean']:+.1f} "
                         f"[{th[0]:+.1f}, {th[1]:+.1f}]")
            for tag in ("nearest_bo", "teg_dp_bo"):
                e_ = data["paired_earlier_alpha"][tag]
                rc, hc = e_["rate"]["bootstrap_95_ci"], e_["sat_ho"]["bootstrap_95_ci"]
                lines.append(f"Paired alpha={earlier_alpha} minus {tag}: rate {e_['rate']['mean']:+.2f} "
                             f"[{rc[0]:+.2f}, {rc[1]:+.2f}]; Sat-HO {e_['sat_ho']['mean']:+.1f} "
                             f"[{hc[0]:+.1f}, {hc[1]:+.1f}]")
            lines.append(f"Paired Proposed−Nearest+BO: rate {d['rate']['mean']:+.2f} Mbps "
                         f"[{rci[0]:+.2f}, {rci[1]:+.2f}]; "
                         f"Sat-HO {d['sat_ho']['mean']:+.1f} [{hci[0]:+.1f}, {hci[1]:+.1f}]; "
                         f"availability {100*d['availability']['mean']:+.2f} pp "
                         f"[{100*aci[0]:+.2f}, {100*aci[1]:+.2f}]")
        lines.append("")
    Path("holdout_validation.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
