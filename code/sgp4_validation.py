#!/usr/bin/env python3
"""Paired J2-versus-SGP4 validation for the paper's TLE scenarios.

Run from the paper directory after installing Skyfield:
    python3 sgp4_validation.py

The same TLEs, user placements, fading seeds, radio model, policies and
simulation windows are used for both propagation backends. Results are
written to sgp4_validation.json and sgp4_validation.txt.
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

POLICIES = {
    "Nearest + BO": lambda w: L.run_policy(w, E.with_backoff(L.policy_nearest_visible)),
    "Maximum C/N0 + BO": lambda w: L.run_policy(w, E.with_backoff(L.policy_max_cn0)),
    "MVT + BO": lambda w: L.run_policy(w, E.with_backoff(PB.policy_mvt)),
    "TEG-DP + BO": lambda w: L.run_policy(w, E.with_backoff(PB.policy_teg)),
    "Proposed equal-share": lambda w: L.run_policy(
        w, E.proposed_equal_share, alpha=E.ALPHA_MAIN, horizon=E.H_MAIN),
    f"Proposed alpha={E.ALPHA_EARLIER}": lambda w: L.run_policy(
        w, L.policy_proposed, alpha=E.ALPHA_EARLIER, horizon=E.H_MAIN),
    f"Proposed alpha={E.ALPHA_MAIN}": lambda w: L.run_policy(
        w, L.policy_proposed, alpha=E.ALPHA_MAIN, horizon=E.H_MAIN),
}
BACKENDS = ("j2", "skyfield")


def summarize(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def bootstrap_ci(vals, seed=20261016, n_boot=20000):
    a = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    draws = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(lo), float(hi)]


def run():
    result = {
        "protocol": {
            "start_utc": E.START.isoformat(),
            "seeds": E.SEEDS,
            "n_users": 30,
            "slots": 60,
            "slot_duration_s": 30,
            "same_seeded_user_and_fading_realizations": True,
            "primary_policy_alpha": E.ALPHA_MAIN,
            "horizon": E.H_MAIN,
        },
        "constellations": {},
    }
    lines = ["Paired orbital propagation validation: J2 vs Skyfield/SGP4",
             f"Start: {E.START.isoformat()}; seeds: {E.SEEDS[0]}-{E.SEEDS[-1]}",
             "Same seeded users/fading and same policy/radio settings in both backends.", ""]

    for name, cfg in E.CONSTELLATIONS.items():
        sats = TG.select_active(TG.read_tle(cfg["file"]), tol=cfg["tol"])
        rows = {backend: {policy: [] for policy in POLICIES} for backend in BACKENDS}
        geom = {"mean_abs_elevation_error_deg": [],
                "max_abs_elevation_error_deg": [],
                "visibility_disagreement_fraction": [],
                "satellite_position_error_median_km": [],
                "satellite_position_error_max_km": []}

        for seed in E.SEEDS:
            worlds = {}
            positions = {}
            for backend in BACKENDS:
                worlds[backend] = E.make_world(sats, cfg["mask"], seed,
                                               backend=backend)
                jd = TG.julian_date(E.START) + worlds[backend].times_s / 86400.0
                positions[backend] = TG.sat_ecef(sats, jd, backend)
            wj, ws = worlds["j2"], worlds["skyfield"]
            elev_abs = np.abs(wj.elevation_deg - ws.elevation_deg)
            geom["mean_abs_elevation_error_deg"].append(float(elev_abs.mean()))
            geom["max_abs_elevation_error_deg"].append(float(elev_abs.max()))
            geom["visibility_disagreement_fraction"].append(
                float(np.mean(wj.visible != ws.visible)))
            pos_abs = np.linalg.norm(positions["j2"] - positions["skyfield"], axis=-1)
            geom["satellite_position_error_median_km"].append(float(np.median(pos_abs)))
            geom["satellite_position_error_max_km"].append(float(pos_abs.max()))
            for backend, world in worlds.items():
                for policy, fn in POLICIES.items():
                    rows[backend][policy].append(E.metrics(fn(world)))

        constellation = {"n_satellites": len(sats), "elevation_mask_deg": cfg["mask"],
                         "geometry": {k: summarize(v) for k, v in geom.items()},
                         "policies": {}}
        lines.append(f"=== {name}: {len(sats)} selected satellites, mask {cfg['mask']} deg ===")
        for key, vals in geom.items():
            stat = summarize(vals)
            lines.append(f"Geometry {key}: {stat['mean']:.6g} ± {stat['sd']:.3g}")
        for policy in POLICIES:
            pdat = {}
            lines.append(f"-- {policy} --")
            for metric in rows["j2"][policy][0]:
                j2vals = [r[metric] for r in rows["j2"][policy]]
                sgvals = [r[metric] for r in rows["skyfield"][policy]]
                deltas = [b-a for a, b in zip(j2vals, sgvals)]
                pdat[metric] = {
                    "j2": summarize(j2vals),
                    "sgp4": summarize(sgvals),
                    "paired_delta_sgp4_minus_j2": summarize(deltas),
                    "paired_delta_bootstrap_95_ci": bootstrap_ci(
                        deltas, seed=20261016 + len(metric) + len(policy)),
                }
                a, b, d = pdat[metric]["j2"]["mean"], pdat[metric]["sgp4"]["mean"], summarize(deltas)["mean"]
                ci = pdat[metric]["paired_delta_bootstrap_95_ci"]
                lines.append(f"{metric}: J2 {a:.6g}; SGP4 {b:.6g}; paired delta {d:+.6g} "
                             f"[bootstrap 95% CI {ci[0]:+.6g}, {ci[1]:+.6g}]")
            constellation["policies"][policy] = pdat
        result["constellations"][name] = constellation
        lines.append("")

    Path("sgp4_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    Path("sgp4_validation.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
