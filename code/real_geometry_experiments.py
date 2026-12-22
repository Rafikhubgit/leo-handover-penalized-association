"""
real_geometry_experiments.py
============================
Multi-seed experiments on REAL constellation geometry (TLE files from
CelesTrak) for the LEO handover paper. Radio parameters are those of
Table 1, unchanged; only the satellite geometry changes.

    python real_geometry_experiments.py

Inputs (same folder):  oneweb_full.tle, iridium.tle
Outputs:               results_real.txt, results_real.json, figures_real/*.png

What differs between the two constellations
  OneWeb  : ~630 satellites, 1200 km, 20 deg mask  -> dense (about 12 visible)
  Iridium : 68 satellites,    780 km, 8.2 deg mask -> sparse (about 1 visible)

Handovers are reported in two ways:
  HO      : change of the (satellite, beam) pair  (the original counting)
  Sat-HO  : change of the serving SATELLITE only  (what a user would call a handover)
"""
import datetime as dt
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import leo_sim as L
import published_style_baselines as PB
import tle_geometry as tg

SEEDS = list(range(2026, 2036))               # 10 seeds: users + fading
BACKEND = os.environ.get("ORBIT_BACKEND", "skyfield").lower()
START = dt.datetime(2026, 10, 15, 12, 0, tzinfo=dt.timezone.utc)
LAT0, LON0, RADIUS = 36.45, 6.26, 300.0       # Mila, 300 km user disc
H_MAIN = 3
ALPHAS = [0, 2, 4, 10, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100]
ALPHA_EARLIER = 20    # earlier rate-preservation rule (kept for comparison)
# ALPHA_MAIN is the outcome of the selection rule below, computed on the
# calibration seeds only (see selection_report); holdout_validation.py
# recomputes it and checks that it equals this constant.
ALPHA_MAIN = 35
CAL_SEEDS = SEEDS[:5]
HORIZONS = [1, 3, 5, 10]
OUT = "figures_real"
os.makedirs(OUT, exist_ok=True)

CONSTELLATIONS = {
    "OneWeb":  dict(file="oneweb_full.tle", tol=0.15, mask=20.0),
    "Iridium": dict(file="iridium.tle",     tol=0.05, mask=8.2),
}


RATE_MARGIN_FRACTION = 0.85   # same back-off rule as policy_proposed


def with_backoff(policy):
    """Give a baseline the SAME margin-based power back-off as the proposed
    policy, so that energy differences are not just 'equal power vs back-off'."""
    def wrapped(world, t, prev_assign):
        sc = world.sc
        assign, _ = policy(world, t, prev_assign)
        fg = L.full_gain(world)
        active = {}
        for u, (s_, b) in assign.items():
            active.setdefault(s_, []).append(u)
        cap = L._allocate_power_equal_share(active, sc)
        power = {}
        for u, (s_, b) in assign.items():
            g = np.array(fg[u, s_, t])
            full = float(L.rate_mbps(g, np.array(cap[u]), sc))
            target = max(sc.r_min_mbps, RATE_MARGIN_FRACTION * full)
            power[u] = float(np.clip(float(L.min_power_for_rate(target, g, sc)), 0.0, cap[u]))
        return assign, power
    return wrapped


def proposed_equal_share(world, t, prev_assign, alpha=ALPHA_MAIN,
                         horizon=H_MAIN):
    """Proposed association with equal-share power and no margin back-off."""
    assign, _ = L.policy_proposed(world, t, prev_assign,
                                  alpha=alpha, horizon=horizon)
    active = {}
    for u, (sat, beam) in assign.items():
        active.setdefault(sat, []).append(u)
    return assign, L._allocate_power_equal_share(active, world.sc)


def make_world(sats, mask, seed, backend="j2", lat0=LAT0, lon0=LON0,
               radius=RADIUS, start=START):
    sc = L.Scenario(n_sat=len(sats), seed=seed, min_elevation_deg=mask)
    rng = np.random.default_rng(seed)
    return L.build_world_tle(sc, sats, lat0, lon0, radius, start, rng,
                             backend=backend)


def metrics(r):
    return dict(rate=r.mean_rate_mbps, p5=r.p5_rate_mbps, ho=r.handovers,
                sat_ho=r.sat_handovers, energy=r.energy_kwh, jain=r.jain,
                availability=r.service_availability,
                unserved_runs_per_user=r.unserved_runs_per_user,
                mean_unserved_run_slots=r.mean_unserved_run_slots,
                max_unserved_run_slots=r.max_unserved_run_slots,
                post_outage_reassoc=r.post_outage_reassociations)


def agg(rows):
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])),
                float(np.std([r[k] for r in rows], ddof=1))) for k in keys}


def bootstrap_ci(values, seed=20261016, n_boot=20000):
    """Percentile bootstrap CI for a paired per-seed difference."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def select_alpha(runs, n_cal=5):
    """Predefined rule (written after inspecting the sweep table and curve):
    among the candidate alphas whose calibration-seed mean Sat-HO is below the
    calibration-seed mean Sat-HO of TEG-DP + back-off, take the one with the
    largest calibration-seed mean rate. Returns (alpha, report lines)."""
    ref = float(np.mean([x["sat_ho"] for x in runs["TEG-DP + back-off"][:n_cal]]))
    lines = [f"TEG-DP + back-off calibration mean Sat-HO: {ref:.1f}"]
    best = None
    for a in ALPHAS:
        v = runs[f"alpha={a}"][:n_cal]
        r = float(np.mean([x["rate"] for x in v]))
        h = float(np.mean([x["sat_ho"] for x in v]))
        ok = h < ref
        lines.append(f"  alpha={a:<4d} cal rate {r:7.2f}  cal Sat-HO {h:7.1f}  feasible={ok}")
        if ok and (best is None or r > best[1]):
            best = (a, r)
    lines.append(f"Selected alpha: {best[0] if best else None}")
    return (best[0] if best else None), lines


def run_constellation(name, cfg):
    sats = tg.select_active(tg.read_tle(cfg["file"]), tol=cfg["tol"])
    runs = {}
    vis = []
    for seed in SEEDS:
        w = make_world(sats, cfg["mask"], seed, backend=BACKEND)
        vis.append(w.visible.sum(axis=1).mean())
        runs.setdefault("Nearest visible", []).append(metrics(L.run_policy(w, L.policy_nearest_visible)))
        runs.setdefault("Maximum C/N0", []).append(metrics(L.run_policy(w, L.policy_max_cn0)))
        runs.setdefault("Nearest + back-off", []).append(
            metrics(L.run_policy(w, with_backoff(L.policy_nearest_visible))))
        runs.setdefault("Max C/N0 + back-off", []).append(
            metrics(L.run_policy(w, with_backoff(L.policy_max_cn0))))
        runs.setdefault("MVT + back-off", []).append(
            metrics(L.run_policy(w, with_backoff(PB.policy_mvt))))
        runs.setdefault("TEG-DP + back-off", []).append(
            metrics(L.run_policy(w, with_backoff(PB.policy_teg))))
        runs.setdefault("Proposed equal-share", []).append(
            metrics(L.run_policy(w, proposed_equal_share,
                                 alpha=ALPHA_MAIN, horizon=H_MAIN)))
        runs.setdefault(f"Proposed equal-share alpha={ALPHA_EARLIER}", []).append(
            metrics(L.run_policy(w, proposed_equal_share,
                                 alpha=ALPHA_EARLIER, horizon=H_MAIN)))
        for a in ALPHAS:
            r = L.run_policy(w, L.policy_proposed, alpha=a, horizon=H_MAIN)
            runs.setdefault(f"alpha={a}", []).append(metrics(r))
        for a_h in (ALPHA_EARLIER, ALPHA_MAIN):
            for h in HORIZONS:
                r = L.run_policy(w, L.policy_proposed, alpha=a_h, horizon=h)
                runs.setdefault(f"alpha={a_h},H={h}", []).append(metrics(r))
    sel, sel_lines = select_alpha(runs)
    return dict(n_sat=len(sats), mask=cfg["mask"], mean_visible=float(np.mean(vis)),
                selected_alpha=sel, selection_report=sel_lines,
                summary={k: agg(v) for k, v in runs.items()}, seed_runs=runs)


def fmt(m, s, nd=1):
    return f"{m:.{nd}f}±{s:.{nd}f}"


def write_text(res):
    lines = [f"Propagation backend: {BACKEND}",
             "Real-geometry results (mean ± std over %d seeds: %d-%d)" %
             (len(SEEDS), SEEDS[0], SEEDS[-1]),
             f"Start {START.isoformat()}, user disc {RADIUS:.0f} km around ({LAT0}, {LON0}), "
             f"|U|=30, 3 beams/sat, 60 slots x 30 s, H={H_MAIN}", ""]
    for name, r in res.items():
        lines += [f"== {name}: {r['n_sat']} satellites, mask {r['mask']} deg, "
                  f"mean visible per user {r['mean_visible']:.2f}", ""]
        lines.append(f"{'Policy':20s}{'Rate':>14s}{'P5':>14s}{'HO':>14s}{'Sat-HO':>14s}{'Energy':>14s}{'Jain':>12s}")
        order = ["Nearest visible", "Maximum C/N0", "Nearest + back-off",
                 "Max C/N0 + back-off", "MVT + back-off", "TEG-DP + back-off",
                 "Proposed equal-share", f"Proposed equal-share alpha={ALPHA_EARLIER}"] + [f"alpha={a}" for a in ALPHAS]
        for k in order:
            s = r["summary"][k]
            lines.append(f"{k:20s}{fmt(*s['rate']):>14s}{fmt(*s['p5']):>14s}{fmt(*s['ho'],0):>14s}"
                         f"{fmt(*s['sat_ho'],0):>14s}{fmt(*s['energy'],2):>14s}{fmt(*s['jain'],3):>12s}")
        lines.append("Service-continuity metrics (mean ± std across seeds):")
        lines.append(f"{'Policy':20s}{'Avail.':>14s}{'Runs/user':>14s}{'Mean run':>14s}{'Max run':>14s}{'Reassoc.':>14s}")
        for k in order:
            s = r["summary"][k]
            lines.append(f"{k:20s}{fmt(*s['availability'],3):>14s}"
                         f"{fmt(*s['unserved_runs_per_user'],2):>14s}"
                         f"{fmt(*s['mean_unserved_run_slots'],2):>14s}"
                         f"{fmt(*s['max_unserved_run_slots'],1):>14s}"
                         f"{fmt(*s['post_outage_reassoc'],1):>14s}")
        lines += ["", f"Horizon sweep (H) at both reported penalty weights:"]
        for a_h in (ALPHA_EARLIER, ALPHA_MAIN):
            lines.append(f"  alpha={a_h}:")
            for h in HORIZONS:
                s = r["summary"][f"alpha={a_h},H={h}"]
                lines.append(f"    H={h:<3d} rate {fmt(*s['rate'])}  sat-HO {fmt(*s['sat_ho'],0)}  energy {fmt(*s['energy'],2)}")
            for h in HORIZONS[1:]:
                for key, lab in (("rate", "rate"), ("sat_ho", "Sat-HO")):
                    dd = [x[key] - y[key] for x, y in zip(r["seed_runs"][f"alpha={a_h},H={h}"],
                                                           r["seed_runs"][f"alpha={a_h},H=1"])]
                    lo, hi = bootstrap_ci(dd, seed=20261017 + h + a_h)
                    lines.append(f"    paired H={h} minus H=1, {lab}: {np.mean(dd):+.2f} [{lo:+.2f}, {hi:+.2f}]")
        if name == "OneWeb":
            lines += ["", "Alpha selection (OneWeb, calibration seeds %d-%d only; rule defined after "
                      "inspecting the sweep table and curve):" % (CAL_SEEDS[0], CAL_SEEDS[-1])]
            lines += r["selection_report"]
            for akey in (f"alpha={ALPHA_MAIN}", f"alpha={ALPHA_EARLIER}"):
                lines.append(f"Paired differences, Proposed {akey} minus matched-power baseline (seed-level bootstrap 95% CI):")
                proposed = r["seed_runs"][akey]
                for base in ("Nearest + back-off", "Max C/N0 + back-off",
                             "MVT + back-off", "TEG-DP + back-off"):
                    baseline = r["seed_runs"][base]
                    for metric, label in (("rate", "rate Mbps"), ("sat_ho", "Sat-HO"),
                                          ("availability", "availability fraction")):
                        d = [p[metric] - b[metric] for p, b in zip(proposed, baseline)]
                        lo, hi = bootstrap_ci(d, seed=20261016 + len(lines))
                        lines.append(f"  vs {base}, {label}: {np.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append("")
    txt = "\n".join(lines)
    open("results_real.txt", "w").write(txt + "\n")
    print(txt)


# ------------------------------------------------------------------ figures
COL = {"Nearest visible": "#4c72b0", "Maximum C/N0": "#dd8452", "Proposed": "#2a9d8f",
       "Nearest + back-off": "#4c72b0", "Max C/N0 + back-off": "#dd8452",
       "MVT + back-off": "#c44e52", "TEG-DP + back-off": "#8172b3"}


def fig_alpha(r):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    s = r["summary"]
    x = np.arange(len(ALPHAS))
    for a, key, lab in zip(ax, ["sat_ho", "rate", "energy"],
                           ["Satellite handovers", "Mean rate (Mbps)", "Energy (kWh)"]):
        m = [s[f"alpha={al}"][key][0] for al in ALPHAS]
        e = [s[f"alpha={al}"][key][1] for al in ALPHAS]
        a.errorbar(x, m, yerr=e, color=COL["Proposed"], marker="o", capsize=2, label="Proposed")
        for pol in ("Nearest + back-off", "Max C/N0 + back-off",
                    "MVT + back-off", "TEG-DP + back-off"):
            a.axhline(s[pol][key][0], color=COL[pol], ls="--", lw=1.2, label=pol)
        a.set_xticks(x)
        a.set_xticklabels([str(v) for v in ALPHAS], fontsize=6, rotation=90)
        a.set_xlabel(r"penalty weight $\alpha$")
        a.set_ylabel(lab)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(f"{OUT}/fig_alpha_oneweb.png")
    plt.close(fig)


def fig_horizon(r):
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.6))
    s = r["summary"]
    for a, key, lab in zip(ax, ["sat_ho", "rate"], ["Satellite handovers", "Mean rate (Mbps)"]):
        for a_h, col, mk in ((ALPHA_EARLIER, "#7fc8be", "s"), (ALPHA_MAIN, COL["Proposed"], "o")):
            m = [s[f"alpha={a_h},H={h}"][key][0] for h in HORIZONS]
            e = [s[f"alpha={a_h},H={h}"][key][1] for h in HORIZONS]
            a.errorbar(range(len(HORIZONS)), m, yerr=e, color=col, marker=mk, capsize=2,
                       label=rf"$\alpha$={a_h}")
        a.set_xticks(range(len(HORIZONS)))
        a.set_xticklabels([str(h) for h in HORIZONS])
        a.set_xlabel("horizon $H$ (slots)")
        a.set_ylabel(lab)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_horizon_oneweb.png")
    plt.close(fig)


def fig_policies(r):
    """OneWeb (dense case): the five policies side by side."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.3))
    names = ["Nearest visible", "Nearest + back-off", "Maximum C/N0",
             "Max C/N0 + back-off", "MVT + back-off", "TEG-DP + back-off",
             "Proposed equal-share", f"alpha={ALPHA_EARLIER}", f"alpha={ALPHA_MAIN}"]
    labs = ["Nearest", "Nearest + BO", "Max C/N0", "Max C/N0 + BO",
            "MVT + BO", "TEG-DP + BO", rf"Prop. equal-share ($\alpha$={ALPHA_MAIN})",
            rf"Proposed ($\alpha$={ALPHA_EARLIER})", rf"Proposed ($\alpha$={ALPHA_MAIN})"]
    cols = ["#9ab3d5", "#4c72b0", "#efb995", "#dd8452", "#c44e52", "#8172b3",
            "#8c8c8c", "#7fc8be", COL["Proposed"]]
    s = r["summary"]
    for a, key, lab in zip(ax, ["sat_ho", "energy", "rate"],
                           ["Satellite handovers", "Energy (kWh)", "Mean rate (Mbps)"]):
        for i, n in enumerate(names):
            a.bar(i, s[n][key][0], 0.7, yerr=s[n][key][1], capsize=2, color=cols[i])
        a.set_xticks(range(len(names)))
        a.set_xticklabels(labs, fontsize=7, rotation=35, ha="right")
        a.set_ylabel(lab)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_policies_oneweb.png")
    plt.close(fig)


def fig_time(cfg):
    """Mean per-user rate over the 60 slots, averaged over seeds (band: +-1 std across seeds)."""
    sats = tg.select_active(tg.read_tle(cfg["file"]), tol=cfg["tol"])
    pols = {"Nearest + BO": with_backoff(L.policy_nearest_visible),
            "Max C/N$_0$ + BO": with_backoff(L.policy_max_cn0),
            "MVT + BO": with_backoff(PB.policy_mvt),
            "TEG-DP + BO": with_backoff(PB.policy_teg),
            rf"Proposed ($\alpha$={ALPHA_EARLIER})": ALPHA_EARLIER,
            rf"Proposed ($\alpha$={ALPHA_MAIN})": ALPHA_MAIN}
    curves = {k: [] for k in pols}
    for seed in SEEDS:
        w = make_world(sats, cfg["mask"], seed, backend=BACKEND)
        for k, f in pols.items():
            r = (L.run_policy(w, L.policy_proposed, alpha=f, horizon=H_MAIN)
                 if isinstance(f, (int, float)) else L.run_policy(w, f))
            curves[k].append(r.per_slot_mean_rate)
    cols = ["#4c72b0", "#dd8452", "#c44e52", "#8172b3", "#7fc8be", COL["Proposed"]]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    t = np.arange(60) * 30 / 60.0
    stats = {}
    for (k, v), c in zip(curves.items(), cols):
        v = np.array(v); m, sd = v.mean(0), v.std(0, ddof=1)
        ax.plot(t, m, color=c, label=k, lw=1.4)
        ax.fill_between(t, m - sd, m + sd, color=c, alpha=0.2, lw=0)
        stats[k] = (float(m.min()), float(m.max()))
    ax.set_xlabel("time (min)")
    ax.set_ylabel("mean per-user rate (Mbps)")
    ax.legend(fontsize=6, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_time_oneweb.png")
    lines = ["Per-slot mean-rate difference (mean over ten seeds): min / max over the 60 slots"]
    keys = list(curves)
    for kp in keys[-2:]:
        for kb in keys[:4]:
            d_ = np.array(curves[kp]).mean(0) - np.array(curves[kb]).mean(0)
            lines.append(f"  {kp} minus {kb}: {d_.min():+.2f} / {d_.max():+.2f} Mbps; "
                         f"positive in {int((d_ > 0).sum())}/60 slots")
    open("results_time_diffs.txt", "w").write("\n".join(lines) + "\n")
    plt.close(fig)
    print("per-slot mean rate (min, max over slots):", stats)


def main():
    res = {n: run_constellation(n, c) for n, c in CONSTELLATIONS.items()}
    write_text(res)
    json.dump(res, open("results_real.json", "w"), indent=2)
    fig_alpha(res["OneWeb"])
    fig_horizon(res["OneWeb"])
    fig_policies(res["OneWeb"])
    fig_time(CONSTELLATIONS["OneWeb"])


if __name__ == "__main__":
    main()
