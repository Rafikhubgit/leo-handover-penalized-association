#!/usr/bin/env python3
"""
leo_sim.py
==========

Simulator core for the paper "Handover-Penalized Satellite Association
with Power Back-Off: A Simulation Study Using OneWeb and Iridium TLE Geometry".

It provides a Rician downlink channel, explicit transmit-energy and
handover accounting, and three user-association policies:

    1. Nearest-visible      (baseline)
    2. Maximum C/N0         (baseline)
    3. Proposed             (greedy look-ahead scoring with a conditional
                             handover penalty and separate power back-off)

Two geometries are available:

  * REAL orbits from TLE files (CelesTrak), via tle_geometry.py:
        python leo_sim.py --tle oneweb_full.tle --mask 20  --tag oneweb
        python leo_sim.py --tle iridium.tle     --mask 8.2 --tol 0.05 --tag iridium
    This is a quick single-seed run with alpha=4. The results reported in
    the paper (10 seeds, alpha sweep, baselines with back-off, figures)
    come from `real_geometry_experiments.py`, which imports this module.

  * the SYNTHETIC "conveyor-belt" geometry (default, `python leo_sim.py`),
    kept as a transparent supplementary testbed and for the run-time
    benchmark.

The radio model is generic (20 MHz, 2 GHz, Rician) and identical for all
geometries: it is NOT the air interface of OneWeb or Iridium, and the
channel is not a 3GPP TR 38.811 model.

Handovers are counted two ways: `handovers` (change of the
(satellite, beam) pair) and `sat_handovers` (change of the serving
satellite only).
"""

from __future__ import annotations

import time
import json
import dataclasses
from dataclasses import dataclass, field

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# 0. Global reproducibility
# --------------------------------------------------------------------------
SEED = 2026
RNG = np.random.default_rng(SEED)

FIG_DIR = "figures_real"
import os
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (5.2, 3.6),
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------
# 1. Scenario parameters  (Table 1 of the paper)
# --------------------------------------------------------------------------
@dataclass
class Scenario:
    n_sat: int = 30
    n_user: int = 30
    n_beam: int = 3                 # association "slots" per satellite
    n_slots: int = 60
    slot_duration_s: float = 30.0
    bandwidth_hz: float = 20e6
    min_elevation_deg: float = 20.0
    p_max_sat_w: float = 1000.0
    rician_k_db: float = 10.0
    carrier_freq_hz: float = 2.0e9  # S-band NTN downlink, illustrative
    antenna_gain_db: float = 30.0   # combined Tx+Rx gain, illustrative
    noise_figure_db: float = 3.0
    sat_altitude_km: float = 550.0
    r_min_mbps: float = 2.0         # minimum-service-rate constraint
    rho: float = 0.5                # E1: current-vs-predicted rate weight
    seed: int = SEED

    # Derived
    earth_radius_km: float = 6371.0
    gm_earth: float = 398600.4418   # km^3/s^2


SC = Scenario()

K_BOLTZMANN = 1.380649e-23  # J/K
T_SYS_K = 290.0


def noise_power_w(bandwidth_hz: float, noise_figure_db: float) -> float:
    """Thermal noise power N0*W over the given bandwidth."""
    nf_lin = 10 ** (noise_figure_db / 10.0)
    return K_BOLTZMANN * T_SYS_K * bandwidth_hz * nf_lin


N0_W = noise_power_w(SC.bandwidth_hz, SC.noise_figure_db)


# --------------------------------------------------------------------------
# 2. Synthetic constellation geometry
#
# We use a simplified "conveyor belt" ground-swath model rather than full
# 3D orbital mechanics: each of a few parallel ground tracks (one per
# orbital plane) carries an evenly-spaced train of satellites moving at a
# constant LEO ground-track speed, with periodic (wrap-around) boundary
# conditions. This keeps the simulation transparent and guarantees a
# tunable, dense multi-satellite visibility pattern -- exactly the
# "synthetic, deterministic, non-claiming-real-trajectory" geometry both
# source manuscripts call for -- without the fragility of aligning
# inclination/RAAN/Earth-rotation for a short, local, illustrative window.
# Replacing this function with real Skyfield/TLE propagation is the
# direct extension point for an operational study.
# --------------------------------------------------------------------------
def build_constellation(sc: Scenario, rng: np.random.Generator):
    n_sat = sc.n_sat
    n_planes = 3 if n_sat % 3 == 0 else 1
    sats_per_plane = n_sat // n_planes

    r_orb = sc.earth_radius_km + sc.sat_altitude_km
    v_orbit = np.sqrt(sc.gm_earth / r_orb)               # km/s
    v_ground = v_orbit * sc.earth_radius_km / r_orb       # km/s, ground-track speed

    track_length_km = 7000.0
    cross_track_offsets = np.linspace(-500.0, 500.0, n_planes)
    y0 = np.repeat(cross_track_offsets, sats_per_plane)[:n_sat]

    spacing = track_length_km / sats_per_plane
    x0 = np.tile(np.arange(sats_per_plane) * spacing, n_planes)[:n_sat]
    # small random dithering along-track so planes are not synchronized
    x0 = x0 + rng.uniform(-0.1, 0.1, size=n_sat) * spacing

    return dict(v_ground=v_ground, track_length_km=track_length_km,
                x0=x0, y0=y0)


def satellite_positions(const: dict, times_s: np.ndarray) -> np.ndarray:
    """
    Returns local swath-plane positions, shape (n_sat, n_time, 2): (x, y)
    in km, with x wrapped modulo the track length (periodic conveyor belt).
    """
    L = const["track_length_km"]
    x = (const["x0"][:, None] + const["v_ground"] * times_s[None, :]) % L
    y = np.repeat(const["y0"][:, None], times_s.shape[0], axis=1)
    return np.stack([x, y], axis=-1)  # (n_sat, n_time, 2)


def build_users(sc: Scenario, rng: np.random.Generator):
    """
    Users scattered uniformly over the ground swath (local (x, y) plane,
    km), illustrative of a regional service area (echoing the original
    paper's single-region, e.g. France, test scenario).
    """
    x = rng.uniform(0.0, 7000.0, size=sc.n_user)
    y = rng.uniform(-600.0, 600.0, size=sc.n_user)
    return np.stack([x, y], axis=-1)  # (n_user, 2)


def elevation_and_range(user_pos: np.ndarray, sat_pos: np.ndarray,
                         sat_altitude_km: float, track_length_km: float):
    """
    user_pos: (n_user, 2) ; sat_pos: (n_sat, n_time, 2)
    Returns elevation_deg (n_user, n_sat, n_time), slant_range_km (same shape),
    using periodic (wrap-around) minimal along-track distance.
    """
    L = track_length_km
    dx = sat_pos[None, :, :, 0] - user_pos[:, None, None, 0]
    dx = (dx + L / 2) % L - L / 2  # minimal periodic difference
    dy = sat_pos[None, :, :, 1] - user_pos[:, None, None, 1]
    ground_dist = np.sqrt(dx ** 2 + dy ** 2)
    slant = np.sqrt(ground_dist ** 2 + sat_altitude_km ** 2)
    elevation = np.rad2deg(np.arctan2(sat_altitude_km,
                                       np.clip(ground_dist, 1e-6, None)))
    return elevation, slant


# --------------------------------------------------------------------------
# 3. Channel model
# --------------------------------------------------------------------------
def path_loss_db(slant_km: np.ndarray, freq_hz: float) -> np.ndarray:
    freq_mhz = freq_hz / 1e6
    fspl = 20 * np.log10(np.clip(slant_km, 1e-3, None)) + \
        20 * np.log10(freq_mhz) + 32.44
    return fspl


def elevation_margin_db(elevation_deg: np.ndarray) -> np.ndarray:
    """Simple elevation-dependent atmospheric/scintillation margin: larger
    extra loss at low elevation, saturating at high elevation."""
    el = np.clip(elevation_deg, 1.0, 90.0)
    return 2.0 / np.sin(np.deg2rad(el))


def channel_gain_linear(elevation_deg: np.ndarray, slant_km: np.ndarray,
                         sc: Scenario) -> np.ndarray:
    L_db = path_loss_db(slant_km, sc.carrier_freq_hz) + \
        elevation_margin_db(elevation_deg) - sc.antenna_gain_db
    return 10 ** (-L_db / 10.0)


def rician_fade_power(shape: tuple, k_db: float, rng: np.random.Generator):
    K = 10 ** (k_db / 10.0)
    los = np.sqrt(K / (K + 1))
    sigma = np.sqrt(1.0 / (2.0 * (K + 1)))
    re = los + sigma * rng.standard_normal(shape)
    im = sigma * rng.standard_normal(shape)
    return re ** 2 + im ** 2  # |h|^2, mean 1


def rate_mbps(gain_linear: np.ndarray, power_w: np.ndarray,
              sc: Scenario) -> np.ndarray:
    snr = gain_linear * power_w / N0_W
    return sc.bandwidth_hz * np.log2(1.0 + np.clip(snr, 0, None)) / 1e6


def min_power_for_rate(target_mbps: float, gain_linear: np.ndarray,
                        sc: Scenario) -> np.ndarray:
    """Inverse-Shannon: minimum power to reach target_mbps given channel
    gain, elementwise."""
    snr_needed = 2 ** (target_mbps * 1e6 / sc.bandwidth_hz) - 1.0
    with np.errstate(divide="ignore"):
        p = snr_needed * N0_W / np.clip(gain_linear, 1e-30, None)
    return p


# --------------------------------------------------------------------------
# 4. Full geometry + channel pre-computation (shared across all policies)
# --------------------------------------------------------------------------
@dataclass
class World:
    sc: Scenario
    times_s: np.ndarray
    elevation_deg: np.ndarray   # (n_user, n_sat, n_time)
    slant_km: np.ndarray        # (n_user, n_sat, n_time)
    visible: np.ndarray         # bool, same shape
    gain0: np.ndarray           # (n_user, n_sat, n_time) path gain (no fading)
    fade: np.ndarray            # (n_user, n_sat, n_time) rician power gain


def build_world(sc: Scenario = SC, rng: np.random.Generator = None) -> World:
    if rng is None:
        rng = np.random.default_rng(sc.seed)
    times_s = np.arange(sc.n_slots) * sc.slot_duration_s
    const = build_constellation(sc, rng)
    sat_pos = satellite_positions(const, times_s)      # (n_sat, n_time, 2)
    user_pos = build_users(sc, rng)                     # (n_user, 2)
    elevation_deg, slant_km = elevation_and_range(
        user_pos, sat_pos, sc.sat_altitude_km, const["track_length_km"])
    visible = elevation_deg >= sc.min_elevation_deg
    gain0 = channel_gain_linear(elevation_deg, slant_km, sc)
    fade = rician_fade_power(gain0.shape, sc.rician_k_db, rng)
    return World(sc=sc, times_s=times_s, elevation_deg=elevation_deg,
                 slant_km=slant_km, visible=visible, gain0=gain0, fade=fade)


def build_world_tle(sc: Scenario, sats, lat0: float, lon0: float,
                    radius_km: float, start_utc, rng: np.random.Generator,
                    backend: str = "j2") -> World:
    """Same World object, but geometry from real TLE orbits (see
    tle_geometry.py). Users are drawn uniformly in a disc around
    (lat0, lon0); radio parameters are those of Table 1, unchanged."""
    import tle_geometry as tg
    times_s = np.arange(sc.n_slots) * sc.slot_duration_s
    jd = tg.julian_date(start_utc) + times_s / 86400.0
    pos = tg.sat_ecef(sats, jd, backend)                    # (S, T, 3)
    la, lo = tg.users_around(lat0, lon0, radius_km, sc.n_user, rng)
    elevation_deg, slant_km = tg.elevation_and_range_ecef(la, lo, 0.3, pos)
    visible = elevation_deg >= sc.min_elevation_deg
    gain0 = channel_gain_linear(elevation_deg, slant_km, sc)
    fade = rician_fade_power(gain0.shape, sc.rician_k_db, rng)
    return World(sc=sc, times_s=times_s, elevation_deg=elevation_deg,
                 slant_km=slant_km, visible=visible, gain0=gain0, fade=fade)


def full_gain(world: World) -> np.ndarray:
    return world.gain0 * world.fade  # (n_user, n_sat, n_time)


# --------------------------------------------------------------------------
# 5. Association policies
# --------------------------------------------------------------------------
def jain_fairness(x: np.ndarray) -> float:
    x = np.clip(x, 0, None)
    if np.sum(x ** 2) == 0:
        return 1.0
    return float((np.sum(x) ** 2) / (len(x) * np.sum(x ** 2)))


def _allocate_power_equal_share(active_users_per_sat: dict, sc: Scenario):
    """active_users_per_sat: sat_idx -> list of user_idx currently assigned.
    Returns dict user_idx -> power_w (equal split of that satellite's
    total budget among its currently active links)."""
    power = {}
    for s, users in active_users_per_sat.items():
        if not users:
            continue
        share = sc.p_max_sat_w / len(users)
        for u in users:
            power[u] = share
    return power


def _greedy_assign(candidates, sc: Scenario):
    """
    candidates: list of (score, user, sat, beam) tuples, higher score wins.
    Enforces: one satellite/beam serves at most one user, one user gets at
    most one link. Returns dict user -> (sat, beam).
    """
    candidates = sorted(candidates, key=lambda c: -c[0])
    assigned_user = set()
    assigned_slot = set()
    result = {}
    for score, u, s, b in candidates:
        if u in assigned_user or (s, b) in assigned_slot:
            continue
        result[u] = (s, b)
        assigned_user.add(u)
        assigned_slot.add((s, b))
    return result


def policy_nearest_visible(world: World, t: int, prev_assign: dict):
    sc = world.sc
    slant_t = world.slant_km[:, :, t]
    vis_t = world.visible[:, :, t]
    candidates = []
    for u in range(sc.n_user):
        for s in range(sc.n_sat):
            if not vis_t[u, s]:
                continue
            score = -slant_t[u, s]  # closer = higher score
            for b in range(sc.n_beam):
                candidates.append((score, u, s, b))
    assign = _greedy_assign(candidates, sc)
    active = {}
    for u, (s, b) in assign.items():
        active.setdefault(s, []).append(u)
    power = _allocate_power_equal_share(active, sc)
    return assign, power


def policy_max_cn0(world: World, t: int, prev_assign: dict):
    sc = world.sc
    gain_t = full_gain(world)[:, :, t]
    vis_t = world.visible[:, :, t]
    candidates = []
    for u in range(sc.n_user):
        for s in range(sc.n_sat):
            if not vis_t[u, s]:
                continue
            score = gain_t[u, s] / N0_W  # proxy for C/N0
            for b in range(sc.n_beam):
                candidates.append((score, u, s, b))
    assign = _greedy_assign(candidates, sc)
    active = {}
    for u, (s, b) in assign.items():
        active.setdefault(s, []).append(u)
    power = _allocate_power_equal_share(active, sc)
    return assign, power


def policy_proposed(world: World, t: int, prev_assign: dict,
                     alpha: float, horizon: int):
    """
    Handover-penalized short-horizon scoring (not a receding-horizon solve):
        Psi(u,s,b) = rho*R_now + (1-rho)*mean rate over remaining slots
                     - alpha * 1{previous slot served and pair changes}
    Future fading is unknown to the decision rule: predicted rates use a
    unit-mean-fading path-gain proxy and only future visible slots. Power
    back-off is applied separately after association.
    """
    sc = world.sc
    n_time = world.times_s.shape[0]
    full_gain_arr = full_gain(world)
    t_end = min(t + horizon, n_time)
    horizon_len = t_end - t
    # Orbital geometry is predictable; future random fading realizations
    # are not exposed to the association decision.
    gain_window = world.gain0[:, :, t:t_end]
    visible_window = world.visible[:, :, t:t_end]
    vis_t = world.visible[:, :, t]

    p_share_guess = sc.p_max_sat_w / sc.n_beam
    rate_now = rate_mbps(full_gain_arr[:, :, t], p_share_guess, sc)
    rate_window = rate_mbps(gain_window, p_share_guess, sc)
    # Normalize by all remaining look-ahead slots. Invisible slots contribute
    # zero rather than being dropped from the denominator.
    rate_future_mean = (rate_window * visible_window).sum(axis=-1) / horizon_len

    candidates = []
    for u in range(sc.n_user):
        prev = prev_assign.get(u, None)
        for s in range(sc.n_sat):
            if not vis_t[u, s]:
                continue
            base = sc.rho * rate_now[u, s] + \
                (1 - sc.rho) * rate_future_mean[u, s]
            for b in range(sc.n_beam):
                # A switch is penalized only if the user had an assignment
                # in the immediately preceding slot. A first assignment or
                # service resumption after a gap is not charged as a handover.
                is_ho = 1.0 if prev is not None and prev != (s, b) else 0.0
                score = base - alpha * is_ho
                candidates.append((score, u, s, b))
    assign = _greedy_assign(candidates, sc)

    # energy-aware power control: exploit the diminishing returns of
    # Shannon capacity at high SNR. Rather than always using the full
    # equal-power share, reduce power toward the minimum needed to reach
    # a target fraction of what FULL power would have achieved on that
    # link (margin-based power back-off), floored at the hard minimum
    # service rate r_min_mbps when that is feasible within the cap.
    active = {}
    for u, (s, b) in assign.items():
        active.setdefault(s, []).append(u)
    max_share = _allocate_power_equal_share(active, sc)

    RATE_MARGIN_FRACTION = 0.85  # keep >= 85% of the full-power rate

    power = {}
    for u, (s, b) in assign.items():
        g = np.array(full_gain_arr[u, s, t])
        p_cap = max_share[u]
        rate_full = float(rate_mbps(g, np.array(p_cap), sc))
        target_mbps = max(sc.r_min_mbps, RATE_MARGIN_FRACTION * rate_full)
        p_needed = float(min_power_for_rate(target_mbps, g, sc))
        power[u] = float(np.clip(p_needed, 0.0, p_cap))
    return assign, power


# --------------------------------------------------------------------------
# 6. Simulation driver
# --------------------------------------------------------------------------
@dataclass
class SimResult:
    name: str
    mean_rate_mbps: float
    p5_rate_mbps: float
    handovers: int              # change of (satellite, beam) pair
    energy_kwh: float
    jain: float
    sat_handovers: int          # change of SERVING SATELLITE only
    per_slot_mean_rate: np.ndarray
    per_user_mean_rate: np.ndarray
    service_availability: float
    unserved_runs_per_user: float
    mean_unserved_run_slots: float
    max_unserved_run_slots: int
    post_outage_reassociations: int


def run_policy(world: World, policy_fn, **kwargs) -> SimResult:
    sc = world.sc
    n_time = world.times_s.shape[0]
    full_gain_arr = full_gain(world)

    prev_assign = {}
    handovers = 0
    sat_handovers = 0
    energy_j = 0.0
    per_slot_mean_rate = np.zeros(n_time)
    per_user_rate_accum = np.zeros(sc.n_user)
    per_user_slots_served = np.zeros(sc.n_user)
    unserved_run = np.zeros(sc.n_user, dtype=int)
    unserved_run_lengths = []
    unserved_run_count = 0
    last_served_assign = {}
    post_outage_reassociations = 0

    for t in range(n_time):
        assign, power = policy_fn(world, t, prev_assign, **kwargs)
        rates = np.zeros(sc.n_user)
        for u, (s, b) in assign.items():
            if unserved_run[u] > 0:
                unserved_run_count += 1
                unserved_run_lengths.append(int(unserved_run[u]))
                if u in last_served_assign and last_served_assign[u] != (s, b):
                    post_outage_reassociations += 1
                unserved_run[u] = 0
            last_served_assign[u] = (s, b)
            g = full_gain_arr[u, s, t]
            p = power[u]
            r = rate_mbps(np.array(g), np.array(p), sc)
            rates[u] = float(r)
            per_user_rate_accum[u] += float(r)
            per_user_slots_served[u] += 1
            energy_j += p * sc.slot_duration_s
            if u in prev_assign and prev_assign[u] != (s, b):
                handovers += 1
            if u in prev_assign and prev_assign[u][0] != s:
                sat_handovers += 1
        unserved = np.ones(sc.n_user, dtype=bool)
        if assign:
            unserved[np.fromiter(assign.keys(), dtype=int)] = False
        unserved_run[unserved] += 1
        per_slot_mean_rate[t] = rates.mean()
        prev_assign = assign

    # Count terminal and never-served runs as unserved episodes as well.
    for duration in unserved_run:
        if duration > 0:
            unserved_run_count += 1
            unserved_run_lengths.append(int(duration))

    per_user_mean_rate = per_user_rate_accum / sc.n_slots
    energy_kwh = energy_j / 3.6e6
    return SimResult(
        name="",
        mean_rate_mbps=float(per_slot_mean_rate.mean()),
        p5_rate_mbps=float(np.percentile(per_user_mean_rate, 5)),
        handovers=int(handovers),
        energy_kwh=float(energy_kwh),
        jain=jain_fairness(per_user_mean_rate),
        sat_handovers=int(sat_handovers),
        per_slot_mean_rate=per_slot_mean_rate,
        per_user_mean_rate=per_user_mean_rate,
        service_availability=float(per_user_slots_served.sum() / (sc.n_user * n_time)),
        unserved_runs_per_user=float(unserved_run_count / sc.n_user),
        mean_unserved_run_slots=float(np.mean(unserved_run_lengths)) if unserved_run_lengths else 0.0,
        max_unserved_run_slots=max(unserved_run_lengths, default=0),
        post_outage_reassociations=int(post_outage_reassociations),
    )


# --------------------------------------------------------------------------
# 7. Experiments
# --------------------------------------------------------------------------
def experiment_main_table(world: World, alpha=4.0, horizon=3):
    res_nv = run_policy(world, policy_nearest_visible)
    res_nv.name = "Nearest visible"
    res_cn0 = run_policy(world, policy_max_cn0)
    res_cn0.name = "Maximum C/N0"
    res_pr = run_policy(world, policy_proposed, alpha=alpha, horizon=horizon)
    res_pr.name = f"Proposed, alpha={alpha:g}"
    return [res_nv, res_cn0, res_pr]


def experiment_alpha_sweep(world: World, alphas, horizon=3):
    rows = []
    for a in alphas:
        r = run_policy(world, policy_proposed, alpha=a, horizon=horizon)
        rows.append((a, r.mean_rate_mbps, r.handovers, r.energy_kwh, r.jain))
    return rows


def experiment_horizon_sweep(world: World, horizons, alpha=4.0):
    rows = []
    for h in horizons:
        r = run_policy(world, policy_proposed, alpha=alpha, horizon=h)
        rows.append((h, r.mean_rate_mbps, r.handovers, r.energy_kwh))
    return rows


def experiment_scalability(alpha=4.0, horizon=3,
                            sizes=(10, 20, 30, 50, 75, 100, 150, 200),
                            n_slots=15):
    """
    Wall-clock runtime of the GREEDY receding-horizon heuristic (NOT a
    MICP/MOSEK solve) as the number of users and satellites grows
    proportionally, beams per satellite held fixed. This benchmarks the
    tractable heuristic proposed here; it is intentionally NOT presented
    as evidence about exact-MICP solver scaling, which would require the
    original TLE/MOSEK pipeline.
    """
    rows = []
    for n in sizes:
        sc = Scenario(n_sat=n, n_user=n, n_beam=3, n_slots=n_slots,
                       seed=SC.seed)
        rng = np.random.default_rng(sc.seed)
        w = build_world(sc, rng)
        t0 = time.perf_counter()
        run_policy(w, policy_proposed, alpha=alpha, horizon=horizon)
        dt = time.perf_counter() - t0
        rows.append((n, dt / n_slots))  # average per-slot wall time
    return rows


# --------------------------------------------------------------------------
# 8. Plotting
# --------------------------------------------------------------------------
def fig_energy_handover_vs_alpha(rows, path):
    alphas = [r[0] for r in rows]
    energy = [r[3] for r in rows]
    ho = [r[2] for r in rows]

    fig, ax1 = plt.subplots()
    ax1.plot(alphas, energy, "o-", color="tab:blue", label="Transmit energy")
    ax1.set_xlabel(r"Handover-penalty weight $\alpha$")
    ax1.set_ylabel("Normalized transmit energy (kWh)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(alphas, ho, "s--", color="tab:red", label="Handovers")
    ax2.set_ylabel("Handover count", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_throughput_over_time(results, path):
    fig, ax = plt.subplots()
    for r in results:
        ax.plot(r.per_slot_mean_rate, label=r.name)
    ax.set_xlabel("Time slot")
    ax.set_ylabel("Mean per-user rate (Mbps)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_rate_p5_fairness(results, path):
    labels = [r.name for r in results]
    mean_r = [r.mean_rate_mbps for r in results]
    p5_r = [r.p5_rate_mbps for r in results]
    jain = [r.jain for r in results]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax1 = plt.subplots()
    ax1.bar(x - width / 2, mean_r, width, label="Mean rate (Mbps)")
    ax1.bar(x + width / 2, p5_r, width, label="P5 rate (Mbps)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("Rate (Mbps)")

    ax2 = ax1.twinx()
    ax2.plot(x, jain, "D-", color="black", label="Jain fairness")
    ax2.set_ylabel("Jain fairness index")
    ax2.set_ylim(0, 1.05)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_horizon_sensitivity(rows, path):
    h = [r[0] for r in rows]
    rate = [r[1] for r in rows]
    ho = [r[2] for r in rows]

    fig, ax1 = plt.subplots()
    ax1.plot(h, rate, "o-", color="tab:blue", label="Mean rate")
    ax1.set_xlabel("Prediction horizon $H$ (slots)")
    ax1.set_ylabel("Mean per-user rate (Mbps)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(h, ho, "s--", color="tab:red", label="Handovers")
    ax2.set_ylabel("Handover count", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_scalability(rows, path):
    n = [r[0] for r in rows]
    dt = [r[1] * 1000 for r in rows]  # ms
    fig, ax = plt.subplots()
    ax.plot(n, dt, "o-")
    ax.set_xlabel("Number of users = satellites ($|U|=|S|$)")
    ax.set_ylabel("Heuristic runtime per slot (ms)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# 9. Main
# --------------------------------------------------------------------------
def main():
    import argparse, datetime as dt
    ap = argparse.ArgumentParser()
    ap.add_argument("--tle", help="TLE file: use real orbits instead of the synthetic belt")
    ap.add_argument("--lat", type=float, default=36.45)
    ap.add_argument("--lon", type=float, default=6.26)
    ap.add_argument("--radius", type=float, default=300.0, help="user disc radius, km")
    ap.add_argument("--start", default="2026-10-15T12:00:00", help="UTC start of the window")
    ap.add_argument("--backend", default="j2", choices=["j2", "skyfield"])
    ap.add_argument("--tag", default=None, help="suffix for output files")
    ap.add_argument("--mask", type=float, default=20.0, help="minimum elevation, degrees")
    ap.add_argument("--tol", type=float, default=0.15,
                    help="mean-motion tolerance (rev/day) around the median, to drop spares")
    args = ap.parse_args()

    global SC, FIG_DIR
    tag = ""
    if args.tle:
        import tle_geometry as tg
        sats = tg.select_active(tg.read_tle(args.tle), tol=args.tol)
        SC = Scenario(n_sat=len(sats), min_elevation_deg=args.mask)
        tag = "_" + (args.tag or "tle")
        FIG_DIR = "figures" + tag
        os.makedirs(FIG_DIR, exist_ok=True)
        rng = np.random.default_rng(SC.seed)
        world = build_world_tle(SC, sats, args.lat, args.lon, args.radius,
                                dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc),
                                rng, args.backend)
        nvis = world.visible.sum(axis=1)
        print(f"TLE geometry: {len(sats)} satellites, mean visible per user "
              f"{nvis.mean():.2f} (min {nvis.min()}, max {nvis.max()})")
    else:
        rng = np.random.default_rng(SC.seed)
        world = build_world(SC, rng)

    # --- main comparison table -------------------------------------------------
    main_results = experiment_main_table(world, alpha=4.0, horizon=3)

    # --- alpha sweep -------------------------------------------------------------
    alphas = [0, 1, 2, 4, 8]
    alpha_rows = experiment_alpha_sweep(world, alphas, horizon=3)

    # --- horizon sweep -------------------------------------------------------------
    horizons = [1, 3, 5, 10]
    horizon_rows = experiment_horizon_sweep(world, horizons, alpha=4.0)

    # --- scalability -------------------------------------------------------------
    scal_rows = experiment_scalability() if not args.tle else []

    # --- figures -------------------------------------------------------------
    fig_energy_handover_vs_alpha(alpha_rows, f"{FIG_DIR}/fig1_energy_handover_alpha.png")
    fig_throughput_over_time(main_results, f"{FIG_DIR}/fig2_throughput_time.png")
    fig_rate_p5_fairness(main_results, f"{FIG_DIR}/fig3_rate_p5_fairness.png")
    fig_horizon_sensitivity(horizon_rows, f"{FIG_DIR}/fig4_horizon_sensitivity.png")
    if scal_rows:
        fig_scalability(scal_rows, f"{FIG_DIR}/fig5_scalability.png")

    # --- text summary -------------------------------------------------------------
    lines = []
    lines.append("Reproducible LEO handover simulation — results summary")
    lines.append(f"Seed = {SC.seed}, |U|={SC.n_user}, |S|={SC.n_sat}, "
                  f"beams/sat={SC.n_beam}, slots={SC.n_slots} "
                  f"({SC.slot_duration_s:.0f} s each), BW={SC.bandwidth_hz/1e6:.0f} MHz")
    lines.append("")
    lines.append("Table 2 — main comparison (alpha=4, H=3):")
    lines.append(f"{'Policy':22s}{'Rate(Mbps)':>12s}{'P5(Mbps)':>12s}"
                  f"{'HO count':>10s}{'Sat-HO':>8s}{'Energy(kWh)':>13s}{'Jain':>8s}")
    for r in main_results:
        lines.append(f"{r.name:22s}{r.mean_rate_mbps:12.2f}"
                      f"{r.p5_rate_mbps:12.2f}{r.handovers:10d}{r.sat_handovers:8d}"
                      f"{r.energy_kwh:13.3f}{r.jain:8.3f}")
    lines.append("")
    lines.append("Alpha sweep (H=3): alpha, mean_rate_Mbps, handovers, energy_kWh, jain")
    for a, mr, ho, en, j in alpha_rows:
        lines.append(f"  alpha={a:<4g} rate={mr:7.2f}  HO={ho:5d}  "
                      f"energy={en:6.3f}  jain={j:5.3f}")
    lines.append("")
    lines.append("Horizon sweep (alpha=4): H, mean_rate_Mbps, handovers, energy_kWh")
    for h, mr, ho, en in horizon_rows:
        lines.append(f"  H={h:<3d} rate={mr:7.2f}  HO={ho:5d}  energy={en:6.3f}")
    lines.append("")
    lines.append("Heuristic runtime scaling (greedy scoring, NOT a MICP solve):")
    for n, dt in scal_rows:
        lines.append(f"  |U|=|S|={n:<4d} runtime/slot={dt*1000:7.3f} ms")

    summary = "\n".join(lines)
    print(summary)
    with open(f"results_summary{tag}.txt", "w") as f:
        f.write(summary + "\n")

    # also dump machine-readable copies for the LaTeX build
    with open(f"results_main_table{tag}.json", "w") as f:
        json.dump([dataclasses.asdict(r) |
                    {"per_slot_mean_rate": r.per_slot_mean_rate.tolist(),
                     "per_user_mean_rate": r.per_user_mean_rate.tolist()}
                   for r in main_results], f, indent=2)


if __name__ == "__main__":
    main()
