"""
tle_geometry.py -- real-orbit geometry for leo_sim.py
=====================================================

Replaces the synthetic "conveyor-belt" constellation by satellites whose
orbits are initialised from real Two-Line Elements (TLE), e.g. a CelesTrak
group file.

Two propagation backends are provided:

  backend="j2"       (direct API default, no dependency beyond NumPy)
      Mean-element propagation with the first-order secular J2 rates
      (nodal regression, apsidal rotation, mean-anomaly drift) used by
      SGP4, plus the Kozai -> Brouwer mean-motion conversion. It ignores
      drag, short-period terms and higher zonal harmonics. In the paired
      15 October 2026 window used by this project, its position difference
      from SGP4 had a 12.65 km median and 17.53 km maximum for selected
      OneWeb objects. Visibility can still change near the elevation
      threshold; use the measured comparison rather than assuming the
      difference is immaterial.

  backend="skyfield" (needs `pip install skyfield`)
      SGP4 propagation through Skyfield. This backend is used for the
      principal results in `real_geometry_experiments.py`; a paired
      comparison with J2 is provided by `sgp4_validation.py`. The command
      `python tle_geometry.py --check` also compares orbital positions.

Public API
----------
read_tle(path)                       -> list of dict (name, elements, epoch)
select_active(sats, ...)             -> drop spares / orbit-raising objects
sat_ecef(sats, jd_utc, backend)      -> (n_sat, n_time, 3) ECEF positions [km]
geodetic_to_ecef(lat, lon, h)        -> (..., 3) [km]
elevation_and_range_ecef(user_ecef, user_lat, user_lon, sat_ecef)
                                     -> elevation_deg, slant_km  (n_user, n_sat, n_time)
"""
from __future__ import annotations

import datetime as dt
import sys

import numpy as np

# WGS-72 constants used by SGP4 / TLE mean elements
MU = 398600.8            # km^3/s^2
RE = 6378.135            # km
J2 = 1.082616e-3
# WGS-84 ellipsoid for the user position
A_WGS84 = 6378.137
F_WGS84 = 1 / 298.257223563
E2_WGS84 = F_WGS84 * (2 - F_WGS84)
OMEGA_EARTH = 7.2921150e-5   # rad/s


# ----------------------------------------------------------------------
# TLE parsing
# ----------------------------------------------------------------------
def _tle_checksum_ok(line: str) -> bool:
    s = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return s % 10 == int(line[68])


def _parse_epoch(field: str) -> dt.datetime:
    yy = int(field[:2])
    year = 2000 + yy if yy < 57 else 1900 + yy
    doy = float(field[2:])
    return dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1.0)


def read_tle(path: str):
    """Parse a 3-line-per-object TLE file (name, line 1, line 2)."""
    with open(path) as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    sats = []
    i = 0
    while i + 2 < len(lines):
        name, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            raise ValueError(f"Malformed TLE block near line {i + 1}: {name!r}")
        if not (_tle_checksum_ok(l1) and _tle_checksum_ok(l2)):
            raise ValueError(f"Bad TLE checksum for {name!r}")
        ecc = float("0." + l2[26:33].strip())
        sats.append(dict(
            name=name, l1=l1, l2=l2,
            norad=int(l1[2:7]),
            epoch=_parse_epoch(l1[18:32].strip()),
            inc=np.deg2rad(float(l2[8:16])),
            raan=np.deg2rad(float(l2[17:25])),
            ecc=ecc,
            argp=np.deg2rad(float(l2[34:42])),
            M0=np.deg2rad(float(l2[43:51])),
            n_revday=float(l2[52:63]),
        ))
        i += 3
    return sats


def select_active(sats, n_nominal_revday=None, tol=0.05, max_age_days=2.0, ref=None):
    """
    Keep satellites on the nominal operational orbit.

    Spares drifting to another slot and objects still being raised have a
    clearly different mean motion; stale TLEs are dropped as well.
    If `n_nominal_revday` is None, the median mean motion is used.
    """
    n_all = np.array([s["n_revday"] for s in sats])
    n0 = np.median(n_all) if n_nominal_revday is None else n_nominal_revday
    ref = ref or max(s["epoch"] for s in sats)
    keep = [s for s in sats
            if abs(s["n_revday"] - n0) <= tol
            and (ref - s["epoch"]).total_seconds() / 86400.0 <= max_age_days]
    return keep


# ----------------------------------------------------------------------
# Time helpers
# ----------------------------------------------------------------------
def julian_date(t: dt.datetime) -> float:
    t = t.astimezone(dt.timezone.utc)
    y, m = t.year, t.month
    d = t.day + (t.hour + (t.minute + (t.second + t.microsecond / 1e6) / 60) / 60) / 24
    if m <= 2:
        y -= 1
        m += 12
    A = y // 100
    B = 2 - A + A // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + B - 1524.5


def gmst_rad(jd_ut1: np.ndarray) -> np.ndarray:
    """Greenwich mean sidereal time (IAU-82), UT1 ~ UTC."""
    T = (jd_ut1 - 2451545.0) / 36525.0
    g = (67310.54841 + (876600.0 * 3600 + 8640184.812866) * T
         + 0.093104 * T ** 2 - 6.2e-6 * T ** 3)          # seconds of time
    return np.deg2rad((g / 240.0) % 360.0)


# ----------------------------------------------------------------------
# Backend 1: J2 secular propagation of TLE mean elements
# ----------------------------------------------------------------------
def _kozai_to_brouwer(n0, e0, i0):
    """Un-Kozai the TLE mean motion as done in SGP4 initialisation (ae = 1)."""
    k2 = 0.5 * J2
    ci2 = np.cos(i0) ** 2
    ke = np.sqrt(MU / RE ** 3) * 60.0                       # rad/min (SGP4 convention)
    n0_rad_min = n0
    a1 = (ke / n0_rad_min) ** (2.0 / 3.0)
    d1 = 1.5 * k2 * (3 * ci2 - 1) / (a1 ** 2 * (1 - e0 ** 2) ** 1.5)
    a0 = a1 * (1 - d1 / 3 - d1 ** 2 - 134.0 / 81.0 * d1 ** 3)
    d0 = 1.5 * k2 * (3 * ci2 - 1) / (a0 ** 2 * (1 - e0 ** 2) ** 1.5)
    n_brouwer = n0_rad_min / (1 + d0)                       # rad/min
    a_brouwer = a0 / (1 - d0)                               # Earth radii
    return n_brouwer / 60.0, a_brouwer * RE                  # rad/s, km


def _solve_kepler(M, e, iters=12):
    E = M + e * np.sin(M)
    for _ in range(iters):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def _sat_eci_j2(s, t_since_epoch_s: np.ndarray) -> np.ndarray:
    n0 = s["n_revday"] * 2 * np.pi / 1440.0                  # rad/min (Kozai)
    n, a = _kozai_to_brouwer(n0, s["ecc"], s["inc"])
    e, i = s["ecc"], s["inc"]
    p = a * (1 - e ** 2)
    f = 1.5 * J2 * (RE / p) ** 2 * n
    raan_dot = -f * np.cos(i)
    argp_dot = 0.5 * f * (5 * np.cos(i) ** 2 - 1)
    M_dot = n + 0.5 * f * np.sqrt(1 - e ** 2) * (3 * np.cos(i) ** 2 - 1)
    t = t_since_epoch_s
    raan = s["raan"] + raan_dot * t
    argp = s["argp"] + argp_dot * t
    M = s["M0"] + M_dot * t
    E = _solve_kepler(M, e)
    xo = a * (np.cos(E) - e)
    yo = a * np.sqrt(1 - e ** 2) * np.sin(E)
    cw, sw = np.cos(argp), np.sin(argp)
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(i), np.sin(i)
    x = (cO * cw - sO * sw * ci) * xo + (-cO * sw - sO * cw * ci) * yo
    y = (sO * cw + cO * sw * ci) * xo + (-sO * sw + cO * cw * ci) * yo
    z = (sw * si) * xo + (cw * si) * yo
    return np.stack([x, y, z], axis=-1)                      # (n_time, 3)


def _sat_ecef_j2(sats, jd_utc: np.ndarray) -> np.ndarray:
    th = gmst_rad(jd_utc)                                    # (n_time,)
    c, s_ = np.cos(th), np.sin(th)
    out = np.empty((len(sats), len(jd_utc), 3))
    for k, s in enumerate(sats):
        t = (jd_utc - julian_date(s["epoch"])) * 86400.0
        r = _sat_eci_j2(s, t)
        out[k, :, 0] = c * r[:, 0] + s_ * r[:, 1]
        out[k, :, 1] = -s_ * r[:, 0] + c * r[:, 1]
        out[k, :, 2] = r[:, 2]
    return out


# ----------------------------------------------------------------------
# Backend 2: Skyfield / SGP4 (optional, not run where this file was written)
# ----------------------------------------------------------------------
def _sat_ecef_skyfield(sats, jd_utc: np.ndarray) -> np.ndarray:
    from skyfield.api import EarthSatellite, load
    ts = load.timescale()
    t = ts.tt_jd(jd_utc + 69.184 / 86400.0)   # TT = UTC + 69.184 s (37 leap s + 32.184 s)
    out = np.empty((len(sats), len(jd_utc), 3))
    for k, s in enumerate(sats):
        es = EarthSatellite(s["l1"], s["l2"], s["name"], ts)
        out[k] = es.at(t).frame_xyz(_itrs_frame()).km.T
    return out


def _itrs_frame():
    from skyfield.framelib import itrs
    return itrs


def sat_ecef(sats, jd_utc: np.ndarray, backend: str = "j2") -> np.ndarray:
    if backend == "j2":
        return _sat_ecef_j2(sats, jd_utc)
    if backend == "skyfield":
        return _sat_ecef_skyfield(sats, jd_utc)
    raise ValueError(backend)


# ----------------------------------------------------------------------
# Ground side and visibility
# ----------------------------------------------------------------------
def geodetic_to_ecef(lat_deg, lon_deg, h_km=0.0):
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    N = A_WGS84 / np.sqrt(1 - E2_WGS84 * np.sin(lat) ** 2)
    x = (N + h_km) * np.cos(lat) * np.cos(lon)
    y = (N + h_km) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - E2_WGS84) + h_km) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def elevation_and_range_ecef(user_lat_deg, user_lon_deg, h_km, sat_pos_ecef):
    """Returns elevation_deg, slant_km with shape (n_user, n_sat, n_time)."""
    user_lat_deg = np.asarray(user_lat_deg)
    user_lon_deg = np.asarray(user_lon_deg)
    u = geodetic_to_ecef(user_lat_deg, user_lon_deg, h_km)          # (n_user, 3)
    lat, lon = np.deg2rad(user_lat_deg), np.deg2rad(user_lon_deg)
    up = np.stack([np.cos(lat) * np.cos(lon),
                   np.cos(lat) * np.sin(lon),
                   np.sin(lat)], axis=-1)                           # (n_user, 3)
    d = sat_pos_ecef[None, :, :, :] - u[:, None, None, :]           # (U,S,T,3)
    rng = np.linalg.norm(d, axis=-1)
    sin_el = np.einsum("ustk,uk->ust", d, up) / rng
    return np.rad2deg(np.arcsin(np.clip(sin_el, -1, 1))), rng


def users_around(lat0, lon0, radius_km, n, rng):
    """n users uniformly in a disc of given radius around (lat0, lon0)."""
    r = radius_km * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    dlat = (r * np.sin(th)) / 111.32
    dlon = (r * np.cos(th)) / (111.32 * np.cos(np.deg2rad(lat0)))
    return lat0 + dlat, lon0 + dlon


# ----------------------------------------------------------------------
# Self-check
# ----------------------------------------------------------------------
def _check(path, backend):
    sats = read_tle(path)
    act = select_active(sats)
    print(f"{len(sats)} objects read, {len(act)} kept on the nominal orbit "
          f"(median {np.median([s['n_revday'] for s in sats]):.4f} rev/day)")
    t0 = dt.datetime(2026, 10, 15, 12, 0, tzinfo=dt.timezone.utc)
    jd = julian_date(t0) + np.arange(0, 1800, 30) / 86400.0
    pos = sat_ecef(act, jd, backend)
    alt = np.linalg.norm(pos, axis=-1) - RE
    print(f"altitude over the window: {alt.min():.0f}-{alt.max():.0f} km")
    if backend != "j2":
        ref = sat_ecef(act, jd, "j2")
        dkm = np.linalg.norm(pos - ref, axis=-1)
        print(f"|{backend} - j2| position difference: median {np.median(dkm):.1f} km, "
              f"max {dkm.max():.1f} km")


if __name__ == "__main__":
    if "--check" in sys.argv:
        path = sys.argv[sys.argv.index("--check") + 1] if len(sys.argv) > sys.argv.index("--check") + 1 else "iridium.tle"
        _check(path, "skyfield" if "--skyfield" in sys.argv else "j2")
    else:
        print(__doc__)
