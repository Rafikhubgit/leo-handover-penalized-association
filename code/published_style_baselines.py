"""
published_style_baselines.py -- two published-style association baselines.

Two association rules written from the *descriptions* in the literature, NOT
faithful reproductions of any specific implementation:

  MVT : "maximum visible/service time". Keep the serving (satellite, beam)
        while it stays visible; at forced reselection choose the satellite
        with the longest remaining visibility (counted inside the 60-slot
        window, so slots near the window end are truncated).
  TEG : time-expanded graph, shortest path (in the spirit of Hu et al.,
        IJSCN 2018). Per user, a dynamic program over the whole window picks
        the satellite sequence with the fewest satellite changes (a change
        costs 1; ties broken by a small preference for higher deterministic
        rate; resuming after a gap is free). It uses the deterministic
        geometry of ALL slots (non-causal beyond H) and ignores capacity;
        capacity conflicts are then resolved by the same greedy rule.

Both are used with the SAME power back-off as the other "+BO" policies
(real_geometry_experiments.with_backoff) and on the SAME worlds (seed,
geometry, fading) as the proposed rule. They are written from the published
descriptions and are not reproductions of any specific implementation.
"""
import numpy as np
import leo_sim as L

BIG = 1e6


def _remaining_visibility(world):
    vis = world.visible
    T = vis.shape[-1]
    rem = np.zeros(vis.shape, dtype=np.int32)
    rem[..., T - 1] = vis[..., T - 1]
    for t in range(T - 2, -1, -1):
        rem[..., t] = (rem[..., t + 1] + 1) * vis[..., t]
    return rem


def _det_rate(world):
    p = world.sc.p_max_sat_w / world.sc.n_beam
    return L.rate_mbps(world.gain0, p, world.sc)     # (U,S,T), no fading


def _plan_teg(world):
    vis = world.visible
    U, S, T = vis.shape
    rate = _det_rate(world)
    rmax = float(rate[vis].max()) if vis.any() else 1.0
    eps = 0.01
    planned = -np.ones((U, T), dtype=int)
    for u in range(U):
        ts = [t for t in range(T) if vis[u, :, t].any()]
        if not ts:
            continue
        n = len(ts)
        dp = np.full(S, np.inf)
        w0 = -eps * rate[u, :, ts[0]] / rmax
        dp[vis[u, :, ts[0]]] = w0[vis[u, :, ts[0]]]
        from_stay = np.zeros((n, S), dtype=bool)
        arg_prev = np.zeros(n, dtype=int)
        for i in range(1, n):
            t = ts[i]
            free = (ts[i] - ts[i - 1]) > 1
            best = float(dp.min()); arg = int(dp.argmin())
            arg_prev[i] = arg
            sw = best + (0.0 if free else 1.0)
            stay = dp if not free else np.full(S, np.inf)
            new = np.full(S, np.inf)
            v = vis[u, :, t]
            cand_stay = stay[v]
            use_stay = cand_stay <= sw
            val = np.where(use_stay, cand_stay, sw) - eps * rate[u, v, t] / rmax
            new[v] = val
            fs = np.zeros(S, dtype=bool); fs[np.where(v)[0]] = use_stay
            from_stay[i] = fs
            dp = new
        s = int(dp.argmin())
        for i in range(n - 1, -1, -1):
            planned[u, ts[i]] = s
            if i > 0 and not from_stay[i, s]:
                s = int(arg_prev[i])
    return planned


def _ctx(world):
    if not hasattr(world, "_draft"):
        world._draft = dict(rem=_remaining_visibility(world),
                            rate=_det_rate(world), plan=None)
    return world._draft


def policy_mvt(world, t, prev_assign):
    sc = world.sc
    c = _ctx(world)
    vis_t = world.visible[:, :, t]
    cands = []
    for u in range(sc.n_user):
        prev = prev_assign.get(u)
        for s in range(sc.n_sat):
            if not vis_t[u, s]:
                continue
            base = float(c["rem"][u, s, t]) + 1e-4 * float(c["rate"][u, s, t])
            for b in range(sc.n_beam):
                bonus = 0.0
                if prev is not None and prev[0] == s:
                    bonus = BIG + (BIG / 2 if prev[1] == b else 0.0)
                cands.append((base + bonus, u, s, b))
    assign = L._greedy_assign(cands, sc)
    active = {}
    for u, (s, b) in assign.items():
        active.setdefault(s, []).append(u)
    return assign, L._allocate_power_equal_share(active, sc)


def policy_teg(world, t, prev_assign):
    sc = world.sc
    c = _ctx(world)
    if c["plan"] is None:
        c["plan"] = _plan_teg(world)
    plan = c["plan"]
    vis_t = world.visible[:, :, t]
    cands = []
    for u in range(sc.n_user):
        prev = prev_assign.get(u)
        for s in range(sc.n_sat):
            if not vis_t[u, s]:
                continue
            planned = (plan[u, t] == s)
            base = float(c["rate"][u, s, t]) * 1e-3
            for b in range(sc.n_beam):
                sc_ = base + (BIG if planned else 0.0)
                if prev is not None and prev == (s, b):
                    sc_ += BIG / 2
                cands.append((sc_, u, s, b))
    assign = L._greedy_assign(cands, sc)
    active = {}
    for u, (s, b) in assign.items():
        active.setdefault(s, []).append(u)
    return assign, L._allocate_power_equal_share(active, sc)
