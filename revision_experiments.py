"""Revision experiments: unseen seeds, target shortfall, causal (sliding-window) TEG-DP."""
import json, numpy as np
import leo_sim as L, published_style_baselines as PB, tle_geometry as tg
import real_geometry_experiments as R

H = 3
def policy_teg_causal(world, t, prev):
    sc = world.sc; c = PB._ctx(world)
    vis, rate = world.visible, c["rate"]
    T = vis.shape[-1]; end = min(t + H, T)
    rmax = float(rate[vis].max()); eps = 0.01
    cands = []
    for u in range(sc.n_user):
        V = None
        for k in range(end - 1, t - 1, -1):
            v = vis[u, :, k]
            if not v.any():          # gap: resuming afterwards is free
                if V is not None:
                    V = np.full(v.shape, V.min())
                continue
            cost = np.where(v, -eps * rate[u, :, k] / rmax, np.inf)
            if V is not None:
                free = not vis[u, :, k + 1].any()
                cost = cost + (np.full(v.shape, V.min()) if free
                               else np.minimum(V, V.min() + 1.0))
            V = cost
        now = vis[u, :, t]
        plan = None
        if now.any():
            tot = V.copy()
            p = prev.get(u)
            if p is not None:
                tot = tot + 1.0; tot[p[0]] -= 1.0
            tot[~now] = np.inf
            plan = int(np.argmin(tot))
        for s in np.where(now)[0]:
            base = float(rate[u, s, t]) * 1e-3
            for b in range(sc.n_beam):
                x = base + (PB.BIG if s == plan else 0.0)
                if prev.get(u) == (s, b): x += PB.BIG / 2
                cands.append((x, u, int(s), b))
    a = L._greedy_assign(cands, sc)
    act = {}
    for u, (s, b) in a.items(): act.setdefault(s, []).append(u)
    return a, L._allocate_power_equal_share(act, sc)

def tracked(policy, log, **kw):
    """Count served user-slots whose realised rate is below the back-off target."""
    def f(world, t, prev):
        a, p = policy(world, t, prev, **kw)
        sc = world.sc; fg = L.full_gain(world); act = {}
        for u, (s, b) in a.items(): act.setdefault(s, []).append(u)
        cap = L._allocate_power_equal_share(act, sc)
        for u, (s, b) in a.items():
            g = np.array(fg[u, s, t])
            tgt = max(sc.r_min_mbps, 0.85 * float(L.rate_mbps(g, np.array(cap[u]), sc)))
            got = float(L.rate_mbps(g, np.array(p[u]), sc))
            log.append((got < tgt - 1e-6, got < sc.r_min_mbps - 1e-6))
        return a, p
    return f

def policies():
    return {
        "nearest": (R.with_backoff(L.policy_nearest_visible), {}),
        "maxcn0": (R.with_backoff(L.policy_max_cn0), {}),
        "mvt": (R.with_backoff(PB.policy_mvt), {}),
        "teg": (R.with_backoff(PB.policy_teg), {}),
        "teg_causal": (R.with_backoff(policy_teg_causal), {}),
        "a20": (L.policy_proposed, dict(alpha=20, horizon=H)),
        "a35": (L.policy_proposed, dict(alpha=35, horizon=H)),
    }

out = {}
for name, cfg in R.CONSTELLATIONS.items():
    sats = tg.select_active(tg.read_tle(cfg["file"]), tol=cfg["tol"])
    for label, seeds in (("main", range(2026, 2036)), ("unseen", range(2036, 2046))):
        rows, short = {}, {}
        for seed in seeds:
            w = R.make_world(sats, cfg["mask"], seed, backend="skyfield")
            for k, (f, kw) in policies().items():
                log = []
                r = L.run_policy(w, tracked(f, log, **kw))
                m = R.metrics(r)
                m["users_below_rmin"] = float((r.per_user_mean_rate < 2.0).mean())
                m["slot_below_target"] = float(np.mean([x[0] for x in log]))
                rows.setdefault(k, []).append(m)
        out[f"{name}/{label}"] = rows
        print("==", name, label)
        for k, v in rows.items():
            A = R.agg(v)
            print(f"{k:11s}" + " ".join(f"{q}={A[q][0]:.4f}±{A[q][1]:.4f}" for q in
                  ("rate","p5","sat_ho","ho","energy","jain","availability","slot_below_target","users_below_rmin")))
        for a in ("a20","a35"):
            for b in ("nearest","teg","teg_causal","mvt"):
                s=[]
                for q in ("rate","sat_ho"):
                    d=[x[q]-y[q] for x,y in zip(rows[a],rows[b])]
                    lo,hi=R.bootstrap_ci(d,seed=20261222)
                    s.append(f"{q} {np.mean(d):+.2f} [{lo:+.2f},{hi:+.2f}]")
                print(f"  {a}-{b}: "+"; ".join(s))
json.dump(out, open("revision_results.json","w"), indent=1)
