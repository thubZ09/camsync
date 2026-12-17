import numpy as np
def _arr(events, key):
    return np.array([e[key] for e in events], float)

def coarse_offset(ta, tb, tol=0.05, center=None, radius=None, max_lag=60.0):
    d = (ta[:, None] - tb[None, :]).ravel()
    if center is not None:
        d = d[np.abs(d - center) <= radius]
    else:
        d = d[np.abs(d) <= max_lag]
    if len(d) == 0:
        return None
    d.sort()
    counts = np.searchsorted(d, d + tol, "right") - np.arange(len(d))
    i = int(np.argmax(counts))
    best = float(np.median(d[i : i + counts[i]]))
    far = np.abs(d - best) > 2 * tol
    second = int(counts[far].max()) if far.any() else 0
    return {"offset": best, "votes": int(counts[i]), "runner_up": second}

def match(ta, tb, offset, drift, tref, tol):
    pred = tb + offset + drift * (tb - tref)
    ia = np.searchsorted(ta, pred)
    pairs = []
    for j, p in enumerate(pred):
        cand = [i for i in (ia[j] - 1, ia[j]) if 0 <= i < len(ta)]
        if not cand:
            continue
        i = min(cand, key=lambda i: abs(ta[i] - p))
        if abs(ta[i] - p) > tol:
            continue
        back = tb + offset + drift * (tb - tref)
        if int(np.argmin(np.abs(back - ta[i]))) == j:
            pairs.append((i, j))
    return np.array(pairs, int).reshape(-1, 2)

def _design(tb, ua, ub, tref, readout):
    cols = [np.ones_like(tb), tb - tref]
    if readout:
        cols += [-ua, ub]
    return np.stack(cols, 1)

def _wls(X, y, w, prior=None):
    if prior:
        P = np.zeros((len(prior), X.shape[1]))
        for i, (c, _, _) in enumerate(prior):
            P[i, c] = 1.0
        X = np.vstack([X, P])
        y = np.concatenate([y, [m for _, m, _ in prior]])
        w = np.concatenate([w, [1 / s**2 for _, _, s in prior]])
    Xw = X * w[:, None]
    G = X.T @ Xw
    beta = np.linalg.solve(G, Xw.T @ y)
    return beta, np.linalg.inv(G)

def robust_fit(ta, tb, sa, sb, ua, ub, tref, readout, floor=2e-4, huber=2.5, cut=4.0, iters=30, prior=None):
    X = _design(tb, ua, ub, tref, readout)
    y = ta - tb
    s = np.sqrt(sa**2 + sb**2 + floor**2)
    w = 1 / s**2
    rw = np.ones_like(y)
    for _ in range(iters):
        beta, cov = _wls(X, y, w * rw, prior)
        z = (y - X @ beta) / s
        scale = max(1.0, 1.4826 * np.median(np.abs(z)))
        new = np.minimum(1.0, huber * scale / np.maximum(np.abs(z), 1e-12))
        if np.allclose(new, rw, atol=1e-6):
            break
        rw = new
    inl = np.abs(z) <= cut * scale
    beta, cov = _wls(X[inl], y[inl], w[inl], prior)
    r = y - X @ beta
    z = r / s
    dof = max(int(inl.sum()) - X.shape[1], 1)
    chi2 = float((z[inl] ** 2).sum() / dof)
    return beta, cov, r, z, inl, chi2

def clusters(tb, gap=1.5):
    order = np.argsort(tb)
    lab = np.empty(len(tb), int)
    lab[order] = np.concatenate([[0], np.cumsum(np.diff(tb[order]) > gap)])
    return lab

def _bootstrap(X, y, w, n=2000, seed=0, groups=None, prior=None):
    rng = np.random.default_rng(seed)
    groups = np.arange(len(y)) if groups is None else groups
    ids = np.unique(groups)
    members = [np.where(groups == g)[0] for g in ids]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(ids), len(ids))
        k = np.concatenate([members[i] for i in pick])
        Xk = X[k]
        if prior is None and np.linalg.matrix_rank(Xk) < X.shape[1]:
            continue
        out.append(_wls(Xk, y[k], w[k], prior)[0])
    return np.array(out)

def n_flash_pairs(ev_a, ev_b, pairs):
    return int(sum(ev_a[i]["kind"].startswith("flash") and ev_b[j]["kind"].startswith("flash") for i, j in pairs))

def synchronize(ev_a, ev_b, prior=None, tol=0.05, readout="auto", period_a=None, period_b=None, bootstrap=2000, min_flash=4):
    ev_a = sorted(ev_a, key=lambda e: e["t"])
    ev_b = sorted(ev_b, key=lambda e: e["t"])
    ta, tb = _arr(ev_a, "t"), _arr(ev_b, "t")
    if len(ta) < 3 or len(tb) < 3:
        raise ValueError("need at least 3 events per camera")
    co = coarse_offset(ta, tb, tol, *(prior if prior else (None, None)))
    if co is None:
        raise ValueError("no offset candidate")
    tref = float(np.median(tb))
    offset, drift = co["offset"], 0.0
    use_ro = False
    for it in range(4):
        pairs = match(ta, tb, offset, drift, tref, tol if it == 0 else max(tol / 4, 0.01))
        if len(pairs) < 3:
            raise ValueError("fewer than 3 matched events")
        if readout == "auto":
            use_ro = n_flash_pairs(ev_a, ev_b, pairs) >= min_flash
        else:
            use_ro = bool(readout)
        pa, pb = period_a or 1 / 60, period_b or 1 / 60
        ro_prior = [(2, pa / 2, pa / 2), (3, pb / 2, pb / 2)] if use_ro else None
        A = [ev_a[i] for i in pairs[:, 0]]
        B = [ev_b[j] for j in pairs[:, 1]]
        args = (_arr(A, "t"), _arr(B, "t"), _arr(A, "sigma"), _arr(B, "sigma"), _arr(A, "u"), _arr(B, "u"), tref, use_ro)
        beta, cov, r, z, inl, chi2 = robust_fit(*args, prior=ro_prior)
        offset, drift = float(beta[0]), float(beta[1])
    scale = max(chi2, 1.0)
    se = np.sqrt(np.diag(cov) * scale)
    X = _design(args[1], args[4], args[5], tref, use_ro)[inl]
    y = (args[0] - args[1])[inl]
    w = 1 / (args[2] ** 2 + args[3] ** 2 + 2e-4**2)[inl]
    groups = clusters(args[1][inl])
    boot = _bootstrap(X, y, w, bootstrap, groups=groups, prior=ro_prior) if bootstrap else np.empty((0, X.shape[1]))
    half = np.argsort(args[1][inl])
    split = None
    if inl.sum() >= 8:
        h1, h2 = half[: len(half) // 2], half[len(half) // 2 :]
        b1 = _wls(X[h1], y[h1], w[h1], ro_prior)[0] if ro_prior or np.linalg.matrix_rank(X[h1]) == X.shape[1] else None
        b2 = _wls(X[h2], y[h2], w[h2], ro_prior)[0] if ro_prior or np.linalg.matrix_rank(X[h2]) == X.shape[1] else None
        if b1 is not None and b2 is not None:
            split = float(b1[0] - b2[0])
    meas = (args[2] ** 2 + args[3] ** 2)[inl]
    sig_pair = np.sqrt(meas)
    sharp = sig_pair <= 1e-3
    excess = float(np.sqrt(max(np.var(r[inl]) - meas.mean(), 0.0)))
    res = {
        "offset_s": offset,
        "offset_se_s": float(se[0]),
        "tref_b_s": tref,
        "drift": drift,
        "drift_se": float(se[1]),
        "drift_ppm": drift * 1e6,
        "drift_ms_per_min": drift * 60e3,
        "readout_estimated": use_ro,
        "readout_a_s": float(beta[2]) if use_ro else None,
        "readout_b_s": float(beta[3]) if use_ro else None,
        "readout_se_s": [float(se[2]), float(se[3])] if use_ro else None,
        "readout_informed": bool(use_ro and se[2] < 0.25 * pa and se[3] < 0.25 * pb),
        "n_flash_pairs": n_flash_pairs(ev_a, ev_b, pairs),
        "n_events_a": len(ev_a),
        "n_events_b": len(ev_b),
        "n_matched": int(len(pairs)),
        "n_clusters": int(len(np.unique(groups))),
        "unmatched_a": int(len(ev_a) - len(pairs)),
        "unmatched_b": int(len(ev_b) - len(pairs)),
        "n_inliers": int(inl.sum()),
        "chi2_dof": chi2,
        "residual_rms_ms": float(np.sqrt(np.mean(r[inl] ** 2)) * 1e3),
        "residual_mad_ms": float(1.4826 * np.median(np.abs(r[inl] - np.median(r[inl]))) * 1e3),
        "residual_max_ms": float(np.abs(r[inl]).max() * 1e3),
        "excess_jitter_ms": excess * 1e3,
        "scatter_sharp_ms": float(np.sqrt(np.mean(r[inl][sharp] ** 2)) * 1e3) if sharp.sum() >= 5 else None,
        "n_sharp": int(sharp.sum()),
        "scatter_robust_ms": float(1.4826 * np.median(np.abs(r[inl] - np.median(r[inl]))) * 1e3),
        "coarse": co,
        "split_half_offset_diff_ms": None if split is None else split * 1e3,
        "pairs": [
            {"ta": float(a["t"]), "tb": float(b["t"]), "kind": a["kind"], "res_ms": float(rr * 1e3), "z": float(zz), "inlier": bool(ii)}
            for a, b, rr, zz, ii in zip(A, B, r, z, inl)
        ],
    }
    if len(boot) and len(np.unique(groups)) >= 5:
        lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
        dlo, dhi = np.percentile(boot[:, 1], [2.5, 97.5])
        res["offset_ci95_s"] = [float(lo), float(hi)]
        res["drift_ppm_ci95"] = [float(dlo * 1e6), float(dhi * 1e6)]
        res["offset_se_cluster_s"] = float(boot[:, 0].std())
        res["offset_se_s"] = max(res["offset_se_s"], res["offset_se_cluster_s"])
        res["drift_se"] = max(res["drift_se"], float(boot[:, 1].std()))
    if not use_ro:
        ua = np.mean([e["u"] for e in A])
        ub = np.mean([e["u"] for e in B])
        res["readout_bias_bound_ms"] = float(max(pa * ua, pb * ub) * 1e3)
        res["offset_total_se_s"] = float(np.hypot(res["offset_se_s"], max(pa * ua, pb * ub) / np.sqrt(3)))
    else:
        res["offset_total_se_s"] = res["offset_se_s"]
    return res

def compose(r, t):
    return t + r["offset_s"] + r["drift"] * (t - r["tref_b_s"])

def closure(r_ab, r_bc, r_ca, t_a):
    t_c = compose(r_ca, t_a)
    t_b = compose(r_bc, t_c)
    back = compose(r_ab, t_b)
    err = back - t_a
    se = np.sqrt(r_ab["offset_se_s"] ** 2 + r_bc["offset_se_s"] ** 2 + r_ca["offset_se_s"] ** 2)
    return {"closure_ms": float(np.mean(err) * 1e3), "closure_slope_ppm": float(np.polyfit(t_a, err, 1)[0] * 1e6) if len(t_a) > 1 else 0.0, "se_ms": float(se * 1e3), "z": float(np.mean(err) / se)}

def three_cornered_hat(rms_ab, rms_bc, rms_ca):
    v = np.array([rms_ab, rms_bc, rms_ca], float) ** 2
    a = (v[0] + v[2] - v[1]) / 2
    b = (v[0] + v[1] - v[2]) / 2
    c = (v[1] + v[2] - v[0]) / 2
    return {k: float(np.sqrt(x)) if x >= 0 else float("nan") for k, x in zip("abc", (a, b, c))}
