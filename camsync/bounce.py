import numpy as np
def hinge_basis(tau, h):
    tau = np.asarray(tau, float)
    one = np.ones_like(tau)
    if h <= 0:
        n = np.minimum(tau, 0.0)
        p = np.maximum(tau, 0.0)
        return np.stack([one, n, p, n * n, p * p], -1)
    lo, hi = tau - h, tau + h
    w = hi - lo
    bn = np.minimum(hi, 0.0)
    ap = np.maximum(lo, 0.0)
    neg = lo < 0
    pos = hi > 0
    m1 = np.where(neg, (bn**2 - lo**2) / 2, 0.0) / w
    q1 = np.where(neg, (bn**3 - lo**3) / 3, 0.0) / w
    m2 = np.where(pos, (hi**2 - ap**2) / 2, 0.0) / w
    q2 = np.where(pos, (hi**3 - ap**3) / 3, 0.0) / w
    return np.stack([one, m1, m2, q1, q2], -1)

def _solve(t, Y, tb, h, period):
    A = hinge_basis((t[None, :] - tb[:, None]) / period, h / period)
    At = A.transpose(0, 2, 1)
    G = At @ A + 1e-10 * np.eye(5)
    coef = np.linalg.solve(G, At @ Y[None])
    res = Y[None] - A @ coef
    return (res**2).sum((1, 2)), coef

def residuals(t, Y, period, t_hat, exposure):
    Y = np.asarray(Y, float).reshape(len(t), -1)
    A = hinge_basis((np.asarray(t, float) - t_hat) / period, exposure / 2 / period)
    coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    return np.sqrt(((Y - A @ coef) ** 2).sum(1))

def fit_robust(t, Y, period, max_drop=2, k=4.0, min_points=9, **kw):
    t = np.asarray(t, float)
    Y = np.asarray(Y, float).reshape(len(t), -1)
    keep = np.ones(len(t), bool)
    r = fit_bounce(t, Y, period, **kw)
    for _ in range(max_drop):
        if r is None or keep.sum() <= min_points:
            break
        res = residuals(t[keep], Y[keep], period, r["t"], r["exposure"])
        scale = 1.4826 * np.median(res) + 1e-9
        worst = int(np.argmax(res))
        if res[worst] <= k * scale:
            break
        idx = np.where(keep)[0][worst]
        keep[idx] = False
        r = fit_bounce(t[keep], Y[keep], period, **kw)
    if r is not None:
        r["dropped"] = int((~keep).sum())
    return r

def fit_bounce(t, Y, period, exposures=None, span=1.5, step=2e-4, model_exposure=True):
    t = np.asarray(t, float)
    Y = np.asarray(Y, float).reshape(len(t), -1)
    n, C = Y.shape
    t0 = t[np.argmax(Y[:, 0])]
    tb = t0 + np.arange(-span * period, span * period + step / 2, step)
    if exposures is None:
        exposures = np.linspace(0.0, period, 9) if model_exposure else np.array([0.0])
    cost = np.empty((len(exposures), len(tb)))
    for i, e in enumerate(exposures):
        cost[i] = _solve(t, Y, tb, e / 2, period)[0]
    prof = cost.min(0)
    j = int(np.argmin(prof))
    if j == 0 or j == len(tb) - 1:
        return None
    c0, c1, c2 = prof[j - 1], prof[j], prof[j + 1]
    den = c0 - 2 * c1 + c2
    shift = 0.5 * (c0 - c2) / den if den > 0 else 0.0
    t_hat = tb[j] + shift * step
    e_hat = exposures[int(np.argmin(cost[:, j]))]
    sse, coef = _solve(t, Y, np.array([t_hat]), e_hat / 2, period)
    dof = n * C - (5 * C + 2)
    if dof <= 0:
        return None
    s2 = max(sse[0] / dof, 1e-12)
    win = np.abs(tb - t_hat) <= 0.25 * period
    if win.sum() < 5:
        return None
    a2 = np.polyfit(tb[win] - t_hat, prof[win], 2)[0]
    if a2 <= 0:
        return None
    sigma = float(np.sqrt(s2 / a2))
    tau = t - t_hat
    return {
        "t": float(t_hat),
        "sigma": sigma,
        "exposure": float(e_hat),
        "rms_px": float(np.sqrt(s2)),
        "n_before": int((tau < -e_hat / 2).sum()),
        "n_after": int((tau > e_hat / 2).sum()),
        "contact": coef[0, 0, :].tolist(),
    }

def candidate_windows(t, y, min_step=3.0, side=6, min_side=3):
    ok = np.isfinite(y)
    out = []
    n = len(y)
    k = 2
    while k < n - 2:
        if not ok[k - 2:k + 3].all():
            k += 1
            continue
        if y[k] >= y[k - 1] and y[k] >= y[k + 1] and y[k] - y[k - 2] > 2 * min_step and y[k] - y[k + 2] > 2 * min_step:
            lo = k
            while lo - 1 >= 0 and k - (lo - 1) <= side and ok[lo - 1] and y[lo - 1] < y[lo]:
                lo -= 1
            hi = k
            while hi + 1 < n and (hi + 1) - k <= side and ok[hi + 1] and y[hi + 1] < y[hi]:
                hi += 1
            if k - lo >= min_side and hi - k >= min_side:
                out.append(np.arange(lo, hi + 1))
                k = hi
        k += 1
    return out

def channel(d, name):
    return -d[name[1:]] if name.startswith("-") else d[name]

def find_bounces(d, period=None, channels=("yd", "xd"), min_step=8.0, side=6, min_side=3, model_exposure=True, max_sigma=None):
    t = d["t"]
    if period is None:
        period = float(np.median(np.diff(t)))
    H = d["meta"]["height"]
    trigger = channel(d, channels[0])
    events = []
    for idx in candidate_windows(t, trigger, min_step, side, min_side):
        Y = np.stack([channel(d, c)[idx] for c in channels], 1)
        if not np.isfinite(Y).all():
            continue
        r = fit_robust(t[idx], Y, period, model_exposure=model_exposure)
        if r is None or r["n_before"] < 2 or r["n_after"] < 2:
            continue
        if max_sigma is not None and r["sigma"] > max_sigma:
            continue
        r["u"] = float(np.interp(r["t"], t[idx], d["y"][idx]) / H)
        r["kind"] = "bounce"
        r["frames"] = [int(idx[0]), int(idx[-1])]
        events.append(r)
    return events
