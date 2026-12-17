import numpy as np
from scipy.optimize import linprog
def report(t_raw, time_base, nominal=None):
    t = np.asarray(t_raw, float)
    dt = np.diff(t)
    P = nominal or float(np.median(dt))
    k = np.arange(len(t), dtype=float)
    a, b = np.polyfit(k, t, 1)
    r = t - (a * k + b)
    ratio = dt / P
    on_grid = np.abs(ratio - np.round(ratio)) < 1e-3
    vals, counts = np.unique(np.round(dt * 1e3, 2), return_counts=True)
    order = np.argsort(-counts)[:5]
    return {
        "n_frames": int(len(t)),
        "time_base": time_base,
        "median_dt_ms": float(np.median(dt) * 1e3),
        "dt_hist_ms": {f"{vals[i]:.2f}": int(counts[i]) for i in order},
        "gaps": int((ratio > 1.5).sum()),
        "grid_snapped": bool(on_grid.all() and time_base and time_base < 1e-4),
        "index_fit_period_ms": float(a * 1e3),
        "index_fit_resid_ms": [float(r.std() * 1e3), float(np.abs(r).max() * 1e3)],
        "index_minimax_ms": float(minimax_line(t)[1] * 1e3),
        "half_period_ms": float(P / 2 * 1e3),
    }

def minimax_line(t):
    t = np.asarray(t, float)
    k = np.arange(len(t), dtype=float)
    kc = k - k.mean()
    t0 = t.mean()
    one = np.ones_like(kc)
    A = np.vstack([np.c_[one, kc, -one], np.c_[-one, -kc, -one]])
    b = np.r_[t - t0, t0 - t]
    r = linprog([0, 0, 1], A_ub=A, b_ub=b, bounds=[(None, None), (None, None), (0, None)], method="highs")
    if not r.success:
        p = np.polyfit(kc, t - t0, 1)
        return t0 + p[1] + p[0] * kc, float(np.abs(t - t0 - p[1] - p[0] * kc).max())
    return t0 + r.x[0] + r.x[1] * kc, float(r.x[2])
def index_times(t_raw):
    return minimax_line(t_raw)[0]
