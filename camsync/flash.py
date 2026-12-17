import numpy as np
def _crossing(p):
    s = np.sign(p - 0.5)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return None
    slope = np.abs(p[idx + 1] - p[idx])
    i = idx[np.argmax(slope)]
    return i + (0.5 - p[i]) / (p[i + 1] - p[i])

def find_flashes(t, rows, k_sigma=8.0, min_rel=0.03, ext_sigma=5.0, min_contrast=0.5, sigma_floor=1e-4, max_len=3):
    rows = np.asarray(rows, float)
    n, R = rows.shape
    g = rows.mean(1)
    d = np.diff(g)
    mad = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9
    thr = max(k_sigma * mad, min_rel * np.median(g))
    low = ext_sigma * mad
    big = np.where(np.abs(d) > thr)[0]
    events, used = [], np.zeros(len(d), bool)
    for i in big:
        if used[i]:
            continue
        sgn = np.sign(d[i])
        lo, hi = i, i
        while lo - 1 >= 0 and np.sign(d[lo - 1]) == sgn and abs(d[lo - 1]) > low:
            lo -= 1
        while hi + 1 < len(d) and np.sign(d[hi + 1]) == sgn and abs(d[hi + 1]) > low:
            hi += 1
        used[lo:hi + 1] = True
        k0, k1 = lo + 1, hi
        if hi - lo + 1 > max_len or lo < 1 or hi + 2 > n - 1:
            continue
        base, full = rows[lo], rows[hi + 1]
        span = full - base
        valid = np.where(np.abs(span) > min_contrast * np.abs(span).max())[0]
        if len(valid) < R // 2:
            continue
        hit = None
        for k in range(k0, k1 + 1):
            p = (rows[k, valid] - base[valid]) / span[valid]
            c = _crossing(p)
            if c is not None:
                hit = (k, np.interp(c, np.arange(len(valid)), valid))
                break
        if hit is None:
            continue
        k, c = hit
        events.append({
            "t": float(t[k]),
            "u": float((c + 0.5) / R),
            "sigma": sigma_floor,
            "kind": "flash_on" if sgn > 0 else "flash_off",
            "frames": [int(k0), int(k1)],
        })
    return events
