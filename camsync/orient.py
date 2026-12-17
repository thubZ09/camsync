import numpy as np
AXES = {"+y": (1, 1), "-y": (1, -1), "+x": (0, 1), "-x": (0, -1)}
EXPECTED = {0: "+y", 180: "-y", -180: "-y"}

def gravity_axis(d, min_count=30):
    t = d["t"]
    P = np.stack([d["x"], d["y"]], 1)
    ok = np.isfinite(P).all(1)
    k = np.where(ok[:-2] & ok[1:-1] & ok[2:])[0]
    if len(k) < min_count:
        return None, 0.0
    h1 = t[k + 1] - t[k]
    h2 = t[k + 2] - t[k + 1]
    a = 2 * ((P[k + 2] - P[k + 1]) / h2[:, None] - (P[k + 1] - P[k]) / h1[:, None]) / (h1 + h2)[:, None]
    med = np.median(a, 0)
    mad = 1.4826 * np.median(np.abs(a - med), 0) / np.sqrt(len(k))
    i = int(np.argmax(np.abs(med) / (mad + 1e-9)))
    snr = float(np.abs(med[i]) / (mad[i] + 1e-9))
    return ("+" if med[i] > 0 else "-") + "xy"[i], snr

def orient(d, min_snr=4.0):
    W, H = d["meta"]["width"], d["meta"]["height"]
    axis, snr = gravity_axis(d)
    meta_axis = EXPECTED.get(int(round(d["meta"].get("rotation", 0.0))))
    chosen = axis if axis is not None and snr >= min_snr else (meta_axis or "+y")
    x, y = d["x"], d["y"]
    if chosen == "+y":
        xd, yd = x, y
    elif chosen == "-y":
        xd, yd = W - x, H - y
    elif chosen == "+x":
        xd, yd = H - y, x
    else:
        xd, yd = y, W - x
    out = dict(d)
    out["xd"], out["yd"] = xd, yd
    out["orientation"] = {"gravity_axis": axis, "snr": snr, "metadata_axis": meta_axis, "used": chosen, "agree": meta_axis is None or axis is None or meta_axis == axis}
    return out
