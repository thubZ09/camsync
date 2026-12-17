import json
import subprocess
import av
import cv2
import numpy as np
from .ball import BallParams, BallTracker

def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    tags = {**info["format"].get("tags", {}), **v.get("tags", {})}
    rot = 0.0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = float(sd["rotation"])
    num, den = (int(x) for x in v["time_base"].split("/"))
    fnum, fden = (int(x) for x in v["avg_frame_rate"].split("/"))
    return {
        "path": path,
        "codec": v["codec_name"],
        "width": int(v["width"]),
        "height": int(v["height"]),
        "time_base": num / den,
        "avg_fps": fnum / fden if fden else float("nan"),
        "rotation": rot,
        "make": tags.get("com.apple.quicktime.make", tags.get("make", "")),
        "model": tags.get("com.apple.quicktime.model", tags.get("model", "")),
    }
def regularize_times(t, quantum, block=512):
    t = np.asarray(t, float)
    if len(t) < 8 or quantum <= 0:
        return t.copy(), np.zeros(len(t), bool)
    dt = np.diff(t)
    period = np.median(dt)
    breaks = np.where(dt > 1.5 * period)[0] + 1
    out = t.copy()
    done = np.zeros(len(t), bool)
    tol = 0.6 * quantum + 1e-9
    for seg in np.split(np.arange(len(t)), breaks):
        pieces = [seg] if len(seg) <= block else np.array_split(seg, int(np.ceil(len(seg) / block)))
        for p in pieces:
            if len(p) < 8:
                continue
            k = np.arange(len(p), dtype=float)
            a, b = np.polyfit(k, t[p], 1)
            fit = a * k + b
            if np.abs(t[p] - fit).max() <= tol:
                out[p] = fit
                done[p] = True
    return out, done

def extract(path, params=None, scale=0.5, regularize=True, progress=None):
    params = params or BallParams()
    meta = probe(path)
    tracker = BallTracker(params, scale)
    times, rows = [], []
    with av.open(path) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        tb = float(s.time_base)
        w = int(round(meta["width"] * scale / 2) * 2)
        h = int(round(meta["height"] * scale / 2) * 2)
        for i, f in enumerate(c.decode(s)):
            if f.pts is None:
                continue
            rgb = f.to_ndarray(format="rgb24", width=w, height=h)
            times.append(f.pts * tb)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rows.append(gray.mean(1).astype(np.float32))
            tracker.update(rgb, gray)
            if progress and i % 1000 == 0:
                progress(i)
    t_raw = np.asarray(times)
    order = np.argsort(t_raw, kind="stable")
    t_raw = t_raw[order]
    obs = tracker.result()[order]
    rows = np.asarray(rows)[order]
    t, reg = regularize_times(t_raw, meta["time_base"]) if regularize else (t_raw.copy(), np.zeros(len(t_raw), bool))
    return {
        "t": t,
        "t_raw": t_raw,
        "regularized": reg,
        "x": obs[:, 0] / scale,
        "y": obs[:, 1] / scale,
        "r": obs[:, 2] / scale,
        "rows": rows,
        "meta": meta,
        "scale": scale,
    }

def save(path, d):
    np.savez_compressed(path, **{k: v for k, v in d.items() if k != "meta"}, meta=json.dumps(d["meta"]))
def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    d["scale"] = float(d["scale"])
    return d
