import json
from fractions import Fraction
import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

def _pairs(run_dir):
    r = json.load(open(f"{run_dir}/sync.json"))
    e = json.load(open(f"{run_dir}/events.json"))
    sa = {round(x["t"], 5): x["sigma"] for x in e["a"]}
    sb = {round(x["t"], 5): x["sigma"] for x in e["b"]}
    p = r["pairs"]
    tb = np.array([q["tb"] for q in p])
    ta = np.array([q["ta"] for q in p])
    res = np.array([q["res_ms"] for q in p])
    sig = np.array([np.hypot(sa.get(round(q["ta"], 5), 0), sb.get(round(q["tb"], 5), 0)) * 1e3 for q in p])
    inl = np.array([q["inlier"] for q in p])
    return r, ta, tb, res, sig, inl

def scatter(res, sig, sharp=1.0):
    m = sig <= sharp
    rob = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    return (float(np.sqrt(np.mean(res[m] ** 2))) if m.any() else float("nan")), int(m.sum()), rob

def figures(run_dirs, labels, out_dir, speed=10.0, fps=20.0):
    data = [(_pairs(d), lab, COLORS[i % len(COLORS)]) for i, (d, lab) in enumerate(zip(run_dirs, labels))]
    fig, axes = plt.subplots(len(data), 1, figsize=(10, 3.2 * len(data)), squeeze=False)
    for ax, ((r, ta, tb, res, sig, inl), lab, c) in zip(axes[:, 0], data):
        t = tb - tb.min()
        ax.axhspan(-1, 1, color="0.9", zorder=0)
        ax.errorbar(t[inl], res[inl], yerr=sig[inl], fmt="o", ms=4, color=c, ecolor=c, alpha=0.8, capsize=2)
        ax.plot(t[~inl], res[~inl], "x", color="k")
        ax.axhline(0, color="k", lw=0.6)
        sh, n, rob = scatter(res[inl], sig[inl])
        sharp_txt = f"{sh:.2f} ms rms on {n} sharp bounces (fit σ ≤ 1 ms)" if n >= 5 else f"too few sharp bounces ({n})"
        ax.set_title(f"{lab}: {inl.sum()} bounces | residual scatter: {sharp_txt}, robust {rob:.2f} ms, all {r['residual_rms_ms']:.2f} ms", fontsize=9)
        ax.set_ylabel("residual (ms)")
    axes[-1, 0].set_xlabel("time in recording (s)")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/residuals_vs_time.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for (r, ta, tb, res, sig, inl), lab, c in data:
        x = tb - r["tref_b_s"]
        y = (ta - tb - r["offset_s"]) * 1e3
        ax.errorbar(x[inl], y[inl], yerr=sig[inl], fmt="o", ms=3.5, color=c, alpha=0.7, capsize=1.5)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, r["drift"] * xs * 1e3, color=c, lw=2, label=f"{lab}: {r['drift_ppm']:.1f} ppm ({r['drift_ms_per_min']:.2f} ms/min)")
        ci = r.get("drift_ppm_ci95")
        if ci:
            ax.fill_between(xs, ci[0] * 1e-6 * xs * 1e3, ci[1] * 1e-6 * xs * 1e3, color=c, alpha=0.12)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("time from reference (s)")
    ax.set_ylabel("clock difference minus offset (ms)")
    ax.set_title("Relative clock drift between the two phones (band = 95% cluster-bootstrap CI)", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/drift.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(-12, 12.5, 1.0)
    for (r, ta, tb, res, sig, inl), lab, c in data:
        sh, n, rob = scatter(res[inl], sig[inl])
        sharp_txt = f", sharp {sh:.2f} ms (n={n})" if n >= 5 else ""
        ax.hist(res[inl], bins=bins, color=c, alpha=0.5, label=f"{lab}: n={inl.sum()}, robust {rob:.2f} ms{sharp_txt}")
    ax.set_xlabel("residual (ms)")
    ax.set_ylabel("bounces")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/residual_hist.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    minutes = np.linspace(0, 45, 400)
    sampling = 1e3 / fps / np.sqrt(12) * speed / 10
    ax.axhline(sampling, color="0.4", ls="--", label=f"nearest-frame sampling at {fps:.0f} fps: {sampling:.1f} cm rms")
    r0, _, _, res0, sig0, inl0 = data[0][0]
    sh0, _, _ = scatter(res0[inl0], sig0[inl0])
    drift_cm = abs(r0["drift"]) * minutes * 60 * speed * 100
    ax.plot(minutes, drift_cm, color=data[0][2], lw=2, label=f"free-running drift, {data[0][1]} ({abs(r0['drift_ppm']):.1f} ppm)")
    ax.axhline(sh0 * speed / 10, color=data[0][2], ls=":", label=f"residual scatter, {data[0][1]} (upper bound on jitter): {sh0 * speed / 10:.1f} cm")
    cross = sh0 / (abs(r0["drift"]) * 60e3)
    ax.axvline(cross, color=data[0][2], lw=0.8, alpha=0.6)
    ax.annotate(f"drift exceeds scatter after {cross * 60:.0f} s", (cross, 30), xytext=(cross + 2, 30), fontsize=8)
    ax.axhline(speed * 100 / fps, color="k", lw=0.8, label=f"one frame at {fps:.0f} fps: {speed * 100 / fps:.0f} cm")
    ax.set_xlabel("minutes since last synchronisation")
    ax.set_ylabel(f"position error at {speed:.0f} m/s (cm)")
    ax.set_ylim(0, max(60, speed * 100 / fps * 1.2))
    ax.set_title("What the measured timing means for an offside call", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fair_error_budget.png", dpi=150)
    plt.close(fig)

ROT = {"+y": None, "-y": cv2.ROTATE_180, "+x": cv2.ROTATE_90_COUNTERCLOCKWISE, "-x": cv2.ROTATE_90_CLOCKWISE}
def _frames(path):
    c = av.open(path)
    s = c.streams.video[0]
    s.codec_context.thread_type = "AUTO"
    tb = float(s.time_base)
    for f in c.decode(s):
        if f.pts is not None:
            yield f.pts * tb, f.to_ndarray(format="bgr24")
    c.close()

def _to_display(img, axis):
    code = ROT.get(axis)
    return img if code is None else cv2.rotate(img, code)

def _pt_display(x, y, W, H, axis):
    if axis == "-y":
        return W - x, H - y
    if axis == "+x":
        return y, W - x
    if axis == "-x":
        return H - y, x
    return x, y

def _put(img, text, org, scale=0.6, color=(255, 255, 255)):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 5), (x + w + 4, y + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

def _windows(times, pad, t0, t1):
    if t0 is not None:
        return [(t0, t1)]
    w = sorted((t - pad, t + pad) for t in times)
    out = []
    for a, b in w:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out

def render(run_dir, video_a, video_b, npz_a, npz_b, out_path, start=None, duration=None, pad=0.5, width=960, out_fps=15, trail=12, labels=("iPhone", "Vivo")):
    from .video import load
    r = json.load(open(f"{run_dir}/sync.json"))
    da, db = load(npz_a), load(npz_b)
    ax_a = r["orientation_a"]["used"]
    ax_b = r["orientation_b"]["used"]
    off, drift, tref = r["offset_s"], r["drift"], r["tref_b_s"]
    pairs = [p for p in r["pairs"] if p["inlier"]]
    windows = _windows([p["ta"] for p in pairs], pad, start, None if start is None else start + (duration or 10.0))
    t_a, t_b = da["t"], db["t"]
    Wa, Ha = da["meta"]["width"], da["meta"]["height"]
    Wb, Hb = db["meta"]["width"], db["meta"]["height"]
    def b_of_a(t):
        return (t - off + drift * tref) / (1 + drift)
    out = av.open(out_path, "w")
    gen_a, gen_b = _frames(video_a), _frames(video_b)
    cur_b = next(gen_b)
    stream = None
    ia = 0
    for ta, img_a in gen_a:
        while ia < len(t_a) - 1 and t_a[ia] < ta - 1e-6:
            ia += 1
        if not any(a <= ta <= b for a, b in windows):
            if ta > windows[-1][1]:
                break
            continue
        tb_target = b_of_a(ta)
        prev_b = cur_b
        while cur_b[0] < tb_target:
            prev_b = cur_b
            try:
                cur_b = next(gen_b)
            except StopIteration:
                break
        tb_frame, img_b = min((prev_b, cur_b), key=lambda f: abs(f[0] - tb_target))
        ib = int(np.argmin(np.abs(t_b - tb_frame)))
        panels = []
        for img, d, i, axis, W, H, lab, tt in ((img_a, da, ia, ax_a, Wa, Ha, labels[0], ta), (img_b, db, ib, ax_b, Wb, Hb, labels[1], tb_frame)):
            disp = _to_display(img, axis)
            s = width / disp.shape[1]
            disp = cv2.resize(disp, (width, int(round(disp.shape[0] * s))))
            lo = max(0, i - trail)
            pts = [(_pt_display(d["x"][k], d["y"][k], W, H, axis)) for k in range(lo, i + 1) if np.isfinite(d["x"][k])]
            for k in range(1, len(pts)):
                p0 = tuple(int(v * s) for v in pts[k - 1])
                p1 = tuple(int(v * s) for v in pts[k])
                cv2.line(disp, p0, p1, (0, 200, 255), 2, cv2.LINE_AA)
            if np.isfinite(d["x"][i]):
                cx, cy = _pt_display(d["x"][i], d["y"][i], W, H, axis)
                rr = max(int(d["r"][i] * s), 4) if np.isfinite(d["r"][i]) else 8
                cv2.circle(disp, (int(cx * s), int(cy * s)), rr + 4, (0, 255, 0), 2, cv2.LINE_AA)
            _put(disp, f"{lab}  t = {tt:9.3f} s", (12, 26))
            panels.append(disp)
        h = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panels]
        frame = np.hstack(panels)
        k = int(np.argmin([abs(ta - p["ta"]) for p in pairs]))
        if abs(ta - pairs[k]["ta"]) < 0.12:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 6)
            _put(frame, f"bounce #{k + 1}: residual {pairs[k]['res_ms']:+.2f} ms", (12, h - 44), 0.8, (80, 180, 255))
        phase = (tb_frame - tb_target) * 1e3
        _put(frame, f"offset {off:+.4f} s | drift {r['drift_ppm']:.1f} ppm | frame phase {phase:+5.1f} ms", (12, h - 14), 0.6)
        if stream is None:
            stream = out.add_stream("libx264", rate=Fraction(out_fps).limit_denominator(1001))
            stream.width = frame.shape[1] - frame.shape[1] % 2
            stream.height = frame.shape[0] - frame.shape[0] % 2
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "20", "preset": "veryfast"}
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame[: stream.height, : stream.width]), format="bgr24")
        for pkt in stream.encode(vf):
            out.mux(pkt)
    if stream is not None:
        for pkt in stream.encode():
            out.mux(pkt)
    out.close()
