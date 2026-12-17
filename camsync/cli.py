import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import report, stress, viz
from .align import closure, three_cornered_hat
from .audio import audio_offset
from .pipeline import period_of, sync_pair
from .video import extract, load, save

def _extract(path, out, scale):
    d = extract(path, scale=scale)
    save(out, d)
    return out
def _inputs(paths, out_dir, scale):
    todo = [(p, os.path.join(out_dir, f"{k}.npz")) for k, p in zip("ab", paths) if not p.endswith(".npz")]
    with ProcessPoolExecutor(max_workers=max(len(todo), 1)) as ex:
        list(ex.map(_extract, [p for p, _ in todo], [o for _, o in todo], [scale] * len(todo)))
    return [load(p if p.endswith(".npz") else os.path.join(out_dir, f"{k}.npz")) for k, p in zip("ab", paths)]

def cmd_extract(a):
    _extract(a.video, a.out, a.scale)
def cmd_sync(a):
    os.makedirs(a.out, exist_ok=True)
    da, db = _inputs([a.a, a.b], a.out, a.scale)
    prior, au = None, None
    if a.audio_a and a.audio_b:
        au = audio_offset(a.audio_a, a.audio_b, max_lag=a.max_lag)
        if au and au["peak_ratio"] > 1.5:
            prior = (au["offset"], a.prior_radius)
    readout = {"auto": "auto", "off": False, "on": True}[a.readout]
    res, pa, pb = sync_pair(
        da, db, prior=prior, readout=readout, channels=tuple(a.channels.split(",")),
        min_step=a.min_step, time_models=tuple(a.time_model.split(",")),
    )
    res["audio"] = au
    if au:
        res["audio_minus_video_ms"] = (au["offset"] - res["offset_s"]) * 1e3
    res["meta_a"], res["meta_b"] = da["meta"], db["meta"]
    res["period_a_s"], res["period_b_s"] = period_of(pa), period_of(pb)
    res["regularized_frac_a"] = float(da["regularized"].mean())
    res["regularized_frac_b"] = float(db["regularized"].mean())
    report.write(res, a.out)
    report.plot_bounces(pa, res["events_a"], os.path.join(a.out, "bounces_a.png"))
    report.plot_bounces(pb, res["events_b"], os.path.join(a.out, "bounces_b.png"))
    keys = ("offset_s", "offset_se_s", "drift_ppm", "drift_ppm_ci95", "residual_rms_ms", "residual_mad_ms", "chi2_dof", "n_inliers", "n_clusters", "time_models")
    print(json.dumps({k: res.get(k) for k in keys}, indent=2))

def cmd_closure(a):
    rs = [json.load(open(p)) for p in (a.ab, a.bc, a.ca)]
    out = closure(*rs, np.array([q["ta"] for q in rs[0]["pairs"]]))
    out["jitter_ms"] = three_cornered_hat(*(r["residual_rms_ms"] for r in rs))
    print(json.dumps(out, indent=2))

def cmd_stress(a):
    os.makedirs(a.out, exist_ok=True)
    t = stress.run(a.only.split(",") if a.only else None, seeds=a.seeds, duration=a.duration, jobs=a.jobs)
    stress.dump(t, os.path.join(a.out, "stress.json"))
    md = stress.to_markdown(t)
    open(os.path.join(a.out, "stress.md"), "w").write(md + "\n")
    print(md)

def cmd_figures(a):
    os.makedirs(a.out, exist_ok=True)
    viz.figures(a.runs, a.labels.split(","), a.out, speed=a.speed, fps=a.fps)
def cmd_render(a):
    viz.render(a.run, a.video_a, a.video_b, a.npz_a or os.path.join(a.run, "a.npz"), a.npz_b or os.path.join(a.run, "b.npz"), a.out,
               start=a.start, duration=a.duration, pad=a.pad, width=a.width, out_fps=a.fps, labels=tuple(a.labels.split(",")))

def main(argv=None):
    p = argparse.ArgumentParser(prog="camsync")
    sub = p.add_subparsers(required=True)
    e = sub.add_parser("extract")
    e.add_argument("video")
    e.add_argument("--out", required=True)
    e.add_argument("--scale", type=float, default=0.5)
    e.set_defaults(fn=cmd_extract)
    s = sub.add_parser("sync")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--out", required=True)
    s.add_argument("--scale", type=float, default=0.5)
    s.add_argument("--audio-a")
    s.add_argument("--audio-b")
    s.add_argument("--max-lag", type=float, default=60.0)
    s.add_argument("--prior-radius", type=float, default=0.25)
    s.add_argument("--readout", choices=["auto", "off", "on"], default="auto")
    s.add_argument("--channels", default="yd,xd")
    s.add_argument("--min-step", type=float, default=8.0)
    s.add_argument("--time-model", default="pts,pts")
    s.set_defaults(fn=cmd_sync)
    c = sub.add_parser("closure")
    c.add_argument("ab")
    c.add_argument("bc")
    c.add_argument("ca")
    c.set_defaults(fn=cmd_closure)
    t = sub.add_parser("stress")
    t.add_argument("--out", required=True)
    t.add_argument("--seeds", type=int, default=10)
    t.add_argument("--duration", type=float, default=180.0)
    t.add_argument("--only")
    t.add_argument("--jobs", type=int, default=os.cpu_count())
    t.set_defaults(fn=cmd_stress)
    f = sub.add_parser("figures")
    f.add_argument("runs", nargs="+")
    f.add_argument("--labels", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--speed", type=float, default=10.0)
    f.add_argument("--fps", type=float, default=20.0)
    f.set_defaults(fn=cmd_figures)
    v = sub.add_parser("render")
    v.add_argument("run")
    v.add_argument("video_a")
    v.add_argument("video_b")
    v.add_argument("--out", required=True)
    v.add_argument("--npz-a")
    v.add_argument("--npz-b")
    v.add_argument("--start", type=float)
    v.add_argument("--duration", type=float)
    v.add_argument("--pad", type=float, default=0.5)
    v.add_argument("--width", type=int, default=960)
    v.add_argument("--fps", type=float, default=15)
    v.add_argument("--labels", default="iPhone,Vivo")
    v.set_defaults(fn=cmd_render)
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, FileNotFoundError) as err:
        print(f"camsync: {err}", file=sys.stderr)
        sys.exit(2)
if __name__ == "__main__":
    main()
