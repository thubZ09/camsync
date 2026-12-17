import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from .pipeline import sync_pair
from .sim import Camera, Scene, simulate, truth_at
from .video import regularize_times
BASE_A = Camera(pitch_deg=10, yaw_deg=-20, fps=60000 / 1001, exposure=1 / 250, readout=0.0, start=2.07, timescale=0)
BASE_B = Camera(pitch_deg=10, yaw_deg=20, fps=60.0, exposure=1 / 250, readout=0.0, clock_ppm=15.0, timescale=0)

def scenarios():
    s = {}
    s["ideal"] = (BASE_A, BASE_B, Scene(), {})
    s["phones_realistic"] = (
        replace(BASE_A, exposure=1 / 120, readout=0.012, timescale=600),
        replace(BASE_B, exposure=1 / 120, readout=0.008),
        Scene(), {},
    )
    s["phones_no_dequant"] = (s["phones_realistic"][0], s["phones_realistic"][1], Scene(), {"regularize": False})
    s["phones_no_exposure_model"] = (s["phones_realistic"][0], s["phones_realistic"][1], Scene(), {"model_exposure": False})
    s["phones_with_flashes"] = (
        s["phones_realistic"][0], s["phones_realistic"][1],
        Scene(flash_times=np.sort(np.random.default_rng(7).uniform(5, 175, 24))), {},
    )
    s["exposure_1_60"] = (replace(BASE_A, exposure=1 / 60), replace(BASE_B, exposure=1 / 60), Scene(), {})
    s["fps_30"] = (replace(BASE_A, fps=30000 / 1001), replace(BASE_B, fps=30.0), Scene(), {})
    s["vfr_drops_5pct_jitter_1ms"] = (replace(BASE_A, drop_prob=0.05, jitter=0.001), replace(BASE_B, drop_prob=0.05), Scene(), {})
    s["pitch_45"] = (replace(BASE_A, pitch_deg=45), replace(BASE_B, pitch_deg=45), Scene(), {})
    s["pitch_80_xy_only"] = (replace(BASE_A, pitch_deg=80), replace(BASE_B, pitch_deg=80), Scene(), {})
    s["pitch_80_with_radius"] = (replace(BASE_A, pitch_deg=80), replace(BASE_B, pitch_deg=80), Scene(), {"channels": ("-r", "yd", "xd"), "min_step": 0.5})
    snap = replace(BASE_B, fps=59.987, snap_fps=60.0)
    s["android_snapped_pts"] = (BASE_A, snap, Scene(), {})
    s["android_snapped_index"] = (BASE_A, snap, Scene(), {"time_models": ("pts", "index")})
    s["android_realdrop_index"] = (BASE_A, replace(BASE_B, drop_prob=0.0005), Scene(), {"time_models": ("pts", "index")})
    s["far_3m_small_ball"] = (replace(BASE_A, dist=3.0), replace(BASE_B, dist=3.0), Scene(), {})
    return s

def run_one(cam_a, cam_b, scene, opts, seed):
    sim = simulate(cam_a, cam_b, scene, seed)
    regularize = opts.get("regularize", True)
    kw = {k: v for k, v in opts.items() if k in ("channels", "model_exposure", "min_step", "time_models")}
    for k in ("a", "b"):
        if regularize and sim[k]["meta"]["time_base"]:
            sim[k]["t"] = regularize_times(sim[k]["t"], sim[k]["meta"]["time_base"])[0]
    for k in ("a", "b"):
        sim[k]["t_raw"] = sim[k]["t"]
    res = sync_pair(sim["a"], sim["b"], bootstrap_free=True, **kw)[0]
    off, drift = truth_at(sim["truth"], res["tref_b_s"])
    out = {
        "err_offset_ms": (res["offset_s"] - off) * 1e3,
        "se_offset_ms": res["offset_se_s"] * 1e3,
        "se_total_ms": res["offset_total_se_s"] * 1e3,
        "err_drift_ppm": (res["drift"] - drift) * 1e6,
        "residual_rms_ms": res["residual_rms_ms"],
        "chi2_dof": res["chi2_dof"],
        "n_matched": res["n_matched"],
        "readout_estimated": res["readout_estimated"],
    }
    if res["readout_estimated"]:
        out["err_readout_a_ms"] = (res["readout_a_s"] - cam_a.readout) * 1e3
        out["err_readout_b_ms"] = (res["readout_b_s"] - cam_b.readout) * 1e3
    return out

def _safe(args):
    try:
        return run_one(*args)
    except ValueError:
        return None

def run(names=None, seeds=10, duration=180.0, progress=None, jobs=1):
    table = {}
    todo = {n: v for n, v in scenarios().items() if not names or n in names}
    tasks = [(n, (a, b, replace(sc, duration=duration), o, s)) for n, (a, b, sc, o) in todo.items() for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        results = list(ex.map(_safe, [t[1] for t in tasks]))
    by = {}
    for (n, _), r in zip(tasks, results):
        by.setdefault(n, []).append(r)
    for name in todo:
        rows = [r for r in by[name] if r is not None]
        if progress:
            progress(name)
        if not rows:
            table[name] = {"failed": seeds}
            continue
        e = np.array([r["err_offset_ms"] for r in rows])
        se = np.array([r["se_offset_ms"] for r in rows])
        d = np.array([r["err_drift_ppm"] for r in rows])
        entry = {
            "runs": len(rows),
            "bias_ms": float(e.mean()),
            "rmse_ms": float(np.sqrt((e**2).mean())),
            "mean_se_ms": float(se.mean()),
            "coverage_2se": float((np.abs(e) <= 2 * se).mean()),
            "coverage_2se_total": float((np.abs(e) <= 2 * np.array([r["se_total_ms"] for r in rows])).mean()),
            "drift_rmse_ppm": float(np.sqrt((d**2).mean())),
            "residual_rms_ms": float(np.mean([r["residual_rms_ms"] for r in rows])),
            "chi2_dof": float(np.median([r["chi2_dof"] for r in rows])),
            "n_matched": float(np.mean([r["n_matched"] for r in rows])),
        }
        if all(r["readout_estimated"] for r in rows):
            entry["readout_a_rmse_ms"] = float(np.sqrt(np.mean([r["err_readout_a_ms"] ** 2 for r in rows])))
            entry["readout_b_rmse_ms"] = float(np.sqrt(np.mean([r["err_readout_b_ms"] ** 2 for r in rows])))
        table[name] = entry
    return table
def to_markdown(table):
    cols = ["runs", "bias_ms", "rmse_ms", "mean_se_ms", "coverage_2se", "coverage_2se_total", "drift_rmse_ppm", "residual_rms_ms", "chi2_dof", "n_matched"]
    lines = ["| scenario | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for k, v in table.items():
        if "failed" in v:
            lines.append(f"| {k} | failed |" + " |" * (len(cols) - 1))
            continue
        lines.append(f"| {k} | " + " | ".join(f"{v[c]:.3f}" if isinstance(v[c], float) else str(v[c]) for c in cols) + " |")
    return "\n".join(lines)
def dump(table, path):
    with open(path, "w") as f:
        json.dump(table, f, indent=2)
