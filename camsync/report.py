import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def _clean(res):
    return {k: v for k, v in res.items() if k not in ("events_a", "events_b")}
def write(res, out_dir, name_a="A", name_b="B"):
    with open(f"{out_dir}/sync.json", "w") as f:
        json.dump(_clean(res), f, indent=2)
    with open(f"{out_dir}/events.json", "w") as f:
        json.dump({"a": res["events_a"], "b": res["events_b"]}, f, indent=2)
    p = res["pairs"]
    tb = np.array([q["tb"] for q in p])
    r = np.array([q["res_ms"] for q in p])
    inl = np.array([q["inlier"] for q in p])
    kinds = np.array([q["kind"] for q in p])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, m in (("bounce", "o"), ("flash_on", "^"), ("flash_off", "v")):
        s = (kinds == k) & inl
        ax[0].plot(tb[s], r[s], m, ms=4, label=k)
    ax[0].plot(tb[~inl], r[~inl], "x", color="r", label="outlier")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel(f"{name_b} time (s)")
    ax[0].set_ylabel("residual (ms)")
    ax[0].legend(fontsize=7)
    ax[1].hist(r[inl], bins=max(5, int(np.sqrt(inl.sum()))))
    ax[1].set_xlabel("residual (ms)")
    fig.suptitle(
        f"offset {res['offset_s']*1e3:.2f} ± {res['offset_se_s']*1e3:.2f} ms   drift {res['drift_ppm']:.1f} ppm "
        f"({res['drift_ms_per_min']:.3f} ms/min)   rms {res['residual_rms_ms']:.2f} ms   n={res['n_inliers']}",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(f"{out_dir}/residuals.png", dpi=130)
    plt.close(fig)

def plot_bounces(d, events, path, k=6):
    ev = [e for e in events if e["kind"] == "bounce"][:k]
    if not ev:
        return
    fig, axes = plt.subplots(1, len(ev), figsize=(3 * len(ev), 3), squeeze=False)
    for ax, e in zip(axes[0], ev):
        i0, i1 = e["frames"]
        t = d["t"][i0 : i1 + 1]
        ax.plot((t - e["t"]) * 1e3, d.get("yd", d["y"])[i0 : i1 + 1], "o-", ms=3)
        ax.axvline(0, color="r", lw=0.8)
        ax.invert_yaxis()
        ax.set_title(f"σ={e['sigma']*1e3:.2f} ms, e={e['exposure']*1e3:.1f} ms", fontsize=8)
        ax.set_xlabel("t − t_bounce (ms)", fontsize=8)
    axes[0][0].set_ylabel("down (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
