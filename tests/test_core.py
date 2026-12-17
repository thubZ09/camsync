import numpy as np
import pytest
from camsync.align import synchronize, three_cornered_hat
from camsync.audio import gcc_phat
from camsync.bounce import fit_bounce, hinge_basis
from camsync.flash import find_flashes
from camsync.video import regularize_times

def _hinge_truth(t, tb, c, v1, v2, a1, a2, e, sub=401):
    out = []
    for ti in t:
        s = np.linspace(ti - e / 2, ti + e / 2, sub) if e > 0 else np.array([ti])
        tau = s - tb
        y = np.where(tau < 0, c + v1 * tau + 0.5 * a1 * tau**2, c + v2 * tau + 0.5 * a2 * tau**2)
        out.append(y.mean())
    return np.array(out)

def test_basis_matches_numeric_average():
    tau = np.linspace(-0.03, 0.03, 41)
    h = 0.004
    A = hinge_basis(tau, h)
    s = np.linspace(-h, h, 20001)
    for i, t0 in enumerate(tau):
        x = t0 + s
        n, p = np.minimum(x, 0), np.maximum(x, 0)
        num = np.array([1, n.mean(), p.mean(), (n * n).mean(), (p * p).mean()])
        assert np.allclose(A[i], num, atol=1e-7)

@pytest.mark.parametrize("e", [0.0, 0.004, 0.0166])
def test_bounce_recovers_contact_time(e):
    P = 1 / 60
    t = np.arange(-6, 7) * P + 0.0031
    y = _hinge_truth(t, 0.0, 900.0, 6000.0, -4500.0, 1.4e4, 1.4e4, e)
    r = fit_bounce(t, y[:, None], P, step=5e-5)
    assert abs(r["t"]) < 1e-4

def test_bounce_sigma_is_calibrated():
    P = 1 / 60
    rng = np.random.default_rng(0)
    z = []
    for k in range(200):
        tb = rng.uniform(-P / 2, P / 2)
        t = np.arange(-6, 7) * P
        y = _hinge_truth(t, tb, 900.0, 6000.0, -4500.0, 1.4e4, 1.4e4, 0.004, sub=61) + rng.normal(0, 0.7, len(t))
        r = fit_bounce(t, y[:, None], P)
        if r:
            z.append((r["t"] - tb) / r["sigma"])
    z = np.array(z)
    assert abs(z.mean()) < 0.25
    assert 0.7 < z.std() < 1.4

def test_regularize_removes_quantization():
    k = np.arange(3000)
    true = k * 1001 / 60000
    q = np.round(true * 600) / 600
    out, done = regularize_times(q, 1 / 600)
    assert done.all()
    assert np.sqrt(np.mean((out - true) ** 2)) < 0.2 * np.sqrt(np.mean((q - true) ** 2))

def test_regularize_keeps_real_jitter():
    rng = np.random.default_rng(1)
    t = np.arange(2000) / 60 + rng.normal(0, 2e-3, 2000)
    out, done = regularize_times(np.sort(t), 1 / 90000)
    assert not done.any()

def test_gcc_phat_lag():
    rng = np.random.default_rng(2)
    fs = 8000
    x = rng.normal(0, 1, fs * 20)
    lag = 1234
    a = np.concatenate([np.zeros(lag), x])[: len(x)]
    est, ratio = gcc_phat(a, x, fs, 2.0)
    assert abs(est * fs - lag) < 0.5
    assert ratio > 3

def test_synchronize_recovers_affine_map():
    rng = np.random.default_rng(3)
    T = np.sort(rng.uniform(0, 1200, 60))
    off, drift = 2.0731, 18e-6
    tb = T
    ta = tb + off + drift * (tb - np.median(tb)) + rng.normal(0, 3e-4, len(T))
    ev_a = [{"t": x, "sigma": 3e-4, "u": 0.8, "kind": "bounce"} for x in ta]
    ev_b = [{"t": x, "sigma": 1e-9, "u": 0.8, "kind": "bounce"} for x in tb]
    r = synchronize(ev_a, ev_b, bootstrap=200)
    assert abs(r["offset_s"] - off) < 3 * r["offset_se_s"] + 1e-5
    assert abs(r["drift"] - drift) < 3e-6

def test_flash_onset_row_and_readout():
    rng = np.random.default_rng(4)
    R, P, ro, e = 135, 1 / 60, 0.012, 1 / 250
    t = np.arange(600) * P
    flashes = np.sort(rng.uniform(1, 9, 8))
    knots = np.concatenate([[-1e9], flashes, [1e9]])
    state = np.arange(len(knots) - 1) % 2
    cum = np.concatenate([[0], np.cumsum(state * np.diff(knots))])
    tr = t[:, None] + ro * (np.arange(R) + 0.5)[None] / R
    lit = (np.interp(tr + e / 2, knots, cum) - np.interp(tr - e / 2, knots, cum)) / e
    rows = 100 + 60 * lit + rng.normal(0, 0.3, lit.shape)
    ev = find_flashes(t, rows)
    phase = (flashes % P) / P
    assert len(ev) >= int((phase < ro / P).sum())
    for x in ev:
        tf = x["t"] + ro * x["u"]
        assert np.min(np.abs(flashes - tf)) < 2e-4

def test_three_cornered_hat():
    j = three_cornered_hat(np.hypot(1, 2), np.hypot(2, 3), np.hypot(3, 1))
    assert np.allclose([j["a"], j["b"], j["c"]], [1, 2, 3])

def _drop_track(flip):
    from camsync.sim import Camera, Scene, simulate
    sim = simulate(Camera(), Camera(yaw_deg=30), Scene(duration=40.0), seed=1)["a"]
    sim["t_raw"] = sim["t"]
    sim["meta"]["rotation"] = 0.0
    if flip:
        sim["x"] = sim["meta"]["width"] - sim["x"]
        sim["y"] = sim["meta"]["height"] - sim["y"]
    return sim

def test_orientation_from_gravity():
    from camsync.bounce import find_bounces
    from camsync.orient import orient
    a = orient(_drop_track(False))
    b = orient(_drop_track(True))
    assert a["orientation"]["used"] == "+y"
    assert b["orientation"]["used"] == "-y"
    ea, eb = find_bounces(a), find_bounces(b)
    assert len(ea) > 5 and len(ea) == len(eb)
    assert np.allclose([e["t"] for e in ea], [e["t"] for e in eb], atol=1e-6)

def test_clusters_and_timing_report():
    from camsync.align import clusters
    from camsync.timing import report
    lab = clusters(np.array([1.0, 1.2, 1.4, 10.0, 10.3, 30.0]))
    assert list(lab) == [0, 0, 0, 1, 1, 2]
    k = np.arange(3000)
    true = k / 59.987
    snapped = np.round(true * 60) / 60
    rep = report(snapped, 1 / 90000)
    assert rep["grid_snapped"] and rep["gaps"] >= 1
