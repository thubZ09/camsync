from dataclasses import dataclass, field
import numpy as np
G = 9.81
BALL_R = 0.0335
BALL_M = 0.057
DRAG_K = 0.5 * 1.2 * 0.55 * np.pi * BALL_R**2 / BALL_M

@dataclass
class Camera:
    pitch_deg: float = 10.0
    yaw_deg: float = 0.0
    dist: float = 1.5
    target: tuple = (0.0, 0.0, 0.35)
    f: float = 1400.0
    W: int = 1920
    H: int = 1080
    fps: float = 60.0
    exposure: float = 1 / 500
    readout: float = 0.0
    clock_ppm: float = 0.0
    start: float = 0.0
    timescale: int = 0
    drop_prob: float = 0.0
    jitter: float = 0.0
    noise_px: float = 0.5
    rows: int = 135
    snap_fps: float = 0.0
    def pose(self):
        p, y = np.radians(self.pitch_deg), np.radians(self.yaw_deg)
        tgt = np.array(self.target, float)
        d = np.array([np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)])
        pos = tgt + self.dist * d
        fwd = (tgt - pos) / np.linalg.norm(tgt - pos)
        up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        return pos, np.stack([right, down, fwd])
    def project(self, P):
        pos, R = self.pose()
        c = (np.atleast_2d(P) - pos) @ R.T
        u = self.f * c[:, 0] / c[:, 2] + self.W / 2
        v = self.f * c[:, 1] / c[:, 2] + self.H / 2
        r = self.f * BALL_R / c[:, 2]
        return np.stack([u, v, r], 1), c[:, 2]

@dataclass
class Scene:
    duration: float = 180.0
    drop_times: np.ndarray = None
    drop_height: tuple = (1.0, 1.4)
    restitution: float = 0.75
    bounces: int = 3
    flash_times: np.ndarray = field(default_factory=lambda: np.array([]))
    flash_amp: float = 60.0
    row_noise: float = 0.6

def trajectory(t0, z0, xy0, vxy, restitution, bounces, dt=1e-4):
    p = np.array([xy0[0], xy0[1], z0], float)
    v = np.array([vxy[0], vxy[1], 0.0], float)
    T, P, contacts = [t0], [p.copy()], []
    t = t0
    while len(contacts) < bounces:
        def acc(v):
            return np.array([0.0, 0.0, -G]) - DRAG_K * np.linalg.norm(v) * v
        k1v = acc(v); k1p = v
        k2v = acc(v + 0.5 * dt * k1v); k2p = v + 0.5 * dt * k1v
        k3v = acc(v + 0.5 * dt * k2v); k3p = v + 0.5 * dt * k2v
        k4v = acc(v + dt * k3v); k4p = v + dt * k3v
        pn = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        vn = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if pn[2] <= BALL_R:
            frac = (p[2] - BALL_R) / (p[2] - pn[2])
            tc = t + frac * dt
            pc = p + frac * (pn - p)
            vc = v + frac * (vn - v)
            vc = np.array([0.8 * vc[0], 0.8 * vc[1], -restitution * vc[2]])
            contacts.append(tc)
            T.append(tc); P.append(pc)
            p, v, t = pc, vc, tc
            continue
        p, v, t = pn, vn, t + dt
        T.append(t); P.append(p.copy())
        if t - t0 > 5:
            break
    return np.array(T), np.array(P), contacts

def frame_times(cam, duration, rng):
    n = int(duration * cam.fps)
    pts = np.arange(n) / cam.fps + rng.normal(0, cam.jitter, n)
    keep = rng.random(n) >= cam.drop_prob
    pts = pts[keep]
    true = cam.start + pts / (1 + cam.clock_ppm * 1e-6)
    if cam.snap_fps:
        pts = np.round(pts * cam.snap_fps) / cam.snap_fps
    if cam.timescale:
        pts = np.round(pts * cam.timescale) / cam.timescale
    return pts, true

def render_ball(cam, pts, true, trajs, rng, sub=9):
    obs = np.full((len(pts), 3), np.nan)
    for T, P, _ in trajs:
        sel = np.where((true >= T[0] - 0.05) & (true <= T[-1] + 0.05))[0]
        for k in sel:
            v_row = cam.H / 2
            for _ in range(3):
                tm = true[k] + cam.readout * v_row / cam.H
                ts = tm + (np.linspace(-0.5, 0.5, sub) * cam.exposure if cam.exposure > 0 else np.zeros(1))
                if ts[0] < T[0] or ts[-1] > T[-1]:
                    break
                Ps = np.stack([np.interp(ts, T, P[:, i]) for i in range(3)], 1)
                uvr, z = cam.project(Ps)
                if (z <= 0).any():
                    break
                m = uvr.mean(0)
                v_row = m[1]
            else:
                if 0 <= m[0] < cam.W and 0 <= m[1] < cam.H:
                    obs[k] = m + np.array([rng.normal(0, cam.noise_px), rng.normal(0, cam.noise_px), rng.normal(0, 0.5 * cam.noise_px)])
    return obs

def render_rows(cam, true, scene, rng):
    n = len(true)
    rows = 100.0 + rng.normal(0, scene.row_noise, (n, cam.rows))
    if len(scene.flash_times) == 0:
        return rows
    ft = np.sort(scene.flash_times)
    knots = np.concatenate([[-1e9], ft, [1e9]])
    state = np.arange(len(knots) - 1) % 2
    cum = np.concatenate([[0.0], np.cumsum(state * np.diff(knots))])
    def S(x):
        return np.interp(x, knots, cum)
    tr = true[:, None] + cam.readout * (np.arange(cam.rows) + 0.5)[None, :] / cam.rows
    e = max(cam.exposure, 1e-6)
    lit = (S(tr + e / 2) - S(tr - e / 2)) / e
    return rows + scene.flash_amp * lit

def simulate(cam_a, cam_b, scene, seed=0):
    rng = np.random.default_rng(seed)
    if scene.drop_times is None:
        gaps = rng.uniform(4.0, 9.0, int(scene.duration / 4))
        drops = 3.0 + np.cumsum(gaps)
        drops = drops[drops < scene.duration - 4]
    else:
        drops = np.asarray(scene.drop_times)
    trajs = []
    for td in drops:
        z0 = rng.uniform(*scene.drop_height)
        xy = rng.normal(0, 0.03, 2)
        vxy = rng.normal(0, 0.08, 2)
        trajs.append(trajectory(td, z0, xy, vxy, scene.restitution, scene.bounces))
    out = {}
    for name, cam in (("a", cam_a), ("b", cam_b)):
        pts, true = frame_times(cam, scene.duration + 5, rng)
        obs = render_ball(cam, pts, true, trajs, rng)
        rows = render_rows(cam, true, scene, rng)
        out[name] = {
            "t": pts, "true": true, "x": obs[:, 0], "y": obs[:, 1], "r": obs[:, 2], "rows": rows,
            "meta": {"height": cam.H, "width": cam.W, "time_base": 1 / cam.timescale if cam.timescale else 0.0},
        }
    ea, eb = 1 + cam_a.clock_ppm * 1e-6, 1 + cam_b.clock_ppm * 1e-6
    out["truth"] = {
        "slope": ea / eb,
        "intercept": ea * (cam_b.start - cam_a.start),
        "contacts": [c for _, _, cs in trajs for c in cs],
        "readout_a": cam_a.readout,
        "readout_b": cam_b.readout,
    }
    return out
def truth_at(truth, tref):
    return truth["intercept"] + (truth["slope"] - 1) * tref, truth["slope"] - 1
