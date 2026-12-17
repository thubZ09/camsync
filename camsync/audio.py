import av
import numpy as np
from scipy import fft
def load_audio(path, rate=8000):
    with av.open(path) as c:
        if not c.streams.audio:
            return None, None
        s = c.streams.audio[0]
        rs = av.AudioResampler(format="flt", layout="mono", rate=rate)
        start, chunks = None, []
        for f in c.decode(s):
            if start is None and f.pts is not None:
                start = float(f.pts * s.time_base)
            for g in rs.resample(f):
                chunks.append(g.to_ndarray().reshape(-1))
        for g in rs.resample(None):
            chunks.append(g.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32), (start or 0.0)

def gcc_phat(a, b, rate, max_lag):
    n = fft.next_fast_len(len(a) + len(b))
    A = fft.rfft(a, n)
    B = fft.rfft(b, n)
    X = A * np.conj(B)
    X /= np.abs(X) + 1e-12
    cc = fft.irfft(X, n)
    m = int(max_lag * rate)
    cc = np.concatenate([cc[-m:], cc[: m + 1]])
    k = int(np.argmax(np.abs(cc)))
    frac = 0.0
    if 0 < k < len(cc) - 1:
        y0, y1, y2 = np.abs(cc[k - 1 : k + 2])
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    peak = np.abs(cc[k])
    guard = int(0.05 * rate)
    rest = np.abs(np.concatenate([cc[: max(k - guard, 0)], cc[k + guard + 1 :]]))
    ratio = float(peak / (rest.max() + 1e-12)) if len(rest) else float("inf")
    return (k - m + frac) / rate, ratio

def audio_offset(path_a, path_b, rate=8000, max_lag=30.0):
    a, sa = load_audio(path_a, rate)
    b, sb = load_audio(path_b, rate)
    if a is None or b is None:
        return None
    lag, ratio = gcc_phat(a, b, rate, max_lag)
    return {"offset": float(sa - sb + lag), "peak_ratio": ratio}
