import numpy as np
from .align import synchronize
from .bounce import find_bounces
from .flash import find_flashes
from .orient import orient
from .timing import index_times, report

def period_of(d):
    return float(np.median(np.diff(d["t"])))
def prepare(d, time_model="pts"):
    d = orient(d)
    d["timing"] = report(d["t_raw"], d["meta"].get("time_base", 0.0)) if "t_raw" in d else None
    if time_model == "index":
        d["t"] = index_times(d["t_raw"])
    d["time_model"] = time_model
    return d

def events_for(d, channels=("yd", "xd"), model_exposure=True, flashes=True, max_sigma=5e-3, min_step=8.0):
    ev = find_bounces(d, period_of(d), channels=channels, model_exposure=model_exposure, max_sigma=max_sigma, min_step=min_step)
    if flashes and "rows" in d:
        ev += find_flashes(d["t"], d["rows"])
    return ev

def sync_pair(da, db, prior=None, readout="auto", time_models=("pts", "pts"), bootstrap_free=False, **kw):
    da = prepare(da, time_models[0])
    db = prepare(db, time_models[1])
    ea = events_for(da, **kw)
    eb = events_for(db, **kw)
    res = synchronize(ea, eb, prior=prior, readout=readout, period_a=period_of(da), period_b=period_of(db), bootstrap=0 if bootstrap_free else 2000)
    res["events_a"] = ea
    res["events_b"] = eb
    res["orientation_a"] = da["orientation"]
    res["orientation_b"] = db["orientation"]
    res["timing_a"] = da["timing"]
    res["timing_b"] = db["timing"]
    res["time_models"] = list(time_models)
    return res, da, db
