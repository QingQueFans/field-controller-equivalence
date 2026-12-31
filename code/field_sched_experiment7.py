#!/usr/bin/env python3
"""Round-7 CPU fine-grained boundary experiments (2026-12-30).

Blocks (10 seeds per cell, paired):
  delay2d/delay6d : fractional delay step 0.5 around d_crit; per-run true-
                    position RMS trace -> first-failure time and growth rate.
  satfine         : tau_max 16..26 step 1 for const4000/6400, sched,
                    slowcap and slowcap+velocity-guard (DC/noise/2 Hz).
  noisesweep      : measurement noise 0.0..2.0 mm step 0.2; sched vs
                    const4000/6400; also records the filtered scheduling
                    radius so the e0-crossing can be located.
  freqsweep       : disturbance 0.5..10 Hz for sched/const4000/const6400.
  kvsweep         : Kv factor 0.7..1.3 step 0.05 (DC/noise/2 Hz).
  paramap         : one-at-a-time and small 2D maps of e0, fc, Kin.
  gaincurve       : fixed-gain curve (Kp 1200..8000) for equivalent-Kp
                    inversion.
  noise6d/freq6d  : 6D equivalents of the noise and frequency sweeps.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment7.py satfine
    nice -n 19 python field_sched_experiment7.py all
Ten seeds (0-9) per cell. CPU only; no manuscript/submission edits.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arm_sched5 as A5  # noqa: E402
from arm6d_sched import run6d  # noqa: E402
from arm_sched import field_spec, gauss_spec  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs7.csv")
SEEDS = range(10)
T = 20.0
TRACE_WIN = 0.5
FAIL_MM = 5.0

FIELDS = [
    "experiment", "name", "tag", "type", "mode", "Kp", "Kv", "Kout", "Kin",
    "e0_mm", "p", "fc", "sched_filter", "bias", "dist", "sine_hz",
    "noise_mm", "noise_tau", "pload", "tau_max", "delay", "T", "seed",
    "t_step", "rec_from", "mismatch", "mismatch_val",
    "final_mm", "rms_mm", "mean_mm", "max_mm", "gate_frac", "rec_max_mm",
    "rec_rms_mm", "settle_s", "sat_frac", "tau_rms", "tau_util_max",
    "kout_min", "fc_mean", "fc_min", "u_slow_max", "sat_latch",
    "sat_latch_t", "sat_latch_frac_max", "damp_latch", "d_est",
    "d_est_latch", "m_est", "b_est", "kp_bound", "pos_rms_mm",
    "rot_rms_mrad", "pose_rms_mm", "r_sched_mean", "r_sched_min",
    "r_sched_max", "r_sched_frac_below_e0", "r_sched_late_mean",
    "fail_t", "growth_rate",
    "trace_win",
]


# ---------------------------------------------------------------- specs
def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(kout=6400, kin=400, e0=0.0003, fc=5.0, p=2.0):
    sp = dict(gauss_spec(kout, kin, e0))
    sp["p"] = p
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


CAP_EXTRA = {"tau_mode": "slowcap", "tau_u0": 0.8, "tau_floor": 0.2,
             "sat_fc": 1.0, "sat_start": 0.5}


def cfg(spec, kp, mode="S", **extra):
    return {"spec": spec, "kp": kp, "mode": mode, "extra": extra}


CONFIGS = {
    "const4000": cfg(const(4000), 4000),
    "const5000": cfg(const(5000), 5000),
    "const6400": cfg(const(6400), 6400),
    "field6400": cfg(dict(field_spec(6400, 60), sched_fc=0.0,
                          sched_filter="none"), 6400, mode="F"),
    "sched": cfg(sched(), 6400),
    "sched_cap": cfg(sched(), 6400, **CAP_EXTRA),
    # slowcap + velocity-feedback guard, enabled only for tau_max <= 20
    "sched_capguard": cfg(sched(), 6400, vel_guard=True, vel_ref=0.10,
                          vel_guard_tau=20.0, **CAP_EXTRA),
}

# schedule-parameter map configs
_PARAM_SPECS = {}
_e0s = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
_fcs = [1.0, 2.0, 5.0, 10.0, 20.0]
_kins = [200.0, 400.0, 800.0, 1200.0, 2000.0]
for e0 in _e0s:
    _PARAM_SPECS[f"s_e0_{e0}"] = (6400, 400, e0, 5.0)
for fc in _fcs:
    _PARAM_SPECS[f"s_fc_{fc:g}"] = (6400, 400, 0.3, fc)
for kin in _kins:
    _PARAM_SPECS[f"s_Kin_{kin:g}"] = (6400, kin, 0.3, 5.0)
for e0 in (0.2, 0.3, 0.5):
    for fc in (2.0, 5.0, 10.0):
        _PARAM_SPECS[f"s_e0_{e0}_fc_{fc:g}"] = (6400, 400, e0, fc)
for e0 in (0.2, 0.5):
    for kin in (200.0, 800.0):
        _PARAM_SPECS[f"s_e0_{e0}_Kin_{kin:g}"] = (6400, kin, e0, 5.0)
# dedupe identical parameter tuples
_seen = {}
for nm, tup in _PARAM_SPECS.items():
    _seen.setdefault(tup, nm)
_PARAM_SPECS = {nm: tup for tup, nm in _seen.items()}


def param_name(kout, kin, e0, fc):
    return _seen[(kout, kin, e0, fc)]


for nm, (kout, kin, e0, fc) in _PARAM_SPECS.items():
    CONFIGS[nm] = cfg(sched(kout=kout, kin=kin, e0=e0 / 1000.0, fc=fc),
                      6400)

for kp in (400, 600, 800, 1000, 1200, 1500, 1800, 2200, 2500, 2600, 3000,
           3500, 4000, 5000, 6400, 8000):
    CONFIGS[f"const{kp}"] = cfg(const(kp), kp)


# ---------------------------------------------------------------- conditions
def _cond(**kw):
    return kw


SAT_CONDS = {
    "dc": _cond(bias=0.02, dist="const"),
    "noise": _cond(bias=0.0, dist="const"),
    "2hz": _cond(bias=0.03, dist="sine"),
}

NOISE_CONDS = {
    "noise": _cond(bias=0.0, dist="const"),
    "2hz": _cond(bias=0.03, dist="sine"),
    "dc": _cond(bias=0.02, dist="const"),
}

KV_CONDS = {
    "dc": _cond(bias=0.02, dist="const"),
    "noise": _cond(bias=0.0, dist="const"),
    "2hz": _cond(bias=0.03, dist="sine"),
}

BASE_CONDS = {
    "dc": _cond(bias=0.02, dist="const"),
    "noise": _cond(bias=0.0, dist="const"),
    "2hz": _cond(bias=0.03, dist="sine"),
}

FREQS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
NOISE_LEVELS = [round(0.2 * i, 2) for i in range(11)]
KV_FACTORS = [round(0.7 + 0.05 * i, 2) for i in range(13)]

DELAY2D = {
    "const4000": [19.0 + 0.5 * i for i in range(7)],   # 19.0 .. 22.0
    "const5000": [15.0 + 0.5 * i for i in range(7)],   # 15.0 .. 18.0
    "const6400": [11.0 + 0.5 * i for i in range(8)],   # 11.0 .. 14.5
    "field6400": [11.0 + 0.5 * i for i in range(8)],
    "sched": [11.0 + 0.5 * i for i in range(8)],
}
DELAY6D = {
    "const4000": [13.0 + 0.5 * i for i in range(7)],   # 13.0 .. 16.0
    "const5000": [11.0 + 0.5 * i for i in range(7)],
    "const6400": [9.0 + 0.5 * i for i in range(7)],
    "field6400": [8.5 + 0.5 * i for i in range(7)],
    "sched": [9.5 + 0.5 * i for i in range(6)],
}
# matched-noise-performance fixed gain (Kp ~ 2350) supplement
DELAY2D_MATCH = {"const2500": [28.0 + 0.5 * i for i in range(11)]}
DELAY6D_MATCH = {"const2500": [18.0 + 0.5 * i for i in range(11)]}


# ---------------------------------------------------------------- trace metrics
def trace_metrics(trace, thresh=0.005, late_s=10.0, skip_s=3.0):
    """Sustained-instability onset and late log-RMS growth rate.

    Onset is the first 0.5 s window after skip_s beyond which *all* remaining
    windows exceed `thresh` (so a decaying resonance transient is not counted
    as instability).  Growth rate is the slope of ln(window RMS) over the
    final `late_s` seconds: > 0 means late-time divergence, < 0 decay.
    """
    arr = np.asarray([v for v in trace if v is not None], dtype=float)
    if arr.size == 0:
        return "", ""
    skip = int(round(skip_s / TRACE_WIN))
    fail_t = ""
    for i in range(skip, arr.size):
        if np.all(arr[i:] > thresh):
            fail_t = (i + 1) * TRACE_WIN
            break
    nlate = max(2, int(round(late_s / TRACE_WIN)))
    seg = arr[-nlate:]
    seg = seg[seg > 0]
    if seg.size >= 3:
        tt = np.arange(seg.size) * TRACE_WIN
        slope = float(np.polyfit(tt, np.log(seg), 1)[0])
    else:
        slope = ""
    return fail_t, slope


def _row(block, name, cond, seed, c, cf):
    r = {
        "experiment": block, "name": name, "tag": cond, "seed": seed, "T": T,
        "noise_mm": c.get("noise_mm", 0.5),
        "t_step": c.get("t_step", ""),
        "rec_from": c.get("rec_from", ""),
        "mismatch": c.get("mismatch", ("none", 1.0))[0],
        "mismatch_val": c.get("mismatch", ("none", 1.0))[1],
        "mode": cf["mode"], "Kp": cf["kp"],
        "Kout": cf["spec"]["Kout"], "Kin": cf["spec"]["Kin"],
        "e0_mm": cf["spec"]["e0"] * 1000.0, "p": cf["spec"].get("p", 2.0),
        "fc": cf["spec"].get("sched_fc", 0.0),
        "sched_filter": cf["spec"].get("sched_filter", ""),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_tau": c.get("noise_tau", 0.0),
        "pload": c.get("pload", 0.0),
        "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3),
        "trace_win": c.get("trace_win", 0.0),
    }
    return r


def one(task):
    block, name, cond, seed = task
    cf = CONFIGS[name]
    c = dict(CONDITIONS[block][cond])
    row = _row(block, name, cond, seed, c, cf)
    if block in ("delay6d", "delay6d_matched", "noise6d", "freq6d"):
        r = run6d(mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
                  meas_noise=c.get("noise_mm", 0.5) / 1000.0,
                  meas_noise_rot=0.0005,
                  delay=c.get("delay", 3), seed=seed, bias=c["bias"],
                  dist=c["dist"], sched_rot=False,
                  sine_hz=c.get("sine_hz", 2.0),
                  trace_win=c.get("trace_win", 0.0))
        row["type"] = "6D"
        row["mode"] = "S6"
        row.update({
            "Kv": 60.0, "tau_max": 80.0,
            "final_mm": r["final_mm"],
            "rms_mm": r["pos_rms_mm"],
            "pos_rms_mm": r["pos_rms_mm"],
            "rot_rms_mrad": r["rot_rms_mrad"],
            "pose_rms_mm": r["pose_rms_mm"],
            "tau_rms": r["tau_rms"],
            "kout_min": r["kout_min"],
            "r_sched_mean": r.get("r_sched_mean", ""),
        })
        if c.get("trace_win", 0.0) > 0:
            ft, gr = trace_metrics(r.get("rms_trace", []))
            row["fail_t"] = ft
            row["growth_rate"] = gr
        return row

    kw = dict(mode=cf["mode"], Kp=cf["kp"], spec=cf["spec"], T=T,
              meas_noise=c.get("noise_mm", 0.5) / 1000.0, seed=seed,
              delay=c.get("delay", 3),
              tau_max=c.get("tau_max", 80.0),
              bias=c.get("bias", 0.0),
              dist=c.get("dist", "const"),
              sine_hz=c.get("sine_hz", 2.0),
              noise_tau=c.get("noise_tau", 0.0),
              pload=c.get("pload", 0.0),
              trace_win=c.get("trace_win", 0.0),
              t_step=c.get("t_step", 10.0),
              rec_from=c.get("rec_from"),
              settle_band=c.get("settle_band", 0.0005))
    kw.update(cf["extra"])
    kw.update({k: c[k] for k in ("Kv",) if k in c})
    r = A5.run4(**kw)
    row["type"] = "S"
    row["Kv"] = kw.get("Kv", 60.0)
    for k in ("final_mm", "rms_mm", "mean_mm", "max_mm",
              "gate_frac", "rec_max_mm", "rec_rms_mm", "settle_s",
              "sat_frac", "tau_rms", "tau_util_max", "kout_min",
              "fc_mean", "fc_min", "u_slow_max", "sat_latch",
              "sat_latch_t", "sat_latch_frac_max", "damp_latch",
              "d_est", "d_est_latch", "m_est", "b_est", "kp_bound",
              "r_sched_mean", "r_sched_min", "r_sched_max",
              "r_sched_frac_below_e0", "r_sched_late_mean"):
        row[k] = r.get(k, "")
    if c.get("trace_win", 0.0) > 0:
        ft, gr = trace_metrics(r.get("rms_trace", []))
        row["fail_t"] = ft
        row["growth_rate"] = gr
    return row


CONDITIONS = {
    "satfine": dict(SAT_CONDS),
    "noisesweep": dict(NOISE_CONDS),
    "freqsweep": {},
    "kvsweep": dict(KV_CONDS),
    "paramap": dict(BASE_CONDS),
    "gaincurve": dict(BASE_CONDS),
    "gaincurve_low": dict(BASE_CONDS),
    "delay2d": {},
    "delay6d": {},
    "delay2d_matched": {},
    "delay6d_matched": {},
    "noise6d": {},
    "freq6d": {},
}


def tasks_for(block):
    out = []
    if block == "delay2d":
        for n, ds in DELAY2D.items():
            for d in ds:
                CONDITIONS["delay2d"][f"d{d:g}"] = dict(
                    bias=0.03, dist="sine", delay=d, trace_win=TRACE_WIN)
                for s in SEEDS:
                    out.append((block, n, f"d{d:g}", s))
    elif block == "delay6d":
        for n, ds in DELAY6D.items():
            for d in ds:
                CONDITIONS["delay6d"][f"d{d:g}"] = dict(
                    bias=0.03, dist="sine", delay=d, trace_win=TRACE_WIN)
                for s in SEEDS:
                    out.append((block, n, f"d{d:g}", s))
    elif block == "delay2d_matched":
        for n, ds in DELAY2D_MATCH.items():
            for d in ds:
                CONDITIONS["delay2d_matched"][f"d{d:g}"] = dict(
                    bias=0.03, dist="sine", delay=d, trace_win=TRACE_WIN)
                for s in SEEDS:
                    out.append((block, n, f"d{d:g}", s))
    elif block == "delay6d_matched":
        for n, ds in DELAY6D_MATCH.items():
            for d in ds:
                CONDITIONS["delay6d_matched"][f"d{d:g}"] = dict(
                    bias=0.03, dist="sine", delay=d, trace_win=TRACE_WIN)
                for s in SEEDS:
                    out.append((block, n, f"d{d:g}", s))
    elif block == "satfine":
        for n in ["const4000", "const6400", "sched", "sched_cap",
                  "sched_capguard"]:
            for tau in range(16, 27):
                tkey = f"tm{tau}"
                for c in list(SAT_CONDS):
                    CONDITIONS["satfine"][f"{tkey}_{c}"] = dict(
                        **SAT_CONDS[c], tau_max=float(tau))
                    for s in SEEDS:
                        out.append((block, n, f"{tkey}_{c}", s))
    elif block == "noisesweep":
        for n in ["sched", "const4000", "const6400"]:
            for lvl in NOISE_LEVELS:
                for c in list(NOISE_CONDS):
                    nkey = f"n{lvl:g}_{c}"
                    CONDITIONS["noisesweep"][nkey] = dict(
                        **NOISE_CONDS[c], noise_mm=lvl)
                    for s in SEEDS:
                        out.append((block, n, nkey, s))
    elif block == "freqsweep":
        for n in ["sched", "const4000", "const6400"]:
            for f in FREQS:
                fkey = f"f{f:g}"
                CONDITIONS["freqsweep"][fkey] = dict(
                    bias=0.03, dist="sine", sine_hz=f)
                for s in SEEDS:
                    out.append((block, n, fkey, s))
    elif block == "kvsweep":
        for n in ["sched", "const4000", "const6400"]:
            for fac in KV_FACTORS:
                for c in list(KV_CONDS):
                    kkey = f"kv{fac:g}_{c}"
                    CONDITIONS["kvsweep"][kkey] = dict(
                        **KV_CONDS[c], Kv=60.0 * fac)
                    for s in SEEDS:
                        out.append((block, n, kkey, s))
    elif block == "paramap":
        for n in _PARAM_SPECS:
            for c in BASE_CONDS:
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "gaincurve":
        for kp in (1200, 1500, 1800, 2200, 2500, 2600, 3000, 3500, 4000,
                   5000, 6400, 8000):
            for c in BASE_CONDS:
                for s in SEEDS:
                    out.append((block, f"const{kp}", c, s))
    elif block == "gaincurve_low":
        for kp in (400, 600, 800, 1000):
            for c in BASE_CONDS:
                for s in SEEDS:
                    out.append((block, f"const{kp}", c, s))
    elif block == "noise6d":
        for n in ["sched", "const4000", "const6400"]:
            for lvl in NOISE_LEVELS:
                nkey = f"n{lvl:g}"
                CONDITIONS["noise6d"][nkey] = dict(
                    bias=0.0, dist="const", noise_mm=lvl)
                for s in SEEDS:
                    out.append((block, n, nkey, s))
    elif block == "freq6d":
        for n in ["sched", "const4000", "const6400"]:
            for f in FREQS:
                fkey = f"f{f:g}"
                CONDITIONS["freq6d"][fkey] = dict(
                    bias=0.03, dist="sine", sine_hz=f)
                for s in SEEDS:
                    out.append((block, n, fkey, s))
    return out


def run_block(block):
    tasks = tasks_for(block)
    print(f"[{block}] {len(tasks)} runs", flush=True)
    with Pool(processes=16) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    old = []
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["experiment"] != block]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    allrows = old + rows
    tmp = OUT + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in allrows:
            w.writerow(r)
    os.replace(tmp, OUT)
    print(f"[{block}] wrote {len(rows)}; total {len(allrows)}", flush=True)


def summarize():
    if not os.path.exists(OUT):
        print("no CSV")
        return
    with open(OUT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = (r["experiment"], r["name"], r["tag"])
        groups.setdefault(key, []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        out = []
        for col in ["rms_mm", "pose_rms_mm", "sat_frac", "kout_min",
                    "r_sched_mean", "fail_t", "growth_rate"]:
            v = [float(x[col]) for x in rs
                 if x.get(col, "") not in ("", None)]
            v = [z for z in v if np.isfinite(z)]
            if v:
                out.append(f"{col}={np.mean(v):.4f}+/-{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:10s} {key[1]:22s} {key[2]:16s} "
                     f"n={len(rs)} " + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary7.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text[:3000])
    print("wrote", path)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summarize":
        summarize()
    elif arg == "all":
        for b in ["delay2d", "delay6d", "satfine", "noisesweep",
                  "freqsweep", "kvsweep", "paramap", "gaincurve",
                  "noise6d", "freq6d"]:
            run_block(b)
            summarize()
    else:
        run_block(arg)
        summarize()
