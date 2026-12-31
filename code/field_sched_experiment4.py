#!/usr/bin/env python3
"""Round-4 CPU experiments: torque-budget cap, online delay/phase law,
predictive supervisor.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment4.py sat
    nice -n 19 python field_sched_experiment4.py delay
    nice -n 19 python field_sched_experiment4.py summarize

Each block replaces only its own rows in
experiments/data/field_sched_runs4.csv.  12 seeds (0-11), T=20 s,
0.5 mm measurement noise, delay=3 steps unless swept.  Matched gains:
const* use the same Kp, field6400 uses the field law at Kp=6400.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arm_sched import gauss_spec  # noqa: E402
from arm_sched4 import run4  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs4.csv")
SEEDS = range(12)
T = 20.0

FIELDS = [
    "experiment", "name", "type", "Kp", "Kout", "Kin", "e0_mm", "fc",
    "sched_filter", "bias", "dist", "noise_mm", "noise_tau_ms", "ou_tau_ms",
    "pload_N", "tau_max", "delay", "T", "seed", "t_step", "tag", "final_mm",
    "rms_mm", "mean_mm", "max_mm", "gate_frac", "rec_max_mm", "rec_rms_mm",
    "settle_s", "sat_frac", "tau_rms", "tau_util_max", "kout_min",
    "sup_e_max", "sup_osc_max", "fc_mean", "fc_min", "u_slow_max", "d_est",
    "m_est", "b_est", "kp_bound",
]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(kout=6400, kin=400, e0=0.0003, fc=5.0, filt="lpf1"):
    return dict(gauss_spec(kout, kin, e0), sched_fc=fc, sched_filter=filt)


# name -> (mode, spec, Kp, filter label, extra run4 kwargs, meta)
CONFIGS = {
    "const2500": ("S", const(2500), 2500, "", {}, {}),
    "const4000": ("S", const(4000), 4000, "", {}, {}),
    "const5000": ("S", const(5000), 5000, "", {}, {}),
    "const6400": ("S", const(6400), 6400, "", {}, {}),
    "field6400": ("F", None, 6400, "", {}, {}),
    "sched": ("S", sched(), 6400, "lpf1", {}, {}),
    # round-3 reference: per-step ramp, no gate
    "sched_ramp": ("S", sched(), 6400, "lpf1",
                   {"tau_mode": "ramp", "tau_u0": 0.7, "tau_floor": 0.2},
                   {"tau_mode": "ramp"}),
    # torque-budget cap on the low-passed utilization, 0.5 s gate
    "sched_cap7": ("S", sched(), 6400, "lpf1",
                   {"tau_mode": "slowcap", "tau_u0": 0.7,
                    "tau_floor": 0.2, "sat_fc": 1.0, "sat_start": 0.5},
                   {"tau_mode": "slowcap", "u0": 0.7}),
    "sched_cap8": ("S", sched(), 6400, "lpf1",
                   {"tau_mode": "slowcap", "tau_u0": 0.8,
                    "tau_floor": 0.2, "sat_fc": 1.0, "sat_start": 0.5},
                   {"tau_mode": "slowcap", "u0": 0.8}),
    "sched_slowramp8": ("S", sched(), 6400, "lpf1",
                        {"tau_mode": "slowramp", "tau_u0": 0.8,
                         "tau_floor": 0.2, "sat_fc": 1.0,
                         "sat_start": 0.5},
                        {"tau_mode": "slowramp", "u0": 0.8}),
    # round-3 crude supervisor (reference)
    "sched_sup": ("S", sched(), 6400, "lpf1",
                  {"supervisor": True, "sup_thresh": 0.0025,
                   "sup_rate": 20.0, "sup_recover": 0.05,
                   "sup_floor": 0.2, "sup_use_osc": True,
                   "sup_osc_thresh": 0.003},
                  {"supervisor": "osc+amp"}),
    # latched supervisor with a higher, delay-safe floor and flat schedule
    "sched_sup_latch": ("S", sched(), 6400, "lpf1",
                        {"supervisor": True, "sup_thresh": 0.0025,
                         "sup_rate": 20.0, "sup_recover": 0.0,
                         "sup_floor": 0.625, "sup_use_osc": True,
                         "sup_osc_thresh": 0.003, "sup_flatten": True},
                        {"supervisor": "latched-flat"}),
    # one-step-ahead (trend-extrapolated) supervisor
    "sched_sup_pred": ("S", sched(), 6400, "lpf1",
                       {"supervisor": True, "sup_thresh": 0.0025,
                        "sup_rate": 20.0, "sup_recover": 0.03,
                        "sup_floor": 0.625, "sup_use_osc": True,
                        "sup_osc_thresh": 0.003, "sup_predict": True,
                        "sup_lead": 0.1, "sup_flatten": True},
                       {"supervisor": "predictive"}),
    # new online delay/inertia identification + phase-margin-limited Kout
    "sched_phase": ("S", sched(), 6400, "lpf1",
                    {"delay_mode": "phase", "phase_pm": 0.10,
                     "phase_pm_ident": 0.35, "phase_ident_end": 3.0,
                     "phase_delay_thresh": 12.0, "phase_flatten": True},
                    {"delay_mode": "phase"}),
    "sched_phase_hybrid": ("S", sched(), 6400, "lpf1",
                           {"delay_mode": "phase", "phase_pm": 0.10,
                            "phase_pm_ident": 0.35,
                            "phase_ident_end": 3.0,
                            "phase_delay_thresh": 12.0,
                            "phase_flatten": True,
                            "supervisor": True, "sup_thresh": 0.0025,
                            "sup_rate": 20.0, "sup_recover": 0.0,
                            "sup_floor": 0.625, "sup_use_osc": True,
                            "sup_osc_thresh": 0.003, "sup_flatten": True},
                           {"delay_mode": "phase", "fallback": "osc"}),
    "sched_phase_noflat": ("S", sched(), 6400, "lpf1",
                           {"delay_mode": "phase", "phase_pm": 0.10,
                            "phase_pm_ident": 0.35, "phase_ident_end": 3.0,
                            "phase_delay_thresh": 12.0,
                            "phase_flatten": False},
                           {"delay_mode": "phase", "flat": False}),
}

BLOCKS = {
    "sat": {
        "configs": ["const2500", "const4000", "const5000", "const6400",
                    "field6400", "sched", "sched_ramp", "sched_cap7",
                    "sched_cap8", "sched_slowramp8"],
    },
    "delay": {
        "configs": ["const4000", "const5000", "const6400", "sched",
                    "sched_sup", "sched_sup_latch", "sched_sup_pred",
                    "sched_phase", "sched_phase_noflat",
                    "sched_phase_hybrid"],
    },
}


def build_conditions(block):
    out = {}
    if block == "sat":
        for tm in [20.0, 24.0, 40.0, 80.0]:
            out[f"dc_tm{int(tm)}"] = dict(bias=0.02, dist="const",
                                          tau_max=tm)
            out[f"noise_tm{int(tm)}"] = dict(bias=0.0, dist="const",
                                             tau_max=tm)
            out[f"2hz_tm{int(tm)}"] = dict(bias=0.03, dist="sine",
                                           tau_max=tm)
        for tm in [20.0, 24.0]:
            out[f"drop_tm{int(tm)}"] = dict(bias=0.03, dist="drop",
                                            tau_max=tm, rec_from=10.0)
    elif block == "delay":
        for d in [3, 10, 12, 15]:
            out[f"delay{d}"] = dict(bias=0.03, dist="sine", delay=d)
    return out


def one(task):
    block, name, cond, seed = task
    mode, spec, kp, filt, extra, meta = CONFIGS[name]
    kw = dict(COND_CACHE[block][cond])
    dly = kw.pop("delay", 3)
    m = run4(mode, Kp=kp, spec=spec, T=T, meas_noise=0.0005,
             delay=dly, seed=seed, **kw, **extra)
    if mode == "F":
        Kout, Kin, e0 = kp + 240.0, kp + 600.0, 0.0005
    else:
        Kout, Kin, e0 = spec["Kout"], spec["Kin"], spec["e0"]
    row = {
        "experiment": block, "name": name, "type": mode, "Kp": kp,
        "Kout": Kout, "Kin": Kin, "e0_mm": e0 * 1000.0,
        "fc": 0.0 if spec is None else spec.get("sched_fc", 0.0),
        "sched_filter": filt, "bias": kw.get("bias", 0.0),
        "dist": kw.get("dist", "const"), "noise_mm": 0.5,
        "noise_tau_ms": kw.get("noise_tau", 0.0) * 1000.0,
        "ou_tau_ms": kw.get("ou_tau", 0.0) * 1000.0,
        "pload_N": kw.get("pload", 0.0),
        "tau_max": kw.get("tau_max", 80.0), "delay": dly, "T": T,
        "seed": seed,
        "t_step": 10.0 if kw.get("dist") in ("step", "drop") else "",
        "tag": cond,
    }
    for col in ["final_mm", "rms_mm", "mean_mm", "max_mm", "gate_frac",
                "rec_max_mm", "rec_rms_mm", "settle_s", "sat_frac",
                "tau_rms", "tau_util_max", "kout_min", "sup_e_max",
                "sup_osc_max", "fc_mean", "fc_min", "u_slow_max",
                "d_est", "m_est", "b_est", "kp_bound"]:
        v = m[col]
        if col in ("gate_frac", "sat_frac"):
            row[col] = round(v, 4)
        elif col in ("tau_util_max", "kout_min", "fc_mean", "fc_min"):
            row[col] = round(v, 4)
        else:
            row[col] = round(v, 6) if np.isfinite(v) else ""
    return row


COND_CACHE = {}


def run_block(block):
    global COND_CACHE
    COND_CACHE[block] = build_conditions(block)
    cfgs = BLOCKS[block]["configs"]
    conds = list(COND_CACHE[block].keys())
    tasks = [(block, c, k, s) for c in cfgs for k in conds for s in SEEDS]
    print(f"[{block}] {len(tasks)} runs, {len(cfgs)} configs x {len(conds)}"
          f" conds x {len(SEEDS)} seeds", flush=True)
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
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in allrows:
            w.writerow(r)
    os.replace(tmp, OUT)
    print(f"[{block}] wrote {len(rows)} rows; total {len(allrows)} -> {OUT}",
          flush=True)


def summarize():
    if not os.path.exists(OUT):
        print("no CSV")
        return
    with open(OUT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = (r["experiment"], r["tag"], r["name"])
        groups.setdefault(key, []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        out = []
        for col in ["rms_mm", "rec_max_mm", "settle_s", "sat_frac",
                    "tau_rms", "kout_min", "u_slow_max", "d_est",
                    "m_est", "b_est", "kp_bound"]:
            v = [float(x[col]) for x in rs if x.get(col, "") != ""]
            if v:
                out.append(f"{col[:-3]}={np.mean(v):.4f}+/-{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:8s} {key[1]:16s} {key[2]:20s} n={len(rs)} "
                     + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary4.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print("wrote", path)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summarize":
        summarize()
    elif arg == "all":
        for b in ["sat", "delay"]:
            run_block(b)
            summarize()
    else:
        run_block(arg)
        summarize()
