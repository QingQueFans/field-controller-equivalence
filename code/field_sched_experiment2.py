#!/usr/bin/env python3
"""Multi-seed robustness / colored-noise / load / observer experiments.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment2.py robust
    nice -n 19 python field_sched_experiment2.py colored
    nice -n 19 python field_sched_experiment2.py load
    nice -n 19 python field_sched_experiment2.py saturation
    nice -n 19 python field_sched_experiment2.py observer
    nice -n 19 python field_sched_experiment2.py delay
    nice -n 19 python field_sched_experiment2.py summarize

Each run block replaces only its own rows in
experiments/data/field_sched_runs2.csv, so results persist incrementally.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arm_sched import field_spec, gauss_spec  # noqa: E402
from arm_sched2 import run2  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs2.csv")
SEEDS = range(10)
T = 20.0

FIELDS = [
    "experiment", "name", "type", "Kp", "Kout", "Kin", "e0_mm", "fc",
    "sched_filter", "bias", "dist", "noise_mm", "noise_tau_ms", "ou_tau_ms",
    "pload_N", "tau_max", "delay", "T", "seed", "t_step", "tag", "final_mm",
    "rms_mm", "mean_mm", "max_mm", "gate_frac", "rec_max_mm", "rec_rms_mm",
    "settle_s",
]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(kout=6400, kin=400, e0=0.0003, fc=5.0, filt="lpf1"):
    return dict(gauss_spec(kout, kin, e0), sched_fc=fc, sched_filter=filt)


CONFIGS = {
    # mode, spec, Kp, sched filter label (for the CSV)
    "const2500": ("S", const(2500), 2500, ""),
    "const3000": ("S", const(3000), 3000, ""),
    "const3500": ("S", const(3500), 3500, ""),
    "const4000": ("S", const(4000), 4000, ""),
    "const5000": ("S", const(5000), 5000, ""),
    "const6400": ("S", const(6400), 6400, ""),
    "sched": ("S", sched(), 6400, "lpf1"),
    "field6400": ("F", None, 6400, ""),
    "sched_lpf1_fc2": ("S", sched(fc=2.0), 6400, "lpf1"),
    "sched_lpf1_fc5": ("S", sched(fc=5.0), 6400, "lpf1"),
    "sched_lpf1_fc10": ("S", sched(fc=10.0), 6400, "lpf1"),
    "sched_lpf1_fc20": ("S", sched(fc=20.0), 6400, "lpf1"),
    "sched_butter2_fc2": ("S", sched(fc=2.0, filt="butter2"), 6400, "butter2"),
    "sched_butter2_fc5": ("S", sched(fc=5.0, filt="butter2"), 6400, "butter2"),
    "sched_butter2_fc10": ("S", sched(fc=10.0, filt="butter2"), 6400, "butter2"),
    "sched_kalman_fc2": ("S", sched(fc=2.0, filt="kalman"), 6400, "kalman"),
    "sched_kalman_fc5": ("S", sched(fc=5.0, filt="kalman"), 6400, "kalman"),
    "sched_kalman_fc10": ("S", sched(fc=10.0, filt="kalman"), 6400, "kalman"),
    "sched_raw": ("S", sched(fc=0.0, filt="none"), 6400, "none"),
}

# Conditions used by the robustness block.  rec_from enables post-step metrics.
BASE_CONDS = {
    "2hz": dict(bias=0.03, dist="sine"),
    "noise": dict(bias=0.0, dist="const"),
    "dc": dict(bias=0.02, dist="const"),
    "drop": dict(bias=0.03, dist="drop", rec_from=10.0),
    "step": dict(bias=0.03, dist="step", rec_from=10.0),
}

BLOCKS = {
    "robust": {
        "configs": ["const2500", "const3000", "const3500", "const4000",
                    "const5000", "const6400", "sched", "field6400"],
        "conds": ["2hz", "noise", "dc", "drop", "step"],
    },
    "observer": {
        "configs": ["sched_lpf1_fc2", "sched_lpf1_fc10",
                    "sched_lpf1_fc20", "sched_butter2_fc2",
                    "sched_butter2_fc5", "sched_butter2_fc10",
                    "sched_kalman_fc2", "sched_kalman_fc5",
                    "sched_kalman_fc10", "sched_raw"],
        "conds": ["2hz", "noise", "dc"],
    },
    "colored": {
        "configs": ["const2500", "const3000", "const3500", "const4000",
                    "const5000", "const6400", "sched"],
        # dist + extra kwargs are expanded in build_conditions()
        "conds": [],
    },
    "load": {
        "configs": ["const2500", "const3000", "const3500", "const4000",
                    "const5000", "const6400", "sched"],
        "conds": [],
    },
    "saturation": {
        "configs": ["const4000", "const5000", "const6400", "sched"],
        "conds": [],
    },
    "delay": {
        "configs": ["const4000", "const5000", "const6400", "sched",
                    "field6400"],
        "conds": [],
    },
}


def build_conditions(block):
    """Return {cond_name: kwargs} for a block."""
    if BLOCKS[block]["conds"]:
        return {c: dict(BASE_CONDS[c]) for c in BLOCKS[block]["conds"]}
    out = {}
    if block == "colored":
        # AR(1) velocity/force disturbance (std 0.03) and AR(1) measurement
        # noise (std 0.5 mm).  tau in seconds; reported as ms in the CSV.
        for tau in [0.02, 0.2, 1.0]:
            out[f"ou_tau{int(tau * 1000)}"] = dict(
                bias=0.03, dist="ou", ou_tau=tau)
        for tau in [0.02, 0.2]:
            out[f"colorednoise_tau{int(tau * 1000)}"] = dict(
                bias=0.0, dist="const", noise_tau=tau)
    elif block == "load":
        for pl in [0.0, 5.0, 10.0, 20.0]:
            out[f"pload{int(pl)}"] = dict(bias=0.0, dist="const", pload=pl)
    elif block == "saturation":
        for tm in [20.0, 22.0, 24.0, 26.0]:
            out[f"taumax{int(tm)}"] = dict(
                bias=0.02, dist="const", tau_max=tm)
    elif block == "delay":
        for d in [3, 6, 10, 15]:
            out[f"delay{d}"] = dict(bias=0.03, dist="sine", delay=d)
    return out


def one(task):
    block, name, cond, seed = task
    mode, spec, kp, filt = CONFIGS[name]
    kw = dict(COND_CACHE[block][cond])
    dly = kw.pop("delay", 3)
    m = run2(mode, Kp=kp, spec=spec, T=T, meas_noise=0.0005,
             delay=dly, seed=seed, **kw)
    if mode == "F":
        Kout, Kin, e0 = kp + 240.0, kp + 600.0, 0.0005
    elif name == "sched":
        Kout, Kin, e0 = 6400.0, 400.0, 0.0003
    elif name.startswith("sched_"):
        Kout, Kin, e0 = spec["Kout"], spec["Kin"], spec["e0"]
    else:
        Kout, Kin, e0 = spec["Kout"], spec["Kin"], spec["e0"]
    return {
        "experiment": block, "name": name, "type": mode, "Kp": kp,
        "Kout": Kout, "Kin": Kin, "e0_mm": e0 * 1000.0,
        "fc": 0.0 if spec is None else spec.get("sched_fc", 0.0),
        "sched_filter": filt, "bias": kw.get("bias", 0.0),
        "dist": kw.get("dist", "const"),
        "noise_mm": 0.5,
        "noise_tau_ms": kw.get("noise_tau", 0.0) * 1000.0,
        "ou_tau_ms": kw.get("ou_tau", 0.0) * 1000.0,
        "pload_N": kw.get("pload", 0.0), "tau_max": kw.get("tau_max", 80.0),
        "delay": dly, "T": T, "seed": seed, "t_step": 10.0 if
        kw.get("dist") in ("step", "drop") else "",
        "tag": cond,
        "final_mm": round(m["final_mm"], 6), "rms_mm": round(m["rms_mm"], 6),
        "mean_mm": round(m["mean_mm"], 6), "max_mm": round(m["max_mm"], 6),
        "gate_frac": round(m["gate_frac"], 4),
        "rec_max_mm": round(m["rec_max_mm"], 6)
        if np.isfinite(m["rec_max_mm"]) else "",
        "rec_rms_mm": round(m["rec_rms_mm"], 6)
        if np.isfinite(m["rec_rms_mm"]) else "",
        "settle_s": round(m["settle_s"], 4)
        if np.isfinite(m["settle_s"]) else "",
    }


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
    # Merge with existing CSV, replacing only this block's rows.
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
    print(f"[{block}] wrote {len(rows)} rows; total {len(allrows)} -> {OUT}")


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
        for col in ["rms_mm", "final_mm", "rec_max_mm", "settle_s"]:
            v = [float(x[col]) for x in rs if x.get(col, "") != ""]
            if v:
                out.append(f"{col[:-3]}={np.mean(v):.4f}+/-{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:10s} {key[1]:24s} {key[2]:20s} n={len(rs)} "
                     + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary2.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print("wrote", path)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summarize":
        summarize()
    elif arg == "all":
        for b in ["robust", "colored", "load", "saturation", "observer",
                  "delay"]:
            run_block(b)
            summarize()
    else:
        run_block(arg)
        summarize()
