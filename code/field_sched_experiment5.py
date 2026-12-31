#!/usr/bin/env python3
"""Round-5 CPU experiments (2026-12-30):

  pose6d : full 6-D pose-hold operational-space PD on UR10e, filtered-state
           schedule vs constant gains / field-like pocket / sched6 ablation.
  delay5 : online delay estimator, improved joint (a,v) regression + early
           latch vs the round-4 F/a cross-correlation, closed-loop phase law.
  robust5: parameter mismatch (controller Kv, plant inertia, plant
           damping+friction) at nominal and tau_max=20 (cap test).

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment5.py pose6d
    nice -n 19 python field_sched_experiment5.py delay5
    nice -n 19 python field_sched_experiment5.py robust5
    nice -n 19 python field_sched_experiment5.py summarize

Each block replaces only its own rows in experiments/data/field_sched_runs5.csv.
Ten seeds (0-9) per cell.  CPU only; no manuscript/submission edits.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arm_sched4 as A4  # noqa: E402
from arm6d_sched import run6d  # noqa: E402
from arm_sched import field_spec, gauss_spec  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs5.csv")
SEEDS = range(10)
T = 20.0

FIELDS = [
    "experiment", "name", "type", "Kp", "Kout", "Kin", "e0_mm", "fc",
    "sched_filter", "bias", "dist", "noise_mm", "tau_max", "delay", "T",
    "seed", "t_step", "tag", "mismatch", "mismatch_val",
    "final_mm", "rms_mm", "mean_mm", "max_mm", "gate_frac", "rec_max_mm",
    "rec_rms_mm", "settle_s", "sat_frac", "tau_rms", "tau_util_max",
    "kout_min", "sup_e_max", "sup_osc_max", "fc_mean", "fc_min",
    "u_slow_max", "d_est", "m_est", "b_est", "kp_bound", "d_est_latch",
    "pos_rms_mm", "rot_rms_mrad", "pose_rms_mm",
]

# ---------------------------------------------------------------- 2D configs
def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(kout=6400, kin=400, e0=0.0003, fc=5.0, filt="lpf1"):
    return dict(gauss_spec(kout, kin, e0), sched_fc=fc, sched_filter=filt)


# name -> (spec, Kp, filter label, extra kwargs)
CONFIGS2 = {
    "const4000": (const(4000), 4000, "", {}),
    "const5000": (const(5000), 5000, "", {}),
    "const6400": (const(6400), 6400, "", {}),
    "sched": (sched(), 6400, "lpf1", {}),
    "sched_cap8": (sched(), 6400, "lpf1",
                   {"tau_mode": "slowcap", "tau_u0": 0.8,
                    "tau_floor": 0.2, "sat_fc": 1.0, "sat_start": 0.5}),
    "sched_sup_latch": (sched(), 6400, "lpf1",
                        {"supervisor": True, "sup_thresh": 0.0025,
                         "sup_rate": 20.0, "sup_recover": 0.0,
                         "sup_floor": 0.625, "sup_use_osc": True,
                         "sup_osc_thresh": 0.003, "sup_flatten": True}),
    "phase_old": (sched(), 6400, "lpf1",
                  {"delay_mode": "phase", "phase_est": "corr",
                   "phase_pm": 0.10, "phase_pm_ident": 0.35,
                   "phase_ident_end": 3.0, "phase_delay_thresh": 12.0,
                   "phase_flatten": True}),
    "phase_new": (sched(), 6400, "lpf1",
                  {"delay_mode": "phase", "phase_est": "joint",
                   "phase_latch_delay": True, "phase_latch_window": 0.1,
                   "phase_pm": 0.10, "phase_pm_ident": 0.35,
                   "phase_ident_end": 3.0, "phase_delay_thresh": 11.5,
                   "phase_flatten": True}),
    "phase_new_hybrid": (sched(), 6400, "lpf1",
                         {"delay_mode": "phase", "phase_est": "joint",
                          "phase_latch_delay": True,
                          "phase_latch_window": 0.1,
                          "phase_pm": 0.10, "phase_pm_ident": 0.35,
                          "phase_ident_end": 3.0,
                          "phase_delay_thresh": 11.5,
                          "phase_flatten": True,
                          "supervisor": True, "sup_thresh": 0.0025,
                          "sup_rate": 20.0, "sup_recover": 0.0,
                          "sup_floor": 0.625, "sup_use_osc": True,
                          "sup_osc_thresh": 0.003, "sup_flatten": True}),
}

# ---------------------------------------------------------------- 6D configs
def const6(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


M6 = {
    "const2500": (const6(2500), 2500, False),
    "const4000": (const6(4000), 4000, False),
    "const5000": (const6(5000), 5000, False),
    "const6400": (const6(6400), 6400, False),
    "field6400": (dict(field_spec(6400, 60), sched_fc=0.0), 6400, False),
    "sched": (dict(gauss_spec(6400, 400, 0.0003), sched_fc=5.0), 6400, False),
    "sched6": (dict(gauss_spec(6400, 400, 0.0003), sched_fc=5.0), 6400, True),
}

BLOCKS = {
    "pose6d": {
        "configs": list(M6),
        "conds": {
            "dc": dict(bias=0.02, dist="const", delay=3),
            "noise": dict(bias=0.0, dist="const", delay=3),
            "2hz": dict(bias=0.03, dist="sine", delay=3),
            "delay10_2hz": dict(bias=0.03, dist="sine", delay=10),
            "delay12_2hz": dict(bias=0.03, dist="sine", delay=12),
        },
    },
    "delay5": {
        "configs": ["const4000", "const5000", "const6400", "sched",
                    "sched_sup_latch", "phase_old", "phase_new",
                    "phase_new_hybrid"],
        "conds": {f"delay{d}": dict(bias=0.03, dist="sine", delay=d)
                  for d in [3, 10, 12, 15]},
    },
    "robust5": {
        "configs": ["const4000", "const5000", "const6400", "sched",
                    "sched_cap8"],
        "conds": {
            "dc": dict(bias=0.02, dist="const", tau_max=80.0),
            "noise": dict(bias=0.0, dist="const", tau_max=80.0),
            "2hz": dict(bias=0.03, dist="sine", tau_max=80.0),
            "noise_tm20": dict(bias=0.0, dist="const", tau_max=20.0),
        },
        "mismatch": {
            "base": ("none", 1.0),
            "kv_low": ("kv", 0.7),
            "kv_high": ("kv", 1.3),
            "inertia_low": ("inertia", 0.7),
            "inertia_high": ("inertia", 1.3),
            "damp_low": ("damp", 0.7),
            "damp_high": ("damp", 1.3),
        },
    },
}

_ORIG_LOAD = A4.load


def _load_mismatch(kind, val):
    def loader(e_mm=0.0, pillars=()):
        m, d = _ORIG_LOAD(e_mm, pillars)
        if kind == "inertia":
            m.body_inertia[:] *= val
        elif kind == "damp":
            m.dof_damping[:] *= val
            m.dof_frictionloss[:] *= val
        return m, d
    return loader


def build_conditions(block):
    return BLOCKS[block]["conds"]


def _row_common(block, name, tag, seed):
    return {"experiment": block, "name": name, "tag": tag, "seed": seed,
            "T": T, "noise_mm": 0.5, "t_step": ""}


def one(task):
    block, name, cond, seed, mis_name, mis_kind, mis_val = task
    if block == "pose6d":
        spec, kp, sched_rot = M6[name]
        c = BLOCKS["pose6d"]["conds"][cond]
        r = run6d(mode="S", Kp=kp, spec=spec, T=T, meas_noise=0.0005,
                  meas_noise_rot=0.0005, delay=c["delay"], seed=seed,
                  bias=c["bias"], dist=c["dist"], sched_rot=sched_rot)
        row = _row_common(block, name, cond, seed)
        row.update({
            "type": "6D", "Kp": kp, "Kout": spec["Kout"],
            "Kin": spec["Kin"], "e0_mm": spec["e0"] * 1000.0,
            "fc": spec.get("sched_fc", 0.0),
            "sched_filter": "lpf1" if spec.get("sched_fc", 0.0) > 0 else "",
            "bias": c["bias"], "dist": c["dist"],
            "tau_max": 80.0, "delay": c["delay"],
            "mismatch": "none", "mismatch_val": 1.0,
            "final_mm": round(r["final_mm"], 6),
            "rms_mm": round(r["pos_rms_mm"], 6),
            "sat_frac": 0.0, "tau_rms": round(r["tau_rms"], 4),
            "kout_min": round(r["kout_min"], 4),
            "pos_rms_mm": round(r["pos_rms_mm"], 6),
            "rot_rms_mrad": round(r["rot_rms_mrad"], 6),
            "pose_rms_mm": round(r["pose_rms_mm"], 6),
        })
        return row

    # 2D blocks
    spec, kp, filt, extra = CONFIGS2[name]
    c = dict(BLOCKS[block]["conds"][cond])
    extra = dict(extra)
    c = dict(c)
    dly = c.pop("delay", 3)
    if block == "robust5":
        if mis_kind == "kv":
            extra["Kv"] = 60.0 * mis_val
        elif mis_kind in ("inertia", "damp"):
            A4.load = _load_mismatch(mis_kind, mis_val)
    try:
        r = A4.run4("S", Kp=kp, spec=spec, T=T, meas_noise=0.0005,
                    delay=dly, seed=seed, **c, **extra)
    finally:
        if mis_kind in ("inertia", "damp"):
            A4.load = _ORIG_LOAD
    row = _row_common(block, name, cond, seed)
    row.update({
        "type": "S", "Kp": kp, "Kout": spec["Kout"], "Kin": spec["Kin"],
        "e0_mm": spec["e0"] * 1000.0, "fc": spec.get("sched_fc", 0.0),
        "sched_filter": filt, "bias": c.get("bias", 0.0),
        "dist": c.get("dist", "const"),
        "tau_max": c.get("tau_max", 80.0), "delay": dly,
        "mismatch": mis_name, "mismatch_val": mis_val,
    })
    for col in ["final_mm", "rms_mm", "mean_mm", "max_mm", "gate_frac",
                "rec_max_mm", "rec_rms_mm", "settle_s", "sat_frac",
                "tau_rms", "tau_util_max", "kout_min", "sup_e_max",
                "sup_osc_max", "fc_mean", "fc_min", "u_slow_max",
                "d_est", "m_est", "b_est", "kp_bound", "d_est_latch"]:
        v = r.get(col, float("nan"))
        if col in ("gate_frac", "sat_frac"):
            row[col] = round(v, 4)
        elif col in ("tau_util_max", "kout_min", "fc_mean", "fc_min"):
            row[col] = round(v, 4)
        else:
            row[col] = round(v, 6) if np.isfinite(v) else ""
    return row


def run_block(block):
    cfgs = BLOCKS[block]["configs"]
    conds = list(BLOCKS[block]["conds"])
    if block == "robust5":
        mis = list(BLOCKS["robust5"]["mismatch"].items())
    else:
        mis = [("none", ("none", 1.0))]
    tasks = []
    for c in cfgs:
        for k in conds:
            for mname, (mkind, mval) in mis:
                for s in SEEDS:
                    if block == "robust5":
                        tasks.append((block, c, k, s, mname, mkind, mval))
                    else:
                        tasks.append((block, c, k, s, "none", "none", 1.0))
    print(f"[{block}] {len(tasks)} runs: {len(cfgs)} configs x "
          f"{len(conds)} conds x {len(mis)} mismatch x {len(SEEDS)} seeds",
          flush=True)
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
        key = (r["experiment"], r["tag"], r["name"], r["mismatch"])
        groups.setdefault(key, []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        out = []
        for col in ["rms_mm", "pos_rms_mm", "rot_rms_mrad", "pose_rms_mm",
                    "sat_frac", "kout_min", "u_slow_max", "d_est",
                    "d_est_latch", "m_est", "b_est"]:
            v = [float(x[col]) for x in rs if x.get(col, "") != ""]
            if v and np.all(np.isfinite(v)):
                out.append(f"{col[:-3]}={np.mean(v):.4f}+/-"
                           f"{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:8s} {key[1]:14s} {key[2]:18s} "
                     f"{key[3]:12s} n={len(rs)} " + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary5.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print("wrote", path)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summarize":
        summarize()
    elif arg == "all":
        for b in ["pose6d", "delay5", "robust5"]:
            run_block(b)
            summarize()
    else:
        run_block(arg)
        summarize()
