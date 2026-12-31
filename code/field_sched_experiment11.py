#!/usr/bin/env python3
"""Round-11 CPU experiments (2026-12-30): p06 posture frontiers and realistic
velocity estimation for the 6D filtered-state gain schedule.

Blocks (10 seeds/cell, paired; 6D pose RMS mm):

  p06sat         p06 saturation below/around the gravity floor: sched,
                 perjoint guard, slow saturation cap, const4000.
  p06delay80     p06 delay frontier at tau_max=80: sched, const4000 and
                 vel_sensed, 3 conditions.
  p06delaylow    p06 delay x low-torque joint frontier (task 4): tau_max
                 18.5/20, delay 3..12, 2 Hz condition.
  vel6d_p06      vel_sensed at p06 vs radius schedule and fixed gains.
  robust         p06 vs p20 robustness: measurement noise, controller Kv
                 -30%, damping/friction -30%.
  velmeas_fc     6D velocity estimated by differencing noisy position
                 (vel_meas) vs controller-sensed velocity; filter fc sweep.
  velmeas_noise  noise sweep at fc=5 Hz.
  velmeas_e0     e0v sweep for vel_meas.
  velmeas_bias   static velocity-bias (DC) sweep: the 2D caveat.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment11.py all
CPU only; no manuscript/submission edits.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from arm6d_sched import run6d  # noqa: E402
from arm_sched import gauss_spec  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs11.csv")
SEEDS = range(10)
T = 20.0

FIELDS = [
    "experiment", "name", "tag", "posture", "goal_x", "goal_y", "goal_z",
    "sched_var", "Kp", "Kv", "kv_scale", "Kout", "Kin", "e0_mm", "e0v",
    "p", "fc", "bias", "dist", "sine_hz", "noise_mm", "noise_rot_mrad",
    "tau_max", "delay", "T", "seed", "win", "guard_mode", "mismatch",
    "mismatch_val", "pose_rms_mm", "pos_rms_mm", "rot_rms_mrad", "final_mm",
    "sat_frac", "tau_rms", "tau_util_max", "kout_min", "r_sched_mean",
    "g_goal_max", "g_goal_joint", "g_start_max", "g_start_joint",
]

POSTURES = {
    "p20": [0.542, 0.0, 0.20],
    "p06": [0.410, 0.0, 0.06],
}

BASE_CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}
CONDS = ["dc", "noise", "2hz"]

NUMS_SAT = [17.5, 18.0, 18.25, 18.5]
DELAYS80 = [0.0, 3.0, 6.0, 9.0, 10.0, 11.0, 12.0]
DELAYS_LOW = [3.0, 6.0, 9.0, 10.0, 11.0, 12.0]
TAUS_LOW = [18.5, 20.0]
TAUS_VEL = [18.5, 20.0, 30.0, 80.0]
FCS = [1.0, 2.0, 3.0, 5.0, 10.0]
NOISES_MM = [0.1, 0.2, 0.5, 1.0, 2.0]
E0S = [0.005, 0.01, 0.02, 0.05]
BIAS_DC = [0.02, 0.05, 0.1, 0.2]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(e0=0.0003, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e0))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


CAP_EXTRA = {"tau_mode": "slowcap", "tau_u0": 0.8, "tau_floor": 0.2,
             "sat_fc": 1.0, "sat_start": 0.5}


def cfg(spec, kp, sched_var="pos", **extra):
    return {"spec": spec, "kp": kp, "sched_var": sched_var, "extra": extra}


CONFIGS = {
    "const4000": cfg(const(4000), 4000),
    "const6400": cfg(const(6400), 6400),
    "sched": cfg(sched(0.0003, 5.0), 6400),
    "sched_pj": cfg(sched(0.0003, 5.0), 6400, guard_mode="perjoint"),
    "sched_cap": cfg(sched(0.0003, 5.0), 6400, **CAP_EXTRA),
}
for fc in FCS:
    CONFIGS["velmeas_e005_fc%g" % fc] = cfg(
        sched(0.005, fc), 6400, sched_var="vel_meas")
    CONFIGS["velsens_e005_fc%g" % fc] = cfg(
        sched(0.005, fc), 6400, sched_var="vel_sensed")
for e in E0S:
    CONFIGS["velmeas_e%g_fc5" % e] = cfg(
        sched(e, 5.0), 6400, sched_var="vel_meas")

CONDITIONS = {b: {} for b in [
    "p06sat", "p06delay80", "p06delaylow", "vel6d_p06", "robust",
    "velmeas_fc", "velmeas_noise", "velmeas_e0", "velmeas_bias"]}

ROBUST = {
    "n0.2": {"meas_noise": 0.0002},
    "n0.5": {"meas_noise": 0.0005},
    "n1.0": {"meas_noise": 0.0010},
    "n2.0": {"meas_noise": 0.0020},
    "kv0.7": {"kv_scale": 0.7},
    "damp0.7": {"mismatch": "damp", "mismatch_val": 0.7},
}


def tasks_for(block):
    out = []
    if block == "p06sat":
        for tau in NUMS_SAT:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm%g_%s" % (tau, c)
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p06"], tau_max=tau)
                for n in ["sched", "sched_pj", "sched_cap", "const4000"]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "p06delay80":
        for d in DELAYS80:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm80_dt%g_%s" % (d, c)
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p06"], tau_max=80.0,
                    delay=d)
                for n in ["sched", "const4000", "velsens_e005_fc5"]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "p06delaylow":
        for tau in TAUS_LOW:
            for d in DELAYS_LOW:
                tag = "p06_tm%g_dt%g_2hz" % (tau, d)
                CONDITIONS[block][tag] = dict(
                    **BASE_CONDS["2hz"], goal_pos=POSTURES["p06"],
                    tau_max=tau, delay=d)
                for n in ["sched", "sched_pj", "const4000"]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "vel6d_p06":
        for tau in TAUS_VEL:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm%g_%s" % (tau, c)
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p06"], tau_max=tau)
                for n in ["const4000", "const6400", "sched",
                          "velsens_e005_fc5"]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "robust":
        for post in ("p20", "p06"):
            for key, setting in ROBUST.items():
                for c, cc in BASE_CONDS.items():
                    tag = "%s_rob_%s_%s" % (post, key, c)
                    CONDITIONS[block][tag] = dict(
                        **cc, **setting, goal_pos=POSTURES[post],
                        tau_max=80.0)
                    for n in ["sched", "const4000"]:
                        for s in SEEDS:
                            out.append((block, n, tag, s))
    elif block == "velmeas_fc":
        for fc in FCS:
            for c, cc in BASE_CONDS.items():
                tag = "p20_fc%g_n0.5_%s" % (fc, c)
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p20"], tau_max=80.0,
                    meas_noise=0.0005)
                for n in ["const6400", "velmeas_e005_fc%g" % fc,
                          "velsens_e005_fc%g" % fc]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "velmeas_noise":
        for nm in NOISES_MM:
            for c, cc in BASE_CONDS.items():
                tag = "p20_fc5_n%g_%s" % (nm, c)
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p20"], tau_max=80.0,
                    meas_noise=nm / 1000.0)
                for n in ["const6400", "velmeas_e005_fc5",
                          "velsens_e005_fc5"]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "velmeas_e0":
        for e in E0S:
            for c, cc in BASE_CONDS.items():
                tag = "p20_e%g_fc5_n0.5_%s" % (e, c)
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p20"], tau_max=80.0,
                    meas_noise=0.0005)
                for n in ["velmeas_e%g_fc5" % e]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "velmeas_bias":
        for noise in [0.5, 0.1]:
            for b in BIAS_DC:
                tag = "p20_b%g_n%g_dc" % (b, noise)
                CONDITIONS[block][tag] = dict(
                    bias=b, dist="const", goal_pos=POSTURES["p20"],
                    tau_max=80.0, meas_noise=noise / 1000.0)
                for n in ["velmeas_e005_fc5", "velsens_e005_fc5"]:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    return out


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    cf = CONFIGS[name]
    goal = c.get("goal_pos")
    kv_scale = float(c.get("kv_scale", 1.0))
    kw = dict(
        mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
        meas_noise=c.get("meas_noise", 0.0005), meas_noise_rot=0.0005,
        seed=seed, delay=c.get("delay", 3.0), tau_max=c.get("tau_max", 80.0),
        bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
        sine_hz=2.0, win=2.0, sched_var=cf["sched_var"],
        goal_pos=goal, kv_scale=kv_scale,
        mismatch=c.get("mismatch", None),
        mismatch_val=c.get("mismatch_val", 1.0))
    kw.update(cf["extra"])
    r = run6d(**kw)
    row = {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": "p20" if (goal is not None and abs(goal[0] - 0.542) < 1e-9)
                   else "p06",
        "sched_var": cf["sched_var"],
        "Kp": cf["kp"], "Kv": 60.0, "kv_scale": kv_scale,
        "Kout": cf["spec"]["Kout"], "Kin": cf["spec"]["Kin"],
        "e0_mm": (cf["spec"]["e0"] * 1000.0
                  if cf["sched_var"] == "pos" else ""),
        "e0v": (cf["spec"]["e0"]
                if cf["sched_var"] in ("vel_sensed", "vel_meas") else ""),
        "p": cf["spec"].get("p", 2.0),
        "fc": cf["spec"].get("sched_fc", 0.0),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": 2.0,
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "noise_rot_mrad": 0.5, "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3.0), "T": T, "win": 2.0,
        "guard_mode": cf["extra"].get("guard_mode", "none"),
        "mismatch": (c.get("mismatch") or ""),
        "mismatch_val": c.get("mismatch_val", 1.0),
        "pose_rms_mm": r["pose_rms_mm"], "pos_rms_mm": r["pos_rms_mm"],
        "rot_rms_mrad": r["rot_rms_mrad"], "final_mm": r["final_mm"],
        "sat_frac": r["sat_frac"], "tau_rms": r["tau_rms"],
        "tau_util_max": r["tau_util_max"], "kout_min": r["kout_min"],
        "r_sched_mean": r["r_sched_mean"],
        "g_goal_max": r["g_goal_max"], "g_goal_joint": r["g_goal_joint"],
        "g_start_max": r["g_start_max"],
        "g_start_joint": r["g_start_joint"],
        "goal_x": float(goal[0]), "goal_y": float(goal[1]),
        "goal_z": float(goal[2]),
    }
    return row


def summarize():
    if not os.path.exists(OUT):
        print("no CSV")
        return
    with open(OUT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["experiment"], r["name"], r["tag"]), []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        v = [float(x["pose_rms_mm"]) for x in rs
             if x.get("pose_rms_mm", "") not in ("", None)]
        v = [z for z in v if np.isfinite(z)]
        if v:
            lines.append("%-14s %-26s %-34s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], key[2], len(rs),
                            np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary11.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text[:2000])
    print("wrote", path)


def run_block(block):
    tasks = tasks_for(block)
    print("[%s] %d runs" % (block, len(tasks)), flush=True)
    with Pool(processes=16) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    old = []
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f)
                   if r["experiment"] != block]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    allrows = old + rows
    tmp = OUT + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in allrows:
            w.writerow(r)
    os.replace(tmp, OUT)
    print("[%s] wrote %d; total %d" % (block, len(rows), len(allrows)),
          flush=True)


BLOCKS = ["p06sat", "p06delay80", "p06delaylow", "vel6d_p06", "robust",
          "velmeas_fc", "velmeas_noise", "velmeas_e0", "velmeas_bias"]

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summarize":
        summarize()
    elif arg == "all":
        for b in BLOCKS:
            run_block(b)
            summarize()
    else:
        run_block(arg)
        summarize()
