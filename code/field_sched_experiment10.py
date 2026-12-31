#!/usr/bin/env python3
"""Round-10 CPU experiments (2026-12-30): 6D gravity floor + 6D vel_sensed.

Blocks (10 seeds/cell, paired; 6D pose RMS):

  gravff      gravity feedforward verification: gravity-only hold
              (Kp=Kv=0) at several goal postures, with/without gravity
              compensation, over tau_max.  A static hold is possible iff
              tau_max >= max_j |g_j(goal)|.
  gravff_ctl  standard sched controller with gravity_comp on/off (p20).
  posture     6D saturation over FOUR goal postures (p20 default, p15,
              p10, p06 low-gravity): does the all-seed tau threshold track
              max_j |g_j| along the start->goal path?  Methods: sched,
              perjoint (gravity priority), reserve (Kp reduction),
              const4000, sched_cap.
  nominal     Pareto at each posture (tau_max=80, fixed-gain curve + sched).
  vel6d       6D vel_sensed schedule (5 Hz filtered measured task velocity,
              e0v=0.005 m/s) vs radius schedule and const2500/4000/6400 at
              tau_max=30 and 80.
  vel6d_e0    vel_sensed threshold sweep at tau_max=80.
  prio        per-joint feedforward priority scaling (softprio) vs
              perjoint/reserve at the default posture boundary.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment10.py all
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs10.csv")
SEEDS = range(10)
T = 20.0
T_GRAV = 10.0

FIELDS = [
    "experiment", "name", "tag", "posture", "goal_x", "goal_y", "goal_z",
    "start_x", "start_y", "start_z", "sched_var", "Kp", "Kv", "Kout", "Kin",
    "e0_mm", "e0v", "p", "fc", "bias", "dist", "sine_hz", "noise_mm",
    "noise_rot_mrad", "tau_max", "delay", "T", "seed", "win",
    "gravity_comp", "gravity_scale", "guard_mode", "guard_alpha",
    "rms_mm", "pose_rms_mm", "pos_rms_mm", "rot_rms_mrad", "final_mm",
    "sat_frac", "tau_rms", "tau_util_max", "kout_min", "r_sched_mean",
    "u_slow_max",
    "g_goal_max", "g_goal_joint", "g_start_max", "g_start_joint",
    "g_max_run", "force_g_max", "force_g_joint",
]

# ---------------------------------------------------------------- postures
# goal positions in the workspace (y=0).  The default is [X0+0.022,0,0.20];
# p06 is the low-gravity posture found by the workspace gravity scan.
POSTURES = {
    "p20": [0.542, 0.0, 0.20],
    "p15": [0.542, 0.0, 0.15],
    "p10": [0.460, 0.0, 0.10],
    "p06": [0.410, 0.0, 0.06],
}
# measured max_j |g_j| (N m) along the IK path from start (goal-0.10 x) to
# goal, handy for the analysis (recomputed from the run's g_goal/g_start).
POSTURE_TAUS = {
    "p20": [27.5, 27.95, 28.0, 28.5, 29.0, 30.0],
    "p15": [26.0, 27.0, 27.2, 27.5, 28.0, 29.0],
    "p10": [21.0, 22.0, 22.5, 23.0, 24.0],
    "p06": [18.0, 18.5, 19.0, 19.5, 20.0, 22.0],
}
GRAV_TAUS = [18.0, 19.0, 20.0, 24.0, 28.0, 28.5, 29.0, 30.0, 80.0]

# ---------------------------------------------------------------- specs
def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(kout=6400, kin=400, e0=0.0003, fc=5.0, p=2.0, **extra):
    sp = dict(gauss_spec(kout, kin, e0))
    sp["p"] = p
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    sp.update(extra)
    return sp


CAP_EXTRA = {"tau_mode": "slowcap", "tau_u0": 0.8, "tau_floor": 0.2,
             "sat_fc": 1.0, "sat_start": 0.5}


def cfg(spec, kp, sched_var="pos", **extra):
    return {"spec": spec, "kp": kp, "sched_var": sched_var, "extra": extra}


CONFIGS = {
    "const2500": cfg(const(2500), 2500),
    "const4000": cfg(const(4000), 4000),
    "const5000": cfg(const(5000), 5000),
    "const6400": cfg(const(6400), 6400),
    "sched": cfg(sched(), 6400),
    "sched_pj": cfg(sched(), 6400, guard_mode="perjoint"),
    "sched_reserve": cfg(sched(), 6400, guard_mode="reserve",
                         guard_floor=0.05),
    "sched_cap": cfg(sched(), 6400, **CAP_EXTRA),
    "sched_softprio_0.5": cfg(sched(), 6400, guard_mode="softprio",
                              guard_alpha=0.5),
    "sched_softprio_1": cfg(sched(), 6400, guard_mode="softprio",
                            guard_alpha=1.0),
    "sched_softprio_2": cfg(sched(), 6400, guard_mode="softprio",
                            guard_alpha=2.0),
}
VELSENS_E0 = [0.001, 0.002, 0.003, 0.005, 0.008, 0.010, 0.020]
for e in VELSENS_E0:
    CONFIGS[f"sched_velsens_{e:g}"] = cfg(
        sched(e0=e), 6400, sched_var="vel_sensed")

# ---------------------------------------------------------------- conditions
BASE_CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}
CONDITIONS = {
    "gravff": {},
    "gravff_ctl": {},
    "posture": {},
    "nominal": {},
    "vel6d": {},
    "vel6d_e0": {},
    "prio": {},
}

METHODS_POSTURE = ["sched", "sched_pj", "sched_reserve", "const4000",
                   "sched_cap"]
METHODS_POSTURE_MID = ["sched", "sched_pj", "const4000"]
METHODS_NOMINAL = ["const2500", "const4000", "const5000", "const6400",
                   "sched"]
METHODS_VEL = ["const2500", "const4000", "const6400", "sched",
               "sched_velsens_0.005"]
METHODS_PRIO = ["sched", "sched_pj", "sched_softprio_0.5",
                "sched_softprio_1", "sched_softprio_2"]
TAUS_VEL = [30.0, 80.0]
TAUS_PRIO = [27.95, 28.0, 28.5, 29.0]


def tasks_for(block):
    out = []
    if block == "gravff":
        for p in POSTURES:
            for comp in [1, 0]:
                for tau in GRAV_TAUS:
                    tag = f"{p}_c{comp}_tm{tau:g}"
                    CONDITIONS[block][tag] = dict(
                        goal_pos=POSTURES[p], gravity_comp=comp,
                        tau_max=tau)
                    for s in SEEDS:
                        out.append((block, "gravity_only", tag, s))
    elif block == "gravff_ctl":
        for comp in [1, 0]:
            for c, cc in BASE_CONDS.items():
                tag = f"c{comp}_{c}"
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p20"], gravity_comp=comp,
                    tau_max=80.0)
                for s in SEEDS:
                    out.append((block, "sched", tag, s))
    elif block == "posture":
        for p in POSTURES:
            for tau in POSTURE_TAUS[p]:
                for c, cc in BASE_CONDS.items():
                    tag = f"{p}_tm{tau:g}_{c}"
                    CONDITIONS[block][tag] = dict(
                        **cc, goal_pos=POSTURES[p], tau_max=tau)
                    mset = (METHODS_POSTURE if p in ("p20", "p06")
                            else METHODS_POSTURE_MID)
                    for n in mset:
                        for s in SEEDS:
                            out.append((block, n, tag, s))
    elif block == "nominal":
        for p in ("p20", "p06"):
            for c, cc in BASE_CONDS.items():
                tag = f"{p}_{c}"
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES[p], tau_max=80.0)
                for n in METHODS_NOMINAL:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "vel6d":
        for tau in TAUS_VEL:
            for c, cc in BASE_CONDS.items():
                tag = f"tm{tau:g}_{c}"
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p20"], tau_max=tau)
                for n in METHODS_VEL:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "vel6d_e0":
        for c, cc in BASE_CONDS.items():
            tag = f"tm80_{c}"
            CONDITIONS[block][tag] = dict(
                **cc, goal_pos=POSTURES["p20"], tau_max=80.0)
            for e in VELSENS_E0:
                n = f"sched_velsens_{e:g}"
                for s in SEEDS:
                    out.append((block, n, tag, s))
    elif block == "prio":
        for tau in TAUS_PRIO:
            for c, cc in BASE_CONDS.items():
                tag = f"tm{tau:g}_{c}"
                CONDITIONS[block][tag] = dict(
                    **cc, goal_pos=POSTURES["p20"], tau_max=tau)
                for n in METHODS_PRIO:
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    return out


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    cf = CONFIGS.get(name)
    extra = dict(cf["extra"]) if cf else {}
    goal = c.get("goal_pos")
    row = {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": tag.split("_")[0] if block in ("gravff", "posture",
                                                  "nominal") else "p20",
        "sched_var": cf["sched_var"] if cf else "none",
        "Kp": cf["kp"] if cf else 0.0, "Kv": (60.0 if cf else 0.0),
        "Kout": cf["spec"]["Kout"] if cf else "",
        "Kin": cf["spec"]["Kin"] if cf else "",
        "e0_mm": (cf["spec"]["e0"] * 1000.0
                  if (cf and cf["sched_var"] == "pos") else ""),
        "e0v": (cf["spec"]["e0"]
                if (cf and cf["sched_var"] == "vel_sensed") else ""),
        "p": cf["spec"].get("p", 2.0) if cf else "",
        "fc": cf["spec"].get("sched_fc", 0.0) if cf else 0.0,
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0), "noise_mm": 0.5,
        "noise_rot_mrad": 0.5, "tau_max": c.get("tau_max", 80.0),
        "delay": (0 if block == "gravff" else 3),
        "T": (T_GRAV if block == "gravff" else T),
        "win": 2.0, "gravity_comp": int(c.get("gravity_comp", 1)),
        "gravity_scale": 1.0,
        "guard_mode": extra.get("guard_mode", "none"),
        "guard_alpha": extra.get("guard_alpha", ""),
    }
    if block == "gravff":
        r = run6d(mode="S", Kp=0.0, Kv=0.0, spec=None,
                  goal_pos=goal, start_offset=(0.0, 0.0, 0.0),
                  gravity_comp=bool(c.get("gravity_comp", 1)),
                  gravity_scale=1.0, tau_max=c["tau_max"],
                  bias=0.0, dist="const", meas_noise=0.0005,
                  meas_noise_rot=0.0, delay=0, seed=seed, T=T_GRAV)
    else:
        kw = dict(mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
                  meas_noise=0.0005, meas_noise_rot=0.0005, seed=seed,
                  delay=3, tau_max=c.get("tau_max", 80.0),
                  bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
                  sine_hz=c.get("sine_hz", 2.0), win=2.0,
                  sched_var=cf["sched_var"], goal_pos=goal,
                  gravity_comp=bool(c.get("gravity_comp", 1)))
        kw.update(extra)
        r = run6d(**kw)
    row.update({
        "rms_mm": r["pose_rms_mm"], "pose_rms_mm": r["pose_rms_mm"],
        "pos_rms_mm": r["pos_rms_mm"], "rot_rms_mrad": r["rot_rms_mrad"],
        "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
        "tau_rms": r["tau_rms"], "tau_util_max": r["tau_util_max"],
        "kout_min": r["kout_min"],
        "r_sched_mean": r.get("r_sched_mean", ""),
        "u_slow_max": r["u_slow_max"],
        "g_goal_max": r["g_goal_max"], "g_goal_joint": r["g_goal_joint"],
        "g_start_max": r["g_start_max"],
        "g_start_joint": r["g_start_joint"],
        "g_max_run": r["g_max_run"],
        "force_g_max": max(np.abs(r["g_goal"])),
        "force_g_joint": int(np.argmax(np.abs(r["g_goal"]))),
        "goal_x": float(goal[0]) if goal is not None else "",
        "goal_y": float(goal[1]) if goal is not None else "",
        "goal_z": float(goal[2]) if goal is not None else "",
    })
    # record the actual start (goal - 0.10 x, or goal for gravff holds)
    off = (0.0 if block == "gravff" else 0.10)
    row["start_x"] = (row["goal_x"] - off) if goal is not None else ""
    row["start_y"] = row["goal_y"]
    row["start_z"] = row["goal_z"]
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
            lines.append("%-10s %-22s %-24s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], key[2], len(rs),
                            np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary10.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text[:2000])
    print("wrote", path)


def run_block(block):
    tasks = tasks_for(block)
    print(f"[{block}] {len(tasks)} runs", flush=True)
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
    print(f"[{block}] wrote {len(rows)}; total {len(allrows)}", flush=True)


BLOCKS = ["gravff", "gravff_ctl", "posture", "nominal", "vel6d",
          "vel6d_e0", "prio"]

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
