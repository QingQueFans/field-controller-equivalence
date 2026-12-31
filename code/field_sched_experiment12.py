#!/usr/bin/env python3
"""Round-12 CPU experiments (2026-12-30): finish/repair round 11 and broad
6D supplement.  CPU only, 10 seeds/cell, paired, true-position/pose metrics.

Part A  -> experiments/data/field_sched_runs11b.csv   (A1-A5)
  p06delay80_ext   p06 tau=80 delay 14..24 (sched/const4000/velsens)
  p06delaylow_ext  p06 tau=18.5/19/20 delay 13..24 (2 Hz; const4000/sched/
                   sched_pj/sched_capguard/sched_cap)
  p06sat2          p06 tau 17.5..19.25, five methods incl. capguard
  robust_p06       p06 vs p20 robustness (noise 0.1..2.0, Kv -30%, damp -30%)
  velmeas_p06      6D vel_meas (noisy position differencing) fc/noise/e0v/bias
  delay_tau_p06    p06 delay x tau joint (d 6/10/14/18 x tau 18.5/20/24/40)

Part B  -> experiments/data/field_sched_runs12.csv    (B1-B3)
  noise6d          6D white-noise sweep 0..2 mm, sched/velsens/const4000/6400
  freq6d           6D sine sweep 0.5..10 Hz, same four methods
  p06floor6d       p06 tau 15..17.5 with perjoint guard / gravity-aware
                   policies (plus xy-only vs pose metric)

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment12.py all
    nice -n 19 python field_sched_experiment12.py A
    nice -n 19 python field_sched_experiment12.py B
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

OUT_A = os.path.join(HERE, "experiments", "data", "field_sched_runs11b.csv")
OUT_B = os.path.join(HERE, "experiments", "data", "field_sched_runs12.csv")
SEEDS = range(10)
T = 20.0

FIELDS = [
    "experiment", "name", "tag", "posture", "goal_x", "goal_y", "goal_z",
    "sched_var", "Kp", "Kv", "kv_scale", "Kout", "Kin", "e0_mm", "e0v",
    "p", "fc", "bias", "dist", "sine_hz", "noise_mm", "noise_rot_mrad",
    "tau_max", "delay", "T", "seed", "win", "guard_mode", "mismatch",
    "mismatch_val", "pose_rms_mm", "pos_rms_mm", "xy_rms_mm", "z_rms_mm",
    "rot_rms_mrad", "final_mm", "sat_frac", "tau_rms", "tau_util_max",
    "kout_min", "r_sched_mean", "g_goal_max", "g_goal_joint", "g_start_max",
    "g_start_joint", "u_slow_max", "vel_guard",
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
CAPGUARD_EXTRA = dict(CAP_EXTRA, vel_guard=True, vel_ref=0.10,
                      vel_guard_tau=20.0)


def cfg(spec, kp, sched_var="pos", **extra):
    return {"spec": spec, "kp": kp, "sched_var": sched_var, "extra": extra}


CONFIGS = {
    "const4000": cfg(const(4000), 4000),
    "const6400": cfg(const(6400), 6400),
    "const4000_pj": cfg(const(4000), 4000, guard_mode="perjoint"),
    "sched": cfg(sched(0.0003, 5.0), 6400),
    "sched_pj": cfg(sched(0.0003, 5.0), 6400, guard_mode="perjoint"),
    "sched_cap": cfg(sched(0.0003, 5.0), 6400, **CAP_EXTRA),
    "sched_capguard": cfg(sched(0.0003, 5.0), 6400, **CAPGUARD_EXTRA),
    "sched_soft2": cfg(sched(0.0003, 5.0), 6400, guard_mode="softprio",
                       guard_alpha=2.0),
    "velsens_e005_fc5": cfg(sched(0.005, 5.0), 6400,
                            sched_var="vel_sensed"),
}
for fc in [1.0, 2.0, 3.0, 5.0, 10.0]:
    CONFIGS["velmeas_e005_fc%g" % fc] = cfg(
        sched(0.005, fc), 6400, sched_var="vel_meas")
    CONFIGS["velsens_e005_fc%g" % fc] = cfg(
        sched(0.005, fc), 6400, sched_var="vel_sensed")
for e in [0.005, 0.01, 0.02, 0.05]:
    CONFIGS["velmeas_e%g_fc5" % e] = cfg(
        sched(e, 5.0), 6400, sched_var="vel_meas")

DELAYS80_EXT = [14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
DELAYS_LOW_EXT = [13.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
TAUS_LOW_EXT = [18.5, 19.0, 20.0]
TAUS_SAT2 = [17.5, 17.75, 18.0, 18.25, 18.5, 18.75, 19.0, 19.25]
ROBUST = {
    "n0.1": {"meas_noise": 0.0001},
    "n0.2": {"meas_noise": 0.0002},
    "n0.5": {"meas_noise": 0.0005},
    "n1.0": {"meas_noise": 0.0010},
    "n2.0": {"meas_noise": 0.0020},
    "kv0.7": {"kv_scale": 0.7},
    "damp0.7": {"mismatch": "damp", "mismatch_val": 0.7},
}
FCS = [1.0, 2.0, 3.0, 5.0, 10.0]
NOISES = [0.1, 0.2, 0.5, 1.0, 2.0]
E0S = [0.005, 0.01, 0.02, 0.05]
BIAS_DC = [0.02, 0.05, 0.1, 0.2]
DELAY_TAU = [6.0, 10.0, 14.0, 18.0]
TAUS_JOINT = [18.5, 20.0, 24.0, 40.0]
NOISES_B = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5,
            2.0]
FREQS_B = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
TAUS_FLOOR = [15.0, 16.0, 16.5, 17.0, 17.25, 17.5]

CONDITIONS = {}


def add(block, tag, **kw):
    CONDITIONS.setdefault(block, {})[tag] = kw


def tasks_for(block):
    out = []
    if block == "p06delay80_ext":
        for d in DELAYS80_EXT:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm80_dt%g_%s" % (d, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=80.0,
                    delay=d, **cc)
                for n in ["sched", "const4000", "velsens_e005_fc5"]:
                    out += [(block, n, tag, s) for s in SEEDS]
    elif block == "p06delaylow_ext":
        for tau in TAUS_LOW_EXT:
            for d in DELAYS_LOW_EXT:
                tag = "p06_tm%g_dt%g_2hz" % (tau, d)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=tau,
                    delay=d, **BASE_CONDS["2hz"])
                for n in ["const4000", "sched", "sched_pj",
                          "sched_capguard", "sched_cap"]:
                    out += [(block, n, tag, s) for s in SEEDS]
    elif block == "p06delaylow19early":
        for d in [3.0, 6.0, 9.0, 10.0, 11.0, 12.0]:
            tag = "p06_tm19_dt%g_2hz" % d
            add(block, tag, goal_pos=POSTURES["p06"], tau_max=19.0,
                delay=d, **BASE_CONDS["2hz"])
            for n in ["const4000", "sched", "sched_pj", "sched_capguard",
                      "sched_cap"]:
                out += [(block, n, tag, s) for s in SEEDS]
    elif block == "p06sat2":
        for tau in TAUS_SAT2:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm%g_%s" % (tau, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=tau, **cc)
                for n in ["const4000", "sched", "sched_pj", "sched_cap",
                          "sched_capguard"]:
                    out += [(block, n, tag, s) for s in SEEDS]
    elif block == "robust_p06":
        for post in ("p20", "p06"):
            for key, setting in ROBUST.items():
                for c, cc in BASE_CONDS.items():
                    tag = "%s_rob_%s_%s" % (post, key, c)
                    add(block, tag, goal_pos=POSTURES[post], tau_max=80.0,
                        **cc, **setting)
                    for n in ["const4000", "sched", "velsens_e005_fc5"]:
                        out += [(block, n, tag, s) for s in SEEDS]
    elif block == "velmeas_p06":
        for fc in FCS:
            for c, cc in BASE_CONDS.items():
                tag = "p06_fc%g_n0.5_%s" % (fc, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=80.0,
                    meas_noise=0.0005, **cc)
                for n in ["const6400", "velmeas_e005_fc%g" % fc,
                          "velsens_e005_fc%g" % fc]:
                    out += [(block, n, tag, s) for s in SEEDS]
        for nm in NOISES:
            for c, cc in BASE_CONDS.items():
                tag = "p06_fc5_n%g_%s" % (nm, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=80.0,
                    meas_noise=nm / 1000.0, **cc)
                for n in ["const6400", "velmeas_e005_fc5",
                          "velsens_e005_fc5"]:
                    out += [(block, n, tag, s) for s in SEEDS]
        for e in E0S:
            for c, cc in BASE_CONDS.items():
                tag = "p06_e%g_fc5_n0.5_%s" % (e, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=80.0,
                    meas_noise=0.0005, **cc)
                for n in ["velmeas_e%g_fc5" % e]:
                    out += [(block, n, tag, s) for s in SEEDS]
        for noise in [0.5, 0.1]:
            for b in BIAS_DC:
                tag = "p06_b%g_n%g_dc" % (b, noise)
                add(block, tag, bias=b, dist="const",
                    goal_pos=POSTURES["p06"], tau_max=80.0,
                    meas_noise=noise / 1000.0)
                for n in ["velmeas_e005_fc5", "velsens_e005_fc5"]:
                    out += [(block, n, tag, s) for s in SEEDS]
    elif block == "delay_tau_p06":
        for d in DELAY_TAU:
            for tau in TAUS_JOINT:
                for c, cc in BASE_CONDS.items():
                    tag = "p06_tm%g_dt%g_%s" % (tau, d, c)
                    add(block, tag, goal_pos=POSTURES["p06"], tau_max=tau,
                        delay=d, **cc)
                    for n in ["const4000", "sched", "sched_capguard"]:
                        out += [(block, n, tag, s) for s in SEEDS]
    elif block == "noise6d":
        for nm in NOISES_B:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm80_n%g_%s" % (nm, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=80.0,
                    meas_noise=nm / 1000.0, **cc)
                for n in ["sched", "velsens_e005_fc5", "const4000",
                          "const6400"]:
                    out += [(block, n, tag, s) for s in SEEDS]
    elif block == "freq6d":
        for f in FREQS_B:
            tag = "p06_tm80_f%g_2hz" % f
            add(block, tag, goal_pos=POSTURES["p06"], tau_max=80.0,
                bias=0.03, dist="sine", sine_hz=f)
            for n in ["sched", "velsens_e005_fc5", "const4000",
                      "const6400"]:
                out += [(block, n, tag, s) for s in SEEDS]
    elif block == "p06floor6d":
        for tau in TAUS_FLOOR:
            for c, cc in BASE_CONDS.items():
                tag = "p06_tm%g_%s" % (tau, c)
                add(block, tag, goal_pos=POSTURES["p06"], tau_max=tau, **cc)
                for n in ["sched", "sched_pj", "const4000", "const4000_pj",
                          "sched_capguard", "sched_soft2"]:
                    out += [(block, n, tag, s) for s in SEEDS]
    else:
        raise ValueError(block)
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
        sine_hz=c.get("sine_hz", 2.0), win=2.0, sched_var=cf["sched_var"],
        goal_pos=goal, kv_scale=kv_scale,
        mismatch=c.get("mismatch", None),
        mismatch_val=c.get("mismatch_val", 1.0))
    kw.update(cf["extra"])
    r = run6d(**kw)
    posture = "p20" if (goal is not None and abs(goal[0] - 0.542) < 1e-9) \
        else "p06"
    return {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": posture, "sched_var": cf["sched_var"],
        "Kp": cf["kp"], "Kv": 60.0, "kv_scale": kv_scale,
        "Kout": cf["spec"]["Kout"], "Kin": cf["spec"]["Kin"],
        "e0_mm": (cf["spec"]["e0"] * 1000.0
                  if cf["sched_var"] == "pos" else ""),
        "e0v": (cf["spec"]["e0"]
                if cf["sched_var"] in ("vel_sensed", "vel_meas") else ""),
        "p": cf["spec"].get("p", 2.0),
        "fc": cf["spec"].get("sched_fc", 0.0),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "noise_rot_mrad": 0.5, "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3.0), "T": T, "win": 2.0,
        "guard_mode": cf["extra"].get("guard_mode", "none"),
        "mismatch": (c.get("mismatch") or ""),
        "mismatch_val": c.get("mismatch_val", 1.0),
        "pose_rms_mm": r["pose_rms_mm"], "pos_rms_mm": r["pos_rms_mm"],
        "xy_rms_mm": r["xy_rms_mm"], "z_rms_mm": r["z_rms_mm"],
        "rot_rms_mrad": r["rot_rms_mrad"], "final_mm": r["final_mm"],
        "sat_frac": r["sat_frac"], "tau_rms": r["tau_rms"],
        "tau_util_max": r["tau_util_max"], "kout_min": r["kout_min"],
        "r_sched_mean": r["r_sched_mean"],
        "g_goal_max": r["g_goal_max"], "g_goal_joint": r["g_goal_joint"],
        "g_start_max": r["g_start_max"],
        "g_start_joint": r["g_start_joint"],
        "u_slow_max": r["u_slow_max"],
        "vel_guard": cf["extra"].get("vel_guard", False),
        "goal_x": float(goal[0]), "goal_y": float(goal[1]),
        "goal_z": float(goal[2]),
    }


def out_path(block):
    return OUT_A if block in ("p06delay80_ext", "p06delaylow_ext",
                              "p06delaylow19early", "p06sat2", "robust_p06",
                              "velmeas_p06", "delay_tau_p06") else OUT_B


def run_block(block):
    tasks = tasks_for(block)
    print("[%s] %d runs" % (block, len(tasks)), flush=True)
    with Pool(processes=24) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    out = out_path(block)
    old = []
    if os.path.exists(out):
        with open(out, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f)
                   if r["experiment"] != block]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    allrows = old + rows
    tmp = out + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in allrows:
            w.writerow(r)
    os.replace(tmp, out)
    print("[%s] wrote %d; total %d -> %s"
          % (block, len(rows), len(allrows), out), flush=True)


def summarize(out, path):
    if not os.path.exists(out):
        print("no CSV", out)
        return
    with open(out, newline="", encoding="utf-8") as f:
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
            lines.append("%-18s %-26s %-34s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], key[2], len(rs),
                            np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0))
    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("wrote", path)


BLOCKS_A = ["p06delay80_ext", "p06delaylow_ext", "p06sat2", "robust_p06",
            "velmeas_p06", "delay_tau_p06", "p06delaylow19early"]
BLOCKS_B = ["noise6d", "freq6d", "p06floor6d"]


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    blocks = []
    if arg == "A":
        blocks = BLOCKS_A
    elif arg == "B":
        blocks = BLOCKS_B
    elif arg == "all":
        blocks = BLOCKS_A + BLOCKS_B
    elif arg in BLOCKS_A + BLOCKS_B:
        blocks = [arg]
    else:
        raise SystemExit("unknown block: " + arg)
    for b in blocks:
        run_block(b)
        if b in BLOCKS_A:
            summarize(OUT_A, os.path.join(
                HERE, "experiments", "data", "field_sched_summary11b.txt"))
        else:
            summarize(OUT_B, os.path.join(
                HERE, "experiments", "data", "field_sched_summary12.txt"))
