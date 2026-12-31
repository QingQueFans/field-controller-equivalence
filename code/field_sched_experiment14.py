#!/usr/bin/env python3
"""Round-14 CPU experiments (2026-12-30): 6D noisy-position velocity schedule.

Resolves two open issues from FIELD_SCHED_ITERATION.md section 21:

  vm6d   : 6D vel_meas re-check.  fc 2/5/10/20 Hz x measurement noise
           0/0.01/0.02/0.05/0.1/0.5/1.0 mm x DC/noise/2Hz, with const4000,
           const6400, radius sched, vel_sensed and vel_meas.  (The round-13
           bias sub-block had a condition-construction bug: the `noise`
           condition inherited bias=b, so its DC and noise rows were
           bit-identical; this block uses clean DC/noise/2Hz conditions.)
  obs6d  : can a velocity observer (steady-state Kalman or alpha-beta)
           built from the noisy measured position restore the vel_sensed
           advantage?  Observer bandwidth / alpha swept against noise.
  n0_6d  : the n=0 measurement-noise comparison (vel_sensed 0.013 vs
           const4000 0.008 mm).  Rotation measurement noise 0 vs 0.5 mrad:
           it is the residual attitude-noise-driven jitter, not a white
           position-noise test.
  bias6d : static velocity-bias sweep (dist=const, bias=b), pure noise
           reference (bias=0) and 2 Hz amplitude sweep (dist=sine, bias=b).
  thr6d  : threshold e0v sweep for vel_meas and the Kalman observer, at
           n=0.1/0.5 mm, to test whether retuning the threshold rescues
           the noisy-position schedule.

CPU only, incremental: rewrites only its own block rows, appends summaries.
Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment14.py all
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from arm_sched import gauss_spec  # noqa: E402
from arm6d_sched import run6d  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs14.csv")
SEEDS = range(10)
T = 20.0
NPROC = 18

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "kv_scale", "Kout", "Kin", "e0_mm", "e0v", "p", "fc",
    "bias", "dist", "sine_hz", "noise_mm", "noise_rot_mrad", "tau_max",
    "delay", "T", "seed", "win", "mismatch", "mismatch_val",
    "obs_type", "obs_param",
    "pose_rms_mm", "pos_rms_mm", "xy_rms_mm", "z_rms_mm", "rot_rms_mrad",
    "final_mm", "sat_frac", "tau_util_max", "kout_min", "r_sched_mean",
    "g_goal_max", "g_start_max", "u_slow_max",
]

POSTURES = {"p20": [0.542, 0.0, 0.20], "p06": [0.410, 0.0, 0.06]}

# Clean base conditions.  The `noise` condition is pure white measurement
# noise with zero velocity bias (round 13's mm6d_velmeas bias sub-block
# accidentally set bias=b here).
BASE = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}

NOISES_V = [0.0, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0]
FCS_V = [2.0, 5.0, 10.0, 20.0]
OBS_NOISES = [0.1, 0.5, 1.0]
OBS_FCS = [0.2, 0.5, 1.0, 2.0, 5.0]
AB_ALPHAS = [0.01, 0.02, 0.05, 0.1, 0.2]
N0_NOISES = [0.0, 0.05, 0.1]
N0_ROTS = [0.0, 0.5]
BIASES = [0.02, 0.05, 0.1, 0.2]
BIAS_NOISES = [0.1, 0.5]
THR_NOISES = [0.1, 0.5]
THR_FCS = [2.0, 5.0]
THR_E0S = [0.02, 0.05, 0.1]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(e=0.0003, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


CONFIGS = {
    "const4000": {"spec": const(4000), "kp": 4000, "sched_var": "pos"},
    "const6400": {"spec": const(6400), "kp": 6400, "sched_var": "pos"},
    "sched": {"spec": sched(0.0003), "kp": 6400, "sched_var": "pos"},
    "velsens_e0.005": {"spec": sched(0.005, 5.0), "kp": 6400,
                       "sched_var": "vel_sensed"},
    "velmeas_e0.005": {"spec": sched(0.005, 5.0), "kp": 6400,
                       "sched_var": "vel_meas"},
}
for _fc in FCS_V:
    CONFIGS["velsens_fc%g" % _fc] = {
        "spec": sched(0.005, _fc), "kp": 6400, "sched_var": "vel_sensed"}
    CONFIGS["velmeas_fc%g" % _fc] = {
        "spec": sched(0.005, _fc), "kp": 6400, "sched_var": "vel_meas"}
for _fc in OBS_FCS:
    CONFIGS["obs_k_fc%g" % _fc] = {
        "spec": sched(0.005, 0.0), "kp": 6400, "sched_var": "vel_obs",
        "obs_type": "kalman", "obs_fc": _fc}
for _a in AB_ALPHAS:
    CONFIGS["obs_ab_a%g" % _a] = {
        "spec": sched(0.005, 0.0), "kp": 6400, "sched_var": "vel_obs",
        "obs_type": "ab", "obs_alpha": _a}
for _fc in THR_FCS:
    for _e in THR_E0S:
        CONFIGS["velmeas_e%g_fc%g" % (_e, _fc)] = {
            "spec": sched(_e, _fc), "kp": 6400, "sched_var": "vel_meas"}
        CONFIGS["obs_k_e%g_fc%g" % (_e, _fc)] = {
            "spec": sched(_e, 0.0), "kp": 6400, "sched_var": "vel_obs",
            "obs_type": "kalman", "obs_fc": _fc}

CONDITIONS = {}


def add(block, tag, **kw):
    CONDITIONS.setdefault(block, {})[tag] = kw


def _jobs(block, tag, names):
    return [(block, n, tag, s) for n in names for s in SEEDS]


def tasks_for(block):
    out = []
    if block == "vm6d":
        for nm in NOISES_V:
            for c, cc in BASE.items():
                tag = "n%g_%s" % (nm, c)
                add(block, tag, meas_noise=nm / 1000.0, **cc)
                out += _jobs(block, tag,
                             ["const4000", "const6400", "sched"])
                for fc in FCS_V:
                    t2 = "fc%g_n%g_%s" % (fc, nm, c)
                    add(block, t2, meas_noise=nm / 1000.0, **cc)
                    out += _jobs(block, t2,
                                 ["velsens_fc%g" % fc,
                                  "velmeas_fc%g" % fc])
    elif block == "obs6d":
        for nm in OBS_NOISES:
            for c, cc in BASE.items():
                tag = "n%g_%s" % (nm, c)
                add(block, tag, meas_noise=nm / 1000.0, **cc)
                out += _jobs(block, tag,
                             ["const4000", "const6400", "velsens_e0.005"])
                for fc in OBS_FCS:
                    t2 = "kfc%g_n%g_%s" % (fc, nm, c)
                    add(block, t2, meas_noise=nm / 1000.0, **cc)
                    out += _jobs(block, t2, ["obs_k_fc%g" % fc])
                for a in AB_ALPHAS:
                    t2 = "aba%g_n%g_%s" % (a, nm, c)
                    add(block, t2, meas_noise=nm / 1000.0, **cc)
                    out += _jobs(block, t2, ["obs_ab_a%g" % a])
    elif block == "n0_6d":
        for nm in N0_NOISES:
            for rot in N0_ROTS:
                for c, cc in BASE.items():
                    tag = "n%g_r%g_%s" % (nm, rot, c)
                    add(block, tag, meas_noise=nm / 1000.0,
                        meas_noise_rot=rot / 1000.0, **cc)
                    out += _jobs(block, tag,
                                 ["const4000", "sched", "velsens_e0.005",
                                  "velmeas_e0.005"])
    elif block == "bias6d":
        for b in BIASES:
            for nm in BIAS_NOISES:
                for kind, kw in {
                    "static": {"bias": b, "dist": "const"},
                    "noise0": {"bias": 0.0, "dist": "const"},
                    "sine": {"bias": b, "dist": "sine"},
                }.items():
                    tag = "b%g_n%g_%s" % (b, nm, kind)
                    add(block, tag, meas_noise=nm / 1000.0, **kw)
                    out += _jobs(block, tag,
                                 ["const4000", "velsens_e0.005",
                                  "velmeas_e0.005"])
    elif block == "thr6d":
        for nm in THR_NOISES:
            for c, cc in BASE.items():
                tag = "n%g_%s" % (nm, c)
                add(block, tag, meas_noise=nm / 1000.0, **cc)
                out += _jobs(block, tag, ["const4000", "velsens_e0.005"])
                for fc in THR_FCS:
                    for e in THR_E0S:
                        t2 = "e%g_fc%g_n%g_%s" % (e, fc, nm, c)
                        add(block, t2, meas_noise=nm / 1000.0, **cc)
                        out += _jobs(block, t2,
                                     ["velmeas_e%g_fc%g" % (e, fc)])
    else:
        raise ValueError(block)
    return out


def _common(block, name, tag, seed, cfg, c):
    return {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": c.get("posture", "p06"), "type": "6D",
        "sched_var": cfg["sched_var"],
        "Kp": cfg["kp"], "Kv": 60.0, "kv_scale": 1.0,
        "Kout": cfg["spec"]["Kout"], "Kin": cfg["spec"]["Kin"],
        "e0_mm": (cfg["spec"]["e0"] * 1000.0
                  if cfg["sched_var"] == "pos" else ""),
        "e0v": (cfg["spec"]["e0"]
                if cfg["sched_var"] in ("vel_sensed", "vel_meas",
                                        "vel_obs") else ""),
        "p": cfg["spec"].get("p", 2.0),
        "fc": cfg["spec"].get("sched_fc", 0.0),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "noise_rot_mrad": c.get("meas_noise_rot", 0.0005) * 1000.0,
        "tau_max": c.get("tau_max", 80.0), "delay": c.get("delay", 3.0),
        "T": T, "win": 2.0, "mismatch": "", "mismatch_val": 1.0,
        "obs_type": cfg.get("obs_type", ""),
        "obs_param": (cfg.get("obs_fc", cfg.get("obs_alpha", ""))
                      if cfg["sched_var"] == "vel_obs" else ""),
    }


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    cfg = CONFIGS[name]
    kw = dict(
        mode="S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
        meas_noise=c.get("meas_noise", 0.0005),
        meas_noise_rot=c.get("meas_noise_rot", 0.0005),
        seed=seed, delay=c.get("delay", 3.0),
        tau_max=c.get("tau_max", 80.0), bias=c.get("bias", 0.0),
        dist=c.get("dist", "const"), sine_hz=c.get("sine_hz", 2.0),
        win=2.0, sched_var=cfg["sched_var"],
        goal_pos=POSTURES[c.get("posture", "p06")],
    )
    if cfg["sched_var"] == "vel_obs":
        kw["obs_type"] = cfg["obs_type"]
        kw["obs_fc"] = float(cfg.get("obs_fc", 2.0))
        kw["obs_alpha"] = float(cfg.get("obs_alpha", 0.1))
    r = run6d(**kw)
    row = _common(block, name, tag, seed, cfg, c)
    row.update({
        "pose_rms_mm": r["pose_rms_mm"],
        "pos_rms_mm": r["pos_rms_mm"],
        "xy_rms_mm": r["xy_rms_mm"], "z_rms_mm": r["z_rms_mm"],
        "rot_rms_mrad": r["rot_rms_mrad"],
        "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
        "tau_util_max": r["tau_util_max"],
        "kout_min": r["kout_min"], "r_sched_mean": r["r_sched_mean"],
        "g_goal_max": r["g_goal_max"], "g_start_max": r["g_start_max"],
        "u_slow_max": r["u_slow_max"],
    })
    return row


def run_block(block):
    tasks = tasks_for(block)
    print("[%s] %d runs" % (block, len(tasks)), flush=True)
    with Pool(processes=NPROC) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    old = []
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f)
                   if r["experiment"] != block]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in old:
            w.writerow(r)
        for r in rows:
            w.writerow(r)
    os.replace(tmp, OUT)
    print("[%s] wrote %d; total %d -> %s"
          % (block, len(rows), len(old) + len(rows), OUT), flush=True)


def summarize(block, path):
    if not os.path.exists(OUT):
        return
    with open(OUT, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] == block]
    groups = {}
    for r in rows:
        groups.setdefault((r["name"], r["tag"]), []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        v = [float(x["pose_rms_mm"]) for x in rs
             if x.get("pose_rms_mm", "") not in ("", None)]
        v = [z for z in v if np.isfinite(z)]
        if v:
            lines.append("%-22s %-30s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], len(rs), np.mean(v),
                            np.std(v, ddof=1) if len(v) > 1 else 0))
    with open(path, "a", encoding="utf-8") as f:
        f.write("===== %s =====\n" % block)
        f.write("\n".join(lines) + "\n")
    print("appended", path, flush=True)


BLOCKS = ["vm6d", "obs6d", "n0_6d", "bias6d", "thr6d"]

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "all":
        blocks = BLOCKS
    elif arg in BLOCKS:
        blocks = [arg]
    else:
        blocks = [b for b in BLOCKS if b.startswith(arg)]
    if not blocks:
        raise SystemExit("unknown block/mask: " + arg)
    for b in blocks:
        run_block(b)
        summarize(b, os.path.join(
            HERE, "experiments", "data", "field_sched_summary14.txt"))
