#!/usr/bin/env python3
"""Round-15 CPU experiments (2026-12-31): velocity-noise boundary, 2D vel_meas,
hybrid scheduling, model/acceleration scheduling variables.

Blocks (10 seeds/cell, T=20 s, true-position 2 s window RMS):
  vm2d   2D vel_sensed vs vel_meas, fc 2/5/10/20, position noise
         0/0.1/0.5 mm, DC/noise/2 Hz; anchors const4000/6400/radius sched.
  mism2d 2D Kv / damp mismatch (0.7, 1.3) at n=0.5 mm, same conditions,
         vel_sensed and vel_meas at fc 2/5.
  vn2d   2D direct velocity-measurement noise sigma 0/0.001/0.002/0.005/
         0.01/0.02 m/s (added to the sensed velocity: feedback + schedule).
         const4000/6400/sched/vel_sensed/vel_model/acc.
  vn6d   6D direct velocity-measurement noise, same sigma grid (p06).
  hyb2d  radius+velocity hybrid r=sqrt((rp/e0r)^2 + (v/e0v)^2) with the
         velocity weight swept as e0v=0.005/sqrt(w), w=0.1..4; under the
         same velocity-noise grid (2D).  `combo_meas` uses the noisy sensed
         velocity.
  acc2d  low-passed acceleration (from the noisy sensed velocity) threshold
         sweep under velocity noise (2D).

CPU only, incremental: rewrites only its own block rows, appends summary.
Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment15.py all
"""
import csv
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arm_sched7 as A7  # noqa: E402
from arm_sched import gauss_spec  # noqa: E402
from arm6d_sched import run6d  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs15.csv")
SEEDS = range(10)
T = 20.0
NPROC = 20

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "kv_scale", "Kout", "Kin", "e0_mm", "e0v", "p", "fc",
    "bias", "dist", "sine_hz", "noise_mm", "vel_sigma", "weight",
    "tau_max", "delay", "T", "seed", "win", "mismatch", "mismatch_val",
    "pose_rms_mm", "pos_rms_mm", "xy_rms_mm", "z_rms_mm", "rot_rms_mrad",
    "final_mm", "sat_frac", "tau_util_max", "kout_min", "r_sched_mean",
    "g_goal_max", "g_start_max", "u_slow_max",
]

POSTURES = {"p20": [0.542, 0.0, 0.20], "p06": [0.410, 0.0, 0.06]}
BASE_CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}
CONDS = ["dc", "noise", "2hz"]

NOISES_2D = [0.0, 0.1, 0.5]
FCS = [2.0, 5.0, 10.0, 20.0]
SIGMAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02]
KV_F = [0.7, 1.3]
DAMP_F = [0.7, 1.3]
HYB_W = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
HYB_SIG = [0.0, 0.005, 0.01, 0.02]
ACC_E0 = [0.01, 0.05, 0.157, 0.5]
ACC_SIG = [0.0, 0.005, 0.01, 0.02]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(e=0.0003, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


def sched_sv(var, e=0.005, fc=5.0):
    sp = sched(e, fc)
    return {"spec": sp, "kp": 6400, "sched_var": var}


CONFIGS = {
    "const4000": {"spec": const(4000), "kp": 4000, "sched_var": "pos"},
    "const6400": {"spec": const(6400), "kp": 6400, "sched_var": "pos"},
    "sched": {"spec": sched(0.0003), "kp": 6400, "sched_var": "pos"},
}
for _fc in FCS:
    CONFIGS["velsens_fc%g" % _fc] = sched_sv("vel_sensed", 0.005, _fc)
    CONFIGS["velmeas_fc%g" % _fc] = sched_sv("vel_meas", 0.005, _fc)
CONFIGS["velsens_e0.005"] = sched_sv("vel_sensed", 0.005, 5.0)
CONFIGS["velmeas_e0.005"] = sched_sv("vel_meas", 0.005, 5.0)
CONFIGS["vel_model"] = sched_sv("vel_model", 0.005, 5.0)
for _e in ACC_E0:
    CONFIGS["acc_e%g" % _e] = sched_sv("acc_meas", _e, 5.0)
for _w in HYB_W:
    sp = dict(gauss_spec(6400, 400, 1.0))
    sp["p"] = 2.0
    sp["sched_fc"] = 5.0
    sp["sched_filter"] = "lpf1"
    sp["e0r"] = 0.0003
    sp["e0v"] = 0.005 / math.sqrt(_w)
    CONFIGS["hyb_w%g" % _w] = {"spec": sp, "kp": 6400,
                               "sched_var": "combo_meas", "weight": _w}

CONDITIONS = {}


def add(block, tag, **kw):
    CONDITIONS.setdefault(block, {})[tag] = kw


def tasks_for(block):
    out = []
    if block == "vm2d":
        for nm in NOISES_2D:
            for c, cc in BASE_CONDS.items():
                tag = "n%g_%s" % (nm, c)
                add(block, tag, meas_noise=nm / 1000.0, **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "const6400", "sched"]
                        + ["velsens_fc%g" % fc for fc in FCS]
                        + ["velmeas_fc%g" % fc for fc in FCS]
                        for s in SEEDS]
    elif block == "mism2d":
        for kf in KV_F:
            for c, cc in BASE_CONDS.items():
                tag = "kv%g_n0.5_%s" % (kf, c)
                add(block, tag, meas_noise=0.0005, kv_factor=kf, **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "sched", "velsens_fc2",
                                  "velsens_fc5", "velmeas_fc2",
                                  "velmeas_fc5"]
                        for s in SEEDS]
        for df in DAMP_F:
            for c, cc in BASE_CONDS.items():
                tag = "damp%g_n0.5_%s" % (df, c)
                add(block, tag, meas_noise=0.0005, damp_factor=df, **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "sched", "velsens_fc2",
                                  "velsens_fc5", "velmeas_fc2",
                                  "velmeas_fc5"]
                        for s in SEEDS]
    elif block == "vn2d":
        for sg in SIGMAS:
            for c, cc in BASE_CONDS.items():
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "const6400", "sched",
                                  "velsens_fc5", "vel_model",
                                  "acc_e0.157"]
                        for s in SEEDS]
    elif block == "vn6d":
        for sg in SIGMAS:
            for c, cc in BASE_CONDS.items():
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg,
                    **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "const6400", "sched",
                                  "velsens_e0.005", "vel_model"]
                        for s in SEEDS]
    elif block == "hyb2d":
        for w in HYB_W:
            for sg in HYB_SIG:
                for c, cc in BASE_CONDS.items():
                    tag = "w%g_s%g_%s" % (w, sg, c)
                    add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                    out += [(block, n, tag, s)
                            for n in ["const4000", "velsens_fc5",
                                      "hyb_w%g" % w]
                            for s in SEEDS]
    elif block == "acc2d":
        for e in ACC_E0:
            for sg in ACC_SIG:
                for c, cc in BASE_CONDS.items():
                    tag = "e%g_s%g_%s" % (e, sg, c)
                    add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                    out += [(block, n, tag, s)
                            for n in ["velsens_fc5", "acc_e%g" % e]
                            for s in SEEDS]
    elif block == "fine2d":
        for sg in [0.015]:
            for c, cc in BASE_CONDS.items():
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "const6400", "sched",
                                  "velsens_fc5", "vel_model"]
                        for s in SEEDS]
    elif block == "fine6d":
        for sg in [0.015]:
            for c, cc in BASE_CONDS.items():
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                out += [(block, n, tag, s)
                        for n in ["const4000", "const6400", "sched",
                                  "velsens_e0.005", "vel_model"]
                        for s in SEEDS]
    else:
        raise ValueError(block)
    return out


_ORIG_LOAD = A7.load


def _load_mismatch(val):
    def loader(e_mm=0.0, pillars=()):
        m, d = _ORIG_LOAD(e_mm, pillars)
        m.dof_damping[:] *= val
        m.dof_frictionloss[:] *= val
        return m, d
    return loader


def _common(block, name, tag, seed, cfg, c, type_):
    kvf = float(c.get("kv_factor", 1.0))
    dpf = float(c.get("damp_factor", 1.0))
    sv = cfg["sched_var"]
    return {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": c.get("posture", "p06"), "type": type_, "sched_var": sv,
        "Kp": cfg["kp"], "Kv": (60.0 * kvf if type_ == "2D" else 60.0),
        "kv_scale": (1.0 if type_ == "2D" else kvf),
        "Kout": cfg["spec"]["Kout"], "Kin": cfg["spec"]["Kin"],
        "e0_mm": (cfg["spec"]["e0"] * 1000.0 if sv == "pos" else ""),
        "e0v": (cfg["spec"]["e0"]
                if sv in ("vel_sensed", "vel_meas", "vel_model",
                          "combo_meas", "acc_meas") else ""),
        "p": cfg["spec"].get("p", 2.0),
        "fc": cfg["spec"].get("sched_fc", 0.0),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "vel_sigma": c.get("vel_noise", 0.0),
        "weight": cfg.get("weight", ""),
        "tau_max": c.get("tau_max", 80.0), "delay": c.get("delay", 3.0),
        "T": T, "win": 2.0,
        "mismatch": ("damp" if dpf != 1.0 else ""),
        "mismatch_val": dpf,
    }


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    cfg = CONFIGS[name]
    if block in ("vn6d", "fine6d"):
        kw = dict(
            mode="S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
            meas_noise=c.get("meas_noise", 0.0005),
            seed=seed, delay=c.get("delay", 3.0),
            tau_max=c.get("tau_max", 80.0), bias=c.get("bias", 0.0),
            dist=c.get("dist", "const"), sine_hz=c.get("sine_hz", 2.0),
            win=2.0, sched_var=cfg["sched_var"],
            vel_noise=c.get("vel_noise", 0.0),
            goal_pos=POSTURES[c.get("posture", "p06")],
        )
        r = run6d(**kw)
        row = _common(block, name, tag, seed, cfg, c, "6D")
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
    # 2D
    extra = {}
    dpf = float(c.get("damp_factor", 1.0))
    if float(c.get("kv_factor", 1.0)) != 1.0:
        extra["Kv"] = 60.0 * float(c["kv_factor"])
    if dpf != 1.0:
        A7.load = _load_mismatch(dpf)
    try:
        r = A7.run4("S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
                    meas_noise=c.get("meas_noise", 0.0005),
                    delay=c.get("delay", 3.0), seed=seed,
                    bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
                    sine_hz=c.get("sine_hz", 2.0), win=2.0,
                    tau_max=c.get("tau_max", 80.0),
                    vel_noise=c.get("vel_noise", 0.0),
                    sched_var=cfg["sched_var"], **extra)
    finally:
        if dpf != 1.0:
            A7.load = _ORIG_LOAD
    row = _common(block, name, tag, seed, cfg, c, "2D")
    row.update({
        "pose_rms_mm": r["rms_mm"], "pos_rms_mm": r["rms_mm"],
        "xy_rms_mm": "", "z_rms_mm": "", "rot_rms_mrad": "",
        "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
        "tau_util_max": r["tau_util_max"], "kout_min": r["kout_min"],
        "r_sched_mean": r["r_sched_mean"],
        "g_goal_max": "", "g_start_max": "", "u_slow_max": "",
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


BLOCKS = ["vm2d", "mism2d", "vn2d", "vn6d", "hyb2d", "acc2d",
          "fine2d", "fine6d"]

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
            HERE, "experiments", "data", "field_sched_summary15.txt"))
