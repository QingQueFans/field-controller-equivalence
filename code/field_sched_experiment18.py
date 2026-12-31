#!/usr/bin/env python3
"""Round-18 CPU experiments (2026-12-31, Part B of the CCDC theory round).

Blocks (10 seeds 0-9, T=20 s, true-position 2 s window RMS unless stated):
  bias2d       DC velocity-bias magnitude {0.01,0.02,0.05,0.10} m/s;
               velsens vs const4000, 2D.
  hw2d         horizon/window sensitivity: T {10,20,40} s with win=2 s,
               plus T=40 with win {1,2,4} s; DC/noise/2 Hz.
  nongauss2d   white velocity noise with uniform / Laplace marginal, same
               variance as Gaussian sigma, sigma {0.010..0.022} m/s;
               sigma boundary recomputation (2D).
  colorfine2d  AR(1) velocity noise tau {2,4,6,8,10,12,15,20,30} ms at
               sigma=0.005 m/s; noise condition; 2D.
  colorfine6d  same tau grid in the 6D pose hold (p06).

CPU only; incremental per block; writes
experiments/data/field_sched_runs19.csv.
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs19.csv")
SEEDS = list(range(10))
NPROC = 20
T = 20.0

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "Kout", "Kin", "e0_mm", "e0v", "e0r_mm", "p", "fc",
    "sq_mode", "sq_fallback", "sq_oracle", "run_mode",
    "bias", "dist", "sine_hz", "noise_mm",
    "vel_sigma", "vel_tau_ms", "vel_quant", "vel_dist",
    "tau_max", "delay", "T", "seed", "win",
    "pose_rms_mm", "pos_rms_mm", "xy_rms_mm", "z_rms_mm", "rot_rms_mrad",
    "final_mm", "sat_frac", "tau_util_max", "kout_min", "r_sched_mean",
    "sq_est_mean", "sq_est_late", "sq_w_mean", "sq_w_late",
    "g_goal_max", "g_start_max", "u_slow_max",
]

BIASES = [0.01, 0.02, 0.05, 0.10]
SIGMAS = [0.010, 0.012, 0.014, 0.015, 0.016, 0.018, 0.020, 0.022]
NOISE_DISTS = ["gauss", "uniform", "laplace"]
COLOR_TAUS = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0]
CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched_vel(e0v, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e0v))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


CONFIGS = {
    "const4000": {"spec": const(4000), "kp": 4000, "sched_var": "pos"},
    "velsens": {"spec": sched_vel(0.005), "kp": 6400,
                "sched_var": "vel_sensed"},
}


def tasks_for(block):
    out = []
    if block == "bias2d":
        for b in BIASES:
            tag = "b%g" % b
            for nm in ("const4000", "velsens"):
                for s in SEEDS:
                    out.append(dict(block=block, name=nm, tag=tag, seed=s,
                                    type_="2D", bias=b, dist="const",
                                    sine_hz=2.0, T=T, win=2.0,
                                    vel_sigma=0.0, vel_tau=0.0,
                                    vel_quant=0.0, vel_dist="gauss",
                                    noise_mm=0.5, delay=3.0, tau_max=80.0))
    elif block == "hw2d":
        runs = [(10.0, 2.0), (20.0, 2.0), (40.0, 2.0),
                (40.0, 1.0), (40.0, 4.0)]
        for T_, win_ in runs:
            for c, cc in CONDS.items():
                tag = "T%g_w%g_%s" % (T_, win_, c)
                for nm in ("const4000", "velsens"):
                    for s in SEEDS:
                        out.append(dict(block=block, name=nm, tag=tag,
                                        seed=s, type_="2D",
                                        bias=cc["bias"], dist=cc["dist"],
                                        sine_hz=2.0, T=T_, win=win_,
                                        vel_sigma=0.0, vel_tau=0.0,
                                        vel_quant=0.0, vel_dist="gauss",
                                        noise_mm=0.5, delay=3.0,
                                        tau_max=80.0))
    elif block == "nongauss2d":
        for dist in NOISE_DISTS:
            for sg in SIGMAS:
                tag = "sg%g_%s" % (sg, dist)
                for nm in ("const4000", "velsens"):
                    for s in SEEDS:
                        out.append(dict(block=block, name=nm, tag=tag,
                                        seed=s, type_="2D", bias=0.0,
                                        dist="const", sine_hz=2.0, T=T,
                                        win=2.0, vel_sigma=sg, vel_tau=0.0,
                                        vel_quant=0.0, vel_dist=dist,
                                        noise_mm=0.5, delay=3.0,
                                        tau_max=80.0))
    elif block in ("colorfine2d", "colorfine6d"):
        type_ = "2D" if block.endswith("2d") else "6D"
        for tau in COLOR_TAUS:
            tag = "t%g_noise" % tau
            for nm in ("const4000", "velsens"):
                for s in SEEDS:
                    out.append(dict(block=block, name=nm, tag=tag, seed=s,
                                    type_=type_, bias=0.0, dist="const",
                                    sine_hz=2.0, T=T, win=2.0,
                                    vel_sigma=0.005, vel_tau=tau,
                                    vel_quant=0.0, vel_dist="gauss",
                                    noise_mm=0.5, delay=3.0,
                                    tau_max=80.0))
    else:
        raise ValueError(block)
    return out


def one(task):
    block = task["block"]
    nm = task["name"]
    cfg = CONFIGS[nm]
    sp = cfg["spec"]
    if cfg["sched_var"] == "vel_sensed":
        e0v = sp["e0"]
        e0_mm = ""
    else:
        e0v = ""
        e0_mm = sp["e0"] * 1000.0
    row = {
        "experiment": block, "name": nm, "tag": task["tag"],
        "seed": task["seed"], "posture": "p06", "type": task["type_"],
        "sched_var": cfg["sched_var"], "Kp": cfg["kp"], "Kv": 60.0,
        "Kout": sp["Kout"], "Kin": sp["Kin"], "e0_mm": e0_mm,
        "e0v": e0v, "e0r_mm": "", "p": sp.get("p", 2.0),
        "fc": sp.get("sched_fc", 0.0), "sq_mode": "", "sq_fallback": "",
        "sq_oracle": "", "run_mode": "S", "bias": task["bias"],
        "dist": task["dist"], "sine_hz": task["sine_hz"],
        "noise_mm": task["noise_mm"], "vel_sigma": task["vel_sigma"],
        "vel_tau_ms": task["vel_tau"],
        "vel_quant": task["vel_quant"], "vel_dist": task["vel_dist"],
        "tau_max": task["tau_max"], "delay": task["delay"],
        "T": task["T"], "win": task["win"],
    }
    if task["type_"] == "6D":
        r = run6d(mode="S", Kp=cfg["kp"], spec=sp, T=task["T"],
                  meas_noise=task["noise_mm"] / 1000.0, seed=task["seed"],
                  delay=task["delay"], tau_max=task["tau_max"],
                  bias=task["bias"], dist=task["dist"],
                  sine_hz=task["sine_hz"], win=task["win"],
                  sched_var=cfg["sched_var"], vel_noise=task["vel_sigma"],
                  vel_noise_tau=task["vel_tau"] / 1000.0,
                  vel_quant=task["vel_quant"], goal_pos=(0.410, 0.0, 0.06))
        row.update({
            "pose_rms_mm": r["pose_rms_mm"], "pos_rms_mm": r["pos_rms_mm"],
            "xy_rms_mm": r["xy_rms_mm"], "z_rms_mm": r["z_rms_mm"],
            "rot_rms_mrad": r["rot_rms_mrad"], "final_mm": r["final_mm"],
            "sat_frac": r["sat_frac"], "tau_util_max": r["tau_util_max"],
            "kout_min": r["kout_min"], "r_sched_mean": r["r_sched_mean"],
            "g_goal_max": r["g_goal_max"], "g_start_max": r["g_start_max"],
            "u_slow_max": r["u_slow_max"],
        })
    else:
        r = A7.run4("S", Kp=cfg["kp"], spec=sp, T=task["T"],
                    meas_noise=task["noise_mm"] / 1000.0, delay=task["delay"],
                    seed=task["seed"], bias=task["bias"], dist=task["dist"],
                    sine_hz=task["sine_hz"], win=task["win"],
                    tau_max=task["tau_max"], vel_noise=task["vel_sigma"],
                    vel_noise_tau=task["vel_tau"] / 1000.0,
                    vel_quant=task["vel_quant"], sched_var=cfg["sched_var"],
                    vel_noise_dist=task["vel_dist"])
        row.update({
            "pose_rms_mm": r["rms_mm"], "pos_rms_mm": r["rms_mm"],
            "xy_rms_mm": "", "z_rms_mm": "", "rot_rms_mrad": "",
            "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
            "tau_util_max": r["tau_util_max"],
            "kout_min": r["kout_min"], "r_sched_mean": r["r_sched_mean"],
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
            old = [r for r in csv.DictReader(f) if r["experiment"] != block]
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


BLOCKS = ["bias2d", "hw2d", "nongauss2d", "colorfine2d", "colorfine6d"]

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
