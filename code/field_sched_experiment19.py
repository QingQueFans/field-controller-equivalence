#!/usr/bin/env python3
"""Round-19 CPU experiments (2026-12-31).

Blocks (10 seeds 0-9, T=20 s, true-position 2 s window RMS):
  fixed2d/fixed6d  dense fixed-gain map (const K in 100..6400) on
                   DC/noise/2 Hz/mixed, plus velsens and radius schedules;
                   used for the best-fixed-gain and Jensen comparisons.
  bstar2d/bstar6d  bias sweep b=1,2,4,8 mm/s for fixed Kp=200/400/800/1600
                   and velsens; endpoints b=0/20 mm/s come from fixed*.
  fc6d             6D scheduling-filter cutoff scan: fc=1,2,3,5 Hz at
                   sigma=0,0.005,0.010,0.015,0.020 m/s.
  fc2dfine         2D fine sigma=0.0025/0.0075 velsens fc=1..3 (rule check).
  inertia2d        2D plant mass+inertia scaled x1/x2/x4 (tau_max=300) with
                   AR(1) velocity noise tau=2..12 ms, sigma=0.005.

CPU only; incremental per block; writes
experiments/data/field_sched_runs20.csv.  Diagnostic columns k_eff_mean /
k_eff_win_mean are added to arm_sched7.run4 and arm6d_sched.run6d; they do
not change the dynamics (checked against runs17 values).
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arm_sched7 as A7  # noqa: E402
from arm_sched import gauss_spec  # noqa: E402
from arm6d_sched import run6d  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs20.csv")
SEEDS = list(range(10))
NPROC = 20
T = 20.0
_ORIG_LOAD7 = A7.load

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
    "k_eff_mean", "k_eff_win_mean", "mass_scale",
]

CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
    "mixed": {"bias": 0.02, "dist": "sinebias"},
}
KGRID = [100.0, 200.0, 400.0, 800.0, 1600.0, 2500.0, 4000.0, 6400.0]
BSTAR_B = [0.001, 0.002, 0.004, 0.008]
BSTAR_KP = [200.0, 400.0, 800.0, 1600.0]
FC6_SIG = [0.0, 0.005, 0.010, 0.015, 0.020]
FC6_FC = [1.0, 2.0, 3.0, 5.0]
FC2_SIG = [0.0025, 0.0075]
FC2_FC = [1.0, 1.5, 2.0, 2.5, 3.0]
INERT_TAU = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
INERT_SCALE = [1.0, 2.0, 4.0, 6.0, 8.0]
DSTAR = 0.005


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched_vel(e0v, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e0v))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


def sched_rad(fc=5.0):
    sp = dict(gauss_spec(6400, 400, 0.0003))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


def base_task(block, name, tag, seed, type_, **kw):
    d = dict(block=block, name=name, tag=tag, seed=seed, type_=type_,
             bias=0.0, dist="const", sine_hz=2.0, T=T, win=2.0,
             vel_sigma=0.0, vel_tau=0.0, vel_quant=0.0,
             vel_dist="gauss", noise_mm=0.5, delay=3.0, tau_max=80.0,
             mass_scale=1.0)
    d.update(kw)
    return d


def tasks_for(block):
    out = []
    if block in ("fixed2d", "fixed6d"):
        ty = "2D" if block == "fixed2d" else "6D"
        for cname, cc in CONDS.items():
            for kp in KGRID:
                nm = "const%g" % kp
                for s in SEEDS:
                    out.append(base_task(block, nm, cname, s, ty, **cc))
            for nm in ("velsens", "sched"):
                for s in SEEDS:
                    out.append(base_task(block, nm, cname, s, ty, **cc))
    elif block in ("bstar2d", "bstar6d"):
        ty = "2D" if block == "bstar2d" else "6D"
        for b in BSTAR_B:
            tag = "b%g" % b
            for kp in BSTAR_KP:
                for s in SEEDS:
                    out.append(base_task(block, "const%g" % kp, tag, s, ty,
                                         bias=b, dist="const"))
            for s in SEEDS:
                out.append(base_task(block, "velsens", tag, s, ty,
                                     bias=b, dist="const"))
    elif block == "fc6d":
        for sg in FC6_SIG:
            tag = "s%g" % sg
            for fc in FC6_FC:
                for s in SEEDS:
                    out.append(base_task(block, "velsens_fc%g" % fc, tag, s,
                                         "6D", vel_sigma=sg))
            for s in SEEDS:
                out.append(base_task(block, "const4000", tag, s, "6D",
                                     vel_sigma=sg))
    elif block == "fc2dfine":
        for sg in FC2_SIG:
            tag = "s%g" % sg
            for fc in FC2_FC:
                for s in SEEDS:
                    out.append(base_task(block, "velsens_fc%g" % fc, tag, s,
                                         "2D", vel_sigma=sg))
            for s in SEEDS:
                out.append(base_task(block, "const4000", tag, s, "2D",
                                     vel_sigma=sg))
    elif block == "inertia2d":
        for tau in INERT_TAU:
            tag = "t%g" % tau
            for sc in INERT_SCALE:
                for nm in ("const4000", "velsens"):
                    for s in SEEDS:
                        out.append(base_task(block, nm, tag, s, "2D",
                                             vel_sigma=DSTAR,
                                             vel_tau=tau,
                                             tau_max=500.0,
                                             mass_scale=sc))
    else:
        raise ValueError(block)
    return out


def _set_mass_scale(scale):
    """Patch arm_sched7.load to scale link mass/inertia (diagnostic only)."""
    base = _ORIG_LOAD7
    if scale == 1.0:
        A7.load = base
        return
    def sl(e_mm=0.0, pillars=()):
        m, d = base(e_mm, pillars)
        m.body_mass[1:] *= scale
        m.body_inertia[1:] *= scale
        m.dof_armature[:] *= scale
        return m, d
    A7.load = sl


def config_for(name, task):
    if name.startswith("const"):
        kp = float(name[5:])
        return {"spec": const(kp), "kp": kp, "sched_var": "pos"}
    if name == "velsens":
        fc = 5.0
        if name.startswith("velsens_fc"):
            fc = float(name.split("fc")[-1])
        return {"spec": sched_vel(0.005, fc), "kp": 6400,
                "sched_var": "vel_sensed"}
    if name == "sched":
        return {"spec": sched_rad(5.0), "kp": 6400, "sched_var": "pos"}
    if name.startswith("velsens_fc"):
        fc = float(name.split("fc")[-1])
        return {"spec": sched_vel(0.005, fc), "kp": 6400,
                "sched_var": "vel_sensed"}
    raise ValueError(name)


def one(task):
    block = task["block"]
    nm = task["name"]
    if block == "inertia2d":
        _set_mass_scale(task["mass_scale"])
    cfg = config_for(nm, task)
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
        "vel_tau_ms": task["vel_tau"], "vel_quant": task["vel_quant"],
        "vel_dist": task["vel_dist"], "tau_max": task["tau_max"],
        "delay": task["delay"], "T": task["T"], "win": task["win"],
        "mass_scale": task["mass_scale"],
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
            "k_eff_mean": r["k_eff_mean"],
            "k_eff_win_mean": r["k_eff_win_mean"],
        })
    else:
        r = A7.run4("S", Kp=cfg["kp"], spec=sp, T=task["T"],
                    meas_noise=task["noise_mm"] / 1000.0,
                    delay=task["delay"], seed=task["seed"],
                    bias=task["bias"], dist=task["dist"],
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
            "k_eff_mean": r["k_eff_mean"],
            "k_eff_win_mean": r["k_eff_win_mean"],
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


BLOCKS = ["fc6d", "fc2dfine", "bstar2d", "bstar6d",
          "fixed2d", "fixed6d", "inertia2d"]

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
