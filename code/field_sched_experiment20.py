#!/usr/bin/env python3
"""Round-20 CPU experiments (2026-12-31).

Blocks (10 seeds 0-9, T=20 s, true-position 2 s window RMS):
  q1fixed2d   low fixed gains Kp=25/50 on DC/noise/2 Hz/mixed, to finish the
              dense fixed-gain lower end (round 19 started at 100).
  q1kin2d     single-feature velocity schedule with Kin=25/50/100/200 and with
              the gain-selection exponent p=4/8, four conditions.  Tests
              whether lowering the low branch closes the Kp=100 gap.
  q1adapt2d   two-feature schedule: feature 1 = low-pass velocity magnitude
              (low/high branch), feature 2 = high-pass (>30 Hz) velocity
              energy -> Kin_eff = clip(Kv*sigma_v/sigma_p, floor, cap).
              Clean four conditions, noise at sigma_v=0.005..0.020, and
              DC/2 Hz at sigma_v=0.010.
  q2norm6d    6D AR(1) sigma=0.005 tau=2..12 ms: 3D schedule norm vs a 2D
              (xy-only) norm, to test the norm-dimension explanation.
  q2rot6d     6D AR(1): rotational loop disabled (rot_scale=0), position-only
              metric, to test the rotational-loop explanation.
  q2kv2d      2D AR(1) with Kv=30/45/60/90, to test damping/bandwidth.
  q2post6d    6D AR(1) at p06 vs p20 posture, to test posture/inertia.
  q2ref6d     6D AR(1) with t_ramp=0 (step) vs 2 s (smoothstep), to test the
              reference trajectory.

CPU only; incremental per block; writes
experiments/data/field_sched_runs21.csv.  The default scheduler path is
unchanged; kin_adapt / sched_dims are opt-in spec keys.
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs21.csv")
SEEDS = list(range(10))
NPROC = 20
T = 20.0

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "Kout", "Kin", "e0_mm", "e0v", "e0r_mm", "p", "fc",
    "sched_dims", "kin_adapt", "rot_scale", "t_ramp",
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
TAU6 = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
SIGAD = [0.005, 0.010, 0.015, 0.020]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched_vel(e0v, fc=5.0, p=2.0, kin=400.0, **extra):
    sp = dict(gauss_spec(6400, kin, e0v))
    sp["p"] = p
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    sp.update(extra)
    return sp


def base_task(block, name, tag, seed, type_, **kw):
    d = dict(block=block, name=name, tag=tag, seed=seed, type_=type_,
             bias=0.0, dist="const", sine_hz=2.0, T=T, win=2.0,
             vel_sigma=0.0, vel_tau=0.0, vel_quant=0.0,
             vel_dist="gauss", noise_mm=0.5, delay=3.0, tau_max=80.0,
             mass_scale=1.0, kin_adapt=None, sched_dims=3, rot_scale=0.01,
             t_ramp=2.0, kv=60.0, goal_pos=None, posture="p06")
    d.update(kw)
    return d


def tasks_for(block):
    out = []
    if block == "q1fixed2d":
        for cname, cc in CONDS.items():
            for kp in (25.0, 50.0):
                for s in SEEDS:
                    out.append(base_task(block, "const%g" % kp, cname, s, "2D",
                                         **cc))
    elif block == "q1kin2d":
        cfgs = [("kin%g" % kin, {"kin": kin, "p": 2.0})
                for kin in (25.0, 50.0, 100.0, 200.0)]
        cfgs += [("kin100p%g" % p, {"kin": 100.0, "p": p})
                 for p in (4.0, 8.0)]
        for nm, spc in cfgs:
            for cname, cc in CONDS.items():
                for s in SEEDS:
                    out.append(base_task(block, nm, cname, s, "2D", **cc))
    elif block == "q1adapt2d":
        cfgs = []
        for fl in (100.0, 50.0):
            for p in (2.0, 8.0):
                cfgs.append(("ad%g_p%g" % (fl, p),
                             {"floor": fl, "p": p, "e0v": 0.005,
                              "noise_fc": 30.0, "cap": 6400.0}))
        for cname, cc in CONDS.items():
            for nm, ka in cfgs:
                # tag encodes clean condition
                for s in SEEDS:
                    out.append(base_task(block, nm, "clean_" + cname, s,
                                         "2D", kin_adapt=ka, **cc))
            for nm in ("const4000", "velsens"):
                for s in SEEDS:
                    out.append(base_task(block, nm, "clean_" + cname, s,
                                         "2D", **cc))
        for sg in SIGAD:
            for nm, ka in cfgs:
                for s in SEEDS:
                    out.append(base_task(block, nm, "sig%g" % sg, s, "2D",
                                         vel_sigma=sg, kin_adapt=ka))
            for nm in ("const4000", "velsens"):
                for s in SEEDS:
                    out.append(base_task(block, nm, "sig%g" % sg, s, "2D",
                                         vel_sigma=sg))
        for cname in ("dc", "2hz"):
            cc = CONDS[cname]
            for nm, ka in cfgs:
                for s in SEEDS:
                    out.append(base_task(block, nm, "sig0.01_" + cname, s,
                                         "2D", vel_sigma=0.010,
                                         kin_adapt=ka, **cc))
            for nm in ("const4000", "velsens"):
                for s in SEEDS:
                    out.append(base_task(block, nm, "sig0.01_" + cname, s,
                                         "2D", vel_sigma=0.010, **cc))
    elif block in ("q2norm6d", "q2rot6d", "q2post6d", "q2ref6d"):
        for tau in TAU6:
            tag = "t%g" % tau
            if block == "q2norm6d":
                specs = [("const4000", const(4000.0), {}),
                         ("vel3d", sched_vel(0.005), {"sched_dims": 3}),
                         ("vel2d", sched_vel(0.005), {"sched_dims": 2})]
            elif block == "q2rot6d":
                specs = [("const4000", const(4000.0), {}),
                         ("vel3d", sched_vel(0.005), {})]
            elif block == "q2post6d":
                specs = [("const4000", const(4000.0), {}),
                         ("vel3d", sched_vel(0.005), {})]
            else:
                specs = [("const4000", const(4000.0), {}),
                         ("vel3d", sched_vel(0.005), {})]
            for nm, sp, extra in specs:
                for s in SEEDS:
                    if block == "q2post6d":
                        for post, gp in (("p06", (0.410, 0.0, 0.06)),
                                         ("p20", None)):
                            out.append(base_task(block, nm, tag + "_" + post,
                                                 s, "6D", vel_tau=tau,
                                                 vel_sigma=0.005, goal_pos=gp,
                                                 posture=post, **extra))
                    elif block == "q2ref6d":
                        for tr in (0.0, 2.0):
                            out.append(base_task(block, nm,
                                                 tag + "_tr%g" % tr, s, "6D",
                                                 vel_tau=tau, vel_sigma=0.005,
                                                 t_ramp=tr, **extra))
                    elif block == "q2rot6d":
                        out.append(base_task(block, nm, tag, s, "6D",
                                             vel_tau=tau, vel_sigma=0.005,
                                             rot_scale=0.0, **extra))
                    else:
                        out.append(base_task(block, nm, tag, s, "6D",
                                             vel_tau=tau, vel_sigma=0.005,
                                             **extra))
    elif block == "q4env2d":
        for tag, cc, sg in [
                ("clean_" + c, dict(CONDS[c]), 0.0) for c in CONDS]:
            for nm in ("env5", "env10", "velsens", "const4000", "const6400"):
                for s in SEEDS:
                    out.append(base_task(block, nm, tag, s, "2D",
                                         vel_sigma=sg, **cc))
        for sg in (0.005, 0.020):
            for nm in ("env5", "env10", "velsens", "const4000", "const6400"):
                for s in SEEDS:
                    out.append(base_task(block, nm, "sig%g" % sg, s, "2D",
                                         vel_sigma=sg))
    elif block == "q3colorfix":
        for ty in ("2D", "6D"):
            for kp in (100.0, 200.0, 400.0, 800.0, 1600.0, 2500.0,
                       4000.0, 6400.0):
                for s in SEEDS:
                    out.append(base_task(block, "const%g" % kp,
                                         "tau20", s, ty, vel_sigma=0.005,
                                         vel_tau=20.0))
            for s in SEEDS:
                out.append(base_task(block, "velsens", "tau20", s, ty,
                                     vel_sigma=0.005, vel_tau=20.0))
    elif block == "q3horizon":
        for tt in (40.0, 80.0):
            for nm in ("const25", "const50", "const100", "const200",
                       "velsens", "kin25", "kin100"):
                for s in SEEDS:
                    out.append(base_task(block, nm, "T%g" % tt, s, "2D",
                                         T=tt))
    elif block == "q2kv2d":
        for tau in TAU6:
            tag = "t%g" % tau
            for kv in (30.0, 45.0, 60.0, 90.0):
                for nm in ("const4000", "velsens"):
                    for s in SEEDS:
                        out.append(base_task(block, nm, tag, s, "2D",
                                             vel_tau=tau, vel_sigma=0.005,
                                             kv=kv))
    else:
        raise ValueError(block)
    return out


def config_for(name, task):
    if name.startswith("const"):
        kp = float(name[5:])
        return {"spec": const(kp), "kp": kp, "sched_var": "pos",
                "kout": kp, "kin": kp}
    if name in ("velsens", "vel3d", "vel2d"):
        sp = sched_vel(0.005)
        return {"spec": sp, "kp": 6400, "sched_var": "vel_sensed",
                "kout": 6400, "kin": 400}
    if name.startswith("kin"):
        # kin<number> or kin<number>p<exponent>
        rest = name[3:]
        if "p" in rest:
            kin_s, p_s = rest.split("p")
            p = float(p_s)
        else:
            kin_s, p = rest, 2.0
        kin = float(kin_s)
        sp = sched_vel(0.005, p=p, kin=kin)
        return {"spec": sp, "kp": 6400, "sched_var": "vel_sensed",
                "kout": 6400, "kin": kin}
    if name in ("env5", "env10"):
        e0 = 0.005 if name == "env5" else 0.010
        sp = sched_vel(e0, kin=100.0, sched_abs=True)
        return {"spec": sp, "kp": 6400, "sched_var": "vel_sensed",
                "kout": 6400, "kin": 100.0}
    if name.startswith("ad"):
        rest = name[2:]
        fl_s, p_s = rest.split("_p")
        fl = float(fl_s)
        p = float(p_s)
        sp = sched_vel(0.005, p=p, kin=fl,
                       kin_adapt={"floor": fl, "cap": 6400.0,
                                  "noise_fc": 30.0, "Kv": 60.0,
                                  "sigp": 0.0005, "est_fc": 5.0})
        return {"spec": sp, "kp": 6400, "sched_var": "vel_sensed",
                "kout": 6400, "kin": fl}
    raise ValueError(name)


def one(task):
    block = task["block"]
    nm = task["name"]
    cfg = config_for(nm, task)
    sp = dict(cfg["spec"])
    if task["sched_dims"] != 3:
        sp["sched_dims"] = task["sched_dims"]
    e0v = sp["e0"]
    row = {
        "experiment": block, "name": nm, "tag": task["tag"],
        "seed": task["seed"], "posture": task["posture"],
        "type": task["type_"], "sched_var": cfg["sched_var"],
        "Kp": cfg["kp"], "Kv": task["kv"],
        "Kout": sp["Kout"], "Kin": cfg["kin"], "e0_mm": "",
        "e0v": e0v, "e0r_mm": "", "p": sp.get("p", 2.0),
        "fc": sp.get("sched_fc", 0.0), "sched_dims": task["sched_dims"],
        "kin_adapt": "" if task["kin_adapt"] is None else 1,
        "rot_scale": task["rot_scale"], "t_ramp": task["t_ramp"],
        "sq_mode": "", "sq_fallback": "", "sq_oracle": "",
        "run_mode": "S", "bias": task["bias"], "dist": task["dist"],
        "sine_hz": task["sine_hz"], "noise_mm": task["noise_mm"],
        "vel_sigma": task["vel_sigma"], "vel_tau_ms": task["vel_tau"],
        "vel_quant": 0.0, "vel_dist": "gauss", "tau_max": task["tau_max"],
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
                  goal_pos=task["goal_pos"], rot_scale=task["rot_scale"],
                  t_ramp=task["t_ramp"])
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
        r = A7.run4("S", Kp=cfg["kp"], Kv=task["kv"], spec=sp, T=task["T"],
                    meas_noise=task["noise_mm"] / 1000.0,
                    delay=task["delay"], seed=task["seed"],
                    bias=task["bias"], dist=task["dist"],
                    sine_hz=task["sine_hz"], win=task["win"],
                    tau_max=task["tau_max"], vel_noise=task["vel_sigma"],
                    vel_noise_tau=task["vel_tau"] / 1000.0,
                    sched_var=cfg["sched_var"])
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


BLOCKS = ["q1fixed2d", "q1kin2d", "q1adapt2d",
          "q2norm6d", "q2rot6d", "q2kv2d", "q2post6d", "q2ref6d",
          "q3colorfix", "q3horizon", "q4env2d"]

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
