#!/usr/bin/env python3
"""Round-16 CPU experiments (2026-12-31): fine velocity-noise boundary,
scheduling-filter bandwidth under velocity noise, e0v x sigma map, and a
signal-quality-aware velocity/radius fallback.

Blocks (10 seeds/cell, T=20 s, true-position 2 s window RMS):
  fine2d   sigma 0.010..0.022, 2D: const4000/6400, radius sched, vel_sensed.
  fine6d   same sigma grid, 6D pose-hold (p06).
  fc2d     2D vel_sensed scheduling-filter fc 1..20 Hz x sigma 0..0.02;
           DC/2 Hz at sigma 0 and 0.02; const4000/radius baselines.
  e0v2d    2D vel_sensed e0v 0.002..0.02 x sigma 0..0.02; DC/2 Hz at
           sigma 0 and 0.02.
  fb2d     2D signal-quality-aware fallback: online velocity-noise estimate
           (EWMA of successive-difference variance / 2) blends or switches
           between velocity and radius scheduling, or to const4000.
           sigma 0..0.04; oracle variants for comparison.
  fb6d     same fallback, 6D, sigma 0..0.03.

New scheduling variable `vel_sq` (arm_sched7.run4 / arm6d_sched.run6d):
  spec e0 = 1.0; e0v / e0r are the raw thresholds.
  r = w*|v|/e0v + (1-w)*|goal-p_state|/e0r   (fallback="rad")
  k_eff = w*keff(|v|/e0v) + (1-w)*4000       (fallback="const")
  w = clip((sq_hi - sigma_est)/(sq_hi - sq_lo), 0, 1) or a switch at
  sq_thresh; sigma_est = sqrt(EWMA(mean((v[k]-v[k-1])^2)/2)).
  spec["sq_oracle"] = known sigma gives the oracle.

CPU only, incremental: rewrites only its own block rows.
Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment16.py all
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs16.csv")
SEEDS = range(10)
T = 20.0
NPROC = 20

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "Kout", "Kin", "e0_mm", "e0v", "e0r_mm", "p", "fc",
    "sq_mode", "sq_fallback", "sq_oracle",
    "bias", "dist", "sine_hz", "noise_mm", "vel_sigma", "tau_max",
    "delay", "T", "seed", "win",
    "pose_rms_mm", "pos_rms_mm", "xy_rms_mm", "z_rms_mm", "rot_rms_mrad",
    "final_mm", "sat_frac", "tau_util_max", "kout_min", "r_sched_mean",
    "sq_est_mean", "sq_est_late", "sq_w_mean", "sq_w_late",
    "g_goal_max", "g_start_max", "u_slow_max",
]

POSTURES = {"p20": [0.542, 0.0, 0.20], "p06": [0.410, 0.0, 0.06]}
BASE_CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}
CONDS = ["dc", "noise", "2hz"]

FINE_SIG = [0.010, 0.012, 0.014, 0.015, 0.016, 0.018, 0.020, 0.022]
FCS16 = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
FC_SIG = [0.0, 0.005, 0.01, 0.015, 0.02]
E0V16 = [0.002, 0.003, 0.005, 0.008, 0.012, 0.02]
FALL_SIG = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04]
FALL_SIG_DC = [0.0, 0.01, 0.02, 0.04]
FALL6_SIG = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03]

SQ_LO = 0.008
SQ_HI = 0.018
SQ_THRESH = 0.012
SQ_CONST = 4000.0


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(e=0.0003, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


def sq_spec(mode="blend", fb="rad", **kw):
    sp = dict(gauss_spec(6400, 400, 1.0))
    sp["p"] = 2.0
    sp["sched_fc"] = 5.0
    sp["sched_filter"] = "lpf1"
    dflt = dict(e0v=0.005, e0r=0.0003, sq_fc=2.0, sq_mode=mode,
                sq_lo=SQ_LO, sq_hi=SQ_HI, sq_thresh=SQ_THRESH,
                sq_fallback=fb, sq_const_kp=SQ_CONST)
    dflt.update(kw)
    sp.update(dflt)
    return sp


CONFIGS = {
    "const4000": {"spec": const(4000), "kp": 4000, "sched_var": "pos"},
    "const6400": {"spec": const(6400), "kp": 6400, "sched_var": "pos"},
    "sched": {"spec": sched(0.0003), "kp": 6400, "sched_var": "pos"},
    "velsens_e0.005": {"spec": sched(0.005), "kp": 6400,
                       "sched_var": "vel_sensed"},
}
for _fc in FCS16:
    CONFIGS["velsens_fc%g" % _fc] = {"spec": sched(0.005, _fc), "kp": 6400,
                                     "sched_var": "vel_sensed"}
for _e in E0V16:
    CONFIGS["velsens_e0%g" % _e] = {"spec": sched(_e), "kp": 6400,
                                    "sched_var": "vel_sensed"}
CONFIGS["sq_blend_rad"] = {"spec": sq_spec("blend", "rad"), "kp": 6400,
                           "sched_var": "vel_sq"}
CONFIGS["sq_switch_rad"] = {"spec": sq_spec("switch", "rad"), "kp": 6400,
                            "sched_var": "vel_sq"}
CONFIGS["sq_blend_c4k"] = {"spec": sq_spec("blend", "const"), "kp": 6400,
                           "sched_var": "vel_sq"}
CONFIGS["sq_switch_c4k"] = {"spec": sq_spec("switch", "const"), "kp": 6400,
                            "sched_var": "vel_sq"}
CONFIGS["sq_tune_blend_c4k"] = {
    "spec": sq_spec("blend", "const", sq_lo=0.020, sq_hi=0.025),
    "kp": 6400, "sched_var": "vel_sq"}
CONFIGS["sq_tune_switch_c4k"] = {
    "spec": sq_spec("switch", "const", sq_thresh=0.023),
    "kp": 6400, "sched_var": "vel_sq"}
CONFIGS["sq_tune_blend_rad"] = {
    "spec": sq_spec("blend", "rad", sq_lo=0.020, sq_hi=0.025),
    "kp": 6400, "sched_var": "vel_sq"}
for _sg in sorted(set(FALL_SIG + FALL6_SIG)):
    CONFIGS["sq_or_rad_s%g" % _sg] = {
        "spec": sq_spec("blend", "rad", sq_oracle=_sg), "kp": 6400,
        "sched_var": "vel_sq"}
    CONFIGS["sq_or_c4k_s%g" % _sg] = {
        "spec": sq_spec("blend", "const", sq_oracle=_sg), "kp": 6400,
        "sched_var": "vel_sq"}

CONDITIONS = {}


def add(block, tag, **kw):
    CONDITIONS.setdefault(block, {})[tag] = kw


def tasks_for(block):
    out = []
    if block in ("fine2d", "fine6d"):
        names = ["const4000", "const6400", "sched", "velsens_e0.005"]
        if block == "fine2d":
            names = ["const4000", "const6400", "sched", "velsens_fc5"]
        for sg in FINE_SIG:
            for c, cc in BASE_CONDS.items():
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                out += [(block, n, tag, s) for n in names for s in SEEDS]
    elif block == "fc2d":
        names = ["const4000", "sched"] + \
            ["velsens_fc%g" % fc for fc in FCS16]
        conds = []
        for sg in FC_SIG:
            conds.append((sg, "noise"))
        for c in ("dc", "2hz"):
            for sg in (0.0, 0.02):
                conds.append((sg, c))
        for sg, c in conds:
            tag = "s%g_%s" % (sg, c)
            add(block, tag, meas_noise=0.0005, vel_noise=sg,
                **BASE_CONDS[c])
            out += [(block, n, tag, s) for n in names for s in SEEDS]
    elif block == "e0v2d":
        names = ["const4000"] + \
            ["velsens_e0%g" % e for e in E0V16]
        conds = [(sg, "noise") for sg in FC_SIG]
        for c in ("dc", "2hz"):
            for sg in (0.0, 0.02):
                conds.append((sg, c))
        for sg, c in conds:
            tag = "s%g_%s" % (sg, c)
            add(block, tag, meas_noise=0.0005, vel_noise=sg,
                **BASE_CONDS[c])
            out += [(block, n, tag, s) for n in names for s in SEEDS]
    elif block == "e0v_ext":
        # pin the e0v-tuned boundary above sigma=0.02
        names = ["const4000"] + ["velsens_e0%g" % e
                                 for e in (0.005, 0.008, 0.012)]
        for sg in (0.022, 0.025, 0.03):
            tag = "s%g_noise" % sg
            add(block, tag, meas_noise=0.0005, vel_noise=sg,
                **BASE_CONDS["noise"])
            out += [(block, n, tag, s) for n in names for s in SEEDS]
    elif block == "fb2d_tune":
        names = ["const4000", "velsens_fc5", "sq_tune_blend_c4k",
                 "sq_tune_switch_c4k", "sq_tune_blend_rad"]
        for sg in (0.0, 0.015, 0.02, 0.022, 0.025, 0.03, 0.04):
            tag = "s%g_noise" % sg
            add(block, tag, meas_noise=0.0005, vel_noise=sg,
                **BASE_CONDS["noise"])
            out += [(block, n, tag, s) for n in names for s in SEEDS]
        for c in ("dc", "2hz"):
            for sg in (0.02, 0.03, 0.04):
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg,
                    **BASE_CONDS[c])
                out += [(block, n, tag, s) for n in names for s in SEEDS]
    elif block == "fb2d":
        names = ["const4000", "sched", "velsens_fc5",
                 "sq_blend_rad", "sq_switch_rad",
                 "sq_blend_c4k", "sq_switch_c4k"]
        for sg in FALL_SIG:
            names_sg = names + ["sq_or_rad_s%g" % sg,
                                "sq_or_c4k_s%g" % sg]
            tag = "s%g_noise" % sg
            add(block, tag, meas_noise=0.0005, vel_noise=sg,
                **BASE_CONDS["noise"])
            out += [(block, n, tag, s) for n in names_sg for s in SEEDS]
        for c in ("dc", "2hz"):
            for sg in FALL_SIG_DC:
                names_sg = names + ["sq_or_rad_s%g" % sg,
                                    "sq_or_c4k_s%g" % sg]
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg,
                    **BASE_CONDS[c])
                out += [(block, n, tag, s) for n in names_sg for s in SEEDS]
    elif block == "fb6d":
        names = ["const4000", "sched", "velsens_e0.005",
                 "sq_blend_rad", "sq_switch_c4k"]
        for sg in FALL6_SIG:
            names_sg = names + ["sq_or_rad_s%g" % sg,
                                "sq_or_c4k_s%g" % sg]
            for c, cc in BASE_CONDS.items():
                tag = "s%g_%s" % (sg, c)
                add(block, tag, meas_noise=0.0005, vel_noise=sg, **cc)
                out += [(block, n, tag, s) for n in names_sg for s in SEEDS]
    else:
        raise ValueError(block)
    return out


_ORIG_LOAD = A7.load


def _common(block, name, tag, seed, cfg, c, type_):
    sv = cfg["sched_var"]
    sp = cfg["spec"]
    if sv == "vel_sq":
        e0v = sp.get("e0v", "")
        e0r = sp.get("e0r", "")
    elif sv in ("vel_sensed", "vel_meas", "vel_model", "combo_meas",
                "acc_meas"):
        e0v = sp["e0"]
        e0r = ""
    else:
        e0v = ""
        e0r = ""
    return {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": c.get("posture", "p06"), "type": type_, "sched_var": sv,
        "Kp": cfg["kp"], "Kv": 60.0,
        "Kout": sp["Kout"], "Kin": sp["Kin"],
        "e0_mm": (sp["e0"] * 1000.0 if sv == "pos" else ""),
        "e0v": e0v,
        "e0r_mm": (e0r * 1000.0 if e0r != "" else ""),
        "p": sp.get("p", 2.0), "fc": sp.get("sched_fc", 0.0),
        "sq_mode": sp.get("sq_mode", ""),
        "sq_fallback": sp.get("sq_fallback", ""),
        "sq_oracle": (sp.get("sq_oracle", "") if sv == "vel_sq" else ""),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "vel_sigma": c.get("vel_noise", 0.0),
        "tau_max": c.get("tau_max", 80.0), "delay": c.get("delay", 3.0),
        "T": T, "win": 2.0,
    }


def _sqcols(r):
    return {
        "sq_est_mean": r.get("sq_est_mean", ""),
        "sq_est_late": r.get("sq_est_late", ""),
        "sq_w_mean": r.get("sq_w_mean", ""),
        "sq_w_late": r.get("sq_w_late", ""),
    }


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    cfg = CONFIGS[name]
    if block in ("fine6d", "fb6d"):
        kw = dict(
            mode="S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
            meas_noise=c.get("meas_noise", 0.0005), seed=seed,
            delay=c.get("delay", 3.0), tau_max=c.get("tau_max", 80.0),
            bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
            sine_hz=c.get("sine_hz", 2.0), win=2.0,
            sched_var=cfg["sched_var"],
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
        if cfg["sched_var"] == "vel_sq":
            row.update(_sqcols(r))
        return row
    r = A7.run4("S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
                meas_noise=c.get("meas_noise", 0.0005),
                delay=c.get("delay", 3.0), seed=seed,
                bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
                sine_hz=c.get("sine_hz", 2.0), win=2.0,
                tau_max=c.get("tau_max", 80.0),
                vel_noise=c.get("vel_noise", 0.0),
                sched_var=cfg["sched_var"])
    row = _common(block, name, tag, seed, cfg, c, "2D")
    row.update({
        "pose_rms_mm": r["rms_mm"], "pos_rms_mm": r["rms_mm"],
        "xy_rms_mm": "", "z_rms_mm": "", "rot_rms_mrad": "",
        "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
        "tau_util_max": r["tau_util_max"], "kout_min": r["kout_min"],
        "r_sched_mean": r["r_sched_mean"],
        "g_goal_max": "", "g_start_max": "", "u_slow_max": "",
    })
    if cfg["sched_var"] == "vel_sq":
        row.update(_sqcols(r))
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
        v = [float(x["pose_rms_mm"]) for x in groups[key]
             if x.get("pose_rms_mm", "") not in ("", None)]
        v = [z for z in v if np.isfinite(z)]
        if v:
            lines.append("%-22s %-30s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], len(groups[key]), np.mean(v),
                            np.std(v, ddof=1) if len(v) > 1 else 0))
    with open(path, "a", encoding="utf-8") as f:
        f.write("===== %s =====\n" % block)
        f.write("\n".join(lines) + "\n")
    print("appended", path, flush=True)


BLOCKS = ["fine2d", "fine6d", "fc2d", "e0v2d", "e0v_ext", "fb2d", "fb2d_tune", "fb6d"]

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
            HERE, "experiments", "data", "field_sched_summary16.txt"))
