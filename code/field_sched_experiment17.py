#!/usr/bin/env python3
"""Round-17 CPU experiments (2026-12-31): colored/quantized velocity noise,
held-out schedule re-tuning, and ten-seed Table I equivalence.

Blocks (10 seeds/cell unless stated, T=20 s, true-position 2 s window RMS):
  color2d / color6d       AR(1) velocity noise tau {0,2,20,200} ms x
                          quantization {0,0.001,0.005,0.01} m/s at
                          sigma=0.005 m/s, DC/noise/2 Hz, 4 methods.
  color_white2d/_6d       tau grid, quant=0, sigma {0,0.010,0.016}, noise.
  color_q2d/_q6d          sigma=0, tau=0, quant grid, DC/noise/2 Hz.
  retune_ho               schedule-constant grid on held-out seeds 10-19.
  retune_orig             same grid on seeds 0-9 (out-of-sample evaluation).
  table1                  field vs path at Kp and Kp+240, 10 seeds.

  Methods: const4000, const6400, radius sched, vel_sensed (5 Hz).
  Velocity noise is stationary AR(1) with correlation time tau and marginal
  sigma; tau=0 is white. Quantization is applied to the sensed velocity after
  the noise is added, to every component. CPU only; incremental per block.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment17.py all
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs17.csv")
SEEDS_HO = list(range(10, 20))
SEEDS_ORIG = list(range(10))
T = 20.0
NPROC = 20

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "Kout", "Kin", "e0_mm", "e0v", "e0r_mm", "p", "fc",
    "sq_mode", "sq_fallback", "sq_oracle", "run_mode",
    "bias", "dist", "sine_hz", "noise_mm",
    "vel_sigma", "vel_tau_ms", "vel_quant",
    "tau_max", "delay", "T", "seed", "win",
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
TCOLOR = [0.0, 2.0, 20.0, 200.0]       # ms
QGRID = [0.0, 0.001, 0.005, 0.01]      # m/s
SIGMA_CORE = 0.005
SIGMA_WHITE = [0.0, 0.010, 0.016]
COLOR_NAMES = ["const4000", "const6400", "sched", "velsens"]

RET_KOUT = [4000.0, 5000.0, 6400.0]
RET_KIN = [200.0, 400.0, 800.0]
RET_E0 = [0.0002, 0.0003, 0.0005]       # m
RET_E0V = [0.005, 0.008]                # m/s
RET_FC = [2.0, 5.0]


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched_radius(e0, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e0))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


def sched_vel(e0v, fc=5.0):
    sp = dict(gauss_spec(6400, 400, e0v))
    sp["p"] = 2.0
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


CONFIGS = {
    "const4000": {"spec": const(4000), "kp": 4000, "sched_var": "pos"},
    "const6400": {"spec": const(6400), "kp": 6400, "sched_var": "pos"},
    "sched": {"spec": sched_radius(0.0003), "kp": 6400, "sched_var": "pos"},
    "velsens": {"spec": sched_vel(0.005), "kp": 6400,
                "sched_var": "vel_sensed"},
}
# held-out re-tuning grid: 36 velocity + 54 radius configs
for _ko in RET_KOUT:
    for _ki in RET_KIN:
        for _e0v in RET_E0V:
            for _fc in RET_FC:
                nm = "vel_K%d_I%d_v%g_fc%g" % (_ko, _ki, _e0v, _fc)
                _sp = sched_vel(_e0v, _fc)
                _sp["Kout"], _sp["Kin"] = _ko, _ki
                CONFIGS[nm] = {"spec": _sp, "kp": _ko,
                               "sched_var": "vel_sensed"}
        for _e0 in RET_E0:
            for _fc in RET_FC:
                nm = "rad_K%d_I%d_e%g_fc%g" % (_ko, _ki, _e0 * 1000.0, _fc)
                _sp = sched_radius(_e0, _fc)
                _sp["Kout"], _sp["Kin"] = _ko, _ki
                CONFIGS[nm] = {"spec": _sp, "kp": _ko,
                               "sched_var": "pos"}

CONDITIONS = {}


def add(block, tag, **kw):
    CONDITIONS.setdefault(block, {})[tag] = kw


def tasks_for(block):
    out = []
    if block == "color2d" or block == "color6d":
        for tau in TCOLOR:
            for q in QGRID:
                for c, cc in BASE_CONDS.items():
                    tag = "t%g_q%g_%s" % (tau, q, c)
                    add(block, tag, meas_noise=0.0005, vel_noise=SIGMA_CORE,
                        vel_noise_tau=tau / 1000.0, vel_quant=q, **cc)
                    out += [(block, n, tag, s) for n in COLOR_NAMES
                            for s in SEEDS_ORIG]
    elif block in ("color_white2d", "color_white6d"):
        for sg in SIGMA_WHITE:
            for tau in TCOLOR:
                tag = "sg%g_t%g_noise" % (sg, tau)
                add(block, tag, meas_noise=0.0005, vel_noise=sg,
                    vel_noise_tau=tau / 1000.0, vel_quant=0.0,
                    **BASE_CONDS["noise"])
                out += [(block, n, tag, s) for n in COLOR_NAMES
                        for s in SEEDS_ORIG]
    elif block in ("color_q2d", "color_q6d"):
        for q in QGRID:
            for c, cc in BASE_CONDS.items():
                tag = "q%g_%s" % (q, c)
                add(block, tag, meas_noise=0.0005, vel_noise=0.0,
                    vel_noise_tau=0.0, vel_quant=q, **cc)
                out += [(block, n, tag, s) for n in COLOR_NAMES
                        for s in SEEDS_ORIG]
    elif block in ("retune_ho", "retune_orig"):
        seeds = SEEDS_HO if block == "retune_ho" else SEEDS_ORIG
        for name in [n for n in CONFIGS if n.startswith(("vel_", "rad_"))]:
            for c, cc in BASE_CONDS.items():
                tag = c
                add(block, tag, meas_noise=0.0005, vel_noise=0.0,
                    vel_noise_tau=0.0, vel_quant=0.0, **cc)
                out += [(block, name, tag, s) for s in seeds]
    elif block in ("retune_base_ho", "retune_base_orig"):
        seeds = SEEDS_HO if block == "retune_base_ho" else SEEDS_ORIG
        for name in ("const4000", "const6400"):
            for c, cc in BASE_CONDS.items():
                tag = c
                add(block, tag, meas_noise=0.0005, vel_noise=0.0,
                    vel_noise_tau=0.0, vel_quant=0.0, **cc)
                out += [(block, name, tag, s) for s in seeds]
    elif block == "table1":
        for Kp in (200.0, 400.0, 800.0, 1600.0):
            tag = "Kp%d" % Kp
            add(block, tag, meas_noise=0.0005, delay=3.0, bias=0.02,
                dist="const")
            for nm in ("field", "path", "path+240"):
                out += [(block, nm, tag, s) for s in SEEDS_ORIG]
    else:
        raise ValueError(block)
    return out


def _common(block, name, tag, seed, cfg, c, type_):
    sp = cfg["spec"]
    sv = cfg["sched_var"]
    if sv == "vel_sensed":
        e0v = sp["e0"]
        e0r = ""
        e0_mm = ""
    else:
        e0v = ""
        e0r = ""
        e0_mm = sp["e0"] * 1000.0
    return {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": c.get("posture", "p06"), "type": type_,
        "sched_var": sv, "Kp": cfg["kp"], "Kv": 60.0,
        "Kout": sp["Kout"], "Kin": sp["Kin"],
        "e0_mm": e0_mm, "e0v": e0v, "e0r_mm": e0r,
        "p": sp.get("p", 2.0), "fc": sp.get("sched_fc", 0.0),
        "sq_mode": "", "sq_fallback": "", "sq_oracle": "",
        "run_mode": "S",
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "vel_sigma": c.get("vel_noise", 0.0),
        "vel_tau_ms": c.get("vel_noise_tau", 0.0) * 1000.0,
        "vel_quant": c.get("vel_quant", 0.0),
        "tau_max": c.get("tau_max", 80.0), "delay": c.get("delay", 3.0),
        "T": T, "win": 2.0,
    }


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    if block == "table1":
        Kp = float(tag.replace("Kp", ""))
        mode = "F" if name == "field" else "T"
        kp = Kp if name != "path+240" else Kp + 240.0
        r = A7.run4(mode, Kp=kp, T=T, meas_noise=c["meas_noise"],
                    delay=c["delay"], seed=seed, bias=c["bias"],
                    dist=c["dist"], win=2.0)
        row = {"experiment": block, "name": name, "tag": tag,
               "seed": seed, "posture": "p06", "type": "2D",
               "sched_var": "pos", "Kp": kp, "Kv": 60.0,
               "Kout": "", "Kin": "", "e0_mm": "", "e0v": "",
               "e0r_mm": "", "p": "", "fc": "", "sq_mode": "",
               "sq_fallback": "", "sq_oracle": "", "run_mode": mode,
               "bias": c["bias"], "dist": c["dist"], "sine_hz": 2.0,
               "noise_mm": 0.5, "vel_sigma": 0.0, "vel_tau_ms": 0.0,
               "vel_quant": 0.0, "tau_max": 80.0, "delay": c["delay"],
               "T": T, "win": 2.0,
               "pose_rms_mm": r["rms_mm"], "pos_rms_mm": r["rms_mm"],
               "xy_rms_mm": "", "z_rms_mm": "", "rot_rms_mrad": "",
               "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
               "tau_util_max": r["tau_util_max"],
               "kout_min": r["kout_min"],
               "r_sched_mean": r["r_sched_mean"], "g_goal_max": "",
               "g_start_max": "", "u_slow_max": ""}
        return row
    cfg = CONFIGS[name]
    if block in ("color6d", "color_white6d", "color_q6d"):
        kw = dict(
            mode="S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
            meas_noise=c.get("meas_noise", 0.0005), seed=seed,
            delay=c.get("delay", 3.0), tau_max=80.0,
            bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
            sine_hz=c.get("sine_hz", 2.0), win=2.0,
            sched_var=cfg["sched_var"],
            vel_noise=c.get("vel_noise", 0.0),
            vel_noise_tau=c.get("vel_noise_tau", 0.0),
            vel_quant=c.get("vel_quant", 0.0),
            goal_pos=POSTURES["p06"],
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
    r = A7.run4("S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
                meas_noise=c.get("meas_noise", 0.0005), delay=3.0,
                seed=seed, bias=c.get("bias", 0.0),
                dist=c.get("dist", "const"), sine_hz=c.get("sine_hz", 2.0),
                win=2.0, tau_max=80.0,
                vel_noise=c.get("vel_noise", 0.0),
                vel_noise_tau=c.get("vel_noise_tau", 0.0),
                vel_quant=c.get("vel_quant", 0.0),
                sched_var=cfg["sched_var"])
    row = _common(block, name, tag, seed, cfg, c, "2D")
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
            lines.append("%-26s %-26s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], len(groups[key]), np.mean(v),
                            np.std(v, ddof=1) if len(v) > 1 else 0))
    with open(path, "a", encoding="utf-8") as f:
        f.write("===== %s =====\n" % block)
        f.write("\n".join(lines) + "\n")
    print("appended", path, flush=True)


BLOCKS = ["color2d", "color6d", "color_white2d", "color_white6d",
          "color_q2d", "color_q6d", "retune_ho", "retune_orig",
          "retune_base_ho", "retune_base_orig", "table1"]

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
            HERE, "experiments", "data", "field_sched_summary17.txt"))
