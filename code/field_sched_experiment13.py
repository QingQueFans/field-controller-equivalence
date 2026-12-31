#!/usr/bin/env python3
"""Round-13 CPU experiments (2026-12-30): vel_sensed mismatch robustness.

2D:
  mm2d_kv      Kv factor 0.6..1.4 x noise 0/0.5/1/2 mm, DC/noise/2Hz
  mm2d_damp    damp/friction factor 0.6..1.4 x noise, same conditions
  mm2d_sched   radius schedule at the same Kv/damp factors (noise 0.5)
  mm2d_e0v     e0v variants at nominal / Kv-30% / damp-30% / noise 1 mm
  mm2d_joint   Kv x damp combined grid at noise 0.5
  mm2d_hinoise 2D high-noise sweep 0.8..5 mm
6D (p06 unless noted):
  mm6d         Kv and damp factors 0.6..1.4, DC/noise/2Hz
  mm6d_noise   noise 0/0.5/1/2 mm
  mm6d_mnoise  noise sweep at Kv-30% and damp-30%
  mm6d_delaytau p06/p20 delay x tau (40/80), const4000/sched/velsens
  mm6d_velmeas fc 2..20 Hz x noise (0.5/1) and bias at noise 0.5/0.1
  mm6d_freq    frequency sweep 0.5..10 Hz

CPU only, inkremental: rewrites only its own block rows, appends summaries.
Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment13.py all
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs13.csv")
SEEDS = range(10)
T = 20.0
NPROC = 28

FIELDS = [
    "experiment", "name", "tag", "posture", "type", "sched_var",
    "Kp", "Kv", "kv_scale", "Kout", "Kin", "e0_mm", "e0v", "p", "fc",
    "bias", "dist", "sine_hz", "noise_mm", "noise_rot_mrad", "tau_max",
    "delay", "T", "seed", "win", "mismatch", "mismatch_val",
    "pose_rms_mm", "pos_rms_mm", "xy_rms_mm", "z_rms_mm", "rot_rms_mrad",
    "final_mm", "sat_frac", "tau_util_max", "kout_min", "r_sched_mean",
    "g_goal_max", "g_start_max", "u_slow_max",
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
    "velsens_e0.005": {"spec": sched(0.005), "kp": 6400,
                       "sched_var": "vel_sensed"},
    "velmeas_e0.005": {"spec": sched(0.005), "kp": 6400,
                       "sched_var": "vel_meas"},
}
for e in [0.002, 0.005, 0.008, 0.01, 0.02]:
    CONFIGS["velsens_e%g" % e] = {"spec": sched(e), "kp": 6400,
                                  "sched_var": "vel_sensed"}
for fc in [2.0, 5.0, 10.0, 20.0]:
    CONFIGS["velmeas_fc%g" % fc] = {"spec": sched(0.005, fc), "kp": 6400,
                                    "sched_var": "vel_meas"}
    CONFIGS["velsens_fc%g" % fc] = {"spec": sched(0.005, fc), "kp": 6400,
                                    "sched_var": "vel_sensed"}

KV_F = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
DAMP_F = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
NOISES = [0.0, 0.5, 1.0, 2.0]
E0VS = [0.002, 0.005, 0.008, 0.01, 0.02]
JOINT_F = [0.6, 0.8, 1.0, 1.2, 1.4]
DELAYS = [6.0, 10.0, 14.0, 18.0]
TAUS = [40.0, 80.0]
FCS = [2.0, 5.0, 10.0, 20.0]
FREQS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
BIASES = [0.02, 0.05, 0.1, 0.2]
HINOISE = [0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0]

CONDITIONS = {}


def add(block, tag, **kw):
    CONDITIONS.setdefault(block, {})[tag] = kw


def _mk(block, tag, names, seeds=SEEDS, **kw):
    add(block, tag, **kw)
    return [(block, n, tag, s) for n in names for s in seeds]


def tasks_for(block):
    out = []
    if block == "mm2d_kv":
        for f in KV_F:
            for nm in NOISES:
                for c, cc in BASE_CONDS.items():
                    out += _mk(block, "kv%g_n%g_%s" % (f, nm, c),
                               ["const4000", "velsens_e0.005",
                                "velmeas_e0.005"],
                               meas_noise=nm / 1000.0, kv_factor=f,
                               **cc)
    elif block == "mm2d_damp":
        for f in DAMP_F:
            for nm in NOISES:
                for c, cc in BASE_CONDS.items():
                    out += _mk(block, "damp%g_n%g_%s" % (f, nm, c),
                               ["const4000", "velsens_e0.005",
                                "velmeas_e0.005"],
                               meas_noise=nm / 1000.0, damp_factor=f,
                               **cc)
    elif block == "mm2d_sched":
        for f in KV_F:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "kv%g_n0.5_%s" % (f, c),
                           ["const4000", "sched", "velsens_e0.005"],
                           meas_noise=0.0005, kv_factor=f, **cc)
        for f in DAMP_F:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "damp%g_n0.5_%s" % (f, c),
                           ["const4000", "sched", "velsens_e0.005"],
                           meas_noise=0.0005, damp_factor=f, **cc)
    elif block == "mm2d_e0v":
        for e in E0VS:
            for cse, setting in {
                "nom_n0.5": {"meas_noise": 0.0005},
                "kv0.7_n0.5": {"meas_noise": 0.0005, "kv_factor": 0.7},
                "damp0.7_n0.5": {"meas_noise": 0.0005, "damp_factor": 0.7},
                "nom_n1.0": {"meas_noise": 0.0010},
            }.items():
                for c, cc in BASE_CONDS.items():
                    out += _mk(block, "%s_e%g_%s" % (cse, e, c),
                               ["velsens_e%g" % e], **dict(setting, **cc))
    elif block == "mm2d_joint":
        for kv in JOINT_F:
            for dp in JOINT_F:
                for c, cc in BASE_CONDS.items():
                    out += _mk(block, "kv%g_damp%g_n0.5_%s" % (kv, dp, c),
                               ["const4000", "velsens_e0.005"],
                               meas_noise=0.0005, kv_factor=kv,
                               damp_factor=dp, **cc)
    elif block == "mm2d_hinoise":
        for nm in HINOISE:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "n%g_%s" % (nm, c),
                           ["const4000", "sched", "velsens_e0.005",
                            "velmeas_e0.005"],
                           meas_noise=nm / 1000.0, **cc)
    elif block == "mm6d":
        for f in KV_F:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "kv%g_%s" % (f, c),
                           ["const4000", "sched", "velsens_e0.005"],
                           meas_noise=0.0005, kv_factor=f, **cc)
        for f in DAMP_F:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "damp%g_%s" % (f, c),
                           ["const4000", "sched", "velsens_e0.005"],
                           meas_noise=0.0005, damp_factor=f, **cc)
    elif block == "mm6d_noise":
        for nm in NOISES:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "n%g_%s" % (nm, c),
                           ["const4000", "sched", "velsens_e0.005",
                            "const6400"],
                           meas_noise=nm / 1000.0, **cc)
    elif block == "mm6d_mnoise":
        for nm in NOISES:
            for c, cc in BASE_CONDS.items():
                out += _mk(block, "kv0.7_n%g_%s" % (nm, c),
                           ["const4000", "sched", "velsens_e0.005"],
                           meas_noise=nm / 1000.0, kv_factor=0.7, **cc)
                out += _mk(block, "damp0.7_n%g_%s" % (nm, c),
                           ["const4000", "sched", "velsens_e0.005"],
                           meas_noise=nm / 1000.0, damp_factor=0.7, **cc)
    elif block == "mm6d_delaytau":
        for posture in ("p06", "p20"):
            for d in DELAYS:
                for tau in TAUS:
                    for c, cc in BASE_CONDS.items():
                        out += _mk(block, "%s_dt%g_tm%g_%s"
                                   % (posture, d, tau, c),
                                   ["const4000", "sched",
                                    "velsens_e0.005"],
                                   meas_noise=0.0005, delay=d,
                                   tau_max=tau, posture=posture, **cc)
    elif block == "mm6d_velmeas":
        for fc in FCS:
            for nm in [0.5, 1.0]:
                for c, cc in BASE_CONDS.items():
                    out += _mk(block, "fc%g_n%g_%s" % (fc, nm, c),
                               ["const4000", "velsens_fc%g" % fc,
                                "velmeas_fc%g" % fc],
                               meas_noise=nm / 1000.0, **cc)
        for b in BIASES:
            for nm in [0.5, 0.1]:
                for c, cc in BASE_CONDS.items():
                    kw = dict(cc)
                    kw["bias"] = b
                    kw["meas_noise"] = nm / 1000.0
                    out += _mk(block, "b%g_n%g_%s" % (b, nm, c),
                               ["const4000", "velsens_e0.005",
                                "velmeas_e0.005"], **kw)
    elif block == "mm6d_freq":
        for f in FREQS:
            out += _mk(block, "f%g_2hz" % f,
                       ["const4000", "const6400", "sched",
                        "velsens_e0.005"],
                       meas_noise=0.0005, bias=0.03, dist="sine",
                       sine_hz=f)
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
    posture = c.get("posture", "p06")
    kvf = float(c.get("kv_factor", 1.0))
    dpf = float(c.get("damp_factor", 1.0))
    return {
        "experiment": block, "name": name, "tag": tag, "seed": seed,
        "posture": posture, "type": type_, "sched_var": cfg["sched_var"],
        "Kp": cfg["kp"], "Kv": (60.0 * kvf if type_ == "2D" else 60.0),
        "kv_scale": (1.0 if type_ == "2D" else kvf),
        "Kout": cfg["spec"]["Kout"], "Kin": cfg["spec"]["Kin"],
        "e0_mm": (cfg["spec"]["e0"] * 1000.0
                  if cfg["sched_var"] == "pos" else ""),
        "e0v": (cfg["spec"]["e0"]
                if cfg["sched_var"] in ("vel_sensed", "vel_meas") else ""),
        "p": cfg["spec"].get("p", 2.0),
        "fc": cfg["spec"].get("sched_fc", 0.0),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("meas_noise", 0.0005) * 1000.0,
        "noise_rot_mrad": 0.5, "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3.0), "T": T, "win": 2.0,
        "mismatch": ("damp" if dpf != 1.0 else ""),
        "mismatch_val": dpf,
    }


def one(task):
    block, name, tag, seed = task
    c = CONDITIONS[block][tag]
    cfg = CONFIGS[name]
    if block.startswith("mm6d"):
        kw = dict(
            mode="S", Kp=cfg["kp"], spec=cfg["spec"], T=T,
            meas_noise=c.get("meas_noise", 0.0005), meas_noise_rot=0.0005,
            seed=seed, delay=c.get("delay", 3.0),
            tau_max=c.get("tau_max", 80.0), bias=c.get("bias", 0.0),
            dist=c.get("dist", "const"), sine_hz=c.get("sine_hz", 2.0),
            win=2.0, sched_var=cfg["sched_var"],
            goal_pos=POSTURES[c.get("posture", "p06")],
            kv_scale=float(c.get("kv_factor", 1.0)),
            mismatch=("damp" if float(c.get("damp_factor", 1.0)) != 1.0
                      else None),
            mismatch_val=float(c.get("damp_factor", 1.0)))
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
                    sched_var=cfg["sched_var"], **extra)
    finally:
        if dpf != 1.0:
            A7.load = _ORIG_LOAD
    row = _common(block, name, tag, seed, cfg, c, "2D")
    row.update({
        "pose_rms_mm": "", "pos_rms_mm": "", "xy_rms_mm": "",
        "z_rms_mm": "", "rot_rms_mrad": "",
        "final_mm": r["final_mm"], "sat_frac": r["sat_frac"],
        "tau_util_max": r["tau_util_max"], "kout_min": r["kout_min"],
        "r_sched_mean": r["r_sched_mean"],
        "g_goal_max": "", "g_start_max": "", "u_slow_max": "",
    })
    # 2D true-position window RMS is `rms_mm`; store in pos_rms_mm too so
    # downstream scripts can use one column.
    row["pos_rms_mm"] = r["rms_mm"]
    row["pose_rms_mm"] = r["rms_mm"]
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
            lines.append("%-18s %-34s n=%d pose=%.4f+/-%.4f"
                         % (key[0], key[1], len(rs), np.mean(v),
                            np.std(v, ddof=1) if len(v) > 1 else 0))
    with open(path, "a", encoding="utf-8") as f:
        f.write("===== %s =====\n" % block)
        f.write("\n".join(lines) + "\n")
    print("appended", path, flush=True)


BLOCKS = ["mm2d_kv", "mm2d_damp", "mm2d_sched", "mm2d_e0v",
          "mm2d_joint", "mm2d_hinoise", "mm6d", "mm6d_noise",
          "mm6d_mnoise", "mm6d_delaytau", "mm6d_velmeas", "mm6d_freq"]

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
            HERE, "experiments", "data", "field_sched_summary13.txt"))
