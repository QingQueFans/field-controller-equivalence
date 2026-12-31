#!/usr/bin/env python3
"""Round-9 CPU experiments (2026-12-30).

Blocks (10 seeds per cell, paired; true-position / pose window RMS):

  guard6d    : 6D saturation mechanism + 6D-aware budget guards.
               Per-joint diagnostics in arm6d_sched.run6d (which joint
               saturates first, unsaturated torque ratio, gravity vs J^T
               share) and three guards: reserve (scale Kp by the worst-joint
               residual budget), perjoint (allocate the residual per-joint
               budget, gravity compensated first), and the 2D velocity guard
               ported to 6D.  tau_max 20..32,40,80; DC/noise/2 Hz.

  schedvar   : scheduling-variable variants in arm_sched7.run4:
               filtered position radius (baseline), filtered |v| (true
               qvel), filtered |v| from finite-differenced noisy position,
               filtered |a|, and a pos+vel combination.  Sweep the variable
               threshold.  DC/noise/2 Hz.

  schedvar_freq : frequency response (0.5..10 Hz) of the baseline vs the
               best velocity / combination variants.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment9.py all
Ten seeds (0-9) per cell. CPU only; no manuscript/submission edits.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arm_sched7 as A7  # noqa: E402
from arm6d_sched import run6d  # noqa: E402
from arm_sched import gauss_spec  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs9.csv")
SEEDS = range(10)
T = 20.0

FIELDS = [
    "experiment", "name", "tag", "sched_var", "Kp", "Kv", "Kout", "Kin",
    "e0_mm", "e0r", "e0v", "p", "fc", "bias", "dist", "sine_hz",
    "noise_mm", "tau_max", "delay", "T", "seed", "win", "guard_mode",
    "vel_guard", "rms_mm", "final_mm", "sat_frac", "tau_rms",
    "tau_util_max", "kout_min", "r_sched_mean", "r_sched_late_mean",
    "pos_rms_mm", "rot_rms_mrad", "pose_rms_mm",
    # 6D mechanism diagnostics
    "g_goal_max", "g_goal_joint", "sat_joint_first", "sat_t_first",
    "sat_ratio_first", "sat_ratio_joint_first", "sat_joint_frac",
    "comp_ratio_bias_max", "comp_ratio_jtf_max",
    "comp_ratio_at_sat_bias", "comp_ratio_at_sat_jtf",
    "guard_min_factor", "u_slow_max",
]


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
GUARD_EXTRA = {"vel_guard": True, "vel_ref": 0.10, "vel_guard_tau": 40.0}


def cfg(spec, kp, mode="S", sched_var="pos", **extra):
    return {"spec": spec, "kp": kp, "mode": mode, "sched_var": sched_var,
            "extra": extra}


CONFIGS = {
    "const2500": cfg(const(2500), 2500),
    "const4000": cfg(const(4000), 4000),
    "const6400": cfg(const(6400), 6400),
    "sched": cfg(sched(), 6400),
    "sched_cap": cfg(sched(), 6400, **CAP_EXTRA),
    "sched_capguard": cfg(sched(), 6400, **dict(CAP_EXTRA, **GUARD_EXTRA)),
    "sched_reserve": cfg(sched(), 6400, guard_mode="reserve",
                         guard_floor=0.05),
    "sched_pj": cfg(sched(), 6400, guard_mode="perjoint"),
    "sched_vel": cfg(sched(), 6400, **GUARD_EXTRA),
    "sched_pj_vel": cfg(sched(), 6400, guard_mode="perjoint",
                        **GUARD_EXTRA),
    "const4000_pj": cfg(const(4000), 4000, guard_mode="perjoint"),
}
VEL_E0 = [0.0004, 0.0005, 0.0006, 0.0008, 0.0010, 0.0015]
VELMEAS_E0 = [0.0006, 0.0010, 0.0020, 0.0050]
ACC_E0 = [0.01, 0.02, 0.05, 0.10, 0.20]
COMBO_E0V = [0.0006, 0.0010, 0.0015]
for e in VEL_E0:
    CONFIGS[f"sched_vel_{e:g}"] = cfg(sched(e0=e), 6400,
                                      sched_var="vel")
for e in VELMEAS_E0:
    CONFIGS[f"sched_velmeas_{e:g}"] = cfg(sched(e0=e), 6400,
                                          sched_var="vel_meas")
for e in ACC_E0:
    CONFIGS[f"sched_acc_{e:g}"] = cfg(sched(e0=e), 6400,
                                      sched_var="acc")
for e in COMBO_E0V:
    CONFIGS[f"sched_combo_{e:g}"] = cfg(
        sched(e0=1.0, e0r=0.0003, e0v=e), 6400, sched_var="combo")
# second (finer) sweep: velocity/acceleration schedule feedback makes the
# branch selection sharp; cover the larger-threshold regime.
VEL_E0_2 = [0.002, 0.0025, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010]
ACC_E0_2 = [0.06, 0.07, 0.08, 0.09]
COMBO_E0V_2 = [0.002, 0.003, 0.004, 0.005, 0.006, 0.008]
VELSENS_E0 = [0.0002, 0.0003, 0.0005, 0.0008, 0.001, 0.0015, 0.002, 0.003, 0.005, 0.008, 0.010, 0.020]
for e in VEL_E0_2:
    CONFIGS[f"sched_vel_{e:g}"] = cfg(sched(e0=e), 6400,
                                      sched_var="vel")
for e in ACC_E0_2:
    CONFIGS[f"sched_acc_{e:g}"] = cfg(sched(e0=e), 6400,
                                      sched_var="acc")
for e in COMBO_E0V_2:
    CONFIGS[f"sched_combo_{e:g}"] = cfg(
        sched(e0=1.0, e0r=0.0003, e0v=e), 6400, sched_var="combo")
for e in VELSENS_E0:
    CONFIGS[f"sched_velsens_{e:g}"] = cfg(sched(e0=e), 6400,
                                          sched_var="vel_sensed")


# ---------------------------------------------------------------- conditions
BASE_CONDS = {
    "dc": {"bias": 0.02, "dist": "const"},
    "noise": {"bias": 0.0, "dist": "const"},
    "2hz": {"bias": 0.03, "dist": "sine"},
}
FREQS = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
GUARD_TAUS = [20.0, 24.0, 26.0, 28.0, 28.5, 29.0, 29.5, 30.0, 32.0,
              40.0, 80.0]
GUARD_METHODS = ["const4000", "sched", "sched_reserve", "sched_pj",
                 "sched_vel", "sched_pj_vel", "sched_cap",
                 "sched_capguard", "const4000_pj"]
SCHEDVAR_METHODS = (["const2500", "const4000", "sched"]
                    + [f"sched_vel_{e:g}" for e in VEL_E0]
                    + [f"sched_velmeas_{e:g}" for e in VELMEAS_E0]
                    + [f"sched_acc_{e:g}" for e in ACC_E0]
                    + [f"sched_combo_{e:g}" for e in COMBO_E0V])
FREQ_METHODS = ["const4000", "sched", "sched_vel_0.0006",
                "sched_combo_0.001"]
SCHEDVAR2_METHODS = ([f"sched_vel_{e:g}" for e in VEL_E0_2]
                     + [f"sched_acc_{e:g}" for e in ACC_E0_2]
                     + [f"sched_combo_{e:g}" for e in COMBO_E0V_2]
                     + [f"sched_velsens_{e:g}" for e in VELSENS_E0])


def _cond(**kw):
    return kw


CONDITIONS = {
    "guard6d": dict(BASE_CONDS),
    "schedvar": dict(BASE_CONDS),
    "schedvar2": dict(BASE_CONDS),
    "schedvar_freq": {},
    "variant_limits": {},
}


def one(task):
    block, name, cond, seed = task
    cf = CONFIGS[name]
    c = dict(CONDITIONS[block][cond])
    row = {
        "experiment": block, "name": name, "tag": cond, "seed": seed, "T": T,
        "sched_var": cf["sched_var"], "Kp": cf["kp"], "Kv": 60.0,
        "Kout": cf["spec"]["Kout"], "Kin": cf["spec"]["Kin"],
        "e0_mm": cf["spec"]["e0"] * 1000.0,
        "e0r": cf["spec"].get("e0r", ""),
        "e0v": cf["spec"].get("e0v", ""),
        "p": cf["spec"].get("p", 2.0),
        "fc": cf["spec"].get("sched_fc", 0.0),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_mm": c.get("noise_mm", 0.5),
        "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3),
        "win": c.get("win", 2.0),
        "guard_mode": cf["extra"].get("guard_mode", "none"),
        "vel_guard": int(bool(cf["extra"].get("vel_guard", False))),
    }
    if block == "guard6d":
        r = run6d(mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
                  meas_noise=0.5 / 1000.0, meas_noise_rot=0.0005,
                  delay=3, seed=seed, bias=c["bias"], dist=c["dist"],
                  sine_hz=c.get("sine_hz", 2.0),
                  tau_max=c.get("tau_max", 80.0), **cf["extra"])
        row.update({
            "rms_mm": r["pos_rms_mm"], "final_mm": r["final_mm"],
            "sat_frac": r["sat_frac"], "tau_rms": r["tau_rms"],
            "tau_util_max": r["tau_util_max"], "kout_min": r["kout_min"],
            "r_sched_mean": r.get("r_sched_mean", ""),
            "pos_rms_mm": r["pos_rms_mm"],
            "rot_rms_mrad": r["rot_rms_mrad"],
            "pose_rms_mm": r["pose_rms_mm"],
            "g_goal_max": r["g_goal_max"], "g_goal_joint": r["g_goal_joint"],
            "sat_joint_first": r["sat_joint_first"],
            "sat_t_first": r["sat_t_first"],
            "sat_ratio_first": r["sat_ratio_first"],
            "sat_ratio_joint_first": str(
                [round(x, 4) for x in r["sat_ratio_joint_first"]]),
            "sat_joint_frac": str(
                [round(x, 4) for x in r["sat_joint_frac"]]),
            "comp_ratio_bias_max": r["comp_ratio_bias_max"],
            "comp_ratio_jtf_max": r["comp_ratio_jtf_max"],
            "comp_ratio_at_sat_bias": r["comp_ratio_at_sat_bias"],
            "comp_ratio_at_sat_jtf": r["comp_ratio_at_sat_jtf"],
            "guard_min_factor": r["guard_min_factor"],
            "u_slow_max": r["u_slow_max"],
        })
        return row

    kw = dict(mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
              meas_noise=c.get("noise_mm", 0.5) / 1000.0, seed=seed,
              delay=c.get("delay", 3), tau_max=c.get("tau_max", 80.0),
              bias=c.get("bias", 0.0), dist=c.get("dist", "const"),
              sine_hz=c.get("sine_hz", 2.0), win=c.get("win", 2.0),
              sched_var=cf["sched_var"])
    kw.update(cf["extra"])
    r = A7.run4(**kw)
    row.update({
        "rms_mm": r["rms_mm"], "final_mm": r.get("final_mm", ""),
        "sat_frac": r.get("sat_frac", ""), "tau_rms": r.get("tau_rms", ""),
        "tau_util_max": r.get("tau_util_max", ""),
        "kout_min": r.get("kout_min", ""),
        "r_sched_mean": r.get("r_sched_mean", ""),
        "r_sched_late_mean": r.get("r_sched_late_mean", ""),
    })
    return row


def tasks_for(block):
    out = []
    if block == "guard6d":
        for n in GUARD_METHODS:
            for tau in GUARD_TAUS:
                for c in list(BASE_CONDS):
                    tag = f"tm{tau:g}_{c}"
                    CONDITIONS["guard6d"][tag] = dict(
                        **BASE_CONDS[c], tau_max=float(tau))
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "schedvar":
        for n in SCHEDVAR_METHODS:
            for c in list(BASE_CONDS):
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "schedvar2":
        for n in SCHEDVAR2_METHODS:
            for c in list(BASE_CONDS):
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "variant_limits":
        for n in ["sched", "const6400", "sched_velsens_0.005"]:
            for d in [10.0, 12.0, 13.0]:
                tag = f"d{d:g}_2hz"
                CONDITIONS[block][tag] = dict(bias=0.03, dist="sine",
                                              sine_hz=2.0, delay=d)
                for s in SEEDS:
                    out.append((block, n, tag, s))
            for tau in [18.0, 20.0, 24.0, 26.0]:
                tag = f"tm{tau:g}_2hz"
                CONDITIONS[block][tag] = dict(bias=0.03, dist="sine",
                                              sine_hz=2.0, tau_max=tau)
                for s in SEEDS:
                    out.append((block, n, tag, s))
    elif block == "schedvar_freq":
        for n in FREQ_METHODS:
            for f in FREQS:
                tag = f"f{f:g}"
                CONDITIONS[block][tag] = dict(bias=0.03, dist="sine",
                                              sine_hz=f)
                for s in SEEDS:
                    out.append((block, n, tag, s))
    return out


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
        col = "pose_rms_mm" if key[0] == "guard6d" else "rms_mm"
        out = []
        for c2 in [col, "sat_frac", "kout_min", "r_sched_mean",
                   "tau_util_max", "u_slow_max", "guard_min_factor"]:
            v = [float(x[c2]) for x in rs
                 if x.get(c2, "") not in ("", None)]
            v = [z for z in v if np.isfinite(z)]
            if v:
                out.append(f"{c2}={np.mean(v):.4f}+/-{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:12s} {key[1]:24s} {key[2]:16s} n={len(rs)} "
                     + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary9.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text[:2500])
    print("wrote", path)


def run_block(block):
    tasks = tasks_for(block)
    print(f"[{block}] {len(tasks)} runs", flush=True)
    with Pool(processes=24) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    old = []
    if os.path.exists(OUT):
        with open(OUT, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["experiment"] != block]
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


BLOCKS = ["schedvar", "schedvar2", "guard6d", "variant_limits", "schedvar_freq"]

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
