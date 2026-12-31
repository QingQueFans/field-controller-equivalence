#!/usr/bin/env python3
"""Round-8 CPU experiments (2026-12-30).

Blocks (10 seeds per cell, paired; true-position / pose window RMS):
  sat6d    : 6D saturation boundary.  Port the slowcap + velocity guard to
             arm6d_sched.run6d, then scan tau_max 16..32 + 36/40 for
             const4000 / const6400 / sched / sched_cap / sched_capguard.
  damp6d   : 6D plant damping+friction -30% at tau_max=20 and 30 (cap/guard).
  jointsat : 2D joint delay x saturation grid.  const4000 / sched /
             sched_cap / sched_capguard, delay 3/6/10, tau_max 18/20/24/40,
             DC / noise / 2 Hz.
  e0fine   : e0 0.20..0.50 step 0.05 at fc=5, Kin=400, Kout=6400 (plus
             const4000 reference).
  noisehigh: white-noise amplitude 2..5 mm (does the advantage come back?).
  freq10   : fine frequency map around the 10 Hz window (9..12 Hz).
  gcurve10 : fixed-gain curve at 10 Hz for the equivalent-gain inversion.
  phase10  : 10 Hz disturbance phase scan (0..315 deg) -> phase sensitivity.
  fc10     : scheduling-filter bandwidth at 10 Hz -> low-gain-branch test.
  win10    : measurement window length at 10 Hz -> window/aliasing test.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment8.py all
Ten seeds (0-9) per cell. CPU only; no manuscript/submission edits.
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arm_sched5 as A5  # noqa: E402
from arm6d_sched import run6d  # noqa: E402
from arm_sched import field_spec, gauss_spec  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs8.csv")
SEEDS = range(10)
T = 20.0
FAIL_MM = 5.0

FIELDS = [
    "experiment", "name", "tag", "type", "mode", "Kp", "Kv", "Kout", "Kin",
    "e0_mm", "p", "fc", "sched_filter", "bias", "dist", "sine_hz",
    "noise_mm", "noise_tau", "pload", "tau_max", "delay", "T", "seed",
    "t_step", "rec_from", "mismatch", "mismatch_val", "win",
    "final_mm", "rms_mm", "mean_mm", "max_mm", "gate_frac", "rec_max_mm",
    "rec_rms_mm", "settle_s", "sat_frac", "tau_rms", "tau_util_max",
    "kout_min", "fc_mean", "fc_min", "u_slow_max", "sat_latch",
    "sat_latch_t", "sat_latch_frac_max", "damp_latch", "d_est",
    "d_est_latch", "m_est", "b_est", "kp_bound", "pos_rms_mm",
    "rot_rms_mrad", "pose_rms_mm", "r_sched_mean", "r_sched_min",
    "r_sched_max", "r_sched_frac_below_e0", "r_sched_late_mean",
    "fail_t", "growth_rate", "trace_win",
]


# ---------------------------------------------------------------- specs
def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


def sched(kout=6400, kin=400, e0=0.0003, fc=5.0, p=2.0):
    sp = dict(gauss_spec(kout, kin, e0))
    sp["p"] = p
    sp["sched_fc"] = fc
    sp["sched_filter"] = "lpf1"
    return sp


CAP_EXTRA = {"tau_mode": "slowcap", "tau_u0": 0.8, "tau_floor": 0.2,
             "sat_fc": 1.0, "sat_start": 0.5}
GUARD_EXTRA = {"vel_guard": True, "vel_ref": 0.10, "vel_guard_tau": 20.0}


def cfg(spec, kp, mode="S", **extra):
    return {"spec": spec, "kp": kp, "mode": mode, "extra": extra}


CONFIGS = {
    "const4000": cfg(const(4000), 4000),
    "const6400": cfg(const(6400), 6400),
    "sched": cfg(sched(), 6400),
    "sched_cap": cfg(sched(), 6400, **CAP_EXTRA),
    "sched_capguard": cfg(sched(), 6400, **dict(CAP_EXTRA, **GUARD_EXTRA)),
}
E0_VALUES = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
for e0 in E0_VALUES:
    CONFIGS[f"sched_e0_{e0:.2f}"] = cfg(sched(e0=e0 / 1000.0), 6400)
FC10_VALUES = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
for fc in FC10_VALUES:
    CONFIGS[f"sched_fc_{fc:g}"] = cfg(sched(fc=fc), 6400)
GCURVE10_KPS = [400, 600, 800, 1000, 1200, 1500, 1800, 2200, 2500, 2600,
                3000, 3500, 4000, 5000, 6400, 8000]
for kp in GCURVE10_KPS:
    CONFIGS[f"const{kp}"] = cfg(const(kp), kp)


# ---------------------------------------------------------------- conditions
def _cond(**kw):
    return kw


BASE_CONDS = {
    "dc": _cond(bias=0.02, dist="const"),
    "noise": _cond(bias=0.0, dist="const"),
    "2hz": _cond(bias=0.03, dist="sine"),
}
SAT_CONDS = dict(BASE_CONDS)
JOINT_CONDS = dict(BASE_CONDS)
FREQS10 = [9.0, 9.5, 9.75, 10.0, 10.25, 10.5, 11.0, 12.0]
NOISE_HIGH = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
PHASES10 = [round(k * np.pi / 4.0, 6) for k in range(8)]
WIN10 = [0.5, 1.0, 2.0, 4.0]


def one(task):
    block, name, cond, seed = task
    cf = CONFIGS[name]
    c = dict(CONDITIONS[block][cond])
    mism = c.get("mismatch", ("none", 1.0))
    row = {
        "experiment": block, "name": name, "tag": cond, "seed": seed, "T": T,
        "noise_mm": c.get("noise_mm", 0.5),
        "t_step": c.get("t_step", ""),
        "rec_from": c.get("rec_from", ""),
        "mismatch": mism[0], "mismatch_val": mism[1],
        "mode": cf["mode"], "Kp": cf["kp"],
        "Kout": cf["spec"]["Kout"], "Kin": cf["spec"]["Kin"],
        "e0_mm": cf["spec"]["e0"] * 1000.0,
        "p": cf["spec"].get("p", 2.0),
        "fc": cf["spec"].get("sched_fc", 0.0),
        "sched_filter": cf["spec"].get("sched_filter", ""),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "sine_hz": c.get("sine_hz", 2.0),
        "noise_tau": c.get("noise_tau", 0.0),
        "pload": c.get("pload", 0.0),
        "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3),
        "trace_win": c.get("trace_win", 0.0),
        "win": c.get("win", 2.0),
    }
    if block in ("sat6d", "damp6d"):
        r = run6d(mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
                  meas_noise=c.get("noise_mm", 0.5) / 1000.0,
                  meas_noise_rot=0.0005,
                  delay=c.get("delay", 3), seed=seed, bias=c["bias"],
                  dist=c["dist"], sched_rot=False,
                  sine_hz=c.get("sine_hz", 2.0),
                  sine_phase=c.get("sine_phase", 0.0),
                  tau_max=c.get("tau_max", 80.0),
                  mismatch=mism[0], mismatch_val=mism[1],
                  trace_win=c.get("trace_win", 0.0), **cf["extra"])
        row.update({
            "type": "6D", "mode": "S6", "Kv": 60.0,
            "final_mm": r["final_mm"],
            "rms_mm": r["pos_rms_mm"], "pos_rms_mm": r["pos_rms_mm"],
            "rot_rms_mrad": r["rot_rms_mrad"],
            "pose_rms_mm": r["pose_rms_mm"],
            "sat_frac": r["sat_frac"], "tau_rms": r["tau_rms"],
            "tau_util_max": r.get("tau_util_max", ""),
            "u_slow_max": r.get("u_slow_max", ""),
            "kout_min": r["kout_min"],
            "r_sched_mean": r.get("r_sched_mean", ""),
        })
        return row

    kw = dict(mode=cf["mode"], Kp=cf["kp"], spec=cf["spec"], T=T,
              meas_noise=c.get("noise_mm", 0.5) / 1000.0, seed=seed,
              delay=c.get("delay", 3),
              tau_max=c.get("tau_max", 80.0),
              bias=c.get("bias", 0.0),
              dist=c.get("dist", "const"),
              sine_hz=c.get("sine_hz", 2.0),
              sine_phase=c.get("sine_phase", 0.0),
              noise_tau=c.get("noise_tau", 0.0),
              pload=c.get("pload", 0.0),
              trace_win=c.get("trace_win", 0.0),
              t_step=c.get("t_step", 10.0),
              rec_from=c.get("rec_from"),
              win=c.get("win", 2.0),
              settle_band=c.get("settle_band", 0.0005))
    kw.update(cf["extra"])
    r = A5.run4(**kw)
    row["type"] = "S"
    row["Kv"] = kw.get("Kv", 60.0)
    for k in ("final_mm", "rms_mm", "mean_mm", "max_mm",
              "gate_frac", "rec_max_mm", "rec_rms_mm", "settle_s",
              "sat_frac", "tau_rms", "tau_util_max", "kout_min",
              "fc_mean", "fc_min", "u_slow_max", "sat_latch",
              "sat_latch_t", "sat_latch_frac_max", "damp_latch",
              "d_est", "d_est_latch", "m_est", "b_est", "kp_bound",
              "r_sched_mean", "r_sched_min", "r_sched_max",
              "r_sched_frac_below_e0", "r_sched_late_mean"):
        row[k] = r.get(k, "")
    return row


CONDITIONS = {
    "sat6d": dict(SAT_CONDS),
    "damp6d": dict(SAT_CONDS),
    "jointsat": dict(JOINT_CONDS),
    "jointsat_ext": {},
    "e0fine": dict(BASE_CONDS),
    "noisehigh": dict(BASE_CONDS),
    "freq10": {},
    "gcurve10": {},
    "phase10": {},
    "fc10": {},
    "win10": {},
}


def tasks_for(block):
    out = []
    if block == "sat6d":
        taus = list(range(16, 33)) + [36, 40]
        for n in ["const4000", "const6400", "sched", "sched_cap",
                  "sched_capguard"]:
            for tau in taus:
                for c in list(SAT_CONDS):
                    CONDITIONS["sat6d"][f"tm{tau}_{c}"] = dict(
                        **SAT_CONDS[c], tau_max=float(tau))
                    for s in SEEDS:
                        out.append((block, n, f"tm{tau}_{c}", s))
    elif block == "damp6d":
        for n in ["const4000", "sched", "sched_cap", "sched_capguard"]:
            for tau in (20, 30):
                for c in list(SAT_CONDS):
                    CONDITIONS["damp6d"][f"tm{tau}_{c}_damp"] = dict(
                        **SAT_CONDS[c], tau_max=float(tau),
                        mismatch=("damp", 0.7))
                    for s in SEEDS:
                        out.append((block, n, f"tm{tau}_{c}_damp", s))
    elif block == "jointsat":
        for n in ["const4000", "sched", "sched_cap", "sched_capguard"]:
            for d in (3, 6, 10):
                for tau in (18, 20, 24, 40):
                    for c in list(JOINT_CONDS):
                        tag = f"d{d}_tm{tau}_{c}"
                        CONDITIONS["jointsat"][tag] = dict(
                            **JOINT_CONDS[c], delay=float(d),
                            tau_max=float(tau))
                        for s in SEEDS:
                            out.append((block, n, tag, s))
    elif block == "jointsat_ext":
        combos = [("const4000", 24), ("const4000", 40), ("sched", 40),
                  ("sched_cap", 20), ("sched_capguard", 18),
                  ("sched_capguard", 20)]
        for n, tau in combos:
            for d in (12, 14, 16, 18, 20, 22, 24, 26, 28, 30):
                tag = f"d{d}_tm{tau}_2hz"
                CONDITIONS["jointsat_ext"][tag] = dict(
                    bias=0.03, dist="sine", delay=float(d),
                    tau_max=float(tau))
                for s in SEEDS:
                    out.append((block, n, tag, s))
    elif block == "e0fine":
        for n in [f"sched_e0_{e0:.2f}" for e0 in E0_VALUES] + ["const4000"]:
            for c in list(BASE_CONDS):
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "noisehigh":
        for n in ["sched", "const4000", "const6400"]:
            for lvl in NOISE_HIGH:
                for c in list(BASE_CONDS):
                    tag = f"n{lvl:g}_{c}"
                    CONDITIONS["noisehigh"][tag] = dict(
                        **BASE_CONDS[c], noise_mm=lvl)
                    for s in SEEDS:
                        out.append((block, n, tag, s))
    elif block == "freq10":
        for n in ["sched", "const4000", "const6400"]:
            for f in FREQS10:
                tag = f"f{f:g}"
                CONDITIONS["freq10"][tag] = dict(
                    bias=0.03, dist="sine", sine_hz=f)
                for s in SEEDS:
                    out.append((block, n, tag, s))
    elif block == "gcurve10":
        for kp in GCURVE10_KPS:
            for s in SEEDS:
                out.append((block, f"const{kp}", "f10", s))
        CONDITIONS["gcurve10"]["f10"] = dict(
            bias=0.03, dist="sine", sine_hz=10.0)
    elif block == "phase10":
        for n in ["sched", "const4000", "const6400"]:
            for phase in PHASES10:
                tag = f"ph{int(round(phase * 180 / np.pi))}"
                CONDITIONS["phase10"][tag] = dict(
                    bias=0.03, dist="sine", sine_hz=10.0,
                    sine_phase=phase)
                for s in SEEDS:
                    out.append((block, n, tag, s))
    elif block == "fc10":
        for fc in FC10_VALUES:
            for s in SEEDS:
                out.append((block, f"sched_fc_{fc:g}", "f10", s))
        CONDITIONS["fc10"]["f10"] = dict(
            bias=0.03, dist="sine", sine_hz=10.0)
    elif block == "win10":
        for n in ["sched", "const4000", "const6400"]:
            for w in WIN10:
                tag = f"w{w:g}"
                CONDITIONS["win10"][tag] = dict(
                    bias=0.03, dist="sine", sine_hz=10.0, win=float(w))
                for s in SEEDS:
                    out.append((block, n, tag, s))
    return out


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


def summarize():
    if not os.path.exists(OUT):
        print("no CSV")
        return
    with open(OUT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = (r["experiment"], r["name"], r["tag"])
        groups.setdefault(key, []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        out = []
        for col in ["rms_mm", "pose_rms_mm", "sat_frac", "kout_min",
                    "r_sched_mean", "tau_util_max", "u_slow_max"]:
            v = [float(x[col]) for x in rs
                 if x.get(col, "") not in ("", None)]
            v = [z for z in v if np.isfinite(z)]
            if v:
                out.append(f"{col}={np.mean(v):.4f}+/-"
                           f"{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:10s} {key[1]:22s} {key[2]:18s} "
                     f"n={len(rs)} " + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary8.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text[:3000])
    print("wrote", path)


BLOCKS = ["sat6d", "damp6d", "jointsat", "jointsat_ext", "e0fine",
          "noisehigh", "freq10", "gcurve10", "phase10", "fc10", "win10"]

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
