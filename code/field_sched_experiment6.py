#!/usr/bin/env python3
"""Round-6 CPU experiments (2026-12-30):

  capfix : velocity-guard / startup-derating fix for the slowcap failure under
           plant damping+friction -30% at tau_max=20; nominal-cost checks.
  kv6    : Kv +/-30% mismatch; attempted schedule-based robustification.
  delay2d: fine 2D delay frontier for const2500/4000/5000/6400, field6400,
           sched (step 1 around the boundary, 10 seeds).
  delay6d: fine 6D delay frontier for the same methods.
  p0     : field-vs-path P0 multi-seed: mixed 2 Hz + colored noise, static
           load, step-on, all on true position.
  stability: linearised delay margin (see field_sched_stability6.py).

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment6.py capfix
    nice -n 19 python field_sched_experiment6.py all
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

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs6.csv")
SEEDS = range(10)
T = 20.0

FIELDS = [
    "experiment", "name", "tag", "type", "mode", "Kp", "Kv", "Kout", "Kin",
    "e0_mm", "p", "fc", "sched_filter", "bias", "dist", "noise_mm",
    "noise_tau", "pload", "tau_max", "delay", "T", "seed", "t_step",
    "rec_from", "mismatch", "mismatch_val",
    "final_mm", "rms_mm", "mean_mm", "max_mm", "gate_frac", "rec_max_mm",
    "rec_rms_mm", "settle_s", "sat_frac", "tau_rms", "tau_util_max",
    "kout_min", "fc_mean", "fc_min", "u_slow_max", "sat_latch",
    "sat_latch_t", "sat_latch_frac_max", "damp_latch", "d_est",
    "d_est_latch", "m_est", "b_est", "kp_bound", "pos_rms_mm",
    "rot_rms_mrad", "pose_rms_mm",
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


def cfg(spec, kp, mode="S", **extra):
    return {"spec": spec, "kp": kp, "mode": mode, "extra": extra}


CONFIGS = {
    "const2500": cfg(const(2500), 2500),
    "const4000": cfg(const(4000), 4000),
    "const5000": cfg(const(5000), 5000),
    "const6400": cfg(const(6400), 6400),
    "const6640": cfg(const(6640), 6640),
    "field6400": cfg(dict(field_spec(6400, 60), sched_fc=0.0,
                          sched_filter="none"), 6400, mode="F"),
    "sched": cfg(sched(), 6400),
    # saturation-aware variants (cap8 is the round-4 baseline)
    "sched_cap": cfg(sched(), 6400, **CAP_EXTRA),
    "sched_cap_vel03": cfg(sched(), 6400, vel_guard=True, vel_ref=0.03,
                           **CAP_EXTRA),
    "sched_cap_vel10": cfg(sched(), 6400, vel_guard=True, vel_ref=0.10,
                           **CAP_EXTRA),
    "sched_cap_soft2": cfg(sched(), 6400, soft_kp=1000.0, soft_T=2.0,
                           **CAP_EXTRA),
    "sched_cap_vel10_tm20": cfg(sched(), 6400, vel_guard=True,
                                vel_ref=0.10, vel_guard_tau=20.0,
                                **CAP_EXTRA),
    "sched_cap_dampid": cfg(
        sched(), 6400, damp_guard=True, damp_b_thresh=60.0,
        damp_kout=1000.0, damp_sat_thresh=0.8, delay_mode="phase",
        phase_est="joint", phase_latch_delay=True, phase_latch_window=0.3,
        phase_start=0.2, phase_win=0.3, phase_update=0.02,
        phase_max_lag=8, phase_latch_mb=True, phase_delay_thresh=100.0,
        phase_pm=0.1, phase_pm_ident=0.35, phase_ident_end=0.7,
        **CAP_EXTRA),
    # Kv-mismatch attempts
    "sched_e020": cfg(sched(e0=0.0002), 6400),
    "sched_vel10": cfg(sched(), 6400, vel_guard=True, vel_ref=0.10),
    "sched_boost18": cfg(sched(), 6400, kv_boost=18.0),
}

# ---------------------------------------------------------------- blocks
def _cond(**kw):
    return kw


CAP_CONDS = {
    # nominal damping (tau_max checks)
    "n_tm20_dc": _cond(bias=0.02, dist="const", tau_max=20.0),
    "n_tm20_noise": _cond(bias=0.0, dist="const", tau_max=20.0),
    "n_tm20_2hz": _cond(bias=0.03, dist="sine", tau_max=20.0),
    "n_tm24_dc": _cond(bias=0.02, dist="const", tau_max=24.0),
    "n_tm24_noise": _cond(bias=0.0, dist="const", tau_max=24.0),
    "n_tm24_2hz": _cond(bias=0.03, dist="sine", tau_max=24.0),
    "n_tm40_noise": _cond(bias=0.0, dist="const", tau_max=40.0),
    "n_tm40_2hz": _cond(bias=0.03, dist="sine", tau_max=40.0),
    "n_tm80_noise": _cond(bias=0.0, dist="const", tau_max=80.0),
    "n_tm80_2hz": _cond(bias=0.03, dist="sine", tau_max=80.0),
    # plant damping/friction -30%
    "d_tm20_dc": _cond(bias=0.02, dist="const", tau_max=20.0,
                       mismatch=("damp", 0.7)),
    "d_tm20_noise": _cond(bias=0.0, dist="const", tau_max=20.0,
                          mismatch=("damp", 0.7)),
    "d_tm20_2hz": _cond(bias=0.03, dist="sine", tau_max=20.0,
                        mismatch=("damp", 0.7)),
    "d_tm24_noise": _cond(bias=0.0, dist="const", tau_max=24.0,
                          mismatch=("damp", 0.7)),
    "d_tm24_2hz": _cond(bias=0.03, dist="sine", tau_max=24.0,
                        mismatch=("damp", 0.7)),
    "d_tm80_noise": _cond(bias=0.0, dist="const", tau_max=80.0,
                          mismatch=("damp", 0.7)),
}

KV_CONDS = {
    "kv_low_dc": _cond(bias=0.02, dist="const", Kv=60.0 * 0.7),
    "kv_low_noise": _cond(bias=0.0, dist="const", Kv=60.0 * 0.7),
    "kv_low_2hz": _cond(bias=0.03, dist="sine", Kv=60.0 * 0.7),
    "kv_high_dc": _cond(bias=0.02, dist="const", Kv=60.0 * 1.3),
    "kv_high_noise": _cond(bias=0.0, dist="const", Kv=60.0 * 1.3),
    "kv_high_2hz": _cond(bias=0.03, dist="sine", Kv=60.0 * 1.3),
}

P0_CONDS = {
    "mixed2ms": _cond(bias=0.03, dist="sine", noise_tau=0.002),
    "mixed20ms": _cond(bias=0.03, dist="sine", noise_tau=0.02),
    "mixed200ms": _cond(bias=0.03, dist="sine", noise_tau=0.2),
    "colored20ms": _cond(bias=0.0, dist="const", noise_tau=0.02),
    "load5": _cond(bias=0.0, dist="const", pload=5.0),
    "load10": _cond(bias=0.0, dist="const", pload=10.0),
    "load20": _cond(bias=0.0, dist="const", pload=20.0),
    "step_on": _cond(bias=0.03, dist="step", t_step=10.0, rec_from=10.0,
                     settle_band=0.0005),
}

DELAY2D = {
    "const2500": list(range(20, 38)),
    "const4000": list(range(20, 27)),
    "const5000": list(range(14, 19)),
    "const6400": list(range(10, 14)),
    "field6400": list(range(10, 14)),
    "sched": list(range(11, 15)),
}
DELAY6D = {
    "const2500": [20, 21, 22, 23, 24],
    "const4000": [14, 15, 16],
    "const5000": [11, 12, 13],
    "const6400": [9, 10, 11],
    "field6400": [9, 10],
    "sched": [10, 11],
}

_ORIG_LOAD = A5.load


def _load_mismatch(kind, val):
    def loader(e_mm=0.0, pillars=()):
        m, d = _ORIG_LOAD(e_mm, pillars)
        if kind == "inertia":
            m.body_inertia[:] *= val
        elif kind == "damp":
            m.dof_damping[:] *= val
            m.dof_frictionloss[:] *= val
        return m, d
    return loader


def _row(block, name, cond, seed, c, cf):
    r = {
        "experiment": block, "name": name, "tag": cond, "seed": seed, "T": T,
        "noise_mm": 0.5, "t_step": c.get("t_step", ""),
        "rec_from": c.get("rec_from", ""),
        "mismatch": c.get("mismatch", ("none", 1.0))[0],
        "mismatch_val": c.get("mismatch", ("none", 1.0))[1],
        "mode": cf["mode"], "Kp": cf["kp"],
        "Kout": cf["spec"]["Kout"], "Kin": cf["spec"]["Kin"],
        "e0_mm": cf["spec"]["e0"] * 1000.0, "p": cf["spec"].get("p", 2.0),
        "fc": cf["spec"].get("sched_fc", 0.0),
        "sched_filter": cf["spec"].get("sched_filter", ""),
        "bias": c.get("bias", 0.0), "dist": c.get("dist", "const"),
        "noise_tau": c.get("noise_tau", 0.0),
        "pload": c.get("pload", 0.0),
        "tau_max": c.get("tau_max", 80.0),
        "delay": c.get("delay", 3),
    }
    return r


def one(task):
    block, name, cond, seed = task
    cf = CONFIGS[name]
    c = dict(CONDITIONS[block][cond])
    mis = c.pop("mismatch", ("none", 1.0))
    row = _row(block, name, cond, seed, {**c, "mismatch": mis}, cf)
    if mis[0] != "none":
        A5.load = _load_mismatch(mis[0], mis[1])
    try:
        if block == "delay6d":
            r = run6d(mode="S", Kp=cf["kp"], spec=cf["spec"], T=T,
                      meas_noise=0.0005, meas_noise_rot=0.0005,
                      delay=c["delay"], seed=seed, bias=c["bias"],
                      dist=c["dist"], sched_rot=False)
            row["type"] = "6D"
            row["mode"] = "S6"
            row.update({
                "Kv": 60.0, "tau_max": 80.0, "delay": c["delay"],
                "bias": c["bias"], "dist": c["dist"],
                "final_mm": r["final_mm"],
                "rms_mm": r["pos_rms_mm"],
                "pos_rms_mm": r["pos_rms_mm"],
                "rot_rms_mrad": r["rot_rms_mrad"],
                "pose_rms_mm": r["pose_rms_mm"],
                "tau_rms": r["tau_rms"],
                "kout_min": r["kout_min"],
            })
            for k in ("sat_frac", "local_kp_min"):
                if k in r:
                    row[k] = r[k]
        else:
            kw = dict(mode=cf["mode"], Kp=cf["kp"], spec=cf["spec"], T=T,
                      meas_noise=0.0005, seed=seed,
                      delay=c.get("delay", 3),
                      tau_max=c.get("tau_max", 80.0),
                      bias=c.get("bias", 0.0),
                      dist=c.get("dist", "const"),
                      noise_tau=c.get("noise_tau", 0.0),
                      pload=c.get("pload", 0.0),
                      t_step=c.get("t_step", 10.0),
                      rec_from=c.get("rec_from"),
                      settle_band=c.get("settle_band", 0.0005))
            kw.update(cf["extra"])
            kw.update({k: c[k] for k in ("Kv",) if k in c})
            r = A5.run4(**kw)
            row["type"] = "S"
            row["Kv"] = kw.get("Kv", 60.0)
            for k in ("final_mm", "rms_mm", "mean_mm", "max_mm",
                      "gate_frac", "rec_max_mm", "rec_rms_mm", "settle_s",
                      "sat_frac", "tau_rms", "tau_util_max", "kout_min",
                      "fc_mean", "fc_min", "u_slow_max", "sat_latch",
                      "sat_latch_t", "sat_latch_frac_max", "damp_latch",
                      "d_est", "d_est_latch", "m_est", "b_est", "kp_bound"):
                row[k] = r.get(k, "")
    finally:
        A5.load = _ORIG_LOAD
    return row


CONDITIONS = {
    "capfix": CAP_CONDS,
    "capgate": CAP_CONDS,
    "kv6": KV_CONDS,
    "p0": P0_CONDS,
}


def tasks_for(block):
    out = []
    if block == "capfix":
        names = ["sched_cap", "sched_cap_vel03", "sched_cap_vel10",
                 "sched_cap_soft2", "sched_cap_dampid"]
        for n in names:
            for c in CAP_CONDS:
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "capgate":
        for n in ["sched_cap_vel10_tm20"]:
            for c in CAP_CONDS:
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "kv6":
        names = ["const4000", "const5000", "const6400", "sched",
                 "sched_e020", "sched_vel10", "sched_boost18"]
        for n in names:
            for c in KV_CONDS:
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "p0":
        names = ["field6400", "const6640", "const6400", "sched",
                 "sched_cap_vel10"]
        for n in names:
            for c in P0_CONDS:
                for s in SEEDS:
                    out.append((block, n, c, s))
    elif block == "delay2d":
        for n, ds in DELAY2D.items():
            for d in ds:
                CONDITIONS.setdefault("delay2d", {})[f"d{d}"] = dict(
                    bias=0.03, dist="sine", delay=d)
                for s in SEEDS:
                    out.append((block, n, f"d{d}", s))
    elif block == "delay6d":
        for n, ds in DELAY6D.items():
            for d in ds:
                CONDITIONS.setdefault("delay6d", {})[f"d{d}"] = dict(
                    bias=0.03, dist="sine", delay=d)
                for s in SEEDS:
                    out.append((block, n, f"d{d}", s))
    return out


def run_block(block):
    tasks = tasks_for(block)
    print(f"[{block}] {len(tasks)} runs", flush=True)
    with Pool(processes=16) as pool:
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
        key = (r["experiment"], r["name"], r["tag"], r["mismatch"])
        groups.setdefault(key, []).append(r)
    lines = []
    for key in sorted(groups):
        rs = groups[key]
        out = []
        for col in ["rms_mm", "pose_rms_mm", "rec_max_mm", "sat_frac",
                    "kout_min", "u_slow_max", "sat_latch", "p"]:
            v = [float(x[col]) for x in rs
                 if x.get(col, "") not in ("", None)]
            v = [z for z in v if np.isfinite(z)]
            if v:
                out.append(f"{col}={np.mean(v):.4f}+/-{np.std(v, ddof=1):.4f}")
        lines.append(f"{key[0]:8s} {key[1]:18s} {key[2]:14s} "
                     f"{key[3]:10s} n={len(rs)} " + " ".join(out))
    text = "\n".join(lines)
    path = os.path.join(os.path.dirname(OUT), "field_sched_summary6.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print("wrote", path)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summarize":
        summarize()
    elif arg == "all":
        for b in ["capfix", "kv6", "delay2d", "delay6d", "p0"]:
            run_block(b)
            summarize()
    else:
        run_block(arg)
        summarize()
