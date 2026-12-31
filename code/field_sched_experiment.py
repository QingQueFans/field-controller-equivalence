#!/usr/bin/env python3
"""Reproduce the field-schedule iteration results (FIELD_SCHED_ITERATION.md).

Writes experiments/data/field_sched_runs.csv with one row per run.
Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python field_sched_experiment.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arm_sched import field_spec, gauss_spec, run  # noqa: E402

OUT = os.path.join(HERE, "experiments", "data", "field_sched_runs.csv")
SEEDS = range(5)
T = 20.0


def const(kp):
    return {"type": "const", "Kout": kp, "Kin": kp, "e0": 0.0005}


CONFIGS = [
    ("const2500", "const", const(2500), 2500, 0.0),
    ("const3000", "const", const(3000), 3000, 0.0),
    ("const3500", "const", const(3500), 3500, 0.0),
    ("const4000", "const", const(4000), 4000, 0.0),
    ("const5000", "const", const(5000), 5000, 0.0),
    ("const6400", "const", const(6400), 6400, 0.0),
    ("sched6400-400-e0.3-fc5", "sched", dict(gauss_spec(6400, 400, 0.0003), sched_fc=5), 6400, 5.0),
    ("sched6400-800-e0.25-fc5", "sched", dict(gauss_spec(6400, 800, 0.00025), sched_fc=5), 6400, 5.0),
    ("sched6400-1600-e0.3-fc5", "sched", dict(gauss_spec(6400, 1600, 0.0003), sched_fc=5), 6400, 5.0),
    ("sched5000-800-e0.2-fc5", "sched", dict(gauss_spec(5000, 800, 0.0002), sched_fc=5), 5000, 5.0),
    ("sched5000-400-e0.3-fc5", "sched", dict(gauss_spec(5000, 400, 0.0003), sched_fc=5), 5000, 5.0),
    ("sched4000-400-e0.3-fc5", "sched", dict(gauss_spec(4000, 400, 0.0003), sched_fc=5), 4000, 5.0),
]

# (label, bias, dist)
CONDITIONS = [("2hz", 0.03, "sine"), ("noise", 0.0, "const"),
              ("dc", 0.02, "const")]


def add(rows, experiment, name, typ, spec, kout, fc, bias, dist, noise,
        delay, T, seed, Kp=None, rp=None, tag=""):
    m = run("S", Kp=kout, spec=spec, bias=bias, dist=dist, T=T,
            meas_noise=noise, delay=delay, seed=seed)
    rows.append(dict(experiment=experiment, name=name, type=typ,
                     Kp="" if Kp is None else Kp,
                     Kout=spec.get("Kout", ""), Kin=spec.get("Kin", ""),
                     e0_mm="" if spec.get("e0") is None else spec["e0"] * 1000,
                     fc=fc, bias=bias, dist=dist, noise_mm=noise * 1000,
                     delay=delay, T=T, seed=seed, tag=tag,
                     final_mm=round(m["final_mm"], 6),
                     rms_mm=round(m["rms_mm"], 6),
                     mean_mm=round(m["mean_mm"], 6),
                     max_mm=round(m["max_mm"], 6),
                     gate_frac=round(m["gate_frac"], 4)))


def main():
    rows = []
    for name, typ, spec, kout, fc in CONFIGS:
        for cond, bias, dist in CONDITIONS:
            for s in SEEDS:
                add(rows, "core", name, typ, spec, kout, fc, bias, dist,
                    0.0005, 3, T, s)
    # Field is the same mode F, not S; add field rows for the core comparison.
    for kp in [2500, 3000, 3500, 4000, 5000, 6400]:
        for cond, bias, dist in CONDITIONS:
            for s in SEEDS:
                m = run("F", Kp=kp, bias=bias, dist=dist, T=T,
                        meas_noise=0.0005, delay=3, seed=s)
                rows.append(dict(experiment="core", name=f"field{kp}",
                                 type="field", Kp=kp, Kout=kp + 240,
                                 Kin=kp + 600, e0_mm=0.5, fc="", bias=bias,
                                 dist=dist, noise_mm=0.5, delay=3, T=T,
                                 seed=s, tag="", final_mm=round(m["final_mm"], 6),
                                 rms_mm=round(m["rms_mm"], 6),
                                 mean_mm=round(m["mean_mm"], 6),
                                 max_mm=round(m["max_mm"], 6),
                                 gate_frac=round(m["gate_frac"], 4)))

    # High-gain boundary: field@Kp vs constant PD at Kp+240 and Kp+600.
    for kp in [10000, 12800, 16000, 20000, 24000]:
        for s in range(3):
            for label, kp_use, typ, spec in [
                ("field", kp, "field", None),
                ("const-out", kp + 240, "const", const(kp + 240)),
                ("const-in", kp + 600, "const", const(kp + 600)),
            ]:
                if typ == "field":
                    m = run("F", Kp=kp, bias=0.03, T=10, meas_noise=0.0005,
                            delay=3, seed=s)
                else:
                    m = run("S", Kp=kp_use, spec=spec, bias=0.03, T=10,
                            meas_noise=0.0005, delay=3, seed=s)
                rows.append(dict(experiment="gain_boundary",
                                 name=f"{label}@{kp_use}", type=typ, Kp=kp_use,
                                 Kout=kp_use + 240, Kin=kp_use + 600,
                                 e0_mm=0.5, fc="", bias=0.03, dist="const",
                                 noise_mm=0.5, delay=3, T=10, seed=s,
                                 tag="", final_mm=round(m["final_mm"], 6),
                                 rms_mm=round(m["rms_mm"], 6),
                                 mean_mm=round(m["mean_mm"], 6),
                                 max_mm=round(m["max_mm"], 6),
                                 gate_frac=round(m["gate_frac"], 4)))

    # Pocket observability: noise sweep at Kp=1600, bias 0.005.
    for noise in [0.0, 0.0001, 0.0003, 0.0005]:
        for s in range(3):
            for label, kp_use, typ in [("field", 1600, "field"),
                                       ("const-out", 1840, "const"),
                                       ("const-in", 2200, "const")]:
                if typ == "field":
                    m = run("F", Kp=1600, bias=0.005, T=20,
                            meas_noise=noise, delay=3, seed=s)
                else:
                    m = run("S", Kp=kp_use, spec=const(kp_use), bias=0.005,
                            T=20, meas_noise=noise, delay=3, seed=s)
                rows.append(dict(experiment="pocket", name=label, type=typ,
                                 Kp=kp_use, Kout=kp_use + 240,
                                 Kin=kp_use + 600, e0_mm=0.5, fc="",
                                 bias=0.005, dist="const", noise_mm=noise * 1000,
                                 delay=3, T=20, seed=s, tag="",
                                 final_mm=round(m["final_mm"], 6),
                                 rms_mm=round(m["rms_mm"], 6),
                                 mean_mm=round(m["mean_mm"], 6),
                                 max_mm=round(m["max_mm"], 6),
                                 gate_frac=round(m["gate_frac"], 4)))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
