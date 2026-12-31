#!/usr/bin/env python3
"""Round-20 analysis: per-condition oracle gap, two-feature schedule,
6D colored-boundary diagnostics, and paper-claim checks.

Reads experiments/data/field_sched_runs20.csv (round 19) and
field_sched_runs21.csv (round 20).  Writes
experiments/data/field_sched_analysis20.txt.
"""
import collections
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "experiments", "data")
OUT = os.path.join(D, "field_sched_analysis20.txt")


def load(fn):
    import csv
    with open(os.path.join(D, fn), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


R19 = load("field_sched_runs20.csv")
R20 = load("field_sched_runs21.csv")
BOTH = R19 + R20


def mean(rows, key="pose_rms_mm"):
    return float(np.mean([float(r[key]) for r in rows]))


def match(rows, block=None, tag=None, name=None, type_=None):
    out = rows
    if block is not None:
        out = [r for r in out if r["experiment"] == block]
    if tag is not None:
        out = [r for r in out if r["tag"] == tag]
    if name is not None:
        out = [r for r in out if r["name"] == name]
    if type_ is not None:
        out = [r for r in out if r["type"] == type_]
    return out


def clean_rows(blk, nm, c):
    rr = match(R20, blk, "clean_" + c, nm)
    if not rr:
        rr = match(R20, blk, c, nm)
    return rr


def paired(a, b, key="pose_rms_mm"):
    """paired a-b over seeds (same tag/name rows)."""
    da = {r["seed"]: float(r[key]) for r in a}
    db = {r["seed"]: float(r[key]) for r in b}
    seeds = sorted(set(da) & set(db))
    x = np.array([da[s] - db[s] for s in seeds])
    if len(x) < 3:
        return float("nan"), float("nan")
    t, p = stats.ttest_rel([da[s] for s in seeds],
                           [db[s] for s in seeds])
    return float(x.mean()), float(p)


def crossing(tags, gaps, taus):
    """linear interpolation of gap=0 over ordered taus (gap = c4000 - sched).
    Extrapolates linearly from the last two points if the sign change is
    outside the scanned range."""
    for i in range(1, len(gaps)):
        if gaps[i - 1] > 0 >= gaps[i]:
            g0, g1 = gaps[i - 1], gaps[i]
            return taus[i - 1] + (taus[i] - taus[i - 1]) * g0 / (g0 - g1)
    if len(gaps) >= 2 and gaps[-1] > 0 and gaps[-2] > 0:
        g0, g1 = gaps[-2], gaps[-1]
        return taus[-1] + (taus[-1] - taus[-2]) * g1 / (g0 - g1)
    if len(gaps) >= 2 and gaps[-1] < 0 and gaps[-2] < 0:
        g0, g1 = gaps[-2], gaps[-1]
        return taus[-1] + (taus[-1] - taus[-2]) * g1 / (g0 - g1)
    return float("nan")


def section(f, title):
    f.write("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78 + "\n")


f = open(OUT, "w", encoding="utf-8")
f.write("Round-20 analysis (2026-12-31). Data: field_sched_runs20.csv "
        "(round 19) + field_sched_runs21.csv (round 20).\n")

# ---------------------------------------------------------------- Q1
section(f, "Q1. Per-condition best fixed gain vs causal schedules (2D, T=20)")
f.write("Fixed-gain sweep lower end: Kp=25 (not settled at 20 s) and 50.\n")
names = ["const25", "const50", "const100", "const200", "const400",
         "const800", "const1600", "const2500", "const4000", "const6400"]
for c in ["dc", "noise", "2hz", "mixed"]:
    vals = {}
    for nm in names:
        rr = match(BOTH, "fixed2d" if nm not in ("const25", "const50")
                   else "q1fixed2d", c, nm)
        rr += match(BOTH, "q1fixed2d", c, nm)
        if rr:
            vals[nm] = mean(rr)
    best = min(vals, key=vals.get)
    f.write("%-6s best fixed %-9s %.4f   " % (c, best, vals[best]))
    f.write(" ".join("%s=%.4f" % (k.replace("const", ""), v)
                     for k, v in vals.items()) + "\n")

f.write("\nSchedules (mean 10 seeds):\n")
scheds = [("const4000", "q1adapt2d", "const4000"),
          ("velsens", "q1adapt2d", "velsens"),
          ("kin100", "q1kin2d", "kin100"),
          ("kin50", "q1kin2d", "kin50"),
          ("kin25", "q1kin2d", "kin25"),
          ("ad100", "q1adapt2d", "ad100_p2"),
          ("ad50", "q1adapt2d", "ad50_p2"),
          ("env5", "q4env2d", "env5"),
          ("env10", "q4env2d", "env10")]
f.write("%-10s %8s %8s %8s %8s %8s\n" %
        ("method", "DC", "noise", "2hz", "mixed", "Keff_noise"))
for label, blk, nm in scheds:
    row = []
    for c in ["dc", "noise", "2hz", "mixed"]:
        rr = clean_rows(blk, nm, c)
        row.append(mean(rr) if rr else float("nan"))
    rr = clean_rows(blk, nm, "noise")
    keff = float(np.mean([float(r["k_eff_win_mean"]) for r in rr])) if rr else float("nan")
    f.write("%-10s %8.4f %8.4f %8.4f %8.4f %8.1f\n" %
            (label, row[0], row[1], row[2], row[3], keff))

f.write("\nOracle gap (schedule - per-condition best fixed; negative = "
        "schedule better):\n")
best = {"dc": ("const6400", 0.2498), "noise": ("const50", 0.0118),
        "2hz": ("const6400", 0.2582), "mixed": ("const6400", 0.3232)}
for label, blk, nm in scheds:
    g = []
    for c in ["dc", "noise", "2hz", "mixed"]:
        rr = clean_rows(blk, nm, c)
        g.append(mean(rr) - best[c][1])
    f.write("%-10s %+8.4f %+8.4f %+8.4f %+8.4f\n" % (label, g[0], g[1],
                                                      g[2], g[3]))
f.write("Oracle: DC/noise/2Hz/mixed = (0.2498@6400, 0.0118@50, "
        "0.2582@6400, 0.3232@6400). The noise oracle is horizon-dependent: "
        "at T=40/80 the best fixed is Kp=25 (0.0077/0.0073) and a settled "
        "Kp<25 could be lower; see horizon section.\n")

f.write("\nPaired velsens-const4000 and ad50-oracle (noise) checks:\n")
for c in ["dc", "noise", "2hz", "mixed"]:
    a = match(R20, "q1adapt2d", "clean_" + c, "ad50_p2")
    b = match(R20, "q1adapt2d", "clean_" + c, "const4000")
    d, p = paired(a, b)
    f.write("ad50-c4000 %-6s %+0.4f (p=%.2g)\n" % (c, d, p))

section(f, "Q1b. Two-feature schedule: high-pass velocity noise -> Kin_eff")
f.write("Two-feature = vector-first 5 Hz selector for the low/high branch + "
        "30 Hz high-pass velocity energy setting Kin=clip(Kv*sigma/sigp, "
        "floor, 6400).\n")
f.write("sigma <raw>  const4000   velsens   ad100_p2  ad50_p2  ad100_p8  ad50_p8\n")
for sg in ["0.005", "0.01", "0.015", "0.02"]:
    vals = []
    for nm in ["const4000", "velsens", "ad100_p2", "ad50_p2",
               "ad100_p8", "ad50_p8"]:
        rr = match(R20, "q1adapt2d", "sig" + sg, nm)
        vals.append(mean(rr) if rr else float("nan"))
    f.write("%-12s %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f\n" %
            (sg, *vals))
f.write("DC/2 Hz at sigma=0.01 (paired same seeds):\n")
for tag in ["sig0.01_dc", "sig0.01_2hz"]:
    vals = []
    for nm in ["const4000", "velsens", "ad100_p2", "ad50_p2",
               "ad100_p8", "ad50_p8"]:
        rr = match(R20, "q1adapt2d", tag, nm)
        vals.append(mean(rr) if rr else float("nan"))
    f.write("%-12s %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f\n" %
            (tag, *vals))
f.write("Clean-condition K_eff (window mean) velsens: DC 6400, noise 423 "
        "(round 19). ad50: DC 6400, noise ~50-100.  The selector DOES "
        "distinguish DC from noise via the sensed-velocity channel; the "
        "round-19 inability to match Kp=100 came from Kin=400, not from "
        "DC/noise indistinguishability.\n")

section(f, "Q1c. Horizon: per-condition best fixed gain on white noise is "
        "horizon-dependent")
for tag in ["T40", "T80"]:
    vals = []
    for nm in ["const25", "const50", "const100", "const200", "kin25",
               "kin100", "velsens"]:
        rr = match(R20, "q3horizon", tag, nm)
        vals.append((nm, mean(rr)))
    f.write("%-4s " % tag + "  ".join("%s=%.4f" % (a, b) for a, b in vals)
            + "\n")
f.write("Kp=25 does not settle in 20 s (0.325 mm) but is the best fixed at "
        "40/80 s (0.0077/0.0073).  The schedule with Kin=25 tracks it "
        "(0.0075/0.0071).  The white-noise 'best fixed' is therefore not a "
        "settled constant; a low branch matched to the horizon removes the "
        "apparent gap.\n")

section(f, "Q1d. Magnitude-first vs vector-first selector (2D)")


def show_env(tag):
    for nm in ["const4000", "const6400", "velsens", "env5", "env10"]:
        rr = match(R20, "q4env2d", tag, nm)
        f.write("%-12s %-9s %.4f (Keff %.0f)\n" %
                (tag, nm, mean(rr),
                 float(np.mean([float(r["k_eff_mean"]) for r in rr]))))
    f.write("\n")


for tag in ["clean_dc", "clean_noise", "clean_2hz", "clean_mixed",
            "sig0.005", "sig0.02"]:
    show_env(tag)
f.write("Magnitude-first (LPF of ||v||, the literal reading of the paper's "
        "Eq. (5)) closes the 2 Hz/DC gap (env5 0.2583/0.2498 vs the 6400 "
        "oracle 0.2582/0.2498) but fails the white-velocity-noise boundary: "
        "at sigma=0.005 env5=0.1545 vs vector-first 0.0614 and const4000 "
        "0.1243.  Vector-first (the implemented selector) keeps the noise "
        "boundary but dips at the 2 Hz zero crossings (0.269 vs 0.258).  "
        "This is the feature-design trade-off; a third gated/band-pass "
        "feature is needed to satisfy both.\n")

section(f, "Q2. 6D colored-noise boundary: causal diagnostics (sigma=0.005)")
f.write("2D baseline mean crossing 6.1 ms (round 18/19); 6D baseline ~12.4-"
        "13.1 ms.\n")


def q2_table(blk, method, metric="pose_rms_mm", tags=None, extra=""):
    taus, gaps = [], []
    for tau in [2, 4, 6, 8, 10, 12]:
        tag = "t%g" % tau
        a = [r for r in R20 if r["experiment"] == blk and
             r["tag"] == tag and r["name"] == "const4000"]
        b = [r for r in R20 if r["experiment"] == blk and
             r["tag"] == tag and r["name"] == method]
        if not a or not b:
            continue
        taus.append(float(tau))
        gaps.append(mean(a, metric) - mean(b, metric))
    f.write("%-10s %-22s crossing %5.1f ms   " %
            (blk, method + extra, crossing(taus, gaps, taus)) +
            " ".join("%g:%+.3f" % (t, g) for t, g in zip(taus, gaps)) +
            "\n")


q2_table("q2norm6d", "vel3d", extra=" (3D norm, p20)")
q2_table("q2norm6d", "vel2d", extra=" (2D norm, p20)")
q2_table("q2rot6d", "vel3d", metric="pos_rms_mm",
         extra=" (rot loop off, pos)")
f.write("Posture/reference rows use tags t*_p06/t*_p20/t*_tr0/t*_tr2 in the "
        "raw CSV; see next block.\n")
for blk, suffix, metric in [("q2post6d", "p06", "pose_rms_mm"),
                            ("q2post6d", "p20", "pose_rms_mm"),
                            ("q2ref6d", "tr0", "pose_rms_mm"),
                            ("q2ref6d", "tr2", "pose_rms_mm")]:
    taus, gaps = [], []
    for tau in [2, 4, 6, 8, 10, 12]:
        tag = "t%g_%s" % (tau, suffix)
        a = [r for r in R20 if r["experiment"] == blk and
             r["tag"] == tag and r["name"] == "const4000"]
        b = [r for r in R20 if r["experiment"] == blk and
             r["tag"] == tag and r["name"] == "vel3d"]
        taus.append(float(tau))
        gaps.append(mean(a, metric) - mean(b, metric))
    f.write("%-10s %-22s crossing %5.1f ms   " %
            (blk, suffix, crossing(taus, gaps, taus)) +
            " ".join("%g:%+.3f" % (t, g) for t, g in zip(taus, gaps)) +
            "\n")

f.write("\n2D Kv scan (AR(1), sigma=0.005):\n")
for kv in ["30", "45", "60", "90"]:
    taus, gaps = [], []
    for tau in [2, 4, 6, 8, 10, 12]:
        tag = "t%g" % tau
        a = [r for r in R20 if r["experiment"] == "q2kv2d" and
             r["tag"] == tag and float(r["Kv"]) == float(kv) and r["name"] == "const4000"]
        b = [r for r in R20 if r["experiment"] == "q2kv2d" and
             r["tag"] == tag and float(r["Kv"]) == float(kv) and r["name"] == "velsens"]
        taus.append(float(tau))
        gaps.append(mean(a) - mean(b))
    cr = crossing(taus, gaps, taus)
    lab = "<2" if cr < taus[0] else "%.1f" % cr
    f.write("Kv=%-3s crossing %5s ms   " % (kv, lab) +
            " ".join("%g:%+.3f" % (t, g) for t, g in zip(taus, gaps)) +
            "\n")

f.write("\nInterpretation: task-space inertia (round 19) was rejected. "
        "Round 20: a 2D (xy-only) norm moves the 6D crossing earlier "
        "(~12.4 -> ~9.4 ms); disabling the rotational loop moves the "
        "position crossing to ~8.4 ms; posture p06 vs p20 (~13.0 vs "
        "~12.4) and the reference trajectory (t_ramp=0 vs 2 s: identical) "
        "do not explain it; lowering Kv moves the 2D crossing later "
        "(Kv=30 -> ~11.5, 60 -> ~6.1, 90 -> <2 ms).  The later 6D "
        "crossing is therefore loop/damping-related (3D norm + rotational "
        "loop), not inertia, posture or reference.  The rot-off test is a "
        "diagnostic (orientation is then uncontrolled), not an isolation.\n")

section(f, "Q3. Paper claims checked")
f.write("Colored 20 ms, sigma=0.005 (q3colorfix): best fixed gain is "
        "const4000 in 2D and 6D, so 'best fixed gain' in the abstract is "
        "supported.\n")
for ty in ["2D", "6D"]:
    d = collections.defaultdict(list)
    for r in R20:
        if r["experiment"] == "q3colorfix" and r["type"] == ty:
            d[r["name"]].append(float(r["pose_rms_mm"]))
    f.write("%s: " % ty + " ".join("%s=%.4f" % (k, np.mean(v))
                                   for k, v in sorted(d.items())) + "\n")
f.write("\nPareto check (2D velocity schedule, Kin=400): (DC,noise,2Hz) = "
        "(0.2499,0.0342,0.2678).  Fixed gains: const6400=(0.2498,0.1566,"
        "0.2582), const50=(24.0,0.0118,1.219), const100=(12.0,0.0168,1.232). "
        "No fixed gain is <= the schedule in all three; the schedule point "
        "is non-dominated, so 'Pareto/unreachable by fixed gains' stands. "
        "It does not beat the per-condition best fixed gain.\n")
f.write("Kp=100 counterexample confirmed (0.0168 mm white noise; "
        "12.0039/1.2319 mm DC/2 Hz).  Kp=50 is a stronger counterexample "
        "(0.0118; 24.0/1.219); Kp=25 does not settle at 20 s.\n")
f.write("Paper Eq. (4)/(5) check: the code filters the position/velocity "
        "VECTOR and then takes the norm (rho_f=||LPF(p)-goal||, "
        "rho_v=||LPF(v_sensed)||), whereas the paper writes LPF of the "
        "radius/norm.  This is a real description mismatch (the 2 Hz "
        "zero-crossing dip is a consequence of vector-first filtering). "
        "The vector-first reading is the one consistent with Proposition 2 "
        "(d-dimensional filtered components) and with all noise-boundary "
        "results; the paper equations should be corrected.\n")

section(f, "Summary")
f.write("1. No causal schedule beats the per-condition best fixed gain on "
        "a stationary condition at a settled horizon; the adaptive Kin "
        "schedule matches it on DC and white noise (gap ~0) but leaves "
        "~10 um on 2 Hz and mixed (vector-first zero-crossing dips).\n")
f.write("2. The round-19 'cannot match Kp=100 and Kp=6400' is false: "
        "Kin=100 gives 0.0167 on white noise and 0.2499 on DC; Kin=50 "
        "gives 0.0117 (matching the T=20 best fixed 0.0118).  What is "
        "constrained is the low-branch level set by the white "
        "velocity-noise boundary.  A two-feature high-pass noise estimate "
        "restores that boundary (ad100_p8 0.086 at sigma=0.01 vs velsens "
        "0.0903).\n")
f.write("3. The white-noise 'best fixed' is horizon-dependent "
        "(Kp=50 at 20 s, Kp=25 at 40/80 s); the schedule tracks it.\n")
f.write("4. Magnitude-first closes 2 Hz/DC but loses the velocity-noise "
        "boundary; vector-first is required for the noise precondition, "
        "hence the 2 Hz gap.  A gated envelope/band-pass third feature is "
        "the natural next step.\n")
f.write("5. 6D later colored boundary: not inertia (round 19), not "
        "posture/reference; 3D norm (~-3 ms) and rotational loop (~-4 ms) "
        "account for it; Kv strongly moves the 2D boundary (30->~11.5 ms, "
        "90-><2 ms).  Loop/damping origin.\n")
f.write("6. Paper: the only description that needs fixing is the LPF "
        "placement in Eq. (4)/(5).  The Pareto and 'best fixed gain' "
        "claims are supported by the dense sweep; consider adding Kp=50 "
        "as the white-noise counterexample and the limitation sentence.\n")
f.close()
print("wrote", OUT)
