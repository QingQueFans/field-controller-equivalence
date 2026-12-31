#!/usr/bin/env python3
"""Analysis for round 19 (CCDC theory validation, 2026-12-31).

Reads experiments/data/field_sched_runs20.csv plus reused runs16/19 and
prints: fc optimum, bias-threshold b*(Kp), best-fixed/Jensen comparison,
mixed-condition table, plant-inertia scaling, and the task-space inertia
that motivates the inertia test.
"""
import csv
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "experiments", "data")
KV = 60.0
KHIGH = 6400.0


def load(fn):
    with open(os.path.join(DATA, fn), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


R20 = load("field_sched_runs20.csv")
R19 = load("field_sched_runs19.csv")
R16 = load("field_sched_runs16.csv")
R17 = load("field_sched_runs17.csv")


def vals(rows, block, name, tag, key="pose_rms_mm"):
    return np.array([float(r[key]) for r in rows
                     if r["experiment"] == block and r["name"] == name
                     and r["tag"] == tag])


def mean(rows, block, name, tag, key="pose_rms_mm"):
    return float(vals(rows, block, name, tag, key).mean())


def paired(rows, block, a, b, tag, key="pose_rms_mm"):
    x = vals(rows, block, a, tag, key)
    y = vals(rows, block, b, tag, key)
    d = x - y
    t, p = stats.ttest_1samp(d, 0.0)
    return float(d.mean()), float(p), len(d)


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# A. fc optimum
# ---------------------------------------------------------------------------


def fc_table(name, rows, block, sigmas, fcs, tag_fmt="s%g_noise"):
    print("-- %s" % name)
    print("  sigma   " + " ".join("fc%-5g" % f for f in fcs)
          + "  best  rule")
    for sg in sigmas:
        tag = tag_fmt % sg
        es = []
        for f in fcs:
            es.append(mean(rows, block, "velsens_fc%g" % f, tag))
        best = fcs[int(np.argmin(es))]
        rule = 1.0 + 2.0 * min(1.0, sg / 0.0075)
        print("  %-7g " % sg + " ".join("%.4f" % e for e in es)
              + "  %g  %.2f" % (best, rule))


def check_fc():
    section("A. Scheduling-filter cutoff optimum (noise condition)")
    print("2D runs16 fc2d (fc 1/2/3/5); 2D fine (2.5/7.5 mm/s); 6D runs20")
    fc_table("2D", R16, "fc2d", [0.0, 0.005, 0.010, 0.015, 0.020],
             [1.0, 2.0, 3.0, 5.0], "s%g_noise")
    fc_table("2D fine near the rule breakpoints", R20, "fc2dfine",
             [0.0025, 0.0075], [1.0, 1.5, 2.0, 2.5, 3.0],
             "s%g")
    fc_table("6D", R20, "fc6d", [0.0, 0.005, 0.010, 0.015, 0.020],
             [1.0, 2.0, 3.0, 5.0], "s%g")
    # const4000 at the same sigma for context
    print("const4000 noise RMS: 2D/6D")
    for sg in (0.0, 0.005, 0.010, 0.015, 0.020):
        e2 = mean(R16, "fc2d", "const4000", "s%g_noise" % sg)
        e6 = mean(R20, "fc6d", "const4000", "s%g" % sg)
        print("  sigma=%g  2D %.4f  6D %.4f" % (sg, e2, e6))


# ---------------------------------------------------------------------------
# B. bias threshold b*(Kp)
# ---------------------------------------------------------------------------


def bstar_analytics(dim, kp):
    block = "fixed2d" if dim == "2D" else "fixed6d"
    v_hi = mean(R20, block, "const6400", "noise")
    v_k = mean(R20, block, "const%g" % kp, "noise")
    if v_k >= v_hi:
        return float("nan")
    num = (v_hi * 1e-3) ** 2 - (v_k * 1e-3) ** 2
    den = KV ** 2 * (1.0 / kp ** 2 - 1.0 / KHIGH ** 2)
    return math.sqrt(num / den)


def check_bstar():
    section("B. DC bias threshold b* across fixed Kp")
    print("b* solves V_hi^2 + (Kv b/K_hi)^2 = V_K^2 + (Kv b/K)^2;")
    print("V from b=0 noise floors; K_hi=6400, K in {200,400,800,1600),")
    print("reference K=4000 from runs19 bias2d.  Gaps are const-velsens.")
    for dim, block in (("2D", "bstar2d"), ("6D", "bstar6d")):
        print("-- %s" % dim)
        for kp in (200.0, 400.0, 800.0, 1600.0):
            bs = []
            for b in (0.0, 0.001, 0.002, 0.004, 0.008, 0.02):
                if b in (0.0, 0.02):
                    tag = "noise" if b == 0.0 else "dc"
                    g = (mean(R20, "fixed%s" % dim[0].lower() + "d",
                              "const%g" % kp, tag)
                         - mean(R20, "fixed%s" % dim[0].lower() + "d",
                                "velsens", tag))
                else:
                    tag = "b%g" % b
                    g, p, n = paired(R20, block, "const%g" % kp,
                                     "velsens", tag)
                bs.append((b, g))
            bstar = bstar_analytics(dim, kp)
            line = " ".join("%g:%+.3f" % (1000 * b, g) for b, g in bs)
            signchange = ""
            for (b0, g0), (b1, g1) in zip(bs, bs[1:]):
                if g0 < 0 <= g1:
                    signchange = "[%g,%g]" % (1000 * b0, 1000 * b1)
                    break
            print("  Kp=%4g b*=%.1f mm/s sign %.2f-%.2f mm/s | %s"
                  % (kp, (bstar if np.isfinite(bstar) else -1) * 1000,
                     bs[0][0] * 1000, bs[-1][0] * 1000, line))
            print("       measured first non-negative at %s"
                  % (signchange or "none in grid"))
        # reference Kp=4000 from runs19 (2D only has bias sweep)
        if dim == "2D":
            bstar4 = bstar_analytics("2D", 4000.0)
            print("  reference Kp=4000: analytic b*=%.1f mm/s" % (bstar4 * 1000))
            for b in (0.01, 0.02, 0.05, 0.10):
                a = vals(R19, "bias2d", "const4000", "b%g" % b)
                c = vals(R19, "bias2d", "velsens", "b%g" % b)
                d = a - c
                t, p = stats.ttest_1samp(d, 0.0)
                print("    b=%.0f mm/s  c4k-vel=%+.4f p=%.3g"
                      % (b * 1000, d.mean(), p))


# ---------------------------------------------------------------------------
# C. best fixed gain per condition and Jensen comparison
# ---------------------------------------------------------------------------


def interp_cost(ks, costs, k):
    """Interpolate mean squared error over log K."""
    ks = np.asarray(ks, dtype=float)
    costs = np.asarray(costs, dtype=float)
    if k <= ks[0]:
        return float(costs[0])
    if k >= ks[-1]:
        return float(costs[-1])
    lk = math.log(k)
    return float(np.interp(lk, np.log(ks), costs))


def check_bestfixed():
    section("C. Best fixed gain per condition vs schedules and Jensen")
    kgrid = [100.0, 200.0, 400.0, 800.0, 1600.0, 2500.0, 4000.0, 6400.0]
    for dim, block in (("2D", "fixed2d"), ("6D", "fixed6d")):
        print("-- %s (K grid 100..6400; Jensen uses cost=rms^2 at mean K)" % dim)
        for cond in ("dc", "noise", "2hz", "mixed"):
            es = np.array([mean(R20, block, "const%g" % k, cond)
                           for k in kgrid])
            kbest = kgrid[int(np.argmin(es))]
            best = float(es.min())
            c4 = mean(R20, block, "const4000", cond)
            vel = mean(R20, block, "velsens", cond)
            rad = mean(R20, block, "sched", cond)
            kbar = float(vals(R20, block, "velsens", cond,
                              "k_eff_win_mean").mean())
            costs = np.array([mean(R20, block, "const%g" % k, cond) ** 2
                              for k in kgrid])
            jensen = math.sqrt(interp_cost(kgrid, costs, kbar))
            e_sched2 = float(np.mean(vals(R20, block, "velsens", cond) ** 2))
            ratio = e_sched2 / max(interp_cost(kgrid, costs, kbar), 1e-30)
            gain_c4 = c4 - vel
            gain_best = best - vel
            surv = (gain_best / gain_c4) if abs(gain_c4) > 1e-12 else float("nan")
            print("  %-5s bestK=%4g best=%.4f  c4000=%.4f vel=%.4f "
                  "rad=%.4f  d(vel-best)=%+.4f  d(vel-c4k)=%+.4f"
                  % (cond, kbest, best, c4, vel, rad, vel - best, c4 - vel))
            print("        meanK=%.0f  Jensen RMS(cost at meanK)=%.4f  "
                  "E[rms^2]/cost(meanK)=%.3f  survival=%.2f"
                  % (kbar, jensen, ratio, surv))


# ---------------------------------------------------------------------------
# D. mixed condition
# ---------------------------------------------------------------------------


def check_mixed():
    section("D. Mixed condition (bias 0.02 + 2 Hz 0.03 + 0.5 mm noise)")
    kgrid = [100.0, 200.0, 400.0, 800.0, 1600.0, 2500.0, 4000.0, 6400.0]
    for dim, block in (("2D", "fixed2d"), ("6D", "fixed6d")):
        es = np.array([mean(R20, block, "const%g" % k, "mixed")
                       for k in kgrid])
        kbest = kgrid[int(np.argmin(es))]
        best = float(es.min())
        for nm in ("const4000", "velsens", "sched"):
            e = mean(R20, block, nm, "mixed")
            print("  %s %-8s %.4f" % (dim, nm, e))
        for nm in ("velsens", "sched"):
            g, p, n = paired(R20, block, nm, "const%g" % kbest, "mixed")
            print("  %s %s - bestfixed(K=%g): gap=%+.4f p=%.3g n=%d"
                  % (dim, nm, kbest, g, p, n))
        for nm in ("velsens", "sched"):
            g, p, n = paired(R20, block, nm, "const4000", "mixed")
            print("  %s %s - const4000: gap=%+.4f p=%.3g"
                  % (dim, nm, g, p))


# ---------------------------------------------------------------------------
# E. plant inertia scaling in 2D
# ---------------------------------------------------------------------------


def check_inertia():
    section("E. 2D plant mass/inertia scaling and colored-noise boundary")
    itau = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    print("gap = const4000 - velsens (mm); sigma=0.005 m/s, tau_max=500")
    for sc in (1.0, 2.0, 4.0, 6.0, 8.0):
        gs = []
        satmax = 0.0
        for tau in itau:
            tag = "t%g" % tau
            sub = [r for r in R20 if r["experiment"] == "inertia2d"
                   and r["tag"] == tag and float(r["mass_scale"]) == sc]
            a = np.array([float(r["pose_rms_mm"]) for r in sub
                          if r["name"] == "const4000"])
            c = np.array([float(r["pose_rms_mm"]) for r in sub
                          if r["name"] == "velsens"])
            gs.append(float((a - c).mean()))
            if sub:
                satmax = max(satmax, max(float(r["sat_frac"]) for r in sub))
        cross = None
        for (t0, g0), (t1, g1) in zip(zip(itau, gs), list(zip(itau, gs))[1:]):
            if g0 > 0 >= g1:
                cross = t0 + (t1 - t0) * g0 / (g0 - g1)
                break
        print("  scale x%g: " % sc
              + " ".join("%g:%+.4f" % (t, g) for t, g in zip(itau, gs))
              + "  crossing=%s ms  max_sat=%.3f"
              % ("%.1f" % cross if cross else "none", satmax))
    # 6D reference from runs19
    g6 = []
    for tau in itau:
        a = vals(R19, "colorfine6d", "const4000", "t%g_noise" % tau)
        c = vals(R19, "colorfine6d", "velsens", "t%g_noise" % tau)
        g6.append(float((a - c).mean()))
    cross6 = None
    for (t0, g0), (t1, g1) in zip(zip(itau, g6), list(zip(itau, g6))[1:]):
        if g0 > 0 >= g1:
            cross6 = t0 + (t1 - t0) * g0 / (g0 - g1)
            break
    print("  6D reference (runs19): "
          + " ".join("%g:%+.4f" % (t, g) for t, g in zip(itau, g6))
          + "  crossing=%s ms" % ("%.1f" % cross6 if cross6 else "none"))


# ---------------------------------------------------------------------------
# F. task-space inertia
# ---------------------------------------------------------------------------


def check_lambda():
    section("F. Task-space inertia (Lambda = (J M^-1 J^T)^-1)")
    try:
        import mujoco
        import arm6d_sched as A6
        from ur10e_scene import ik
    except Exception as exc:
        print("MuJoCo unavailable: %s" % exc)
        return

    def lam(pos, scale, kdim):
        m, d = A6.load(0.0)
        if scale != 1.0:
            m.body_mass[1:] *= scale
            m.body_inertia[1:] *= scale
        q, _ = ik(m, d, pos, zdir=(0, 0, -1), restarts=4)
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
        jp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, None, site)
        J = jp[:, :6]
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        Minv = np.linalg.inv(M[:6, :6])
        L = np.linalg.inv(J @ Minv @ J.T)
        return float(np.trace(L[:kdim, :kdim]) / kdim)

    print("2D xy at p20 (x=0.542,z=0.20), K-dim 2:")
    for sc in (1.0, 2.0, 4.0, 6.0, 8.0):
        print("  mass x%g: Lambda_xy mean diag = %.2f kg"
              % (sc, lam((0.542, 0.0, 0.20), sc, 2)))
    print("6D xyz at p06 (x=0.410,z=0.06), K-dim 3:")
    for sc in (1.0, 2.0, 4.0, 6.0, 8.0):
        print("  mass x%g: Lambda_xyz mean diag = %.2f kg"
              % (sc, lam((0.410, 0.0, 0.06), sc, 3)))


if __name__ == "__main__":
    check_fc()
    check_bstar()
    check_bestfixed()
    check_mixed()
    check_inertia()
    check_lambda()
