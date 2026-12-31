#!/usr/bin/env python3
"""Theory checks for the field/gain-schedule study (CCDC round 18, 2026-12-31).

This script is CPU-only and does not run the simulator except for the static
gravity table (which loads the UR10e model).  It verifies:

  A1. Proposition 1 (velocity-reference = gain-scheduled PD), the DC ratio,
      the five matched conditions R1-R5, and the ten-seed Table I numbers.
  A2. The first-order scheduling-filter noise bandwidth, the mean-stiffness
      crossing criterion, and its comparison with the measured boundary and
      the fc-optimum shift.
  A3. The static gravity floor max_j |qfrc_bias_j(q*)| and the posture table.
  B.  The round-18 validation tables: bias magnitude, horizon/window,
      non-Gaussian noise, held-out per-seed win rates / bootstrap, and the
      fine colored-noise boundaries in 2D and 6D.

Run with the MuJoCo environment active:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    nice -n 19 python theory_notes.py
"""
import csv
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "experiments", "data")
DT = 1.0e-3
FC = 5.0
KV = 60.0
KIN = 400.0
KOUT = 6400.0
K4000 = 4000.0
E0V = 0.005
SIGP = 0.5e-3

# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def load(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metric(rows, block, name, tag, key="pose_rms_mm"):
    return np.array([float(r[key]) for r in rows
                     if r["experiment"] == block and r["name"] == name
                     and r["tag"] == tag])


def paired(rows, block, tag, a="velsens", b="const4000",
           key="pose_rms_mm"):
    x = metric(rows, block, a, tag, key)
    y = metric(rows, block, b, tag, key)
    d = y - x
    t, p = stats.ttest_1samp(d, 0.0)
    return x, y, d, t, p


# ---------------------------------------------------------------------------
# A1. Equivalence
# ---------------------------------------------------------------------------


def dc_ratio(kp, kv=KV, alpha=4.0):
    return kp / (kp + alpha * kv)


def check_table1():
    rows = load("field_sched_runs17.csv")
    print("\n=== A1. Table I equivalence (10 seeds, T=20 s, window 2 s) ===")
    for kp in (200, 400, 800, 1600):
        tag = "Kp%d" % kp
        f = metric(rows, "table1", "field", tag)
        p = metric(rows, "table1", "path", tag)
        pp = metric(rows, "table1", "path+240", tag)
        d = f - pp
        print("Kp=%4d field=%.4f path=%.4f path+=%.4f "
              "mean(f-path+)=%+.4f max|f-path+|=%.4f "
              "DCgain=%6.1f" %
              (kp, f.mean(), p.mean(), pp.mean(), d.mean(),
               np.max(np.abs(d)), KV * 0.02 / f.mean() * 1000.0))
    print("Analytic ratio Kp/(Kp+4Kv): "
          + ", ".join("%.4f" % dc_ratio(kp)
                      for kp in (200, 400, 800, 1600)))
    print("Analytic DC-equivalent gain Kp+240: 440, 640, 1040, 1840 N/m")


# ---------------------------------------------------------------------------
# A2. Scheduling-filter noise bandwidth
# ---------------------------------------------------------------------------


def lpf_var(sig, fc=FC, dt=DT):
    """Per-component variance of a first-order LPF of white noise."""
    alpha = 1.0 - math.exp(-2.0 * math.pi * fc * dt)
    return alpha / (2.0 - alpha) * sig ** 2


def p_low(sig, fc=FC, dt=DT, d=2, e0=E0V):
    """Weight of the low-gain branch for a Gaussian scheduling norm.

    K_eff = K_out + (K_in - K_out) exp[-(rho/e0)^2], and for d independent
    Gaussian components rho^2/(2 sigma_f^2) ~ Exp(1), so
    E[exp(-rho^2/e0^2)] = (1 + 2 sigma_f^2/e0^2)^(-d/2).
    """
    sf2 = lpf_var(sig, fc, dt)
    return (1.0 + 2.0 * sf2 / e0 ** 2) ** (-d / 2.0)


def mean_keff(sig, fc=FC, dt=DT, d=2, kin=KIN, kout=KOUT, e0=E0V):
    """Naive mean stiffness E[K_eff]; ignores the low-branch noise penalty."""
    p = p_low(sig, fc, dt, d, e0)
    return kout - (kout - kin) * p


def branch_var(sig, k, sigp=SIGP, kv=KV, dt=DT):
    """Frozen-branch noise variance per axis (white position + velocity)."""
    a = sigp ** 2 * dt / (4.0 * kv)
    b = sig ** 2 * dt * kv / 4.0
    return a * k + b / k


def mixture_var(sig, d=2):
    """Independent-mixture variance: low/high branch, no gain-noise correlation."""
    p = p_low(sig, d=d)
    return p * branch_var(sig, KIN) + (1.0 - p) * branch_var(sig, KOUT)


def crossing_sigma(kfix=K4000, d=2, fc=FC, dt=DT,
                   kin=KIN, kout=KOUT, e0=E0V):
    """Solve mean_keff(sigma) = kfix (naive mean-gain criterion)."""
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mean_keff(mid, fc, dt, d, kin, kout, e0) > kfix:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def mixture_crossing(d=2, kfix=K4000):
    """Solve independent-mixture variance = fixed-gain variance."""
    from scipy.optimize import brentq
    return brentq(lambda s: mixture_var(s, d) - branch_var(s, kfix),
                  1e-6, 0.05)


def check_filter():
    print("\n=== A2. Scheduling-filter noise bandwidth ===")
    alpha = 1.0 - math.exp(-2.0 * math.pi * FC * DT)
    print("alpha=1-exp(-2*pi*5*0.001)=%.5f, alpha/(2-alpha)=%.6f, "
          "pi*fc*dt=%.6f" % (alpha, alpha / (2 - alpha),
                             math.pi * FC * DT))
    print("mean_keff at sigma=0.010/0.016/0.020 (2D/3D): "
          + ", ".join("%.0f/%.0f" % (mean_keff(s, d=2), mean_keff(s, d=3))
                      for s in (0.010, 0.016, 0.020)))
    print("naive criteria for K_fix=4000: mean-gain crossing d=2 %.4f, "
          "d=3 %.4f m/s (too late; ignores low-branch velocity-noise "
          "penalty)" % (crossing_sigma(d=2), crossing_sigma(d=3)))
    print("independent-mixture crossing d=2 %.4f, d=3 %.4f m/s "
          "(too early; ignores gain-noise anticorrelation)"
          % (mixture_crossing(2), mixture_crossing(3)))

    rows = load("field_sched_runs16.csv")
    print("measured boundary (paired t, 10 seeds):")
    for exp, name in (("fine2d", "velsens_fc5"),
                      ("fine6d", "velsens_e0.005")):
        print(" ", exp)
        for sg in ("0.016", "0.018", "0.02", "0.022"):
            a, c, d, t, p = paired(rows, exp, "s%s_noise" % sg, name,
                                   "const4000")
            print("   sigma=%s mean c4k-vel=%+.4f p=%.4f"
                  % (sg, d.mean(), p))

    # noise-variance scaling check (linearized loop)
    rows17 = load("field_sched_runs17.csv")
    v0 = metric(rows17, "color_q2d", "const4000", "q0_noise") ** 2
    v64 = metric(rows17, "color_q2d", "const6400", "q0_noise") ** 2
    pred0 = 2.0 * math.sqrt(0.25e-6 * DT * 4000.0 / (4.0 * KV))
    pred64 = 2.0 * math.sqrt(0.25e-6 * DT * 6400.0 / (4.0 * KV))
    print("position-noise floor check (2D): measured c4000 %.4f mm, "
          "c6400 %.4f mm; continuous-loop prediction %.4f / %.4f mm "
          "(ratio %.2f / %.2f)"
          % (math.sqrt(v0.mean()), math.sqrt(v64.mean()),
             pred0 * 1e3, pred64 * 1e3,
             math.sqrt(v0.mean()) * 1e-3 / pred0,
             math.sqrt(v64.mean()) * 1e-3 / pred64))
    # velocity-noise term at sigma=0.02, c4000
    rows16 = load("field_sched_runs16.csv")
    # the fine2d sigma=0.02 row is sigma_v=0.02; the sigma=0 reference is q0
    vc4 = metric(rows17, "color_q2d", "const4000", "q0_noise")
    ve = metric(rows16, "fine2d", "const4000", "s0.02_noise")
    inc = np.sqrt(np.maximum(ve ** 2 - vc4.mean() ** 2, 0.0))
    pred_v = 2.0 * math.sqrt(0.02 ** 2 * DT * KV / (4.0 * 4000.0))
    print("velocity-noise increment at sigma=0.02, c4000: measured "
          "%.4f mm, continuous-loop prediction %.4f mm (ratio %.2f)"
          % (inc.mean(), pred_v * 1e3,
             inc.mean() * 1e-3 / pred_v))
    print("E[K_eff] for 2D at sigma=0.02 is %.0f N/m (naive mean); "
          "measured c4000 comparison loses significance at 0.018-0.020"
          % mean_keff(0.02, d=2))
    print("fc optimum empirical: 1 (sigma=0), 2 (0.005), 3 (0.010-0.020) Hz; "
          "one-parameter saturating fit fc=1+2*min(1,sigma/0.0075) Hz")
    print("one-parameter linear noise-error fit "
          "E_sched(0)+c*sigma vs E_c4000(0)+c_fix*sigma:")
    for exp, vn, qexp in (("fine2d", "velsens_fc5", "color_q2d"),
                          ("fine6d", "velsens_e0.005", "color_q6d")):
        e_s0 = metric(rows17, qexp, "velsens", "q0_noise").mean()
        e_c0 = metric(rows17, qexp, "const4000", "q0_noise").mean()
        e_s2 = metric(rows16, exp, vn, "s0.02_noise").mean()
        e_c2 = metric(rows16, exp, "const4000", "s0.02_noise").mean()
        cs = (e_s2 - e_s0) / 0.02
        cc = (e_c2 - e_c0) / 0.02
        print("  %s: E_sched0=%.4f c=%.2f; E_c0=%.4f c_fix=%.2f; "
              "intersection=%.4f m/s"
              % (exp, e_s0, cs, e_c0, cc,
                 (e_c0 - e_s0) / (cs - cc)))


# ---------------------------------------------------------------------------
# A3. Gravity floor
# ---------------------------------------------------------------------------


def check_gravity():
    print("\n=== A3. Static gravity floor ===")
    try:
        import mujoco
        import arm6d_sched as A6
        from ur10e_scene import ik
    except Exception as exc:  # pragma: no cover
        print("MuJoCo not available: %s" % exc)
        return
    m, d = A6.load(0.0)
    postures = {
        "p20": (0.542, 0.20, 28.5),
        "p15": (0.542, 0.15, 28.0),
        "p10": (0.460, 0.10, 21.0),
        "p06": (0.410, 0.06, 18.5),
    }
    for name, (x, z, thr) in postures.items():
        goal = (x, 0.0, z)
        q, _ = ik(m, d, goal, zdir=(0, 0, -1), restarts=4)
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        g = np.array(d.qfrc_bias[:6])
        gmax = float(np.max(np.abs(g)))
        q, _ = ik(m, d, (x - 0.10, 0.0, z), zdir=(0, 0, -1), restarts=4)
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        gs = float(np.max(np.abs(np.array(d.qfrc_bias[:6]))))
        print("%s goal=(%.3f,%.2f) g_goal=%.3f g_start=%.3f "
              "observed_all_seed_tau=%.1f margin=%+.3f"
              % (name, x, z, gmax, gs, thr, thr - gmax))


# ---------------------------------------------------------------------------
# B1. Bias magnitude
# ---------------------------------------------------------------------------


def check_bias():
    print("\n=== B1. DC bias magnitude (2D, 0.5 mm noise) ===")
    rows = load("field_sched_runs19.csv")
    for b in ("0.01", "0.02", "0.05", "0.1"):
        a, c, d, t, p = paired(rows, "bias2d", "b%s" % b)
        print("b=%s c4000=%.4f velsens=%.4f diff=%+.4f p=%.3g"
              % (b, c.mean(), a.mean(), d.mean(), p))
    # crossover from the measured zero-velocity-noise floors
    rows17 = load("field_sched_runs17.csv")
    v4 = metric(rows17, "color_q2d", "const4000", "q0_noise").mean()
    v64 = metric(rows17, "color_q2d", "const6400", "q0_noise").mean()
    bstar = math.sqrt(((v64 * 1e-3) ** 2 - (v4 * 1e-3) ** 2)
                      / (KV ** 2 * (1.0 / 4000.0 ** 2
                                    - 1.0 / 6400.0 ** 2)))
    print("analytic bias crossover (low-noise high branch vs c4000): "
          "b*=%.4f m/s; measured sign change between 0.01 and 0.02" % bstar)


# ---------------------------------------------------------------------------
# B2. Horizon / window
# ---------------------------------------------------------------------------


def check_hw():
    print("\n=== B2. Horizon/window sensitivity (2D) ===")
    rows = load("field_sched_runs19.csv")
    for tag in ("T10_w2", "T20_w2", "T40_w2", "T40_w1", "T40_w4"):
        line = [tag]
        for cond in ("dc", "noise", "2hz"):
            a, c, d, t, p = paired(rows, "hw2d", tag + "_" + cond)
            line.append("%s: c4k=%.4f vel=%.4f gap=%+.4f p=%.2g"
                        % (cond, c.mean(), a.mean(), d.mean(), p))
        print(" | ".join(line))


# ---------------------------------------------------------------------------
# B3. Non-Gaussian noise
# ---------------------------------------------------------------------------


def check_nongauss():
    print("\n=== B3. Non-Gaussian velocity noise, same variance (2D) ===")
    rows = load("field_sched_runs19.csv")
    for dist in ("gauss", "uniform", "laplace"):
        print("--", dist)
        lastsig = firstns = None
        for sg in ("0.01", "0.012", "0.014", "0.015", "0.016", "0.018",
                   "0.02", "0.022"):
            a, c, d, t, p = paired(rows, "nongauss2d",
                                   "sg%s_%s" % (sg, dist))
            sig = p < 0.05
            if sig:
                lastsig = sg
            elif firstns is None and lastsig is not None:
                firstns = sg
            print("  sigma=%s c4k=%.4f vel=%.4f diff=%+.4f p=%.4f"
                  % (sg, c.mean(), a.mean(), d.mean(), p))
        print("  last significant=%s, first non-significant=%s"
              % (lastsig, firstns))


# ---------------------------------------------------------------------------
# B4. Held-out per-seed win rates / bootstrap
# ---------------------------------------------------------------------------


def clopper_pearson_lower(k, n, alpha=0.05):
    if k == 0:
        return 0.0
    if k == n:
        return alpha ** (1.0 / n)
    return stats.beta.ppf(alpha, k, n - k + 1)


def check_heldout():
    print("\n=== B4. Held-out seeds 10-19: per-seed wins + bootstrap ===")
    rows = load("field_sched_runs17.csv")
    rng = np.random.default_rng(12345)
    for label, ev, eb in (("held-out", "retune_ho", "retune_base_ho"),
                          ("original", "retune_orig", "retune_base_orig")):
        print("--", label)
        for cfg in ("vel_K6400_I200_v0.005_fc5",
                    "rad_K6400_I400_e0.3_fc5"):
            for tag in ("dc", "noise", "2hz"):
                a = metric(rows, ev, cfg, tag)
                c = metric(rows, eb, "const4000", tag)
                d = c - a
                boots = [d[rng.integers(0, len(d), len(d))].mean()
                         for _ in range(20000)]
                ci = np.percentile(boots, [2.5, 97.5])
                k = int(np.sum(d > 0))
                n = len(d)
                print("  %-28s %-5s gap=%+.4f boot95=[%+.4f,%+.4f] "
                      "wins=%d/%d CP95lower=%.3f"
                      % (cfg, tag, d.mean(), ci[0], ci[1], k, n,
                         clopper_pearson_lower(k, n)))


# ---------------------------------------------------------------------------
# B5. Fine colored-noise boundaries
# ---------------------------------------------------------------------------


def check_color():
    print("\n=== B5. Fine colored velocity noise, sigma=0.005 ===")
    rows = load("field_sched_runs19.csv")
    for block in ("colorfine2d", "colorfine6d"):
        print("--", block)
        for tau in (2, 4, 6, 8, 10, 12, 15, 20, 30):
            a, c, d, t, p = paired(rows, block, "t%g_noise" % tau)
            print("  tau=%2d ms c4k=%.4f vel=%.4f diff=%+.4f p=%.4f"
                  % (tau, c.mean(), a.mean(), d.mean(), p))
        # linear mean crossing from the run-19 grid
        diffs = []
        for tau in (2, 4, 6, 8, 10, 12, 15, 20, 30):
            a, c, d, t, p = paired(rows, block, "t%g_noise" % tau)
            diffs.append((tau, d.mean()))
        for (t0, d0), (t1, d1) in zip(diffs, diffs[1:]):
            if d0 > 0 >= d1:
                tc = t0 + (t1 - t0) * d0 / (d0 - d1)
                print("  mean crossing tau~%.1f ms" % tc)
        # 6D submetrics only
        if block == "colorfine6d":
            for key in ("pos_rms_mm", "rot_rms_mrad"):
                print("   submetric", key)
                for tau in (8, 10, 12, 15, 20):
                    a, c, d, t, p = paired(rows, block,
                                           "t%g_noise" % tau, key=key)
                    print("    tau=%2d diff=%+.4f p=%.4f"
                          % (tau, d.mean(), p))

    # runs17b consistency (tau=3,5) and high-sigma quantization
    rows17b = load("field_sched_runs17b.csv")
    print("-- runs17b consistency (tau=3,5)")
    for block, exp in (("color2d", "color2d"), ("color6d", "color6d")):
        for tau in (3, 5, 8, 10, 12, 15):
            a, c, d, t, p = paired(rows17b, exp,
                                   "t%g_q0_noise" % tau)
            print("  %s tau=%2d diff=%+.4f p=%.4f"
                  % (block, tau, d.mean(), p))

    print("-- high-sigma quantization (runs17_q*)")
    qrows = []
    for fn in ("field_sched_runs17_q0.01.csv",
               "field_sched_runs17_q0.016.csv",
               "field_sched_runs17_q0.02.csv"):
        qrows += load(fn)
    for exp in ("color2d", "color6d"):
        for sig in ("0.01", "0.016", "0.02"):
            for q in ("0.0", "0.01"):
                tag = "t0_q%g_noise" % float(q)
                sub = [r for r in qrows
                       if r["experiment"] == exp
                       and r["vel_sigma"] == sig and r["tag"] == tag]
                a = np.array([float(r["pose_rms_mm"]) for r in sub
                              if r["name"] == "velsens"])
                c = np.array([float(r["pose_rms_mm"]) for r in sub
                              if r["name"] == "const4000"])
                d = c - a
                t, p = stats.ttest_1samp(d, 0.0)
                print("  %s sigma=%s q=%s diff=%+.4f p=%.4f"
                      % (exp, sig, q, d.mean(), p))


# ---------------------------------------------------------------------------
# White-boundary 2D/6D comparison (difference of differences)
# ---------------------------------------------------------------------------


def check_white_dimension():
    print("\n=== A2/B. 2D vs 6D white-noise boundary: interaction check ===")
    rows = load("field_sched_runs16.csv")
    for sg in ("0.016", "0.018", "0.02"):
        d2 = {}
        d6 = {}
        for exp, name, out in (("fine2d", "velsens_fc5", d2),
                               ("fine6d", "velsens_e0.005", d6)):
            sub = [r for r in rows if r["experiment"] == exp
                   and r["tag"] == "s%s_noise" % sg]
            for r in sub:
                out[(r["seed"], r["name"])] = float(r["pose_rms_mm"])
        diffs2 = np.array([d2[(s, "const4000")] - d2[(s, "velsens_fc5")]
                           for s in map(str, range(10))])
        diffs6 = np.array([d6[(s, "const4000")] - d6[(s, "velsens_e0.005")]
                           for s in map(str, range(10))])
        dd = diffs6 - diffs2
        t, p = stats.ttest_1samp(dd, 0.0)
        print("sigma=%s mean gap 2D=%+.4f 6D=%+.4f difference=%+.4f "
              "p(interaction)=%.3f" % (sg, diffs2.mean(), diffs6.mean(),
                                       dd.mean(), p))


if __name__ == "__main__":
    check_table1()
    check_filter()
    check_gravity()
    check_bias()
    check_hw()
    check_nongauss()
    check_heldout()
    check_color()
    check_white_dimension()
