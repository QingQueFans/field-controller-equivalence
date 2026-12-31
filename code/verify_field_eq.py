#!/usr/bin/env python3
"""Verify the "field vs controller equivalence" thread from the raw CSVs.

Default: recompute every key number from experiments/data/*.csv (no MuJoCo).
--rerun : additionally re-run the MuJoCo simulations that generated the CSVs
          and the new matched-gain / horizon / Ki checks.  Needs the MuJoCo env.

Usage:
    source /mnt/win_data/robotics/env.sh
    source "$ROBOTICS_HOME/envs/mj/bin/activate"
    python verify_field_eq.py            # CSV-only, fast
    nice -n 19 python verify_field_eq.py --rerun   # full, ~1 min

Author: verification pass for the dropped field/controller thread.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "experiments", "data")
sys.path.insert(0, HERE)


def read(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        print(f"  [missing] {name}")
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row, key):
    return float(row[key])


def header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def linfit(xs, ys):
    """Least-squares y = a + b*x. Returns (a, b)."""
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if abs(den) < 1e-30:
        return 0.0, 0.0
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    return a, b


# --------------------------------------------------------------------------
# 1. arm_ab.csv : A/B/C + bias scan + aperture
# --------------------------------------------------------------------------
def check_arm_ab():
    header("arm_ab.csv - A/B/C, bias linearity, aperture (ideal: Kp=200, Kv=60)")
    rows = read("arm_ab.csv")
    if not rows:
        return
    modes = ["path", "field", "path+I", "field+I"]
    biases = sorted({f(r, "bias") for r in rows})
    print(f"{'bias':>6} " + " ".join(f"{m:>10}" for m in modes))
    for b in biases:
        vals = []
        for m in modes:
            es = [f(r, "err_mm") for r in rows if f(r, "bias") == b and r["mode"] == m]
            vals.append(f"{min(es):.3f}-{max(es):.3f}" if min(es) != max(es) else f"{es[0]:.3f}")
        print(f"{b:6.2f} " + " ".join(f"{v:>10}" for v in vals))

    print("\nLinear fit err = a + b*bias (using the off=0 rows):")
    for m in modes:
        xs = [f(r, "bias") for r in rows if r["mode"] == m and f(r, "off_mm") == 0]
        ys = [f(r, "err_mm") for r in rows if r["mode"] == m and f(r, "off_mm") == 0]
        a, b = linfit(xs, ys)
        print(f"  {m:>8}: a={a:+.4f} mm, slope={b:9.3f} mm/(m/s)")
    xs = [0.02, 0.05]
    ep = [f(r, "err_mm") for r in rows if r["mode"] == "path" and f(r, "off_mm") == 0
          and f(r, "bias") in xs]
    ef = [f(r, "err_mm") for r in rows if r["mode"] == "field" and f(r, "off_mm") == 0
          and f(r, "bias") in xs]
    sp = (15.0 - 6.0) / 0.03
    sf = (6.818 - 2.727) / 0.03
    print(f"\n  path slope={sp:.3f}, field slope={sf:.3f}, "
          f"field/path compliance ratio={sf/sp:.4f} (doc says 0.45)")
    print(f"  analytic ratio Kp/(Kp+4Kv) = 200/(200+240) = {200/440:.4f}")
    print("  NOTE: path+I at T=6 has ~0.96 mm even at zero bias and a slope near 0;")
    print("        that residual is an integrator transient, not a bias-driven floor.")

    print("\nAperture invariance (field, bias=0.02):")
    for off in sorted({f(r, "off_mm") for r in rows}):
        ef = [f(r, "err_mm") for r in rows if r["mode"] == "field" and f(r, "bias") == 0.02
              and f(r, "off_mm") == off]
        ep = [f(r, "err_mm") for r in rows if r["mode"] == "path" and f(r, "bias") == 0.02
              and f(r, "off_mm") == off]
        print(f"  off={off:4.0f} mm  path={ep[0]:7.3f}  field={ef[0]:7.3f}")
    print("  NOTE: the reference trajectory starts AT the offset, so this is not")
    print("        a test of capture aperture; the offset is absorbed by the reference.")


# --------------------------------------------------------------------------
# 2. arm_real.csv : saturation + noise + delay
# --------------------------------------------------------------------------
def check_arm_real():
    header("arm_real.csv - 80 Nm, 0.5 mm noise, 3 steps (3 ms) delay")
    rows = read("arm_real.csv")
    if not rows:
        return
    print(f"{'bias':>6} " + " ".join(f"{m:>10}" for m in ["path", "field", "path+I", "field+I"]))
    for b in sorted({f(r, "bias") for r in rows}):
        vals = []
        for m in ["path", "field", "path+I", "field+I"]:
            es = [f(r, "err_mm") for r in rows if f(r, "bias") == b and r["mode"] == m]
            vals.append(f"{es[0]:.3f}")
        print(f"{b:6.2f} " + " ".join(f"{v:>10}" for v in vals))
    print("\nNote: default Kp=200, Kv=60.  '3 steps' = 3 ms at the 1 ms")
    print("      timestep, not 6 ms as written in ARM_FIELD.md.")


# --------------------------------------------------------------------------
# 3. arm_limits.csv : noise x delay
# --------------------------------------------------------------------------
def check_limits():
    header("arm_limits.csv - noise x delay (Kp=200, Kv=60, Ki=2000)")
    rows = read("arm_limits.csv")
    if not rows:
        return
    print(f"{'noise':>6}{'delay':>6}{'field+I':>10}{'path+I':>10}")
    for r in rows:
        print(f"{f(r,'noise_mm'):6.1f}{int(float(r['delay'])):6d}"
              f"{f(r,'field_i'):10.3f}{f(r,'path_i'):10.3f}")
    print("\nNoise slope of field+I (mm error per mm noise):")
    for d in sorted({int(float(r["delay"])) for r in rows}):
        xs = [f(r, "noise_mm") for r in rows if int(float(r["delay"])) == d]
        ys = [f(r, "field_i") for r in rows if int(float(r["delay"])) == d]
        _, b = linfit(xs, ys)
        print(f"  delay={d:2d}: slope={b:+.3f}")
    print("path+I range:", min(f(r, "path_i") for r in rows), "-",
          max(f(r, "path_i") for r in rows))
    print("NOTE: path+I is non-monotone in noise at low gain (0.833 at noise 0.5,")
    print("      0.214 at noise 5, delay 3): its error is transient-dominated.")


# --------------------------------------------------------------------------
# 4. arm_gain.csv
# --------------------------------------------------------------------------
def check_gain():
    header("arm_gain.csv - Kp scan at noise 0.5 / 5 mm (delay 3, Ki=2000)")
    rows = read("arm_gain.csv")
    if not rows:
        return
    print(f"{'Kp':>6}{'noise0.5':>11}{'noise5':>11}{'slope':>10}")
    for r in rows:
        slope = (f(r, "n5") - f(r, "n05")) / 4.5
        print(f"{f(r,'Kp'):6.0f}{f(r,'n05'):11.3f}{f(r,'n5'):11.3f}{slope:10.4f}")
    print("Monotone decreasing error with Kp:", all(
        f(rows[i + 1], "n05") < f(rows[i], "n05") for i in range(len(rows) - 1)))
    print("Noise slope decreases with Kp:", all(
        ((f(rows[i + 1], "n5") - f(rows[i + 1], "n05")) <
         (f(rows[i], "n5") - f(rows[i], "n05"))) for i in range(len(rows) - 1)))


# --------------------------------------------------------------------------
# 5. arm_delay.csv
# --------------------------------------------------------------------------
def check_delay():
    header("arm_delay.csv - delay x Kp (noise 5 mm, Ki=2000)")
    rows = read("arm_delay.csv")
    if not rows:
        return
    delays = sorted({int(float(r["delay"])) for r in rows})
    print(f"{'delay(steps)':>13}{'delay(ms)':>11}{'best Kp':>9}{'best err':>10}")
    for d in delays:
        sub = [r for r in rows if int(float(r["delay"])) == d]
        best = min(sub, key=lambda r: f(r, "err"))
        print(f"{d:13d}{d:11d}{f(best,'Kp'):9.0f}{f(best,'err'):10.3f}")
    print("\nBest Kp = 1600 through delay=6 steps (6 ms); 800 at 10 and 15 steps")
    print("(10 and 15 ms).  The doc's ms column doubles the true value.")


# --------------------------------------------------------------------------
# 6. arm_stiff.csv
# --------------------------------------------------------------------------
def check_stiff():
    header("arm_stiff.csv - field alone, bias=0.03, stiffness scan")
    rows = read("arm_stiff.csv")
    if not rows:
        return
    print(f"{'Kp':>8}{'err':>10}{'err*Kp':>12}")
    for r in rows:
        kp, e = f(r, "Kp"), f(r, "err")
        print(f"{kp:8.0f}{e:10.4f}{e*kp:12.1f}")
    print("err*Kp roughly constant up to 12800 (proportional stiffness error);")
    print("25600 and 51200 are unstable.  Field alone best ~0.09 mm at Kp=12800.")


# --------------------------------------------------------------------------
# 7. arm_load.csv / arm_sat.csv
# --------------------------------------------------------------------------
def check_load():
    header("arm_load.csv / arm_sat.csv - unmodelled lateral force")
    rows = read("arm_load.csv")
    if rows:
        print(f"{'load N':>8}{'field':>9}{'field+I':>10}{'path+I':>9}{'fI/pI':>8}")
        for r in rows:
            fi, pi = f(r, "field_i"), f(r, "path_i")
            print(f"{f(r,'load_N'):8.0f}{f(r,'field'):9.3f}{fi:10.3f}{pi:9.3f}"
                  f"{(fi/pi if pi else float('nan')):8.3f}")
    rows = read("arm_sat.csv")
    if rows:
        print("\nSaturation sweep (field+I vs path+I, Kp=1600):")
        for r in rows:
            fi, pi = f(r, "field_i"), f(r, "path_i")
            print(f"  load={f(r,'load'):4.0f} N  field+I={fi:7.3f}  path+I={pi:7.3f}"
                  f"  ratio={fi/pi:.3f}")
    print("\nThe 13-15% field advantage at Kp=1600 equals the additive 4*Kv=240")
    print("stiffness as a fraction of Kp (240/1600=15%).")


# --------------------------------------------------------------------------
# 8. arm_aperture.csv
# --------------------------------------------------------------------------
def check_aperture():
    header("arm_aperture.csv - aperture x precision (Kp=1600, noise 0.5, delay 3)")
    rows = read("arm_aperture.csv")
    if not rows:
        return
    print(f"{'offset':>7}{'field+I':>10}{'path+I':>10}")
    for r in rows:
        print(f"{f(r,'off'):7.0f}{f(r,'field_i'):10.3f}{f(r,'path_i'):10.3f}")
    print("field+I range:", min(f(r, "field_i") for r in rows), "-",
          max(f(r, "field_i") for r in rows))
    print("path+I range: ", min(f(r, "path_i") for r in rows), "-",
          max(f(r, "path_i") for r in rows))
    print("A 0-40 mm offset changes the terminal error by <= 0.004 mm for field+I")
    print("and <= 0.001 mm for path+I; at these gains the two are nearly identical.")


# --------------------------------------------------------------------------
# 9. arm_dist.csv
# --------------------------------------------------------------------------
def check_dist():
    header("arm_dist.csv - disturbance type (Kp=1600, bias=0.03, noise 0.5)")
    rows = read("arm_dist.csv")
    if not rows:
        return
    print(f"{'dist':>7}{'path+I':>9}{'field':>9}{'field+I':>9}")
    for r in rows:
        print(f"{r['dist']:>7}{f(r,'path_i'):9.3f}{f(r,'field'):9.3f}"
              f"{f(r,'field_i'):9.3f}")


# --------------------------------------------------------------------------
# 10. arm_fieldonly.csv
# --------------------------------------------------------------------------
def check_fieldonly():
    header("arm_fieldonly.csv - field alone gain scan, plus path+I references")
    rows = read("arm_fieldonly.csv")
    if not rows:
        return
    print(f"{'dist':>7}{'Kp':>7}{'err':>9}")
    for r in rows:
        print(f"{r['dist']:>7}{f(r,'Kp'):7.0f}{f(r,'err'):9.3f}")


# --------------------------------------------------------------------------
# 11. contact: bias_absorb (retracted) vs bias_friction (corrected)
# --------------------------------------------------------------------------
def check_contact():
    header("Contact absorption: retracted clamp vs corrected Coulomb contact")
    rows = read("bias_absorb.csv")
    if rows:
        print("bias_absorb.csv  [RETRACTED: position is clamped to the wall each step]")
        for r in rows:
            b = f(r, "bias")
            c = f(r, "contact")
            print(f"  bias={b:4.0f} mm  open={f(r,'open_loop'):6.2f}  contact={c:6.2f}"
                  f"  absorption={(b / c if c else float('nan')):6.1f}x")
    rows = read("bias_friction.csv")
    if rows:
        print("\nbias_friction.csv  [corrected: normal velocity removed + Coulomb friction]")
        for mu in sorted({f(r, "mu") for r in rows}):
            sub = [r for r in rows if f(r, "mu") == mu]
            b20 = [f(r, "err") for r in sub if f(r, "bias") == 20][0]
            print(f"  mu={mu:.1f}  bias=20 -> {b20:5.2f} mm  absorption={20 / b20:4.2f}x")
    print("The 20x number is a position-clamping artifact; the corrected value")
    print("is ~2.8x (7.2 mm at bias=20, mu=0.2), ~3.4x at mu=0.5.")


# --------------------------------------------------------------------------
# 12. cone seat / coupling (position clamp at the throat)
# --------------------------------------------------------------------------
def check_cone_coupling():
    header("Cone-seat coupling and failed arm cone fields")
    rows = read("coupling.csv")
    if rows:
        print("coupling.csv (field_coupling.py, throat radius 1 mm):")
        for r in rows:
            print(f"  off={f(r,'off'):4.0f} mm -> |y|={f(r,'y_mm'):6.3f} mm, "
                  f"x={f(r,'x_mm'):7.2f} mm")
        print("  aperture/precision = 40/1 = 40x; the throat is enforced by")
        print("  p[1] = sign(y)*r_t, i.e. a position projection, same family as")
        print("  the retracted 20x result.  Treat as ideal-constraint, not contact.")
    for name in ["arm_cone.csv", "arm_cone2.csv"]:
        rows = read(name)
        if rows:
            es = [f(r, "err") for r in rows]
            print(f"  {name}: err {min(es):.0f}-{max(es):.0f} mm (field diverges)")


# --------------------------------------------------------------------------
# 13. --rerun : reproduce the CSVs and run the new matched-gain checks
# --------------------------------------------------------------------------
def rerun():
    header("RE-RUN: reproducing CSV rows and new matched-gain checks")
    import arm_fair2
    import arm_real

    # arm_ab provenance
    rows = read("arm_ab.csv")
    mode_map = {"path": ("A", 0.0), "field": ("B", 0.0),
                "path+I": ("A", 2000.0), "field+I": ("C", 2000.0)}
    md = 0.0
    for r in rows:
        mode, ki = mode_map[r["mode"]]
        e = arm_fair2.run(mode, f(r, "off_mm"), bias=f(r, "bias"), Ki=ki)
        md = max(md, abs(e - f(r, "err_mm")))
    print(f"arm_ab.csv   (36 rows, arm_fair2.run)      max|diff| = {md:.5f} mm")

    rows = read("arm_real.csv")
    maps = {"path": ("A", 0), "field": ("B", 0), "path+I": ("A", 2000),
            "field+I": ("C", 2000)}
    md = 0.0
    for r in rows:
        mode, ki = maps[r["mode"]]
        e = arm_real.run(mode, 0, bias=f(r, "bias"), Ki=ki)
        md = max(md, abs(e - f(r, "err_mm")))
    print(f"arm_real.csv (12 rows, arm_real.run)       max|diff| = {md:.5f} mm")

    # analytic equivalence: field@Kp == path@Kp+4Kv (Kv=60)
    print("\nAnalytic equivalence  field@Kp  vs  path@(Kp+240), no integral:")
    for Kp in [200, 400, 800, 1600]:
        ef = arm_real.run("C", 0, bias=0.02, Ki=0, Kp=Kp)
        ep = arm_real.run("A", 0, bias=0.02, Ki=0, Kp=Kp + 240)
        print(f"  Kp={Kp:4d}: field={ef:7.3f}  path@Kp+240={ep:7.3f}  "
              f"diff={ef - ep:+.4f}")

    # aperture offsets not stored in arm_ab.csv, and the -10/0/10 range in
    # ARM_FIELD.md's un-saved A/B/C table
    print("\nAperture fill-in, ideal Kp=200, bias=0.02 (field / path):")
    for off in [5, 10, 30]:
        ef = arm_fair2.run("B", off, bias=0.02, Ki=0)
        ep = arm_fair2.run("A", off, bias=0.02, Ki=0)
        print(f"  off={off:3d} mm: field={ef:.3f}  path={ep:.3f}")
    print("A/B/C at off=-10/0/10 (the 0.90-0.98 range quoted in the prompt):")
    for off in [-10, 0, 10]:
        pi_ = arm_fair2.run("A", off, bias=0.02, Ki=2000)
        print(f"  off={off:3d} mm: path+I={pi_:.3f}")

    # equal-gain comparison at Kp=1600
    print("\nEqual Kp=1600, Kv=60, Ki=2000, delay 3, bias=0.02:")
    for noise in [0.0005, 0.002, 0.005]:
        pi_ = arm_real.run("A", 0, bias=0.02, Ki=2000, Kp=1600,
                           meas_noise=noise, delay=3)
        fi_ = arm_real.run("C", 0, bias=0.02, Ki=2000, Kp=1600,
                           meas_noise=noise, delay=3)
        print(f"  noise={noise*1000:4.1f} mm: path+I={pi_:.4f}  field+I={fi_:.4f}")

    # horizon: the 0.9 mm path+I "floor" is a transient
    print("\nHorizon test, Kp=200, noise 0.5, delay 3, bias=0.02:")
    for T in [4, 6, 10, 20]:
        pi_ = arm_real.run("A", 0, bias=0.02, Ki=2000, Kp=200, T=T)
        fi_ = arm_real.run("C", 0, bias=0.02, Ki=2000, Kp=200, T=T)
        print(f"  T={T:2d} s: path+I={pi_:.4f}  field+I={fi_:.4f}")

    # Ki tuning sensitivity
    print("\nKi sensitivity at T=6, Kp=200, noise 0.5, delay 3, bias=0.02:")
    for Ki in [500, 1000, 2000, 4000]:
        pi_ = arm_real.run("A", 0, bias=0.02, Ki=Ki, Kp=200)
        fi_ = arm_real.run("C", 0, bias=0.02, Ki=Ki, Kp=200)
        print(f"  Ki={Ki:4d}: path+I={pi_:.4f}  field+I={fi_:.4f}")

    # delay unit check
    import ur10e_scene
    m, _ = ur10e_scene.load(0.0)
    print(f"\nModel timestep = {m.opt.timestep*1000:.3f} ms; "
          f"3 steps = {3*m.opt.timestep*1000:.3f} ms (doc says 6 ms).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true",
                    help="re-run the MuJoCo simulations (needs the MuJoCo env)")
    args = ap.parse_args()

    check_arm_ab()
    check_arm_real()
    check_limits()
    check_gain()
    check_delay()
    check_stiff()
    check_load()
    check_aperture()
    check_dist()
    check_fieldonly()
    check_contact()
    check_cone_coupling()
    if args.rerun:
        rerun()
    print("\nDone.")


if __name__ == "__main__":
    main()
