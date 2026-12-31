#!/usr/bin/env python3
"""Analysis for round 17: colored/quantized velocity noise, held-out
schedule re-tuning, and ten-seed Table I.  Reads
experiments/data/field_sched_runs17.csv and writes
experiments/data/field_sched_stats17.txt.

CPU only; no simulation.  Usage: python analyze17.py
"""
import csv
import math
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "experiments", "data", "field_sched_runs17.csv")
OUT = os.path.join(HERE, "experiments", "data", "field_sched_stats17.txt")
CONDS = ["dc", "noise", "2hz"]
TAUS = [0.0, 2.0, 20.0, 200.0]
QS = [0.0, 0.001, 0.005, 0.01]

_ROWS = None


def rows():
    global _ROWS
    if _ROWS is None:
        with open(CSV, newline="", encoding="utf-8") as f:
            _ROWS = list(csv.DictReader(f))
    return _ROWS


def data(exp, name, tag):
    d = {}
    for r in rows():
        if r["experiment"] == exp and r["name"] == name and r["tag"] == tag:
            v = r.get("pose_rms_mm", "")
            if v not in ("", None):
                d[int(r["seed"])] = float(v)
    return d


def mean_sd(d):
    v = np.array([x for x in d.values() if np.isfinite(x)])
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def paired(exp, a, b, tag):
    da, db = data(exp, a, tag), data(exp, b, tag)
    seeds = sorted(set(da) & set(db))
    diff = np.array([da[s] - db[s] for s in seeds])
    if len(diff) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan"), len(diff)
    t, p = stats.ttest_rel([da[s] for s in seeds], [db[s] for s in seeds])
    return float(np.mean(diff)), float(np.std(diff, ddof=1)), float(t), float(p), len(diff)


def fmt(v):
    return "%.4f" % v


def dump_table1(fh):
    print("\n===== TABLE I: field vs path, 10 seeds, T=20, window RMS =====", file=fh)
    for Kp in (200, 400, 800, 1600):
        tag = "Kp%d" % Kp
        for nm in ("field", "path", "path+240"):
            m, s, n = mean_sd(data("table1", nm, tag))
            print("%-9s %-8s mean=%.4f sd=%.4f n=%d"
                  % (tag, nm, m, s, n), file=fh)
        for other in ("path", "path+240"):
            md, sd, t, p, n = paired("table1", "field", other, tag)
            print("  field - %-8s diff=%+.4f sd=%.4f t=%+.2f p=%.3g n=%d"
                  % (other, md, sd, t, p, n), file=fh)


def dump_color(fh):
    for dim in ("2d", "6d"):
        exp = "color" + dim
        print("\n===== COLORED/QUANTIZED (sigma=0.005), %s =====" % dim.upper(),
              file=fh)
        for cond in CONDS:
            print("-- condition %s: mean vel_sens (const4000 / radius) --" % cond,
                  file=fh)
            print("tau\\q  " + "".join("%12s" % ("q=%g" % q) for q in QS),
                  file=fh)
            for tau in TAUS:
                cells = []
                for q in QS:
                    tag = "t%g_q%g_%s" % (tau, q, cond)
                    mv = mean_sd(data(exp, "velsens", tag))[0]
                    mc = mean_sd(data(exp, "const4000", tag))[0]
                    mr = mean_sd(data(exp, "sched", tag))[0]
                    cells.append("%.4f(%.3f/%.3f)" % (mv, mc, mr))
                print("t=%-4g " % tau + "".join("%24s" % c for c in cells),
                      file=fh)
        # dominance map over 3 conditions for each tau,q
        print("-- dominance map: 1=vel<=const4000 all3 & noise<; "
              "2=vel<=radius all3 & noise< (2D/6D) --", file=fh)
        print("tau\\q  " + "".join("%10s" % ("q=%g" % q) for q in QS),
              file=fh)
        for tau in TAUS:
            cells = []
            for q in QS:
                flags = []
                for other in ("const4000", "sched"):
                    ok = True
                    noise_strict = False
                    for cond in CONDS:
                        tag = "t%g_q%g_%s" % (tau, q, cond)
                        mv = mean_sd(data(exp, "velsens", tag))[0]
                        mo = mean_sd(data(exp, other, tag))[0]
                        ok = ok and (mv <= mo + 1e-12)
                        if cond == "noise":
                            noise_strict = mv < mo
                    flags.append("1" if ok and noise_strict else "0")
                cells.append("".join(flags))
            print("t=%-4g " % tau + "".join("%10s" % c for c in cells),
                  file=fh)
        # paired significance for noise, q=0 and q=0.01
        for q in (0.0, 0.01):
            for tau in TAUS:
                tag = "t%g_q%g_noise" % (tau, q)
                md, sd, t, p, n = paired(exp, "velsens", "const4000", tag)
                print("noise q=%-5g tau=%-5g diff=%+.4f t=%+.2f p=%.3g"
                      % (q, tau, md, t, p), file=fh)
    for dim in ("2d", "6d"):
        exp = "color_white" + dim
        print("\n===== WHITE/COLORED NOISE BOUNDARY, %s =====" % dim.upper(),
              file=fh)
        for sg in (0.0, 0.010, 0.016):
            for tau in TAUS:
                tag = "sg%g_t%g_noise" % (sg, tau)
                mv = mean_sd(data(exp, "velsens", tag))[0]
                mc = mean_sd(data(exp, "const4000", tag))[0]
                mr = mean_sd(data(exp, "sched", tag))[0]
                md, sd, t, p, n = paired(exp, "velsens", "const4000", tag)
                print("sigma=%-6g tau=%-5g vel=%.4f const=%.4f rad=%.4f "
                      "diff=%+.4f t=%+.2f p=%.3g"
                      % (sg, tau, mv, mc, mr, md, t, p), file=fh)
    for dim in ("2d", "6d"):
        exp = "color_q" + dim
        print("\n===== QUANTIZATION ONLY (sigma=0), %s =====" % dim.upper(),
              file=fh)
        for q in QS:
            for cond in CONDS:
                tag = "q%g_%s" % (q, cond)
                mv = mean_sd(data(exp, "velsens", tag))[0]
                mc = mean_sd(data(exp, "const4000", tag))[0]
                mr = mean_sd(data(exp, "sched", tag))[0]
                print("q=%-6g %-5s vel=%.4f const=%.4f rad=%.4f"
                      % (q, cond, mv, mc, mr), file=fh)


def parse_cfg(name):
    if name.startswith("vel_"):
        m = re.match(r"vel_K(\d+)_I(\d+)_v([0-9.]+)_fc([0-9.]+)$", name)
        if not m:
            return None
        return ("vel", float(m.group(1)), float(m.group(2)),
                float(m.group(3)), float(m.group(4)))
    if name.startswith("rad_"):
        m = re.match(r"rad_K(\d+)_I(\d+)_e([0-9.]+)_fc([0-9.]+)$", name)
        if not m:
            return None
        return ("rad", float(m.group(1)), float(m.group(2)),
                float(m.group(3)) / 1000.0, float(m.group(4)))
    return None


def sched_names():
    return [n for n in sorted({r["name"] for r in rows()
                               if r["experiment"] in
                               ("retune_ho", "retune_orig")})
            if n.startswith(("vel_", "rad_"))]


def dump_retune(fh):
    names = sched_names()
    base_ho = {c: mean_sd(data("retune_base_ho", "const4000", c))[0]
               for c in CONDS}
    base_or = {c: mean_sd(data("retune_base_orig", "const4000", c))[0]
               for c in CONDS}
    print("\n===== HELD-OUT RE-TUNING =====", file=fh)
    print("baseline const4000 held-out: " +
          " ".join("%s=%.4f" % (c, base_ho[c]) for c in CONDS), file=fh)
    print("baseline const4000 original: " +
          " ".join("%s=%.4f" % (c, base_or[c]) for c in CONDS), file=fh)
    for family in ("vel", "rad"):
        fam = [n for n in names if parse_cfg(n) and parse_cfg(n)[0] == family]
        ho = {}
        for n in fam:
            ho[n] = {c: mean_sd(data("retune_ho", n, c))[0] for c in CONDS}
        dom = [n for n in fam
               if all(ho[n][c] <= base_ho[c] + 1e-12 for c in CONDS)
               and ho[n]["noise"] < base_ho["noise"]]
        print("\n[%s] %d grid configs; %d dominate const4000 on all 3 "
              "held-out conditions" % (family, len(fam), len(dom)), file=fh)
        def _score(n):
            return sum(ho[n][c] / base_ho[c] for c in CONDS)
        if dom:
            dom.sort(key=lambda n: (_score(n), n))
            sel = dom[0]
        else:
            sel = min(fam, key=lambda n: (_score(n), n))
        print("selected (balanced: min sum of normalized held-out means): %s"
              % sel, file=fh)
        print("  held-out: " + " ".join("%s=%.4f" % (c, ho[sel][c])
                                        for c in CONDS), file=fh)
        orr = {c: mean_sd(data("retune_orig", sel, c))[0] for c in CONDS}
        print("  original: " + " ".join("%s=%.4f" % (c, orr[c])
                                        for c in CONDS), file=fh)
        # originals
        if family == "vel":
            orig = "vel_K6400_I400_v0.005_fc5"
        else:
            orig = "rad_K6400_I400_e0.3_fc5"
        if orig in fam:
            oh = {c: mean_sd(data("retune_ho", orig, c))[0] for c in CONDS}
            oo = {c: mean_sd(data("retune_orig", orig, c))[0] for c in CONDS}
            print("original constants: %s" % orig, file=fh)
            print("  held-out: " + " ".join("%s=%.4f" % (c, oh[c])
                                            for c in CONDS), file=fh)
            print("  original: " + " ".join("%s=%.4f" % (c, oo[c])
                                            for c in CONDS), file=fh)
            print("  selected params=%s original params=%s"
                  % (parse_cfg(sel), parse_cfg(orig)), file=fh)
        # paired selected vs const4000 on original seeds
        for c in CONDS:
            da = data("retune_orig", sel, c)
            db = data("retune_base_orig", "const4000", c)
            seeds = sorted(set(da) & set(db))
            a = [da[s] for s in seeds]
            b = [db[s] for s in seeds]
            d = np.array(a) - np.array(b)
            if len(d) > 1:
                t, p = stats.ttest_rel(a, b)
                print("  orig pair selected-const4000 %s: diff=%+.4f "
                      "t=%+.2f p=%.3g" % (c, float(np.mean(d)), t, p),
                      file=fh)
        # sensitivity: noise-only extreme among dominating configurations
        if dom:
            nmin = min(dom, key=lambda n: (ho[n]["noise"], n))
            print("noise-only extreme: %s (dc=%.4f noise=%.4f 2hz=%.4f)"
                  % (nmin, ho[nmin]["dc"], ho[nmin]["noise"],
                     ho[nmin]["2hz"]), file=fh)
        # top 10 held-out by balanced score
        top = sorted(dom if dom else fam, key=lambda n: (_score(n), n))[:10]
        print("top-10 held-out by balanced score:", file=fh)
        for n in top:
            print("  %-28s %s" % (n, " ".join(
                "%s=%.4f" % (c, ho[n][c]) for c in CONDS)), file=fh)


def dump_design(fh):
    print("\n===== DESIGN SUMMARY =====", file=fh)
    for b in ("color2d", "color6d", "color_white2d", "color_white6d",
              "color_q2d", "color_q6d", "retune_ho", "retune_orig",
              "retune_base_ho", "retune_base_orig", "table1"):
        n = len([r for r in rows() if r["experiment"] == b])
        print("%-16s rows=%d" % (b, n), file=fh)


def main():
    lines = []
    with open(OUT, "w", encoding="utf-8") as fh:
        dump_design(fh)
        dump_table1(fh)
        dump_color(fh)
        dump_retune(fh)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
