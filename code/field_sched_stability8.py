#!/usr/bin/env python3
"""Round-8 explanatory stability note (not a proof, no controller change).

Three pieces, all on the frozen task-space model m s^2 + b s with
C(s) = Kp + Kv s and a fractional delay Td (Td need not be an integer number
of 1 ms steps here; the real hardware/sampled loop is what limits the observed
frontier):

  1. fractional-delay critical Td for several frozen Kp, including the two
     branches of the schedule (Kout=6400, Kin=400).
  2. time-varying gain: the delay frontier of the schedule equals the high
     branch's frontier, so a frozen-branch argment cannot explain it.  We
     report the branch margins and the branch residence fractions measured in
     round 7; a switching-stability proof is left open.
  3. describing function for torque saturation.  A memoryless saturation has
     N(A) in [0,1] and zero phase.  If the *unsaturated* scalar loop at the
     tested delay is stable (all tested Kp at d=3 ms are), then N<=1 makes the
     effective loop even more stable, so the scalar DF predicts no limit
     cycle.  The observed saturation failures must therefore come from
     joint-space torque-budget/gravity-compensation effects (J^T and
     qfrc_bias are clipped together), not from a static gain reduction.
"""
import math

M_TASK = 1.9
B_TASK = 20.0
KV = 60.0
DT = 0.001


def delay_margin(Kp, m=M_TASK, b=B_TASK, Kv=KV):
    lo, hi = 1e-4, 1e5
    for _ in range(200):
        w = 0.5 * (lo + hi)
        if math.hypot(Kp, Kv * w) > w * math.sqrt((m * w) ** 2 + b * b):
            lo = w
        else:
            hi = w
    w = 0.5 * (lo + hi)
    det = Kp * Kp + (Kv * w) ** 2
    rhs0, rhs1 = m * w * w, -b * w
    c = (rhs0 * Kp - rhs1 * (Kv * w)) / det
    s = (Kp * rhs1 + (Kv * w) * rhs0) / det
    th = math.atan2(s, c)
    if th < 0:
        th += 2.0 * math.pi
    return w, th / w


def kp_crit_at_delay(Td):
    """Largest Kp with delay margin >= Td (bisection in Kp)."""
    lo, hi = 100.0, 200000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if delay_margin(mid)[1] >= Td:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def describe_saturation(x):
    """N(A) for a hard clip; x = input amplitude / clip level."""
    if x <= 1.0:
        return 1.0
    return (2.0 / math.pi) * (math.asin(1.0 / x)
                              + (1.0 / x) * math.sqrt(max(0.0, 1.0 - 1.0 / x ** 2)))


def main():
    lines = []
    lines.append("Round-8 explanatory stability note (frozen task-space model)")
    lines.append("m=%.2f kg, b=%.1f N s/m, Kv=%.0f, dt=1 ms"
                 % (M_TASK, B_TASK, KV))
    lines.append("")
    lines.append("1) fractional-delay critical Td (linear, no saturation):")
    lines.append("   Kp        wc(rad/s)   Td_crit(ms)   Td_crit(steps)")
    for kp in [400, 1000, 2500, 4000, 5000, 6400, 8000, 10000, 12000]:
        w, T = delay_margin(kp)
        lines.append("   %-9d %-11.2f %-13.2f %-14.2f"
                     % (kp, w, T * 1000.0, T / DT))
    lines.append("")
    lines.append("   schedule branches: Kin=400 -> %.1f ms, Kout=6400 -> %.1f ms"
                 % (delay_margin(400)[1] * 1000.0,
                    delay_margin(6400)[1] * 1000.0))
    lines.append("   linear Kp_crit at Td=3 ms  : %.0f"
                 % kp_crit_at_delay(0.003))
    lines.append("   linear Kp_crit at Td=6 ms  : %.0f"
                 % kp_crit_at_delay(0.006))
    lines.append("   linear Kp_crit at Td=10 ms : %.0f"
                 % kp_crit_at_delay(0.010))
    lines.append("")
    lines.append("2) time-varying gain:")
    lines.append("   Each frozen branch has the Td_crit above.  The schedule's")
    lines.append("   observed delay frontier (round 7) equals the const6400")
    lines.append("   frontier, i.e. the high branch dominates, but a switched")
    lines.append("   system can be unstable even when both frozen branches are")
    lines.append("   stable; no switching-stability proof is claimed.")
    lines.append("   round-7 branch residence r_sched<e0 (all-time fraction):")
    for f, frac in [(0.5, 0.526), (1.0, 0.513), (2.0, 0.497),
                    (6.0, 0.410), (10.0, 0.918)]:
        lines.append("     %5.1f Hz: %.3f" % (f, frac))
    lines.append("")
    lines.append("3) describing function of a torque clip at the scalar loop:")
    lines.append("   x=A/clip   N(A)")
    for x in [0.8, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]:
        lines.append("   %-9.1f %.4f" % (x, describe_saturation(x)))
    lines.append("")
    lines.append("   Since N<=1 and every tested fixed gain at d=3 ms is")
    lines.append("   linearly stable (Kp < Kp_crit), the scalar DF predicts no")
    lines.append("   self-sustained limit cycle from saturation alone.  The")
    lines.append("   observed low-tau_max limit cycles are therefore a")
    lines.append("   joint-space/torque-budget effect (J^T and qfrc_bias are")
    lines.append("   clipped together); the scalar DF is informative only as a")
    lines.append("   negative result, not as a stability certificate.")
    lines.append("")
    lines.append("   This is explanatory only and is not used as evidence for")
    lines.append("   or against the filtered-state schedule.")
    text = "\n".join(lines)
    print(text)
    with open("experiments/data/field_sched_stability8.txt", "w",
              encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
