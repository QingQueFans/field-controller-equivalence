#!/usr/bin/env python3
"""Round-6 linearised delay-margin check.

Closed-loop frozen-gain model (task space, one axis):
    m s^2 + b s + (Kp + Kv s) e^{-sTd} = 0
At s = jw, the magnitude condition fixes w; the phase condition then gives the
critical delay Td.  This is the linearised explanation for the observed
d_crit ordering (higher frozen Kp -> lower delay margin).  It is not a
stability proof for the sampled, saturated, gain-scheduled loop; the measured
first-instability delays are roughly 2x these numbers (ZOH + saturation +
filter), but the ordering and the ~1/Kp trend match.
"""
import math

M_TASK = 1.9   # kg, task-space inertia (round-5 identification)
B_TASK = 20.0  # N s/m, task-space damping (round-5 identification)
KV = 60.0
G = 9.81


def delay_margin(Kp, m=M_TASK, b=B_TASK, Kv=KV):
    lo, hi = 1e-4, 1e5
    for _ in range(200):
        w = 0.5 * (lo + hi)
        lhs = math.hypot(Kp, Kv * w)
        rhs = w * math.sqrt((m * w) ** 2 + b * b)
        if lhs > rhs:
            lo = w
        else:
            hi = w
    w = 0.5 * (lo + hi)
    # solve  Kp c + Kv w s = m w^2 ; -Kp s + Kv w c = -b w
    det = Kp * Kp + (Kv * w) ** 2
    rhs0, rhs1 = m * w * w, -b * w
    c = (rhs0 * Kp - rhs1 * (Kv * w)) / det
    s = (Kp * rhs1 + (Kv * w) * rhs0) / det
    th = math.atan2(s, c)
    if th < 0:
        th += 2.0 * math.pi
    return w, th / w


def main():
    lines = []
    lines.append("linearised delay margin (m=%.2f kg, b=%.1f N s/m, Kv=%.0f)"
                 % (M_TASK, B_TASK, KV))
    lines.append("Kp        wc(rad/s)  delay_margin(ms)  delay_margin(steps)"
                 "   (2D observed first-instability approx)")
    obs = {2500: "25 (20-30 window)", 4000: "~21-25", 5000: "~16-18",
           6400: "~10-12", 6640: "~10-12"}
    for Kp in [2500, 4000, 5000, 6400, 6640]:
        w, T = delay_margin(Kp)
        lines.append("%-9d %-10.2f %-17.2f %-23.2f %s"
                     % (Kp, w, T * 1000.0, T * 1000.0, obs.get(Kp, "")))
    lines.append("")
    lines.append("damping sensitivity (Kp=6400):")
    for b in [14.0, 20.0, 26.0]:
        w, T = delay_margin(6400, b=b)
        lines.append("  b=%.1f -> delay margin %.2f ms" % (b, T * 1000.0))
    lines.append("")
    lines.append("Frozen high branch of field6400 is Kout=6640 and of the "
                 "filtered schedule Kout=6400; both should inherit the "
                 "const6400/6640 delay boundary, and the observed frontiers "
                 "are within 1-2 steps of that.")
    text = "\n".join(lines)
    print(text)
    with open("experiments/data/field_sched_stability6.txt", "w",
              encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
