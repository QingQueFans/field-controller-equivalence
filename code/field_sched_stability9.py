#!/usr/bin/env python3
"""Round-9 explanatory stability study: frozen vs switched gains.

The schedule picks Kp between Kin=400 and Kout=6400.  A frozen-branch delay
margin is not a stability proof for the switched system.  Here we build the
*exact sampled-data* linear loop

    m p'' + b p' = -Kp p(t - d dt) - Kv p'(t - d dt),   dt = 1 ms

with a ZOH plant and an integer d-step torque delay, then:

  1. frozen spectral radius vs delay for Kp = 400/2500/4000/6400;
  2. joint spectral radius (JSR) of the two-gain set {400, 6400} (products
     up to length L); JSR > 1 means some switching sequence destabilises;
  3. a common quadratic Lyapunov certificate (sufficient for arbitrary
     switching) when a single P with A_i^T P A_i < P exists;
  4. periodic switching at the 2 Hz disturbance with the measured branch
     residence fraction (~50% low branch), as a Floquet multiplier.

All of this is linear and explanatory: it omits saturation, the 5 Hz
scheduling filter state and the nonlinear gate.  It is compared with the
observed 2D/6D delay frontiers (FIELD_SCHED_ITERATION sections 16-17).
"""
import math

import numpy as np
from scipy import linalg

M_TASK = 1.9
B_TASK = 20.0
KV = 60.0
DT = 0.001
KIN, KOUT = 400.0, 6400.0


def plant_zoh(m=M_TASK, b=B_TASK, dt=DT):
    Ac = np.array([[0.0, 1.0], [0.0, -b / m]])
    Bc = np.array([[0.0], [1.0 / m]])
    M = np.zeros((3, 3))
    M[:2, :2] = Ac
    M[:2, 2] = Bc[:, 0]
    E = linalg.expm(M * dt)
    return E[:2, :2], E[:2, 2]


def build_A(Kp, d, Kv=KV):
    """State [p_k,v_k, p_{k-1},v_{k-1},...,p_{k-d},v_{k-d}]."""
    Ad, Bd = plant_zoh()
    n = 2 * (d + 1)
    A = np.zeros((n, n))
    A[:2, :2] = Ad
    A[:2, -2] += Bd * (-Kp)
    A[:2, -1] += Bd * (-Kv)
    if n > 2:
        A[2:, :n - 2] = np.eye(n - 2)
    return A


def stable_d_max(Kp, dmax=60):
    last = 0
    for d in range(0, dmax + 1):
        r = float(np.max(np.abs(np.linalg.eigvals(build_A(Kp, d)))))
        if r < 1.0:
            last = d
        elif d > last + 1:
            break
    return last


def frozen(d, Kps=(400.0, 2500.0, 4000.0, 6400.0)):
    return {kp: float(np.max(np.abs(np.linalg.eigvals(build_A(kp, d)))))
            for kp in Kps}


def jsr(d, L=9):
    """Lower bound on the JSR from products up to length L."""
    A1 = build_A(KIN, d)
    A2 = build_A(KOUT, d)
    prods = [np.eye(A1.shape[0])]
    best = {0: 1.0}
    for k in range(1, L + 1):
        nxt = []
        for P in prods:
            nxt.append(P @ A1)
            nxt.append(P @ A2)
        prods = nxt
        mx = max(float(np.max(np.abs(np.linalg.eigvals(P))))
                 for P in prods)
        best[k] = mx
    vals = [best[k] ** (1.0 / k) for k in range(1, L + 1)]
    return max(vals), vals, best


def common_lyap(d, Kv=KV):
    """Try a common quadratic Lyapunov function for {A(400), A(6400)}."""
    A1 = build_A(KIN, d)
    A2 = build_A(KOUT, d)
    cands = []
    for trip in (A1, A2):
        try:
            P = linalg.solve_discrete_lyapunov(trip.T, np.eye(trip.shape[0]))
            cands.append(P)
        except Exception:
            pass
    if len(cands) == 2:
        cands.append(cands[0] + cands[1])
        cands.append(cands[0] - cands[1] if False else cands[0])
    ok = []
    for i, P in enumerate(cands):
        try:
            e1 = np.linalg.eigvalsh(A1.T @ P @ A1 - P)
            e2 = np.linalg.eigvalsh(A2.T @ P @ A2 - P)
            ok.append((i, float(e1.max()), float(e2.max()),
                       bool(e1.max() < 0 and e2.max() < 0)))
        except Exception:
            ok.append((i, float("inf"), float("inf"), False))
    feasible = any(o[3] for o in ok)
    return feasible, ok


def periodic_switch(d, f_switch=2.0, duty=0.5, Kps=(KIN, KOUT)):
    """Floquet multiplier of a square-wave gain at f_switch."""
    Tsw = 1.0 / f_switch
    n_low = int(round(duty * Tsw / DT))
    n_high = int(round((1.0 - duty) * Tsw / DT))
    A1 = build_A(Kps[0], d)
    A2 = build_A(Kps[1], d)
    P = np.eye(A1.shape[0])
    for _ in range(n_low):
        P = A1 @ P
    for _ in range(n_high):
        P = A2 @ P
    return float(np.max(np.abs(np.linalg.eigvals(P))))


def main():
    lines = []
    lines.append("Round-9 switched-gain stability note (explanatory, linear)")
    lines.append("sampled-data loop m=%.2f, b=%.1f, Kv=%.0f, dt=1 ms, "
                 "integer d-step torque delay" % (M_TASK, B_TASK, KV))
    lines.append("")

    lines.append("1) frozen stability vs integer delay (spectral radius):")
    lines.append("   d(steps)  A(400)     A(2500)    A(4000)    A(6400)")
    for d in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 14]:
        fr = frozen(d)
        lines.append("   %-9d %-10.4f %-10.4f %-10.4f %-10.4f"
                     % (d, fr[400.0], fr[2500.0], fr[4000.0], fr[6400.0]))
    lines.append("   max stable integer delay: "
                 + ", ".join("Kp=%d -> d=%d" % (kp, stable_d_max(kp))
                             for kp in (400, 2500, 4000, 6400)))
    lines.append("   (continuous fractional margins from round 8: "
                 "Kp=400 33.5 ms, 2500 13.0, 4000 8.8, 6400 5.8)")
    lines.append("")

    lines.append("2) joint spectral radius of {A(400), A(6400)} "
                 "(products up to L=8):")
    lines.append("   d    JSR_L    max rho(prod of length k), k=1..8")
    for d in [2, 3, 4, 6, 8, 10, 11, 12, 13, 14, 16]:
        j, vals, best = jsr(d, L=8)
        lines.append("   %-4d %-9.4f %s"
                     % (d, j, " ".join("%.3f" % best[k]
                                       for k in range(1, 9))))
    lines.append("   JSR > 1 means a switching sequence is unstable even "
                 "if both frozen branches are stable.")
    lines.append("")

    lines.append("3) common quadratic Lyapunov certificate "
                 "(A_i^T P A_i < P for both branches):")
    for d in [1, 2, 3, 4, 5, 6]:
        feas, detail = common_lyap(d)
        worst = max(o[2] for o in detail) if detail else float("nan")
        lines.append("   d=%-2d feasible=%-5s  worst max eig "
                     "(A2^T P A2 - P) over candidates = %.4f"
                     % (d, feas, worst))
    lines.append("   A feasible P is a sufficient (not necessary) "
                 "arbitrary-switching certificate for the sampled loop.")
    lines.append("")

    lines.append("4) periodic gain square-wave at 2 Hz, 50% duty "
                 "(Floquet multiplier over one 0.5 s period):")
    lines.append("   d    multiplier")
    for d in [2, 3, 4, 6, 8, 10, 12, 13, 14]:
        lines.append("   %-4d %.4f" % (d, periodic_switch(d)))
    lines.append("")
    lines.append("Comparison with observed frontiers (2 Hz true-position RMS, "
                 "rounds 6-7): 2D sched/const6400 first all-fail d=13; "
                 "6D sched/const6400 d=11.  The frozen high branch and the "
                 "sampled loop's frozen boundary are the relevant scale; "
                 "switching adds a conservative (arbitrary-switching) "
                 "instability region, but the observed frontier stays with "
                 "the high-gain branch.  The 5 Hz scheduling filter limits "
                 "how fast the gain can switch, so arbitrary switching is "
                 "pessimistic; it is not a proof for the real schedule.")
    text = "\n".join(lines)
    print(text)
    with open("experiments/data/field_sched_stability9.txt", "w",
              encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
