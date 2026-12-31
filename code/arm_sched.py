"""Direct gain-scheduled PD vs the velocity-reference capture field.

The field law of arm_real.py / arm_fair2.py, once inside the 60 mm gate,

    vr = 10*e              if r < rp
    vr = 4*e               otherwise          (since 5r < 0.5 for r < 0.06)

is exactly a scheduled proportional gain

    F = (Kp + 4*Kv)*e - Kv*vee + Ki*integ     (rp <= r < 60 mm)
    F = (Kp + 10*Kv)*e - Kv*vee + Ki*integ    (r < rp).

This script exposes that as a direct schedule K_eff(e)*e - Kv*vee, so a
schedule can be designed without a velocity reference.  Modes:

    T : target-hold PD with constant Kp           (matched-gain baseline)
    A : original path-tracking PD                 (reference trajectory)
    F : original field (same law as arm_real.py)  (with optional integral)
    S : direct scheduled PD with K_eff(r)

All modes share the same plant, noise, delay, saturation and bias code as
arm_real.py.  Steady-state/AC metrics are measured over the last `win` seconds
of the run, not at a single terminal sample: a terminal snapshot of a 2 Hz
error is phase-dependent and is not a steady-state amplitude.

Example
-------
    python arm_sched.py              # small validation table
    from arm_sched import run, field_spec, gauss_spec
"""
import math
import sys

import mujoco
import numpy as np

sys.path.insert(0, "/mnt/backup/qingque_tbc")
from ur10e_scene import X0, ik, load


def ref_at(start, goal, t, Tr=2.0):
    if t >= Tr:
        return goal.copy(), np.zeros(2)
    s = t / Tr
    s = s * s * (3 - 2 * s)
    return start + (goal - start) * s, (goal - start) * (6 * s * (1 - s) / Tr)


def field_spec(Kp, Kv, rp=0.0005):
    """The field's exact effective-gain schedule K_eff(r)."""
    return {"type": "field", "Kout": Kp + 4.0 * Kv, "Kin": Kp + 10.0 * Kv,
            "e0": rp, "p": 2.0}


def gauss_spec(Kout, Kin, e0):
    """Smooth schedule: high gain near zero, decaying to Kout."""
    return {"type": "gauss", "Kout": Kout, "Kin": Kin, "e0": e0, "p": 2.0}


def power_spec(Kout, Kin, e0, p=2.0):
    return {"type": "power", "Kout": Kout, "Kin": Kin, "e0": e0, "p": p}


def logistic_spec(Kout, Kin, e0, w):
    return {"type": "logistic", "Kout": Kout, "Kin": Kin, "e0": e0, "w": w}


def keff(spec, r):
    t = spec["type"]
    Kout, Kin, e0 = spec["Kout"], spec["Kin"], spec["e0"]
    if t == "field":
        return Kin if r < e0 else Kout
    if t == "gauss":
        return Kout + (Kin - Kout) * math.exp(-((r / e0) ** spec.get("p", 2.0)))
    if t == "power":
        return Kout + (Kin - Kout) / (1.0 + (r / e0) ** spec.get("p", 2.0))
    if t == "logistic":
        return Kout + (Kin - Kout) / (1.0 + math.exp((r - e0) / spec["w"]))
    if t == "const":
        return Kout
    raise ValueError(t)


def run(mode="T", Kp=1600.0, Kv=60.0, Ki=0.0, Kp_const=None, spec=None,
        bias=0.02, T=20.0, off_mm=0.0, tau_max=80.0, meas_noise=0.0005,
        delay=3, seed=0, rp=0.0005, dist="const", pload=0.0, win=2.0,
        gate=0.06, ctrl_fc=0.0):
    """Run one trial.

    mode T : hold the goal with constant `Kp_const` (default Kp).
    mode A : track the 2 s smoothstep reference with constant `Kp_const`.
    mode F : field; `Kp` is the base gain and `rp` the pocket radius.
    mode S : direct schedule `spec`; `Kp` is used only outside the 60 mm gate.

    Returns a dict: final |e|, window RMS/mean/max of |e| (mm), and the
    number of in-gate samples in the window.
    """
    m, d = load(0.0)
    m.actuator_gainprm[:, 0] = 0
    m.actuator_biasprm[:, :3] = 0
    rng = np.random.default_rng(seed)
    goal = np.array([X0 + 0.022, 0.0])
    start = goal + np.array([-0.10, off_mm / 1000.0])
    q, _ = ik(m, d, (start[0], start[1], 0.20), zdir=(0, 0, -1), restarts=4)
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    integ = np.zeros(2)
    dt = m.opt.timestep
    buf = []
    tau_prev = np.zeros(6)
    p_filt = np.array(d.site_xpos[site][:2])
    p_state = p_filt.copy()
    p_ctrl = p_filt.copy()
    sched_fc = (spec or {}).get("sched_fc", 0.0)
    nwin = int(round(win / dt))
    ewin = []
    onwin = 0
    for k in range(int(T / dt)):
        t = k * dt
        mujoco.mj_forward(m, d)
        p_act = np.array(d.site_xpos[site][:2])
        p_raw = p_act + rng.normal(0, meas_noise, 2)
        p = p_raw
        p_filt = p.copy()
        if sched_fc > 0:
            p_state += (p - p_state) * (1.0 - math.exp(-2 * math.pi * sched_fc * dt))
        if ctrl_fc > 0:
            p_ctrl += (p - p_ctrl) * (1.0 - math.exp(-2 * math.pi * ctrl_fc * dt))
            p = p_ctrl
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, :6], jr[:, :6]])
        if dist == "sine":
            db = bias * math.sin(2 * math.pi * 2.0 * t)
        elif dist == "drift":
            db = bias * math.sqrt(t)
        else:
            db = bias
        vee = J[:2, :6] @ d.qvel[:6] + np.array([0.0, db])
        xr, vr = ref_at(start, goal, t)
        r = np.linalg.norm(goal - p)
        on = r < gate
        if mode in ("F", "S") and on:
            xr = goal.copy()
            if mode == "F":
                vr = (10.0 * (goal - p)) if r < rp else \
                     (0.8 * (goal - p) / (r + 1e-12) * min(0.5, 5 * r))
        if mode == "T":
            xr, vr = goal.copy(), np.zeros(2)
        e = xr - p
        if Ki > 0:
            integ = np.clip(integ + e * dt, -0.002, 0.002)
        if mode == "S":
            r_sched = float(np.linalg.norm(goal - p_state)) if sched_fc > 0 else r
            k_eff = keff(spec, r_sched) if on else Kp
            F = k_eff * e - Kv * vee + Ki * integ
        else:
            kp_use = (Kp_const if (mode in ("T", "A") and Kp_const is not None)
                      else Kp)
            F = kp_use * e + Kv * (vr - vee) + Ki * integ
        tau = np.clip(J.T @ np.concatenate([F, [0, 0, 0, 0]]) +
                      d.qfrc_bias[:6], -tau_max, tau_max)
        buf.append(tau)
        if len(buf) > delay:
            tau_prev = buf.pop(0)
        d.qfrc_applied[:6] = tau_prev if delay > 0 else tau
        if pload:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
            d.xfrc_applied[bid][:2] = [0.0, pload]
        mujoco.mj_step(m, d)
        if k >= int(T / dt) - nwin:
            ewin.append(float(np.linalg.norm(goal - p_act)))
            onwin += int(on)
    p = np.array(d.site_xpos[site][:2])
    ew = np.asarray(ewin)
    return {
        "final_mm": float(np.linalg.norm(goal - p) * 1000),
        "rms_mm": float(np.sqrt(np.mean(ew ** 2)) * 1000),
        "mean_mm": float(np.mean(ew) * 1000),
        "max_mm": float(np.max(ew) * 1000),
        "gate_frac": onwin / max(1, len(ewin)),
    }


def settle_time(mode="T", Kp=1600.0, Kv=60.0, Ki=0.0, Kp_const=None,
                spec=None, band=0.0001, bias=0.02, T=40.0, **kw):
    """First time |e| stays inside `band` until the end (None if never)."""
    # Reuse run for metrics; for the settle curve we need per-step error.
    # Re-implement a minimal loop only for DC cases.
    m, d = load(0.0)
    m.actuator_gainprm[:, 0] = 0
    m.actuator_biasprm[:, :3] = 0
    rng = np.random.default_rng(kw.get("seed", 0))
    goal = np.array([X0 + 0.022, 0.0])
    start = goal + np.array([-0.10, kw.get("off_mm", 0.0) / 1000.0])
    q, _ = ik(m, d, (start[0], start[1], 0.20), zdir=(0, 0, -1), restarts=4)
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    integ = np.zeros(2)
    dt = m.opt.timestep
    buf = []
    tau_prev = np.zeros(6)
    p_filt = np.array(d.site_xpos[site][:2])
    delay = kw.get("delay", 3)
    meas_noise = kw.get("meas_noise", 0.0005)
    tau_max = kw.get("tau_max", 80.0)
    lasts = []
    inside = False
    t_out = None
    for k in range(int(T / dt)):
        t = k * dt
        mujoco.mj_forward(m, d)
        p_act = np.array(d.site_xpos[site][:2])
        p_raw = p_act + rng.normal(0, meas_noise, 2)
        p = p_raw
        p_filt = p.copy()
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, :6], jr[:, :6]])
        vee = J[:2, :6] @ d.qvel[:6] + np.array([0.0, bias])
        xr, vr = ref_at(start, goal, t)
        r = np.linalg.norm(goal - p)
        on = r < 0.06
        if mode in ("F", "S") and on:
            xr = goal.copy()
            if mode == "F":
                vr = (10.0 * (goal - p)) if r < 0.0005 else \
                     (0.8 * (goal - p) / (r + 1e-12) * min(0.5, 5 * r))
        if mode == "T":
            xr, vr = goal.copy(), np.zeros(2)
        e = xr - p
        if Ki > 0:
            integ = np.clip(integ + e * dt, -0.002, 0.002)
        if mode == "S":
            r_sched = float(np.linalg.norm(goal - p_state)) if sched_fc > 0 else r
            k_eff = keff(spec, r_sched) if on else Kp
            F = k_eff * e - Kv * vee + Ki * integ
        else:
            F = Kp * e + Kv * (vr - vee) + Ki * integ
        tau = np.clip(J.T @ np.concatenate([F, [0, 0, 0, 0]]) +
                      d.qfrc_bias[:6], -tau_max, tau_max)
        buf.append(tau)
        if len(buf) > delay:
            tau_prev = buf.pop(0)
        d.qfrc_applied[:6] = tau_prev if delay > 0 else tau
        mujoco.mj_step(m, d)
        err = float(np.linalg.norm(goal - np.array(d.site_xpos[site][:2])))
        lasts.append(err)
        if err < band:
            if not inside:
                inside = True
                t_out = t
        else:
            inside = False
            t_out = None
    return t_out


if __name__ == "__main__":
    print("field", run("F", Kp=6400, Ki=0, dist="sine"))
    print("path@6640", run("A", Kp_const=6640, Ki=0, dist="sine"))
    print("direct field-equiv", run(
        "S", Kp=6400, spec=field_spec(6400, 60), dist="sine"))
    print("T@6640", run("T", Kp_const=6640, Ki=0, dist="sine"))
