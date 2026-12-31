"""Augmented CPU-only simulator for the filtered-state schedule study.

Extends arm_sched.run with:
  * disturbance shapes: const, sine, drift, step, drop, ou (AR(1))
  * colored measurement noise (AR(1) on the measured position)
  * scheduling-state filters: lpf1 (same as arm_sched.sched_fc),
    butter2 (2nd-order Butterworth), kalman (steady-state alpha-beta /
    discrete Kalman for a double integrator), and "none" (raw error)
  * post-step recovery metrics (rec_max, rec_rms, settle time)

Everything else (plant, delay buffering, saturation, gate, true-position
windowed RMS) is identical to arm_sched.run.
"""
import fcntl
import math

import mujoco
import numpy as np
from scipy import linalg
from scipy import signal

from arm_sched import keff, ref_at
from ur10e_scene import X0, ik
from ur10e_scene import load as _load

# ur10e_scene.load() rewrites _assembly_scene.xml on every call.  Serialize
# model loading across worker processes so one process never parses a file
# that another has just truncated.
_LOCK_PATH = "/tmp/ur10e_scene_load.lock"


def load(e_mm=0.0, pillars=()):
    with open(_LOCK_PATH, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return _load(e_mm, pillars)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _make_butter(fc, dt):
    """2nd-order Butterworth low-pass as normalized (b, a)."""
    return signal.butter(2, fc, fs=1.0 / dt, btype="low", output="ba")


def _make_kalman(fc, dt):
    """Steady-state KF gains for p'' = w, measuring p.

    Continuous equivalent: natural frequency 2*pi*fc, damping 1/sqrt(2).
    Returns (K1, K2) in the alpha-beta form x0 += K1*r, x1 += K2*r.
    """
    wn = 2.0 * math.pi * fc
    q_c = wn ** 4            # process-noise spectral density, R = 1
    A = np.array([[1.0, dt], [0.0, 1.0]])
    C = np.array([[1.0, 0.0]])
    Q = q_c * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                        [dt ** 2 / 2.0, dt]])
    P = linalg.solve_discrete_are(A.T, C.T, Q, np.array([[1.0]]))
    K = P @ C.T @ np.linalg.inv(C @ P @ C.T + np.array([[1.0]]))
    return float(K[0, 0]), float(K[1, 0])


def run2(mode="S", Kp=6400.0, Kv=60.0, Ki=0.0, spec=None,
         bias=0.03, T=20.0, off_mm=0.0, tau_max=80.0, meas_noise=0.0005,
         delay=3, seed=0, rp=0.0005, dist="const", pload=0.0, win=2.0,
         gate=0.06, ctrl_fc=0.0, ou_tau=0.2, noise_tau=0.0, t_step=10.0,
         rec_from=None, settle_band=0.0005):
    """One trial; see arm_sched.run for the shared return fields."""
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
    p_init = np.array(d.site_xpos[site][:2])
    p_state = p_init.copy()
    p_ctrl = p_init.copy()

    sched_fc = (spec or {}).get("sched_fc", 0.0)
    sched_filter = (spec or {}).get("sched_filter", "lpf1")
    use_filter = sched_fc > 0 and sched_filter != "none"
    b_but = a_but = None
    z_but = None
    if use_filter and sched_filter == "butter2":
        b_but, a_but = _make_butter(sched_fc, dt)
        z_but = np.zeros((2, 2))
        z_but[:, 0] = (1.0 - b_but[0]) * p_init
        z_but[:, 1] = (b_but[2] - a_but[2]) * p_init
    kal = None
    if use_filter and sched_filter == "kalman":
        kal = _make_kalman(sched_fc, dt)
        xk = np.array([p_init.copy(), np.zeros(2)])

    if noise_tau > 0:
        n_state = rng.normal(0.0, meas_noise, 2)
    else:
        n_state = np.zeros(2)
    phi_n = math.exp(-dt / noise_tau) if noise_tau > 0 else 0.0
    phi_ou = math.exp(-dt / ou_tau)
    ou_state = rng.normal(0.0, bias) if dist == "ou" else 0.0

    nwin = int(round(win / dt))
    ewin = []
    onwin = 0
    rec = []
    inside_start = None
    for k in range(int(T / dt)):
        t = k * dt
        mujoco.mj_forward(m, d)
        p_act = np.array(d.site_xpos[site][:2])
        if noise_tau > 0:
            n_state = phi_n * n_state + meas_noise * math.sqrt(
                max(0.0, 1.0 - phi_n ** 2)) * rng.normal(0.0, 1.0, 2)
            p_raw = p_act + n_state
        else:
            p_raw = p_act + rng.normal(0.0, meas_noise, 2)
        p = p_raw

        if use_filter:
            if sched_filter == "lpf1":
                p_state += (p - p_state) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            elif sched_filter == "butter2":
                for c in range(2):
                    y = b_but[0] * p[c] + z_but[c, 0]
                    z_but[c, 0] = b_but[1] * p[c] - a_but[1] * y + z_but[c, 1]
                    z_but[c, 1] = b_but[2] * p[c] - a_but[2] * y
                    p_state[c] = y
            elif sched_filter == "kalman":
                k1, k2 = kal
                pp = xk[0] + dt * xk[1]
                vv = xk[1]
                res = p - pp
                xk[0] = pp + k1 * res
                xk[1] = vv + k2 * res
                p_state = xk[0].copy()
            else:
                raise ValueError(sched_filter)
        if ctrl_fc > 0:
            p_ctrl += (p - p_ctrl) * (
                1.0 - math.exp(-2.0 * math.pi * ctrl_fc * dt))
            p = p_ctrl

        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, :6], jr[:, :6]])
        if dist == "sine":
            db = bias * math.sin(2.0 * math.pi * 2.0 * t)
        elif dist == "drift":
            db = bias * math.sqrt(t)
        elif dist == "ou":
            db = ou_state
            ou_state = phi_ou * ou_state + bias * math.sqrt(
                max(0.0, 1.0 - phi_ou ** 2)) * rng.normal()
        elif dist == "step":
            db = bias if t >= t_step else 0.0
        elif dist == "drop":
            db = bias if t < t_step else 0.0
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
            if use_filter:
                r_sched = float(np.linalg.norm(goal - p_state))
            else:
                r_sched = r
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
        if pload:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
            d.xfrc_applied[bid][:2] = [0.0, pload]
        mujoco.mj_step(m, d)
        err_win = float(np.linalg.norm(goal - p_act))
        if k >= int(T / dt) - nwin:
            ewin.append(err_win)
            onwin += int(on)
        if rec_from is not None and t >= rec_from:
            rec.append(err_win)
            if err_win < settle_band:
                if inside_start is None:
                    inside_start = t
            else:
                inside_start = None
    p = np.array(d.site_xpos[site][:2])
    ew = np.asarray(ewin)
    out = {
        "final_mm": float(np.linalg.norm(goal - p) * 1000),
        "rms_mm": float(np.sqrt(np.mean(ew ** 2)) * 1000),
        "mean_mm": float(np.mean(ew) * 1000),
        "max_mm": float(np.max(ew) * 1000),
        "gate_frac": onwin / max(1, len(ewin)),
        "rec_max_mm": float(np.max(rec) * 1000) if rec else float("nan"),
        "rec_rms_mm": float(np.sqrt(np.mean(np.square(rec))) * 1000)
        if rec else float("nan"),
        "settle_s": (inside_start - rec_from)
        if (inside_start is not None and rec_from is not None) else float("nan"),
    }
    return out


if __name__ == "__main__":
    from arm_sched import gauss_spec
    spec = dict(gauss_spec(6400, 400, 0.0003), sched_fc=5)
    print("lpf1 ", run2("S", spec=spec, dist="sine"))
    print("butt ", run2("S", spec=dict(spec, sched_filter="butter2"),
                        dist="sine"))
    print("kal  ", run2("S", spec=dict(spec, sched_filter="kalman"),
                        dist="sine"))
    print("ou   ", run2("S", spec=spec, dist="ou", ou_tau=0.2))
    print("drop ", run2("S", spec=spec, dist="drop", rec_from=10.0))
