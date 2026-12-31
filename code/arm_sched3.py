"""arm_sched3: saturation-aware and noise-color/delay-aware schedules.

Extends arm_sched2.run2 (same plant, delay buffer, saturation clipping, true
position metrics) with three new mechanisms, all CPU-only:

  saturation-aware schedule
    tau_mode="ramp": lower the effective Kp when the previous commanded torque
      approached tau_max (tau_util > tau_u0), floor tau_floor.
    tau_mode="kcap": hard cap of K_eff at `kcap`.
  colored-noise-aware scheduling filter
    adapt_filter="oracle": use the known measurement-noise AR(1) time constant
      to set the scheduling LPF cutoff, fc ~ adapt_gain/(2*pi*tau).
    adapt_filter="online": estimate the noise correlation time online from the
      lag-1 autocorrelation of raw-position first differences (noise-dominated
      windows only; see caveat in the report).
  delay / margin supervisor
    supervisor=True: monitor a lightly filtered measurement error; when it
      exceeds sup_thresh, ramp Kout down (sup_rate), recover slowly.

New metrics: sat_frac (fraction of steps whose unclipped torque exceeded
tau_max), tau_rms (applied torque), tau_util_max, kout_min, fc_mean/fc_min.
"""
import fcntl
import math
from collections import deque

import mujoco
import numpy as np
from scipy import linalg
from scipy import signal

from arm_sched import keff, ref_at
from ur10e_scene import X0, ik
from ur10e_scene import load as _load

_LOCK_PATH = "/tmp/ur10e_scene_load.lock"


def load(e_mm=0.0, pillars=()):
    with open(_LOCK_PATH, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return _load(e_mm, pillars)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _make_butter(fc, dt):
    return signal.butter(2, fc, fs=1.0 / dt, btype="low", output="ba")


def _make_kalman(fc, dt):
    wn = 2.0 * math.pi * fc
    q_c = wn ** 4
    A = np.array([[1.0, dt], [0.0, 1.0]])
    C = np.array([[1.0, 0.0]])
    Q = q_c * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                        [dt ** 2 / 2.0, dt]])
    P = linalg.solve_discrete_are(A.T, C.T, Q, np.array([[1.0]]))
    K = P @ C.T @ np.linalg.inv(C @ P @ C.T + np.array([[1.0]]))
    return float(K[0, 0]), float(K[1, 0])


def run3(mode="S", Kp=6400.0, Kv=60.0, Ki=0.0, spec=None,
         bias=0.03, T=20.0, off_mm=0.0, tau_max=80.0, meas_noise=0.0005,
         delay=3, seed=0, rp=0.0005, dist="const", pload=0.0, win=2.0,
         gate=0.06, ctrl_fc=0.0, ou_tau=0.2, noise_tau=0.0, t_step=10.0,
         rec_from=None, settle_band=0.0005,
         tau_mode="none", tau_u0=0.7, tau_floor=0.2, kcap=None,
         adapt_filter="none", adapt_gain=1.0, adapt_fc_min=0.5,
         adapt_fc_max=5.0, adapt_win=0.5, adapt_start=3.0,
         supervisor=False, sup_thresh=0.0008, sup_lpf_fc=30.0,
         sup_rate=5.0, sup_recover=0.25, sup_floor=0.2,
         sup_slow_fc=1.0, sup_osc_thresh=0.0004, sup_use_osc=False,
         sup_start=3.0):
    """One trial; returns the run2 fields plus new diagnostics."""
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
    p_sup = p_init.copy()
    p_slow = p_init.copy()
    sup_e_max = 0.0
    sup_osc_max = 0.0

    sched_fc0 = (spec or {}).get("sched_fc", 0.0)
    sched_filter = (spec or {}).get("sched_filter", "lpf1")
    sched_fc = sched_fc0
    use_filter = sched_fc0 > 0 and sched_filter != "none"
    b_but = a_but = None
    z_but = None
    kal = None
    xk = None
    if use_filter and sched_filter == "butter2":
        b_but, a_but = _make_butter(sched_fc0, dt)
        z_but = np.zeros((2, 2))
        z_but[:, 0] = (1.0 - b_but[0]) * p_init
        z_but[:, 1] = (b_but[2] - a_but[2]) * p_init
    if use_filter and sched_filter == "kalman":
        kal = _make_kalman(sched_fc0, dt)
        xk = np.array([p_init.copy(), np.zeros(2)])

    # adaptive scheduling-filter bandwidth
    tau_est = noise_tau
    if adapt_filter == "oracle":
        sched_fc = (adapt_gain / (2.0 * math.pi * tau_est)
                    if tau_est > 0 else adapt_fc_max)
        sched_fc = float(np.clip(sched_fc, adapt_fc_min, adapt_fc_max))
    elif adapt_filter == "online":
        sched_fc = adapt_fc_max
    adapt_dq = deque(maxlen=max(20, int(adapt_win / dt)))
    p_prev_raw = p_init.copy()
    adapt_n = max(10, int(0.6 * adapt_win / dt))

    # supervisor gain multiplier and estimator state
    kout_scale = 1.0
    kout_min_tr = 1.0
    tau_util_prev = 0.0
    tau_util_max = 0.0
    sat_count = 0
    tau_app_sq = []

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
    nsteps = int(T / dt)
    fc_hist = []
    sup_alpha = 1.0 - math.exp(-2.0 * math.pi * sup_lpf_fc * dt)
    sup_slow_alpha = 1.0 - math.exp(-2.0 * math.pi * sup_slow_fc * dt)

    for k in range(nsteps):
        t = k * dt
        mujoco.mj_forward(m, d)
        p_act = np.array(d.site_xpos[site][:2])
        if noise_tau > 0:
            n_state = phi_n * n_state + meas_noise * math.sqrt(
                max(0.0, 1.0 - phi_n ** 2)) * rng.normal(0.0, 1.0, 2)
            p_raw = p_act + n_state
        else:
            p_raw = p_act + rng.normal(0.0, meas_noise, 2)

        # --- online noise-correlation estimator -------------------------
        if adapt_filter == "online":
            adapt_dq.append(p_raw - p_prev_raw)
            p_prev_raw = p_raw.copy()
            if t >= adapt_start and len(adapt_dq) >= adapt_n:
                arr = np.asarray(adapt_dq)
                denom = float(np.mean(arr * arr))
                if denom > 1e-18:
                    r1 = float(np.mean(arr[1:] * arr[:-1]) / denom)
                    rho = float(np.clip(1.0 + 2.0 * r1, 0.0, 0.9999))
                    if rho > 1e-4:
                        tau_est = -dt / math.log(rho)
                        tau_est = min(tau_est, 10.0)
                    else:
                        tau_est = 0.0
                    fc_new = (adapt_gain / (2.0 * math.pi * tau_est)
                              if tau_est > 0 else adapt_fc_max)
                    sched_fc = float(np.clip(fc_new, adapt_fc_min,
                                             adapt_fc_max))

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
            r_sched = (float(np.linalg.norm(goal - p_state))
                       if use_filter else r)
            # delay / margin supervisor: lower the Kout branch only.
            if supervisor:
                p_sup += (p_raw - p_sup) * sup_alpha
                p_slow += (p_sup - p_slow) * sup_slow_alpha
                e_sup = float(np.linalg.norm(goal - p_sup))
                e_osc = float(np.linalg.norm(p_sup - p_slow))
                if t >= sup_start:
                    sup_e_max = max(sup_e_max, e_sup)
                    sup_osc_max = max(sup_osc_max, e_osc)
                    if sup_use_osc:
                        trigger = (e_osc > sup_osc_thresh) or \
                                  (e_sup > sup_thresh)
                    else:
                        trigger = e_sup > sup_thresh
                    if trigger:
                        kout_scale = max(sup_floor,
                                         kout_scale - sup_rate * dt)
                    else:
                        kout_scale = min(1.0,
                                         kout_scale + sup_recover * dt)
                    kout_min_tr = min(kout_min_tr, kout_scale)
            spec_eff = spec
            if supervisor and spec is not None and kout_scale != 1.0:
                spec_eff = dict(spec)
                spec_eff["Kout"] = spec["Kout"] * kout_scale
            k_eff = keff(spec_eff, r_sched) if on else Kp
            if tau_mode == "ramp" and tau_util_prev > tau_u0:
                s = 1.0 - (1.0 - tau_floor) * (
                    tau_util_prev - tau_u0) / (1.0 - tau_u0)
                k_eff *= float(np.clip(s, tau_floor, 1.0))
            if tau_mode == "kcap" and kcap is not None:
                k_eff = min(k_eff, float(kcap))
            F = k_eff * e - Kv * vee + Ki * integ
        else:
            F = Kp * e + Kv * (vr - vee) + Ki * integ
        tau_unc = J.T @ np.concatenate([F, [0, 0, 0, 0]]) + d.qfrc_bias[:6]
        tau_util = float(np.max(np.abs(tau_unc)) / tau_max)
        tau_util_max = max(tau_util_max, tau_util)
        tau_util_prev = tau_util
        if tau_util > 1.0:
            sat_count += 1
        tau = np.clip(tau_unc, -tau_max, tau_max)
        buf.append(tau)
        if len(buf) > delay:
            tau_prev = buf.pop(0)
        d.qfrc_applied[:6] = tau_prev if delay > 0 else tau
        tau_app = tau_prev if delay > 0 else tau
        tau_app_sq.append(float(np.max(np.abs(tau_app))))
        if pload:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
            d.xfrc_applied[bid][:2] = [0.0, pload]
        mujoco.mj_step(m, d)
        err_win = float(np.linalg.norm(goal - p_act))
        if k >= nsteps - nwin:
            ewin.append(err_win)
            onwin += int(on)
        if rec_from is not None and t >= rec_from:
            rec.append(err_win)
            if err_win < settle_band:
                if inside_start is None:
                    inside_start = t
            else:
                inside_start = None
        if adapt_filter != "none":
            fc_hist.append(sched_fc)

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
        "sat_frac": sat_count / nsteps,
        "tau_rms": float(np.sqrt(np.mean(np.square(tau_app_sq)))),
        "tau_util_max": tau_util_max,
        "kout_min": kout_min_tr,
        "fc_mean": float(np.mean(fc_hist)) if fc_hist else float("nan"),
        "fc_min": float(np.min(fc_hist)) if fc_hist else float("nan"),
        "sup_e_max": sup_e_max,
        "sup_osc_max": sup_osc_max,
    }
    return out


if __name__ == "__main__":
    from arm_sched import gauss_spec
    spec = dict(gauss_spec(6400, 400, 0.0003), sched_fc=5)
    print("base ", run3("S", spec=spec, dist="sine"))
    print("ramp ", run3("S", spec=spec, dist="const", bias=0.02,
                        tau_max=24, tau_mode="ramp"))
    print("kcap ", run3("S", spec=spec, dist="const", bias=0.02,
                        tau_max=24, tau_mode="kcap", kcap=4000))
    print("adapt", run3("S", spec=spec, dist="const", bias=0.0,
                        noise_tau=0.05, adapt_filter="oracle"))
    print("sup  ", run3("S", spec=spec, dist="sine", delay=15,
                        supervisor=True))
