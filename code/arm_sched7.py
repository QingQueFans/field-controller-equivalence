"""arm_sched7: round-9 scheduling-variable variants on top of arm_sched5.

Adds (all CPU-only, same plant/delay/saturation/true-position metrics):

  saturation-aware Kp, round 4
    tau_mode="fastramp"  : original per-step ramp (tau_util_prev > tau_u0).
    tau_mode="slowramp"  : ramp on a low-passed torque utilization (sat_fc),
                           gated to t >= sat_start so the acquisition
                           transient does not trigger it.
    tau_mode="slowcap"   : torque-budget cap: Kp*min(1, u0/u_slow): the
                           commanded torque is scaled to the budget u0*tau_max.
    tau_mode="margin"    : continuous saturation-margin shaping
                           Kp*(1-u_slow)/(1-u0).
    tau_mode="kcap"      : hard cap of K_eff (old).
Round-6 additions
    sat_latch  : detect sustained torque saturation (windowed fraction of
                 steps with |tau_unc| > tau_max, after sat_latch_after) and
                 latch a hard Kp ceiling (sat_latch_kp).  Intended to rescue
                 the low-damping + tau_max=20 limit cycle, where the
                 time-varying slowcap gain keeps re-exciting the limit cycle.
    damp_guard : optional damping-aware fallback using the online
                 task-space damping estimate b_latch from the phase
                 identifier; lowers Kout to damp_kout when b_latch exceeds
                 damp_b_thresh (the saturation limit cycle drives the
                 apparent b estimate far above nominal).  Diagnostic only;
                 see FIELD_SCHED_ITERATION section 15 for why the pure
                 damping estimate is not a clean discriminator.
  delay supervisor, round 4
    supervisor=True with sup_predict: trigger one step ahead using the error
      trend (e_sup + sup_lead * de_sup/dt), a lead-time predictor.
    sup_floor is now configurable, so the supervisor can settle at an
      intermediate Kout (matched to the fixed-gain stability boundary).
  online delay / inertia identification + phase-margin-limited Kout
    delay_mode="phase": estimate the command->acceleration lag by normalized
      cross-correlation of commanded task force and measured task
      acceleration over a sliding window; estimate the effective task-space
      inertia by regressing force on acceleration; set Kout to the largest
      value whose delay-loop phase margin (for m*s^2 + (Kp+Kv s)e^{-sTd})
      is at least phase_pm.  Diagnostics: d_est, m_est, kp_bound,
      kout_scale_min.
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


def _phase_margin(Kp, Kv, m, Td, b=0.0):
    """Phase margin of (Kp + Kv s) e^{-s Td} / (m s^2 + b s)."""
    if Kp <= 0 or m <= 0:
        return -math.pi
    # solve w*sqrt((m*w)^2 + b^2) = sqrt(Kp^2 + (w*Kv)^2)
    lo, hi = 1e-6, 1e4
    for _ in range(60):
        w = 0.5 * (lo + hi)
        lhs = w * math.sqrt((m * w) ** 2 + b * b)
        if lhs > math.sqrt(Kp * Kp + (w * Kv) ** 2):
            hi = w
        else:
            lo = w
    w = 0.5 * (lo + hi)
    return (0.5 * math.pi + math.atan2(w * Kv, Kp)
            - math.atan2(m * w, max(b, 1e-9)) - w * Td)


def _kp_bound(Kv, m, Td, pm_target, kmax=200000.0, b=0.0):
    """Largest Kp whose delay-loop phase margin is >= pm_target."""
    if _phase_margin(kmax, Kv, m, Td, b) >= pm_target:
        return kmax
    lo, hi = 1.0, kmax
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _phase_margin(mid, Kv, m, Td, b) >= pm_target:
            lo = mid
        else:
            hi = mid
    return lo


def run4(mode="S", Kp=6400.0, Kv=60.0, Ki=0.0, spec=None,
         bias=0.03, T=20.0, off_mm=0.0, tau_max=80.0, meas_noise=0.0005,
         delay=3, seed=0, rp=0.0005, dist="const", pload=0.0, win=2.0,
         gate=0.06, ctrl_fc=0.0, ou_tau=0.2, noise_tau=0.0, t_step=10.0,
         rec_from=None, settle_band=0.0005, sine_hz=2.0, sine_phase=0.0,
         trace_win=0.0,
         tau_mode="none", tau_u0=0.7, tau_floor=0.2, kcap=None,
         sat_fc=2.0, sat_start=0.0,
         adapt_filter="none", adapt_gain=1.0, adapt_fc_min=0.5,
         adapt_fc_max=5.0, adapt_win=0.5, adapt_start=3.0,
         supervisor=False, sup_thresh=0.0008, sup_lpf_fc=30.0,
         sup_rate=5.0, sup_recover=0.25, sup_floor=0.2,
         sup_slow_fc=1.0, sup_osc_thresh=0.0004, sup_use_osc=False,
         sup_start=3.0, sup_predict=False, sup_lead=0.0,
         sup_flatten=False,
         delay_mode="none", phase_win=0.5, phase_update=0.02,
         phase_max_lag=30, phase_pm=0.35, phase_start=1.0,
         phase_floor=0.15, phase_m_fixed=None, phase_b_fixed=None,
         phase_pm_ident=0.35, phase_ident_end=3.0,
         phase_delay_thresh=12.0, phase_flatten=False,
         phase_est="corr", phase_latch_delay=False,
         sat_latch=False, sat_latch_win=2.0, sat_latch_frac=0.25,
         sat_latch_after=2.0, sat_latch_kp=1000.0,
         damp_guard=False, damp_b_thresh=60.0, damp_kout=1000.0,
         damp_sat_thresh=0.8,
         soft_kp=None, soft_T=1.5, vel_guard=False, vel_ref=0.05,
         vel_pow=2.0, kv_boost=0.0, kv_boost_e0=0.0003, vel_u_slow=0.0,
         vel_guard_tau=None,
         phase_latch_mb=False, phase_latch_window=0.1,
         return_signals=False, sched_var="pos",
         vel_noise=0.0, vel_model_m=1.9, vel_model_b=20.0,
         vel_noise_tau=0.0, vel_quant=0.0, vel_noise_dist="gauss"):
    """One trial; returns arm_sched3 fields plus round-4 diagnostics."""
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
    v_sched = np.zeros(2)
    a_sched = np.zeros(2)
    v_meas_sched = np.zeros(2)
    v_sensed_sched = np.zeros(2)
    # round-20 two-feature schedule: a high-pass velocity-noise estimate
    # (feature 2) sets the low-branch gain Kin_eff = Kv*sigma_v/sigma_p,
    # while the low-pass velocity magnitude (feature 1) still selects the
    # low/high branch.  Disabled unless spec["kin_adapt"] is present.
    v_noise_lp = np.zeros(2)
    v_abs_sched = 0.0        # round-20 magnitude-first LPF diagnostic
    _ka = (spec or {}).get("kin_adapt", None)
    noise_ewma = 0.0
    if _ka:
        _ka_noise_fc = float(_ka.get("noise_fc", 30.0))
        _ka_est_fc = float(_ka.get("est_fc", 5.0))
        _ka_alpha = 1.0 - math.exp(-2.0 * math.pi * _ka_noise_fc * dt)
        _ka_est_alpha = 1.0 - math.exp(-2.0 * math.pi * _ka_est_fc * dt)
        _ka_floor = float(_ka.get("floor", 100.0))
        _ka_cap = float(_ka.get("cap", 6400.0))
        _ka_kv = float(_ka.get("Kv", 60.0))
        _ka_sigp = float(_ka.get("sigp", 0.0005))
        _ka_gain = float(_ka.get("gain", 1.0))
    v_model = np.zeros(2)          # round-15 model-based velocity
    v_model_sched = np.zeros(2)
    F_prev = np.zeros(2)
    vee_prev = None                # round-15 noisy-sensed velocity
    a_meas_sched = np.zeros(2)
    p_prev_m = None
    # round-16 signal-quality-aware fallback: online velocity-noise estimate
    # (EWMA of successive-difference variance / 2) with a blend/switch
    # between the velocity and radius scheduling radii.
    vee_prev_sq = None
    sq_ewma = 0.0
    sq_est = 0.0
    sq_sum = 0.0
    sq_n = 0
    sq_late_sum = 0.0
    sq_late_n = 0
    sqw_sum = 0.0
    sqw_n = 0
    sqw_late_sum = 0.0
    sqw_late_n = 0
    sq_w = 1.0
    _sp16 = spec or {}
    sq_fc = float(_sp16.get("sq_fc", 2.0))
    sq_alpha = 1.0 - math.exp(-2.0 * math.pi * sq_fc * dt) \
        if sq_fc > 0 else 1.0
    sq_oracle = _sp16.get("sq_oracle", None)
    sq_mode = _sp16.get("sq_mode", "blend")
    sq_lo = float(_sp16.get("sq_lo", 0.008))
    sq_hi = float(_sp16.get("sq_hi", 0.018))
    sq_thresh = float(_sp16.get("sq_thresh", 0.012))
    sq_fallback = _sp16.get("sq_fallback", "rad")
    sq_const_kp = float(_sp16.get("sq_const_kp", 4000.0))
    sup_e_max = 0.0
    sup_osc_max = 0.0
    sup_e_prev = None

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

    kout_scale = 1.0
    phase_scale = 1.0
    kout_min_tr = 1.0
    k_eff_sum = 0.0
    k_eff_n = 0
    k_eff_win = []
    tau_util_prev = 0.0
    tau_util_max = 0.0
    u_slow = 0.0
    u_slow_max = 0.0
    sat_count = 0
    sat_hist = deque(maxlen=max(1, int(sat_latch_win / dt)))
    sat_latch_on = False
    sat_latch_t = float("nan")
    sat_latch_frac_max = 0.0
    damp_latch_on = False
    sat_bins = []
    tau_app_sq = []

    if noise_tau > 0:
        n_state = rng.normal(0.0, meas_noise, 2)
    else:
        n_state = np.zeros(2)
    phi_n = math.exp(-dt / noise_tau) if noise_tau > 0 else 0.0
    phi_ou = math.exp(-dt / ou_tau)
    ou_state = rng.normal(0.0, bias) if dist == "ou" else 0.0

    # --- online delay / inertia identification state --------------------
    nwin = max(8, int(round(phase_win / dt)))
    nbuf = nwin + int(phase_max_lag) + 2
    F_h = deque(maxlen=nbuf)
    A_h = deque(maxlen=nbuf)
    V_h = deque(maxlen=nbuf)
    v_task_prev = None
    phase_upd_every = max(1, int(round(phase_update / dt)))
    d_est_hist = []
    m_est_hist = []
    kp_bound_hist = []
    F_all = [] if return_signals else None
    A_all = [] if return_signals else None
    V_all = [] if return_signals else None
    phase_trace = []
    phase_active = False
    d_safe = 0.0
    d_est = float("nan")
    d_est_latch = None
    d_latch_candidates = []
    mb_latch = None
    m_est = float("nan")
    b_est = float("nan")
    kp_bound = float("nan")

    nwin_e = int(round(win / dt))
    ewin = []
    onwin = 0
    rec = []
    inside_start = None
    nsteps = int(T / dt)
    fc_hist = []
    sup_alpha = 1.0 - math.exp(-2.0 * math.pi * sup_lpf_fc * dt)
    sup_slow_alpha = 1.0 - math.exp(-2.0 * math.pi * sup_slow_fc * dt)
    sat_alpha = 1.0 - math.exp(-2.0 * math.pi * sat_fc * dt)
    rs_sum = 0.0
    rs_n = 0
    rs_min = 1e9
    rs_max = 0.0
    rs_below = 0
    rs_late_sum = 0.0
    rs_late_n = 0
    trace_n = 0
    trace_acc = 0.0
    trace_nsteps = int(round(trace_win / dt)) if trace_win > 0 else 0
    rms_trace = []

    # round-17 colored/quantized velocity-sensor noise
    _vel_ar = None
    _vel_phi = 0.0
    if vel_noise > 0 and vel_noise_tau > 0:
        _vel_phi = math.exp(-dt / float(vel_noise_tau))
        _vel_ar = rng.normal(0.0, vel_noise, 2)
    for k in range(nsteps):
        t = k * dt
        mujoco.mj_forward(m, d)
        p_act = np.array(d.site_xpos[site][:2])
        if trace_win > 0:
            trace_acc += float(np.sum((goal - p_act) ** 2))
            trace_n += 1
            if trace_n >= trace_nsteps:
                rms_trace.append(math.sqrt(trace_acc / trace_n))
                trace_acc = 0.0
                trace_n = 0
        if noise_tau > 0:
            n_state = phi_n * n_state + meas_noise * math.sqrt(
                max(0.0, 1.0 - phi_n ** 2)) * rng.normal(0.0, 1.0, 2)
            p_raw = p_act + n_state
        else:
            p_raw = p_act + rng.normal(0.0, meas_noise, 2)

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
        # task-space velocity before the step (for acceleration ID)
        v_task = J[:2, :6] @ d.qvel[:6]
        if v_task_prev is not None:
            a_task = (v_task - v_task_prev) / dt
        else:
            a_task = np.zeros(2)
        v_task_prev = v_task.copy()
        if dist == "sine":
            db = bias * math.sin(2.0 * math.pi * float(sine_hz) * t
                                 + float(sine_phase))
        elif dist == "sinebias":
            db = bias + 0.03 * math.sin(2.0 * math.pi * float(sine_hz) * t
                                        + float(sine_phase))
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
        if vel_noise > 0:
            if vel_noise_tau > 0:
                if vel_noise_dist != "gauss":
                    raise ValueError("colored velocity noise supports gauss only")
                _vel_ar = (_vel_phi * _vel_ar
                           + vel_noise * math.sqrt(max(0.0, 1.0 - _vel_phi ** 2))
                           * rng.normal(0.0, 1.0, 2))
                vee = vee + _vel_ar
            elif vel_noise_dist == "uniform":
                # zero-mean, variance sigma^2: U(-sqrt(3) sigma, +sqrt(3) sigma)
                _a = math.sqrt(3.0) * vel_noise
                vee = vee + rng.uniform(-_a, _a, 2)
            elif vel_noise_dist == "laplace":
                # zero-mean, variance sigma^2: Laplace(0, sigma/sqrt(2))
                _b = vel_noise / math.sqrt(2.0)
                vee = vee + rng.laplace(0.0, _b, 2)
            else:
                vee = vee + rng.normal(0.0, vel_noise, 2)
        if vel_quant > 0:
            vee = np.round(vee / vel_quant) * vel_quant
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
            if use_filter and sched_var in ("vel", "acc", "combo",
                                            "vel_meas", "vel_model"):
                v_sched += (v_task - v_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            if use_filter and sched_var == "vel_meas":
                if p_prev_m is None:
                    p_prev_m = p_raw.copy()
                v_inst = (p_raw - p_prev_m) / dt
                p_prev_m = p_raw.copy()
                v_meas_sched += (v_inst - v_meas_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            if use_filter and sched_var in ("vel_sensed", "combo_meas",
                                            "vel_sq"):
                v_sensed_sched += (vee - v_sensed_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
                v_abs_sched += (float(np.linalg.norm(vee)) - v_abs_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            if _ka:
                # feature 2: high-pass (above the 30 Hz bias filter) velocity
                # energy -> velocity-noise scale estimate (per component).
                v_noise_lp += (vee - v_noise_lp) * _ka_alpha
                _res_v = vee - v_noise_lp
                noise_ewma += (float(np.mean(_res_v * _res_v))
                               - noise_ewma) * _ka_est_alpha
            if sched_var == "vel_sq":
                if vee_prev_sq is None:
                    vee_prev_sq = vee.copy()
                dvee = vee - vee_prev_sq
                vee_prev_sq = vee.copy()
                qv = 0.5 * float(np.mean(dvee * dvee))
                sq_ewma += (qv - sq_ewma) * sq_alpha
                sq_est = math.sqrt(max(sq_ewma, 0.0))
                sig = float(sq_oracle) if sq_oracle is not None else sq_est
                if sq_mode == "switch":
                    sq_w = 1.0 if sig <= sq_thresh else 0.0
                else:
                    sq_w = float(np.clip(
                        (sq_hi - sig) / max(sq_hi - sq_lo, 1e-9),
                        0.0, 1.0))
            if use_filter and sched_var in ("acc", "combo"):
                a_sched += (a_task - a_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            if use_filter and sched_var == "acc_meas":
                if vee_prev is None:
                    vee_prev = vee.copy()
                a_inst = (vee - vee_prev) / dt
                vee_prev = vee.copy()
                a_meas_sched += (a_inst - a_meas_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            if use_filter and sched_var == "vel_model":
                # model-based velocity: commanded force through a nominal
                # task-space admittance m dv/dt = F - b v (m=1.9, b=20).
                v_model += dt * (F_prev - vel_model_b * v_model) / \
                    max(vel_model_m, 1e-9)
                v_model_sched += (v_model - v_model_sched) * (
                    1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))
            if sched_var == "pos":
                r_sched = (float(np.linalg.norm(goal - p_state))
                           if use_filter else r)
            elif sched_var == "vel":
                r_sched = float(np.linalg.norm(v_sched))
            elif sched_var == "acc":
                r_sched = float(np.linalg.norm(a_sched))
            elif sched_var == "combo":
                e0r = spec.get("e0r", spec.get("e0", 1.0))
                e0v = spec.get("e0v", 0.1)
                rp0 = (float(np.linalg.norm(goal - p_state))
                       if use_filter else r)
                r_sched = math.sqrt((rp0 / max(e0r, 1e-9)) ** 2
                                    + (float(np.linalg.norm(v_sched))
                                       / max(e0v, 1e-9)) ** 2)
            elif sched_var == "vel_meas":
                r_sched = float(np.linalg.norm(v_meas_sched))
            elif sched_var == "vel_sensed":
                if spec.get("sched_abs", False):
                    r_sched = v_abs_sched
                else:
                    r_sched = float(np.linalg.norm(v_sensed_sched))
            elif sched_var == "vel_model":
                r_sched = float(np.linalg.norm(v_model_sched))
            elif sched_var == "acc_meas":
                r_sched = float(np.linalg.norm(a_meas_sched))
            elif sched_var == "combo_meas":
                e0r = spec.get("e0r", spec.get("e0", 1.0))
                e0v = spec.get("e0v", 0.1)
                rp0 = (float(np.linalg.norm(goal - p_state))
                       if use_filter else r)
                r_sched = math.sqrt((rp0 / max(e0r, 1e-9)) ** 2
                                    + (float(np.linalg.norm(v_sensed_sched))
                                       / max(e0v, 1e-9)) ** 2)
            elif sched_var == "vel_raw":
                r_sched = float(np.linalg.norm(v_task))
            elif sched_var == "vel_sq":
                e0v = float(spec.get("e0v", 0.005))
                e0r = float(spec.get("e0r", 0.0003))
                rp0 = (float(np.linalg.norm(goal - p_state))
                       if use_filter else r)
                if sq_fallback == "const":
                    r_sched = (float(np.linalg.norm(v_sensed_sched))
                               / max(e0v, 1e-9))
                else:
                    r_sched = (
                        sq_w * float(np.linalg.norm(v_sensed_sched))
                        / max(e0v, 1e-9)
                        + (1.0 - sq_w) * rp0 / max(e0r, 1e-9))
            else:
                raise ValueError(sched_var)
            rs_sum += r_sched
            rs_n += 1
            rs_min = min(rs_min, r_sched)
            rs_max = max(rs_max, r_sched)
            if spec is not None and r_sched < spec.get("e0", -1.0):
                rs_below += 1
            if sched_var == "vel_sq":
                sq_sum += sq_est
                sq_n += 1
                sqw_sum += sq_w
                sqw_n += 1
                if t >= 3.0:
                    sq_late_sum += sq_est
                    sq_late_n += 1
                    sqw_late_sum += sq_w
                    sqw_late_n += 1
            if t >= 3.0:
                rs_late_sum += r_sched
                rs_late_n += 1
            if supervisor:
                p_sup += (p_raw - p_sup) * sup_alpha
                p_slow += (p_sup - p_slow) * sup_slow_alpha
                e_sup = float(np.linalg.norm(goal - p_sup))
                e_osc = float(np.linalg.norm(p_sup - p_slow))
                if sup_e_prev is None:
                    e_sup_dot = 0.0
                else:
                    e_sup_dot = (e_sup - sup_e_prev) / dt
                sup_e_prev = e_sup
                e_pred = e_sup + sup_lead * max(0.0, e_sup_dot)
                if t >= sup_start:
                    sup_e_max = max(sup_e_max, e_sup)
                    sup_osc_max = max(sup_osc_max, e_osc)
                    if sup_use_osc:
                        trigger = (e_osc > sup_osc_thresh) or \
                                  (e_sup > sup_thresh)
                    else:
                        trigger = (e_pred if sup_predict else e_sup) \
                            > sup_thresh
                    if trigger:
                        kout_scale = max(sup_floor,
                                         kout_scale - sup_rate * dt)
                    else:
                        kout_scale = min(1.0,
                                         kout_scale + sup_recover * dt)
                    kout_min_tr = min(kout_min_tr, kout_scale)
            spec_eff = spec
            kout_eff = min(kout_scale, phase_scale)
            if spec is not None and kout_eff != 1.0:
                spec_eff = dict(spec)
                spec_eff["Kout"] = spec["Kout"] * kout_eff
                if (supervisor and sup_flatten) or \
                        (delay_mode == "phase" and phase_flatten):
                    spec_eff["Kin"] = spec_eff["Kout"]
            if _ka:
                _sighat = math.sqrt(max(noise_ewma, 0.0))
                _kinad = _ka_gain * _ka_kv * _sighat / max(_ka_sigp, 1e-9)
                _kinad = min(max(_kinad, _ka_floor), _ka_cap)
                if spec_eff is spec:
                    spec_eff = dict(spec)
                spec_eff["Kin"] = _kinad
            kout_min_tr = min(kout_min_tr, kout_eff)
            if sat_latch and (not sat_latch_on) and len(sat_hist) and \
                    t >= sat_latch_after:
                frac_now = float(np.mean(sat_hist))
                sat_latch_frac_max = max(sat_latch_frac_max, frac_now)
                if frac_now > sat_latch_frac:
                    sat_latch_on = True
                    sat_latch_t = t
            if damp_guard and (not damp_latch_on) and np.isfinite(b_est) \
                    and b_est > damp_b_thresh and u_slow > damp_sat_thresh:
                damp_latch_on = True
            if damp_latch_on and spec is not None:
                spec_eff = dict(spec)
                spec_eff["Kout"] = min(spec["Kout"], damp_kout)
            k_eff = keff(spec_eff, r_sched) if on else Kp
            if sched_var == "vel_sq" and sq_fallback == "const" and on:
                k_eff = sq_w * k_eff + (1.0 - sq_w) * sq_const_kp
            if tau_mode == "ramp" or tau_mode == "fastramp":
                u = tau_util_prev
                if u > tau_u0:
                    s = 1.0 - (1.0 - tau_floor) * (
                        u - tau_u0) / (1.0 - tau_u0)
                    k_eff *= float(np.clip(s, tau_floor, 1.0))
            elif tau_mode == "slowramp":
                if t >= sat_start and u_slow > tau_u0:
                    s = 1.0 - (1.0 - tau_floor) * (
                        u_slow - tau_u0) / (1.0 - tau_u0)
                    k_eff *= float(np.clip(s, tau_floor, 1.0))
            elif tau_mode == "slowcap":
                if t >= sat_start and u_slow > tau_u0:
                    k_eff *= float(np.clip(tau_u0 / u_slow,
                                           tau_floor, 1.0))
            elif tau_mode == "margin":
                if t >= sat_start:
                    s = (1.0 - u_slow) / (1.0 - tau_u0)
                    k_eff *= float(np.clip(s, tau_floor, 1.0))
            elif tau_mode == "kcap" and kcap is not None:
                k_eff = min(k_eff, float(kcap))
            if sat_latch_on:
                k_eff = min(k_eff, float(sat_latch_kp))
            if damp_latch_on:
                k_eff = min(k_eff, float(damp_kout))
            if soft_kp is not None and t < soft_T:
                k_eff = min(k_eff, float(soft_kp))
            if vel_guard and (vel_guard_tau is None
                              or tau_max <= vel_guard_tau) and \
                    (vel_u_slow <= 0 or u_slow > vel_u_slow):
                vn = float(np.linalg.norm(v_task))
                k_eff *= 1.0 / (1.0 + (vn / float(vel_ref)) ** vel_pow)
            kv_eff = Kv
            if kv_boost:
                kv_eff = Kv + float(kv_boost) * (
                    1.0 - math.exp(-((r_sched / kv_boost_e0) ** 2)))
            F = k_eff * e - kv_eff * vee + Ki * integ
            F_prev = F.copy()
            k_eff_sum += k_eff
            k_eff_n += 1
        else:
            kp_use = float(Kp)
            if soft_kp is not None and t < soft_T:
                kp_use = min(kp_use, float(soft_kp))
            if sat_latch_on:
                kp_use = min(kp_use, float(sat_latch_kp))
            if damp_latch_on:
                kp_use = min(kp_use, float(damp_kout))
            if vel_guard and (vel_guard_tau is None
                              or tau_max <= vel_guard_tau) and \
                    (vel_u_slow <= 0 or u_slow > vel_u_slow):
                vn = float(np.linalg.norm(v_task))
                kp_use *= 1.0 / (1.0 + (vn / float(vel_ref)) ** vel_pow)
            F = kp_use * e + Kv * (vr - vee) + Ki * integ
            F_prev = F.copy()
        tau_unc = J.T @ np.concatenate([F, [0, 0, 0, 0]]) + d.qfrc_bias[:6]
        tau_util = float(np.max(np.abs(tau_unc)) / tau_max)
        tau_util_max = max(tau_util_max, tau_util)
        tau_util_prev = tau_util
        u_slow += (tau_util - u_slow) * sat_alpha
        u_slow_max = max(u_slow_max, u_slow)
        if tau_util > 1.0:
            sat_count += 1
        tau = np.clip(tau_unc, -tau_max, tau_max)
        buf.append(tau)
        if delay > 0:
            if float(delay).is_integer():
                if len(buf) > int(delay):
                    tau_prev = buf.pop(0)
                tau_app = tau_prev
            else:
                k0 = int(math.floor(delay))
                frac = delay - k0
                while len(buf) > k0 + 2:
                    buf.pop(0)
                if len(buf) >= k0 + 2:
                    tau_a = buf[-(k0 + 1)]
                    tau_b = buf[-(k0 + 2)]
                    tau_app = (1.0 - frac) * tau_a + frac * tau_b
                    tau_prev = tau_app
                else:
                    tau_app = np.zeros(6)
        else:
            tau_app = tau
        d.qfrc_applied[:6] = tau_app
        tau_app_sq.append(float(np.max(np.abs(tau_app))))
        if pload:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
            d.xfrc_applied[bid][:2] = [0.0, pload]
        mujoco.mj_step(m, d)
        sat_hist.append(1.0 if tau_util > 1.0 else 0.0)
        sat_bins.append(1.0 if tau_util > 1.0 else 0.0)

        # --- record identification signals ----------------------------
        # F is the commanded task force (pre-clip, pre-delay); a_task is
        # the measured task acceleration over the previous step.
        F_h.append(np.array([F[0], F[1]], dtype=float))
        A_h.append(a_task.copy())
        V_h.append(v_task.copy())
        if return_signals:
            F_all.append(np.array([F[0], F[1]], dtype=float))
            A_all.append(a_task.copy())
            V_all.append(v_task.copy())
        if (delay_mode == "phase" and t >= phase_start
                and k % phase_upd_every == 0 and len(F_h) >= nwin + 2):
            Fa = np.asarray(F_h)          # (L,2)
            Aa = np.asarray(A_h)
            L = len(Fa)
            W = min(nwin, L - int(phase_max_lag) - 1)
            if W >= 20:
                As = Aa[L - W:L]          # recent acceleration
                As = As - As.mean(axis=0)
                an = float(np.sum(As * As))
                best_lag, best_c = 0, -1e18
                maxlag = min(int(phase_max_lag), L - W)
                for lag in range(0, maxlag + 1):
                    Fs = Fa[L - W - lag:L - lag]
                    Fs = Fs - Fs.mean(axis=0)
                    fn = float(np.sum(Fs * Fs))
                    if fn <= 1e-15 or an <= 1e-15:
                        continue
                    c = float(np.sum(Fs * As)) / math.sqrt(fn * an)
                    if c > best_c:
                        best_c, best_lag = c, lag
                corr_lag = best_lag
                if phase_est == "joint":
                    # Joint-delay estimator: for each candidate lag regress
                    # F on (a, v).  The velocity term absorbs the plant phase
                    # at the closed-loop resonance, which biases the pure
                    # F/a cross-correlation by ~phi(omega)/omega.
                    As_c = Aa[L - W:L]
                    As_c = As_c - As_c.mean(axis=0)
                    Vs_c = np.asarray(V_h)[L - W:L]
                    Vs_c = Vs_c - Vs_c.mean(axis=0)
                    Xr = np.hstack([As_c, Vs_c])       # (W, 4)
                    XtXr = Xr.T @ Xr
                    XtXr[1, 1] += 1e-6 * (XtXr[0, 0] + 1.0)
                    XtXr[3, 3] += 1e-6 * (XtXr[2, 2] + 1.0)
                    try:
                        XtXr_inv = np.linalg.inv(XtXr)
                    except np.linalg.LinAlgError:
                        XtXr_inv = None
                    if XtXr_inv is not None:
                        best_res, jlag = 1e18, 0
                        for lag in range(0, maxlag + 1):
                            Fs_r = Fa[L - W - lag:L - lag]
                            Fs_r = Fs_r - Fs_r.mean(axis=0)
                            den = float(np.sum(Fs_r * Fs_r))
                            if den <= 1e-15:
                                continue
                            coef_r = XtXr_inv @ (Xr.T @ Fs_r)
                            res = float(np.sum((Fs_r - Xr @ coef_r) ** 2))
                            if res / den < best_res:
                                best_res, jlag = res / den, lag
                        if best_res < 1e17:
                            # if the joint fit hits the lag ceiling, fall back
                            # to the plain cross-correlation lag
                            best_lag = jlag if jlag < maxlag - 2 else corr_lag
                            Fs_c = Fa[L - W - best_lag:L - best_lag]
                            Fs_c = Fs_c - Fs_c.mean(axis=0)
                            fn = float(np.sum(Fs_c * Fs_c))
                            if fn > 1e-15 and an > 1e-15:
                                best_c = float(np.sum(Fs_c * As)) / \
                                    math.sqrt(fn * an)
                # physical delay: a[k] responds to F[k-delay-1]
                d_est_new = max(0, best_lag - 1)
                if phase_latch_delay:
                    if d_est_latch is None:
                        if t <= phase_start + phase_latch_window:
                            d_latch_candidates.append(d_est_new)
                            d_est_new = 0.0
                        else:
                            if d_latch_candidates:
                                d_est_latch = float(
                                    np.median(d_latch_candidates))
                            else:
                                d_est_latch = d_est_new
                            d_est_new = d_est_latch
                    else:
                        d_est_new = d_est_latch
                Fs = Fa[L - W - best_lag:L - best_lag]
                Vs = np.asarray(V_h)[L - W:L]
                # task-space dynamics F = m*a + b*v (shared m,b, per-axis
                # intercept), least squares over the window.
                Xd = np.zeros((4 * W, 4))
                Yd = np.zeros(4 * W)
                Xd[0:W, 0] = As[:, 0]
                Xd[0:W, 1] = Vs[:, 0]
                Xd[0:W, 2] = 1.0
                Yd[0:W] = Fs[:, 0]
                Xd[W:2 * W, 0] = As[:, 1]
                Xd[W:2 * W, 1] = Vs[:, 1]
                Xd[W:2 * W, 3] = 1.0
                Yd[W:2 * W] = Fs[:, 1]
                # regularize the v column so a weak excitation cannot make
                # the fit singular
                XtX = Xd.T @ Xd
                XtX[1, 1] += 1e-6 * (XtX[0, 0] + 1.0)
                try:
                    coef = np.linalg.solve(XtX, Xd.T @ Yd)
                    m_new = float(coef[0])
                    b_new = float(coef[1])
                except np.linalg.LinAlgError:
                    m_new, b_new = 1.9, 20.0
                if phase_m_fixed is not None:
                    m_new = float(phase_m_fixed)
                if phase_b_fixed is not None:
                    b_new = float(phase_b_fixed)
                m_new = float(np.clip(m_new, 0.2, 200.0))
                b_new = float(np.clip(b_new, 0.0, 2000.0))
                if phase_latch_mb:
                    if t <= phase_ident_end:
                        mb_latch = (m_new, b_new)
                    elif mb_latch is not None:
                        m_new, b_new = mb_latch
                if np.isfinite(m_new) and m_new > 0:
                    d_est = float(d_est_new)
                    m_est = m_new
                    b_est = b_new
                    if d_est > phase_delay_thresh:
                        phase_active = True
                    if phase_active:
                        d_safe = max(d_safe, d_est)
                    pm_use = (phase_pm_ident
                              if (t < phase_ident_end)
                              else phase_pm)
                    kp_bound = _kp_bound(Kv, m_est, d_safe * dt,
                                         pm_use, b=b_est)
                    d_est_hist.append(d_est)
                    m_est_hist.append(m_est)
                    kp_bound_hist.append(kp_bound)
                    if not phase_active:
                        phase_scale = 1.0
                    else:
                        phase_scale = float(np.clip(
                            kp_bound / spec["Kout"], phase_floor, 1.0))
                    phase_trace.append((round(t, 2), d_est, round(m_est, 2),
                                        round(b_est, 1), float(kp_bound),
                                        round(best_c, 3),
                                        round(phase_scale, 3)))
                    kout_min_tr = min(kout_min_tr, phase_scale)

        err_win = float(np.linalg.norm(goal - p_act))
        if k >= nsteps - nwin_e:
            ewin.append(err_win)
            onwin += int(on)
            k_eff_win.append(k_eff if on else Kp)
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
        "k_eff_mean": k_eff_sum / max(1, k_eff_n),
        "k_eff_win_mean": float(np.mean(k_eff_win)) if k_eff_win else float("nan"),
        "fc_mean": float(np.mean(fc_hist)) if fc_hist else float("nan"),
        "fc_min": float(np.min(fc_hist)) if fc_hist else float("nan"),
        "sup_e_max": sup_e_max,
        "sup_osc_max": sup_osc_max,
        "u_slow_max": u_slow_max,
        "sat_latch": 1 if sat_latch_on else 0,
        "sat_latch_t": sat_latch_t,
        "sat_latch_frac_max": sat_latch_frac_max,
        "sat_trace05": [round(float(np.mean(
            np.asarray(sat_bins[i:i + 500]))), 2)
            for i in range(0, min(len(sat_bins), 20000), 500)],
        "damp_latch": 1 if damp_latch_on else 0,
        "d_est": float(np.mean(d_est_hist)) if d_est_hist else float("nan"),
        "m_est": float(np.mean(m_est_hist)) if m_est_hist else float("nan"),
        "b_est": b_est,
        "kp_bound": float(np.mean(kp_bound_hist)) if kp_bound_hist
        else float("nan"),
        "phase_trace": phase_trace,
        "d_est_latch": (float(d_est_latch) if d_est_latch is not None
                        else float("nan")),
        "m_latch": (float(mb_latch[0]) if mb_latch is not None
                    else float("nan")),
        "b_latch": (float(mb_latch[1]) if mb_latch is not None
                    else float("nan")),
        "r_sched_mean": (rs_sum / rs_n if rs_n else float("nan")),
        "r_sched_min": (rs_min if rs_n else float("nan")),
        "r_sched_max": (rs_max if rs_n else float("nan")),
        "r_sched_frac_below_e0": (rs_below / rs_n if rs_n else float("nan")),
        "r_sched_late_mean": (rs_late_sum / rs_late_n if rs_late_n
                              else float("nan")),
        "rms_trace": rms_trace,
        "sq_est_mean": (sq_sum / sq_n if sq_n else float("nan")),
        "sq_est_late": (sq_late_sum / sq_late_n if sq_late_n
                        else float("nan")),
        "sq_w_mean": (sqw_sum / sqw_n if sqw_n else float("nan")),
        "sq_w_late": (sqw_late_sum / sqw_late_n if sqw_late_n
                      else float("nan")),
    }
    if return_signals:
        out["F_all"] = np.asarray(F_all)
        out["A_all"] = np.asarray(A_all)
        out["V_all"] = np.asarray(V_all)
    return out


if __name__ == "__main__":
    from arm_sched import gauss_spec
    spec = dict(gauss_spec(6400, 400, 0.0003), sched_fc=5)
    print("base", run4("S", spec=spec, dist="sine"))
    print("phase d3 ", run4("S", spec=spec, dist="sine", delay=3,
                            delay_mode="phase"))
    print("phase d10", run4("S", spec=spec, dist="sine", delay=10,
                            delay_mode="phase"))
    print("phase d15", run4("S", spec=spec, dist="sine", delay=15,
                            delay_mode="phase"))
