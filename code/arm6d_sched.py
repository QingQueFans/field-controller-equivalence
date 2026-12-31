"""arm6d_sched: full 6-D pose-hold operational-space PD on the UR10e.

This is the 6D transfer of the filtered-state gain-schedule study
(see arm_sched.py / FIELD_SCHED_ITERATION.md).  It is deliberately a
*pose-hold* controller: the task-space law

    F = Kp_p * e_p + Kv * (v_ref - v_meas)
    M = Kp_r * e_R - Kv_r * omega
    tau = J^T [F; M] + qfrc_bias

is an operational-space (resolved-acceleration-like) PD.  Position and
orientation errors are true site-frame errors; `e_R` is the base-frame
rotation vector of R_goal R^T.  The same filtered-state schedule idea is
used: schedule the translational Kp on the 5 Hz low-pass-filtered position
radius.  Two variants are provided:

    sched      : schedule only the translational 3D Kp (direct transfer)
    sched6     : schedule translational AND rotational Kp with the same
                 scalar (pose-level transfer; ablation)

Baselines are constant translational Kp = 2500/4000/5000/6400, plus the
field-like pocket (K_eff = Kp+4Kv outside, Kp+10Kv inside rp) on the raw
radius.  Rotational gains are matched: Kp_r = Kp * rot_scale and
Kv_r = Kv * rot_scale with rot_scale = 0.01 m^2 (a 10 cm lever arm squared).
The same rot_scale is used for every method; sched6 is the only variant
that scales Kp_r with the schedule.

Deliverables: experiments/data/field_sched_runs5.csv, table in
FIELD_SCHED_ITERATION.md section 14.  CPU only; no manuscript edits.
"""
import fcntl
import math

import mujoco
import numpy as np

from scipy import linalg

from arm_sched import keff
from ur10e_scene import X0, ik
from ur10e_scene import load as _load

_LOCK_PATH = "/tmp/ur10e_scene_load.lock"

ROT_SCALE = 0.01  # Kp_r = Kp * ROT_SCALE, Kv_r = Kv * ROT_SCALE


def load(e_mm=0.0, pillars=()):
    with open(_LOCK_PATH, "w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            return _load(e_mm, pillars)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def rotvec(R):
    """Fast rotation vector of a rotation matrix (small-angle safe)."""
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = math.acos(tr)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-4:
        # near pi: use the symmetric part
        A = 0.5 * (R + np.eye(3))
        ax = np.sqrt(np.clip(np.diag(A), 0.0, None))
        i = int(np.argmax(ax))
        v = R[:, i] + np.eye(3)[:, i]
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        return v * th
    ax = np.array([R[2, 1] - R[1, 2],
                   R[0, 2] - R[2, 0],
                   R[1, 0] - R[0, 1]]) / (2.0 * math.sin(th))
    return ax * th


def _rot_from_vec(rv):
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def run6d(mode="S", Kp=6400.0, Kv=60.0, spec=None, bias=0.02, T=20.0,
          meas_noise=0.0005, meas_noise_rot=0.0005, delay=3, seed=0,
          dist="const", win=2.0, tau_max=80.0, gate=0.06,
          rot_scale=ROT_SCALE, sched_rot=False, t_ramp=2.0,
          sine_hz=2.0, trace_win=0.0, sine_phase=0.0,
          tau_mode="none", tau_u0=0.7, tau_floor=0.2, sat_fc=2.0,
          sat_start=0.0, vel_guard=False, vel_ref=0.05, vel_pow=2.0,
          vel_guard_tau=None, vel_u_slow=0.0, mismatch=None,
          mismatch_val=1.0, guard_mode="none", guard_floor=0.05,
          guard_reserve=0.0, goal_pos=None, start_offset=None,
          sched_var="pos", gravity_comp=True, gravity_scale=1.0,
          guard_alpha=1.0, kv_scale=1.0,
          obs_type="kalman", obs_fc=2.0, obs_alpha=0.1, obs_r=None,
          vel_noise=0.0, vel_model_m=1.9, vel_model_b=20.0,
          vel_noise_tau=0.0, vel_quant=0.0):
    """One 6D pose-hold trial.

    mode S: direct schedule `spec` (or constant Kp when spec is const).
    Returns true end-effector position/orientation window metrics.
    """
    m, d = load(0.0)
    if mismatch == "damp":
        m.dof_damping[:] *= mismatch_val
        m.dof_frictionloss[:] *= mismatch_val
    elif mismatch == "inertia":
        m.body_inertia[:] *= mismatch_val
    m.actuator_gainprm[:, 0] = 0
    m.actuator_biasprm[:, :3] = 0
    rng = np.random.default_rng(seed)

    goal = (np.array(goal_pos, dtype=float) if goal_pos is not None
            else np.array([X0 + 0.022, 0.0, 0.20]))
    _off = (np.array(start_offset, dtype=float)
            if start_offset is not None else np.array([-0.10, 0.0, 0.0]))
    start = goal + _off
    qs, _ = ik(m, d, (start[0], start[1], start[2]), zdir=(0, 0, -1),
               restarts=4)
    qg, _ = ik(m, d, (goal[0], goal[1], goal[2]), zdir=(0, 0, -1),
               q0=qs, restarts=2)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
    # goal orientation = site frame at the goal IK solution
    d.qpos[:6] = qg
    mujoco.mj_forward(m, d)
    g_at_goal = np.array(d.qfrc_bias[:6], dtype=float).copy()
    R_goal = d.site_xmat[site].reshape(3, 3).copy()
    # initial state at qs
    d.qpos[:6] = qs
    mujoco.mj_forward(m, d)
    g_at_start = np.array(d.qfrc_bias[:6], dtype=float).copy()
    p_state = np.array(d.site_xpos[site]).copy()

    dt = m.opt.timestep
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    nwin = int(round(win / dt))
    ewin = []
    rwin = []
    exy = []
    ez = []
    buf = []
    tau_prev = np.zeros(6)
    sched_fc = (spec or {}).get("sched_fc", 0.0)
    use_filter = sched_fc > 0
    kp_rot0 = Kp * rot_scale
    # round-11: controller Kv mismatch (-30% => kv_scale=0.7).  The plant
    # damping/friction mismatch uses mismatch="damp".
    Kv_eff = Kv * float(kv_scale)
    kv_rot = Kv_eff * rot_scale
    sat_count = 0
    tau_sq = []
    kout_min = 1.0
    kout_ref = Kp
    k_eff_sum = 0.0
    k_eff_n = 0
    k_eff_win = []
    if spec is not None:
        kout_ref = spec["Kout"]
    rs_sum = 0.0
    rs_n = 0
    trace_n = 0
    trace_acc = 0.0
    trace_nsteps = int(round(trace_win / dt)) if trace_win > 0 else 0
    rms_trace = []
    sat_alpha = 1.0 - math.exp(-2.0 * math.pi * sat_fc * dt)
    tau_util_max = 0.0
    u_slow = 0.0
    u_slow_max = 0.0
    # ---- round-9/10 6D mechanism diagnostics ----
    # NB (round 10): round 9 stored the START-pose gravity under the name
    # g_at_goal (an overwrite).  Both poses are now kept explicitly.
    g_goal = g_at_goal.copy()
    g_start = g_at_start.copy()
    g_max_run = 0.0
    v_sched = np.zeros(3)
    # round-11: velocity estimated by differencing the noisy measured
    # position (vel_meas).  This cannot see a static velocity-sensor bias;
    # vel_sensed uses the controller's own J qvel + bias instead.
    v_meas_sched = np.zeros(3)
    # round-20 two-feature schedule (see arm_sched7): high-pass velocity-noise
    # estimate sets the low branch Kin_eff = Kv*sigma_v/sigma_p.
    v_noise_lp = np.zeros(3)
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
    v_model = np.zeros(3)          # round-15 model-based velocity
    v_model_sched = np.zeros(3)
    F_prev = np.zeros(3)
    vee_prev = None
    a_meas_sched = np.zeros(3)
    p_prev_m = None
    # round-16 signal-quality-aware fallback (same estimator as arm_sched7)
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
    # round-14: velocity observer from the noisy measured position.  Used
    # only for sched_var="vel_obs".  obs_type="kalman" is the steady-state
    # Kalman filter for the constant-velocity model with white acceleration
    # PSD (2*pi*obs_fc)^4 and measurement variance obs_r^2 (default:
    # meas_noise^2).  obs_type="ab" is a critically damped alpha-beta filter
    # (beta = alpha^2/(2-alpha)); obs_alpha is alpha.
    v_obs = np.zeros(3)
    x_obs = None
    k_obs = None
    if sched_var == "vel_obs":
        x_obs = [p_state.copy(), np.zeros(3)]
        if obs_type == "kalman":
            r_eff = float(obs_r if obs_r is not None else meas_noise)
            r_eff = max(r_eff, 1e-5)
            wn = 2.0 * math.pi * float(obs_fc)
            # acceleration PSD q_a = R * wn^4 gives a continuous-time
            # steady-state Kalman bandwidth of wn (gains ~sqrt(2)*wn,
            # wn^2), i.e. fc is a meaningful observer bandwidth.
            q_c = (r_eff ** 2) * wn ** 4
            A = np.array([[1.0, dt], [0.0, 1.0]])
            C = np.array([[1.0, 0.0]])
            Q = q_c * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                                [dt ** 2 / 2.0, dt]])
            R = np.array([[r_eff ** 2]])
            P = linalg.solve_discrete_are(A.T, C.T, Q, R)
            K = P @ C.T @ np.linalg.inv(C @ P @ C.T + R)
            k_obs = (float(K[0, 0]), float(K[1, 0]))
        elif obs_type == "ab":
            a_obs = float(obs_alpha)
            b_obs = (a_obs ** 2 / (2.0 - a_obs)) if a_obs < 2.0 else 0.0
            k_obs = (a_obs, b_obs)
        else:
            raise ValueError(obs_type)
    sat_joint_first = -1
    sat_t_first = float('nan')
    sat_ratio_first = float('nan')
    sat_joint_counts = np.zeros(6)
    sat_ratio_joint_first = np.zeros(6)
    comp_ratio_bias_max = 0.0
    comp_ratio_jtf_max = 0.0
    comp_ratio_at_sat = (float('nan'), float('nan'))
    guard_min_factor = 1.0
    guard_reserve_rel = float(guard_reserve)

    # round-17 colored/quantized velocity-sensor noise
    _vel_ar = None
    _vel_phi = 0.0
    if vel_noise > 0 and vel_noise_tau > 0:
        _vel_phi = math.exp(-dt / float(vel_noise_tau))
        _vel_ar = rng.normal(0.0, vel_noise, 3)
    for k in range(int(T / dt)):
        t = k * dt
        mujoco.mj_forward(m, d)
        p_act = np.array(d.site_xpos[site])
        R_act = d.site_xmat[site].reshape(3, 3).copy()
        if trace_win > 0:
            trace_acc += float(np.sum((goal - p_act) ** 2))
            trace_n += 1
            if trace_n >= trace_nsteps:
                rms_trace.append(math.sqrt(trace_acc / trace_n))
                trace_acc = 0.0
                trace_n = 0
        p_raw = p_act + rng.normal(0.0, meas_noise, 3)
        R_meas = R_act
        if meas_noise_rot > 0:
            rv = rng.normal(0.0, meas_noise_rot, 3)
            R_meas = _rot_from_vec(rv) @ R_act

        if use_filter:
            p_state += (p_raw - p_state) * (
                1.0 - math.exp(-2.0 * math.pi * sched_fc * dt))

        if sched_var == "vel_obs":
            pp = x_obs[0] + dt * x_obs[1]
            vv = x_obs[1].copy()
            res = p_raw - pp
            if obs_type == "kalman":
                x_obs[0] = pp + k_obs[0] * res
                x_obs[1] = vv + k_obs[1] * res
            else:
                x_obs[0] = pp + k_obs[0] * res
                x_obs[1] = vv + k_obs[1] * res / dt
            v_obs = x_obs[1].copy()

        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, :6], jr[:, :6]])
        v_task = J[:3, :6] @ d.qvel[:6]
        omega = J[3:, :6] @ d.qvel[:6]
        if dist == "sine":
            db = bias * math.sin(2.0 * math.pi * float(sine_hz) * t
                                 + float(sine_phase))
        elif dist == "sinebias":
            db = bias + 0.03 * math.sin(2.0 * math.pi * float(sine_hz) * t
                                        + float(sine_phase))
        elif dist == "step":
            db = bias if t >= 10.0 else 0.0
        else:
            db = bias
        v_meas = v_task + np.array([0.0, db, 0.0])
        if vel_noise > 0:
            if vel_noise_tau > 0:
                _vel_ar = (_vel_phi * _vel_ar
                           + vel_noise * math.sqrt(max(0.0, 1.0 - _vel_phi ** 2))
                           * rng.normal(0.0, 1.0, 3))
                v_meas = v_meas + _vel_ar
            else:
                v_meas = v_meas + rng.normal(0.0, vel_noise, 3)
        if vel_quant > 0:
            v_meas = np.round(v_meas / vel_quant) * vel_quant
        _falpha = 1.0 - math.exp(-2.0 * math.pi * sched_fc * dt)
        if use_filter and sched_var == "vel_meas":
            if p_prev_m is None:
                p_prev_m = p_raw.copy()
            v_inst = (p_raw - p_prev_m) / dt
            p_prev_m = p_raw.copy()
            v_meas_sched += (v_inst - v_meas_sched) * _falpha
        elif use_filter and sched_var == "vel_model":
            v_model += dt * (F_prev - vel_model_b * v_model) / \
                max(vel_model_m, 1e-9)
            v_model_sched += (v_model - v_model_sched) * _falpha
        elif use_filter and sched_var == "acc_meas":
            if vee_prev is None:
                vee_prev = v_meas.copy()
            a_inst = (v_meas - vee_prev) / dt
            vee_prev = v_meas.copy()
            a_meas_sched += (a_inst - a_meas_sched) * _falpha
        elif use_filter and sched_var != "pos":
            v_sched += (v_meas - v_sched) * _falpha
        if _ka:
            v_noise_lp += (v_meas - v_noise_lp) * _ka_alpha
            _res_v = v_meas - v_noise_lp
            noise_ewma += (float(np.mean(_res_v * _res_v))
                           - noise_ewma) * _ka_est_alpha
        if sched_var == "vel_sq":
            if vee_prev_sq is None:
                vee_prev_sq = v_meas.copy()
            dvee = v_meas - vee_prev_sq
            vee_prev_sq = v_meas.copy()
            qv = 0.5 * float(np.mean(dvee * dvee))
            sq_ewma += (qv - sq_ewma) * sq_alpha
            sq_est = math.sqrt(max(sq_ewma, 0.0))
            sig = float(sq_oracle) if sq_oracle is not None else sq_est
            if sq_mode == "switch":
                sq_w = 1.0 if sig <= sq_thresh else 0.0
            else:
                sq_w = float(np.clip(
                    (sq_hi - sig) / max(sq_hi - sq_lo, 1e-9), 0.0, 1.0))
        # smoothstep position reference start->goal over t_ramp
        if t < t_ramp:
            s = t / t_ramp
            s = s * s * (3.0 - 2.0 * s)
            p_ref = start + (goal - start) * s
            v_ref = (goal - start) * (6.0 * s * (1.0 - s) / t_ramp)
        else:
            p_ref = goal.copy()
            v_ref = np.zeros(3)

        e_p = p_ref - p_raw
        e_R = rotvec(R_goal @ R_meas.T)

        r = float(np.linalg.norm(goal - p_raw))
        on = r < gate
        if spec is not None:
            if sched_var == "pos":
                r_sched = float(np.linalg.norm(goal - p_state)) \
                    if use_filter else r
            elif sched_var == "vel_sensed":
                r_sched = float(np.linalg.norm(
                    v_sched[:int((spec or {}).get("sched_dims", 3))]))
            elif sched_var == "vel_raw":
                r_sched = float(np.linalg.norm(v_meas))
            elif sched_var == "vel_meas":
                r_sched = float(np.linalg.norm(v_meas_sched))
            elif sched_var == "vel_obs":
                r_sched = float(np.linalg.norm(v_obs))
            elif sched_var == "vel_model":
                r_sched = float(np.linalg.norm(v_model_sched))
            elif sched_var == "acc_meas":
                r_sched = float(np.linalg.norm(a_meas_sched))
            elif sched_var == "vel_sq":
                e0v = float(spec.get("e0v", 0.005))
                e0r = float(spec.get("e0r", 0.0003))
                rp0 = (float(np.linalg.norm(goal - p_state))
                       if use_filter else r)
                if sq_fallback == "const":
                    r_sched = float(np.linalg.norm(v_sched)) / max(e0v, 1e-9)
                else:
                    r_sched = (
                        sq_w * float(np.linalg.norm(v_sched))
                        / max(e0v, 1e-9)
                        + (1.0 - sq_w) * rp0 / max(e0r, 1e-9))
            else:
                raise ValueError(sched_var)
            rs_sum += r_sched
            rs_n += 1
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
            spec_use = spec
            if _ka:
                _sighat = math.sqrt(max(noise_ewma, 0.0))
                _kinad = _ka_gain * _ka_kv * _sighat / max(_ka_sigp, 1e-9)
                _kinad = min(max(_kinad, _ka_floor), _ka_cap)
                spec_use = dict(spec)
                spec_use["Kin"] = _kinad
            k_eff = keff(spec_use, r_sched) if on else Kp
            if sched_var == "vel_sq" and sq_fallback == "const" and on:
                k_eff = sq_w * k_eff + (1.0 - sq_w) * sq_const_kp
        else:
            k_eff = Kp
        if tau_mode == "slowcap":
            if t >= sat_start and u_slow > tau_u0:
                k_eff *= float(np.clip(tau_u0 / u_slow, tau_floor, 1.0))
        if vel_guard and (vel_guard_tau is None
                          or tau_max <= vel_guard_tau) and \
                (vel_u_slow <= 0 or u_slow > vel_u_slow):
            vn = float(np.linalg.norm(v_task))
            k_eff *= 1.0 / (1.0 + (vn / float(vel_ref)) ** vel_pow)
        k_eff_sum += k_eff
        k_eff_n += 1
        kp_rot = k_eff * rot_scale if sched_rot else kp_rot0
        kout_min = min(kout_min, k_eff / max(kout_ref, 1e-9))

        F = k_eff * e_p + Kv_eff * (v_ref - v_meas)
        F_prev = F.copy()
        M = kp_rot * e_R - kv_rot * omega
        g_now = np.array(d.qfrc_bias[:6], dtype=float)
        g_max_run = max(g_max_run, float(np.max(np.abs(g_now))))
        c_tau = J.T @ np.concatenate([F, M])
        g_ff = (g_now * float(gravity_scale) if gravity_comp
                else np.zeros(6))
        tau_unc = c_tau + g_ff
        if guard_mode != "none":
            # 6D-aware per-joint torque-budget guard: reserve the gravity
            # torque first, scale the whole controller torque (equivalently
            # Kp) so that no joint's controller contribution exceeds its
            # residual budget.  This is a scalar ceiling computed from the
            # worst joint (min over joints).
            resid = tau_max - np.abs(g_ff)
            avail = np.maximum(resid, 0.0)
            abs_c = np.abs(c_tau)
            fac_j = np.where(abs_c > 1e-9, avail / np.maximum(abs_c, 1e-9),
                             1.0)
            fac = float(np.min(fac_j))
            if guard_mode == "reserve":
                # scale only the proportional term: recompute F with Kp*fac
                fac = max(fac, float(guard_floor))
                k_eff2 = k_eff * fac
                F = k_eff2 * e_p + Kv_eff * (v_ref - v_meas)
                M = kp_rot * e_R - kv_rot * omega
                c_tau = J.T @ np.concatenate([F, M])
                tau_unc = c_tau + g_ff
            elif guard_mode == "softprio":
                # round-10: allocate each joint's budget between the
                # gravity feedforward and the controller in proportion to
                # their demand, gravity weighted by guard_alpha.  perjoint
                # is the alpha->inf limit; ctrl-first is alpha=0.
                dg = np.abs(g_ff) * float(guard_alpha)
                tot = dg + abs_c
                bg = np.where(tot > 1e-12, tau_max * dg / tot, tau_max)
                bc = np.maximum(tau_max - np.abs(np.clip(g_ff, -bg, bg)),
                                0.0)
                tau_unc = (np.clip(g_ff, -bg, bg)
                           + np.clip(c_tau, -bc, bc))
            else:  # "perjoint": per-joint hard allocation of residual budget
                tau_c = np.clip(c_tau, -avail, avail)
                tau_unc = tau_c + g_ff
            guard_min_factor = min(guard_min_factor, fac)
        tau_util = float(np.max(np.abs(tau_unc)) / tau_max)
        tau_util_max = max(tau_util_max, tau_util)
        u_slow += (tau_util - u_slow) * sat_alpha
        u_slow_max = max(u_slow_max, u_slow)
        sat_now = np.abs(tau_unc) > tau_max
        if np.any(sat_now) and sat_joint_first < 0:
            jf = int(np.argmax(np.abs(tau_unc)))
            sat_joint_first = jf
            sat_t_first = t
            sat_ratio_first = float(np.abs(tau_unc[jf]) / tau_max)
            sat_ratio_joint_first = np.abs(tau_unc) / tau_max
            bj = float(np.max(np.abs(g_now) / tau_max))
            cj = float(np.max(np.abs(c_tau) / tau_max))
            comp_ratio_at_sat = (bj, cj)
        if np.any(sat_now):
            sat_joint_counts += sat_now.astype(float)
            comp_ratio_bias_max = max(
                comp_ratio_bias_max,
                float(np.max(np.abs(g_now) / tau_max)))
            comp_ratio_jtf_max = max(
                comp_ratio_jtf_max,
                float(np.max(np.abs(c_tau) / tau_max)))
        sat_count += int(np.max(np.abs(tau_unc)) > tau_max)
        tau = np.clip(tau_unc, -tau_max, tau_max)
        tau_sq.append(float(np.max(np.abs(tau))))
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
        mujoco.mj_step(m, d)

        if k >= int(T / dt) - nwin:
            p_now = np.array(d.site_xpos[site])
            R_now = d.site_xmat[site].reshape(3, 3)
            _dp = goal - p_now
            ewin.append(float(np.linalg.norm(_dp)))
            exy.append(float(np.linalg.norm(_dp[:2])))
            ez.append(float(abs(_dp[2])))
            rwin.append(float(np.linalg.norm(rotvec(R_goal @ R_now.T))))
            k_eff_win.append(k_eff)

    p_end = np.array(d.site_xpos[site])
    ew = np.asarray(ewin)
    rw = np.asarray(rwin)
    pos_rms = float(np.sqrt(np.mean(ew ** 2)) * 1000)
    xy_rms = float(np.sqrt(np.mean(np.asarray(exy) ** 2)) * 1000)
    z_rms = float(np.sqrt(np.mean(np.asarray(ez) ** 2)) * 1000)
    rot_rms = float(np.sqrt(np.mean(rw ** 2)) * 1000)  # mrad
    # composite pose metric with a 10 cm lever arm: 1 mrad = 0.1 mm
    pose_rms = float(math.sqrt(pos_rms ** 2 + (0.1 * rot_rms) ** 2))
    return {
        "final_mm": float(np.linalg.norm(goal - p_end) * 1000),
        "pos_rms_mm": pos_rms,
        "xy_rms_mm": xy_rms,
        "z_rms_mm": z_rms,
        "rot_rms_mrad": rot_rms,
        "pose_rms_mm": pose_rms,
        "sat_frac": sat_count / max(1, int(T / dt)),
        "tau_rms": float(np.sqrt(np.mean(np.square(tau_sq)))),
        "tau_util_max": tau_util_max,
        "u_slow_max": u_slow_max,
        "kout_min": kout_min,
        "k_eff_mean": k_eff_sum / max(1, k_eff_n),
        "k_eff_win_mean": float(np.mean(k_eff_win)) if k_eff_win else float("nan"),
        "r_sched_mean": (rs_sum / rs_n if rs_n else float("nan")),
        "rms_trace": rms_trace,
        "sq_est_mean": (sq_sum / sq_n if sq_n else float("nan")),
        "sq_est_late": (sq_late_sum / sq_late_n if sq_late_n
                        else float("nan")),
        "sq_w_mean": (sqw_sum / sqw_n if sqw_n else float("nan")),
        "sq_w_late": (sqw_late_sum / sqw_late_n if sqw_late_n
                      else float("nan")),
        # round-9 mechanism
        "g_goal": g_goal.tolist(),
        "g_goal_max": float(np.max(np.abs(g_goal))),
        "g_goal_joint": int(np.argmax(np.abs(g_goal))),
        "g_start": g_start.tolist(),
        "g_start_max": float(np.max(np.abs(g_start))),
        "g_start_joint": int(np.argmax(np.abs(g_start))),
        "g_max_run": float(g_max_run),
        "sat_joint_first": sat_joint_first,
        "sat_t_first": sat_t_first,
        "sat_ratio_first": sat_ratio_first,
        "sat_ratio_joint_first": sat_ratio_joint_first.tolist(),
        "sat_joint_frac": (sat_joint_counts / max(1, int(T / dt))).tolist(),
        "comp_ratio_bias_max": comp_ratio_bias_max,
        "comp_ratio_jtf_max": comp_ratio_jtf_max,
        "comp_ratio_at_sat_bias": comp_ratio_at_sat[0],
        "comp_ratio_at_sat_jtf": comp_ratio_at_sat[1],
        "guard_min_factor": guard_min_factor,
    }


if __name__ == "__main__":
    from arm_sched import gauss_spec
    spec = dict(gauss_spec(6400, 400, 0.0003), sched_fc=5.0)
    for dist, bias in [("const", 0.0), ("const", 0.02), ("sine", 0.03)]:
        print("const4000", dist, bias,
              run6d(spec={"type": "const", "Kout": 4000, "Kin": 4000,
                          "e0": 0.0005}, Kp=4000, dist=dist, bias=bias))
    print("sched noise", run6d(spec=spec, Kp=6400, dist="const", bias=0.0))
    print("sched 2hz", run6d(spec=spec, Kp=6400, dist="sine", bias=0.03))
