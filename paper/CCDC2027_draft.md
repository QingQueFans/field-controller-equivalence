# When Does a Field Controller Add Value? A Gain-Scheduled PD Equivalence and a Signal-Quality Precondition

AUTHOR: Minglang Li
AFFIL: Southwest Jiaotong University
ADDR: Chengdu, Sichuan 611756, China
EMAIL: 2222070426@qq.com
ORCID: 0009-0005-9648-3434

ABSTRACT: Velocity-reference capture fields are used to add terminal precision, but whether they contribute a separate mechanism or extra loop gain is rarely tested under matched conditions. We show analytically that a class of velocity-reference capture fields is, at DC, a gain-scheduled PD law: outside a 0.5 mm capture pocket the field adds four times the velocity gain to the proportional gain and inside it ten times. With effective gain, horizon and integral tuning matched, path tracking reproduces the field in a 2D planar hold and a 6D UR10e pose hold; the reported 2.2, 15 and 100 times advantages and the 0.9 mm floor are gain-mismatch and finite-horizon artifacts. The defensible residue is a state-dependent gain. Filtering the scheduling state, not the feedback error, yields a joint white-noise, 2 Hz and DC Pareto point: in ten paired seeds, a 5 Hz filtered radius and a filtered sensed velocity both reach it where fixed gains do not. The schedule is a state-selected low/high mixture, not a per-condition optimum; it does not beat the per-condition best fixed gain, and its value is the joint point across conditions. The velocity result requires sensed rather than differentiated velocity and white or only weakly colored noise below about 0.016 to 0.020 m/s; its DC advantage requires a bias above about 0.02 m/s, and at 0.005 m/s a 20 ms correlation time removes the white-noise advantage while DC and 2 Hz rejection survives. Hardware remains untested.

KEYWORDS: potential fields, capture set, gain scheduling, PD control, impedance control, robot assembly, negative results

## I. Introduction

Capture sets and potential fields occupy a central place in robotic assembly. A designed attractor is intended to draw a part into a target even when the approach is imperfect, and potential-field formulations have long been used to generate approach motions [1], [2]. In free-space position control, however, the same motion can be produced by a well-tuned PD law [3]. The question that motivates this paper is therefore not whether a field can be implemented, but whether it contributes precision that a controller cannot.

A re-verification of an earlier UR10e field-versus-path study produced a set of claims that would, if correct, make a capture field a precision mechanism in its own right: (i) with the same gains (K_{p}=200, K_{v}=60) and a 0.02 m/s lateral velocity bias, path tracking ends at 6.00 mm and field takeover at 2.73 mm, a 2.2x advantage; (ii) adding integral action, the field reaches 0.056 mm while path+I "stops" at 0.90 mm, a 15x advantage; (iii) at low noise the field is 100x more precise (0.008 vs 0.83 mm); and (iv) the field is 1.8x better against a 2 Hz disturbance at high gain. The first claim also yields a widely repeated "0.45x equivalent compliance."

This paper explains why. The central observation is that the velocity-reference field in this family is not a separate force. Outside a 0.5 mm capture pocket it sets the reference velocity to 4e and inside it to 10e, so with a proportional-derivative task-space law it is a PD law whose proportional gain is K_{p}+4K_{v} outside the pocket and K_{p}+10K_{v} inside. At DC the field's error ratio is K_{p}/(K_{p}+4K_{v}), which is 0.45 at K_{p}=200 and 0.87 at K_{p}=1600. Once effective gain, horizon and integral tuning are matched, a path tracker reproduces the field's steady-state performance; the headline numbers are artifacts of violating those conditions, and the 0.9 mm "floor" is a six-second integrator transient. The only defensible residue is a state-dependent gain, not a capture mechanism; the constructive question is what that gain can buy.

The contributions are fourfold. First, we give a closed-form equivalence for the velocity-reference capture-field family, including the pocket gains and the DC ratio, and we use it to account for the 0.45x figure and the 2.2x/15x/100x reports (Section IV). Second, we define a re-evaluation protocol—matched effective gain, per-method integral tuning, a 20 s settled horizon, a true-position window RMS, paired seeds where the comparison is stochastic, and delay in milliseconds—and show that each headline claim loses its force under it (Section IV). Third, we develop a constructive corollary: filtering the scheduling state, not the feedback error, gives a 2D and a 6D Pareto point that no fixed gain attains, and the sensed-velocity variant is stronger and survives ±40% K_{v} and damping mismatch in 2D (Section V). Fourth, we identify a signal-quality precondition: the velocity variant fails when velocity is differenced from noisy position, is blind to a static velocity bias, and loses significance above σ≈0.016–0.020 m/s, while encoder-grade noise is four to eighteen times inside that boundary (Section VI).

We emphasize what this paper is not. The qualitative statement that a potential field is position feedback, that free-space impedance reduces to PD and that gain scheduling exploits state-dependent stiffness is classical [1], [3]. Our contribution is the quantitative audit of one field family and a schedule design that follows from it. The study is simulation-only, free-space, and restricted to hand-designed velocity-reference fields; contact, safety filters and learned fields are outside its scope. We report the negative results—no delay-margin gain, no saturation-margin gain, failure of the white-noise Pareto point under colored noise, and no hardware validation—as limits rather than footnotes.

## II. Related Work

### A. Fields, Impedance, and Precision

Potential fields [1] and navigation functions [2] establish that a field is a state-dependent feedback map: for a quadratic attractor the commanded force is proportional to position error, and the navigation-function guarantee is a property of the potential's topology rather than of a gain. The canonical critique [4] shows that the limitations of potential fields are geometric and dynamic (local minima, narrow passages, oscillation), not gain-related. Impedance control [3] and PD with gravity compensation [5] make the same point from the control side: in free space with zero desired contact force, impedance reduces to PD-like position and velocity feedback. Allen et al. [6] show that an analytic PD law can be both precise and compliant, so terminal precision alone is not evidence of a field-specific mechanism. A field-versus-PD comparison is thus meaningful only if the effective gains are matched; this is the protocol we adopt.

### B. Gain Scheduling

Shamma and Athans [7] and Leith and Leithead [8] show when a family of frozen-parameter controllers approximates a nonlinear plant: the schedule must vary slowly relative to the closed-loop dynamics, and frozen-parameter stability is not sufficient. Strässer et al. [9] give modern guarantees for gain-scheduled bilinear plants. A capture field with a pocket and a gate is a schedule with two discontinuities, so these conditions are not automatic. This is precisely why a schedule can have a different delay and saturation margin from any constant gain, and why we test those margins explicitly.

### C. Path Following, Trajectory Tracking, and Integral Action

Aguiar and Hespanha [10] formalize path following against trajectory tracking; timing is part of the problem statement, not a detail. Dynamical movement primitives [11] are attractor-based trajectory generators, a different object from a state-feedback field, and conflating the two is common. Integral action is the standard DC remedy [12], and anti-windup determines the transient that remains when the integrator is saturated [13]. A field-versus-path claim that quotes a terminal error at a short horizon is therefore ambiguous by construction: it may be measuring the integrator's transient and anti-windup state rather than a steady-state floor.

### D. Compositional, Learned, and Constraint Fields

Riemannian motion policies [14] and RMPflow [15] compose acceleration policies under metrics; with a single isotropic task the result is impedance/PD-like, while multi-task composition is genuinely richer. Learned geometric potentials [16] shape variable impedance and make stiffness state-dependent and data-driven. Barrier functions [17] define admissible sets rather than gains, and recent comparisons [18] treat artificial potential fields as safety filters. Modern uses of the word "field" therefore span representations, planners and constraints. Our claim is scoped to hand-designed velocity-reference fields with a capture pocket in unconstrained regulation; we do not claim that all fields reduce to PD, only that this family does.

### E. Gap

The literature contains the qualitative ingredients, but a search of potential-field, impedance, gain-scheduling and path-tracking work did not return the closed-form pocket schedule of this family, a matched-effective-gain re-evaluation of its headline advantages, or a construction of the schedule that follows. That gap is the paper.

## III. Models and Controllers

### A. Plant and Protocol

All experiments use a 6-DoF UR10e model in MuJoCo under task-space torque control. The actuator position gains are zero, the commanded joint torque is τ = qfrc_bias + J^{T}[F;M], and the task-space force and moment are computed at 1 kHz. Torque is saturated at 80 N·m, the measurement noise is 0.5 mm white unless stated, and the control delay is 3 steps, i.e., 3 ms, because dt = 1 ms. Earlier internal tables quoted these delays in "ms" with the step count doubled; we use milliseconds throughout.

In the 2D hold the task is planar end-effector position and F is a planar force. In the 6D hold we command a force and a moment; the rotational error is e_{R} = log(R_{goal}R^{T}), and the rotational stiffness and damping are fixed at K_{p,R}=0.01K_{p} and K_{v,R}=0.01K_{v} (a 10 cm lever arm). The 6D metric is the pose-composite RMS √(p^{2}+(0.1θ)^{2}), where θ is the rotation error; position-only values are stated where relevant. Each run lasts 20 s, and we take the RMS of the true (unmeasured) error over the last 2 s. Every cell uses ten seeds (0–9); differences are paired by seed and tested with a two-sided t-test. Headline cells were replicated with ten additional held-out seeds (10–19): the 2D white-noise boundary remains 0.018–0.020 m/s (at 0.018 the velocity schedule is 0.1246 mm against 0.1262 mm for constant 4000, and at 0.020 it reverses to 0.1325 against 0.1296 mm). In the held-out 6D scan (pose-composite RMS) the advantage is still present at σ=0.016 (0.1446 against 0.1498 mm) and reverses at 0.018, so the 6D boundary is bracketed between 0.016 and 0.020 m/s. The same held-out seeds are used for the schedule re-tuning in Section V-D.

Three conditions are used throughout. "DC" is a constant lateral velocity bias of 0.02 m/s; "noise" is the white position-measurement noise alone (0.5 mm); "2 Hz" is a sinusoidal velocity bias of amplitude 0.03 m/s at 2 Hz. The bias is injected into the sensed end-effector velocity, so it is a velocity-sensing error, not a physical load. Force and load results are separate and are not used for any claim here.

### B. Field Law and Path Tracker

Let r = ||goal − p||. The field is active when r < 60 mm. Inside the pocket r < r_{p} = 0.5 mm it sets the reference velocity to v_{r} = 10e. For r_{p} ≤ r < 60 mm it sets v_{r} = (0.8e/r) min(0.5, 5r); because r < 60 mm, 5r < 0.3 < 0.5, the minimum is 5r and v_{r} = 4e. The path tracker sets v_{r} = 0. In both cases the task-space law is

[[EQ:1]]
F = K_{p}e + K_{v}(v_{r} − v) + K_{i}∫e dt
[[/EQ]]

where e = goal − p, v is the sensed end-effector velocity, and the integral is clamped at ±2 mm·s with K_{i}=2000 unless noted. The field replaces only v_{r}; it does not add a separate force, a potential gradient, or a different feedback channel.

### C. The Equivalent Schedule and Two Direct Schedules

Substituting v_{r} into (1) gives the key form. Outside the pocket, for r_{p} ≤ r < 60 mm,

[[EQ:2]]
F = (K_{p}+4K_{v})e − K_{v}v + K_{i}∫e dt
[[/EQ]]

and inside the pocket,

[[EQ:3]]
F = (K_{p}+10K_{v})e − K_{v}v + K_{i}∫e dt.
[[/EQ]]

The field is therefore a PD law with a piecewise-constant proportional gain: K_{p}+4K_{v} outside the pocket and K_{p}+10K_{v} inside it. The velocity-feedback gain is unchanged. We call a controller of this form a schedule. Fig. 1 shows this law for K_{p}=1600 and K_{v}=60.

Two schedules are then constructed directly, without a velocity reference. The radius schedule filters the measured position and sets the effective proportional gain from the distance between the filtered position and the goal:

[[EQ:4]]
K_{p,eff} = K_{out} + (K_{in}−K_{out}) exp[−(ρ_{f}/e_{0})^{2}]
[[/EQ]]

where ρ_{f} = ||LPF_{5Hz}(p)−goal||. The velocity schedule filters the sensed velocity vector and sets the effective proportional gain from its magnitude:

[[EQ:5]]
K_{p,eff} = K_{out} + (K_{in}−K_{out}) exp[−(ρ_{v}/e_{0v})^{2}]
[[/EQ]]

where ρ_{v} = ||LPF_{5Hz}(v_{sensed})||. The parameters are K_{out}=6400 (high-gain branch), K_{in}=400 (low-gain branch), e_{0}=0.3 mm, e_{0v}=5 mm/s and K_{v}=60. The 5 Hz low-pass filter acts on the scheduling state only; the feedback error and velocity remain raw. In (5) the sensed velocity includes the velocity-bias channel, so a static bias is visible to the scheduler. It is taken from the filtered joint-velocity vector, v_{sensed} = Jq̇, not by differentiating the position measurement. Section VI makes this distinction decisive.

## IV. The Equivalence

### A. Analytic Result

Equations (2) and (3) are the analytic result: for this field family and r < 60 mm, the field is exactly a gain-scheduled PD law. The proof is the substitution of Section III-B. At DC, with K_{i}=0 and a constant velocity bias b, setting F=0 and v=b gives

e_{field} = K_{v}b/(K_{p}+4K_{v}),  e_{path} = K_{v}b/K_{p},

so the ratio is exactly

e_{field}/e_{path} = K_{p}/(K_{p}+4K_{v}).

At K_{p}=200 and K_{v}=60 this is 0.4545; at K_{p}=1600 it is 0.870. The "0.45x equivalent compliance" is therefore not a property of the field. It is the value at K_{p}=200 of a ratio that tends to one as K_{p} grows, and at the gain used in the low-noise claims the same field offers a 13% DC advantage. With integral action, both methods drive the steady-state error to zero in the ideal model and to the measurement-noise floor in the realistic model; the pocket affects only the transient. At K_{p}=200, path+I falls from 0.898 mm at 6 s to 0.097 mm at 10 s and 0.030 mm at 20 s, while field+I reads 0.056, 0.105 and 0.061 mm at the same instants. Retuning K_{i} from 2000 to 1000 lowers the 6 s path value to 0.134 mm, so the "floor" is a tuning- and horizon-dependent transient rather than a property of path tracking.

### B. Empirical Equivalence

Table I compares the field with a constant-gain path at the same K_{p} and at K_{p}+240 in the no-integral case, now with ten seeds and a 20 s horizon. The field matches path tracking at the shifted gain to within 0.006 mm in every cell mean. The ten-seed means reproduce the original single-seed terminal values to within 0.013 mm at every K_{p} and for both methods; the largest change is at K_{p}=1600, where the window RMS includes the 0.5 mm measurement-noise floor rather than a terminal sample. The DC-equivalent gains implied by the means are 439, 638, 1037 and 1825 N/m: the K_{p}=200 entry is one N/m below K_{p}+240, while the K_{p}=1600 entry is 15 N/m below because the noise floor adds in quadrature to a 0.65 mm bias error. Outside the pocket the analytic match is exact. This is the quantitative content of the "same gains" claim: the field's 2.2x at K_{p}=200 is the 240 N/m of extra stiffness.

[[TABLE]]
caption: **TABLE I.** DC equivalence without integral action (bias 0.02 m/s, 0.5 mm noise, 3 ms delay), ten seeds, T=20 s true-position window RMS; mean±sd, and the paired field−path difference. The analytic equality is seed-independent. K_{p} in N/m, errors in mm.
| K_{p} | field | path, same K_{p} | path, K_{p}+4K_{v} | field − path+ |
| 200 | 2.734±0.012 | 6.005±0.011 | 2.734±0.012 | +0.0000 |
| 400 | 1.882±0.012 | 3.007±0.012 | 1.882±0.012 | −0.0002 |
| 800 | 1.158±0.013 | 1.507±0.012 | 1.162±0.013 | −0.0040 |
| 1600 | 0.658±0.012 | 0.760±0.013 | 0.663±0.013 | −0.0055 |
[[/TABLE]]

Two further checks agree. In the 6D hold, a field-like pocket (K_{out}=6640 with the raw radius ring) behaves like a constant K_{p}=6400: position RMS is 0.248/0.176/0.265 mm versus 0.250/0.171/0.268 mm at DC/noise/2 Hz, with no pocket-specific precision. The second pocket branch is masked by the 0.5 mm measurement noise, as it is in 2D. In addition, the 2 Hz field advantage that was reported as 1.8x at high gain is absent when the metric is a true-position window RMS: the pocket and the constant gain differ by at most 0.012 mm in 6D. That 1.8x was a terminal-phase sample.

### C. A Re-Evaluation Protocol

The original comparisons violated five conditions. (R1) The effective gain must be matched: path at K_{p}+4K_{v} against the field at K_{p}, not both at K_{p}. (R2) Each method must receive the same tuning budget; the best K_{i} must be reported for each, not the field's K_{i} applied to the path. (R3) The horizon must be settled, or a time-to-band must be reported; a 6 s snapshot is not a steady state. (R4) The metric must be a true-position window RMS, not a terminal sample of the measurement, and stochastic comparisons must use paired seeds (ten in Section V). (R5) Units and disturbances must be separated: 3 steps at 1 ms is 3 ms, and a velocity-sensing bias is not a force. R1 removes the 2.2x, 15x and 100x comparisons; R3 removes the 0.9 mm floor; R2 and R4 explain why the same numbers were not stable under retuning or reseeding.


### D. Remarks: Matched Loops, Noise Bandwidth, and the Gravity Floor

Three consequences of the equivalence and of the schedule bound what a field or a schedule can buy.

**Proposition 1 (matched frozen loop).** At any instant at which K_{p,eff} is frozen, the closed loop is exactly the constant-gain PD loop with K_{p}=K_{p,eff} and the same K_{v}; all frozen-branch noise, delay and saturation properties are therefore those of that constant gain. If the schedule were independent of the disturbance, Jensen's inequality would give E[cost(K_{p,eff})] ≥ min_{K}cost(K). A strict advantage thus requires the gain to be correlated with the disturbance. The velocity schedule supplies exactly this correlation: it selects K_{p}=400 when the sensed speed is small, the white-noise condition, and K_{p}=6400 when a velocity bias is present. The advantage is a state-dependent selection in time and frequency, not a different loop shape; this is also why the delay and saturation margins are inherited from the high branch rather than improved.

**Proposition 2 (scheduling-filter noise bandwidth).** Let the sensed velocity carry white noise of variance σ_{v}^{2} per component, sampled at dt, and let the scheduling state be a first-order low-pass filter with cutoff f_{c}. Its filtered variance is σ_{f}^{2}=[α/(2−α)]σ_{v}^{2} ≈ π f_{c}dtσ_{v}^{2}, with α=1−e^{−2πf_{c}dt}; this is the correct expression; writing only σ_{v}^{2}f_{c} misses dt and π. For a d-dimensional Gaussian scheduling norm the weight of the low branch is E[e^{−(ρ/e_{0v})^{2}}]=(1+2σ_{f}^{2}/e_{0v}^{2})^{−d/2}, and a frozen branch of gain K has position-noise variance proportional to K and velocity-noise variance proportional to 1/K. A mean-gain criterion (E[K_{p,eff}]=4000) predicts 0.0346 (2D) and 0.0259 (3D) m/s; an independent low/high mixture predicts 0.0101 and 0.0099 m/s. Both fail in opposite directions because they omit the correlation between K_{p,eff} and the noise. A one-parameter linear fit of the measured noise error, E_{sched}=E_{sched}(0)+cσ_{v} against E_{c4000}=E_{c4000}(0)+c_{fix}σ_{v}, gives intersections 0.0206 (2D) and 0.0207 (3D) m/s, with c=5.26 and 5.48 mm per m/s, about 0.62 times the all-low-branch value of 8.66 mm per m/s. The measured boundary is 0.016–0.020 m/s. The filter cutoff optimum moves from 1 to 2 to 3 Hz as σ_{v} rises in 2D; this is a dwell/lag trade-off that the variance criterion does not capture.

**Gravity floor.** At static equilibrium at goal q*, with F=0 and v=0, the commanded torque is the gravity torque qfrc\_bias(q*); exact hold requires τ_{max} ≥ max_{j}|qfrc\_bias_{j}(q*)|. For the UR10e this is 28.35 N·m at the default p20 goal and 18.14 N·m at the low-gravity p06 goal; the all-seed threshold 28.5 N·m is the p20 floor plus a 0.15 N·m transient margin. Because gravity feedforward is exact and the per-joint limits cannot be pooled, changing the goal posture, not the controller, is what lowers the floor. (p15 is 0.83 N·m above its 27.17 N·m floor because the limiting joint changes from elbow to shoulder along the approach; p10 passes at 21.0 N·m only by accepting a few millimetres of static droop.)

### E. The Headline Claims

We apply the protocol to the four claims. In the first case the field is compared with path tracking whose effective gain is 240 N/m lower; at the matched gain the difference vanishes. In the third case the field is at K_{p}=1600 and the path at K_{p}=200; at a common K_{p} the difference is 0.0002 mm, and at 5 mm noise the path is slightly better. In the second and fourth cases the comparison is made at T=6 s, where the integral transient dominates; extending the horizon reverses the ordering and retuning the integrator reduces the path error by a factor of six. The numbers themselves are reproducible; no simulation failed. What failed is the comparison, and the interpretation of a finite-horizon residual as a mechanism.


### F. What Survives

The field is not useless. It is a compact way to realize a state-dependent gain: high stiffness near the goal, low stiffness away from it, with a smooth transition and no explicit switching law. If the loop gain can be raised directly, the equivalence says to raise it; if raising it is undesirable because of saturation, delay or model uncertainty, a schedule is a design option. The next section constructs that option directly and quantifies when it is worth its price.

## V. A Constructive Corollary: Filtering the Scheduling State

### A. Why the Filter Belongs in the Gain Selector

Two observations motivate the construction. First, the raw (unfiltered) radius schedule behaves almost exactly like its high branch: it gives 0.253/0.156/0.261 mm at DC/noise/2 Hz, against 0.250/0.157/0.258 mm for a constant K_{p}=6400. With 0.5 mm position noise the measured radius is rarely small, so the low-gain branch is almost never selected. Second, filtering the feedback error is not equivalent. A 50 Hz error low-pass filter on constant K_{p}=2500 or 4000 gives 0.495/0.093/0.546 and 0.330/0.123/0.359 mm at DC/noise/2 Hz, both dominated by the filtered-radius schedule (0.324/0.088/0.340 mm); a 5 Hz error filter at K_{p}=6400 destabilizes. The filter has to estimate the disturbance magnitude in the gain-selector path, not smooth the control signal.

[[FIGURE]]
file: fig1_equivalence.png
caption: **Fig. 1.** Equivalent proportional gain of the velocity-reference field (K_{p}=1600, K_{v}=60): K_{p}+10K_{v} inside the 0.5 mm capture pocket, K_{p}+4K_{v} from the pocket to the 60 mm gate, and K_{p} when the field is off. This piecewise-constant law is the equivalence (2)–(3); the corresponding DC errors are in Table I.
[[/FIGURE]]

### B. A Pareto Point for the Radius Schedule

Table II compares both schedules with constant gains on the three conditions. The radius schedule attains a white-noise RMS of 0.0878 mm, below constant 4000 (0.1182) and 6400 (0.1566), while its 2 Hz and DC errors (0.3400 and 0.3239) remain close to constant 4000 (0.3525 and 0.3285). Projected onto the fixed-gain curve it therefore behaves like K_{p}≈2350 on white noise and K_{p}≈4100–4200 on 2 Hz/DC. The paired differences against constant 4000 are −0.0303 (noise, t=−9.4), −0.0125 (2 Hz, t=−5.9) and −0.0046 (DC, t=−4.4); the difference against constant 2500 on noise is −0.0029 and not significant (t=−1.3). The correct statement is that the schedule attains the noise precision of K_{p}≈2350 while retaining the 2 Hz/DC rejection of K_{p}≈4100–4200, not that it dominates every fixed gain.

[[TABLE]]
caption: **TABLE II.** Schedule versus fixed gains. True-position window RMS (2D) and pose-composite RMS (6D), mean over ten seeds, in mm. DC, noise and 2 Hz as in Section III.
| method | DC | noise | 2 Hz |
| 2D const 2500 | 0.4948 | 0.0908 | 0.5361 |
| 2D const 4000 | 0.3285 | 0.1182 | 0.3525 |
| 2D const 6400 | 0.2498 | 0.1566 | 0.2582 |
| 2D radius schedule | 0.3239 | 0.0878 | 0.3400 |
| 2D velocity schedule | 0.2499 | 0.0342 | 0.2678 |
| 6D const 2500 | 0.4853 | 0.0997 | 0.5039 |
| 6D const 4000 | 0.3216 | 0.1291 | 0.3588 |
| 6D const 6400 | 0.2512 | 0.1727 | 0.3116 |
| 6D radius schedule | 0.3101 | 0.0856 | 0.3484 |
| 6D velocity schedule | 0.2512 | 0.0362 | 0.3059 |
[[/TABLE]]

The 6D pose hold reproduces the ordering: the radius schedule gives 0.086/0.348/0.310 mm at noise/2 Hz/DC against 0.129/0.359/0.322 mm for constant 4000, and the same projection gives K_{p}≈2000 on noise and K_{p}≈4300 on 2 Hz/DC. The velocity schedule is stronger. In 2D it attains 0.0342 mm on white noise while its DC and 2 Hz errors (0.2499 and 0.2678) are within 0.010 mm of those of K_{p}=6400 (0.2498 and 0.2582). A denser fixed-gain sweep (K_{p}=25–6400) shows that it does not dominate every fixed gain on white noise: K_{p}=50 gives 0.0118 mm but 24.0/1.2 mm on DC/2 Hz (K_{p}=25 is not settled at 20 s), so the white-noise point is a joint point, not a per-condition win. In 6D it gives 0.0362/0.3059/0.2512 mm (noise/2 Hz/DC) against 0.1727/0.3116/0.2512 mm for constant 6400. The mechanism is visible in (5): a static velocity bias raises |v_{sensed}| and selects the high-gain branch, while white noise around zero leaves the gain low. The velocity schedule can therefore see a velocity bias that a position-only radius cannot, and it can be quiet when the bias is absent.

The DC advantage itself has a lower bias threshold: at b=0.01 m/s the velocity schedule is 0.203 mm against 0.196 mm for constant 4000 (p=0.18), whereas at 0.02 m/s it wins by 0.079 mm; the crossover from the two noise floors is b≈9 mm/s for the K_{p}=4000 comparator. The DC claim is therefore a b≥0.02 m/s claim, not a claim for b→0.

### C. Mismatch Robustness and Its Price

The velocity schedule does not require matched K_{v} or damping. In 2D, over K_{v} factors 0.6–1.4 and damping factors 0.6–1.4, it beat constant 4000 in mean on all three metrics at every tested combination; in 6D the same held at the tested damping factors down to 0.6 and at K_{v} ±30%. Table III gives representative rows. At K_{v} −40% the 2D values are 0.227/0.041/0.232 mm against 0.235/0.142/0.248 mm for constant 4000 (DC/noise/2 Hz); at K_{v} +40% they are 0.301/0.030/0.332 against 0.439/0.103/0.466. The radius schedule is less robust: at K_{v} −30% it loses its 2 Hz/DC advantage (0.304/0.292 against 0.272/0.255 for constant 4000) while retaining the noise advantage. The requirement of matched K_{v} therefore applies to the radius schedule, not to the velocity schedule.

[[TABLE]]
caption: **TABLE III.** Mismatch robustness. Ten-seed RMS (mm) of the velocity schedule and constant K_{p}=4000 under K_{v} and damping factors. 2D = position, 6D = pose-composite.
| condition | method | DC | noise | 2 Hz |
| 2D K_{v}×0.6 | v_{sensed} | 0.2265 | 0.0407 | 0.2316 |
| 2D K_{v}×0.6 | const 4000 | 0.2347 | 0.1423 | 0.2477 |
| 2D K_{v}×1.4 | v_{sensed} | 0.3014 | 0.0299 | 0.3319 |
| 2D K_{v}×1.4 | const 4000 | 0.4388 | 0.1031 | 0.4658 |
| 2D damp×0.6 | v_{sensed} | 0.2590 | 0.0354 | 0.2806 |
| 2D damp×0.6 | const 4000 | 0.3315 | 0.1260 | 0.3563 |
| 6D damp×0.6 | v_{sensed} | 0.2616 | 0.0405 | 0.3509 |
| 6D damp×0.6 | const 4000 | 0.3257 | 0.1393 | 0.3701 |
[[/TABLE]]

The price is the high branch's margins. In 6D, at a delay of 12 ms the radius schedule and constant 6400 both diverge (67.5 mm) while constant 4000 remains at 0.40 mm; in 2D the schedule and constant 6400 share the same all-seed delay boundary (13 steps). Torque saturation is inherited similarly: at 24 N·m the schedule degrades like constant 6400 while constant 4000 remains stable. The radius schedule also loses its white-noise point under colored measurement noise at a correlation time of 2 ms; the velocity schedule's white-noise advantage over constant 4000 likewise vanishes under colored velocity noise with a 20 ms correlation time at encoder-grade σ (Section VI-C), although its DC/2 Hz rejection survives. These prices are collected in Section VII.

### D. Held-Out Re-Tuning

The constants in (4)–(5) were selected in pilot exploration, and the held-out replication in Section III-A reused them. To test overfitting we selected them on seeds 10–19 and evaluated the selected configurations on seeds 0–9. The grid was K_{out} ∈ {4000, 5000, 6400}, K_{in} ∈ {200, 400, 800}, e_{0} ∈ {0.2, 0.3, 0.5} mm (radius), e_{0v} ∈ {5, 8} mm/s (velocity), and f_{c} ∈ {2, 5} Hz: 36 velocity and 54 radius configurations, ten held-out seeds per condition. A configuration was admissible if its three held-out means were no worse than constant 4000 and its noise mean was strictly lower; among admissible configurations we chose the one with the lowest sum of the three means normalized by the constant-4000 means (a balanced Pareto choice). Fifteen velocity and six radius configurations were admissible.

The balanced velocity selection differs from the original constants only in K_{in}: K_{out}=6400, K_{in}=200, e_{0v}=5 mm/s, f_{c}=5 Hz. On the held-out seeds it gives DC/noise/2 Hz 0.239/0.023/0.270 mm against 0.317/0.115/0.357 mm for constant 4000; the original constants give 0.239/0.034/0.269 mm. On the original seeds the selected configuration gives 0.250/0.024/0.269 mm against 0.329/0.118/0.353 mm (paired differences −0.079/−0.095/−0.084 mm, all p<10^{−10}) and 0.250/0.034/0.268 mm for the original constants. The noise-only extreme (K_{in}=200, e_{0v}=8 mm/s) lowers held-out noise by 0.0002 mm but raises 2 Hz by 0.015 mm; the Pareto conclusion is unchanged either way. The radius selection returns exactly the original constants (K_{out}=6400, K_{in}=400, e_{0}=0.3 mm, f_{c}=5 Hz): held-out 0.312/0.082/0.342 mm against 0.317/0.115/0.357 mm, and original-seed 0.324/0.088/0.340 mm against 0.329/0.118/0.353 mm (Table II). The Pareto point therefore holds out-of-sample, and the selected constants are the original ones or one grid step away; it is not a knife-edge tuning artifact.

On the held-out seeds the selected velocity configuration wins all ten paired comparisons in each of DC, noise and 2 Hz (bootstrap 95% CI of the mean gaps 0.077–0.081, 0.088–0.094 and 0.083–0.092 mm); the selected radius configuration also wins 10/10 in each condition.

## VI. Signal-Quality Precondition

### A. Two Ways to Lose the Velocity Signal

The velocity schedule assumes that v_{sensed} is a filtered joint-velocity signal that is not obtained by differentiating noisy position and that contains the velocity-bias channel. Both assumptions matter.

Position differencing. Replacing v_{sensed} with v_{meas}=LPF(Δp/Δt), with all else fixed, raises the 2D white-noise RMS at 0.5 mm position noise from 0.0342 to 0.1526 mm and the 6D pose RMS from 0.0362 to 0.172 mm. At 0.1 mm position noise the 2D values are 0.0067 versus 0.0225 mm; at 0.01–0.02 mm they are equal. The failure is not a filter-bandwidth issue: sweeping the cutoff from 2 to 20 Hz moves the 2D white-noise value only from 0.0337 to 0.0355 for v_{sensed} and from 0.1447 to 0.1561 for v_{meas}, with no crossing. There is also a DC defect. With no position noise but a static 0.02 m/s velocity bias, v_{meas} gives 3.000 mm in 2D against 0.1875 mm for v_{sensed}, because differentiating position cannot see a constant velocity-sensor offset; the schedule stays in the low-gain branch. The two defects are separate: noise amplification and DC blindness.

Observers. An α–β or steady-state Kalman filter on the position signal trades DC visibility against noise. In 6D at 0.5 mm noise, α=0.2 gives 0.252/0.172 mm at DC/noise and α=0.01 gives 2.581/0.036 mm; a Kalman filter with cutoff 2 or 0.2 Hz behaves similarly (0.263/0.171 versus 2.589/0.036 mm). No setting recovers both the DC and noise values of the velocity schedule (0.251/0.036 mm). A hybrid radius–velocity schedule does not help either: with the velocity weight swept over two orders of magnitude, the best white-noise value at zero velocity noise was 0.082 mm, still far from 0.034 mm, because the radius component reintroduces position noise; and no weight extends the boundary to σ=0.02 m/s. A model-based velocity, obtained from a nominal admittance driven by the commanded force, is immune to velocity noise but blind to the velocity bias (2D DC 0.55–0.95 mm).

### B. A Quantitative Noise Boundary

Table IV scans white noise added directly to the sensed velocity, where it affects both the feedback and the schedule, with position noise fixed at 0.5 mm. The noise advantage of the velocity schedule degrades monotonically. In 2D the last significant difference is at σ=0.016 m/s (p=4.7×10^{−3}) and the first non-significant one at 0.018 (p=0.087); in 6D the last significant one is at 0.018 (p=0.011) and the first non-significant at 0.020 (p=0.195). The mean reverses at 0.022 in both. The boundary is therefore σ≈0.016–0.020 m/s, with one scan step of difference between the dimensions (not statistically resolved; the 2D–6D interaction gives p=0.66–0.91). The boundary is set by variance and bandwidth, not Gaussianity: uniform and Laplace noise of the same variance move the last significant point from 0.016 to 0.015 m/s and the first non-significant point from 0.018 to 0.016 m/s, a one-step shift. The DC and 2 Hz advantages persist over the whole range: at σ=0.022, 2D DC is 0.250 against 0.328 mm and 2D 2 Hz is 0.270 against 0.355 mm for constant 4000. The boundary applies to the white-noise term only, not to velocity-bias rejection.

[[TABLE]]
caption: **TABLE IV.** White-noise boundary. RMS (mm) with white noise σ (m/s) added to the sensed velocity, position noise fixed at 0.5 mm, ten seeds. 2D = position, 6D = pose-composite.
| σ (m/s) | 2D const 4000 | 2D vel schedule | 6D const 4000 | 6D vel schedule |
| 0.010 | 0.1282 | 0.0903 | 0.1342 | 0.0929 |
| 0.016 | 0.1357 | 0.1230 | 0.1419 | 0.1272 |
| 0.018 | 0.1387 | 0.1318 | 0.1452 | 0.1369 |
| 0.020 | 0.1421 | 0.1395 | 0.1488 | 0.1458 |
| 0.022 | 0.1457 | 0.1468 | 0.1527 | 0.1539 |
[[/TABLE]]

This boundary is intrinsic to a single scalar schedule on a signal that must represent both a bias and a noise level. The high-gain branch rejects the bias but amplifies white noise; the low-gain branch does the reverse. At high σ the best single metric becomes metric-dependent: in 2D white noise the best tested fixed gain is constant 4000 for σ≥0.022, while in 6D the radius schedule is the best tested white-noise choice from σ≥0.012 but loses DC/2 Hz. A signal-quality-aware fallback can choose between branches, but no threshold preserves all three metrics at high σ; the Pareto point gives way to a choice of which metric to sacrifice.

Two tuning knobs move the operating point but do not extend the boundary. Lowering the scheduling cutoff from 5 to 3 Hz keeps a mean advantage at σ=0.02 but not significance (p=0.147) and costs 2 Hz performance (0.283 against 0.268 mm); raising e_{0v} from 5 to 8 mm/s makes the σ=0.02 comparison significant again (p=0.047) at a 2 Hz cost of 0.017 mm, but not the σ=0.022 point.

### C. Colored and Quantized Velocity Noise

The white-noise boundary is a boundary on the noise spectrum, not only on its variance. We add stationary AR(1) velocity noise with marginal σ and correlation time τ, and quantize each sensed velocity component to a step q after the noise is added. Table V fixes σ=0.005 m/s (encoder-grade) and varies τ and q.

At τ=0 the schedule beats constant 4000 on the noise term by 2.0x in 2D (0.061 against 0.124 mm) and 2.1x in 6D (0.061 against 0.130 mm), and beats the radius schedule (0.103 and 0.086 mm). Quantization to q=0.01 m/s leaves the advantage essentially intact (0.067 and 0.066 mm). At σ=0, where quantization alone is tested, q=0.01 m/s gives 0.065 against 0.132 mm in 2D and 0.056 against 0.139 mm in 6D, so quantization is benign for the velocity schedule (it is not benign for the radius schedule: 0.176 and 0.133 mm against 0.132 and 0.139 mm for constant 4000). Color is decisive. At τ=2 ms the advantage remains (0.096 against 0.121 mm in 2D; 0.095 against 0.138 mm in 6D). At τ=20 ms it is gone relative to constant 4000, the best tested fixed gain: 0.180 against 0.152 mm in 2D (paired +0.028, p=0.002) and 0.173 against 0.166 mm in 6D (+0.008, p=0.023). The schedule still beats the radius schedule (0.190 and 0.175 mm) and its DC/2 Hz values (0.253/0.266 in 2D; 0.275/0.317 in 6D) remain at or below constant 4000 and the radius schedule. At τ=200 ms the noise terms are 0.180 against 0.168 mm (2D) and 0.203 against 0.194 mm (6D): slow color is read as a bias, so the schedule is in its high branch.

[[TABLE]]
caption: **TABLE V.** AR(1) velocity noise with correlation time τ and quantization q at σ=0.005 m/s (noise condition, ten seeds, 2D = true-position window RMS, 6D = pose-composite RMS, in mm). The 6D radius schedule is 0.086/0.108/0.175/0.211 mm at τ=0/2/20/200 ms.
| setting | 2D c4000 | 2D radius | 2D vel | 6D c4000 | 6D vel |
| white (q=0) | 0.1243 | 0.1026 | 0.0614 | 0.1303 | 0.0610 |
| τ=2 ms | 0.1209 | 0.1064 | 0.0957 | 0.1378 | 0.0953 |
| τ=20 ms | 0.1524 | 0.1904 | 0.1804 | 0.1655 | 0.1732 |
| τ=200 ms | 0.1682 | 0.2087 | 0.1795 | 0.1938 | 0.2034 |
| white, q=0.01 | 0.1249 | 0.1073 | 0.0671 | 0.1307 | 0.0662 |
| τ=200 ms, q=0.01 | 0.1713 | 0.2106 | 0.1963 | 0.1938 | 0.2070 |
[[/TABLE]]

The boundary also moves with σ. At σ=0.010 the white-noise advantage (0.090 against 0.128 mm in 2D) is already absent at τ=2 ms (0.143 against 0.138 mm); at σ=0.016 the white comparison is marginal (0.123 against 0.136 mm, p=0.005) and τ=2 ms reverses it (0.183 against 0.167 mm). Very slow color is a separate regime: at τ=200 ms the schedule beats constant 4000 on the noise term (0.304 against 0.413 mm at σ=0.016) because it selects the high branch, but the absolute error is 2.5x the white value; this is the high branch, not a Pareto point. The practical statement is therefore narrower than "white noise": at encoder-grade levels, velocity noise with a correlation time of a few milliseconds is harmless, while 20 ms or more removes the white-noise precision advantage; quantization to 10 mm/s is benign. The claim still requires a clean driver or encoder velocity, and it is not a colored-noise robustness claim. A fine scan at σ=0.005 m/s puts the mean-crossing boundary at 6.1 ms in 2D and 13.1 ms in 6D; in 6D the position, pose and rotation metrics all cross at 12–15 ms, so the difference is not a pose-metric artifact; its loop origin is not task-space inertia: a 2D scheduling norm and a disabled rotational loop each move the crossing earlier, and the 2D crossing moves from 11.5 ms at K_{v}=30 to below 2 ms at K_{v}=90, so damping is a strong control (a clean same-plant loop-addition test is still missing).

### D. Practical Implication

At encoder-grade noise the schedule is inside the boundary by a wide margin. For σ=0.001–0.005 m/s, the 2D white-noise RMS is 0.042–0.061 mm against 0.123–0.124 mm for constant 4000, and the 6D pose RMS is 0.040–0.061 mm against 0.129–0.130 mm; the DC and 2 Hz values are unchanged. This is four to eighteen times below the boundary. Two conditions still bound the claim: the velocity noise must be white or only weakly colored (Section VI-C), and the signal must come from the driver or encoder velocity, not from differencing position. If only position differencing is available, constant K_{p}=4000 is the safer choice than v_{meas}.

## VII. Limitations

The evidence is simulation-only. It comes from one robot model in MuJoCo, with no hardware validation, no measured encoder spectrum and no real contact. The encoder-grade noise range of Section VI-D is an assumption, not a measurement, and the nominal velocity noise we assume is white.

The claims are free-space claims. We study a planar hold and a 6D pose hold; contact, constrained motion, safety filters and learned fields are outside the scope. The contact regime is precisely where geometry may be non-substitutable, and the 0.45x ratio should not be carried into it. The 6D schedule table uses a low-gravity goal posture; the default posture gives the same ordering but different absolute torque margins, and the 6D equivalence check uses the default posture.

There is no delay-margin gain and no saturation-margin gain. The schedule shares the high branch's frontier: in 6D it and constant 6400 both diverge at 12 ms, and at 24 N·m it degrades like constant 6400. Torque-budget caps recover the nominal point in 2D, but they do not lower the 6D gravity limit. A formal stability proof for the time-varying schedule is also missing. There is no closed-form criterion for the filter cutoff, the two thresholds, or the noise boundary; these were selected empirically. Frozen-branch delay margins and joint-spectral-radius lower bounds explain the observed frontiers, but they do not certify the switched system.

The noise results are mostly white-noise results. Colored position-measurement noise destroys the radius schedule's Pareto point at a correlation time of 2 ms, and at encoder-grade σ=0.005 m/s colored velocity noise with τ=20 ms removes the velocity schedule's white-noise advantage over constant 4000 in both dimensions; the schedule still beats the radius schedule and keeps its DC/2 Hz rejection, and quantization to 0.01 m/s is benign. Very slow color (τ=200 ms) is rejected by the high branch only at 0.23–0.35 mm absolute error. The 5 Hz cutoff and the white-noise bandwidth are part of the claim, not incidental settings. The constants were re-tuned on held-out seeds 10–19 (Section V-D): the radius selection returns the original constants and the velocity selection differs only in K_{in}, and both selected configurations still dominate constant 4000 on the original seeds. Three conditions, one plant model, and horizons of 10/20/40 s with windows of 1/2/4 s are reported (the horizon/window variants for the headline 2D cells): the 2D gaps are unchanged across these cells (all p<10^{−8}). The held-out replication covers seeds 10–19 for the headline cells. Filtering the vector before taking its norm leaves a 2 Hz gap of about 10 µm in 2D to the per-condition best fixed gain; taking the norm before filtering closes that gap but fails under white velocity noise, so a third gating feature is still missing.

The velocity schedule's 2 Hz advantage is a low-frequency effect. In 6D, at 10 Hz it is worse than the radius schedule (0.320 versus 0.244 mm) and slightly worse than constant 4000 (0.291 mm). It is not a broadband claim. The schedule is a state-selected low/high mixture; it does not beat the per-condition best fixed gain—its contribution is the joint point across conditions, not per-condition optimality. Finally, no comparison with MPC, adaptive or learned controllers is made; the equivalence is a statement about the velocity-reference field family, not about every object that has been called a field.

## VIII. Conclusion

A capture field in the velocity-reference family is not a separate precision mechanism. At DC it is a PD law whose proportional gain is K_{p}+4K_{v} outside a 0.5 mm pocket and K_{p}+10K_{v} inside; the 0.45x "equivalent compliance" is K_{p}/(K_{p}+4K_{v}) at K_{p}=200. With effective gain, horizon and tuning matched, a path tracker matches the field, and the reported 2.2x, 15x and 100x advantages and the 0.9 mm floor disappear as mechanism claims. What remains is a state-dependent gain. Built directly and filtered in the gain-selector path, that gain attains a white-noise/2 Hz/DC Pareto point that no fixed gain attains, and the sensed-velocity variant extends it while surviving substantial K_{v} and damping mismatch (up to ±40% in 2D).

The advantage is conditional. It requires the velocity to be sensed rather than differentiated, its noise to be white or only weakly colored and below about 0.016–0.020 m/s, and it does not improve delay or torque margins. The practical guidance is short: if the loop gain can be raised, raise it; if it cannot, a schedule is a way to buy state-dependent stiffness, and integral action owns the DC error floor. A capture field should be reported with its effective gain, horizon and tuning, because otherwise a gain in disguise can look like a mechanism. The simulation scripts, raw CSVs and analysis code that generated every number reported here are available from the author.

## References

[1] O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots," Int. J. Robot. Res., vol. 5, no. 1, pp. 90–98, 1986.

[2] E. Rimon and D. E. Koditschek, "Exact robot navigation using artificial potential functions," IEEE Trans. Robot. Autom., vol. 8, no. 5, pp. 501–518, 1992.

[3] N. Hogan, "Impedance control: An approach to manipulation: Part I—Theory," J. Dyn. Syst., Meas., Control, vol. 107, no. 1, pp. 1–7, 1985.

[4] Y. Koren and J. Borenstein, "Potential field methods and their inherent limitations for mobile robot navigation," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 1991, pp. 1398–1404.

[5] M. Takegaki and S. Arimoto, "A new feedback method for dynamic control of manipulators," J. Dyn. Syst., Meas., Control, vol. 103, no. 2, pp. 119–125, 1981.

[6] B. F. Allen, M. Neff, and P. Faloutsos, "Analytic proportional-derivative control for precise and compliant motion," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2011, pp. 6039–6044.

[7] J. S. Shamma and M. Athans, "Analysis of gain scheduled control for nonlinear plants," IEEE Trans. Autom. Control, vol. 35, no. 8, pp. 898–907, 1990.

[8] D. J. Leith and W. E. Leithead, "Survey of gain-scheduling analysis and design," Int. J. Control, vol. 73, no. 11, pp. 1001–1025, 2000.

[9] R. Strässer, J. Berberich, and F. Allgöwer, "Control of bilinear systems using gain-scheduling: Stability and performance guarantees," in Proc. 62nd IEEE Conf. Decis. Control (CDC), 2023, pp. 4674–4681.

[10] M. Aguiar and J. P. Hespanha, "Trajectory-tracking and path-following of underactuated autonomous vehicles with parametric modeling uncertainty," IEEE Trans. Autom. Control, vol. 52, no. 8, pp. 1362–1379, 2007.

[11] A. J. Ijspeert, J. Nakanishi, H. Hoffmann, P. Pastor, and S. Schaal, "Dynamical movement primitives: Learning attractor models for motor behaviors," Neural Comput., vol. 25, no. 2, pp. 328–373, 2013.

[12] K. J. Åström and T. Hägglund, "The future of PID control," Control Eng. Pract., vol. 9, no. 11, pp. 1163–1175, 2001.

[13] L. Zaccarian and A. R. Teel, Modern Anti-windup Synthesis: Control Augmentation for Actuator Saturation. Princeton, NJ, USA: Princeton Univ. Press, 2011.

[14] N. D. Ratliff, J. Issac, D. Kappler, S. Birchfield, and D. Fox, "Riemannian motion policies," arXiv:1801.02854, 2018.

[15] C.-A. Cheng, M. Mukadam, J. Issac, S. Birchfield, D. Fox, B. Boots, and N. Ratliff, "RMPflow: A computational graph for automatic motion policy generation," arXiv:1811.07049, 2018.

[16] N. Potu Surya Prakash, J. Seo, K. Sreenath, J. Choi, and R. Horowitz, "Variable impedance control using deep geometric potential fields," IFAC-PapersOnLine, vol. 58, pp. 480–485, 2024.

[17] A. D. Ames, X. Xu, J. W. Grizzle, and P. Tabuada, "Control barrier function based quadratic programs for safety critical systems," IEEE Trans. Autom. Control, vol. 62, no. 8, pp. 3861–3876, 2017.

[18] M. Li, Z. Sun, and S. Weiland, "A comparative study of artificial potential fields and reciprocal control barrier function-based safety filters," in Proc. 64th IEEE Conf. Decis. Control (CDC), 2025, pp. 5986–5991.

<!--APPEND-->
