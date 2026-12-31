# field-controller-equivalence

Code and data for the paper:

**When Does a Field Controller Add Value? A Gain-Scheduled PD Equivalence and a Signal-Quality Precondition**
(Minglang Li, Southwest Jiaotong University) — submitted to CCDC 2027 (Paper ID 2078).

## What is here

- `paper/CCDC2027_draft.pdf` — the submitted 8-page paper.
- `code/` — 2D and 6D simulators and all experiment scripts (CPU-only, MuJoCo for 2D; 6D UR10e model not included).
- `data/field_sched_runs*.csv` — raw results behind every table/figure (10 seeds per cell, paired).
- `figures/` — diagnostic figures.
- `theory_notes.py` — derivations and numeric checks for Section IV-D (equivalence, LPF variance, gravity floor).
- `verify_field_eq.py` — checks the equivalence and the matched-gain comparison.

## Quick reproduction

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/code MUJOCO_GL=egl
python code/field_sched_experiment17.py   # Table I (10 seeds), colored noise, retuning
python theory_notes.py                    # Section IV-D numbers
```

## Main claims (for reviewers)

- A velocity-reference capture field is a gain-scheduled PD law: Kp + 4Kv outside a 0.5 mm pocket, Kp + 10Kv inside.
- With effective gain, horizon and integral tuning matched, constant-gain path tracking reproduces the field (Table I).
- Reported 2.2x, 15x, 100x advantages and the 0.9 mm floor are gain-mismatch and finite-horizon artifacts.
- Filtering the scheduling state gives a joint white-noise/2 Hz/DC Pareto point in ten paired seeds; the schedule is a state-selected low/high mixture and does **not** beat the per-condition best fixed gain.
- Signal-quality preconditions: sensed velocity (not differenced noisy position), white/weakly-colored velocity noise below ~0.016-0.020 m/s, DC bias above ~0.02 m/s.

## License

MIT (see LICENSE).
