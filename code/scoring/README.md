# HPC-LH-Bench Scoring Evaluator

## In one sentence

Score each run on 6 objective signals that sum to 100:
terminal files (A, 10) + numerical correctness (B, 30) + HPC resource efficiency (C, 15) +
SLURM lifecycle & recovery (D, 20) + HPC-aware decision quality (E, 15) + agent behavior (F, 10).
Signals A/C/D/E/F are generic; signal B is dispatched per domain
(bio / chem / materials / physics / ml / data / numerical / cross_domain), where each domain
evaluator subclass overrides `score_numerical()`.

## Quickstart

```bash
cd code

# Unit tests
python3 -m pytest scoring/tests/ -v

# Batch evaluation if you have generated run directories
python3 -m scoring.eval_all \
  --runs-dir <runs-dir>/ \
  --tasks-dir scoring/tasks/ \
  --output <output-scores.csv> \
  --force
```

## Layout

```
scoring/
├── base.py                  # TaskEvaluator base + generic signals + dispatcher
├── domains/                 # per-domain evaluators (each overrides score_numerical)
├── tasks/                   # task config yaml
├── eval_all.py              # batch driver
└── tests/                   # unit tests and smoke-style parser checks
```

## Adding a new task

1. Copy `tasks/T-CHEM-01.yaml` and change task_id / domain / expected_files / numerical.
2. If the numerical metric already has an existing parser (chem/bio/.../numerical), just point the `parser:` field at it.
3. If there is no existing parser, add a `parse_xxx()` function in `domains/<domain>.py` and add a branch to that domain evaluator's dispatch table.

## Adding a new domain

1. Write `domains/<new_domain>.py` modeled on `chem.py`: subclass `TaskEvaluator` and override `score_numerical()`.
2. Add a dispatch entry in `base.py:_get_evaluator_class()`.
3. Add unit tests (optional; the task yaml itself is mainly validated in `test_smoke_xxx.py`).

## Design trade-offs

- Remote file checks go through `subprocess ssh` (no paramiko dependency; uses the system `~/.ssh/config`).
- The numerical metric uses **linear decay** scoring (≤ tol = 100% / ≤ 2× tol = 80% / ≤ 5× tol = 50% / > 5× = 0%) rather than binary pass/fail, giving partial credit and a smoother figure curve.
- The yaml schema is declarative, so thresholds can be changed without touching code.
