# REPRODUCE.md — hpc-agent artifact

This is the public artifact for the paper. It ships the **evaluation code**
(`code/`) and the **per-section aggregate results** (`data/`) behind Section 5 of
the manuscript. Raw per-run traces, event streams, LLM logs, and database
snapshots are **not** included, to protect trial-participant privacy and cluster
security.

## 1. Inspect the reported numbers

`data/` holds one aggregate summary per evaluated Section-5 experiment, named by
manuscript section (`data/README.md` gives the same map):

| Paper section | Experiment | File |
|---|---|---|
| 5.2 Fault-recovery microbenchmark | B2 | `data/sec5_2_fault_recovery/summary.md` |
| 5.3 Driver-kill session-decoupled execution | B6 | `data/sec5_3_driver_kill/driver_kill_report.md` |
| 5.4 Watcher ablation | B2-ablation | `data/sec5_4_watcher_ablation/summary.md` |
| 5.5 Autonomous-trigger deployment firing | B7 | `data/sec5_5_autonomous_trigger_deployment_firing/` |
| 5.6 Cross-baseline T-BIO ladder | 5C | `data/sec5_6_tbio_ladder/` |

Section 5.1 is a single-trace case study and is not part of this aggregate
bundle. The two headline results are the 2.00× fault-recovery gap over the
rule-table baseline (5.2) and the 9/9 biomedical-task parity between hpc-agent
and claude-code (5.6); the per-experiment files give the full breakdowns.

## 2. Run the included code

```bash
cd code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scoring.scripts.validate_yaml --tasks-dir scoring/tasks
pytest scoring/tests runners/tests  # offline unit tests
```

The per-task evaluator is `scoring/eval_all.py`; the benchmark task definitions
are under `scoring/tasks/` (and `scoring/tasks_b2/` for the B2 fault scenarios).

## 3. Re-run the agent experiments yourself

The baseline runners (`runners/`), the orchestration driver (`driver/`), the
phase launchers (`experiments/_launchers/`), and the verifier
(`experiments/analyze_paper_numbers.py`) are all included. The launcher for each
phase is `run_all_b2_L3.py` (5.2), `run_all_b2_ablation.py` (5.4),
`run_all_b6_v02.py` (5.3), and `run_all_5c_tbio.py` (5.6).

End-to-end runs additionally require:

- a SLURM cluster reachable over SSH (`sacct` + `sbatch`);
- an OpenAI-compatible API key, and an Anthropic key for the claude-code baseline;
- the hpc-agent platform service, released separately and not included in this
  public-safe package.

Copy `.env.example` → `.env` and `config.example.toml` → `config.local.toml` and
fill in your endpoints. `analyze_paper_numbers.py` re-derives the Section-5
numbers from raw per-run outputs, which are not part of this public bundle.


## 4. Reporting issues

If an aggregate value here disagrees with the manuscript, please open an issue
identifying the section (5.2–5.6) and the specific number.
