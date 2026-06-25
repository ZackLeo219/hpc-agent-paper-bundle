# Safe Bundle Data Map

This directory contains aggregate-only data aligned to the current Cluster
Computing manuscript section order. Internal experiment IDs are retained only
as provenance labels.

| Paper section | Paper label | Internal ID | Data path |
|---|---|---|---|
| Section 5.1 case study | `sec:5a` | 5C source cell | Not included in the public safe bundle; raw trace excluded |
| Section 5.2 fault-recovery microbenchmark | `sec:5b2` | B2 | `sec5_2_fault_recovery/summary.md` |
| Section 5.3 driver-kill session-decoupled execution | `sec:5b6` | B6 | `sec5_3_driver_kill/driver_kill_report.md` |
| Section 5.4 watcher ablation | `sec:5b-ablation` | B2-ablation | `sec5_4_watcher_ablation/summary.md` |
| Section 5.5 autonomous-trigger deployment-firing analysis | `sec:5b7` | B7 | `sec5_5_autonomous_trigger_deployment_firing/` |
| Section 5.6 cross-baseline T-BIO ladder | `sec:5c` | 5C | `sec5_6_tbio_ladder/` |

The public safe bundle excludes raw traces, JSONL event streams, LLM logs,
stdout/stderr, SQL snapshots, raw cluster deliverables, and candidate-level
deployment rows. Absolute trial dates are masked; only window sizes and counts
are retained.
