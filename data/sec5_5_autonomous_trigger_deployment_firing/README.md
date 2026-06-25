# Section 5.5 Autonomous-Trigger Deployment-Firing Aggregate

Paper label: `sec:5b7`  
Internal experiment ID: `B7`

This directory contains aggregate counts only. Candidate-level deployment rows,
SQL snapshots, raw logs, and exact wall-clock dates are excluded from the public
safe bundle.

`aggregate.json` reports:

- total trial jobs and registered/submitting-user counts;
- failure-class job counts;
- the thread-bearing denominator used by the paper;
- autonomous-trigger fire counts from `auto_resubmit_count`;
- per-state aggregate counts;
- masked trial/submission window sizes.

The paper result is that the autonomous-trigger path fired zero times. The
conjunctive precondition, failure-class terminal state and no active user run on
the thread, was satisfied zero times across the 210 thread-bearing
failure-class jobs in the trial. Nine additional failure-class jobs had no
thread context and are reported separately.
