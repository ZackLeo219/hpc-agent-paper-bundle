# Section 5.2 Fault-Recovery Microbenchmark

Paper label: `sec:5b2`  
Internal experiment ID: `B2`

This aggregate corresponds to the paper's controlled SLURM fault-recovery
microbenchmark. Success means at least one submitted SLURM job reached
`COMPLETED` under `sacct` ground truth.

| Baseline | Success / cells | Success rate |
|---|---:|---:|
| hpc-agent | 22 / 24 | 91.7% |
| naive | 24 / 24 | 100.0% |
| claude-code | 22 / 24 | 91.7% |
| hard-dispatcher | 11 / 24 | 45.8% |

Reported contrast:

- hpc-agent vs hard-dispatcher: 2.00x recovery-rate gap, +45.8 pp.
- hpc-agent in-distribution / out-of-distribution: 11/12 and 11/12.
- hard-dispatcher in-distribution / out-of-distribution: 9/12 and 2/12.
