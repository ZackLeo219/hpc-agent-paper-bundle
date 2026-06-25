# Section 5.3 Driver-Kill Session-Decoupled Execution

Paper label: `sec:5b6`  
Internal experiment ID: `B6`

The paper treats this experiment as an architectural capability demonstration,
not a formal success-rate significance test. The measured property is whether a
server-resident background task can continue cluster work after the user-side
driver process is killed.

## Paper Headline

| Baseline / view | Count |
|---|---:|
| hpc-agent, distinct-run paper denominator | 7 / 20 |
| hpc-agent, scored-trial disclosure denominator | 7 / 24 |
| claude-code post-kill activity | 0 |

Claude Code is a process-bound CLI baseline: once `SIGKILL` kills the process,
no agent/driver remains to submit, poll, or react. The contrast is therefore
architectural rather than a sampled model-capability gap.

## hpc-agent Disclosure Breakdown

| Task | Length class | kill@s | n reps | post-kill completed |
|---|---|---:|---:|---:|
| T-CHEM-01 | S | 30 | 3 | 0 / 3 |
| T-CHEM-01 | S | 90 | 3 | 1 / 3 |
| T-CHEM-01 | S | 180 | 3 | 0 / 3 |
| T-CHEM-04 | M | 60 | 3 | 1 / 3 |
| T-CHEM-04 | M | 300 | 3 | 1 / 3 |
| T-CHEM-04 | M | 900 | 3 | 3 / 3 |
| T-PHYS-07 | L | 90 | 3 | 1 / 3 |
| T-PHYS-07 | L | 600 | 3 | 0 / 3 |
| T-PHYS-07 kill@1800 | L | 1800 | 3 | excluded pre-finish |
