# Section 5.4 Watcher Ablation

Paper label: `sec:5b-ablation`  
Internal experiment ID: `B2-ablation`

The watcher ablation compares the same B2 fault-recovery cells with and without
the server-resident watcher enabled.

| Arm | Success / cells | Success rate |
|---|---:|---:|
| hpc-agent, watcher on | 22 / 24 | 91.7% |
| hpc-agent-noW, watcher off | 20 / 24 | 83.3% |

Reported paired difference: +8.3 pp.

The manuscript treats this as a descriptive paired difference, not as a
demonstrated watcher effect on the controlled fault-recovery tasks. The
watcher's primary measured value is the driver-kill session-decoupling result
in Section 5.3.
