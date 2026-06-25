# Post-hoc corrections to task definitions and scoring metrics

These `apply_*.py` scripts are the **executable record of the post-hoc corrections**
applied to the benchmark task definitions (`scoring/tasks/*.yaml`) and their scoring
metrics during preparation and audit of the Section 5 experiments. They are retained
in this deposit **deliberately, for transparency**: a reviewer can see exactly which
fields were changed and how, rather than only the corrected end-state.

Each script is a one-shot batch editor that was run once against the task-yaml corpus;
none was part of the live evaluation loop. They are included as documentation of the
correction history, not as a step in the reproduction pipeline.

| Script | What it corrected |
|--------|-------------------|
| `apply_chain_tolerance_fix.py` | Filled missing `chain_steps` (86 tasks) and tightened over-wide numerical tolerances (9 tasks). |
| `apply_config_decouple.py` | Decoupled task configs: removed site-specific real fields, keeping abstract aliases only. |
| `apply_fault_injection_mechanism.py` | Corrected the fault-injection mechanism specification in the affected task definitions. |
| `apply_numerical_reference_source.py` | Corrected the source-of-truth for the numerical reference values used in scoring. |
| `apply_partition_mapping.py` | Mapped the deployment site's real partition names to abstract partition roles in the `expected_partitions` field (release-time abstraction of cluster-specific names). |

These corrections are the same metric-defect fixes summarized in the Section 5.3
analysis materials; keeping the scripts here makes that correction history auditable
from the deposit alone.

Identifiers in these scripts were anonymized consistently with the rest of the deposit
(`SITE` / `the deployment cluster` for the institution; `cluster_user` for the operator
account and its home path).
