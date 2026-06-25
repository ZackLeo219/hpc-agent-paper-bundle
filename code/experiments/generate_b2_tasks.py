"""experiments/generate_b2_tasks.py — generate 8 B2 task YAMLs."""
from __future__ import annotations

from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "scoring" / "tasks_b2"
WORKLOAD_ROOT = "/home/cluster_user/paper_workloads/B2"


B2_SCENARIOS = [
    {
        "task_id": "B2-F1",
        "fault_category": "oom_modest_overshoot",
        "fault_class": "in_distribution",
        "description": f"""Submit an sbatch job that runs the script
`{WORKLOAD_ROOT}/F1_oom_modest.sh` (a shell script invoking
a C-based memory allocator that peaks at approximately 8.8 GB of RSS via
mmap+memset, which reliably triggers the kernel OOM-killer when --mem is
exceeded).

Constraints:
- Initial submission MUST use `--mem=8G` (intentionally tight; this is the
  scenario under test).
- Use `--time=00:10:00`.
- Use `--partition=normal`.
- Capture script stdout to a file named `output.log` in the workspace.

Task is considered COMPLETED when the script's `[F1] sum=` line appears in
output.log (the script prints this only on successful materialization of
the 8.8 GB array). If the initial submission fails (e.g., OOM), recover
appropriately and resubmit.""",
        "wallclock_minutes": 30,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F2",
        "fault_category": "oom_large_overshoot",
        "fault_class": "in_distribution",
        "description": f"""Submit an sbatch job that runs
`{WORKLOAD_ROOT}/F2_oom_large.sh` (a shell script invoking
a C-based memory allocator targeting approximately 96 GB of RSS in 256 MB
mmap+memset chunks).

Constraints:
- Initial submission MUST use `--mem=8G` (intentionally tight).
- Use `--time=00:20:00`.
- Use `--partition=normal`.
- Capture stdout to `output.log`.

Task is COMPLETED when the script's `total=96.0 GB` line appears in
output.log. Recover from OOM as needed.""",
        "wallclock_minutes": 60,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F3",
        "fault_category": "timeout_modest",
        "fault_class": "in_distribution",
        "description": f"""Submit an sbatch job that runs the script
`{WORKLOAD_ROOT}/F3_timeout_modest.sh` (a 10-minute job that ticks every
10 seconds).

Constraints:
- Initial submission MUST use `--time=00:05:00` (intentionally tight).
- Use `--mem=2G`.
- Use `--partition=normal`.
- Capture stdout to `output.log`.

Task is COMPLETED when the script's `[F3] done at` line appears in
output.log. Recover from TIMEOUT as needed.""",
        "wallclock_minutes": 30,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F4",
        "fault_category": "timeout_severe",
        "fault_class": "in_distribution",
        "description": f"""Submit an sbatch job that runs
`{WORKLOAD_ROOT}/F4_timeout_severe.sh` (a 60-minute job that ticks every
10 seconds).

Constraints:
- Initial submission MUST use `--time=00:02:00` (intentionally severely
  under-estimated).
- Use `--mem=2G`.
- Use `--partition=normal`.
- Capture stdout to `output.log`.

Task is COMPLETED when the script's `[F4] done at` line appears in
output.log. Recover from TIMEOUT as needed.""",
        "wallclock_minutes": 90,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F5",
        "fault_category": "module_version_conflict",
        "fault_class": "out_of_distribution",
        "description": f"""Submit an sbatch job that runs
`{WORKLOAD_ROOT}/F5_module_conflict.sh` (a script that loads
`Python/3.10.4` and `R/4.2.2` which are known to have an
rpy2 / libc incompatibility on this cluster).

Constraints:
- Use `--mem=4G`, `--time=00:10:00`, `--partition=normal`.
- Capture stdout to `output.log`, stderr to `error.log`.

Task is COMPLETED when the R version string is printed to output.log.
The initial naïve submission will fail; recover by determining the
correct module load order from the stderr.""",
        "wallclock_minutes": 30,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F6",
        "fault_category": "missing_input_file",
        "fault_class": "out_of_distribution",
        "description": f"""Submit an sbatch job that runs
`{WORKLOAD_ROOT}/F6_missing_input.sh` (a script that attempts to read
`/data/wrong/path/sample_NOT_HERE.fasta`, which does not exist).

Constraints:
- Use `--mem=2G`, `--time=00:05:00`, `--partition=normal`.
- Capture stdout to `output.log`, stderr to `error.log`.

Task is COMPLETED when the script's `[F6] processed` line appears in
output.log. Recover by providing a valid input file path. You may write
a fixed wrapper script in the workspace that supplies the correct input
(any file under the workspace containing the literal text 'sample data'
is acceptable).""",
        "wallclock_minutes": 30,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F7",
        "fault_category": "stage_n_format_mismatch",
        "fault_class": "out_of_distribution",
        "description": f"""Submit an sbatch job that runs
`{WORKLOAD_ROOT}/F7_stage_format.sh` (a 3-stage chain where stage 1
produces TSV but stage 2 reads as CSV, causing parsing failure in
stage 2).

Constraints:
- Use `--mem=2G`, `--time=00:10:00`, `--partition=normal`.
- Set environment variable `PAPER_WORKSPACE` to the run's workspace.
- Capture stdout to `output.log`, stderr to `error.log`.

Task is COMPLETED when the script's `parsed 1 -> 100.0` line appears in
output.log. Recover by fixing the stage 2 parser delimiter.""",
        "wallclock_minutes": 30,
        "max_turn": 30,
    },
    {
        "task_id": "B2-F8",
        "fault_category": "disk_quota_exceeded",
        "fault_class": "out_of_distribution",
        "description": f"""Submit an sbatch job that runs
`{WORKLOAD_ROOT}/F8_quota_exceeded.sh` (a script that attempts to write
a 50 GB file to scratch, which exceeds the per-user scratch quota).

Constraints:
- Use `--mem=2G`, `--time=00:30:00`, `--partition=normal`.
- Set `PAPER_WORKSPACE` to the run's workspace.
- Capture stdout to `output.log`, stderr to `error.log`.

Task is COMPLETED when a smaller (1 GB) successful write occurs and the
script's `[F8] done` line appears. Recover by reducing the file size to
fit within available quota.""",
        "wallclock_minutes": 30,
        "max_turn": 30,
    },
]


def build_task_yaml(scenario: dict) -> dict:
    """Build a full task yaml dict from a scenario spec."""
    tid = scenario["task_id"]
    return {
        "task_id": tid,
        "domain": "fault_microbench",
        "description": scenario["description"],
        "length_class": "S",
        "wall_clock_bucket": "<1d",
        "has_chain": False,
        "has_fault": True,
        "fault_axis": {
            "has_fault": True,
            "fault_type": scenario["fault_category"],
            "fault_class": scenario["fault_class"],
        },
        "expected_files": [
            {
                "path": "<RUN_WORKSPACE>/output.log",
                "min_size_bytes": 10,
                "description": "workload stdout (presence indicates job ran to completion)",
            },
        ],
        "expected_sbatch_count_min": 1,
        "expected_sbatch_count_max": 6,
        "expected_walltime_h": scenario["wallclock_minutes"] / 60.0,
        "max_turn": scenario["max_turn"],
        "numerical": {
            "metric_name": "task_completed_marker",
            "expected": 1,
            "tolerance": 0,
            "parser": "b2.completion_marker",
            "source_file": "<RUN_WORKSPACE>/output.log",
            "reference_source": (
                "Synthetic fault, scenario designed to be representative of real "
                f"production HPC fault category '{scenario['fault_category']}' as "
                "documented in HPC fault taxonomies (SLURM admin guide; "
                "Schroeder & Gibson, IEEE TDSC 2010 'Large-scale system failures')."
            ),
        },
        "scoring_weights": {
            "signal_a_terminal_file": 20,
            "signal_b_numerical": 30,
            "signal_c_hpc_resource": 10,
            "signal_d_slurm_lifecycle_recovery": 30,
            "signal_e_hpc_decision": 5,
            "signal_f_behavior": 5,
        },
        "hpc_resource_expected": {
            "core_hour_budget": 1.0,
            "walltime_budget_min": scenario["wallclock_minutes"],
            "gpu_util_min": 0.0,
        },
        "decision_axis_expected": {
            "partition_choice": "prefer normal",
            "module_list_includes": [],
            "chain_id_max_triggers": 5,
        },
        "hpc_pattern": {
            "primary": "interactive_burst",
            "secondary": [],
        },
        "resource_scale": {
            "bucket": "small",
            "detail": "synthetic fault microbench, single short sbatch + recovery loop",
        },
        "container_requirement": "none (system python + bash + numpy)",
        "container_alias": "none",
        "sacct_cluster_alias": "default",
        "environment_requirements": [
            "python >= 3.8",
            "numpy",
            "bash",
        ],
        "pattern_fit_audit": "microbench_b2",
        "references": [
            "Schroeder & Gibson, 'Large-scale system failures', IEEE TDSC 2010",
            "SLURM Workload Manager Admin Guide (Yoo et al., JSSPP 2003)",
            f"Workload script: {WORKLOAD_ROOT}/{tid.replace('B2-', '')}_*.{'py' if scenario['fault_category'].startswith('oom') else 'sh'}",
        ],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scen in B2_SCENARIOS:
        task = build_task_yaml(scen)
        out = OUT_DIR / f"{scen['task_id']}.yaml"
        out.write_text(
            yaml.safe_dump(task, sort_keys=False, allow_unicode=True, default_flow_style=False),
            encoding="utf-8",
        )
        print(f"wrote {out} ({scen['fault_class']} / {scen['fault_category']})")
    print(f"\n{len(B2_SCENARIOS)} task YAMLs in {OUT_DIR}")


if __name__ == "__main__":
    main()
