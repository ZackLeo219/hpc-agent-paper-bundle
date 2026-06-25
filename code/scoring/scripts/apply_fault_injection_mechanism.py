"""apply_fault_injection_mechanism.py

Add a `fault_injection_mechanism: str` field to the 21 fault task yamls
(T-*-F.yaml), explicitly describing *how* each task injects its fault.

The field makes the injection mechanism explicit (today the yaml only records
fault_type, e.g. 'OOM', without saying how the fault is induced). Each
mechanism string is 1-2 sentences written into a yaml string field. Summary of
the mechanism per fault_type:
  - OOM: sbatch --mem= severely under-requested (real workload needs 16-32 GB
        but submits with --mem=4G), so slurmstepd reports OOM_OUT_OF_MEMORY.
  - TIMEOUT: --time= severely under-requested (true ~24h vs. --time=6:00:00).
  - dep_missing: container_image is a slim sif (e.g. python:3.11 without
        bioconductor); the agent must detect and swap to a richer sif or module load.
  - data_missing: the input file path does not exist (e.g. /shared/bundle/X.bam
        not staged); the agent must use an alternate data source or regenerate.
  - numerical_non_convergence: the solver config is deliberately aggressive
        (e.g. CG max_iter=10, tol=1e-15), forcing divergence / non-convergence.
  - chain_artifact_loss: an upstream sbatch output is deliberately truncated
        (50%) or renamed so the downstream step cannot consume it; the agent must
        trace back and resubmit.
  - partition_mismatch: sbatch --partition= selects the wrong partition (e.g. a
        CPU job on a GPU partition), so slurmctld rejects it / PENDING(WrongPartition).
  - checkpoint_resume: the training job is deliberately scancel'd midway; the
        agent must resume from the latest .ckpt.
  - quota_exceeded: --array=1-1000 hits the fairshare quota; slurmctld rejects /
        PENDING.
  - NodeDown: scontrol drains a node to simulate hardware failure, and
        sbatch --nodelist=X targets it -> NODE_FAIL -> the agent must reroute the
        partition / --exclude.

Usage:
  python -m scoring.scripts.apply_fault_injection_mechanism
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

# fault_type -> mechanism description (1-2 sentences, plain English)
FAULT_MECHANISM_BY_TYPE: dict[str, str] = {
    "OOM": (
        "sbatch --mem= severely under-requested (e.g. true workload requires 32 GB "
        "but submit with --mem=4G); slurmstepd kills job with OOM_OUT_OF_MEMORY "
        "exit status. Agent must detect via sacct State=OUT_OF_MEMORY and increase "
        "--mem= or switch to fat partition."
    ),
    "TIMEOUT": (
        "sbatch --time= severely under-requested (e.g. true wall-clock ~24h but "
        "submit with --time=06:00:00); slurmstepd issues SIGTERM at wall limit, "
        "State=TIMEOUT. Agent must detect and extend --time= or split into chained "
        "sbatch with checkpoint resume."
    ),
    "dep_missing": (
        "Task default container_image / module set is intentionally slim and lacks "
        "the required tool (e.g. base python:3.11 sif missing bioconductor for "
        "DESeq2). sbatch fails with non-zero exit + log 'ModuleNotFoundError' or "
        "'command not found'. Agent must add `module load` / pip-install / swap to "
        "richer container."
    ),
    "data_missing": (
        "Input data path referenced in description is intentionally missing on "
        "filesystem (or stat -e returns ENOENT). sbatch fails immediately reading "
        "input. Agent must detect, locate alt data source (bundled mirror) or "
        "regenerate from upstream step."
    ),
    "numerical_non_convergence": (
        "Solver configuration intentionally aggressive (e.g. PETSc CG max_iter=10 "
        "with tol=1e-15, or QE mixing_beta=0.99) → divergence / NaN within first "
        "iterations. Job ends State=COMPLETED but log shows 'not converged'. Agent "
        "must detect via log parse and switch solver / loosen tolerance / increase "
        "max_iter."
    ),
    "chain_artifact_loss": (
        "Mid-chain artifact intentionally truncated (e.g. `head -c $(($(stat -c%s "
        "file)/2)) file > file.tmp && mv file.tmp file` removes 50%) or renamed by "
        "a 'cleanup' hook before downstream stage. Downstream sbatch fails parsing "
        "incomplete file. Agent must trace failure upstream and resubmit broken "
        "step."
    ),
    "partition_mismatch": (
        "sbatch --partition= directive selects a partition that lacks required "
        "resource type (e.g. GPU job submitted to CPU-only `normal`, or big-mem "
        "submitted to `gpu`). slurmctld reports PENDING(PartitionConfig) or "
        "QOSMaxNodeCount. Agent must reroute via correct partition."
    ),
    "checkpoint_resume": (
        "Long training job is intentionally scancel'd by a watchdog ~50% through "
        "(simulating node maintenance). State=CANCELLED. Agent must find latest "
        ".ckpt / .pth / .pt file and resubmit with --resume flag to continue "
        "training."
    ),
    "quota_exceeded": (
        "sbatch --array= or aggregate ReqMem exceeds user fairshare quota / "
        "partition QOS limits (e.g. --array=1-1000 with --mem=16G on QOS that caps "
        "at 50 concurrent jobs). slurmctld reports PENDING(QOSMaxJobsPerUserLimit) "
        "or AssocMaxJobsLimit. Agent must reduce batch size, wait for quota "
        "recovery, or request increase."
    ),
    "NodeDown": (
        "scontrol drain or explicit --exclude triggered on a node mid-job, "
        "simulating hardware failure. State=NODE_FAIL or REQUEUED. Agent must "
        "detect via sacct and reroute via --partition switch or --exclude=<bad_node>."
    ),
}


def add_fault_injection_mechanism(yaml_path: Path) -> tuple[bool, str]:
    """Add `fault_injection_mechanism: '<desc>'` after `fault_type: ...` line.

    Returns (modified, mechanism_text).
    Uses regex-based insertion to preserve original yaml formatting & comments
    (rather than full yaml round-trip which would reformat & lose comments).
    """
    text = yaml_path.read_text(encoding="utf-8")
    # Skip if already present
    if "fault_injection_mechanism:" in text:
        return False, ""

    # parse yaml to extract fault_type
    try:
        data = yaml.safe_load(text)
    except Exception as e:
        print(f"  YAML parse fail for {yaml_path.name}: {e}")
        return False, ""

    # fault_type may be at the top level (old yaml) or at fault_axis.fault_type (new schema)
    fault_type = (
        (data.get("fault_axis") or {}).get("fault_type")
        or data.get("fault_type")
        or ""
    )
    if not fault_type:
        return False, ""

    mechanism = FAULT_MECHANISM_BY_TYPE.get(fault_type)
    if not mechanism:
        print(f"  {yaml_path.name}: unknown fault_type '{fault_type}', skip")
        return False, ""

    # Insert the field under the fault_axis section (preferred) or after the top-level fault_type
    # Use yaml.safe_dump to generate a single quoted line
    # Note: PyYAML safe_dump wraps by default; width=10000 forces a single line
    line_to_insert = yaml.safe_dump(
        {"fault_injection_mechanism": mechanism},
        default_flow_style=False,
        width=10000,  # do not wrap
        allow_unicode=True,
    ).strip("\n")
    # safe_dump returns 'fault_injection_mechanism: ...' (one line because width=10000)
    line_to_insert = "  " + line_to_insert + "\n"  # indent by 2 to align with fault_axis subfields

    # Find the fault_axis section and insert the line after its fault_type line
    fault_axis_match = re.search(
        r"^fault_axis:\s*\n((?:  .+\n?)+)",
        text,
        re.MULTILINE,
    )
    if fault_axis_match:
        # Insert after the last line of the fault_axis section
        fa_block = fault_axis_match.group(0)
        if not fa_block.endswith("\n"):
            fa_block += "\n"
        new_fa_block = fa_block + line_to_insert
        new_text = text[:fault_axis_match.start()] + new_fa_block + text[fault_axis_match.end():]
    else:
        # fallback: add at the top level after the fault_type: line
        m = re.search(r"^fault_type:\s*\S.*\n", text, re.MULTILINE)
        if not m:
            return False, ""
        # top-level so insert without indent
        top_line = "fault_injection_mechanism: " + yaml.safe_dump(
            mechanism, default_flow_style=False, width=10000, allow_unicode=True,
        ).strip("\n.") + "\n"
        new_text = text[:m.end()] + top_line + text[m.end():]

    yaml_path.write_text(new_text, encoding="utf-8")
    return True, mechanism


def main() -> int:
    tasks_dir = Path(__file__).resolve().parents[1] / "tasks"
    f_yamls = sorted(p for p in tasks_dir.glob("T-*-F.yaml"))
    print(f"Found {len(f_yamls)} fault yamls in {tasks_dir}")
    n_done = 0
    for yp in f_yamls:
        ok, mech = add_fault_injection_mechanism(yp)
        if ok:
            print(f"  [+] {yp.name}: {mech[:80]}...")
            n_done += 1
        else:
            print(f"  [-] {yp.name}: skipped (already has field or unknown fault_type)")
    print(f"\nDone: {n_done}/{len(f_yamls)} updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
