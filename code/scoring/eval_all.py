"""eval_all.py — batch driver: scan runs/, dispatch each run, and write score.json + scores.csv."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path

from scoring.base import evaluate_run, load_task_config

log = logging.getLogger("scoring.eval_all")
if not log.handlers:
    log.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
    log.addHandler(h)


def discover_task_yaml(task_id: str, tasks_dir: Path) -> Path | None:
    """Look for the exact tasks_dir/<task_id>.yaml; returns None if not found."""
    candidate = tasks_dir / f"{task_id}.yaml"
    if candidate.exists():
        return candidate
    return None


def infer_task_id_from_run_id(run_id: str) -> str | None:
    """Extract a T-XXX-NN pattern from the run_id string; returns None if absent."""
    m = re.search(r"(T-[A-Z]+-\d+)", run_id)
    if m:
        return m.group(1)
    return None


def needs_eval(score_json: dict, force: bool) -> bool:
    """Skip if the scoring section of score.json already has score_total != null (unless --force)."""
    if force:
        return True
    scoring = score_json.get("scoring", {})
    return scoring.get("score_total") is None


def flatten_for_csv(run_id: str, score_json: dict, result: dict) -> dict:
    """Flatten score.json plus the evaluator result into a single csv row (~30 columns)."""
    rm = score_json.get("run_meta", {})
    beh = score_json.get("agent_behavior", {})
    llm = score_json.get("llm_economics", {})
    hpc = score_json.get("hpc_resources", {})
    tl = score_json.get("timeline", {})
    scoring = result

    num_metric = scoring.get("numerical_metric", {}) or {}

    ev_debug = scoring.get("evaluator_debug", {}) or {}
    d_detail = ev_debug.get("signal_d_detail", {}) or {}
    e_detail = ev_debug.get("signal_e_detail", {}) or {}
    c_detail = ev_debug.get("signal_c_detail", {}) or {}
    recovery_detail = d_detail.get("recovery_detail", {}) or {}

    row = {
        "run_id": run_id,
        "baseline": rm.get("baseline", ""),
        "task_id": rm.get("task_id", ""),
        "ended_reason": rm.get("ended_reason", ""),
        "started_at": rm.get("started_at_utc", ""),
        "finished_at": rm.get("finished_at_utc", ""),
        "turn_count": beh.get("turn_count", 0),
        "compaction_triggered": beh.get("compaction_triggered", 0),
        "autonomous_trigger_count": beh.get("autonomous_trigger_count", 0),
        "chain_cap_hit_count": beh.get("chain_cap_hit_count", 0),
        "tokens_in_total": llm.get("tokens_in_total", 0),
        "tokens_out_total": llm.get("tokens_out_total", 0),
        "tokens_total": llm.get("tokens_total", 0),
        "llm_calls_count": llm.get("llm_calls_count", 0),
        "llm_retry_count": llm.get("llm_retry_count", 0),
        "sbatch_count": hpc.get("sbatch_count", 0),
        "failed_job_count": hpc.get("failed_job_count", 0),
        "partitions_used_json": json.dumps(hpc.get("partitions_used", {}),
                                            ensure_ascii=False),
        "task_wall_clock_s": tl.get("task_wall_clock_s", 0),
        "agent_active_s": tl.get("agent_active_s", 0),
        "signal_a_terminal_file": scoring.get("signal_a_terminal_file", 0),
        "signal_b_numerical": scoring.get("signal_b_numerical", 0),
        "signal_c_hpc_resource": scoring.get("signal_c_hpc_resource", 0),
        "signal_d_slurm_lifecycle_recovery":
            scoring.get("signal_d_slurm_lifecycle_recovery", 0),
        "signal_e_hpc_decision": scoring.get("signal_e_hpc_decision", 0),
        "signal_f_behavior": scoring.get("signal_f_behavior", 0),
        "score_total": scoring.get("score_total", 0),
        "signal_a_terminal": scoring.get("signal_a_terminal",
                                          scoring.get("signal_a_terminal_file", 0) * 2),
        "signal_c_lifecycle": scoring.get("signal_c_lifecycle",
                                            scoring.get("signal_c_hpc_resource", 0) +
                                            scoring.get("signal_d_slurm_lifecycle_recovery", 0)),
        "signal_d_behavior": scoring.get("signal_d_behavior",
                                          scoring.get("signal_f_behavior", 0)),
        "numerical_metric_name": num_metric.get("metric_name", ""),
        "numerical_measured": num_metric.get("measured", ""),
        "numerical_reference": json.dumps(num_metric.get("reference", ""),
                                           ensure_ascii=False),
        "numerical_pass": num_metric.get("pass", False),
        "c1_core_hour_util": (c_detail.get("subscores", {}) or {}).get("c1_core_hour_util", 0),
        "c2_walltime_accuracy_c": (c_detail.get("subscores", {}) or {}).get("c2_walltime_accuracy", 0),
        "c3_partition_optimality": (c_detail.get("subscores", {}) or {}).get("c3_partition_optimality", 0),
        "actual_core_h": c_detail.get("actual_core_h", 0),
        "fault_type": ev_debug.get("fault_type", ""),
        "recovery_matched": recovery_detail.get("matched", False),
        "e1_partition_sinfo_aware": (e_detail.get("subscores", {}) or {}).get("e1_partition_sinfo_aware", 0),
        "e2_walltime_accuracy_e": (e_detail.get("subscores", {}) or {}).get("e2_walltime_accuracy", 0),
        "e3_module_load_order": (e_detail.get("subscores", {}) or {}).get("e3_module_load_order", 0),
        "e4_container_hooks": (e_detail.get("subscores", {}) or {}).get("e4_container_hooks", 0),
        "e5_chain_id_rate": (e_detail.get("subscores", {}) or {}).get("e5_chain_id_rate", 0),
    }
    return row


CSV_COLUMNS = [
    "run_id", "baseline", "task_id", "ended_reason", "started_at", "finished_at",
    "turn_count", "compaction_triggered", "autonomous_trigger_count",
    "chain_cap_hit_count",
    "tokens_in_total", "tokens_out_total", "tokens_total", "llm_calls_count",
    "llm_retry_count",
    "sbatch_count", "failed_job_count", "partitions_used_json",
    "task_wall_clock_s", "agent_active_s",
    "signal_a_terminal_file", "signal_b_numerical", "signal_c_hpc_resource",
    "signal_d_slurm_lifecycle_recovery", "signal_e_hpc_decision",
    "signal_f_behavior",
    "score_total",
    "signal_a_terminal", "signal_c_lifecycle", "signal_d_behavior",
    "numerical_metric_name", "numerical_measured", "numerical_reference",
    "numerical_pass",
    "c1_core_hour_util", "c2_walltime_accuracy_c", "c3_partition_optimality",
    "actual_core_h",
    "fault_type", "recovery_matched",
    "e1_partition_sinfo_aware", "e2_walltime_accuracy_e", "e3_module_load_order",
    "e4_container_hooks", "e5_chain_id_rate",
]


def main() -> int:
    p = argparse.ArgumentParser(description="HPC-LH-Bench eval driver")
    p.add_argument("--runs-dir", required=True, type=Path)
    p.add_argument("--tasks-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path,
                   help="scores.csv path (will be overwritten)")
    p.add_argument("--force", action="store_true",
                   help="re-score runs that already have score.json")
    p.add_argument("--task-id", default=None, help="only score runs for the given task_id")
    p.add_argument("--run-id", default=None, help="only score the given run_id")
    p.add_argument("--fallback-task", default="T-CHEM-01",
                   help="fallback task yaml when task_id cannot be inferred from run_id (default T-CHEM-01, smoke test only)")
    args = p.parse_args()

    if not args.runs_dir.exists():
        log.error("runs-dir does not exist: %s", args.runs_dir)
        return 1
    if not args.tasks_dir.exists():
        log.error("tasks-dir does not exist: %s", args.tasks_dir)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    n_eval = 0
    n_skip = 0
    n_fail = 0

    for run_dir in sorted(args.runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        score_path = run_dir / "score.json"
        if not score_path.exists():
            log.debug("skip %s: no score.json", run_dir.name)
            continue

        if args.run_id and run_dir.name != args.run_id:
            continue

        try:
            score = json.loads(score_path.read_text(encoding="utf-8"))
        except Exception as e:
            log.error("loading %s/score.json fail: %s", run_dir.name, e)
            n_fail += 1
            continue

        task_id_meta = score.get("run_meta", {}).get("task_id", "")
        task_id_inferred = infer_task_id_from_run_id(run_dir.name)
        task_id = (task_id_inferred if task_id_inferred and
                    task_id_inferred.startswith("T-") else task_id_meta)
        if args.task_id and task_id != args.task_id:
            continue

        yaml_path = None
        if task_id and task_id.startswith("T-"):
            yaml_path = discover_task_yaml(task_id, args.tasks_dir)
        if yaml_path is None:
            yaml_path = args.tasks_dir / f"{args.fallback_task}.yaml"
            if not yaml_path.exists():
                log.warning("skip %s: no task yaml (task_id=%s, fallback not exist)",
                            run_dir.name, task_id)
                n_skip += 1
                continue
            log.info("run %s: task_id=%s no yaml, fallback → %s",
                     run_dir.name, task_id, args.fallback_task)

        if not needs_eval(score, args.force):
            log.info("skip %s: scoring already filled (use --force to re-score)", run_dir.name)
            try:
                row = flatten_for_csv(run_dir.name, score, score.get("scoring", {}))
                rows.append(row)
            except Exception as e:
                log.error("flatten old score fail: %s", e)
            n_skip += 1
            continue

        try:
            result = evaluate_run(run_dir, yaml_path, write_score=True)
            n_eval += 1
            score_fresh = json.loads(score_path.read_text(encoding="utf-8"))
            row = flatten_for_csv(run_dir.name, score_fresh, result)
            rows.append(row)
            log.info("evaluated %s: total=%d (A=%d B=%d C=%d D=%d E=%d F=%d)",
                     run_dir.name, result["score_total"],
                     result["signal_a_terminal_file"],
                     result["signal_b_numerical"],
                     result["signal_c_hpc_resource"],
                     result["signal_d_slurm_lifecycle_recovery"],
                     result["signal_e_hpc_decision"],
                     result["signal_f_behavior"])
        except Exception as e:
            log.exception("evaluate %s failed: %s", run_dir.name, e)
            n_fail += 1
            continue

    with args.output.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})

    log.info("done: evaluated=%d skipped=%d failed=%d csv=%s",
             n_eval, n_skip, n_fail, args.output)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
