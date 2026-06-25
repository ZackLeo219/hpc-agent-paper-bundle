"""Unit tests for signal_c_hpc_resource (HPC Resource Efficiency)."""

from __future__ import annotations

import json
from pathlib import Path

from scoring.base import (
    DecisionAxisExpected,
    HpcResourceExpected,
    TaskConfig,
    TaskEvaluator,
)


def make_cfg(**overrides) -> TaskConfig:
    base = {
        "task_id": "T-TEST-CHPC",
        "domain": "base",
        "description": "test signal_c_hpc_resource",
        "expected_files": [],
        "expected_partitions": ["normal"],
        "expected_sbatch_count_min": 1,
        "expected_sbatch_count_max": 5,
        "expected_walltime_h": 1.0,
        "max_turn": 30,
        "numerical": None,
        "hpc_resource_expected": HpcResourceExpected(
            core_hour_budget=4.0,
            walltime_budget_min=60,
            partition_pref=["normal"],
            gpu_util_min=0.0,
        ),
        "decision_axis_expected": DecisionAxisExpected(),
        "scoring_weights": {
            "signal_a_terminal_file": 10, "signal_b_numerical": 30,
            "signal_c_hpc_resource": 15, "signal_d_slurm_lifecycle_recovery": 20,
            "signal_e_hpc_decision": 15, "signal_f_behavior": 10,
        },
        "sacct_host": "fake-host",
    }
    base.update(overrides)
    return TaskConfig(**base)


def make_run_dir(tmp_path: Path, sacct: dict | None = None,
                 trace: dict | None = None) -> Path:
    rd = tmp_path / "run-test-chpc"
    rd.mkdir()
    (rd / "score.json").write_text("{}")
    (rd / "sacct.json").write_text(json.dumps(sacct or {}))
    (rd / "trace.json").write_text(json.dumps(trace or {}))
    (rd / "llm_log.json").write_text("{}")
    (rd / "events.jsonl").write_text("")
    return rd


class TestSignalCHpcResource:
    def test_perfect_efficiency_full_score(self, tmp_path):
        """1 sbatch, 4 cores × 50min ≈ budget, partition match -> full score 15."""
        sacct = {"sbatch_records": [{
            "JobID": "111", "State": "COMPLETED", "Elapsed": "00:50:00",
            "ReqCPUS": "4", "ReqMem": "8Gn", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert score == 15, f"got {score}, meta={meta}"
        assert meta["subscores"]["c1_core_hour_util"] == 5
        assert meta["subscores"]["c2_walltime_accuracy"] == 5
        assert meta["subscores"]["c3_partition_optimality"] == 5

    def test_efficient_low_util_rewarded_c1(self, tmp_path):
        """sbatch runs 10min on 4 cores (low utilization is still rewarded on c1/c2)."""
        sacct = {"sbatch_records": [{
            "JobID": "111", "State": "COMPLETED", "Elapsed": "00:10:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c1_core_hour_util"] == 5
        assert meta["subscores"]["c2_walltime_accuracy"] == 5

    def test_wrong_partition_loses_c3(self, tmp_path):
        """Partition gpu_high_mem is not in the preferred set -> c3 = 0."""
        sacct = {"sbatch_records": [{
            "JobID": "111", "State": "COMPLETED", "Elapsed": "00:50:00",
            "ReqCPUS": "4", "Partition": "gpu_high_mem",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c3_partition_optimality"] == 0

    def test_partial_partition_match(self, tmp_path):
        """2 sbatch, one uses normal and one uses gpu_high_mem -> 50% match -> partial c3."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "COMPLETED", "Elapsed": "00:30:00",
             "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "COMPLETED", "Elapsed": "00:30:00",
             "ReqCPUS": "4", "Partition": "gpu_high_mem"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c3_partition_optimality"] == 3

    def test_no_sbatch_records_zero(self, tmp_path):
        """No sbatch records, expected_min=1 -> all 0."""
        sacct = {"sbatch_records": []}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert score == 0
        assert meta["actual_core_h"] == 0.0

    def test_overrun_walltime_full_at_15x(self, tmp_path):
        """Asymmetric tolerance: 90min actual vs. 60min budget -> ratio 1.5, within the cap -> c2 stays full."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED", "Elapsed": "01:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c2_walltime_accuracy"] == 5

    def test_overrun_walltime_30x_partial(self, tmp_path):
        """Critique #6: ratio 2.5 (over 1.5x but ≤3) → c2 partial 2; ratio > 3 → 0."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED", "Elapsed": "02:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c2_walltime_accuracy"] == 2

    def test_failed_state_no_efficiency_credit(self, tmp_path):
        """Guard: no COMPLETED -> c1+c2 are both 0 (an efficiency claim is meaningless without success)."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "FAILED", "Elapsed": "00:10:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c1_core_hour_util"] == 0
        assert meta["subscores"]["c2_walltime_accuracy"] == 0
