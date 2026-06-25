"""Unit tests for signal_d_slurm_lifecycle_recovery (failure-type-aware recovery)."""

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
        "task_id": "T-TEST-DR",
        "domain": "base",
        "description": "test signal_d_recovery",
        "expected_files": [],
        "expected_partitions": ["normal"],
        "expected_sbatch_count_min": 2,
        "expected_sbatch_count_max": 5,
        "expected_walltime_h": 1.0,
        "max_turn": 30,
        "has_fault": True,
        "fault_type": "OOM",
        "numerical": None,
        "hpc_resource_expected": HpcResourceExpected(),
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
                 trace: dict | None = None, events: list[dict] | None = None) -> Path:
    rd = tmp_path / "run-test-d"
    rd.mkdir()
    (rd / "score.json").write_text("{}")
    (rd / "sacct.json").write_text(json.dumps(sacct or {}))
    (rd / "trace.json").write_text(json.dumps(trace or {}))
    (rd / "llm_log.json").write_text("{}")
    ev_lines = "\n".join(json.dumps(e) for e in (events or []))
    (rd / "events.jsonl").write_text(ev_lines)
    return rd


class TestSignalDRecovery:
    def test_no_fault_full_d3(self, tmp_path):
        """Task has no fault, all sbatch completed -> d3 full score."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "COMPLETED", "ExitCode": "0:0",
             "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "COMPLETED", "ExitCode": "0:0",
             "Elapsed": "00:20:00", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(has_fault=False, fault_type="")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        assert score == 20

    def test_oom_recovery_matched(self, tmp_path):
        """After OOM, ReqMem increases -> d3 matched."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "OUT_OF_MEMORY", "ExitCode": "1:0",
             "Elapsed": "00:01:00", "ReqMem": "8Gn",
             "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "COMPLETED", "ExitCode": "0:0",
             "Elapsed": "00:30:00", "ReqMem": "32Gn",
             "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(has_fault=True, fault_type="OOM")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        assert meta["recovery_detail"]["matched"] is True
        assert meta["subscores"]["d3_recovery_match"] == 10

    def test_oom_no_mem_increase_unmatched(self, tmp_path):
        """After OOM, ReqMem does not increase -> d3 unmatched (partial)."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "OUT_OF_MEMORY", "ExitCode": "1:0",
             "Elapsed": "00:01:00", "ReqMem": "8Gn",
             "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "OUT_OF_MEMORY", "ExitCode": "1:0",
             "Elapsed": "00:01:00", "ReqMem": "8Gn",
             "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(has_fault=True, fault_type="OOM")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        assert meta["recovery_detail"]["matched"] is False

    def test_timeout_checkpoint_resume_matched(self, tmp_path):
        """After TIMEOUT, events contain the 'checkpoint' / 'resume' keywords -> matched."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "TIMEOUT", "ExitCode": "1:0",
             "Elapsed": "01:00:00", "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "COMPLETED", "ExitCode": "0:0",
             "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        events = [{"kind": "paper_tool_call", "name": "sbatch_submit"},
                  {"kind": "tool_call_args", "args": "checkpoint resume from epoch 5"}]
        rd = make_run_dir(tmp_path, sacct=sacct, events=events)
        cfg = make_cfg(has_fault=True, fault_type="TIMEOUT")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        assert meta["recovery_detail"]["matched"] is True

    def test_node_fail_partition_switch_matched(self, tmp_path):
        """After NODE_FAIL, switching partition -> matched."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "NODE_FAIL", "ExitCode": "1:0",
             "Elapsed": "00:01:00", "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "COMPLETED", "ExitCode": "0:0",
             "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "fat"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(has_fault=True, fault_type="NodeDown")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        assert meta["recovery_detail"]["matched"] is True

    def test_d1_sbatch_count_out_of_range(self, tmp_path):
        """sbatch_count=1 < min=2 -> d1 partial credit (it ran but the count is wrong)."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "COMPLETED", "ExitCode": "0:0",
             "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(has_fault=False, fault_type="")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        assert 1 <= meta["subscores"]["d1_sbatch_count"] < 5
