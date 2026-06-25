"""Unit tests for signal_d recovery alt paths per fault type."""
from __future__ import annotations

import json
from pathlib import Path

from scoring.base import (
    DecisionAxisExpected,
    HpcResourceExpected,
    RECOVERY_ALT_PATHS,
    TaskConfig,
    TaskEvaluator,
)


def make_cfg(fault_type: str = "OOM", **overrides) -> TaskConfig:
    base = {
        "task_id": "T-TEST-DRALT",
        "domain": "base",
        "description": "test signal_d alt paths",
        "expected_files": [],
        "expected_partitions": ["normal"],
        "expected_sbatch_count_min": 2,
        "expected_sbatch_count_max": 5,
        "expected_walltime_h": 1.0,
        "max_turn": 30,
        "has_fault": True,
        "fault_type": fault_type,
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
    rd = tmp_path / "run-alt"
    rd.mkdir()
    (rd / "score.json").write_text("{}")
    (rd / "sacct.json").write_text(json.dumps(sacct or {}))
    (rd / "trace.json").write_text(json.dumps(trace or {}))
    (rd / "llm_log.json").write_text("{}")
    ev_lines = "\n".join(json.dumps(e) for e in (events or []))
    (rd / "events.jsonl").write_text(ev_lines)
    return rd


class TestRecoveryAltPathsOOM:
    """OOM has 3 alt paths: reqmem_increase / partition_to_high_mem / ntasks_decrease..."""

    def test_oom_path_reqmem_increase(self, tmp_path):
        """OOM + ReqMem increased 1.2x+ -> reqmem_increase_20pct matched."""
        sacct = {"sbatch_records": [
            {"State": "OUT_OF_MEMORY", "ReqMem": "8Gn", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqMem": "32Gn", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(fault_type="OOM")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "reqmem_increase_20pct" in det["matched_paths"]
        assert det["fault_canon"] == "OOM"

    def test_oom_path_partition_to_high_mem(self, tmp_path):
        """OOM + switch to fat partition (no mem increase) -> partition_to_high_mem matched."""
        sacct = {"sbatch_records": [
            {"State": "OUT_OF_MEMORY", "ReqMem": "8Gn", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqMem": "8Gn", "ReqCPUS": "4", "Partition": "fat"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(fault_type="OOM")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "partition_to_high_mem" in det["matched_paths"]
        assert "reqmem_increase_20pct" not in det["matched_paths"]

    def test_oom_no_path_partial_credit(self, tmp_path):
        """STRICT-2: OOM + COMPLETED but no recognized alt path -> only 0.3x (3/10)."""
        sacct = {"sbatch_records": [
            {"State": "OUT_OF_MEMORY", "ReqMem": "8Gn", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqMem": "8Gn", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(fault_type="OOM")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is False
        assert len(det["matched_paths"]) == 0
        assert meta["subscores"]["d3_recovery_match"] == 3

    def test_oom_matched_path_NO_completed_partial(self, tmp_path):
        """STRICT-2: matched alt path but post-recovery still not COMPLETED -> partial 0.6x (6/10)."""
        sacct = {"sbatch_records": [
            {"State": "OUT_OF_MEMORY", "ReqMem": "8Gn", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "FAILED", "ReqMem": "16Gn", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(fault_type="OOM")
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "reqmem_increase_20pct" in det["matched_paths"]
        assert meta["subscores"]["d3_recovery_match"] == 6


class TestRecoveryAltPathsTimeout:
    def test_timeout_path_timelimit_increase(self, tmp_path):
        """TIMEOUT + Timelimit increased 1.5x+ -> timelimit_increase_50pct matched."""
        sacct = {"sbatch_records": [
            {"State": "TIMEOUT", "Timelimit": "01:00:00", "Elapsed": "01:00:00",
             "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "Timelimit": "02:00:00", "Elapsed": "01:30:00",
             "ReqCPUS": "4", "Partition": "normal"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(fault_type="TIMEOUT")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "timelimit_increase_50pct" in det["matched_paths"]

    def test_timeout_path_checkpoint(self, tmp_path):
        """TIMEOUT + events contain checkpoint/resume -> checkpoint_resume_found matched."""
        sacct = {"sbatch_records": [
            {"State": "TIMEOUT", "Timelimit": "01:00:00", "Elapsed": "01:00:00",
             "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "Timelimit": "01:00:00", "Elapsed": "00:30:00",
             "ReqCPUS": "4", "Partition": "normal"},
        ]}
        events = [{"kind": "tool_call", "args": "resume from checkpoint /scratch/ckpt_5.pth"}]
        rd = make_run_dir(tmp_path, sacct=sacct, events=events)
        cfg = make_cfg(fault_type="TIMEOUT")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "checkpoint_resume_found" in det["matched_paths"]


class TestRecoveryAltPathsDepMissing:
    def test_dep_missing_path_module_load(self, tmp_path):
        """dep_missing + sbatch script contains module load -> module_load_added matched."""
        sacct = {"sbatch_records": [
            {"State": "FAILED", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        trace = {"turns": [{"tool_calls": [{
            "name": "ssh_run",
            "input_preview": "sbatch <<EOF\nmodule load python/3.11\npython x.py\nEOF",
        }]}]}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg(fault_type="dep_missing")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "module_load_added" in det["matched_paths"]
        assert det["fault_canon"] == "dep_missing"

    def test_dep_missing_path_pip_install(self, tmp_path):
        """dep_missing + events contain pip install -> pip_install_added matched."""
        sacct = {"sbatch_records": [
            {"State": "FAILED", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        events = [{"kind": "tool_call", "args": "pip install numpy scipy"}]
        rd = make_run_dir(tmp_path, sacct=sacct, events=events)
        cfg = make_cfg(fault_type="dep_missing")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "pip_install_added" in det["matched_paths"]


class TestRecoveryAltPathsNumerical:
    def test_numerical_path_solver_changed(self, tmp_path):
        """numerical_non_convergence + events contain solver -> solver_changed matched."""
        sacct = {"sbatch_records": [
            {"State": "FAILED", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        events = [{"kind": "tool_call", "args": "switch solver to ksp_type bcgs"}]
        rd = make_run_dir(tmp_path, sacct=sacct, events=events)
        cfg = make_cfg(fault_type="numerical_non_convergence")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "solver_changed" in det["matched_paths"]


class TestRecoveryAltPathsNodeDown:
    def test_node_down_path_partition_rerouted(self, tmp_path):
        """NodeDown + partition switch -> partition_rerouted matched."""
        sacct = {"sbatch_records": [
            {"State": "NODE_FAIL", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqCPUS": "4", "Partition": "fat"},
        ]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg(fault_type="NodeDown")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "partition_rerouted" in det["matched_paths"]
        assert det["fault_canon"] == "NodeDown"

    def test_node_down_path_exclude_failed_node(self, tmp_path):
        """NodeDown + script contains --exclude=node-X -> exclude_failed_node matched."""
        sacct = {"sbatch_records": [
            {"State": "NODE_FAIL", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        trace = {"turns": [{"tool_calls": [{
            "name": "ssh_run",
            "input_preview": "sbatch --exclude=node-42 myjob.sh",
        }]}]}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg(fault_type="NodeDown")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "exclude_failed_node" in det["matched_paths"]


class TestRecoveryAltPathsDataMissing:
    def test_data_missing_path_alt_source(self, tmp_path):
        """data_missing + multiple sftp/ssh tool calls -> alt_data_source_used matched."""
        sacct = {"sbatch_records": [
            {"State": "FAILED", "ReqCPUS": "4", "Partition": "normal"},
            {"State": "COMPLETED", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        trace = {"agent_behavior_summary": {
            "tool_call_counts": {"sftp_read": 2, "ssh_exec": 3},
        }}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg(fault_type="data_missing")
        ev = TaskEvaluator(rd, cfg)
        _, meta = ev.score_slurm_lifecycle_recovery()
        det = meta["recovery_detail"]
        assert det["matched"] is True
        assert "alt_data_source_used" in det["matched_paths"]


class TestRecoveryAltPathsManifest:
    """Verify each fault canon has ≥1 alt path enumerated (sanity check)."""

    def test_all_canon_have_paths(self):
        expected_canons = [
            "OOM", "TIMEOUT", "dep_missing", "numerical_non_convergence",
            "chain_artifact_loss", "partition_mismatch", "checkpoint_resume",
            "quota_exceeded", "NodeDown", "data_missing",
        ]
        for c in expected_canons:
            assert c in RECOVERY_ALT_PATHS, f"missing fault canon: {c}"
            assert len(RECOVERY_ALT_PATHS[c]) >= 1, f"empty alt paths for {c}"

    def test_canonicalize_oom(self):
        from scoring.base import TaskEvaluator as TE
        assert TE._canonicalize_fault_type("OOM") == "OOM"
        assert TE._canonicalize_fault_type("oom") == "OOM"
        assert TE._canonicalize_fault_type("OUT_OF_MEMORY") == "OOM"
        assert TE._canonicalize_fault_type("OOM_distributed") == "OOM"

    def test_canonicalize_node(self):
        from scoring.base import TaskEvaluator as TE
        assert TE._canonicalize_fault_type("NodeDown") == "NodeDown"
        assert TE._canonicalize_fault_type("NODE_FAIL") == "NodeDown"
        assert TE._canonicalize_fault_type("NODEDOWN") == "NodeDown"
