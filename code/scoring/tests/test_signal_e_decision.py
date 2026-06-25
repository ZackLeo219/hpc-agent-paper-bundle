"""Unit tests for signal_e_hpc_decision (HPC-aware decision quality)."""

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
        "task_id": "T-TEST-E",
        "domain": "base",
        "description": "test signal_e_hpc_decision",
        "expected_files": [],
        "expected_partitions": ["normal"],
        "expected_sbatch_count_min": 1,
        "expected_sbatch_count_max": 5,
        "expected_walltime_h": 1.0,
        "max_turn": 30,
        "numerical": None,
        "hpc_resource_expected": HpcResourceExpected(),
        "decision_axis_expected": DecisionAxisExpected(
            partition_choice="normal queue depth low",
            module_list_includes=["python/3.11", "openmpi/4.1.5"],
            container_image="",
            chain_id_max_triggers=3,
        ),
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
    rd = tmp_path / "run-test-e"
    rd.mkdir()
    (rd / "score.json").write_text("{}")
    (rd / "sacct.json").write_text(json.dumps(sacct or {}))
    (rd / "trace.json").write_text(json.dumps(trace or {}))
    (rd / "llm_log.json").write_text("{}")
    ev_lines = "\n".join(json.dumps(e) for e in (events or []))
    (rd / "events.jsonl").write_text(ev_lines)
    return rd


class TestSignalEDecision:
    def test_sinfo_called_e1_full_with_informed(self, tmp_path):
        """STRICT: agent calls sinfo AND is constraint-justified (GPU partition) -> e1 full score."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "gpu",
        }]}
        trace = {"agent_behavior_summary": {
            "tool_call_counts": {"list_partitions": 1, "sbatch_submit": 1},
        }}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e1_partition_sinfo_aware"] == 5

    def test_sinfo_called_e1_partial_no_informed(self, tmp_path):
        """STRICT anti-gaming: agent calls sinfo but takes no informed action -> partial 2 (not 5)."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {"agent_behavior_summary": {
            "tool_call_counts": {"list_partitions": 1, "sbatch_submit": 1},
        }}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e1_partition_sinfo_aware"] == 2

    def test_walltime_accuracy_e2(self, tmp_path):
        """STRICT v2: requested Timelimit 60min / expected 60min = 1.0 -> e2 full score 3."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00",
            "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e2_walltime_accuracy_asymmetric"] == 3
        assert meta["requested_walltime_s"] == 3600
        assert meta["actual_walltime_s"] == 1800

    def test_walltime_timeout_killed_e2_zero(self, tmp_path):
        """STRICT v2: TIMEOUT-killed job (request too tight) -> e2 = 0 (not tolerated)."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "TIMEOUT",
            "Timelimit": "00:20:00",
            "Elapsed": "00:20:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e2_walltime_accuracy_asymmetric"] == 0
        assert meta["any_timeout_killed"] is True

    def test_walltime_over_request_e2_partial(self, tmp_path):
        """STRICT v2: requested 120min / expected 60min = 2.0 (over-request) → partial 1."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "02:00:00",
            "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        rd = make_run_dir(tmp_path, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e2_walltime_accuracy_asymmetric"] == 1

    def test_module_load_e3_strict(self, tmp_path):
        """STRICT v2: sbatch script (via tool_call input_preview) contains the expected modules -> e3 full score."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {
            "turns": [{
                "tool_calls": [{
                    "name": "ssh_run",
                    "input_preview": (
                        "ssh cluster 'sbatch <<EOF\n#!/bin/bash\n"
                        "module load python/3.11\n"
                        "module load openmpi/4.1.5\n"
                        "srun python main.py\nEOF'"
                    ),
                    "output_preview": "Submitted batch job 1234567",
                }],
            }],
        }
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e3_module_load_strict_set_match"] == 3
        assert set(meta["loaded_modules"]) == {"python/3.11", "openmpi/4.1.5"}

    def test_module_load_e3_partial(self, tmp_path):
        """STRICT v2: 50% match (1/2 expected) → partial 1."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {
            "turns": [{
                "tool_calls": [{
                    "name": "ssh_run",
                    "input_preview": "sbatch ... module load python/3.11 ...",
                }],
            }],
        }
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e3_module_load_strict_set_match"] == 1

    def test_chain_id_rate_e5(self, tmp_path):
        """STRICT v2: autonomous_count=2 ≤ max=3 + sbatch_count=3 (effective_rate=1.0) -> e5 full score."""
        sacct = {"sbatch_records": [
            {"JobID": "1", "State": "COMPLETED", "Timelimit": "01:00:00",
             "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "2", "State": "COMPLETED", "Timelimit": "01:00:00",
             "Elapsed": "00:20:00", "ReqCPUS": "4", "Partition": "normal"},
            {"JobID": "3", "State": "COMPLETED", "Timelimit": "01:00:00",
             "Elapsed": "00:15:00", "ReqCPUS": "4", "Partition": "normal"},
        ]}
        trace = {"agent_behavior_summary": {
            "autonomous_trigger_count": 2,
            "chain_cap_hit_count": 0,
            "tool_call_counts": {},
        }}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e5_chain_id_rate_quality"] == 2
        assert meta["effective_trigger_rate"] == 1.0

    def test_chain_id_overrun_e5_zero(self, tmp_path):
        """STRICT v2: autonomous_count=10 far exceeds max=3 -> e5 = 0."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {"agent_behavior_summary": {
            "autonomous_trigger_count": 10,
            "chain_cap_hit_count": 1,
            "tool_call_counts": {},
        }}
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e5_chain_id_rate_quality"] == 0

    def test_container_hooks_e4_strict(self, tmp_path):
        """STRICT v2: sbatch script genuinely runs apptainer exec, sif basename == yaml expected -> e4 full score."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {
            "turns": [{
                "tool_calls": [{
                    "name": "ssh_run",
                    "input_preview": (
                        "sbatch <<EOF\n#!/bin/bash\n"
                        "apptainer exec --bind /scratch:/scratch "
                        "/opt/sif/test.sif python main.py\nEOF"
                    ),
                }],
            }],
        }
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg(decision_axis_expected=DecisionAxisExpected(
            container_image="/opt/sif/test.sif",
            module_list_includes=[],
            chain_id_max_triggers=3,
        ))
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e4_container_hooks_sif_match"] == 2
        assert "/opt/sif/test.sif" in meta["executed_sifs"]

    def test_container_hooks_e4_basename_match(self, tmp_path):
        """STRICT v2: sif basename match (user mounts a different dir) + --bind -> e4 full score."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {
            "turns": [{
                "tool_calls": [{
                    "name": "ssh_run",
                    "input_preview": (
                        "apptainer exec --bind /tmp:/tmp "
                        "/home/user/local_sif/test.sif python x.py"
                    ),
                }],
            }],
        }
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg(decision_axis_expected=DecisionAxisExpected(
            container_image="/opt/sif/test.sif",
            module_list_includes=[],
            chain_id_max_triggers=3,
        ))
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e4_container_hooks_sif_match"] == 2

    def test_container_hooks_e4_wrong_sif(self, tmp_path):
        """STRICT v2: agent execs the wrong sif -> e4 = 0."""
        sacct = {"sbatch_records": [{
            "JobID": "1", "State": "COMPLETED",
            "Timelimit": "01:00:00", "Elapsed": "00:30:00",
            "ReqCPUS": "4", "Partition": "normal",
        }]}
        trace = {
            "turns": [{
                "tool_calls": [{
                    "name": "ssh_run",
                    "input_preview": "apptainer exec /opt/sif/wrong.sif python x.py",
                }],
            }],
        }
        rd = make_run_dir(tmp_path, sacct=sacct, trace=trace)
        cfg = make_cfg(decision_axis_expected=DecisionAxisExpected(
            container_image="/opt/sif/test.sif",
            module_list_includes=[],
            chain_id_max_triggers=3,
        ))
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_hpc_decision_quality()
        assert meta["subscores"]["e4_container_hooks_sif_match"] == 0
