"""Unit tests for the shared computation in the base class signals (signals A/C/D + dispatcher)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scoring.base import (
    ExpectedFile,
    NumericalSpec,
    TaskConfig,
    TaskEvaluator,
    _get_evaluator_class,
    load_task_config,
)


def make_run_dir(tmp_path: Path, score: dict, trace: dict | None = None,
                 sacct: dict | None = None, events: list[dict] | None = None) -> Path:
    """Build a run_dir under tmp and write the 5 JSON files."""
    rd = tmp_path / "run-test"
    rd.mkdir()
    (rd / "score.json").write_text(json.dumps(score, ensure_ascii=False))
    (rd / "trace.json").write_text(json.dumps(trace or {}, ensure_ascii=False))
    (rd / "sacct.json").write_text(json.dumps(sacct or {}, ensure_ascii=False))
    (rd / "llm_log.json").write_text("{}")
    if events:
        lines = "\n".join(json.dumps(e) for e in events)
    else:
        lines = ""
    (rd / "events.jsonl").write_text(lines)
    return rd


def make_cfg(**overrides) -> TaskConfig:
    """Build a minimal TaskConfig, with no expected_files / numerical by default."""
    from scoring.base import DecisionAxisExpected, HpcResourceExpected
    base = {
        "task_id": "T-TEST-01",
        "domain": "base",
        "description": "test",
        "expected_files": [],
        "expected_partitions": ["normal"],
        "expected_sbatch_count_min": 1,
        "expected_sbatch_count_max": 5,
        "expected_walltime_h": 1.0,
        "max_turn": 30,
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


class TestSignalA:
    """signal_a full score is 10 (previously 20)."""

    def test_no_expected_files_full_credit(self, tmp_path):
        """Empty expected_files -> signal_a full score 10."""
        rd = make_run_dir(tmp_path, {})
        cfg = make_cfg(expected_files=[])
        ev = TaskEvaluator(rd, cfg)
        score, meta = ev.score_terminal_files()
        assert score == 10
        assert meta["note"] == "no expected_files spec, full credit"

    def test_all_files_exist(self, tmp_path):
        """All 3 files exist -> full score 10."""
        rd = make_run_dir(tmp_path, {})
        cfg = make_cfg(expected_files=[
            ExpectedFile(path="/fake/a.txt", min_size_bytes=10),
            ExpectedFile(path="/fake/b.txt", min_size_bytes=100),
            ExpectedFile(path="/fake/c.txt", min_size_bytes=50),
        ])
        ev = TaskEvaluator(rd, cfg)
        with patch("scoring.base.remote_stat") as m_stat:
            m_stat.side_effect = [(True, 50), (True, 200), (True, 60)]
            score, meta = ev.score_terminal_files()
        assert score == 10
        assert all(c["pass"] for c in meta["checks"])

    def test_partial_files_exist(self, tmp_path):
        """4 files, only 2 pass -> half score (10 / 4 × 2 = 5)."""
        rd = make_run_dir(tmp_path, {})
        cfg = make_cfg(expected_files=[
            ExpectedFile(path="/fake/a", min_size_bytes=10),
            ExpectedFile(path="/fake/b", min_size_bytes=100),
            ExpectedFile(path="/fake/c", min_size_bytes=100),
            ExpectedFile(path="/fake/d", min_size_bytes=100),
        ])
        ev = TaskEvaluator(rd, cfg)
        with patch("scoring.base.remote_stat") as m_stat:
            m_stat.side_effect = [(True, 50), (True, 200), (True, 50), (False, 0)]
            score, meta = ev.score_terminal_files()
        assert score == 5

    def test_file_too_small_fail(self, tmp_path):
        """File exists but size < min_size_bytes -> fail."""
        rd = make_run_dir(tmp_path, {})
        cfg = make_cfg(expected_files=[
            ExpectedFile(path="/fake/a", min_size_bytes=1000),
        ])
        ev = TaskEvaluator(rd, cfg)
        with patch("scoring.base.remote_stat") as m_stat:
            m_stat.return_value = (True, 500)
            score, meta = ev.score_terminal_files()
        assert score == 0
        assert meta["checks"][0]["pass"] is False


class TestSignalC:
    """The old score_lifecycle is now score_slurm_lifecycle_recovery (max 20)."""

    def test_all_completed_full_score(self, tmp_path):
        """1 sbatch COMPLETED, count in range, no fault -> full score 20."""
        sacct = {
            "sbatch_records": [{
                "JobID": "1234567", "State": "COMPLETED", "ExitCode": "0:0",
                "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "normal",
            }]
        }
        score = {"hpc_resources": {"partitions_used": {"normal": 1}}}
        rd = make_run_dir(tmp_path, score, sacct=sacct)
        cfg = make_cfg()
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_lifecycle()
        assert s == 20
        assert meta["subscores"]["d1_sbatch_count"] == 5
        assert meta["subscores"]["d2_terminal_ratio"] == 5
        assert meta["subscores"]["d3_recovery_match"] == 10

    def test_one_failed_loses_d2(self, tmp_path):
        sacct = {
            "sbatch_records": [
                {"JobID": "1", "State": "COMPLETED", "ExitCode": "0:0",
                 "Elapsed": "00:30:00", "ReqCPUS": "4", "Partition": "normal"},
                {"JobID": "2", "State": "FAILED", "ExitCode": "1:0",
                 "Elapsed": "00:01:00", "ReqCPUS": "4", "Partition": "normal"},
            ]
        }
        score = {"hpc_resources": {"partitions_used": {"normal": 2}}}
        rd = make_run_dir(tmp_path, score, sacct=sacct)
        cfg = make_cfg(expected_sbatch_count_max=10)
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_lifecycle()
        assert meta["subscores"]["d2_terminal_ratio"] < 5

    def test_sbatch_count_outside_range(self, tmp_path):
        sacct = {
            "sbatch_records": [{"JobID": str(i), "State": "COMPLETED",
                                "ExitCode": "0:0", "Elapsed": "00:30:00",
                                "ReqCPUS": "4", "Partition": "normal"}
                                for i in range(20)]
        }
        score = {"hpc_resources": {"partitions_used": {"normal": 20}}}
        rd = make_run_dir(tmp_path, score, sacct=sacct)
        cfg = make_cfg(expected_sbatch_count_min=1, expected_sbatch_count_max=5)
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_lifecycle()
        assert meta["subscores"]["d1_sbatch_count"] < 5
        assert meta["subscores"]["d1_sbatch_count"] >= 1

    def test_partition_in_signal_c_hpc_resource(self, tmp_path):
        """The partition match check now lives in signal_c_hpc_resource (split out)."""
        sacct = {
            "sbatch_records": [{"JobID": "1", "State": "COMPLETED",
                                "Elapsed": "00:30:00", "ReqCPUS": "4",
                                "ExitCode": "0:0", "Partition": "wrong_queue"}]
        }
        score = {"hpc_resources": {"partitions_used": {"wrong_queue": 1}}}
        rd = make_run_dir(tmp_path, score, sacct=sacct)
        cfg = make_cfg(expected_partitions=["normal", "gpu"])
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_hpc_resource_efficiency()
        assert meta["subscores"]["c3_partition_optimality"] == 0


class TestSignalD:
    """The old signal_d behavior is now signal_f_behavior."""

    def test_perfect_behavior_full_score(self, tmp_path):
        trace = {
            "agent_behavior_summary": {
                "turn_count": 15,
                "tool_call_counts": {"sbatch_submit": 1, "slurm_wait": 1},
                "autonomous_trigger_count": 0,
                "chain_cap_hit_count": 0,
            }
        }
        rd = make_run_dir(tmp_path, {}, trace=trace)
        cfg = make_cfg(max_turn=30)
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_behavior()
        assert s == 10
        for k, v in meta["subscores"].items():
            assert v > 0, f"sub {k} should be non-zero"

    def test_runaway_turn_count(self, tmp_path):
        trace = {
            "agent_behavior_summary": {
                "turn_count": 999,
                "tool_call_counts": {},
                "autonomous_trigger_count": 0,
                "chain_cap_hit_count": 0,
            }
        }
        rd = make_run_dir(tmp_path, {}, trace=trace)
        cfg = make_cfg(max_turn=30)
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_behavior()
        assert meta["subscores"]["f1_turn_within_cap"] == 0

    def test_ask_user_loses_f2(self, tmp_path):
        trace = {
            "agent_behavior_summary": {
                "turn_count": 10,
                "tool_call_counts": {"ask_user": 1, "sbatch_submit": 1},
                "autonomous_trigger_count": 0,
                "chain_cap_hit_count": 0,
            }
        }
        rd = make_run_dir(tmp_path, {}, trace=trace)
        cfg = make_cfg(max_turn=30)
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_behavior()
        assert meta["subscores"]["f2_no_ask_user"] == 0

    def test_chain_cap_hit_loses_f3(self, tmp_path):
        trace = {
            "agent_behavior_summary": {
                "turn_count": 10,
                "tool_call_counts": {},
                "autonomous_trigger_count": 5,
                "chain_cap_hit_count": 1,
            }
        }
        rd = make_run_dir(tmp_path, {}, trace=trace)
        cfg = make_cfg(max_turn=30)
        ev = TaskEvaluator(rd, cfg)
        s, meta = ev.score_behavior()
        assert meta["subscores"]["f3_no_runaway_chain"] == 0


class TestDispatcher:
    def test_chem_dispatch(self):
        from scoring.domains.chem import ChemEvaluator
        cls = _get_evaluator_class("chem")
        assert cls is ChemEvaluator

    def test_bio_dispatch(self):
        from scoring.domains.bio import BioEvaluator
        cls = _get_evaluator_class("bio")
        assert cls is BioEvaluator

    def test_unknown_domain_fallback(self):
        cls = _get_evaluator_class("nonexistent_xyz")
        assert cls is TaskEvaluator

    def test_data_alias(self):
        """'data' and 'data_engineering' both route to the same class."""
        from scoring.domains.data_engineering import DataEngineeringEvaluator
        assert _get_evaluator_class("data") is DataEngineeringEvaluator
        assert _get_evaluator_class("data_engineering") is DataEngineeringEvaluator


class TestYamlLoader:
    def test_load_t_chem_01(self):
        path = Path(__file__).parent.parent / "tasks" / "T-CHEM-01.yaml"
        assert path.exists(), f"T-CHEM-01.yaml should exist: {path}"
        cfg = load_task_config(path)
        assert cfg.task_id == "T-CHEM-01"
        assert cfg.domain == "chem"
        assert cfg.numerical is not None
        assert cfg.numerical.metric_name.startswith("total_energy_hartree")
        assert cfg.numerical.tolerance == 0.005
        assert len(cfg.expected_files) == 3

    def test_load_all_8_task_yamls(self):
        """All 8 representative yamls load without raising."""
        tasks_dir = Path(__file__).parent.parent / "tasks"
        expected = [
            "T-CHEM-01", "T-BIO-03", "T-BIO-05", "T-MAT-01",
            "T-PHYS-01", "T-ML-01", "T-DATA-01", "T-NUM-01",
        ]
        for t in expected:
            p = tasks_dir / f"{t}.yaml"
            assert p.exists(), f"missing {p}"
            cfg = load_task_config(p)
            assert cfg.task_id == t


class TestNumericalParsers:
    """Unit coverage for parsers. Currently covers iteration_count plus differentiation checks."""

    def test_iteration_count_petsc_format(self):
        from scoring.domains.numerical import parse_iteration_count
        text = "INFO: KSP converged at iteration 752 with residual = 9.8e-7"
        assert parse_iteration_count(text) == 752

    def test_iteration_count_simple_format(self):
        from scoring.domains.numerical import parse_iteration_count
        assert parse_iteration_count("Number of iterations = 412") == 412
        assert parse_iteration_count("Iterations: 88") == 88
        assert parse_iteration_count("iters = 17") == 17
        assert parse_iteration_count("CG converged in 250 iterations") == 250

    def test_iteration_count_takes_max(self):
        """Take the maximum across multiple matches (to avoid interference from sub-step inner iterations)."""
        from scoring.domains.numerical import parse_iteration_count
        text = (
            "inner iters = 3\n"
            "outer iters = 5\n"
            "KSP converged at iteration 825 with residual = 1e-7\n"
        )
        assert parse_iteration_count(text) == 825

    def test_iteration_count_empty_or_unmatched(self):
        from scoring.domains.numerical import parse_iteration_count
        assert parse_iteration_count("") is None
        assert parse_iteration_count("no match here") is None

    def test_tnum01_vs_tnum04_metric_differentiation(self):
        """Verify: T-NUM-01 measures residual / T-NUM-04 measures iteration_count; the parsers are differentiated."""
        tasks_dir = Path(__file__).parent.parent / "tasks"
        cfg_01 = load_task_config(tasks_dir / "T-NUM-01.yaml")
        cfg_04 = load_task_config(tasks_dir / "T-NUM-04.yaml")
        assert "residual" in cfg_01.numerical.parser
        assert "iteration_count" in cfg_04.numerical.parser
        assert cfg_01.numerical.metric_name != cfg_04.numerical.metric_name


class TestCrossDomainSecondaryMetrics:
    """6 cross tasks add secondary_metrics because a trivial row_count alone is not falsifiable enough."""

    def test_secondary_metrics_loaded(self):
        """The 6 cross tasks (CROSS-01/02/03/04/06/07) must each contain >= 1 secondary metric."""
        tasks_dir = Path(__file__).parent.parent / "tasks"
        expected = ["T-CROSS-01", "T-CROSS-02", "T-CROSS-03",
                    "T-CROSS-04", "T-CROSS-06", "T-CROSS-07"]
        for tid in expected:
            cfg = load_task_config(tasks_dir / f"{tid}.yaml")
            assert cfg.numerical is not None, f"{tid} has no numerical spec"
            sec = cfg.numerical.secondary_metrics
            assert sec and len(sec) >= 1, \
                f"{tid} secondary_metrics should be >= 1 (P1.4 followup)"
            for entry in sec:
                assert "metric_name" in entry
                assert "parser" in entry
                assert "source_file" in entry

    def test_secondary_metrics_default_empty(self):
        """A non-cross task (e.g. T-NUM-01) defaults secondary_metrics to an empty list, preserving backward compatibility."""
        tasks_dir = Path(__file__).parent.parent / "tasks"
        cfg = load_task_config(tasks_dir / "T-NUM-01.yaml")
        assert cfg.numerical.secondary_metrics == []
