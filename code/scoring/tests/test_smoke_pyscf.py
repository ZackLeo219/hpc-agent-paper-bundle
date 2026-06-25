"""Run the evaluator end-to-end against a real smoke-test trace."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scoring.base import evaluate_run, load_task_config
from scoring.domains.chem import (
    ChemEvaluator,
    parse_pyscf_total_energy,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_RUN_DIR = _REPO_ROOT / "data" / "runs" / "paper-hpc-main-smoke-R1"
TASK_YAML = _REPO_ROOT / "scoring" / "tasks" / "T-CHEM-01.yaml"


class TestPyscfParser:
    def test_converged_scf_energy_line(self):
        sample = """
some leading log
converged SCF energy = -76.4203935931565
=== RESULTS ===
E_total = -76.42039359 Hartree
HOMO    = -0.288107 Hartree
        """
        v = parse_pyscf_total_energy(sample)
        assert v is not None
        assert abs(v - (-76.4203935931565)) < 1e-9

    def test_e_total_fallback_line(self):
        sample = "E_total = -76.42 Hartree\n"
        v = parse_pyscf_total_energy(sample)
        assert v is not None
        assert abs(v - (-76.42)) < 1e-6

    def test_empty_text_returns_none(self):
        assert parse_pyscf_total_energy("") is None

    def test_garbage_text_returns_none(self):
        assert parse_pyscf_total_energy("no energy here, just words") is None


@pytest.fixture
def smoke_run_dir_copy(tmp_path):
    """Copy the smoke-test run dir to tmp to avoid polluting the original artifacts."""
    if not SMOKE_RUN_DIR.exists():
        pytest.skip(f"smoke test trace dir not found: {SMOKE_RUN_DIR}")
    dst = tmp_path / SMOKE_RUN_DIR.name
    shutil.copytree(SMOKE_RUN_DIR, dst)
    return dst


class TestSmokeEndToEnd:
    """End-to-end: run the evaluator on a real smoke trace and verify the signals + numerical metric."""

    def test_yaml_loadable(self):
        cfg = load_task_config(TASK_YAML)
        assert cfg.task_id == "T-CHEM-01"

    def test_lifecycle_signal_c(self, smoke_run_dir_copy):
        """The old signal_c (30) is now signal_d_slurm_lifecycle_recovery (max 20)."""
        cfg = load_task_config(TASK_YAML)
        ev = ChemEvaluator(smoke_run_dir_copy, cfg)
        score, meta = ev.score_lifecycle()
        assert score == 20, f"expected 20 (d-signal max), got {score}, meta={meta}"
        assert meta["sbatch_count"] == 1

    def test_behavior_signal_d(self, smoke_run_dir_copy):
        """The old signal_d behavior is now signal_f_behavior (max 10, unchanged)."""
        cfg = load_task_config(TASK_YAML)
        ev = ChemEvaluator(smoke_run_dir_copy, cfg)
        score, meta = ev.score_behavior()
        assert score == 10, f"expected 10, got {score}, meta={meta}"
        assert meta["turn_count"] == 15

    def test_full_evaluate_smoke(self, smoke_run_dir_copy):
        """Full 6-signal evaluate."""
        result = evaluate_run(smoke_run_dir_copy, TASK_YAML, write_score=True)
        assert result["score_evaluator_version"].startswith("2.0.0")
        assert "signal_a_terminal_file" in result
        assert "signal_b_numerical" in result
        assert "signal_c_hpc_resource" in result
        assert "signal_d_slurm_lifecycle_recovery" in result
        assert "signal_e_hpc_decision" in result
        assert "signal_f_behavior" in result
        assert result["signal_d_slurm_lifecycle_recovery"] == 20
        assert result["signal_f_behavior"] == 10
        score = json.loads((smoke_run_dir_copy / "score.json").read_text())
        assert score["scoring"]["score_total"] == result["score_total"]
        assert score["scoring"]["score_total"] >= 30

    @pytest.mark.skipif(
        not shutil.which("ssh"),
        reason="ssh not available; remote_stat / remote_cat skipped",
    )
    def test_signal_b_numerical_matches_smoke(self, smoke_run_dir_copy):
        """If the ssh cluster is reachable, signal_b should be the full score (numerical metric passes)."""
        cfg = load_task_config(TASK_YAML)
        ev = ChemEvaluator(smoke_run_dir_copy, cfg)
        score, metric = ev.score_numerical()
        if metric.get("measured") is None:
            pytest.skip("ssh cluster unreachable from test env; numerical signal skipped")
        assert metric["measured"] is not None
        assert abs(metric["measured"] - (-76.4203935931565)) < 1e-3, \
            f"measured should be close to the smoke measured value: got {metric['measured']}"
        assert metric["pass"] is True
        assert score == 30

    @pytest.mark.skipif(
        not shutil.which("ssh"),
        reason="ssh not available",
    )
    def test_signal_a_files_smoke(self, smoke_run_dir_copy):
        """remote_stat checks the 3 expected_files the smoke test left on the cluster."""
        cfg = load_task_config(TASK_YAML)
        ev = ChemEvaluator(smoke_run_dir_copy, cfg)
        score, meta = ev.score_terminal_files()
        if all(not c["exists"] for c in meta["checks"]):
            pytest.skip("ssh cluster unreachable, all files marked missing")
        assert score >= 6, f"at least 2/3 files should exist (score >= 6/10), got score={score}, meta={meta}"
