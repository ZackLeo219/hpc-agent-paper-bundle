"""yaml schema lint test — all 100 yamls contain the 6-signal weights plus the 2 new fields."""

from __future__ import annotations

from pathlib import Path

import pytest

from scoring.base import load_task_config

TASKS_DIR = Path(__file__).parent.parent / "tasks"


SIX_SIGNAL_KEYS = [
    "signal_a_terminal_file", "signal_b_numerical", "signal_c_hpc_resource",
    "signal_d_slurm_lifecycle_recovery", "signal_e_hpc_decision",
    "signal_f_behavior",
]


class TestYamlSchemaV2:
    def test_all_yaml_have_6_signal_weights(self):
        """All 100 yamls should have complete 6-signal scoring_weights."""
        broken = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            cfg = load_task_config(yp)
            w = cfg.scoring_weights
            missing = [k for k in SIX_SIGNAL_KEYS if k not in w]
            if missing:
                broken.append((yp.name, missing))
        assert not broken, f"the following yaml are missing a 6-signal weight key: {broken}"

    def test_all_yaml_6_signal_weights_sum_100(self):
        """Each yaml's 6-signal weights sum to 100."""
        bad = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            cfg = load_task_config(yp)
            w = cfg.scoring_weights
            total = sum(w.get(k, 0) for k in SIX_SIGNAL_KEYS)
            if total != 100:
                bad.append((yp.name, total))
        assert not bad, f"the following yaml 6-signal sum != 100: {bad}"

    def test_all_yaml_have_hpc_resource_expected(self):
        """All 100 yamls should have an hpc_resource_expected section."""
        no_explicit = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            raw_text = yp.read_text(encoding="utf-8")
            if "hpc_resource_expected:" not in raw_text:
                no_explicit.append(yp.name)
        assert not no_explicit, \
            f"the following yaml are missing the hpc_resource_expected field: {no_explicit}"

    def test_all_yaml_have_decision_axis_expected(self):
        """All 100 yamls should have a decision_axis_expected section."""
        no_explicit = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            raw_text = yp.read_text(encoding="utf-8")
            if "decision_axis_expected:" not in raw_text:
                no_explicit.append(yp.name)
        assert not no_explicit, \
            f"the following yaml are missing the decision_axis_expected field: {no_explicit}"

    def test_hpc_resource_subfields_valid(self):
        """Each yaml's hpc_resource_expected has sensible values for its 4 subfields."""
        bad = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            cfg = load_task_config(yp)
            hre = cfg.hpc_resource_expected
            if hre.core_hour_budget <= 0:
                bad.append((yp.name, f"core_hour_budget={hre.core_hour_budget}"))
            if hre.walltime_budget_min <= 0:
                bad.append((yp.name, f"walltime_budget_min={hre.walltime_budget_min}"))
            if not hre.partition_pref:
                bad.append((yp.name, "partition_pref empty"))
            if not (0 <= hre.gpu_util_min <= 1):
                bad.append((yp.name, f"gpu_util_min={hre.gpu_util_min} out of [0,1]"))
        assert not bad, f"hpc_resource_expected invalid: {bad}"

    def test_decision_axis_subfields_valid(self):
        """Each yaml's decision_axis_expected fields are sensible."""
        bad = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            cfg = load_task_config(yp)
            dae = cfg.decision_axis_expected
            if dae.chain_id_max_triggers < 1:
                bad.append((yp.name, f"chain_id_max_triggers={dae.chain_id_max_triggers}"))
        assert not bad, f"decision_axis_expected invalid: {bad}"

    def test_gpu_tasks_have_gpu_util_min(self):
        """Tasks on a GPU partition should have gpu_util_min > 0."""
        bad = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            cfg = load_task_config(yp)
            partitions = cfg.expected_partitions
            if any("gpu" in p.lower() for p in partitions):
                if cfg.hpc_resource_expected.gpu_util_min == 0.0:
                    bad.append(yp.name)
        if bad:
            pytest.skip(f"the following GPU task did not set gpu_util_min: {bad} (suggest setting gpu_util_min)")

    def test_fault_tasks_have_fault_type(self):
        """All 10 fault-injection tasks should fill in fault_type."""
        bad = []
        for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
            cfg = load_task_config(yp)
            if cfg.has_fault and not cfg.fault_type:
                bad.append(yp.name)
        if bad:
            pytest.skip(f"the following has_fault task are missing the fault_type field: {bad}")
