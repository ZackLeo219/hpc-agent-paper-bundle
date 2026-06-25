"""Lint test for all 100 task yamls."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml as _yaml

from scoring.base import HPC_PATTERNS, load_task_config
from scoring.scripts.validate_yaml import (
    EXPECTED_DOMAIN_COUNTS,
    EXPECTED_FAULT_TASKS,
    EXPECTED_HPC_PATTERN_COUNTS,
    EXPECTED_LENGTH_DIST,
    FICTIONAL_PARTITIONS,
    PARSER_DISPATCH_TABLE,
    REAL_CLUSTER_PARTITIONS,
    validate_one,
)

TASKS_DIR = Path(__file__).parent.parent / "tasks"


def _base_task_yamls() -> list[Path]:
    """The 100 base tasks only — excludes the `-F` fault-variant auxiliary set."""
    return sorted(p for p in TASKS_DIR.glob("T-*.yaml")
                  if not p.stem.endswith("-F") and "-WITH-" not in p.stem)


def _fault_variant_yamls() -> list[Path]:
    """21 fault variant auxiliary tasks."""
    return sorted(TASKS_DIR.glob("T-*-F.yaml"))


class TestYamlInventory:
    def test_100_yaml_present(self):
        """tasks/ should contain 100 T-*.yaml files."""
        yamls = _base_task_yamls()
        assert len(yamls) == 100, \
            f"expected 100, actual {len(yamls)}: {[p.name for p in yamls]}"

    def test_all_yaml_loadable(self):
        """All 100 yamls load without raising."""
        yamls = _base_task_yamls()
        for yp in yamls:
            cfg = load_task_config(yp)
            assert cfg.task_id, f"{yp.name}: task_id empty"
            assert cfg.domain, f"{yp.name}: domain empty"

    def test_domain_distribution(self):
        """8 domains, 100 tasks: bio 12 / chem 14 / mat 14 / phys 14 / ml 16 / data 12 / num 8 / cross 10."""
        domain_counts: dict[str, int] = {}
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            domain_counts[cfg.domain] = domain_counts.get(cfg.domain, 0) + 1
        for dom, exp in EXPECTED_DOMAIN_COUNTS.items():
            assert domain_counts.get(dom, 0) == exp, \
                f"domain {dom}: expected {exp}, actual {domain_counts.get(dom, 0)}"

    def test_fault_tasks_match_docs(self):
        """10 tasks are marked as fault-injection; the yaml has_fault=true set should match."""
        fault_found = set()
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            if cfg.has_fault:
                fault_found.add(cfg.task_id)
        assert fault_found == EXPECTED_FAULT_TASKS, \
            f"fault task set mismatch:\n  yaml: {sorted(fault_found)}\n  docs: {sorted(EXPECTED_FAULT_TASKS)}"

    def test_length_class_distribution(self):
        """Length classes S 10 / M 35 / L 45 / X 10."""
        length_counts: dict[str, int] = {}
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            length_counts[cfg.length_class] = length_counts.get(cfg.length_class, 0) + 1
        for cls, exp in EXPECTED_LENGTH_DIST.items():
            assert length_counts.get(cls, 0) == exp, \
                f"length {cls}: expected {exp}, actual {length_counts.get(cls, 0)}"

    def test_chain_task_count_at_least_40(self):
        """chain task ≥ 40% = 40/100."""
        chain_count = 0
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            if cfg.has_chain:
                chain_count += 1
        assert chain_count >= 40, f"chain task count {chain_count} < 40"

    def test_hpc_pattern_distribution(self):
        """100 tasks distributed across the 9 HPC patterns."""
        pattern_counts: dict[str, int] = {}
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            pp = cfg.hpc_pattern.primary
            pattern_counts[pp] = pattern_counts.get(pp, 0) + 1
        for pat, exp in EXPECTED_HPC_PATTERN_COUNTS.items():
            assert pattern_counts.get(pat, 0) == exp, \
                f"HPC pattern {pat}: expected {exp}, actual {pattern_counts.get(pat, 0)}; " \
                f"full distribution: {pattern_counts}"

    def test_hpc_pattern_primary_in_enum(self):
        """Each task's hpc_pattern.primary must be one of the 9 HPC_PATTERNS."""
        invalid = []
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            if cfg.hpc_pattern.primary not in HPC_PATTERNS:
                invalid.append((yp.name, cfg.hpc_pattern.primary))
        assert not invalid, f"the following task primary are invalid: {invalid}"

    def test_no_fictional_partition(self):
        """Lock: the cluster config has no fictional partitions such as fat_II / normal_II / gpu_IV."""
        violations = []
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            bad = [p for p in cfg.expected_partitions if p in FICTIONAL_PARTITIONS]
            if bad:
                violations.append((yp.name, bad))
        assert not violations, \
            f"the following task expected_partitions used a fictional partition:\n  {violations}"


@pytest.mark.parametrize("yaml_path", _base_task_yamls(),
                         ids=lambda p: p.stem)
def test_yaml_schema_lint(yaml_path: Path):
    """Validate each yaml: load + fields + parser routing."""
    errors, _ = validate_one(yaml_path)
    assert not errors, f"{yaml_path.name} failed:\n  " + "\n  ".join(errors)


class TestNumericalSpec:
    def test_all_yaml_have_numerical(self):
        """All 100 yamls should fill in numerical (so signal_b cannot be trivially maxed)."""
        no_numerical = []
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            if cfg.numerical is None:
                no_numerical.append(yp.name)
        assert not no_numerical, \
            f"the following yaml are missing the numerical section: {no_numerical}"

    def test_all_numerical_have_required_subfields(self):
        """The numerical section must fill in metric_name / parser / source_file / expected."""
        broken = []
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            n = cfg.numerical
            if n is None:
                continue
            missing = []
            if not n.metric_name:
                missing.append("metric_name")
            if not n.parser:
                missing.append("parser")
            if not n.source_file:
                missing.append("source_file")
            if n.expected is None:
                missing.append("expected")
            if missing:
                broken.append((yp.name, missing))
        assert not broken, f"the following yaml numerical are missing fields: {broken}"


class TestParserDispatch:
    def test_all_parsers_have_dispatch(self):
        """Each yaml's numerical.parser name can be matched by the corresponding domain evaluator."""
        unrouted = []
        for yp in _base_task_yamls():
            cfg = load_task_config(yp)
            if cfg.numerical is None or not cfg.numerical.parser:
                continue
            allowed = PARSER_DISPATCH_TABLE.get(cfg.domain, [])
            hit = any(sub in cfg.numerical.parser for sub in allowed)
            if not hit:
                unrouted.append((yp.name, cfg.domain, cfg.numerical.parser))
        assert not unrouted, \
            f"the following parser have no dispatch (domain, parser):\n" + \
            "\n".join(f"  {a}: domain={b}, parser={c}" for a, b, c in unrouted)


class TestFaultAuxiliarySet:
    """100 base + 21 fault variants provide the robustness test surface."""

    def test_21_fault_variants_exist(self):
        """exactly 21 fault variant tasks (T-XXX-N-F suffix)."""
        variants = _fault_variant_yamls()
        assert len(variants) == 21, \
            f"expected 21 fault variants, actual {len(variants)}: " \
            f"{[p.name for p in variants]}"

    def test_all_variants_have_fault_axis(self):
        """Each fault variant must have has_fault=true / fault_type / paper_auxiliary_set=true."""
        broken = []
        for yp in _fault_variant_yamls():
            raw = _yaml.safe_load(yp.read_text(encoding="utf-8"))
            if not raw.get("has_fault"):
                broken.append((yp.name, "has_fault=false"))
            if not raw.get("fault_type"):
                broken.append((yp.name, "missing fault_type"))
            if not raw.get("paper_auxiliary_set"):
                broken.append((yp.name, "missing paper_auxiliary_set=true"))
        assert not broken, f"fault variant fields missing: {broken}"

    def test_fault_type_distribution_per_major_type(self):
        """Each major fault_type has at least 3 tasks (base + variants combined)."""
        from collections import Counter
        fault_count: Counter[str] = Counter()
        for yp in TASKS_DIR.glob("T-*.yaml"):
            cfg = load_task_config(yp)
            if cfg.has_fault and cfg.fault_type:
                fault_count[cfg.fault_type] += 1
        major_types = [
            "OOM", "TIMEOUT", "dep_missing", "numerical_non_convergence",
            "checkpoint_resume", "partition_mismatch", "quota_exceeded",
            "NodeDown", "chain_artifact_loss",
        ]
        weak = [(t, fault_count.get(t, 0)) for t in major_types if fault_count.get(t, 0) < 3]
        assert not weak, \
            f"the following fault_type have fewer than 3 tasks: {weak}; full dist: {dict(fault_count)}"

    def test_all_variants_loadable(self):
        """All 21 fault variants load and are handled by scoring/base."""
        for yp in _fault_variant_yamls():
            cfg = load_task_config(yp)
            assert cfg.task_id, f"{yp.name}: task_id empty"
            assert cfg.task_id.endswith("-F"), f"{yp.name}: task_id must have -F suffix"
            assert cfg.has_fault, f"{yp.name}: has_fault must be true"
