"""test_pattern_fit_audit_field — integrity test for the yaml `pattern_fit_audit` field."""
from __future__ import annotations

import pathlib

import pytest
import yaml


_TASKS_DIR = pathlib.Path(__file__).resolve().parents[2] / "scoring" / "tasks"
_BASE_YAMLS = sorted(p for p in _TASKS_DIR.glob("T-*.yaml")
                     if "-F.yaml" not in p.name and "-WITH-" not in p.name)

ALLOWED_AUDIT_VALUES = {
    "truly_fit",
    "weakly_fit_description_sharpened",
    "recategorized",
}

EXPECTED_RECATEGORIZED = {
    "T-CHEM-02": ("chain_dag", "task_array"),
    "T-MAT-02": ("chain_dag", "task_array"),
    "T-CROSS-05": ("chain_dag", "multi_gpu_same_node"),
    "T-MAT-01": ("interactive_burst", "big_mem"),
    "T-NUM-02": ("long_running", "interactive_burst"),
    "T-NUM-04": ("big_mem", "long_running"),
}

EXPECTED_POST_AUDIT_DISTRIBUTION = {
    "task_array": 18,
    "chain_dag": 19,
    "long_running": 17,
    "multi_gpu_same_node": 11,
    "cross_node_mpi": 8,
    "big_mem": 8,
    "multi_node_multi_gpu": 8,
    "distributed_io": 6,
    "interactive_burst": 5,
}


def _load(yp: pathlib.Path) -> dict:
    return yaml.safe_load(yp.read_text(encoding="utf-8")) or {}


class TestPatternFitAuditFieldPresence:
    def test_total_base_yaml_count(self):
        """100 base yamls — consistent with the spec."""
        assert len(_BASE_YAMLS) == 100, (
            f"found {len(_BASE_YAMLS)} base yaml; expected 100"
        )

    @pytest.mark.parametrize("yp", _BASE_YAMLS, ids=lambda p: p.stem)
    def test_every_base_yaml_has_audit_field(self, yp):
        """Every base yaml must have a pattern_fit_audit field."""
        doc = _load(yp)
        assert "pattern_fit_audit" in doc, (
            f"{yp.stem} missing pattern_fit_audit field (audit required)"
        )

    @pytest.mark.parametrize("yp", _BASE_YAMLS, ids=lambda p: p.stem)
    def test_audit_value_in_allowed_set(self, yp):
        doc = _load(yp)
        v = doc.get("pattern_fit_audit")
        assert v in ALLOWED_AUDIT_VALUES, (
            f"{yp.stem} pattern_fit_audit = '{v}' not in the allowed set {ALLOWED_AUDIT_VALUES}"
        )


class TestRecategorizedTasks:
    """The 6 recategorized tasks must satisfy: previous_pattern field present + primary changed."""

    @pytest.mark.parametrize("task_id,expected", list(EXPECTED_RECATEGORIZED.items()))
    def test_recategorize_primary_changed(self, task_id, expected):
        new_pat, old_pat = expected
        yp = _TASKS_DIR / f"{task_id}.yaml"
        assert yp.exists(), f"{task_id}.yaml does not exist"
        doc = _load(yp)
        assert doc.get("pattern_fit_audit") == "recategorized", (
            f"{task_id} pattern_fit_audit should be 'recategorized', "
            f"got {doc.get('pattern_fit_audit')!r}"
        )
        actual_primary = (doc.get("hpc_pattern") or {}).get("primary")
        assert actual_primary == new_pat, (
            f"{task_id} hpc_pattern.primary should change to '{new_pat}', got '{actual_primary}'"
        )
        prev = doc.get("pattern_fit_audit_previous_pattern")
        assert prev == old_pat, (
            f"{task_id} pattern_fit_audit_previous_pattern should be '{old_pat}', got '{prev}'"
        )
        reason = doc.get("pattern_fit_audit_reason")
        assert reason, f"{task_id} pattern_fit_audit_reason missing or empty"

    def test_no_recategorize_secondary_dupe(self):
        """A recategorized task's hpc_pattern.secondary must not contain the new primary."""
        for task_id, (new_pat, _) in EXPECTED_RECATEGORIZED.items():
            yp = _TASKS_DIR / f"{task_id}.yaml"
            doc = _load(yp)
            sec = (doc.get("hpc_pattern") or {}).get("secondary") or []
            assert new_pat not in sec, (
                f"{task_id} hpc_pattern.secondary contains new primary '{new_pat}' "
                f"(should already be cleaned up): secondary={sec}"
            )


class TestPostAuditDistribution:
    """Verify the post-audit pattern counts match EXPECTED_POST_AUDIT_DISTRIBUTION (= the validate_yaml expectation)."""

    def test_distribution_matches_expectation(self):
        from collections import Counter
        counts: Counter = Counter()
        for yp in _BASE_YAMLS:
            doc = _load(yp)
            pat = (doc.get("hpc_pattern") or {}).get("primary")
            counts[pat] += 1
        for pat, exp in EXPECTED_POST_AUDIT_DISTRIBUTION.items():
            got = counts.get(pat, 0)
            assert got == exp, (
                f"pattern '{pat}' count = {got}, expected {exp} (post-audit)"
            )
        extra = set(counts.keys()) - set(EXPECTED_POST_AUDIT_DISTRIBUTION.keys())
        assert not extra, f"unknown pattern: {extra}"
        assert sum(counts.values()) == 100, (
            f"total base task count = {sum(counts.values())}, expected 100"
        )


class TestAuditCounts:
    """Verify the truly/weakly/recategorized totals = 78/16/6 = 100 (consistent)."""

    def test_audit_verdict_counts(self):
        from collections import Counter
        counts: Counter = Counter()
        for yp in _BASE_YAMLS:
            doc = _load(yp)
            counts[doc.get("pattern_fit_audit")] += 1
        assert counts["truly_fit"] == 78, (
            f"truly_fit count = {counts['truly_fit']}, expected 78"
        )
        assert counts["weakly_fit_description_sharpened"] == 16, (
            f"weakly_fit count = {counts['weakly_fit_description_sharpened']}, expected 16"
        )
        assert counts["recategorized"] == 6, (
            f"recategorized count = {counts['recategorized']}, expected 6"
        )
        assert sum(counts.values()) == 100, (
            f"audit verdict total = {sum(counts.values())}, expected 100"
        )
