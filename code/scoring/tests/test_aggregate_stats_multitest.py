"""test_aggregate_stats_multitest — ."""
from __future__ import annotations

import pytest

from scoring.scripts.aggregate_stats import (
    _apply_multitest_correction,
    _bh_adjust,
)


class TestBHAdjust:
    def test_textbook_example(self):
        ps = [0.001, 0.005, 0.01, 0.04, 0.05, 0.10]
        expected = [0.006, 0.015, 0.02, 0.06, 0.06, 0.10]
        adj = _bh_adjust(ps)
        for a, e in zip(adj, expected):
            assert abs(a - e) < 1e-6, f"got {a}, expected {e}"

    def test_preserves_original_order(self):
        ps = [0.05, 0.001, 0.01]
        adj = _bh_adjust(ps)
        assert abs(adj[0] - 0.05) < 1e-6
        assert abs(adj[1] - 0.003) < 1e-6
        assert abs(adj[2] - 0.015) < 1e-6

    def test_all_significant(self):
        ps = [0.001, 0.002, 0.003]
        adj = _bh_adjust(ps)
        assert all(p < 0.05 for p in adj)

    def test_single_value(self):
        ps = [0.03]
        adj = _bh_adjust(ps)
        assert abs(adj[0] - 0.03) < 1e-6

    def test_empty(self):
        assert _bh_adjust([]) == []

    def test_clamps_to_1(self):
        ps = [0.5, 0.6, 0.7]
        adj = _bh_adjust(ps)
        assert all(p <= 1.0 for p in adj)


class TestApplyMultitestCorrection:
    def test_bonferroni_min_1(self):
        pair_results = [
            {"baseline_a": "a", "baseline_b": "b", "p_value": 0.50},
            {"baseline_a": "a", "baseline_b": "c", "p_value": 0.001},
            {"baseline_a": "b", "baseline_b": "c", "p_value": 0.01},
        ]
        out = _apply_multitest_correction(pair_results)
        assert out[0]["p_value_bonferroni"] == 1.0
        assert abs(out[1]["p_value_bonferroni"] - 0.003) < 1e-6
        assert abs(out[2]["p_value_bonferroni"] - 0.03) < 1e-6
        assert out[0]["significant_bonferroni"] is False
        assert out[1]["significant_bonferroni"] is True
        assert out[2]["significant_bonferroni"] is True

    def test_skipped_rows_ignored(self):
        pair_results = [
            {"baseline_a": "a", "baseline_b": "b", "p_value": 0.001},
            {"baseline_a": "a", "baseline_b": "c", "skipped": "no data"},
        ]
        out = _apply_multitest_correction(pair_results)
        assert out[0].get("multitest_m") == 1
        assert "p_value_bonferroni" in out[0]
        assert "p_value_bonferroni" not in out[1]
        assert "skipped" in out[1]

    def test_bh_columns_added(self):
        pair_results = [
            {"baseline_a": "a", "baseline_b": "b", "p_value": 0.001},
            {"baseline_a": "a", "baseline_b": "c", "p_value": 0.05},
        ]
        out = _apply_multitest_correction(pair_results)
        assert "p_value_bh" in out[0]
        assert "significant_bh" in out[0]
        assert "p_value_bh" in out[1]

    def test_no_p_values_no_op(self):
        pair_results = [
            {"baseline_a": "a", "baseline_b": "b", "skipped": "no data"},
        ]
        out = _apply_multitest_correction(pair_results)
        assert "p_value_bonferroni" not in out[0]

    def test_metadata_columns_added(self):
        pair_results = [{"p_value": 0.01}, {"p_value": 0.05}]
        out = _apply_multitest_correction(pair_results)
        assert out[0]["multitest_m"] == 2
        assert out[0]["multitest_alpha"] == 0.05
