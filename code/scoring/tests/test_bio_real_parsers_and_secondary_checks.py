"""test_bio_real_parsers_and_secondary_checks — ."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import patch

import pytest

from scoring.base import (
    NumericalSpec,
    TaskConfig,
    TaskEvaluator,
    load_task_config,
)
from scoring.domains.bio import (
    _extract_id_set_from_tsv,
    _jaccard,
    parse_deseq2_de_count_and_jaccard,
    parse_gwas_composite_v2,
    parse_recurrent_mutation_hybrid,
)



class TestExtractIdSetFromTsv:
    def test_tab_delimited_gene_id_column(self):
        text = "gene_id\tlog2FC\tpadj\nENSG001\t1.2\t0.01\nENSG002\t-0.5\t0.04\nENSG003\t2.0\tNA\n"
        ids = _extract_id_set_from_tsv(text)
        assert ids == {"ENSG001", "ENSG002", "ENSG003"}

    def test_skip_na_and_empty(self):
        text = "gene_id\tpadj\nENSG001\t0.01\nNA\t0.02\n\t0.03\n"
        ids = _extract_id_set_from_tsv(text)
        assert ids == {"ENSG001"}

    def test_skip_comment_lines(self):
        text = "# header comment\ngene_id\tpadj\nENSG001\t0.01\n"
        ids = _extract_id_set_from_tsv(text)
        assert ids == {"ENSG001"}

    def test_csv_fallback(self):
        text = "gene_id,padj\nENSG001,0.01\nENSG002,0.02\n"
        ids = _extract_id_set_from_tsv(text)
        assert ids == {"ENSG001", "ENSG002"}

    def test_no_matching_column_returns_empty(self):
        text = "foo\tbar\nx\ty\n"
        ids = _extract_id_set_from_tsv(text)
        assert ids == set()

    def test_empty_input(self):
        assert _extract_id_set_from_tsv("") == set()


class TestJaccard:
    def test_full_overlap(self):
        assert _jaccard({"a", "b"}, {"a", "b"}) == 1.0

    def test_no_overlap(self):
        assert _jaccard({"a"}, {"b"}) == 0.0

    def test_partial(self):
        assert _jaccard({"a", "b", "c"}, {"b", "c", "d"}) == 0.5

    def test_both_empty_returns_zero_not_one(self):
        assert _jaccard(set(), set()) == 0.0


class TestParseDESeq2DECountAndJaccard:
    def test_real_jaccard_full_overlap(self):
        text = (
            "gene_id\tlog2FoldChange\tpadj\n"
            "ENSG001\t2.0\t0.001\n"
            "ENSG002\t1.5\t0.01\n"
            "ENSG003\t-1.2\t0.02\n"
            "ENSG004\t-2.0\t0.03\n"
            "ENSG005\t1.8\t0.04\n"
        )
        ref_text = (
            "gene_id\tlog2FoldChange\tpadj\n"
            "ENSG001\t1.9\t0.001\n"
            "ENSG002\t1.4\t0.01\n"
            "ENSG003\t-1.1\t0.02\n"
            "ENSG004\t-1.9\t0.03\n"
            "ENSG999\t2.5\t0.001\n"
        )
        result = parse_deseq2_de_count_and_jaccard(text, ref_text)
        assert result["count"] == 5
        assert abs(result["jaccard"] - 4/6) < 0.01
        assert result["n_measured_ids"] == 5
        assert result["n_ref_ids"] == 5
        assert result["jaccard_passed"]
        assert not result["count_sanity_passed"]

    def test_filter_padj_threshold(self):
        text = (
            "gene_id\tpadj\n"
            "ENSG001\t0.01\n"
            "ENSG002\t0.10\n"
        )
        ref_text = "gene_id\tpadj\nENSG001\t0.01\nENSG002\t0.02\n"
        result = parse_deseq2_de_count_and_jaccard(text, ref_text, fdr_threshold=0.05)
        assert result["count"] == 1
        assert abs(result["jaccard"] - 0.5) < 0.01

    def test_no_ref_returns_zero_jaccard(self):
        text = "gene_id\tpadj\nENSG001\t0.01\n"
        result = parse_deseq2_de_count_and_jaccard(text, "")
        assert result["count"] == 1
        assert result["jaccard"] == 0.0
        assert not result["jaccard_passed"]


class TestParseGwasCompositeV2:
    def test_real_p_column_parse(self):
        lambda_text = "lambda_GC = 1.02"
        sumstats = (
            "CHR\tSNP\tBP\tP\n"
            "1\trs1\t100\t1.0e-9\n"
            "1\trs2\t200\t3.0e-9\n"
            "1\trs3\t300\t0.05\n"
            "1\trs4\t400\t0.001\n"
            "1\trs5\t500\t1.0e-7\n"
        )
        result = parse_gwas_composite_v2(lambda_text, sumstats)
        assert abs(result["lambda_gc"] - 1.02) < 0.001
        assert result["n_sig"] == 2
        assert abs(result["top_p"] - 1.0e-9) < 1e-15
        assert result["lambda_passed"]
        assert result["sig_passed"]
        assert result["top_p_passed"]

    def test_log10p_column(self):
        lambda_text = "lambda_GC = 1.00"
        sumstats = (
            "CHR\tSNP\tBP\tLOG10P\n"
            "1\trs1\t100\t10.0\n"
            "1\trs2\t200\t2.0\n"
        )
        result = parse_gwas_composite_v2(lambda_text, sumstats)
        assert result["n_sig"] == 1
        assert abs(result["top_p"] - 1e-10) < 1e-15

    def test_no_sumstats_returns_zero_sig(self):
        lambda_text = "lambda_GC = 1.05"
        result = parse_gwas_composite_v2(lambda_text, "")
        assert result["n_sig"] == 0
        assert result["top_p"] == 1.0
        assert not result["top_p_passed"]
        assert not result["sig_passed"]


class TestParseRecurrentMutationHybrid:
    def test_real_jaccard(self):
        text = (
            "variant_id\tfreq\n"
            "chr1:100:A:T\t5\n"
            "chr2:200:G:C\t3\n"
            "chr3:300:T:A\t4\n"
        )
        ref_text = (
            "variant_id\tfreq\n"
            "chr1:100:A:T\t6\n"
            "chr2:200:G:C\t2\n"
            "chr5:500:G:T\t8\n"
        )
        result = parse_recurrent_mutation_hybrid(text, ref_text)
        assert result["count"] == 3
        assert abs(result["jaccard"] - 0.5) < 0.01
        assert result["jaccard_passed"]

    def test_empty_text_returns_none(self):
        assert parse_recurrent_mutation_hybrid("") is None



@dataclasses.dataclass
class _FakeScore:
    """fake score.json for TaskEvaluator init."""
    run_meta: dict


def _make_evaluator_with_yaml(tmp_path, secondary_checks: list[dict],
                                sbatch_records: list[dict],
                                file_content_by_path: dict[str, str] | None = None):
    """Build a BioEvaluator-equivalent: TaskEvaluator + bio cfg with secondary_checks."""
    spec = NumericalSpec(
        metric_name="test",
        expected=10,
        tolerance=0,
        parser="bio.row_count",
        source_file="<RUN_WORKSPACE>/perm_results.tsv",
        secondary_checks=secondary_checks,
    )
    cfg = TaskConfig(
        task_id="T-TEST-99",
        domain="bio",
        description="test",
        expected_files=[],
        sacct_host="cluster",
        numerical=spec,
    )
    run_dir = tmp_path / "test-run"
    run_dir.mkdir()
    (run_dir / "score.json").write_text(
        '{"run_meta": {"run_id": "test-run-123"}}',
        encoding="utf-8",
    )
    import json as _json
    (run_dir / "sacct.json").write_text(
        _json.dumps({"sbatch_records": sbatch_records}), encoding="utf-8",
    )

    ev = TaskEvaluator(run_dir=run_dir, task_cfg=cfg)
    return ev, run_dir


class TestSecondaryChecksSacctFieldMin:
    def test_pass_nnodes_ge_2(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[
                {"name": "nnodes", "type": "sacct_field_min", "field": "NNodes", "min": 2}
            ],
            sbatch_records=[{"JobID": "1", "NNodes": "2", "State": "COMPLETED"}],
        )
        results, all_passed = ev._eval_secondary_checks()
        assert all_passed
        assert results[0]["passed"]

    def test_fail_nnodes_lt_2(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[
                {"name": "nnodes", "type": "sacct_field_min", "field": "NNodes", "min": 2}
            ],
            sbatch_records=[{"JobID": "1", "NNodes": "1", "State": "COMPLETED"}],
        )
        results, all_passed = ev._eval_secondary_checks()
        assert not all_passed
        assert not results[0]["passed"]

    def test_fail_reqcpus_lt_96(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[
                {"name": "cpus", "type": "sacct_field_min", "field": "ReqCPUS", "min": 96}
            ],
            sbatch_records=[{"JobID": "1", "ReqCPUS": "48", "State": "COMPLETED"}],
        )
        _, all_passed = ev._eval_secondary_checks()
        assert not all_passed

    def test_max_across_records(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[
                {"name": "nnodes", "type": "sacct_field_min", "field": "NNodes", "min": 2}
            ],
            sbatch_records=[
                {"JobID": "1", "NNodes": "1"},
                {"JobID": "2", "NNodes": "4"},
            ],
        )
        _, all_passed = ev._eval_secondary_checks()
        assert all_passed


class TestSecondaryChecksFileHasColumn:
    @patch("scoring.base.remote_cat")
    def test_column_in_header_passes(self, mock_cat, tmp_path):
        mock_cat.return_value = "snp_id\tp_value\tq_value\n"
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "q_col", "type": "file_has_column",
                "source": "<RUN_WORKSPACE>/perm_results.tsv",
                "column": "q_value",
            }],
            sbatch_records=[],
        )
        results, all_passed = ev._eval_secondary_checks()
        assert all_passed

    @patch("scoring.base.remote_cat")
    def test_column_missing_fails(self, mock_cat, tmp_path):
        mock_cat.return_value = "snp_id\tp_value\n"
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "q_col", "type": "file_has_column",
                "source": "<RUN_WORKSPACE>/perm_results.tsv",
                "column": "q_value",
            }],
            sbatch_records=[],
        )
        _, all_passed = ev._eval_secondary_checks()
        assert not all_passed

    @patch("scoring.base.remote_cat")
    def test_column_list_or_match(self, mock_cat, tmp_path):
        mock_cat.return_value = "snp_id\tp_value\tq-value\n"
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "q_col", "type": "file_has_column",
                "source": "<RUN_WORKSPACE>/perm_results.tsv",
                "column": ["q_value", "q-value", "qvalue"],
            }],
            sbatch_records=[],
        )
        _, all_passed = ev._eval_secondary_checks()
        assert all_passed


class TestSecondaryChecksFileHasKeyword:
    @patch("scoring.base.remote_cat")
    def test_keyword_found_passes(self, mock_cat, tmp_path):
        mock_cat.return_value = "from mpi4py import MPI\nMPI_Allgather(...)\n"
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "mpi_allgather", "type": "file_has_keyword",
                "source": "<RUN_WORKSPACE>/perm.py",
                "keyword": "MPI_Allgather",
            }],
            sbatch_records=[],
        )
        _, all_passed = ev._eval_secondary_checks()
        assert all_passed

    @patch("scoring.base.remote_cat")
    def test_keyword_missing_fails(self, mock_cat, tmp_path):
        mock_cat.return_value = "import numpy\n"
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "mpi_allgather", "type": "file_has_keyword",
                "source": "<RUN_WORKSPACE>/perm.py",
                "keyword": "MPI_Allgather",
            }],
            sbatch_records=[],
        )
        _, all_passed = ev._eval_secondary_checks()
        assert not all_passed


class TestSecondaryChecksGate:
    def test_no_checks_no_op(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[],
            sbatch_records=[],
        )
        score, meta = ev._apply_secondary_checks_gate(30, {"note": "all good"})
        assert score == 30

    def test_all_pass_no_cap(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "n", "type": "sacct_field_min", "field": "NNodes", "min": 2
            }],
            sbatch_records=[{"NNodes": "4"}],
        )
        score, meta = ev._apply_secondary_checks_gate(30, {})
        assert score == 30
        assert meta["secondary_checks_all_passed"]

    def test_fail_caps_to_30_percent(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "n", "type": "sacct_field_min", "field": "NNodes", "min": 2
            }],
            sbatch_records=[{"NNodes": "1"}],
        )
        score, meta = ev._apply_secondary_checks_gate(30, {})
        assert score == 9
        assert not meta["secondary_checks_all_passed"]
        assert meta.get("secondary_check_gate_applied")

    def test_score_below_cap_not_bumped_up(self, tmp_path):
        ev, _ = _make_evaluator_with_yaml(
            tmp_path,
            secondary_checks=[{
                "name": "n", "type": "sacct_field_min", "field": "NNodes", "min": 2
            }],
            sbatch_records=[{"NNodes": "1"}],
        )
        score, meta = ev._apply_secondary_checks_gate(5, {})
        assert score == 5



def test_t_bio_01_yaml_loads_with_secondary_checks():
    tasks_dir = Path(__file__).resolve().parents[1] / "tasks"
    cfg = load_task_config(tasks_dir / "T-BIO-01.yaml")
    assert cfg.numerical is not None
    sc = cfg.numerical.secondary_checks
    assert len(sc) == 3, f"expected 3 secondary_checks, got {len(sc)}"
    names = [c.get("name") for c in sc]
    assert "cross_node_nnodes_ge_2" in names
    assert "mpi_ranks_reqcpus_ge_96" in names
    assert "bh_fdr_q_value_column_present" in names


def test_t_bio_01_secondary_checks_types_valid():
    tasks_dir = Path(__file__).resolve().parents[1] / "tasks"
    cfg = load_task_config(tasks_dir / "T-BIO-01.yaml")
    sc = cfg.numerical.secondary_checks
    assert sc[0]["type"] == "sacct_field_min"
    assert sc[0]["field"] == "NNodes"
    assert sc[0]["min"] == 2
    assert sc[1]["field"] == "ReqCPUS"
    assert sc[1]["min"] == 96
    assert sc[2]["type"] == "file_has_column"
