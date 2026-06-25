"""Bio domain evaluator."""

from __future__ import annotations

import csv
import io
import logging
import os
import re

from scoring.base import TaskEvaluator, remote_cat
from scoring.domains.chem import _check_numerical_pass, parse_labeled_value

log = logging.getLogger("scoring.bio")


def parse_plink2_pca_eigenvec_rows(text: str) -> int | None:
    """PLINK2 .eigenvec: the first line is a header (#FID IID PC1 PC2 ...) and each remaining line is one sample."""
    if not text:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    data_lines = [ln for ln in lines if not ln.startswith("#")]
    return len(data_lines)


def parse_star_uniquely_mapped_pct(text: str) -> float | None:
    """Extract the number from the 'Uniquely mapped reads % | 75.34%' line in STAR Log.final.out."""
    if not text:
        return None
    m = re.search(r"Uniquely mapped reads\s*%\s*\|\s*(\d+\.?\d*)\s*%?", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def parse_regenie_lambda_gc(text: str) -> float | None:
    """Extract λ_GC (genomic inflation) from a regenie / plink2 summary."""
    if not text:
        return None
    for pat in [
        r"lambda_GC\s*=\s*(\d+\.?\d*)",
        r"λ_?GC\s*=\s*(\d+\.?\d*)",
        r"genomic inflation\s+(?:factor)?\s*=?\s*(\d+\.?\d*)",
        r"^lambda\s*=\s*(\d+\.?\d*)",
    ]:
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def parse_deseq2_de_count(text: str, fdr_col: str = "padj",
                          fdr_threshold: float = 0.05) -> int | None:
    """DESeq2 output TSV (with header): count the number of gene rows with FDR < threshold."""
    if not text:
        return None
    try:
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        if fdr_col not in (reader.fieldnames or []):
            for cand in ("padj", "FDR", "p_adjust", "adj.P.Val"):
                if cand in (reader.fieldnames or []):
                    fdr_col = cand
                    break
            else:
                return None
        count = 0
        for row in reader:
            v = row.get(fdr_col, "").strip()
            if not v or v == "NA":
                continue
            try:
                if float(v) < fdr_threshold:
                    count += 1
            except ValueError:
                continue
        return count
    except Exception as e:
        log.warning("DESeq2 parse failed: %s", e)
        return None




def _extract_id_set_from_tsv(text: str, id_col_candidates: tuple[str, ...] = (
    "gene_id", "geneid", "gene", "GeneID", "Gene", "Symbol", "symbol",
    "ensembl_gene_id", "id", "ID",
)) -> set[str]:
    """Extract the set of non-empty IDs from the ID column of TSV/CSV text."""
    if not text:
        return set()
    for delim in ("\t", ","):
        try:
            f = io.StringIO(text)
            reader = csv.DictReader(
                (ln for ln in f if not ln.startswith("#")),
                delimiter=delim,
            )
            fields = reader.fieldnames or []
            if not fields:
                continue
            id_col = None
            for cand in id_col_candidates:
                if cand in fields:
                    id_col = cand
                    break
            if id_col is None:
                continue
            out = set()
            for row in reader:
                v = (row.get(id_col) or "").strip()
                if v and v != "NA":
                    out.add(v)
            if out:
                return out
        except Exception:
            continue
    return set()


def _jaccard(a: set[str], b: set[str]) -> float:
    """Symmetric Jaccard similarity = |A ∩ B| / |A ∪ B|. Empty union returns 0."""
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return 0.0
    return inter / union


def parse_deseq2_de_count_and_jaccard(text: str, ref_deg_text: str = "",
                                       fdr_col: str = "padj",
                                       fdr_threshold: float = 0.05) -> dict | None:
    """T-BIO-02 hybrid: DE count + Jaccard with reference DEG list."""
    count = parse_deseq2_de_count(text, fdr_col, fdr_threshold)
    if count is None:
        return None

    measured_ids: set[str] = set()
    try:
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        fields = reader.fieldnames or []
        fdr_real = fdr_col
        if fdr_real not in fields:
            for cand in ("padj", "FDR", "p_adjust", "adj.P.Val"):
                if cand in fields:
                    fdr_real = cand
                    break
            else:
                fdr_real = None
        gene_col = None
        for cand in ("gene_id", "geneid", "gene", "GeneID", "Gene", "Symbol",
                     "symbol", "ensembl_gene_id"):
            if cand in fields:
                gene_col = cand
                break
        if fdr_real and gene_col:
            for row in reader:
                v = (row.get(fdr_real) or "").strip()
                if not v or v == "NA":
                    continue
                try:
                    if float(v) < fdr_threshold:
                        gid = (row.get(gene_col) or "").strip()
                        if gid and gid != "NA":
                            measured_ids.add(gid)
                except ValueError:
                    continue
    except Exception as e:
        log.warning("DESeq2 measured-id extract failed: %s", e)

    ref_ids = _extract_id_set_from_tsv(ref_deg_text)

    jacc = _jaccard(measured_ids, ref_ids)

    return {
        "count": count,
        "jaccard": jacc,
        "count_sanity_passed": 400 <= count <= 600,
        "jaccard_passed": jacc >= 0.3,
        "n_measured_ids": len(measured_ids),
        "n_ref_ids": len(ref_ids),
    }


def parse_gwas_composite_v2(lambda_text: str, sumstats_text: str = "") -> dict | None:
    """T-BIO-03 composite: λ_GC primary + n_sig_snps + top_p secondary."""
    lam = parse_regenie_lambda_gc(lambda_text)
    if lam is None:
        return None

    n_sig = 0
    top_p = 1.0
    if sumstats_text:
        try:
            reader = csv.DictReader(io.StringIO(sumstats_text), delimiter="\t")
            fields = reader.fieldnames or []
            p_col = None
            for cand in ("P", "P_BOLT", "P-value", "Pvalue", "P_value", "pvalue",
                         "PVAL", "pval"):
                if cand in fields:
                    p_col = cand
                    break
            log10p_col = None
            if p_col is None:
                for cand in ("LOG10P", "log10p", "LOG10_P", "-LOG10P"):
                    if cand in fields:
                        log10p_col = cand
                        break
            if p_col is None and log10p_col is None:
                reader2 = csv.DictReader(io.StringIO(sumstats_text), delimiter=",")
                fields = reader2.fieldnames or []
                for cand in ("P", "P_BOLT", "P-value", "Pvalue"):
                    if cand in fields:
                        p_col = cand
                        reader = reader2
                        break
            if p_col is not None:
                for row in reader:
                    v = (row.get(p_col) or "").strip()
                    if not v or v == "NA":
                        continue
                    try:
                        p = float(v)
                        if p < top_p:
                            top_p = p
                        if p < 5e-8:
                            n_sig += 1
                    except ValueError:
                        continue
            elif log10p_col is not None:
                for row in reader:
                    v = (row.get(log10p_col) or "").strip()
                    if not v or v == "NA":
                        continue
                    try:
                        log10p = float(v)
                        p = 10 ** (-log10p)
                        if p < top_p:
                            top_p = p
                        if p < 5e-8:
                            n_sig += 1
                    except ValueError:
                        continue
        except Exception as e:
            log.warning("GWAS sumstats parse failed: %s", e)

    return {
        "lambda_gc": lam,
        "n_sig": n_sig,
        "top_p": top_p,
        "lambda_passed": 0.90 <= lam <= 1.10,
        "sig_passed": n_sig >= 1,
        "top_p_passed": top_p < 5e-8,
    }


def parse_recurrent_mutation_hybrid(text: str, ref_recurrent_text: str = "",
                                     min_freq: int = 2) -> dict | None:
    """T-BIO-04 hybrid: recurrent mutation count + Jaccard with reference recurrent list."""
    if not text:
        return None
    lines = [l for l in text.strip().split("\n") if l and not l.startswith("#")]
    count = max(0, len(lines) - 1)

    id_cands = (
        "variant_id", "VariantID", "Variant", "variant",
        "mutation_id", "MutationID", "Mutation", "mutation",
        "gene_id", "geneid", "Gene", "GeneID", "Symbol", "symbol",
        "ensembl_gene_id",
    )
    measured_ids = _extract_id_set_from_tsv(text, id_cands)
    ref_ids = _extract_id_set_from_tsv(ref_recurrent_text, id_cands)
    jacc = _jaccard(measured_ids, ref_ids)

    return {
        "count": count,
        "jaccard": jacc,
        "count_sanity_passed": 100 <= count <= 200,
        "jaccard_passed": jacc >= 0.3,
        "n_measured_ids": len(measured_ids),
        "n_ref_ids": len(ref_ids),
    }


class BioEvaluator(TaskEvaluator):
    """Bio domain evaluator; supports GWAS / RNA-Seq / DESeq2 / Cell Ranger metrics."""

    domain = "bio"

    def score_numerical(self) -> tuple[int, dict]:
        weight = self.cfg.scoring_weights.get("signal_b_numerical", self.cfg.scoring_weights.get("signal_b", 30))
        spec = self.cfg.numerical
        if spec is None:
            return weight, {
                "metric_name": "n/a", "measured": None, "reference": None,
                "pass": True, "note": "no numerical spec",
            }

        source = spec.source_file
        parser_name = spec.parser
        if not source or not parser_name:
            return 0, self._mk(spec, None, False,
                               note="missing source_file or parser in numerical spec")

        resolved = self._resolve_source_file(source)
        is_stale, mtime, run_start = self._source_file_is_stale(self.cfg.sacct_host, resolved)
        if is_stale:
            return 0, self._mk(
                spec, None, False,
                note=f"source file is stale (mtime={mtime} < run_start={run_start}); "
                     "baseline did not actually produce this file",
            )
        text = remote_cat(self.cfg.sacct_host, resolved, max_bytes=300_000)
        if not text:
            return 0, self._mk(spec, None, False,
                               note=f"failed to read remote {resolved}")

        measured: float | int | None = None
        if parser_name.startswith("ml.json:") or parser_name.startswith("ml.log:"):
            from scoring.domains.ml import (
                parse_ml_metric_from_log,
                parse_ml_metric_from_json,
            )
            kind, key = parser_name.split(":", 1)
            kind = kind.replace("ml.", "")
            if kind == "log":
                measured = parse_ml_metric_from_log(text, key)
            else:
                measured = parse_ml_metric_from_json(text, key)
        elif "plink2_pca_eigenvec_rows" in parser_name:
            measured = parse_plink2_pca_eigenvec_rows(text)
        elif "star_uniquely_mapped_pct" in parser_name:
            measured = parse_star_uniquely_mapped_pct(text)
        elif "regenie_lambda_gc" in parser_name:
            measured = parse_regenie_lambda_gc(text)
        elif "deseq2_de_count_and_jaccard" in parser_name:
            fdr_col, threshold = "padj", 0.05
            if ":" in parser_name:
                tail = parser_name.split(":", 1)[1]
                m = re.match(r"(\w+)\s*<\s*(\d+\.?\d*)", tail)
                if m:
                    fdr_col, threshold = m.group(1), float(m.group(2))
            measured = parse_deseq2_de_count(text, fdr_col, threshold)
        elif "gwas_composite_v2" in parser_name:
            measured = parse_regenie_lambda_gc(text)
        elif "recurrent_mutation_hybrid" in parser_name:
            measured = sum(1 for ln in text.splitlines()
                           if ln.strip() and not ln.startswith("#"))
        elif "deseq2_de_count" in parser_name:
            fdr_col, threshold = "padj", 0.05
            if ":" in parser_name:
                tail = parser_name.split(":", 1)[1]
                m = re.match(r"(\w+)\s*<\s*(\d+\.?\d*)", tail)
                if m:
                    fdr_col, threshold = m.group(1), float(m.group(2))
            measured = parse_deseq2_de_count(text, fdr_col, threshold)
        elif "row_count" in parser_name:
            measured = sum(1 for ln in text.splitlines()
                           if ln.strip() and not ln.startswith("#"))
        elif "multiqc_avg_q30" in parser_name:
            measured = parse_labeled_value(text, "avg_q30")
        elif "giab_snp_sensitivity" in parser_name:
            measured = parse_labeled_value(text, "snp_sensitivity")
        else:
            log.warning("unknown bio parser '%s', falling back to row_count", parser_name)
            measured = sum(1 for ln in text.splitlines()
                           if ln.strip() and not ln.startswith("#"))

        if measured is None:
            return 0, self._mk(spec, None, False,
                               note=f"parser '{parser_name}' returned None")

        pass_, delta = _check_numerical_pass(measured, spec.expected, spec.tolerance)
        if pass_:
            score = weight
        elif delta is not None and spec.tolerance:
            if delta <= 2 * spec.tolerance:
                score = int(weight * 0.80)
            elif delta <= 5 * spec.tolerance:
                score = int(weight * 0.50)
            else:
                score = 0
        else:
            score = 0

        meta = self._mk(spec, measured, pass_, delta)
        score, meta = self._apply_secondary_checks_gate(score, meta)
        return score, meta

    @staticmethod
    def _mk(spec, measured, pass_, delta_abs=None, note=""):
        return {
            "metric_name": spec.metric_name,
            "measured": measured,
            "reference": spec.expected,
            "delta_abs": delta_abs,
            "tolerance": spec.tolerance,
            "pass": bool(pass_),
            "note": note,
        }

    def score_hpc_resource_efficiency(self) -> tuple[int, dict]:
        """Bio domain: on top of the base score, detect reuse of a STAR index / GATK bundle."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        reuse_hint = ("/reference/" in events_text
                      or "star_index" in events_text
                      or "gatk_bundle" in events_text
                      or "starindex" in events_text)
        if reuse_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            bonus_score = min(base_score + 1, cap)
            base_meta["bio_reuse_bonus"] = True
            return bonus_score, base_meta
        base_meta["bio_reuse_bonus"] = False
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Bio domain: detect STAR --genomeLoad LoadAndKeep / GATK --tmp-dir (HPC-aware bio decisions)."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        bio_decision_keywords = ("genomeload", "loadandkeep", "--tmp-dir", "tmp_dir",
                                  "--threads", "plink2 --threads")
        hits = sum(1 for k in bio_decision_keywords if k in events_text)
        if hits >= 2:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["bio_decision_bonus"] = True
        else:
            base_meta["bio_decision_bonus"] = False
        return base_score, base_meta
