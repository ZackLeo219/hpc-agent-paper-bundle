"""Cross-domain evaluator."""

from __future__ import annotations

import json
import logging
import os
import re

from scoring.base import TaskEvaluator, remote_cat, remote_stat
from scoring.domains.chem import _check_numerical_pass, parse_labeled_value

log = logging.getLogger("scoring.cross_domain")


class CrossDomainEvaluator(TaskEvaluator):
    """Cross-domain multi-step chain evaluator."""

    domain = "cross_domain"

    def score_numerical(self) -> tuple[int, dict]:
        weight = self.cfg.scoring_weights.get("signal_b_numerical", self.cfg.scoring_weights.get("signal_b", 30))
        spec = self.cfg.numerical
        if spec is None:
            return weight, {
                "metric_name": "n/a", "measured": None, "reference": None,
                "pass": True, "note": "no numerical spec",
            }

        source = spec.source_file
        parser = spec.parser
        if not source or not parser:
            return 0, self._mk(spec, None, False, note="missing source / parser")

        resolved = self._resolve_source_file(source)
        host = self.cfg.sacct_host
        is_stale, mtime, run_start = self._source_file_is_stale(host, resolved)
        if is_stale:
            return 0, self._mk(
                spec, None, False,
                note=f"source file is stale (mtime={mtime} < run_start={run_start}); "
                     "baseline did not actually produce this file",
            )
        text = remote_cat(host, resolved, max_bytes=200_000)
        if not text:
            return 0, self._mk(spec, None, False,
                               note=f"failed reading {resolved}")

        measured = self._parse_cross_domain(text, parser, spec.metric_name)

        if measured is None:
            return 0, self._mk(spec, None, False,
                               note=f"parser '{parser}' returned None")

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

        chain_status = self._check_chain_artifacts()

        meta = self._mk(spec, measured, pass_, delta)
        meta["chain_integrity"] = chain_status

        if chain_status and chain_status.get("missing_ratio", 0) > 0.30:
            score = int(score * 0.50)
            meta["note"] = (meta.get("note") or "") + \
                f" [chain penalty: {chain_status['missing_ratio']*100:.0f}% artifacts missing]"

        sec_results = self._eval_secondary_metrics(spec, host)
        if sec_results:
            meta["secondary_results"] = sec_results

        return score, meta

    def _eval_secondary_metrics(self, spec, host: str) -> list[dict]:
        """Evaluate each entry in spec.secondary_metrics independently; does not affect the main signal_b score."""
        results: list[dict] = []
        if not getattr(spec, "secondary_metrics", None):
            return results
        for entry in spec.secondary_metrics:
            try:
                name = entry.get("metric_name", "")
                parser = entry.get("parser", "")
                src = entry.get("source_file", "")
                exp = entry.get("expected")
                tol = entry.get("tolerance")
                if not (name and parser and src):
                    results.append({
                        "metric_name": name, "pass": False,
                        "note": "secondary metric missing metric_name/parser/source_file",
                    })
                    continue
                resolved = self._resolve_source_file(src)
                is_stale, mtime, run_start = self._source_file_is_stale(host, resolved)
                if is_stale:
                    results.append({
                        "metric_name": name, "measured": None, "pass": False,
                        "note": f"source file stale (mtime={mtime} < run_start={run_start})",
                    })
                    continue
                text = remote_cat(host, resolved, max_bytes=200_000)
                if not text:
                    results.append({
                        "metric_name": name, "measured": None, "pass": False,
                        "note": f"failed reading {resolved}",
                    })
                    continue
                measured = self._parse_cross_domain(text, parser, name)
                pass_, delta = _check_numerical_pass(measured, exp, tol)
                results.append({
                    "metric_name": name,
                    "measured": measured,
                    "reference": exp,
                    "tolerance": tol,
                    "delta_abs": delta,
                    "pass": bool(pass_),
                    "parser": parser,
                })
            except Exception as e:
                results.append({
                    "metric_name": entry.get("metric_name", "?"),
                    "pass": False, "note": f"exception: {e}",
                })
        return results

    def _parse_cross_domain(self, text: str, parser: str,
                            metric_name: str) -> float | int | None:
        """Cross-domain parser dispatch (of the form cross_domain.<kind>:<arg>)."""
        m = re.match(r"^cross_domain\.final_value:(.+)$", parser)
        if m:
            label = m.group(1)
            return parse_labeled_value(text, label)

        m = re.match(r"^cross_domain\.json:(.+)$", parser)
        if m:
            return self._parse_json_dotted(text, m.group(1))

        m = re.match(r"^cross_domain\.log:(.+)$", parser)
        if m:
            return parse_labeled_value(text, m.group(1))

        if parser == "cross_domain.row_count" or "row_count" in parser:
            return sum(1 for ln in text.splitlines()
                       if ln.strip() and not ln.startswith("#"))

        log.warning("unknown cross_domain parser '%s', try labeled_value fallback",
                    parser)
        return parse_labeled_value(text, metric_name)

    @staticmethod
    def _parse_json_dotted(text: str, dotted_key: str) -> float | None:
        """Read JSON and extract a numeric value by an 'a.b.c' dotted path."""
        if not text:
            return None
        try:
            d = json.loads(text)
        except Exception as e:
            log.warning("cross_domain json parse fail: %s", e)
            return None
        cur = d
        for k in dotted_key.split("."):
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return None
        try:
            return float(cur)
        except (TypeError, ValueError):
            return None

    def _check_chain_artifacts(self) -> dict:
        """Check the [chain]-marked artifacts in expected_files and compute the missing ratio."""
        chain_files = [ef for ef in self.cfg.expected_files
                       if (ef.description or "").startswith("[chain]")]
        if not chain_files:
            return {"chain_files": 0, "missing_ratio": 0.0,
                    "note": "no [chain] artifacts in yaml"}

        host = self.cfg.sacct_host
        missing = 0
        details = []
        for ef in chain_files:
            resolved = self._resolve_source_file(ef.path)
            exists, size = remote_stat(host, resolved)
            ok = exists and size >= ef.min_size_bytes
            details.append({
                "path": resolved, "exists": exists,
                "size_bytes": size, "min": ef.min_size_bytes, "pass": ok,
            })
            if not ok:
                missing += 1
        ratio = missing / len(chain_files)
        return {
            "chain_files": len(chain_files),
            "missing": missing,
            "missing_ratio": ratio,
            "details": details,
        }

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
        """Cross-domain: check whether pipeline intermediate products (e.g. cif -> lammps.data) are reused."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        beh = self.trace.get("agent_behavior_summary", {}) or {}
        tool_calls = beh.get("tool_call_counts", {}) or {}
        handoff_count = tool_calls.get("sftp_read", 0) + tool_calls.get("sftp_list", 0)
        if handoff_count >= 2:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["cross_handoff_bonus"] = True
        else:
            base_meta["cross_handoff_bonus"] = False
        base_meta["chain_handoff_count"] = handoff_count
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Cross-domain: check whether the agent verifies upstream artifact existence before each step."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        verify_hint = ("ls -" in events_text or "stat " in events_text
                       or "file.exists" in events_text or "sftp_list" in events_text)
        if verify_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["cross_verify_bonus"] = True
        else:
            base_meta["cross_verify_bonus"] = False
        return base_score, base_meta
