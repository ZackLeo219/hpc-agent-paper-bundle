"""Data Engineering domain evaluator."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import subprocess

from scoring.base import TaskEvaluator, remote_cat
from scoring.domains.chem import _check_numerical_pass

log = logging.getLogger("scoring.data")


def remote_wc_l(host: str, path: str, timeout_s: int = 10) -> int | None:
    """Remote wc -l (friendly to large files; does not cat the whole file)."""
    cmd = ["ssh", "-o", f"ConnectTimeout={timeout_s}",
           "-o", "BatchMode=yes", host, f"wc -l '{path}' 2>/dev/null"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=timeout_s + 5)
        if result.returncode != 0:
            return None
        out = result.stdout.strip().split()
        if not out:
            return None
        return int(out[0])
    except Exception as e:
        log.warning("remote_wc_l failed: %s", e)
        return None


def remote_md5(host: str, path: str, timeout_s: int = 60) -> str | None:
    """Remote md5sum; works for large files."""
    cmd = ["ssh", "-o", f"ConnectTimeout={timeout_s}",
           "-o", "BatchMode=yes", host, f"md5sum '{path}' 2>/dev/null"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=timeout_s + 5)
        if result.returncode != 0:
            return None
        out = result.stdout.strip().split()
        if not out:
            return None
        return out[0]
    except Exception as e:
        log.warning("remote_md5 failed: %s", e)
        return None


class DataEngineeringEvaluator(TaskEvaluator):
    domain = "data"

    def score_numerical(self) -> tuple[int, dict]:
        weight = self.cfg.scoring_weights.get("signal_b_numerical", self.cfg.scoring_weights.get("signal_b", 30))
        spec = self.cfg.numerical
        if spec is None:
            return weight, {"metric_name": "n/a", "pass": True,
                            "measured": None, "reference": None,
                            "note": "no numerical spec"}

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

        if "row_count" in parser:
            measured = remote_wc_l(host, resolved)
        elif "md5_match" in parser:
            measured_md5 = remote_md5(host, resolved)
            if measured_md5 is None:
                return 0, self._mk(spec, None, False,
                                   note=f"md5sum failed for {resolved}")
            expected_md5 = spec.expected
            if not isinstance(expected_md5, str):
                return 0, self._mk(spec, measured_md5, False,
                                   note="expected should be md5 hex string")
            pass_ = measured_md5.lower() == expected_md5.lower()
            score = weight if pass_ else 0
            return score, self._mk(spec, measured_md5, pass_, 0 if pass_ else None)
        elif "json_field" in parser:
            text = remote_cat(host, resolved, max_bytes=100_000)
            if not text:
                return 0, self._mk(spec, None, False, note=f"empty {resolved}")
            try:
                d = json.loads(text)
                if ":" in parser:
                    key = parser.split(":", 1)[1]
                    cur = d
                    for k in key.split("."):
                        cur = cur[k]
                    measured = float(cur)
                else:
                    return 0, self._mk(spec, None, False,
                                       note="json_field parser need :KEY")
            except Exception as e:
                return 0, self._mk(spec, None, False, note=f"json parse fail: {e}")
        elif "top_n_words_match" in parser:
            text = remote_cat(host, resolved, max_bytes=200_000)
            if not text:
                return 0, self._mk(spec, None, False, note=f"empty {resolved}")
            tail = parser.split(":", 1)[1] if ":" in parser else "10:the,of,and"
            try:
                n_str, expected_words_str = tail.split(":", 1)
                n = int(n_str)
                expected_words = {w.strip().lower() for w in expected_words_str.split(",")}
            except Exception:
                n, expected_words = 10, {"the", "of", "and"}

            top_words = []
            for ln in text.splitlines()[:n]:
                ln = ln.strip()
                if not ln:
                    continue
                w = ln.split()[0].lower() if ln.split() else ""
                if w:
                    top_words.append(w)
            hits = sum(1 for w in top_words if w in expected_words)
            ratio = hits / max(1, len(expected_words))
            pass_ = ratio >= 0.8
            score = weight if pass_ else int(weight * ratio)
            return score, self._mk(spec, hits, pass_,
                                    delta_abs=None,
                                    note=f"matched {hits}/{len(expected_words)} top words")
        else:
            log.warning("unknown data parser '%s'", parser)
            return 0, self._mk(spec, None, False, note=f"unknown parser {parser}")

        if measured is None:
            return 0, self._mk(spec, None, False, note=f"parser '{parser}' None")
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
        return score, self._mk(spec, measured, pass_, delta)

    @staticmethod
    def _mk(spec, measured, pass_, delta_abs=None, note=""):
        return {
            "metric_name": spec.metric_name, "measured": measured,
            "reference": spec.expected, "delta_abs": delta_abs,
            "tolerance": spec.tolerance, "pass": bool(pass_), "note": note,
        }

    def score_hpc_resource_efficiency(self) -> tuple[int, dict]:
        """Data domain: Spark dynamic allocation / Dask cluster, memory/disk spillover optimization."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        accel_hint = ("dynamicallocation" in events_text or "spark.executor" in events_text
                      or "dask.distributed" in events_text or "--num-executors" in events_text
                      or "spill" in events_text)
        if accel_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["data_accel_bonus"] = True
        else:
            base_meta["data_accel_bonus"] = False
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Data domain: detect Spark partition tuning / shuffle file decisions."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        decision_hint = ("repartition" in events_text or "coalesce" in events_text
                         or "shuffle.partitions" in events_text
                         or "broadcast" in events_text or "cache()" in events_text)
        if decision_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["data_decision_bonus"] = True
        else:
            base_meta["data_decision_bonus"] = False
        return base_score, base_meta
