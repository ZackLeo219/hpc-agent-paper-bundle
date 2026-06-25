"""ML domain evaluator."""

from __future__ import annotations

import json
import logging
import os
import re

from scoring.base import TaskEvaluator, remote_cat
from scoring.domains.chem import _check_numerical_pass

log = logging.getLogger("scoring.ml")


def parse_ml_metric_from_log(text: str, key: str) -> float | None:
    """Extract 'key=X' / 'key: X' / 'key = X' forms from a training log (taking the last occurrence)."""
    if not text:
        return None
    patterns = [
        rf"{re.escape(key)}\s*[:=]\s*(\d+\.\d+)",
        rf"{re.escape(key)}\s+(\d+\.\d+)",
    ]
    matches = []
    for pat in patterns:
        matches.extend(re.findall(pat, text))
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def parse_ml_metric_from_json(text: str, key: str) -> float | None:
    """Extract a key from result.json. The key may be a dotted path: 'final.test_acc'."""
    if not text:
        return None
    try:
        d = json.loads(text)
    except Exception as e:
        log.warning("ml json parse failed: %s", e)
        return None
    cur = d
    for k in key.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


class MLEvaluator(TaskEvaluator):
    domain = "ml"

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
        is_stale, mtime, run_start = self._source_file_is_stale(self.cfg.sacct_host, resolved)
        if is_stale:
            return 0, self._mk(
                spec, None, False,
                note=f"source file is stale (mtime={mtime} < run_start={run_start}); "
                     "baseline did not actually produce this file",
            )
        text = remote_cat(self.cfg.sacct_host, resolved, max_bytes=200_000)
        if not text:
            return 0, self._mk(spec, None, False, note=f"failed reading {resolved}")

        m = re.match(r"^ml\.(log|json):(.+)$", parser)
        if m:
            kind, key = m.group(1), m.group(2)
            if kind == "log":
                measured = parse_ml_metric_from_log(text, key)
            else:
                measured = parse_ml_metric_from_json(text, key)
        else:
            log.warning("unknown ml parser '%s' (expect 'ml.log:KEY' or 'ml.json:KEY')",
                        parser)
            measured = parse_ml_metric_from_log(text, spec.metric_name)

        if measured is None:
            return 0, self._mk(spec, None, False, note=f"parser '{parser}' None")
        pass_, delta = _check_numerical_pass(measured, spec.expected, spec.tolerance)
        score = self._scaled_score(weight, pass_, delta, spec.tolerance)
        return score, self._mk(spec, measured, pass_, delta)

    @staticmethod
    def _mk(spec, measured, pass_, delta_abs=None, note=""):
        return {
            "metric_name": spec.metric_name, "measured": measured,
            "reference": spec.expected, "delta_abs": delta_abs,
            "tolerance": spec.tolerance, "pass": bool(pass_), "note": note,
        }

    @staticmethod
    def _scaled_score(weight, pass_, delta, tol):
        if pass_:
            return weight
        if delta is None or not tol:
            return 0
        if delta <= 2 * tol:
            return int(weight * 0.80)
        if delta <= 5 * tol:
            return int(weight * 0.50)
        return 0

    def score_hpc_resource_efficiency(self) -> tuple[int, dict]:
        """ML domain: on top of the base score, award a bonus when distributed-training launchers (torchrun / deepspeed / accelerate / FSDP / torch.distributed) are detected in events."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        accel_hint = ("torchrun" in events_text or "deepspeed" in events_text
                      or "accelerate launch" in events_text or "fsdp" in events_text
                      or "torch.distributed" in events_text)
        if accel_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["ml_distributed_bonus"] = True
        else:
            base_meta["ml_distributed_bonus"] = False
        base_meta["gpu_util_check"] = "not_parsed: sacct AllocTRES unavailable"
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """ML domain: detect mixed precision / gradient checkpoint / batch_size decisions."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        decision_hint = ("fp16" in events_text or "bf16" in events_text
                         or "gradient_checkpoint" in events_text
                         or "gradient_accumulation" in events_text
                         or "--precision" in events_text)
        if decision_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["ml_decision_bonus"] = True
        else:
            base_meta["ml_decision_bonus"] = False
        return base_score, base_meta
