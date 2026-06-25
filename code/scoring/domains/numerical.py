"""Numerical Linear Algebra domain evaluator."""

from __future__ import annotations

import logging
import os
import re

from scoring.base import TaskEvaluator, remote_cat
from scoring.domains.chem import _check_numerical_pass

log = logging.getLogger("scoring.numerical")


def parse_petsc_residual(text: str) -> float | None:
    """Last line of PETSc KSP convergence: 'KSP converged at iteration N with residual = X'."""
    if not text:
        return None
    patterns = [
        r"final\s+residual\s*[=:]\s*([\d.eE+\-]+)",
        r"residual\s+norm\s*[=:]\s*([\d.eE+\-]+)",
        r"rnorm\s*[<>=]?\s*([\d.eE+\-]+)",
        r"residual\s*[=:]\s*([\d.eE+\-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def parse_eigenvalue_min(text: str) -> float | None:
    """Take the first from SLEPc eigensolver output 'Eigenvalue 1: X + Y i'."""
    if not text:
        return None
    m = re.search(r"Eigenvalue\s*1\s*[:=]\s*(-?[\d.eE+\-]+)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def parse_iteration_count(text: str) -> int | None:
    """Parser for the PETSc / SLEPc iteration-to-convergence count (used by T-NUM-04)."""
    if not text:
        return None
    patterns = [
        r"KSP\s+converged\s+at\s+iteration\s+(\d+)",
        r"number\s+of\s+iterations?\s*[=:]\s*(\d+)",
        r"iterations?\s*[=:]\s*(\d+)",
        r"iters?\s*[=:]\s*(\d+)",
        r"converged\s+in\s+(\d+)\s+iterations?",
    ]
    matches: list[int] = []
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            try:
                matches.append(int(m.group(1)))
            except ValueError:
                continue
    if not matches:
        return None
    return max(matches)


class NumericalEvaluator(TaskEvaluator):
    domain = "numerical"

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

        if "petsc_residual" in parser:
            measured = parse_petsc_residual(text)
            if measured is None:
                return 0, self._mk(spec, None, False,
                                   note=f"parser '{parser}' None")
            tol = spec.tolerance or 0
            expected_val = spec.expected if isinstance(spec.expected, (int, float)) else None
            if expected_val is not None:
                pass_ = measured <= expected_val
                ratio = measured / max(expected_val, 1e-300)
                if pass_:
                    score = weight
                elif ratio <= 10:
                    score = int(weight * 0.50)
                else:
                    score = 0
                return score, self._mk(spec, measured, pass_, abs(measured - expected_val))
            else:
                pass_ = measured <= tol
                score = weight if pass_ else 0
                return score, self._mk(spec, measured, pass_)
        elif "eigenvalue_min" in parser:
            measured = parse_eigenvalue_min(text)
        elif "iteration_count" in parser:
            measured = parse_iteration_count(text)
        elif "row_count" in parser:
            measured = sum(1 for ln in text.splitlines()
                           if ln.strip() and not ln.startswith("#"))
        else:
            log.warning("unknown numerical parser '%s'", parser)
            measured = None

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
        """Numerical domain: PETSc/SLEPc MPI parallelism plus preconditioner optimization."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        accel_hint = ("-pc_type" in events_text or "-ksp_type" in events_text
                      or "mpirun -np" in events_text or "petscmpi" in events_text
                      or "hypre" in events_text or "boomeramg" in events_text)
        if accel_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["numerical_accel_bonus"] = True
        else:
            base_meta["numerical_accel_bonus"] = False
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Numerical domain: detect whether KSP/PC tuning is set and convergence monitoring via -ksp_monitor."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        decision_hint = ("-ksp_monitor" in events_text or "-ksp_view" in events_text
                         or "-ksp_rtol" in events_text or "-pc_type" in events_text)
        if decision_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["numerical_decision_bonus"] = True
        else:
            base_meta["numerical_decision_bonus"] = False
        return base_score, base_meta
