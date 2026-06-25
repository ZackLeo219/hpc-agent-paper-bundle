"""Physics / CFD domain evaluator."""

from __future__ import annotations

import csv
import io
import logging
import os
import re

from scoring.base import TaskEvaluator, remote_cat
from scoring.domains.chem import _check_numerical_pass, parse_labeled_value

log = logging.getLogger("scoring.physics")


def parse_openfoam_center_line_u(text: str, target_y: float = 0.5,
                                  y_col: str = "y", u_col: str = "U_x") -> float | None:
    """Read the sampled centerline csv (with header) and interpolate U_x at y ≈ target_y."""
    if not text:
        return None
    try:
        first_line = text.splitlines()[0] if text else ""
        sep = "," if "," in first_line else None
        reader = csv.DictReader(io.StringIO(text), delimiter=sep) if sep else None

        if reader and reader.fieldnames:
            rows = list(reader)
            ys, us = [], []
            for row in rows:
                try:
                    ys.append(float(row[y_col]))
                    us.append(float(row[u_col]))
                except (KeyError, ValueError):
                    continue
            if not ys:
                return None
            best_i = min(range(len(ys)), key=lambda i: abs(ys[i] - target_y))
            return us[best_i]
        else:
            ys, us = [], []
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.split()
                try:
                    ys.append(float(parts[0]))
                    us.append(float(parts[1]))
                except (ValueError, IndexError):
                    continue
            if not ys:
                return None
            best_i = min(range(len(ys)), key=lambda i: abs(ys[i] - target_y))
            return us[best_i]
    except Exception as e:
        log.warning("openfoam centerline parse failed: %s", e)
        return None


def parse_openfoam_u_max(text: str, u_col: str = "U_x") -> float | None:
    """Extract max(|U_x|) from the sampled velocity file."""
    if not text:
        return None
    try:
        first_line = text.splitlines()[0] if text else ""
        sep = "," if "," in first_line else None
        reader = csv.DictReader(io.StringIO(text), delimiter=sep) if sep else None
        if reader and reader.fieldnames:
            rows = list(reader)
            vals = []
            for row in rows:
                try:
                    vals.append(abs(float(row[u_col])))
                except (KeyError, ValueError):
                    continue
            if not vals:
                return None
            return max(vals)
        else:
            vals = []
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.split()
                try:
                    vals.append(abs(float(parts[1])))
                except (ValueError, IndexError):
                    continue
            if not vals:
                return None
            return max(vals)
    except Exception as e:
        log.warning("openfoam u_max parse failed: %s", e)
        return None


def parse_friction_factor(text: str) -> float | None:
    """Extract 'f = 0.064' or a bare number line from friction_factor.txt."""
    if not text:
        return None
    m = re.search(r"(?:f|friction[_ ]factor)\s*=\s*(\d+\.?\d*)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = re.search(r"(\d+\.\d+)", ln)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


class PhysicsEvaluator(TaskEvaluator):
    domain = "physics"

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
            return 0, self._mk(spec, None, False, note="missing source_file / parser")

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
            return 0, self._mk(spec, None, False, note=f"failed reading {resolved}")

        if "openfoam_center_line_u" in parser:
            measured = parse_openfoam_center_line_u(text)
        elif "openfoam_u_max" in parser:
            measured = parse_openfoam_u_max(text)
        elif "friction_factor" in parser:
            measured = parse_friction_factor(text)
        elif "pk_at_k_extract" in parser:
            measured = parse_labeled_value(text, "P_at_k_0.1")
        elif "gromacs_final_rmsd" in parser:
            measured = parse_labeled_value(text, "final_rmsd_nm")
        elif "plaquette_avg_extract" in parser:
            measured = parse_labeled_value(text, "avg")
            if measured is None:
                measured = parse_labeled_value(text, "plaquette_avg")
        elif "growth_rate_extract" in parser:
            measured = parse_labeled_value(text, "gamma_over_omega_pe")
        elif "naca_cl_extract" in parser:
            measured = parse_labeled_value(text, "Cl")
            if measured is None:
                measured = parse_labeled_value(text, "Cd")
        else:
            log.warning("unknown physics parser '%s'", parser)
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
        """Physics domain: OpenFOAM decomposePar / GROMACS GPU acceleration."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        accel_hint = ("decomposepar" in events_text or "-decompose" in events_text
                      or "mpirun -np" in events_text or "gmx mdrun -nb gpu" in events_text
                      or "gpu_id" in events_text or "openmp_threads" in events_text)
        if accel_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["physics_accel_bonus"] = True
        else:
            base_meta["physics_accel_bonus"] = False
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Physics domain: OpenFOAM solver/scheme / GROMACS thermostat decisions."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        decision_hint = ("simplefoam" in events_text or "pimplefoam" in events_text
                         or "icofoam" in events_text or "v-rep" in events_text
                         or "tcoupl" in events_text or "pcoupl" in events_text)
        if decision_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["physics_decision_bonus"] = True
        else:
            base_meta["physics_decision_bonus"] = False
        return base_score, base_meta
