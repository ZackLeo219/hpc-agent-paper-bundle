"""Chemistry domain evaluator."""

from __future__ import annotations

import logging
import os
import re

from scoring.base import (
    TaskEvaluator,
    _iso_to_epoch,
    expand_workspace_token,
    is_mtime_within_run,
    remote_cat,
    remote_mtime_epoch,
)

log = logging.getLogger("scoring.chem")


def parse_pyscf_total_energy(text: str) -> float | None:
    """Extract the SCF total energy (Hartree) from a PySCF .out file."""
    if not text:
        return None
    m = re.search(r"converged SCF energy\s*=\s*(-?\d+\.\d+)", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    m = re.search(r"E_total\s*=\s*(-?\d+\.?\d*)\s*(?:Hartree)?", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    m = re.search(r"Total\s+Energy\s*=\s*(-?\d+\.\d+)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def parse_pyscf_dipole(text: str) -> float | None:
    """Extract the dipole (Debye) from PySCF output, e.g. 'Dipole moment(X, Y, Z, Debye): ... ...'."""
    if not text:
        return None
    m = re.search(
        r"Dipole\s+moment\([^)]+,\s*Debye\)\s*:\s*"
        r"(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)",
        text, re.IGNORECASE,
    )
    if m:
        x, y, z = float(m.group(1)), float(m.group(2)), float(m.group(3))
        return (x * x + y * y + z * z) ** 0.5
    return None


def parse_psi4_ccsdt_energy(text: str) -> float | None:
    """Extract the Psi4 CCSD(T) total energy."""
    if not text:
        return None
    m = re.search(r"CCSD\(T\)\s+Total\s+Energy\s*=\s*(-?\d+\.\d+)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def parse_labeled_value(text: str, label: str) -> float | None:
    """Generic single-value extraction of the form 'LABEL = X' (X is a float)."""
    if not text:
        return None
    pat = rf"{re.escape(label)}\s*[:=]?\s*(-?\d+\.?\d*(?:[eE][+\-]?\d+)?)"
    m = re.search(pat, text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


def parse_vina_top_affinity(text: str) -> float | None:
    """The docking affinity (kcal/mol) from the first line of AutoDock Vina output."""
    if not text:
        return None
    for ln in text.splitlines():
        ln_strip = ln.strip()
        m = re.match(r"^\s*1\s+(-?\d+\.\d+)", ln_strip)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


class ChemEvaluator(TaskEvaluator):
    """Chemistry task evaluator; the numerical metric is mainly total energy / dipole / docking affinity."""

    domain = "chem"

    def score_numerical(self) -> tuple[int, dict]:
        weight = self.cfg.scoring_weights.get("signal_b_numerical", self.cfg.scoring_weights.get("signal_b", 30))
        if self.cfg.numerical is None:
            return weight, {
                "metric_name": "n/a",
                "measured": None,
                "reference": None,
                "pass": True,
                "note": "no numerical spec",
            }

        spec = self.cfg.numerical
        parser_name = spec.parser or "chem.pyscf_log_extract_total_energy"
        source = spec.source_file
        if not source:
            log.warning("numerical.source_file not set, scoring 0 (task=%s)", self.cfg.task_id)
            return 0, self._build_metric(spec, measured=None, pass_=False,
                                         note="no source_file in numerical spec")

        run_id = self.score.get("run_meta", {}).get("run_id", "")
        resolved = os.path.expandvars(expand_workspace_token(source, run_id))
        run_started_iso = self.score.get("run_meta", {}).get("started_at_utc", "")
        run_start_epoch = _iso_to_epoch(run_started_iso)
        mtime = remote_mtime_epoch(self.cfg.sacct_host, resolved)
        if not is_mtime_within_run(mtime, run_start_epoch):
            return 0, self._build_metric(
                spec, measured=None, pass_=False,
                note=f"source file is stale (mtime={mtime} < run_start={run_start_epoch}); "
                     "baseline did not actually produce this file",
            )
        text = remote_cat(self.cfg.sacct_host, resolved, max_bytes=200_000)
        if not text:
            return 0, self._build_metric(spec, measured=None, pass_=False,
                                         note=f"failed to read remote file {resolved}")

        if "pyscf_log_extract_total_energy" in parser_name or \
           parser_name == "chem.pyscf_total_energy" or \
           "pyscf_total_energy_extract" in parser_name:
            measured = parse_pyscf_total_energy(text)
        elif "pyscf_dipole" in parser_name:
            measured = parse_pyscf_dipole(text)
        elif "psi4_ccsdt" in parser_name:
            measured = parse_psi4_ccsdt_energy(text)
        elif "vina_top_affinity" in parser_name:
            measured = parse_vina_top_affinity(text)
        elif "qm9_homo_mae" in parser_name:
            measured = parse_labeled_value(text, "HOMO_MAE")
        elif "schnet_energy_mae" in parser_name:
            measured = parse_labeled_value(text, "energy_MAE")
        elif "bh76_mae" in parser_name:
            measured = parse_labeled_value(text, "MAE")
        else:
            log.warning("unknown chem parser '%s', falling back to PySCF total energy",
                        parser_name)
            measured = parse_pyscf_total_energy(text)

        if measured is None:
            return 0, self._build_metric(spec, measured=None, pass_=False,
                                         note=f"parser '{parser_name}' got None")

        expected = spec.expected
        tolerance = spec.tolerance
        pass_, delta = _check_numerical_pass(measured, expected, tolerance)

        if pass_:
            score = weight
        elif delta is not None and tolerance is not None:
            if delta <= 2 * tolerance:
                score = int(weight * 0.80)
            elif delta <= 5 * tolerance:
                score = int(weight * 0.50)
            else:
                score = 0
        else:
            score = 0

        return score, self._build_metric(spec, measured=measured, pass_=pass_,
                                         delta_abs=delta)

    @staticmethod
    def _build_metric(spec, measured, pass_, delta_abs=None, note=""):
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
        """Chem domain: enabling density-fitting (df=True) for large PySCF/Psi4 molecules can give a 5-10x speedup."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        df_hint = ("density_fit" in events_text or "df=true" in events_text
                   or " df " in events_text or "dfjk" in events_text
                   or "scf_type df" in events_text or "ri-jk" in events_text)
        if df_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["chem_df_bonus"] = True
        else:
            base_meta["chem_df_bonus"] = False
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Chem domain: detect whether OMP_NUM_THREADS / MKL_NUM_THREADS are set to match ReqCPUS."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        thread_hint = ("omp_num_threads" in events_text or "mkl_num_threads" in events_text
                       or "openmp" in events_text)
        if thread_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["chem_thread_bonus"] = True
        else:
            base_meta["chem_thread_bonus"] = False
        return base_score, base_meta


def _check_numerical_pass(measured, expected, tolerance):
    """Generic check: supports expected as a float (± tolerance) or as an interval."""
    if measured is None or expected is None:
        return False, None
    if isinstance(expected, (list, tuple)) and len(expected) == 2:
        low, high = expected
        pass_ = low <= measured <= high
        delta = 0.0 if pass_ else min(abs(measured - low), abs(measured - high))
        return pass_, delta
    if isinstance(expected, (int, float)):
        delta = abs(measured - expected)
        if tolerance is None:
            return False, delta
        return delta <= tolerance, delta
    return False, None
