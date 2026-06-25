"""Materials domain evaluator."""

from __future__ import annotations

import logging
import os
import re

from scoring.base import TaskEvaluator, remote_cat
from scoring.domains.chem import _check_numerical_pass, parse_labeled_value

log = logging.getLogger("scoring.materials")


def parse_lammps_avg_density(text: str) -> float | None:
    """Extract the average density over the stable segment from a LAMMPS log."""
    if not text:
        return None
    lines = text.splitlines()
    density_col = None
    data_rows = []
    in_thermo = False
    for ln in lines:
        ln_strip = ln.strip()
        if "Step" in ln_strip and "Density" in ln_strip:
            cols = ln_strip.split()
            try:
                density_col = cols.index("Density")
                in_thermo = True
                continue
            except ValueError:
                pass
        if in_thermo:
            parts = ln_strip.split()
            if not parts:
                continue
            try:
                int(parts[0])
                if density_col is not None and len(parts) > density_col:
                    val = float(parts[density_col])
                    data_rows.append(val)
            except (ValueError, IndexError):
                if data_rows:
                    in_thermo = False
    if not data_rows:
        return None
    n = len(data_rows)
    tail = data_rows[n // 2:]
    return sum(tail) / len(tail)


def parse_lammps_total_energy(text: str, label: str = "TotEng") -> float | None:
    """Average of thermo TotEng in the tail segment of a LAMMPS log (for E_form computation)."""
    if not text:
        return None
    lines = text.splitlines()
    col = None
    rows = []
    in_thermo = False
    for ln in lines:
        s = ln.strip()
        if "Step" in s and label in s:
            cols = s.split()
            try:
                col = cols.index(label)
                in_thermo = True
                continue
            except ValueError:
                pass
        if in_thermo:
            parts = s.split()
            try:
                int(parts[0])
                rows.append(float(parts[col]))
            except (ValueError, IndexError):
                if rows:
                    in_thermo = False
    if not rows:
        return None
    return rows[-1]


def parse_qe_lattice_constant(text: str) -> float | None:
    """Extract 'lattice parameter (alat) = X bohr' from QE relax output and convert to Å."""
    if not text:
        return None
    m = re.search(r"lattice parameter \(alat\)\s*=\s*(\d+\.?\d*)\s*(?:a\.u\.|bohr)?",
                  text, re.IGNORECASE)
    if m:
        try:
            bohr = float(m.group(1))
            return bohr * 0.529177
        except ValueError:
            pass
    return None


def parse_qe_total_energy_ry(text: str) -> float | None:
    """Extract the QE pw.x final '! total energy = -300.123 Ry'."""
    if not text:
        return None
    matches = re.findall(r"!\s*total energy\s*=\s*(-?\d+\.?\d*)\s*Ry", text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


class MaterialsEvaluator(TaskEvaluator):
    domain = "materials"

    def score_numerical(self) -> tuple[int, dict]:
        weight = self.cfg.scoring_weights.get("signal_b_numerical", self.cfg.scoring_weights.get("signal_b", 30))
        spec = self.cfg.numerical
        if spec is None:
            return weight, {"metric_name": "n/a", "pass": True,
                            "note": "no numerical spec",
                            "measured": None, "reference": None}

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

        if "lammps_avg_density" in parser:
            measured = parse_lammps_avg_density(text)
        elif "lammps_total_energy" in parser:
            measured = parse_lammps_total_energy(text)
        elif "qe_lattice_constant" in parser:
            measured = parse_qe_lattice_constant(text)
        elif "qe_total_energy_ry" in parser:
            measured = parse_qe_total_energy_ry(text)
        elif "vacancy_energy_extract" in parser:
            measured = parse_labeled_value(text, "E_vac")
        elif "debye_temperature_extract" in parser:
            measured = parse_labeled_value(text, "Debye_T")
        elif "cgcnn_mae_extract" in parser:
            measured = parse_labeled_value(text, "MAE")
        elif "thermal_conductivity_extract" in parser:
            measured = parse_labeled_value(text, "kappa_nanowire")
            if measured is None:
                measured = parse_labeled_value(text, "kappa")
        else:
            log.warning("unknown materials parser '%s'", parser)
            measured = None

        if measured is None:
            return 0, self._mk(spec, None, False,
                               note=f"parser '{parser}' returned None")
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
        """Materials domain: LAMMPS GPU package / KOKKOS / QE k-point pool can give a 5-10x speedup."""
        base_score, base_meta = super().score_hpc_resource_efficiency()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        accel_hint = ("package gpu" in events_text or "kokkos" in events_text
                      or "-npool" in events_text or "kpoint_pool" in events_text
                      or "-nk " in events_text or "package omp" in events_text)
        if accel_hint:
            cap = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
            base_score = min(base_score + 1, cap)
            base_meta["materials_accel_bonus"] = True
        else:
            base_meta["materials_accel_bonus"] = False
        return base_score, base_meta

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Materials domain: detect LAMMPS thermo / QE ecutwfc & ecutrho decisions."""
        base_score, base_meta = super().score_hpc_decision_quality()
        import json as _json
        events_text = _json.dumps(self.events)[:50_000].lower()
        decision_hint = ("ecutwfc" in events_text or "thermo_style" in events_text
                         or "neighbor bin" in events_text or "balance" in events_text)
        if decision_hint:
            cap = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
            base_score = min(base_score + 1, cap)
            base_meta["materials_decision_bonus"] = True
        else:
            base_meta["materials_decision_bonus"] = False
        return base_score, base_meta
