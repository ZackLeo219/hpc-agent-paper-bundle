"""validate_yaml.py — validate that all 100 base + 21 fault-aux scoring/tasks/T-*.yaml have a complete schema and routable parsers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scoring.base import FAULT_TYPES_KNOWN, HPC_PATTERNS, load_task_config

EXPECTED_FAULT_TASKS = {
    "T-BIO-07",
    "T-BIO-08",
    "T-CHEM-08",
    "T-MAT-07",
    "T-PHYS-08",
    "T-ML-05",
    "T-ML-08",
    "T-DATA-05",
    "T-NUM-03",
    "T-CROSS-04",
}

PARSER_DISPATCH_TABLE = {
    "bio": [
        "plink2_pca_eigenvec_rows",
        "star_uniquely_mapped_pct",
        "regenie_lambda_gc",
        "deseq2_de_count",
        "row_count",
        "multiqc_avg_q30",
        "giab_snp_sensitivity",
        "deseq2_de_count_and_jaccard",
        "gwas_composite_v2",
        "recurrent_mutation_hybrid",
        "ml.json:", "ml.log:",
    ],
    "chem": [
        "pyscf_log_extract_total_energy",
        "pyscf_total_energy",
        "pyscf_total_energy_extract",
        "pyscf_dipole",
        "psi4_ccsdt",
        "vina_top_affinity",
        "qm9_homo_mae",
        "schnet_energy_mae",
        "bh76_mae",
        "labeled_value",
    ],
    "materials": [
        "lammps_avg_density",
        "lammps_total_energy",
        "qe_lattice_constant",
        "qe_total_energy_ry",
        "vacancy_energy_extract",
        "debye_temperature_extract",
        "cgcnn_mae_extract",
        "thermal_conductivity_extract",
        "labeled_value",
    ],
    "physics": [
        "openfoam_center_line_u",
        "openfoam_u_max",
        "friction_factor",
        "pk_at_k_extract",
        "gromacs_final_rmsd",
        "plaquette_avg_extract",
        "growth_rate_extract",
        "naca_cl_extract",
        "labeled_value",
    ],
    "ml": [
        "ml.log:", "ml.json:",
    ],
    "data": [
        "row_count", "md5_match", "json_field", "top_n_words_match",
    ],
    "data_engineering": [
        "row_count", "md5_match", "json_field", "top_n_words_match",
    ],
    "numerical": [
        "petsc_residual", "eigenvalue_min", "iteration_count",
        "row_count", "labeled_value",
    ],
    "cross_domain": [
        "cross_domain.final_value",
        "cross_domain.json",
        "cross_domain.log",
        "cross_domain.row_count",
        "cross_domain.md5_match",
    ],
}

EXPECTED_DOMAIN_COUNTS = {
    "bio": 12, "chem": 14, "materials": 14, "physics": 14,
    "ml": 16, "data": 12, "numerical": 8, "cross_domain": 10,
}

EXPECTED_LENGTH_DIST = {"S": 10, "M": 35, "L": 45, "X": 10}

EXPECTED_HPC_PATTERN_COUNTS = {
    "task_array": 18,
    "chain_dag": 19,
    "long_running": 17,
    "multi_gpu_same_node": 11,
    "cross_node_mpi": 8,
    "big_mem": 8,
    "multi_node_multi_gpu": 8,
    "distributed_io": 6,
    "interactive_burst": 5,
}
assert sum(EXPECTED_HPC_PATTERN_COUNTS.values()) == 100, \
    "HPC pattern total must = 100"

PATTERN_FIT_AUDIT_ALLOWED = {
    "truly_fit",
    "weakly_fit_description_sharpened",
    "recategorized",
}

REAL_CLUSTER_PARTITIONS = {
    "normal", "normal_egress", "bigmem", "gpu", "gpu_hi",
    "gpu_a100", "gpu_h100", "data_io", "interactive",
}
FICTIONAL_PARTITIONS = {
    "fat_II", "normal_II", "gpu_IV",
}


def validate_one(yaml_path: Path) -> tuple[list[str], list[str]]:
    """Return two lists: (errors, warnings)."""
    errors, warnings = [], []
    try:
        cfg = load_task_config(yaml_path)
    except Exception as e:
        errors.append(f"yaml load fail: {e}")
        return errors, warnings

    if not cfg.task_id:
        errors.append("missing task_id")
    if not cfg.domain:
        errors.append("missing domain")
    if not cfg.description:
        warnings.append("description is empty")
    if not cfg.expected_files:
        warnings.append("expected_files is empty (signal_a full credit trivially)")
    if not cfg.expected_partitions:
        errors.append("missing expected_partitions")

    allowed_domains = set(PARSER_DISPATCH_TABLE.keys())
    if cfg.domain not in allowed_domains:
        errors.append(f"unknown domain '{cfg.domain}' (allowed: {sorted(allowed_domains)})")

    w = cfg.scoring_weights
    six_keys = [
        "signal_a_terminal_file", "signal_b_numerical", "signal_c_hpc_resource",
        "signal_d_slurm_lifecycle_recovery", "signal_e_hpc_decision",
        "signal_f_behavior",
    ]
    total = sum(w.get(k, 0) for k in six_keys)
    if total != 100:
        old_total = w.get("signal_a", 0) + w.get("signal_b", 0) + \
                    w.get("signal_c", 0) + w.get("signal_d", 0)
        if old_total == 100:
            warnings.append(
                "scoring_weights is still the old 4-signal format (signal_a/b/c/d sum 100); "
                "recommend upgrading scoring_weights to the 6-signal format"
            )
        else:
            errors.append(
                f"scoring_weights 6-signal sum = {total} (should = 100). "
                f"keys: {sorted(w.keys())}"
            )
    missing_6_keys = [k for k in six_keys if k not in w]
    if missing_6_keys and total != 100:
        warnings.append(f"scoring_weights missing 6-signal key: {missing_6_keys}")

    hre = cfg.hpc_resource_expected
    if hre.core_hour_budget <= 0:
        warnings.append(f"hpc_resource_expected.core_hour_budget = {hre.core_hour_budget} "
                         f"(should be > 0)")
    if hre.walltime_budget_min <= 0:
        warnings.append(f"hpc_resource_expected.walltime_budget_min = {hre.walltime_budget_min} "
                         f"(should be > 0)")
    if not hre.partition_pref:
        warnings.append("hpc_resource_expected.partition_pref is empty")

    dae = cfg.decision_axis_expected
    if dae.chain_id_max_triggers < 1:
        warnings.append(f"decision_axis_expected.chain_id_max_triggers = "
                         f"{dae.chain_id_max_triggers} (should be >= 1)")

    if cfg.numerical is None:
        warnings.append("numerical is empty (signal_b full credit trivially)")
    else:
        n = cfg.numerical
        if not n.metric_name:
            errors.append("numerical.metric_name is empty")
        if not n.parser:
            errors.append("numerical.parser is empty")
        if not n.source_file:
            errors.append("numerical.source_file is empty")
        if n.expected is None:
            warnings.append("numerical.expected is empty (signal_b cannot be computed)")

        if n.parser and cfg.domain in PARSER_DISPATCH_TABLE:
            allowed_subs = PARSER_DISPATCH_TABLE[cfg.domain]
            hit = any(sub in n.parser for sub in allowed_subs)
            if not hit:
                errors.append(
                    f"parser '{n.parser}' has no dispatch branch in domain '{cfg.domain}'; "
                    f"allowed: {allowed_subs}"
                )

    if cfg.length_class not in ("S", "M", "L", "X"):
        errors.append(f"length_class '{cfg.length_class}' is invalid, should be in {{S,M,L,X}}")

    hp = cfg.hpc_pattern
    if hp.primary not in HPC_PATTERNS:
        errors.append(
            f"hpc_pattern.primary = '{hp.primary}' is invalid, should be in {sorted(HPC_PATTERNS)}"
        )
    for s in hp.secondary:
        if s not in HPC_PATTERNS:
            errors.append(
                f"hpc_pattern.secondary contains unknown pattern '{s}', should be in {sorted(HPC_PATTERNS)}"
            )
        if s == hp.primary:
            warnings.append(
                f"hpc_pattern.secondary duplicates primary '{s}' (should only list patterns other than primary)"
            )

    rs = cfg.resource_scale
    if rs.bucket not in ("small", "mid", "large", "extreme"):
        errors.append(
            f"resource_scale.bucket = '{rs.bucket}' is invalid, should be in {{small,mid,large,extreme}}"
        )

    fa = cfg.fault_axis
    if fa.has_fault and not fa.fault_type:
        errors.append("fault_axis.has_fault=true but fault_type is empty")
    if fa.fault_type and fa.fault_type not in FAULT_TYPES_KNOWN:
        warnings.append(
            f"fault_axis.fault_type = '{fa.fault_type}' not in known list (may be a new type, "
            f"known: {sorted(FAULT_TYPES_KNOWN)})"
        )

    for p in cfg.expected_partitions:
        if p in FICTIONAL_PARTITIONS:
            errors.append(
                f"expected_partitions contains fictional partition '{p}' "
                f"(not in the config partition_map queues, use one of: {sorted(REAL_CLUSTER_PARTITIONS)})"
            )
        elif p not in REAL_CLUSTER_PARTITIONS:
            warnings.append(
                f"expected_partitions contains unknown partition '{p}' "
                f"(known queues (config partition_map): {sorted(REAL_CLUSTER_PARTITIONS)})"
            )

    if "-F.yaml" not in str(yaml_path):
        try:
            import yaml as _yaml
            raw = _yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            audit_value = (raw or {}).get("pattern_fit_audit")
            if audit_value is None:
                errors.append(
                    "missing `pattern_fit_audit` field (F3 audit required; "
                    f"allowed values: {sorted(PATTERN_FIT_AUDIT_ALLOWED)})"
                )
            elif audit_value not in PATTERN_FIT_AUDIT_ALLOWED:
                errors.append(
                    f"pattern_fit_audit = '{audit_value}' is invalid, should be in {sorted(PATTERN_FIT_AUDIT_ALLOWED)}"
                )
            if audit_value == "recategorized":
                prev = (raw or {}).get("pattern_fit_audit_previous_pattern")
                if not prev:
                    errors.append(
                        "pattern_fit_audit=recategorized but missing `pattern_fit_audit_previous_pattern` field (audit trail required)"
                    )
                elif prev not in HPC_PATTERNS:
                    errors.append(
                        f"pattern_fit_audit_previous_pattern = '{prev}' not in HPC_PATTERNS"
                    )
        except Exception as e:
            warnings.append(f"raw yaml re-read for pattern_fit_audit check failed: {e}")

    return errors, warnings


def main() -> int:
    p = argparse.ArgumentParser(description="Validate scoring/tasks/T-*.yaml")
    p.add_argument("--tasks-dir", default="scoring/tasks", type=Path)
    args = p.parse_args()

    yamls = sorted(p for p in args.tasks_dir.glob("T-*.yaml") if "-WITH-" not in p.stem)
    if not yamls:
        print(f"FAIL: no T-*.yaml found in {args.tasks_dir}")
        return 1

    n_ok, n_err, n_warn = 0, 0, 0
    fault_tasks_found = set()
    chain_count = 0
    domain_counts: dict[str, int] = {}
    length_counts: dict[str, int] = {}
    pattern_counts: dict[str, int] = {}

    for yp in yamls:
        errors, warnings = validate_one(yp)
        try:
            cfg = load_task_config(yp)
            if cfg.has_fault:
                fault_tasks_found.add(cfg.task_id)
            if cfg.has_chain:
                chain_count += 1
            domain_counts[cfg.domain] = domain_counts.get(cfg.domain, 0) + 1
            length_counts[cfg.length_class] = length_counts.get(cfg.length_class, 0) + 1
            pp = cfg.hpc_pattern.primary
            pattern_counts[pp] = pattern_counts.get(pp, 0) + 1
        except Exception:
            pass

        if errors:
            n_err += 1
            print(f"[FAIL] {yp.name}")
            for e in errors:
                print(f"   ERROR: {e}")
            for w in warnings:
                print(f"   warn:  {w}")
        elif warnings:
            n_warn += 1
            print(f"[WARN] {yp.name}: {len(warnings)} warning(s)")
            for w in warnings:
                print(f"   warn:  {w}")
        else:
            n_ok += 1

    n_dist_err = 0

    print("\n=== fault task comparison ===")
    print(f"yaml marked has_fault=true:  {sorted(fault_tasks_found)}")
    print(f"fault tasks expected:      {sorted(EXPECTED_FAULT_TASKS)}")
    fault_missing = EXPECTED_FAULT_TASKS - fault_tasks_found
    fault_extra = fault_tasks_found - EXPECTED_FAULT_TASKS
    if fault_missing:
        print(f"  ! missing fault: {sorted(fault_missing)}")
        n_dist_err += 1
    if fault_extra:
        if not (EXPECTED_FAULT_TASKS - fault_tasks_found):
            print(f"  (note) extra fault task: {sorted(fault_extra)} -- auxiliary fault task, OK")
        else:
            print(f"  ! redundant fault: {sorted(fault_extra)}")
            n_dist_err += 1
    if not fault_missing and not fault_extra:
        print(f"  PASS fault set matches ({len(EXPECTED_FAULT_TASKS)}/{len(EXPECTED_FAULT_TASKS)})")
    elif not fault_missing and fault_extra and not (EXPECTED_FAULT_TASKS - fault_tasks_found):
        print(f"  PASS fault expected subset <= actual ({len(EXPECTED_FAULT_TASKS)}/{len(EXPECTED_FAULT_TASKS)})")

    print(f"\n=== chain task stats ===")
    print(f"chain=true:  {chain_count} / {len(yamls)}")
    print(" expected >= 40 (40%)")
    if chain_count < 40:
        print(f"  [FAIL] chain count {chain_count} < 40 (40% floor)")
        n_dist_err += 1

    base_yamls = [yp for yp in yamls if "-F" not in yp.stem]
    base_domain_counts: dict[str, int] = {}
    for yp in base_yamls:
        try:
            cfg = load_task_config(yp)
            base_domain_counts[cfg.domain] = base_domain_counts.get(cfg.domain, 0) + 1
        except Exception:
            pass
    print(f"\n=== domain distribution (v3: 8 domains, base 100 only -- fault variants excluded) ===")
    print(f"base yaml total: {len(base_yamls)} (expected 100)")
    if len(base_yamls) != 100:
        print(f"  [FAIL] base yaml count {len(base_yamls)} != 100")
        n_dist_err += 1
    for dom, exp in EXPECTED_DOMAIN_COUNTS.items():
        got = base_domain_counts.get(dom, 0)
        status = "PASS" if got == exp else "FAIL"
        print(f"  [{status}] {dom:15s}: {got} / {exp}")
        if got != exp:
            n_dist_err += 1

    base_length_counts: dict[str, int] = {}
    for yp in base_yamls:
        try:
            cfg = load_task_config(yp)
            base_length_counts[cfg.length_class] = base_length_counts.get(cfg.length_class, 0) + 1
        except Exception:
            pass
    print(f"\n=== length_class distribution (v3: 10/35/45/10, base 100 only) ===")
    for cls, exp in EXPECTED_LENGTH_DIST.items():
        got = base_length_counts.get(cls, 0)
        status = "PASS" if got == exp else "FAIL"
        print(f"  [{status}] {cls}: {got} / {exp}")
        if got != exp:
            n_dist_err += 1

    base_pattern_counts: dict[str, int] = {}
    for yp in base_yamls:
        try:
            cfg = load_task_config(yp)
            pp = cfg.hpc_pattern.primary
            base_pattern_counts[pp] = base_pattern_counts.get(pp, 0) + 1
        except Exception:
            pass
    print(f"\n=== HPC pattern distribution (9 patterns x count, base 100 only) ===")
    for pat, exp in EXPECTED_HPC_PATTERN_COUNTS.items():
        got = base_pattern_counts.get(pat, 0)
        status = "PASS" if got == exp else "FAIL"
        print(f"  [{status}] {pat:25s}: {got} / {exp}")
        if got != exp:
            n_dist_err += 1
    pattern_total = sum(base_pattern_counts.values())
    print(f"  pattern_total: {pattern_total} (expected 100)")
    if pattern_total != 100:
        print(f"  [FAIL] pattern total {pattern_total} != 100")
        n_dist_err += 1

    print(f"\n=== summary ===")
    print(f"PASS:  {n_ok}")
    print(f"WARN:  {n_warn}")
    print(f"FAIL (per-yaml schema):  {n_err}")
    print(f"FAIL (distribution):     {n_dist_err}")
    print(f"TOTAL: {len(yamls)} (= {len(base_yamls)} base + {len(yamls)-len(base_yamls)} fault aux)")

    rc = 0
    if n_dist_err > 0:
        rc = 2
    elif n_err > 0:
        rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
