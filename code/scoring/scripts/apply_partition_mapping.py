"""apply_partition_mapping.py

After the user fills in the partition mapping, rewrite the expected_partitions
field of all task yamls to the local equivalent partition names in one pass
(a release-time step).

Usage:
  cp scoring/scripts/partition_mapping_template.yaml scoring/scripts/partition_mapping_local.yaml
  # edit scoring/scripts/partition_mapping_local.yaml to fill in the 7 partition names
  python -m scoring.scripts.apply_partition_mapping \
      --map scoring/scripts/partition_mapping_local.yaml \
      --tasks-dir scoring/tasks/

Exit codes:
  0 = all PASS
  1 = mapping yaml schema fail (one of the 7 roles missing / empty value)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# The 7 abstract roles (consistent with apply_release_prep.PARTITION_TYPE_MAP)
EXPECTED_ROLES = {
    "cpu_general",
    "cpu_general_egress",
    "cpu_high_mem",
    "cpu_high_mem_egress",
    "gpu_general",
    "gpu_dense_a100",
    "gpu_dense_h100",
}

# SITE-default reverse mapping: before this script runs, the yaml uses SITE names;
# after it runs, the yaml uses local names (from the user mapping)
SITE_TO_ABSTRACT = {
    "normal":     "cpu_general",
    "fat":        "cpu_high_mem",
    "gpu":        "gpu_general",
}


def load_mapping(path: Path) -> dict[str, str]:
    """Load the user-filled mapping yaml. Returns an abstract_role -> local_name dict."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not raw or "partition_mapping" not in raw:
        raise ValueError(f"{path} missing top-level 'partition_mapping' field")
    pm = raw["partition_mapping"]
    missing = EXPECTED_ROLES - set(pm.keys())
    if missing:
        raise ValueError(f"{path} partition_mapping missing role: {sorted(missing)}")
    empty = [r for r in EXPECTED_ROLES if not pm.get(r)]
    if empty:
        raise ValueError(f"{path} partition_mapping has a role with an empty value: {sorted(empty)}")
    return {role: str(pm[role]) for role in EXPECTED_ROLES}


def apply_one(yaml_path: Path, mapping: dict[str, str], dry_run: bool = False) -> dict:
    """For a single yaml, replace expected_partitions with the local equivalent names."""
    text = yaml_path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)

    original = cfg.get("expected_partitions", [])
    if not original:
        return {"file": yaml_path.name, "changed": False, "note": "no expected_partitions"}

    new_partitions: list[str] = []
    for p in original:
        # SITE partition name → abstract role → local name
        role = SITE_TO_ABSTRACT.get(p)
        if role:
            new_partitions.append(mapping[role])
        else:
            # Unknown partition (e.g. already mapped, or genuinely unknown), keep as-is
            new_partitions.append(p)

    if new_partitions == list(original):
        return {"file": yaml_path.name, "changed": False, "note": "already mapped"}

    cfg["expected_partitions"] = new_partitions
    # Sync hpc_resource_expected.partition_pref (if it is a copy of expected_partitions)
    hre = cfg.get("hpc_resource_expected", {})
    if isinstance(hre, dict) and list(hre.get("partition_pref", [])) == list(original):
        hre["partition_pref"] = new_partitions
        cfg["hpc_resource_expected"] = hre

    new_text = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=120)
    # Restore the header comments (safe_dump drops them)
    head_comments: list[str] = []
    for ln in text.splitlines():
        if ln.startswith("#") or ln.strip() == "":
            head_comments.append(ln)
        else:
            break
    if head_comments:
        new_text = "\n".join(head_comments) + "\n" + new_text

    if not dry_run:
        yaml_path.write_text(new_text, encoding="utf-8")
    return {
        "file": yaml_path.name, "changed": True,
        "before": original, "after": new_partitions,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True, type=Path,
                   help="scoring/scripts/partition_mapping_local.yaml")
    p.add_argument("--tasks-dir", default="scoring/tasks", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    try:
        mapping = load_mapping(args.map)
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(f"\n=== partition mapping (from {args.map}) ===")
    for k, v in mapping.items():
        print(f"  {k:25s} -> {v}")

    yamls = sorted(args.tasks_dir.glob("T-*.yaml"))
    n_changed, n_unchanged = 0, 0
    for yp in yamls:
        st = apply_one(yp, mapping, dry_run=args.dry_run)
        if st["changed"]:
            n_changed += 1
        else:
            n_unchanged += 1

    print(f"\n=== apply summary ===")
    print(f"  files:      {len(yamls)}")
    print(f"  changed:    {n_changed}")
    print(f"  unchanged:  {n_unchanged}")
    print(f"  dry_run:    {args.dry_run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
