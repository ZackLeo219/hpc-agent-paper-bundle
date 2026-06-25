"""Config decoupling — refactor 100 yaml.

Remove SITE-specific real fields, keep abstract aliases only.
Real values now live in config.local.toml (config.example.toml as release template).

For each yaml:
  - Derive container_alias from container_image basename (e.g., bio.sif → bio)
  - Add top-level: container_alias / sacct_cluster_alias = "default"
  - Remove top-level: sacct_host, expected_partitions (real list), sacct_host_release
  - Remove from decision_axis_expected: container_image
  - Remove from hpc_resource_expected: partition_pref (gets expanded by base.py)
  - Keep abstract fields: expected_partition_type, container_requirement,
                          fault_axis, hpc_pattern, resource_scale

Backward compat: scoring/base.py _apply_config_expansion() expands abstract →
real at load time, so existing runner / evaluator code unchanged.
"""
import re
from pathlib import Path

import yaml

TASKS_DIR = Path("scoring/tasks")


def derive_container_alias(container_image: str) -> str:
    """Extract alias from /shared/.../bio.sif → 'bio'."""
    if not container_image:
        return ""
    name = Path(container_image).stem
    # Normalize aliases (some yaml may have pytorch-2.3 → pytorch)
    if name.startswith("pytorch"):
        return "pytorch"
    return name


REAL_FIELDS_TOP = {
    "sacct_host", "expected_partitions", "sacct_host_release",
}


def refactor_yaml(yp: Path) -> tuple[bool, dict]:
    """Returns (changed, summary)."""
    raw_text = yp.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw_text)
    if not cfg:
        return False, {}

    summary = {"task_id": cfg.get("task_id"), "actions": []}
    changed = False

    # 1. Derive container_alias from existing container_image
    dae = cfg.get("decision_axis_expected") or {}
    existing_image = dae.get("container_image", "")
    alias = derive_container_alias(existing_image)

    if alias and not cfg.get("container_alias"):
        cfg["container_alias"] = alias
        summary["actions"].append(f"add container_alias={alias}")
        changed = True

    # 2. Add sacct_cluster_alias = "default"
    if not cfg.get("sacct_cluster_alias"):
        cfg["sacct_cluster_alias"] = "default"
        summary["actions"].append("add sacct_cluster_alias=default")
        changed = True

    # 3. Remove top-level SITE-specific real fields
    for field in list(REAL_FIELDS_TOP):
        if field in cfg:
            cfg.pop(field)
            summary["actions"].append(f"remove top-level {field}")
            changed = True

    # 4. Remove container_image from decision_axis_expected (alias takes over)
    if "container_image" in dae:
        dae.pop("container_image")
        summary["actions"].append("remove dae.container_image")
        changed = True

    # 5. Remove partition_pref from hpc_resource_expected (expanded from partition_type)
    hre = cfg.get("hpc_resource_expected") or {}
    if "partition_pref" in hre:
        hre.pop("partition_pref")
        summary["actions"].append("remove hre.partition_pref")
        changed = True

    if changed:
        # Preserve top-comments by extracting them and prepending
        m = re.match(r'(^(?:#[^\n]*\n)+)', raw_text)
        header_comment = m.group(1) if m else ""
        new_text = header_comment + yaml.dump(
            cfg, default_flow_style=False, allow_unicode=True, sort_keys=False
        )
        yp.write_text(new_text, encoding="utf-8")

    return changed, summary


def main():
    yamls = sorted(TASKS_DIR.glob("T-*.yaml"))
    total_changed = 0
    alias_counts: dict[str, int] = {}
    sample_actions: list[str] = []

    for yp in yamls:
        changed, summary = refactor_yaml(yp)
        if changed:
            total_changed += 1
        alias = (yaml.safe_load(yp.read_text()) or {}).get("container_alias", "<none>")
        alias_counts[alias] = alias_counts.get(alias, 0) + 1
        if total_changed <= 3 and summary.get("actions"):
            sample_actions.append(f"{summary['task_id']}: {summary['actions']}")

    print(f"=== Refactored {total_changed} / {len(yamls)} yaml ===\n")
    print("Sample actions (first 3):")
    for a in sample_actions:
        print(f"  {a}")
    print("\nContainer alias distribution:")
    for alias, n in sorted(alias_counts.items(), key=lambda x: -x[1]):
        print(f"  {alias:15s}: {n}")


if __name__ == "__main__":
    main()
