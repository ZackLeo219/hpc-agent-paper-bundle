"""Fill missing chain_steps (86 task) + tighten wide tolerance (9 task)."""
import re
import yaml
from pathlib import Path

TASKS_DIR = Path("scoring/tasks")

# 9 wide tolerances to tighten (initial values reasonable; calibrate after pilot R1)
TOLERANCE_FIX = {
    "T-BIO-06": ([1000, 5000], 500),          # was [50, 10000] 200x; cluster count realistic
    "T-BIO-08": ([200, 2000], 100),           # was [50, 5000] 100x; DE gene count typical
    "T-BIO-10": ([100000, 500000], 50000),    # was [50000, 1000000] 20x; multiome peak count
    "T-BIO-11": ([1000, 10000], 500),         # was [100, 100000] 1000x; ClinVar pathogenic count
    "T-CROSS-03": ([500, 5000], 200),         # was [100, 100000] 1000x
    "T-CROSS-04": ([500, 5000], 200),         # was [100, 100000] 1000x
    "T-CROSS-10": ([100, 300], 30),           # was [50, 500] 10x; membrane candidate
    "T-DATA-02": ([80000000, 200000000], 10000000),   # was [50M, 500M] 10x
    "T-DATA-10": ([5000000, 50000000], 1000000),       # was [1M, 100M] 100x
}

# chain_steps inference rule (based on hpc_pattern.primary):
def infer_chain_steps(cfg):
    pat = (cfg.get("hpc_pattern") or {}).get("primary", "")
    smax = cfg.get("expected_sbatch_count_max", 1) or 1

    # Prefer parsing from resource_scale.detail (e.g., "4 sbatch chain BWA + ..." -> 4)
    detail = (cfg.get("resource_scale") or {}).get("detail", "") or ""
    m = re.search(r'(\d+)\s*(?:sbatch\s+chain|-stage|stage\s+chain|sbatch\s+sequential)', detail)
    if m:
        return int(m.group(1))

    # Fall back to description
    desc = cfg.get("description") or ""
    m = re.search(r'(\d+)\s+sbatch\s+chain', desc)
    if m:
        return int(m.group(1))

    # Default values by pattern
    if pat == "chain_dag":
        return min(max(2, smax), 6)   # DAG depth is usually 2-6, capped at 6
    elif pat == "task_array":
        return 2  # prep + array (the array itself does not count toward chain depth)
    elif pat == "long_running":
        return 1  # single long-running sbatch
    elif pat in ("multi_gpu_same_node", "multi_node_multi_gpu", "cross_node_mpi"):
        return 1  # single sbatch parallel
    elif pat == "big_mem":
        return 1
    elif pat == "distributed_io":
        return 2  # typical: stage + agg
    elif pat == "interactive_burst":
        return 1
    return 1

chain_filled = []
tol_fixed = []

for yp in sorted(TASKS_DIR.glob("T-*.yaml")):
    raw = yp.read_text()
    cfg = yaml.safe_load(raw)
    tid = cfg["task_id"]
    modified = False

    # Fix 1: chain_steps
    if cfg.get("has_chain") and not cfg.get("chain_steps"):
        steps = infer_chain_steps(cfg)
        # String insert: add chain_steps after the has_chain line
        new_raw = re.sub(
            r'^(has_chain:\s*true\s*)$',
            f'\\1\nchain_steps: {steps}',
            raw,
            count=1,
            flags=re.MULTILINE,
        )
        if new_raw != raw:
            raw = new_raw
            modified = True
            chain_filled.append((tid, steps))

    # Fix 2: tolerance widen → tighten (9 task)
    if tid in TOLERANCE_FIX:
        new_exp, new_tol = TOLERANCE_FIX[tid]
        old_exp = (cfg.get("numerical") or {}).get("expected")
        old_tol = (cfg.get("numerical") or {}).get("tolerance")
        # Re-dumping numerical is risky; use a string replace instead
        # Find the two list lines after expected: (- X / - Y) and replace them
        pattern = r'(numerical:\s*\n(?:.*\n)*?\s*expected:\s*\n)(\s*-\s*[\d.e+-]+\s*\n\s*-\s*[\d.e+-]+\s*\n)'
        new_block = f'\\1  - {new_exp[0]}\n  - {new_exp[1]}\n'
        new_raw = re.sub(pattern, new_block, raw)
        # tolerance
        new_raw = re.sub(
            r'(numerical:[\s\S]*?\n\s*tolerance:\s*)[\d.e+-]+',
            f'\\g<1>{new_tol}',
            new_raw,
        )
        if new_raw != raw:
            raw = new_raw
            modified = True
            tol_fixed.append((tid, old_exp, new_exp, old_tol, new_tol))

    if modified:
        yp.write_text(raw)

print(f"\n=== chain_steps filled: {len(chain_filled)} ===")
for tid, s in chain_filled[:20]:
    print(f"  {tid}: chain_steps={s}")
if len(chain_filled) > 20:
    print(f"  ... +{len(chain_filled)-20} more")

print(f"\n=== tolerance tightened: {len(tol_fixed)} ===")
for tid, oe, ne, ot, nt in tol_fixed:
    print(f"  {tid}: expected {oe} → {ne}, tol {ot} → {nt}")
