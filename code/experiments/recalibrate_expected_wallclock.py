"""experiments/recalibrate_expected_wallclock.py — recalibrate expected wallclock from observed runs."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    args = ap.parse_args()

    from experiments.finalize_cell import TASK_EXPECTED_WALLCLOCK

    by_task: dict[str, list[int]] = defaultdict(list)
    for root in args.roots:
        rp = Path(root)
        if not rp.exists():
            continue
        for d in rp.glob("paper-*"):
            fp = d / "final_score.json"
            if not fp.exists():
                continue
            try:
                s = json.loads(fp.read_text())
            except Exception:
                continue
            if s.get("bucket") != "success":
                continue
            sacct_p = d / "final_sacct.json"
            if not sacct_p.exists():
                continue
            try:
                sa = json.loads(sacct_p.read_text())
            except Exception:
                continue
            max_elapsed_s = 0
            for r in sa.get("sbatch_records", []):
                elapsed = r.get("Elapsed", "")
                m = elapsed.split(":")
                if len(m) == 3:
                    try:
                        secs = int(m[0]) * 3600 + int(m[1]) * 60 + int(m[2])
                        max_elapsed_s = max(max_elapsed_s, secs)
                    except ValueError:
                        pass
            task_id = s.get("task_id")
            if task_id and max_elapsed_s > 0:
                by_task[task_id].append(max_elapsed_s)

    print(f"=== Recalibration ({sum(len(v) for v in by_task.values())} successful cells across {len(by_task)} tasks) ===\n")
    print(f"{'task':<15} {'expected_s':>11} {'median_actual_s':>16} {'ratio':>8} {'flag':<10}")
    print("-" * 65)
    flag_any = False
    for task, walls in sorted(by_task.items()):
        if not walls:
            continue
        med = int(statistics.median(walls))
        exp = TASK_EXPECTED_WALLCLOCK.get(task, 1200)
        ratio = med / exp if exp else 0
        flag = ""
        if ratio > 2.0:
            flag = "TOO_TIGHT"; flag_any = True
        elif ratio < 0.3:
            flag = "TOO_LOOSE"; flag_any = True
        print(f"  {task:<13} {exp:>11d} {med:>16d} {ratio:>7.2f}x  {flag}")

    if flag_any:
        print("\n→ Update finalize_cell.TASK_EXPECTED_WALLCLOCK + corresponding task YAMLs BEFORE re-running affected phase.")
    else:
        print("\n✓ All tasks within ±2× expected. No re-calibration needed.")


if __name__ == "__main__":
    main()
