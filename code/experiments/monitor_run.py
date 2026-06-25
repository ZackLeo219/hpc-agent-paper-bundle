"""experiments/monitor_run.py — live progress monitor for in-flight launcher."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path("/home/agent/paper_repo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launcher-log", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--phase", required=True,
                    choices=["B2", "B2-ablation", "B6", "5C"])
    ap.add_argument("--poll-s", type=int, default=30)
    args = ap.parse_args()

    from experiments.finalize_cell import finalize_cell

    seen_runs: set[str] = set()
    log_path = Path(args.launcher_log)
    runs_root = Path(args.runs_root)

    print(f"=== monitor_run for {args.phase} — tailing {log_path} ===", flush=True)

    while True:
        if log_path.exists():
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            n_started = log_text.count("] START ")
            n_ended = log_text.count("] END ") + log_text.count("] TIMEOUT ")
        else:
            n_started, n_ended = 0, 0

        if runs_root.exists():
            new_dirs = [d for d in sorted(runs_root.glob("paper-*"))
                        if d.is_dir() and d.name not in seen_runs]
        else:
            new_dirs = []

        finalized_this_round = 0
        for d in new_dirs:
            if not (d / "score.json").exists() and not (d / "events.jsonl").exists():
                continue
            try:
                fs = finalize_cell(d, phase=args.phase)
                bucket = fs.get("bucket", "?")
                if bucket in ("disagreement_agent_lied", "finalize_failed",
                              "terminal_killed_no_evidence"):
                    print(f"  [{time.strftime('%H:%M:%S')}] ANOMALY: {d.name} → bucket={bucket}",
                          flush=True)
                seen_runs.add(d.name)
                finalized_this_round += 1
            except Exception as e:
                print(f"  [{time.strftime('%H:%M:%S')}] ERROR finalize {d.name}: {e}",
                      flush=True)

        if finalized_this_round:
            print(f"  [{time.strftime('%H:%M:%S')}] {args.phase} progress: "
                  f"{n_ended} cells in log, {len(seen_runs)} finalized, "
                  f"+{finalized_this_round} this round",
                  flush=True)

        if log_path.exists():
            mt = log_path.stat().st_mtime
            if (time.time() - mt) > args.poll_s * 2 and "ALL DONE" in log_text:
                print(f"=== monitor_run done: {len(seen_runs)} cells finalized ===")
                return
        time.sleep(args.poll_s)


def is_anomaly_bucket(bucket: str) -> bool:
    return bucket in {"disagreement_agent_lied", "finalize_failed",
                      "terminal_killed_no_evidence"}


if __name__ == "__main__":
    main()
