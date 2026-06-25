import sys, os, asyncio, glob, json, time
from pathlib import Path

sys.path.insert(0, '/home/agent/paper_repo')
from driver.config import build_b2_config
from driver.orchestrate import main_async, build_argparser


MAX_CELL_RETRIES = 3
RETRY_BACKOFF_S = 30
EARLY_DEATH_TURN_THRESHOLD = 3


def _latest_cell_dir(runs_dir: str, bl: str, task: str, rep: int) -> str | None:
    pattern = f"{runs_dir.rstrip('/')}/paper-{bl}-{task}-R{rep}-*"
    candidates = sorted(glob.glob(pattern))
    return candidates[-1] if candidates else None


def _is_early_endpoint_death(cell_path: str | None) -> bool:
    if not cell_path:
        return False
    events_file = Path(cell_path) / "events.jsonl"
    if not events_file.exists():
        return False
    end_reason = None
    turn_count = 0
    try:
        with open(events_file) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                kind = d.get("kind")
                if kind == "paper_turn_start":
                    turn_count = max(turn_count, int(d.get("turn", 0)))
                elif kind == "paper_run_end":
                    end_reason = d.get("end_reason") or d.get("ended_reason")
    except Exception:
        return False
    return end_reason == "error" and turn_count <= EARLY_DEATH_TURN_THRESHOLD


def _mark_cell_failed(cell_path: str, attempt: int) -> None:
    if not cell_path:
        return
    parent = os.path.dirname(cell_path)
    name = os.path.basename(cell_path)
    new_name = f"_failed_attempt{attempt}_{name}"
    new_path = os.path.join(parent, new_name)
    try:
        os.rename(cell_path, new_path)
        print(f"[retry] marked failed cell: {name} → {new_name}", flush=True)
    except OSError as e:
        print(f"[retry] failed to rename {cell_path}: {e}", flush=True)


def main():
    bl, task, rep = sys.argv[1], sys.argv[2], int(sys.argv[3])

    runs_dir = os.environ.get('PAPER_RUNS_DIR',
                              '/home/agent/paper_repo/data/runs_5c_tbio/')

    parser = build_argparser()
    args = parser.parse_args([
        '--tasks-dir', '/home/agent/paper_repo/scoring/tasks/',
        '--runs-dir',  runs_dir,
        '--baselines', bl,
        '--tasks', task,
        '--replicates', str(rep),
        '--task-concurrency', '1',
        '--skip-scoring',
        '--paper-user-password', 'CHANGEME_PAPER_USER_PASSWORD',
        '--no-checkpoint-resume',
    ])
    cfg = build_b2_config(
        tasks_dir=args.tasks_dir,
        runs_dir=runs_dir,
        only_baselines=(bl,),
        only_tasks=(task,),
        only_replicates=(rep,),
        task_concurrency=1,
        paper_user_password='CHANGEME_PAPER_USER_PASSWORD',
    )

    last_rc = 0
    for attempt in range(1, MAX_CELL_RETRIES + 1):
        last_rc = asyncio.run(main_async(cfg, args)) or 0
        cell_path = _latest_cell_dir(runs_dir, bl, task, rep)
        if not _is_early_endpoint_death(cell_path):
            return last_rc
        if attempt < MAX_CELL_RETRIES:
            _mark_cell_failed(cell_path, attempt)
            print(f"[retry] {bl} {task} R{rep} attempt {attempt}/{MAX_CELL_RETRIES} "
                  f"endpoint early death, backoff {RETRY_BACKOFF_S}s", flush=True)
            time.sleep(RETRY_BACKOFF_S)
        else:
            print(f"[retry] {bl} {task} R{rep} all {MAX_CELL_RETRIES} attempts "
                  f"died with endpoint error, giving up", flush=True)
    return last_rc


if __name__ == "__main__":
    sys.exit(main() or 0)
