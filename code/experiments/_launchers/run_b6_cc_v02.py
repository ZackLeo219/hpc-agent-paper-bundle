import asyncio
import os
import signal
import sys
import time
from pathlib import Path

REPO = '/home/agent/paper_repo'
sys.path.insert(0, REPO)
PYTHON = sys.executable

TASK_KILL_MATRIX = [
    ('T-CHEM-01', 'S', [(30, 5), (90, 5), (180, 5)]),
    ('T-CHEM-04', 'M', [(60, 15), (300, 15), (900, 15)]),
    ('T-PHYS-07', 'L', [(90, 60), (600, 60), (1800, 60)]),
]
REPS = [1, 2, 3]
RUNS_ROOT = Path(f'{REPO}/data/runs_b6_cc_matrix_v02')
SEM = asyncio.Semaphore(3)


def trials():
    """Optional CLI filters: --only-task T-CHEM-01 / --only-rep 1 / --only-kill 30."""
    args = sys.argv[1:]
    def _opt(flag):
        if flag in args:
            return args[args.index(flag) + 1]
        return None
    only_task = _opt('--only-task')
    only_rep = int(_opt('--only-rep')) if _opt('--only-rep') else None
    only_kill = int(_opt('--only-kill')) if _opt('--only-kill') else None

    out = []
    for task, lc, kill_list in TASK_KILL_MATRIX:
        if only_task and only_task != task:
            continue
        for kill_at, budget in kill_list:
            if only_kill is not None and only_kill != kill_at:
                continue
            for rep in REPS:
                if only_rep is not None and only_rep != rep:
                    continue
                out.append((task, lc, kill_at, budget, rep))
    return out


TUPLES = trials()
RUNS_ROOT.mkdir(parents=True, exist_ok=True)
print(f"[B6-cc-v02] {len(TUPLES)} trials selected", flush=True)
print(f"[B6-cc-v02] output: {RUNS_ROOT}", flush=True)


def _trial_already_done(trial_dir: Path) -> bool:
    """Skip-existing: outer trial_dir has cc_runs/paper-claude-code-*/events.jsonl
    with at least 1 paper_run_start event. No marker needed (kill_at in outer dir name).
    """
    cc_runs = trial_dir / 'cc_runs'
    if not cc_runs.exists():
        return False
    for cell in cc_runs.glob('paper-claude-code-*'):
        ev = cell / 'events.jsonl'
        if ev.exists() and ev.stat().st_size > 0:
            return True
    return False


async def run_trial(task: str, lc: str, kill_at: int, budget_min: int, rep: int):
    async with SEM:
        trial_dir = RUNS_ROOT / f'B6_cc_{task}_kill{kill_at}_R{rep}'
        if _trial_already_done(trial_dir):
            print(f'[{time.strftime("%H:%M:%S")}] SKIP  cc {lc}:{task} kill@{kill_at}s R{rep}  '
                  f'({trial_dir.name} already has cell data)', flush=True)
            return
        cc_runs_dir = trial_dir / 'cc_runs'
        cc_runs_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        tag = f'cc {lc}:{task} kill@{kill_at}s R{rep} (budget={budget_min}min)'
        print(f'[{time.strftime("%H:%M:%S")}] START {tag}', flush=True)


        inline_script = f"""
import sys, asyncio
sys.path.insert(0, '{REPO}')
from driver.config import build_b2_config
from driver.orchestrate import main_async, build_argparser
parser = build_argparser()
args = parser.parse_args([
    '--tasks-dir', '{REPO}/scoring/tasks/',
    '--runs-dir',  '{cc_runs_dir}/',
    '--baselines', 'claude-code',
    '--tasks', '{task}',
    '--replicates', '{rep}',
    '--task-concurrency', '1',
    '--skip-scoring',
    '--paper-user-password', 'CHANGEME_PAPER_USER_PASSWORD',
])
cfg = build_b2_config(
    tasks_dir=args.tasks_dir,
    runs_dir=args.runs_dir,
    only_baselines=('claude-code',),
    only_tasks=('{task}',),
    only_replicates=({rep},),
    task_concurrency=1,
    paper_user_password='CHANGEME_PAPER_USER_PASSWORD',
)
sys.exit(asyncio.run(main_async(cfg, args)) or 0)
"""
        env = {**os.environ, 'PYTHONPATH': REPO, 'PAPER_CC_EFFORT': 'max'}

        proc = await asyncio.create_subprocess_exec(
            PYTHON, '-c', inline_script,
            cwd=REPO, env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, OSError):
            print(f'  [WARN] {tag}: cc process gone before kill', flush=True)
            return

        await asyncio.sleep(kill_at)
        if proc.returncode is None:
            print(f'[{time.strftime("%H:%M:%S")}] KILL  {tag}  pgid={pgid} after {kill_at}s',
                  flush=True)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                pass
        else:
            print(f'  [WARN] {tag}: cc exited (rc={proc.returncode}) before kill at {kill_at}s — '
                  f'task may be too short for SIGKILL', flush=True)

        observe_s = budget_min * 60
        print(f'  observe {tag}: sleeping {observe_s}s for sacct settle...', flush=True)
        await asyncio.sleep(observe_s)

        dt = time.time() - t0
        print(f'[{time.strftime("%H:%M:%S")}] END   {tag}  elapsed={dt:.0f}s', flush=True)


async def main():
    await asyncio.gather(*(run_trial(*t) for t in TUPLES), return_exceptions=True)
    print(f'[{time.strftime("%H:%M:%S")}] ALL DONE — {len(TUPLES)} trials', flush=True)
    print(f'  → finalize_cell.py over {RUNS_ROOT}/B6_cc_*/cc_runs/paper-claude-code-*', flush=True)
    print(f'  → re-run analyze_paper_numbers.py to refresh B6 cc N/27', flush=True)


if __name__ == '__main__':
    sys.exit(asyncio.run(main()) or 0)
