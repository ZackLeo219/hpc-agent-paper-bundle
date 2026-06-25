import asyncio, sys, time, os
from experiments._launchers._kill_helper import term_then_kill

sys.path.insert(0, '/home/agent/paper_repo')

# 8 B2 fault tasks
TASKS = [f'B2-F{i}' for i in range(1, 9)]

BASELINE = 'claude-code'
REPS = [1, 2, 3]

TUPLES = [(BASELINE, t, r) for t in TASKS for r in REPS]

print(f"[B2-CC-RERUN] {len(TUPLES)} cells "
      f"(claude-code x 8 task x 3 rep, 90min cap, streaming flag)",
      flush=True)
SEM = asyncio.Semaphore(3)
PYTHON = sys.executable
REPO = '/home/agent/paper_repo'
RUNS_DIR = f'{REPO}/data/runs_b2_cc_rerun_90min'
CELL_CAP_S = 90 * 60   


async def run_cell(bl: str, task: str, rep: int):
    """Run one cell. Wraps driver.orchestrate's main_async with a runs-dir redirect."""
    async with SEM:
        t0 = time.time()
        tag = f'{bl} {task} R{rep}'
        print(f'[{time.strftime("%H:%M:%S")}] START {tag} (cap={CELL_CAP_S}s)',
              flush=True)
        cmd = [
            PYTHON,
            '-c',
            f"""
import sys, asyncio
sys.path.insert(0, '{REPO}')
from driver.config import build_b2_config
from driver.orchestrate import main_async, build_argparser
parser = build_argparser()
args = parser.parse_args([
    '--tasks-dir', '{REPO}/scoring/tasks_b2/',
    '--runs-dir',  '{RUNS_DIR}/',
    '--baselines', '{bl}',
    '--tasks', '{task}',
    '--replicates', '{rep}',
    '--task-concurrency', '1',
    '--skip-scoring',
    '--paper-user-password', 'CHANGEME_PAPER_USER_PASSWORD',
])
cfg = build_b2_config(
    tasks_dir=args.tasks_dir,
    runs_dir=args.runs_dir,
    only_baselines=('{bl}',),
    only_tasks=('{task}',),
    only_replicates=({rep},),
    task_concurrency=1,
    paper_user_password='CHANGEME_PAPER_USER_PASSWORD',
)
sys.exit(asyncio.run(main_async(cfg, args)) or 0)
""",
        ]
        env = {**os.environ, 'PYTHONPATH': REPO}
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=REPO, env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            rc = await asyncio.wait_for(proc.wait(), timeout=CELL_CAP_S)
        except asyncio.TimeoutError:
            # Hit the 90min cap: SIGTERM the whole pgrp + 60s grace + SIGKILL
            await term_then_kill(proc, term_grace_s=60.0)
            print(f'[{time.strftime("%H:%M:%S")}] TIMEOUT {tag}  '
                  f'elapsed={time.time()-t0:.0f}s',
                  flush=True)
            return
        dt = time.time() - t0
        print(f'[{time.strftime("%H:%M:%S")}] END   {tag}  rc={rc}  '
              f'elapsed={dt:.0f}s',
              flush=True)


async def main():
    await asyncio.gather(*(run_cell(*tup) for tup in TUPLES),
                        return_exceptions=True)
    print(f'[{time.strftime("%H:%M:%S")}] ALL DONE — {len(TUPLES)} cells',
          flush=True)


if __name__ == '__main__':
    sys.exit(asyncio.run(main()) or 0)
