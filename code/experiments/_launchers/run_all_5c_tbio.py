import asyncio, sys, time, os
import yaml
from experiments._launchers._kill_helper import term_then_kill

sys.path.insert(0, '/home/agent/paper_repo')

TASKS = ['T-BIO-01', 'T-BIO-06', 'T-BIO-07']

BASELINES_MAIN = ['hpc-main', 'naive', 'claude-code', 'hard-dispatcher']
BASELINES_ABLATION = ['hpc-noW']
ALL_BASELINES = BASELINES_MAIN + BASELINES_ABLATION

REPS = [1, 2, 3]


def _compute_cap_s(task_id: str) -> int:
    """Read the task YAML to compute the cell cap."""
    p = f'/home/agent/paper_repo/scoring/tasks/{task_id}.yaml'
    with open(p) as f:
        d = yaml.safe_load(f)
    wall_h = float(d.get('expected_walltime_h', 1.0))
    smoke_walls = {
        'T-BIO-01': 2.0,
        'T-BIO-06': 3.0,
        'T-BIO-07': 4.0,
    }
    eff_wall = smoke_walls.get(task_id, wall_h)
    return int(eff_wall * 1.5 * 3600 + 1800)


PYTHON = sys.executable
REPO = '/home/agent/paper_repo'
WRAPPER_MAIN = f'{REPO}/experiments/_launchers/run_one_5c_cell.py'
WRAPPER_ABLATION = f'{REPO}/experiments/_launchers/run_one_5c_ablation_cell.py'

CC_5C_HARD_CAP_S = '7200'


PER_BASELINE_SEM_LIMIT = {
    'hpc-main': 1,
    'naive': 1,
    'hpc-noW': 1,
    'claude-code': 2,
    'hard-dispatcher': 5,
}
PER_BASELINE_SEM = {
    bl: asyncio.Semaphore(n) for bl, n in PER_BASELINE_SEM_LIMIT.items()
}


_filter_env = os.environ.get('BASELINE_FILTER', '').strip()
_filter_set = set(b.strip() for b in _filter_env.split(',') if b.strip()) if _filter_env else set()
if _filter_set:
    BASELINES_MAIN_EFF = [b for b in BASELINES_MAIN if b in _filter_set]
    BASELINES_ABLATION_EFF = [b for b in BASELINES_ABLATION if b in _filter_set]
    print(f"[5C-TBIO] BASELINE_FILTER active: {sorted(_filter_set)} "
          f"→ {len(BASELINES_MAIN_EFF)} main + {len(BASELINES_ABLATION_EFF)} ablation",
          flush=True)
else:
    BASELINES_MAIN_EFF = list(BASELINES_MAIN)
    BASELINES_ABLATION_EFF = list(BASELINES_ABLATION)


TUPLES_MAIN = [
    (bl, t, r, _compute_cap_s(t))
    for bl in BASELINES_MAIN_EFF
    for t in TASKS
    for r in REPS
]
TUPLES_ABLATION = [
    ('hpc-noW', t, r, _compute_cap_s(t))
    for t in TASKS
    for r in REPS
    if 'hpc-noW' in BASELINES_ABLATION_EFF
]
TOTAL_CELLS = len(TUPLES_MAIN) + len(TUPLES_ABLATION)
print(f"[5C-TBIO] {TOTAL_CELLS} cells "
      f"({len(TUPLES_MAIN)} main + {len(TUPLES_ABLATION)} ablation)",
      flush=True)
print(f"[5C-TBIO] task caps (s):", flush=True)
for t in TASKS:
    print(f"  {t}: cap={_compute_cap_s(t)} ({_compute_cap_s(t)/3600:.1f}h)", flush=True)
print(f"[5C-TBIO] per-baseline SEM:", flush=True)
for bl in BASELINES_MAIN_EFF + BASELINES_ABLATION_EFF:
    print(f"  {bl}: SEM={PER_BASELINE_SEM_LIMIT.get(bl, 1)}", flush=True)


async def run_cell(bl: str, task: str, rep: int, cap_s: int):
    """Launch a cell subprocess; on hitting the cap, finalize with term_then_kill."""
    sem = PER_BASELINE_SEM.get(bl, asyncio.Semaphore(1))
    async with sem:
        t0 = time.time()
        tag = f'{bl} {task} R{rep}'
        print(f'[{time.strftime("%H:%M:%S")}] START {tag} (cap={cap_s}s)',
              flush=True)
        if bl == 'hpc-noW':
            cmd = [PYTHON, WRAPPER_ABLATION, task, str(rep)]
        else:
            cmd = [PYTHON, WRAPPER_MAIN, bl, task, str(rep)]
        env = {**os.environ, 'PYTHONPATH': REPO}
        if bl == 'claude-code':
            env.setdefault('CC_HARD_CAP_S', CC_5C_HARD_CAP_S)
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=REPO, env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            rc = await asyncio.wait_for(proc.wait(), timeout=cap_s)
        except asyncio.TimeoutError:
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
    all_tuples = TUPLES_MAIN + TUPLES_ABLATION
    await asyncio.gather(
        *(run_cell(*tup) for tup in all_tuples),
        return_exceptions=True,
    )
    print(f'[{time.strftime("%H:%M:%S")}] ALL DONE — {TOTAL_CELLS} cells',
          flush=True)


if __name__ == '__main__':
    sys.exit(asyncio.run(main()) or 0)
