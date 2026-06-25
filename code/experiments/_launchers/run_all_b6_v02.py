import asyncio, sys, time, os
from experiments._launchers._kill_helper import term_then_kill


TASK_KILL_MATRIX = [
    ('T-CHEM-01', 'S', [(30, 5), (90, 5), (180, 5)]),
    ('T-CHEM-04', 'M', [(60, 15), (300, 15), (900, 15)]),
    ('T-PHYS-07', 'L', [(90, 60), (600, 60), (1800, 60)]),
]
REPS = [1, 2, 3]

TUPLES = [
    (task, lc, kill_at, budget, rep)
    for task, lc, kill_list in TASK_KILL_MATRIX
    for (kill_at, budget) in kill_list
    for rep in REPS
]

print(f"[B6-v0.2] {len(TUPLES)} trials (3 task class x 3 kill x 3 reps)", flush=True)
SEM = asyncio.Semaphore(3)
PYTHON = sys.executable
REPO = "/home/agent/paper_repo"


def trial_cap_s(kill_at: int, budget_min: int) -> int:
    return kill_at + budget_min * 60 + 5 * 60


async def run_trial(task: str, lc: str, kill_at: int, budget_min: int, rep: int):
    async with SEM:
        t0 = time.time()
        tag = f"{lc}:{task} kill@{kill_at}s R{rep} (budget={budget_min}min)"
        print(f"[{time.strftime('%H:%M:%S')}] START {tag}", flush=True)
        cmd = [
            PYTHON, "-m", "experiments.driver_kill_harness",
            "--task", task,
            "--kill-at", str(kill_at),
            "--replicate", str(rep),
            "--wallclock-budget-min", str(budget_min),
            "--runs-root", "data/runs_b6",
            "--fork-user-password", "CHANGEME_PAPER_USER_PASSWORD",
        ]
        env = {**os.environ, "PYTHONPATH": REPO}
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=REPO, env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        cap = trial_cap_s(kill_at, budget_min)
        try:
            rc = await asyncio.wait_for(proc.wait(), timeout=cap)
        except asyncio.TimeoutError:
            await term_then_kill(proc, term_grace_s=60.0)
            print(f"[{time.strftime('%H:%M:%S')}] TIMEOUT {tag}  elapsed={time.time()-t0:.0f}s", flush=True)
            return
        dt = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] END   {tag}  rc={rc}  elapsed={dt:.0f}s", flush=True)


async def main():
    await asyncio.gather(*(run_trial(*tup) for tup in TUPLES), return_exceptions=True)
    print(f"[{time.strftime('%H:%M:%S')}] ALL DONE", flush=True)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()) or 0)
