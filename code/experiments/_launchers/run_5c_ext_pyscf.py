import asyncio, sys, time, os
from experiments._launchers._kill_helper import term_then_kill

sys.path.insert(0, '/home/agent/paper_repo')

CONDITIONS = [
    ('hpc-main', 'T-CHEM-01'),
    ('hpc-main', 'T-CHEM-01-WITH-PYSCF'),
]
REPS = [1, 2, 3]

TUPLES = [(bl, t, r) for bl, t in CONDITIONS for r in REPS]
print(f"[5C-EXT] {len(TUPLES)} cells (2 conditions × 3 rep × hpc-main)", flush=True)

SEM = asyncio.Semaphore(1)
PYTHON = sys.executable
REPO = '/home/agent/paper_repo'
WRAPPER = f'{REPO}/experiments/_launchers/run_one_5c_ext_cell.py'

CELL_CAP_S = 90 * 60


async def run_cell(bl: str, task: str, rep: int):
    async with SEM:
        t0 = time.time()
        tag = f'{bl} {task} R{rep}'
        print(f'[{time.strftime("%H:%M:%S")}] START {tag} (cap={CELL_CAP_S}s)',
              flush=True)
        cmd = [PYTHON, WRAPPER, bl, task, str(rep)]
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
    print(f'[{time.strftime("%H:%M:%S")}] ALL DONE — {len(TUPLES)} cells', flush=True)


if __name__ == '__main__':
    sys.exit(asyncio.run(main()) or 0)
