import sys, asyncio

sys.path.insert(0, '/home/agent/paper_repo')
from driver.config import build_b2_config
from driver.orchestrate import main_async, build_argparser


def main():
    bl, task, rep = sys.argv[1], sys.argv[2], int(sys.argv[3])
    parser = build_argparser()
    args = parser.parse_args([
        '--tasks-dir', '/home/agent/paper_repo/scoring/tasks/',
        '--runs-dir',  '/home/agent/paper_repo/data/runs_5c_ext_pyscf/',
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
        runs_dir=args.runs_dir,
        only_baselines=(bl,),
        only_tasks=(task,),
        only_replicates=(rep,),
        task_concurrency=1,
        paper_user_password='CHANGEME_PAPER_USER_PASSWORD',
    )
    return asyncio.run(main_async(cfg, args))


if __name__ == "__main__":
    sys.exit(main() or 0)
