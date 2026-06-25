import sys, asyncio

sys.path.insert(0, '/home/agent/paper_repo')
from driver.config import build_b2_ablation_config
from driver.orchestrate import main_async, build_argparser


def main():
    task, rep = sys.argv[1], int(sys.argv[2])
    parser = build_argparser()
    args = parser.parse_args([
        '--tasks-dir', '/home/agent/paper_repo/scoring/tasks_b2/',
        '--runs-dir', '/home/agent/paper_repo/data/runs_b2_ablation/',
        '--baselines', 'hpc-noW',
        '--tasks', task,
        '--replicates', str(rep),
        '--task-concurrency', '1',
        '--skip-scoring',
        '--paper-user-password', 'CHANGEME_PAPER_USER_PASSWORD',
        '--no-checkpoint-resume',
    ])
    cfg = build_b2_ablation_config(
        tasks_dir=args.tasks_dir,
        runs_dir=args.runs_dir,
        only_baselines=('hpc-noW',),
        only_tasks=(task,),
        only_replicates=(rep,),
        task_concurrency=1,
        paper_user_password='CHANGEME_PAPER_USER_PASSWORD',
    )
    return asyncio.run(main_async(cfg, args))


if __name__ == "__main__":
    sys.exit(main() or 0)
