"""orchestrate — multi-baseline experiment scheduler."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import yaml  # type: ignore[import-untyped]

_PAPER_ROOT = Path(__file__).resolve().parent.parent
if str(_PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PAPER_ROOT))

from driver.config import (
    BaselineConfig,
    OrchestratorConfig,
    build_default_config,
    build_runner,
)
from driver.retry import is_transient, run_with_retry
from runners.base_runner import RunResult, TaskSpec
from runners.shared.semaphore import configure_llm_semaphores

log = logging.getLogger("driver.orchestrate")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="hpc-agent paper experiment driver",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--runs-dir", default="/home/agent/paper_repo/data/runs/")
    p.add_argument("--tasks-dir", default="/home/agent/paper_repo/scoring/tasks/")
    p.add_argument("--baselines", default="",
                   help="only run these baselines, comma-separated. empty -> all default baselines.")
    p.add_argument("--tasks", default="",
                   help="only run these task_id, comma-separated. empty -> all tasks in tasks-dir.")
    p.add_argument("--replicates", default="",
                   help="only run these replicates (1,2,3), comma-separated. empty -> all 3.")
    p.add_argument("--task-concurrency", type=int, default=30)
    p.add_argument("--llm-concurrency-openai", type=int, default=5)
    p.add_argument("--llm-concurrency-anthropic", type=int, default=100)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--shuffle", action="store_true", default=True,
                   help="random shuffle (b, t, r) tuples to mix baseline.")
    p.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    p.add_argument("--checkpoint-resume", dest="checkpoint_resume",
                   action="store_true", default=True,
                   help="skip run_id already recorded in done_runs.txt.")
    p.add_argument("--no-checkpoint-resume", dest="checkpoint_resume",
                   action="store_false",
                   help="disable done_runs.txt skip; required for single-cell wrapper.")
    p.add_argument("--dry-run", action="store_true",
                   help="list the plan only, do not actually run.")
    p.add_argument("--skip-scoring", action="store_true",
                   help="do not call scoring/eval_all.py after running.")
    p.add_argument("--fork-base-url", default="http://localhost:12024",
                   help="paper primary copy (watcher-on, used by hpc-main)")
    p.add_argument("--paper-user-email", default="paper@example.com",
                   help="bootstrap user email for paper primary copy")
    p.add_argument("--paper-user-password", default=os.getenv("PAPER_USER_PASSWORD", ""))
    p.add_argument("--fork-base-url-now", default="http://localhost:24025",
                   help="paper-2 copy (watcher-off, used by hpc-noW)")
    p.add_argument("--paper-user-email-now", default="paper-smoke-2@example.com",
                   help="bootstrap user email for paper-2 copy")
    return p


def load_task_specs(tasks_dir: Path, only_tasks: Iterable[str] = ()) -> list[TaskSpec]:
    """Read tasks/*.yaml into a list of TaskSpec, without importing the heavy scoring.base dependency."""
    specs: list[TaskSpec] = []
    only_set = set(only_tasks)
    yaml_files = sorted(set(
        list(tasks_dir.glob("T-*.yaml"))
        + list(tasks_dir.glob("B[12]-*.yaml"))
    ))
    for yp in yaml_files:
        try:
            raw = yaml.safe_load(yp.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("yaml parse failed: %s err=%s", yp, e)
            continue
        if only_set and raw.get("task_id") not in only_set:
            continue

        expected_paths: list[str] = []
        for ef in raw.get("expected_files", []) or []:
            if isinstance(ef, dict):
                p = ef.get("path", "")
            elif isinstance(ef, str):
                p = ef
            else:
                p = ""
            if p:
                expected_paths.append(p)

        num_src = ""
        num_metric = ""
        nraw = raw.get("numerical") or {}
        if isinstance(nraw, dict):
            num_src = str(nraw.get("source_file", "") or "")
            num_metric = str(nraw.get("metric_name", "") or "")

        specs.append(TaskSpec(
            task_id=raw.get("task_id", yp.stem),
            domain=raw.get("domain", "base"),
            description=raw.get("description", ""),
            length_class=raw.get("length_class", "S"),
            has_chain=bool(raw.get("has_chain", False)),
            has_fault=bool(raw.get("has_fault", False)),
            fault_type=str(raw.get("fault_type", "")),
            expected_walltime_h=float(raw.get("expected_walltime_h", 1.0)),
            max_turn=int(raw.get("max_turn", 50)),
            sacct_host=raw.get("sacct_host", "cluster"),
            yaml_path=str(yp),
            expected_file_paths=expected_paths,
            numerical_source_file=num_src,
            numerical_metric_hint=num_metric,
            benchmark_mode=str(raw.get("benchmark_mode", "production")),
            production_params=raw.get("production_params") or {},
            smoke_params=raw.get("smoke_params"),
        ))
    return specs


def build_plan(
    baselines: list[BaselineConfig],
    tasks: list[TaskSpec],
    replicate_ids: Iterable[int],
    shuffle: bool = True,
) -> list[tuple[BaselineConfig, TaskSpec, int]]:
    rs = list(replicate_ids)
    plan = [(b, t, r) for b in baselines for t in tasks for r in rs]
    if shuffle:
        random.shuffle(plan)
    return plan


def _checkpoint_path(runs_dir: Path) -> Path:
    return runs_dir / "_driver" / "done_runs.txt"


def load_checkpoint(runs_dir: Path) -> set[str]:
    p = _checkpoint_path(runs_dir)
    if not p.exists():
        return set()
    try:
        return {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    except Exception:
        return set()


def append_checkpoint(runs_dir: Path, run_id: str) -> None:
    p = _checkpoint_path(runs_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("a", encoding="utf-8") as f:
            f.write(run_id + "\n")
    except Exception as e:
        log.warning("append_checkpoint failed: %s", e)


def append_failed(runs_dir: Path, run_id: str, err: str) -> None:
    p = runs_dir / "_driver" / "failed_runs.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with p.open("a", encoding="utf-8") as f:
            f.write(f"{run_id}\t{err[:500]}\n")
    except Exception as e:
        log.warning("append_failed failed: %s", e)


def make_run_id(baseline_short: str, task_id: str, replicate: int) -> str:
    """Format: paper-{baseline}-{task_id}-R{r}-{epoch_int}."""
    ts = int(time.time())
    return f"paper-{baseline_short}-{task_id}-R{replicate}-{ts}"


async def execute_one(
    baseline_cfg: BaselineConfig,
    task: TaskSpec,
    replicate: int,
    cfg: OrchestratorConfig,
    runs_root: Path,
    task_sem: asyncio.Semaphore,
) -> tuple[str, str | None]:
    """Execute a single (baseline, task, replicate). Returns (run_id, err_or_None)."""
    async with task_sem:
        run_id = make_run_id(baseline_cfg.short, task.task_id, replicate)
        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        async def _attempt() -> RunResult:
            runner = build_runner(
                baseline_cfg=baseline_cfg,
                sacct_host=cfg.sacct_host,
                fork_base_url=cfg.fork_base_url,
                paper_user_email=cfg.paper_user_email,
                paper_user_password=cfg.paper_user_password,
                fork_trace_dir=cfg.fork_trace_dir,
                fork_base_url_now=cfg.fork_base_url_now,
                paper_user_email_now=cfg.paper_user_email_now,
            )

            from runners.shared.codex_usage import (
                snapshot_codex_usage, codex_usage_delta,
            )
            uses_codex = baseline_cfg.provider == "openai" and (
                baseline_cfg.endpoint or "").startswith("https://anon-codex-proxy.example.com")
            usage_before = {}
            if uses_codex:
                import os
                api_key = os.getenv(baseline_cfg.api_key_env, "")
                usage_before = await snapshot_codex_usage(
                    api_key, baseline_cfg.endpoint,
                )

            result = await runner.run(
                task=task, run_id=run_id, run_dir=run_dir, replicate=replicate,
            )

            if uses_codex and usage_before:
                import os, json
                api_key = os.getenv(baseline_cfg.api_key_env, "")
                usage_after = await snapshot_codex_usage(
                    api_key, baseline_cfg.endpoint,
                )
                delta = codex_usage_delta(usage_before, usage_after)
                score_path = run_dir / "score.json"
                if delta and score_path.exists():
                    try:
                        s = json.loads(score_path.read_text(encoding="utf-8"))
                        le = s.setdefault("llm_economics", {})
                        le["tokens_in_total"] = delta.get("input_tokens", 0)
                        le["tokens_out_total"] = delta.get("output_tokens", 0)
                        le["tokens_total"] = delta.get("total_tokens", 0)
                        le["cache_read_tokens"] = delta.get("cache_read_tokens", 0)
                        le["llm_calls_count"] = delta.get("requests", 0)
                        le["tokens_source"] = "codex_endpoint_usage_delta"
                        score_path.write_text(
                            json.dumps(s, indent=2), encoding="utf-8",
                        )
                    except Exception as e:
                        log.warning(
                            "score.json token-inject failed for %s: %s",
                            run_id, e,
                        )
            return result

        try:
            result = await run_with_retry(
                _attempt,
                max_retries=cfg.max_retries,
                backoff_s=cfg.retry_backoff_s,
                label=run_id,
            )
            append_checkpoint(runs_root, run_id)
            if result.ended_reason != "complete":
                log.warning(
                    "[done-with-error] %s ended_reason=%s err=%s",
                    run_id, result.ended_reason, result.error,
                )
                append_failed(runs_root, run_id, result.error)
            return run_id, None
        except Exception as e:
            log.error("[final-fail] %s err=%s", run_id, e)
            append_failed(runs_root, run_id, str(e))
            return run_id, str(e)


async def main_async(cfg: OrchestratorConfig, args: argparse.Namespace) -> int:
    runs_root = Path(cfg.runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)

    log_dir = runs_root / "_driver"
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / "driver.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)

    configure_llm_semaphores({
        "openai": cfg.llm_concurrency_openai,
        "anthropic": cfg.llm_concurrency_anthropic,
    })

    only_b = set(cfg.only_baselines)
    if only_b:
        baselines = [b for b in cfg.baselines if b.short in only_b]
    else:
        baselines = cfg.baselines

    tasks = load_task_specs(Path(cfg.tasks_dir), only_tasks=cfg.only_tasks)
    if not tasks:
        log.error("no tasks loaded from %s", cfg.tasks_dir)
        return 2

    reps = cfg.only_replicates or cfg.replicate_ids
    plan = build_plan(baselines, tasks, replicate_ids=reps, shuffle=True)
    log.info(
        "PLAN: %d baseline × %d task × %d replicate = %d runs",
        len(baselines), len(tasks), len(reps), len(plan),
    )

    done = load_checkpoint(runs_root)
    def _tuple_key(b: BaselineConfig, t: TaskSpec, r: int) -> str:
        return f"{b.short}|{t.task_id}|R{r}"

    done_keys = set()
    for done_run_id in done:
        try:
            rest = done_run_id[len("paper-"):]
            parts = rest.rsplit("-", 2)
            if len(parts) != 3:
                continue
            head, r_part, _ts = parts
            tidx = head.find("-T-")
            if tidx < 0:
                continue
            bshort = head[:tidx]
            tid = head[tidx + 1:]
            replicate = int(r_part.lstrip("R"))
            done_keys.add(f"{bshort}|{tid}|R{replicate}")
        except Exception:
            continue

    if args.checkpoint_resume and done_keys:
        before = len(plan)
        plan = [(b, t, r) for (b, t, r) in plan if _tuple_key(b, t, r) not in done_keys]
        log.info("checkpoint: skipping %d already-done runs, %d remain",
                 before - len(plan), len(plan))

    if args.dry_run:
        log.info("DRY RUN — first 20 planned runs:")
        for b, t, r in plan[:20]:
            log.info("  %s | %s | R%d", b.short, t.task_id, r)
        return 0

    if not plan:
        log.info("nothing to do.")
        return 0

    task_sem = asyncio.Semaphore(cfg.task_concurrency)

    log.info(
        "STARTING: %d runs, task_concurrency=%d, openai_sem=%d, anthropic_sem=%d",
        len(plan), cfg.task_concurrency, cfg.llm_concurrency_openai,
        cfg.llm_concurrency_anthropic,
    )

    t0 = time.time()
    coros = [
        execute_one(b, t, r, cfg, runs_root, task_sem)
        for (b, t, r) in plan
    ]
    results = await asyncio.gather(*coros, return_exceptions=True)
    elapsed = time.time() - t0

    ok_count = sum(1 for r in results if isinstance(r, tuple) and r[1] is None)
    fail_count = sum(1 for r in results if isinstance(r, tuple) and r[1] is not None)
    exc_count = sum(1 for r in results if isinstance(r, BaseException))
    log.info(
        "DONE: total=%d ok=%d fail=%d exc=%d elapsed=%.1fs",
        len(results), ok_count, fail_count, exc_count, elapsed,
    )

    if not args.skip_scoring:
        log.info("scoring (eval_all.py) ...")
        try:
            import subprocess
            subprocess.run([
                sys.executable, "-m", "scoring.eval_all",
                "--runs-dir", str(runs_root),
                "--tasks-dir", cfg.tasks_dir,
            ], cwd=str(_PAPER_ROOT), check=False)
        except Exception as e:
            log.warning("eval_all run failed: %s", e)

    return 0 if fail_count == 0 and exc_count == 0 else 1


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    )
    parser = build_argparser()
    args = parser.parse_args()
    cfg = build_default_config(
        runs_dir=args.runs_dir,
        tasks_dir=args.tasks_dir,
        task_concurrency=args.task_concurrency,
        llm_concurrency_openai=args.llm_concurrency_openai,
        llm_concurrency_anthropic=args.llm_concurrency_anthropic,
        max_retries=args.max_retries,
        fork_base_url=args.fork_base_url,
        paper_user_email=args.paper_user_email,
        paper_user_password=args.paper_user_password,
        fork_base_url_now=args.fork_base_url_now,
        paper_user_email_now=args.paper_user_email_now,
    )
    if args.baselines:
        cfg.only_baselines = tuple(s.strip() for s in args.baselines.split(",") if s.strip())
    if args.tasks:
        cfg.only_tasks = tuple(s.strip() for s in args.tasks.split(",") if s.strip())
    if args.replicates:
        cfg.only_replicates = tuple(int(s.strip()) for s in args.replicates.split(",") if s.strip())

    try:
        return asyncio.run(main_async(cfg, args))
    except KeyboardInterrupt:
        log.warning("interrupted by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
