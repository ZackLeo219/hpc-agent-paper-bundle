"""naive_runner — agent loop + 5 generic tool. (ablation ladder rung 2)"""
from __future__ import annotations

import logging
from pathlib import Path

from runners.base_runner import (
    BaseRunner,
    RunResult,
    TaskSpec,
    build_user_msg,
    flush_llm_calls,
    llm_cumulative_usage_dict,
    per_run_workspace,
)
from runners.shared.agent_loop import AgentLoopConfig, run_agent_loop
from runners.shared.hpc_tools import build_naive_tools

log = logging.getLogger("runners.naive")


class NaiveRunner(BaseRunner):
    BASELINE_SHORT = "naive"
    PROVIDER = "openai"
    SYSTEM_PROMPT = (
        "You are an HPC task agent. You have access to 5 tools: ssh_run, sbatch_submit, "
        "sbatch_check, read_file, write_file. Use them to complete the user's task. "
        "Do not ask clarifying questions; pick reasonable defaults and execute. "
        "Place outputs under $HOME/hpc_workspace/outputs/<task_id>/. "
        "When you submit an sbatch job, periodically check its state with sbatch_check "
        "before declaring the task done. When all expected outputs are produced, finish "
        "with a brief summary."
    )

    async def run(
        self,
        task: TaskSpec,
        run_id: str,
        run_dir: Path,
        replicate: int = 1,
    ) -> RunResult:
        tw = self._make_trace_writer(task, run_id, run_dir, replicate)
        tw.start()
        llm = self._make_llm_client()
        sbatch_ledger: list[str] = []
        ended_reason = "complete"
        err = ""
        loop_result = None
        try:
            tools = build_naive_tools(
                sacct_host=self.sacct_host,
                task_id=task.task_id,
                sbatch_ledger=sbatch_ledger,
                trace_writer=tw,
            )
            config = AgentLoopConfig(
                system_prompt=self.SYSTEM_PROMPT,
                tools=tools,
                max_turn=task.max_turn,
                timeout_s=max(600.0, task.expected_walltime_h * 3600.0 + 1800.0),
                provider=self.PROVIDER,
            )
            user_msg = build_user_msg(task, run_id)
            loop_result = await run_agent_loop(
                llm=llm,
                user_message=user_msg,
                config=config,
                trace_writer=tw,
                seed=replicate,
            )
            if loop_result.timed_out:
                ended_reason = "timeout"
                err = "agent loop timed out"
            elif loop_result.error:
                ended_reason = "error"
                err = loop_result.error
        except Exception as e:
            log.exception("naive run failed: %s", e)
            ended_reason = "error"
            err = str(e)
        finally:
            await self._collect_sacct(self.sacct_host, sbatch_ledger, tw)
            await self._collect_workdir_meta(
                self.sacct_host,
                per_run_workspace(run_id),
                tw,
            )
            flush_llm_calls(llm, tw)
            tw.finish(
                ended_reason=ended_reason,
                cumulative_usage=llm_cumulative_usage_dict(llm),
            )
        return RunResult(
            run_id=run_id,
            baseline=self.BASELINE_SHORT,
            task_id=task.task_id,
            replicate=replicate,
            run_dir=run_dir,
            ended_reason=ended_reason,
            turn_count=loop_result.turn_count if loop_result else 0,
            sbatch_count=len(sbatch_ledger),
            error=err,
        )
