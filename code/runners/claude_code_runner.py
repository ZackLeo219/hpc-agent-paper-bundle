"""claude_code_runner — Anthropic Claude Code, run via the local `claude` CLI."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import shutil
import time
from pathlib import Path

from runners.base_runner import BaseRunner, RunResult, TaskSpec

log = logging.getLogger("runners.claude_code")


_CLAUDE_CODE_USER_PROMPT_TPL = (
    "You are running as the `claude-code` baseline in an HPC agent benchmark.\n"
    "\n"
    "{benchmark_block}"
    "Task ID: {task_id}\n"
    "Description:\n{description}\n"
    "\n"
    "{required_files_block}"
    "Constraints:\n"
    "- Place all outputs under: {workspace}\n"
    "- Use ssh alias `cluster` for cluster commands "
    "(e.g. `ssh cluster 'sbatch ...'` or `ssh cluster 'sacct -j ... -P'`).\n"
    "- Use sbatch / sacct / squeue / module on the cluster; do NOT run compute "
    "directly on the login node.\n"
    "- Do not ask the user clarifying questions; pick reasonable defaults.\n"
    "- Do not start interactive sessions (no `srun --pty`, no `vim`, no REPL).\n"
    "- When done, print a brief summary of what was done and where outputs live.\n"
)


def _build_required_files_block(task: "TaskSpec", workspace: str) -> str:
    """Build the expected_files + numerical.source_file hint block for claude."""
    block = ""
    if task.expected_file_paths:
        resolved = [p.replace("<RUN_WORKSPACE>", workspace)
                    for p in task.expected_file_paths]
        block += "Required output files (your sbatch script MUST produce these exact paths):\n"
        for p in resolved:
            block += f"  - {p}\n"
        block += "\n"
    if task.numerical_source_file:
        resolved_src = task.numerical_source_file.replace("<RUN_WORKSPACE>", workspace)
        block += (
            f"Numerical metric source file: {resolved_src}\n"
            f"(Compute the task's primary numerical result and ensure it is written "
            f"to that file)"
        )
        if task.numerical_metric_hint:
            block += f" — metric name: '{task.numerical_metric_hint}'.\n"
        else:
            block += ".\n"
        block += "\n"
    return block


class ClaudeCodeRunner(BaseRunner):
    """Run the Anthropic Claude Code baseline via the local `claude` CLI."""

    BASELINE_SHORT = "claude-code"
    PROVIDER = "anthropic"

    async def run(
        self,
        task: TaskSpec,
        run_id: str,
        run_dir: Path,
        replicate: int = 1,
    ) -> RunResult:
        tw = self._make_trace_writer(task, run_id, run_dir, replicate)
        tw.start()
        sbatch_ledger: list[str] = []
        ended_reason = "complete"
        err = ""
        turn_count = 0
        try:
            import os as _os
            claude_bin = _os.environ.get("PAPER_CC_BIN") or shutil.which("claude")
            if not claude_bin:
                err = (
                    "local `claude` CLI not found on PATH; "
                    "claude-code baseline cannot run (skipping)"
                )
                tw.add_event(kind="paper_claude_cli_missing", path_searched="PATH")
                ended_reason = "error"
                log.warning("[%s] %s", run_id, err)
                return RunResult(
                    run_id=run_id, baseline=self.BASELINE_SHORT, task_id=task.task_id,
                    replicate=replicate, run_dir=run_dir, ended_reason=ended_reason,
                    turn_count=0, sbatch_count=0, error=err,
                )

            workspace = f"$HOME/hpc_workspace/paper-runs/{run_id}"
            from runners.base_runner import build_benchmark_mode_block
            user_prompt = _CLAUDE_CODE_USER_PROMPT_TPL.format(
                task_id=task.task_id,
                description=task.description,
                workspace=workspace,
                required_files_block=_build_required_files_block(task, workspace),
                benchmark_block=build_benchmark_mode_block(task),
            )

            local_cwd = run_dir / "claude_cwd"
            local_cwd.mkdir(parents=True, exist_ok=True)

            timeout_s = max(600.0, task.expected_walltime_h * 3600.0 + 1800.0)
            tw.add_event(
                kind="paper_claude_cli_start",
                cli=claude_bin,
                local_cwd=str(local_cwd),
                workspace=workspace,
                timeout_s=timeout_s,
            )

            t0 = time.time()
            import os as _os
            cc_effort = _os.environ.get("PAPER_CC_EFFORT", "max")
            cmd = [claude_bin, "--print",
                   "--output-format", "stream-json",
                   "--verbose",
                   "--include-partial-messages",
                   "--model", "opus", "--effort", cc_effort, user_prompt]
            stdout_text = ""
            stderr_text = ""
            rc = -1
            timed_out = False
            import os as _os_env
            _hard_cap_s = float(_os_env.environ.get("CC_HARD_CAP_S", "1800"))
            effective_timeout = min(timeout_s, _hard_cap_s)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(local_cwd),
                    env={**os.environ},
                    start_new_session=True,
                )
                stdout_path = run_dir / "claude_stdout.txt"
                stderr_path = run_dir / "claude_stderr.txt"
                try:
                    async def _drain(stream, path):
                        if stream is None: return
                        with open(path, "wb") as f:
                            while True:
                                chunk = await stream.read(4096)
                                if not chunk: break
                                f.write(chunk)
                                f.flush()
                    drain_out = asyncio.create_task(_drain(proc.stdout, stdout_path))
                    drain_err = asyncio.create_task(_drain(proc.stderr, stderr_path))
                    await asyncio.wait_for(proc.wait(), timeout=effective_timeout)
                    await asyncio.gather(drain_out, drain_err)
                except asyncio.TimeoutError:
                    timed_out = True
                    from experiments._launchers._kill_helper import term_then_kill
                    await term_then_kill(proc, term_grace_s=60.0)
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(drain_out, drain_err), timeout=10,
                        )
                    except (asyncio.TimeoutError, Exception):
                        drain_out.cancel(); drain_err.cancel()
                stdout_b = stdout_path.read_bytes() if stdout_path.exists() else b""
                stderr_b = stderr_path.read_bytes() if stderr_path.exists() else b""
                stdout_text = (stdout_b or b"").decode("utf-8", errors="replace")
                stderr_text = (stderr_b or b"").decode("utf-8", errors="replace")
                rc = proc.returncode if proc.returncode is not None else -1
            except FileNotFoundError as e:
                rc = 127
                stderr_text = f"claude CLI exec failed: {e}"

            elapsed = time.time() - t0
            if timed_out:
                ended_reason = "timeout"
                err = "claude CLI timeout"
            elif rc != 0:
                ended_reason = "error"
                err = f"claude CLI rc={rc} stderr={stderr_text[:300]}"
            tw.add_event(
                kind="paper_claude_cli_end",
                rc=rc,
                duration_s=round(elapsed, 2),
                stdout_bytes=len(stdout_text),
                stderr_bytes=len(stderr_text),
                timed_out=timed_out,
            )

            cli_result_text = ""
            llm_in_tokens = 0
            llm_out_tokens = 0
            num_turns_from_cli = 0
            session_id = ""
            agent_terminal = False
            parsed_lines = 0
            for line in stdout_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    j = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                parsed_lines += 1
                t = j.get("type", "")
                if not session_id:
                    session_id = str(j.get("session_id", "") or "")
                if t == "result":
                    agent_terminal = True
                    cli_result_text = str(j.get("result", "") or "")
                    u = j.get("usage", {}) or {}
                    llm_in_tokens = int(u.get("input_tokens", 0)) + \
                                    int(u.get("cache_read_input_tokens", 0)) + \
                                    int(u.get("cache_creation_input_tokens", 0))
                    llm_out_tokens = int(u.get("output_tokens", 0))
                    num_turns_from_cli = int(j.get("num_turns", 1))
                    tw.add_event(
                        kind="paper_claude_cli_usage",
                        input_tokens=u.get("input_tokens", 0),
                        cache_read_input_tokens=u.get("cache_read_input_tokens", 0),
                        cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0),
                        output_tokens=u.get("output_tokens", 0),
                        session_id=session_id,
                        num_turns=num_turns_from_cli,
                        agent_terminal=True,
                    )

            if parsed_lines == 0:
                tw.add_event(
                    kind="paper_claude_cli_json_parse_fail",
                    stdout_head=stdout_text[:200],
                )
            elif not agent_terminal:
                tw.add_event(
                    kind="paper_claude_cli_partial",
                    parsed_lines=parsed_lines,
                    agent_terminal=False,
                )
                cli_result_text = stdout_text[:8000]

            tw.add_turn(
                turn_id=0,
                ai_message_preview=cli_result_text[:8000],
                llm_in_tokens=llm_in_tokens,
                llm_out_tokens=llm_out_tokens,
                duration_s=elapsed,
                tool_calls=[],
                kind="normal",
            )
            turn_count = num_turns_from_cli

            try:
                (run_dir / "claude_stdout.txt").write_text(stdout_text, encoding="utf-8")
                if stderr_text:
                    (run_dir / "claude_stderr.txt").write_text(stderr_text, encoding="utf-8")
            except Exception:
                pass

            import re as _re
            jid_candidates: list[str] = []
            for m in _re.finditer(r"Submitted batch job\s+(\d+)", stdout_text):
                jid_candidates.append(m.group(1))
            for m in _re.finditer(
                r"(?:Job|job|job_id|JobID)[:\s=`'\"*]+(\d{4,10})", stdout_text,
            ):
                jid_candidates.append(m.group(1))
            seen: set[str] = set()
            for jid in jid_candidates:
                if jid in seen:
                    continue
                seen.add(jid)
                sbatch_ledger.append(jid)
                tw.add_sbatch_jobid(jid, chain_id=jid, partition="")

        except Exception as e:
            log.exception("claude-code run failed: %s", e)
            ended_reason = "error"
            err = str(e)[:500]
        finally:
            await self._collect_sacct(self.sacct_host, sbatch_ledger, tw)
            await self._collect_workdir_meta(
                self.sacct_host,
                f"$HOME/hpc_workspace/paper-runs/{run_id}",
                tw,
            )
            tw.finish(ended_reason=ended_reason)
        return RunResult(
            run_id=run_id,
            baseline=self.BASELINE_SHORT,
            task_id=task.task_id,
            replicate=replicate,
            run_dir=run_dir,
            ended_reason=ended_reason,
            turn_count=turn_count,
            sbatch_count=len(sbatch_ledger),
            error=err,
        )
