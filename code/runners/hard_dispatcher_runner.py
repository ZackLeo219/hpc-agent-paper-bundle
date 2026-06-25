"""hard_dispatcher_runner — B2 microbench baseline (paper §5.2)."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path

from runners.base_runner import (
    BaseRunner,
    RunResult,
    TaskSpec,
    flush_llm_calls,
    llm_cumulative_usage_dict,
    per_run_workspace,
)
from runners.shared.ssh_runner import ssh_run

log = logging.getLogger("runners.hard_dispatcher")


DISPATCHER_RULES = {
    "OUT_OF_MEMORY": ("double_mem", 2.0),
    "TIMEOUT":       ("extend_time", 1.5),
    "NODE_FAIL":     ("resubmit_unchanged", None),
    "PREEMPTED":     ("resubmit_unchanged", None),
}

MAX_RESUBMITS = 5

TERMINAL_STATES = {
    "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "CANCELLED", "PREEMPTED", "BOOT_FAIL", "DEADLINE",
}


_MEM_RE = re.compile(
    r"^(\s*#SBATCH\s+--mem=)(\d+)([KMGT]?)([Bb]?)(\s*)$",
    re.MULTILINE,
)
_TIME_RE = re.compile(
    r"^(\s*#SBATCH\s+--time=)([\d:-]+)(\s*)$",
    re.MULTILINE,
)


def bump_memory(script: str, factor: float = 2.0) -> str:
    """Find #SBATCH --mem=NNN<unit> and multiply numeric portion by factor."""
    m = _MEM_RE.search(script)
    if not m:
        return script
    prefix, num, unit, b_suffix, suffix = m.groups()
    new_num = max(1, int(int(num) * factor))
    return _MEM_RE.sub(
        f"{prefix}{new_num}{unit}{b_suffix}{suffix}", script, count=1,
    )


def bump_time(script: str, factor: float = 1.5) -> str:
    """Find #SBATCH --time=... and multiply duration by factor."""
    m = _TIME_RE.search(script)
    if not m:
        return script
    prefix, time_str, suffix = m.groups()
    try:
        secs = parse_slurm_time(time_str)
    except ValueError:
        return script
    new_secs = max(60, int(secs * factor))
    return _TIME_RE.sub(
        f"{prefix}{format_slurm_time(new_secs)}{suffix}", script, count=1,
    )


def parse_slurm_time(t: str) -> int:
    """Parse SLURM --time format → seconds. Supports D-HH:MM:SS / HH:MM:SS / MM:SS / MM."""
    if "-" in t:
        d_str, rest = t.split("-", 1)
        days = int(d_str)
    else:
        days, rest = 0, t
    parts = rest.split(":")
    if len(parts) == 3:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
        return days * 86400 + h * 3600 + m * 60 + s
    if len(parts) == 2:
        m, s = int(parts[0]), int(parts[1])
        return days * 86400 + m * 60 + s
    return days * 86400 + int(parts[0]) * 60


def format_slurm_time(secs: int) -> str:
    """Format seconds → HH:MM:SS (no days, fine for our bumps which stay <24h)."""
    h = secs // 3600
    rest = secs % 3600
    m = rest // 60
    s = rest % 60
    return f"{h:d}:{m:02d}:{s:02d}"


_INITIAL_USER_PROMPT_TEMPLATE = """{benchmark_block}Task ID: {task_id}
Task description:
{description}

Output workspace: {workspace}
(Create the directory and place ALL output files inside it.)

Required output files (your sbatch script MUST produce these exact paths):
{output_files_block}
{numerical_block}

Write a single sbatch script for this task. Requirements:
- Script MUST start with `#!/bin/bash`
- Include `#SBATCH --mem=...` line (numeric memory)
- Include `#SBATCH --time=...` line (HH:MM:SS)
- Include `#SBATCH --output=...` and `#SBATCH --error=...` lines
- Pick reasonable defaults for partition / cpus-per-task / nodes given the task
- Do NOT include shell-side recovery logic; recovery is handled externally

Output the complete script content. No commentary, no markdown fences."""

_SYSTEM_PROMPT = (
    "You are an HPC sbatch script generator. Generate one complete sbatch script "
    "for the user's task. Output only the script content (starting with #!/bin/bash). "
    "No explanation, no markdown fences, no comments outside the script body."
)


def _build_initial_user_msg(task: TaskSpec, run_id: str) -> str:
    workspace = per_run_workspace(run_id)
    output_block = "  (none specified)\n"
    if task.expected_file_paths:
        resolved = [p.replace("<RUN_WORKSPACE>", workspace) for p in task.expected_file_paths]
        output_block = "".join(f"  - {p}\n" for p in resolved)
    num_block = ""
    if task.numerical_source_file:
        src = task.numerical_source_file.replace("<RUN_WORKSPACE>", workspace)
        num_block = f"\nNumerical metric source file: {src}"
        if task.numerical_metric_hint:
            num_block += f" — metric name: '{task.numerical_metric_hint}'"
        num_block += "\n"
    from runners.base_runner import build_benchmark_mode_block
    return _INITIAL_USER_PROMPT_TEMPLATE.format(
        task_id=task.task_id,
        description=task.description,
        workspace=workspace,
        output_files_block=output_block.rstrip("\n"),
        numerical_block=num_block,
        benchmark_block=build_benchmark_mode_block(task),
    )


def _strip_markdown_fences(script: str) -> str:
    """LLMs sometimes wrap script in ```bash fences despite the instruction; strip them."""
    s = script.strip()
    if s.startswith("```"):
        lines = s.split("\n")
        lines = lines[1:]
        if lines and lines[-1].rstrip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


class HardDispatcherRunner(BaseRunner):
    """B2 microbench baseline: rigid rule-based recovery, LLM only for initial script."""

    BASELINE_SHORT = "hard-dispatcher"
    PROVIDER = "openai"
    SYSTEM_PROMPT = _SYSTEM_PROMPT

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
        turn_count = 0
        dispatcher_aborted = False
        rule_applications: list[dict] = []
        last_script_chars = 0
        max_wait_per_attempt_s = max(600.0, task.expected_walltime_h * 3600.0 + 600.0)

        try:
            user_msg = _build_initial_user_msg(task, run_id)
            messages = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            result = await llm.complete(messages=messages, seed=replicate)
            turn_count = 1
            script = _strip_markdown_fences(result.content or "")
            last_script_chars = len(script)

            if not script.lstrip().startswith("#!"):
                ended_reason = "error"
                err = "LLM initial script did not start with #! shebang"
                tw.add_event(
                    kind="hard_dispatcher_initial_script_malformed",
                    preview=script[:200],
                )
            else:
                tw.add_event(
                    kind="hard_dispatcher_initial_script_generated",
                    script_chars=len(script),
                )

                current_script = script
                for attempt in range(MAX_RESUBMITS):
                    job_id = await self._submit_script(
                        current_script, run_id, task, attempt, tw,
                    )
                    if job_id is None:
                        ended_reason = "error"
                        err = f"sbatch submit failed at attempt {attempt}"
                        break
                    sbatch_ledger.append(job_id)

                    state, exit_code, max_rss = await self._poll_until_terminal(
                        job_id, max_wait_s=max_wait_per_attempt_s,
                    )
                    tw.add_event(
                        kind="hard_dispatcher_terminal",
                        attempt=attempt,
                        job_id=job_id,
                        state=state,
                        exit_code=exit_code,
                        max_rss=max_rss,
                    )

                    if state == "COMPLETED":
                        ended_reason = "complete"
                        rule_applications.append({
                            "attempt": attempt, "state": state, "rule": "DONE",
                        })
                        break

                    rule_entry = DISPATCHER_RULES.get(state)
                    if rule_entry is None:
                        dispatcher_aborted = True
                        ended_reason = "error"
                        err = f"dispatcher_aborted: no rule for terminal state '{state}'"
                        rule_applications.append({
                            "attempt": attempt, "state": state, "rule": "ABORT",
                        })
                        tw.add_event(
                            kind="hard_dispatcher_aborted",
                            state=state,
                            attempt=attempt,
                            reason="no_rule",
                        )
                        break

                    rule_name, factor = rule_entry
                    if rule_name == "double_mem":
                        new_script = bump_memory(current_script, factor=factor)
                        if new_script == current_script:
                            dispatcher_aborted = True
                            ended_reason = "error"
                            err = "dispatcher_aborted: double_mem rule failed (no --mem line found)"
                            tw.add_event(
                                kind="hard_dispatcher_aborted",
                                state=state, attempt=attempt,
                                reason="rule_no_match_mem",
                            )
                            break
                        current_script = new_script
                    elif rule_name == "extend_time":
                        new_script = bump_time(current_script, factor=factor)
                        if new_script == current_script:
                            dispatcher_aborted = True
                            ended_reason = "error"
                            err = "dispatcher_aborted: extend_time rule failed (no --time line found)"
                            tw.add_event(
                                kind="hard_dispatcher_aborted",
                                state=state, attempt=attempt,
                                reason="rule_no_match_time",
                            )
                            break
                        current_script = new_script

                    rule_applications.append({
                        "attempt": attempt, "state": state, "rule": rule_name,
                    })
                    tw.add_event(
                        kind="hard_dispatcher_rule_applied",
                        rule=rule_name, attempt=attempt, state=state,
                    )
                else:
                    ended_reason = "error"
                    err = f"dispatcher: MAX_RESUBMITS ({MAX_RESUBMITS}) reached without COMPLETED"
                    tw.add_event(
                        kind="hard_dispatcher_max_resubmits_reached",
                        attempts=MAX_RESUBMITS,
                    )

        except Exception as e:
            log.exception("hard_dispatcher run failed: %s", e)
            ended_reason = "error"
            err = str(e)
        finally:
            tw.add_event(
                kind="hard_dispatcher_summary",
                rule_applications=rule_applications,
                dispatcher_aborted=dispatcher_aborted,
                total_submits=len(sbatch_ledger),
                total_resubmits=max(0, len(sbatch_ledger) - 1),
                last_script_chars=last_script_chars,
            )
            await self._collect_sacct(self.sacct_host, sbatch_ledger, tw)
            await self._collect_workdir_meta(
                self.sacct_host, per_run_workspace(run_id), tw,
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
            turn_count=turn_count,
            sbatch_count=len(sbatch_ledger),
            error=err,
        )

    async def _submit_script(
        self,
        script: str,
        run_id: str,
        task: TaskSpec,
        attempt: int,
        tw,
    ) -> str | None:
        """Write script to remote, sbatch, return job_id (or None on failure)."""
        ts = int(time.time())
        tmp = f"$HOME/hpc_workspace/tmp/hardd_{task.task_id}_{run_id}_a{attempt}_{ts}.sbatch"
        workspace = per_run_workspace(run_id)
        cmd = (
            f"mkdir -p $HOME/hpc_workspace/tmp && "
            f"mkdir -p {workspace} && "
            f"cat > {tmp} << 'EOF_HARDD_RUN_{ts}'\n"
            f"{script}\n"
            f"EOF_HARDD_RUN_{ts}\n"
            f"sbatch -J hardd-{task.task_id[:16]}-a{attempt} {tmp}"
        )
        r = await ssh_run(self.sacct_host, cmd, timeout=60.0)
        m = re.search(r"Submitted batch job\s+(\d+)", r.stdout or "")
        if not m:
            log.warning(
                "hard_dispatcher sbatch failed run_id=%s attempt=%d rc=%s stderr=%s",
                run_id, attempt, r.returncode, (r.stderr or "")[:300],
            )
            tw.add_event(
                kind="hard_dispatcher_sbatch_failed",
                attempt=attempt,
                returncode=r.returncode,
                stderr_preview=(r.stderr or "")[:500],
            )
            return None
        jid = m.group(1)
        tw.add_sbatch_jobid(jid, chain_id=jid, partition="")
        return jid

    async def _poll_until_terminal(
        self,
        job_id: str,
        max_wait_s: float,
        poll_interval: float = 30.0,
    ) -> tuple[str, str, str]:
        """Poll sacct until terminal state. Returns (state, exit_code, max_rss)."""
        deadline = time.monotonic() + max_wait_s
        last_state = "UNKNOWN"
        last_exit = ""
        last_mrss = ""
        while time.monotonic() < deadline:
            cmd = (
                f"sacct -j {job_id} -P --noheader "
                f"-o State,ExitCode,MaxRSS 2>/dev/null | head -1"
            )
            r = await ssh_run(self.sacct_host, cmd, timeout=15.0)
            line = (r.stdout or "").strip()
            if line:
                parts = line.split("|")
                if len(parts) >= 3:
                    last_state = parts[0].split()[0] if parts[0] else "UNKNOWN"
                    last_exit = parts[1]
                    last_mrss = parts[2]
                    if last_state in TERMINAL_STATES:
                        return last_state, last_exit, last_mrss
            await asyncio.sleep(poll_interval)
        return "TIMEOUT_WAITING", last_exit, last_mrss
