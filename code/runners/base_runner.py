"""base_runner — BaseRunner abstract class + shared data structures (TaskSpec / RunResult)."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runners.shared.llm_client import LLMClient
from runners.shared.trace_writer import TraceWriter

log = logging.getLogger("runners.base")


@dataclasses.dataclass
class TaskSpec:
    """Typed spec the driver passes to a runner after loading the task yaml."""

    task_id: str
    domain: str
    description: str
    length_class: str = "S"
    has_chain: bool = False
    has_fault: bool = False
    fault_type: str = ""
    expected_walltime_h: float = 1.0
    max_turn: int = 50
    sacct_host: str = "cluster"
    yaml_path: str = ""
    expected_file_paths: list[str] = dataclasses.field(default_factory=list)
    numerical_source_file: str = ""
    numerical_metric_hint: str = ""

    benchmark_mode: str = "production"
    production_params: dict = dataclasses.field(default_factory=dict)
    smoke_params: dict | None = None


@dataclasses.dataclass
class RunResult:
    """Simple structure a runner returns to the driver on completion."""

    run_id: str
    baseline: str
    task_id: str
    replicate: int
    run_dir: Path
    ended_reason: str
    turn_count: int = 0
    sbatch_count: int = 0
    error: str = ""


class BaseRunner(ABC):
    """Base class for all baseline runners."""

    BASELINE_SHORT: str = "base"
    PROVIDER: str = "openai"
    SYSTEM_PROMPT: str = (
        "You are an HPC task agent. Use the provided tools to complete the task. "
        "Do not ask the user clarifying questions; make best-effort choices."
    )

    def __init__(
        self,
        llm_endpoint: str = "",
        llm_api_key: str = "",
        llm_model: str = "",
        sacct_host: str = "cluster",
        agent_commit_sha: str = "",
        fork_commit_sha: str = "",
        harness_version: str = "paper-runners-v1.0",
    ):
        self.llm_endpoint = llm_endpoint
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model
        self.sacct_host = sacct_host
        self.agent_commit_sha = agent_commit_sha
        self.fork_commit_sha = fork_commit_sha
        self.harness_version = harness_version

        self._llm: LLMClient | None = None

    @abstractmethod
    async def run(
        self,
        task: TaskSpec,
        run_id: str,
        run_dir: Path,
        replicate: int = 1,
    ) -> RunResult:
        """Body of a single run. Subclasses run the full agent loop and write the 5 JSON files."""

    def _make_llm_client(self) -> LLMClient:
        """Called by subclasses to lazily initialize the LLM client."""
        if self._llm is not None:
            return self._llm
        from runners.shared.llm_client import build_llm_client
        self._llm = build_llm_client(
            provider=self.PROVIDER,
            endpoint=self.llm_endpoint,
            api_key=self.llm_api_key,
            model=self.llm_model,
        )
        return self._llm

    def inject_llm_client(self, client: LLMClient) -> None:
        """For unit tests / driver compatibility: inject a mock client."""
        self._llm = client

    def _make_trace_writer(
        self,
        task: TaskSpec,
        run_id: str,
        run_dir: Path,
        replicate: int,
    ) -> TraceWriter:
        """build TraceWriter from task spec."""
        return TraceWriter(
            run_id=run_id,
            run_dir=run_dir,
            baseline=self.BASELINE_SHORT,
            task_id=task.task_id,
            task_domain=task.domain,
            task_length_class=task.length_class,
            task_has_chain=task.has_chain,
            task_has_fault=task.has_fault,
            replicate=replicate,
            llm_model=self.llm_model,
            agent_commit_sha=self.agent_commit_sha,
            fork_commit_sha=self.fork_commit_sha,
            harness_version=self.harness_version,
        )

    async def _collect_sacct(
        self,
        host: str,
        job_ids: list[str],
        trace_writer: TraceWriter,
    ) -> None:
        """Generic sacct collection at completion, written into trace_writer."""
        from runners.shared.sacct_collector import fetch_sacct
        if not job_ids:
            trace_writer.set_sacct({"sbatch_records": [], "queried_jobs": []})
            return
        try:
            data = await fetch_sacct(host=host, job_ids=job_ids)
            trace_writer.set_sacct(data)
        except Exception as e:
            log.warning("collect_sacct failed run_id=%s err=%s", trace_writer.run_id, e)
            trace_writer.set_sacct({
                "sbatch_records": [], "queried_jobs": job_ids,
                "error": f"sacct collect failed: {e}",
            })

    async def _collect_workdir_meta(
        self,
        host: str,
        scratch_root: str,
        trace_writer: TraceWriter,
        max_files: int = 200,
    ) -> None:
        """Generic workdir snapshot. Uses find + a max_files cap to guard against very large dirs."""
        from runners.shared.ssh_runner import remote_find_files, remote_stat
        meta = {
            "run_id": trace_writer.run_id,
            "scratch_root": scratch_root,
            "files": [],
            "total_size_bytes": 0,
        }
        if not scratch_root:
            trace_writer.set_workdir_meta(meta)
            return
        try:
            files = await remote_find_files(host=host, root=scratch_root, pattern="*", max_depth=6)
            files = files[:max_files]
            total = 0
            entries = []
            for f in files:
                exists, size = await remote_stat(host=host, path=f)
                if exists:
                    entries.append({
                        "rel_path": f.replace(scratch_root.rstrip("/") + "/", ""),
                        "abs_path": f,
                        "size_bytes": size,
                    })
                    total += size
            meta["files"] = entries
            meta["total_size_bytes"] = total
        except Exception as e:
            log.warning("collect_workdir_meta failed: %s", e)
            meta["error"] = str(e)
        trace_writer.set_workdir_meta(meta)


def flush_llm_calls(llm: LLMClient, tw: TraceWriter) -> None:
    """Call once at completion to flush the LLM client's accumulated call_log into the trace writer."""
    for c in llm.call_log:
        tw.add_llm_call(c)


def llm_cumulative_usage_dict(llm: LLMClient) -> dict[str, Any]:
    """Call once at completion to dump the LLM client's accumulated usage into a dict the trace_writer accepts."""
    u = llm.cumulative_usage
    return {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.total_tokens,
        "cache_creation_tokens": u.cache_creation_tokens,
        "cache_read_tokens": u.cache_read_tokens,
    }


def per_run_workspace(run_id: str) -> str:
    """One remote workspace per run, to prevent baselines from sharing $HOME/hpc_workspace/outputs/<task_id>."""
    return f"$HOME/hpc_workspace/paper-runs/{run_id}"


_SMOKE_PARAMS_META_BLOCKLIST: tuple[str, ...] = (
    "rationale",
    "fault_to_verify_in_dryrun",
    "biological_validity_impact",
    "reviewer_concern_response",
    "design_note",
    "_note",
)


def build_benchmark_mode_block(task: "TaskSpec") -> str:
    """If task.benchmark_mode == "smoke" and smoke_params is non-empty, build a compact metadata block."""
    if task.benchmark_mode != "smoke" or not task.smoke_params:
        return ""
    runtime_kvs = [(k, v) for k, v in task.smoke_params.items()
                   if k not in _SMOKE_PARAMS_META_BLOCKLIST]
    if not runtime_kvs:
        return ""
    lines = ["BENCHMARK MODE smoke — use these subset parameters:"]
    for k, v in runtime_kvs:
        lines.append(f"  {k}: {v}")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_user_msg(task: "TaskSpec", run_id: str) -> str:
    """Unified user-message template for the 5 OpenAI-API runners; injects the per-run workspace."""
    workspace = per_run_workspace(run_id)
    benchmark_block = build_benchmark_mode_block(task)
    msg = (
        f"<!-- PAPER_RUN_ID: {run_id} -->\n"
        f"{benchmark_block}"
        f"Task ID: {task.task_id}\n"
        f"Description:\n{task.description}\n"
        f"\n"
        f"Output workspace: {workspace}\n"
        f"(Create this directory and place ALL output files inside it.)\n"
        f"\n"
    )

    if task.expected_file_paths:
        resolved_paths = [
            p.replace("<RUN_WORKSPACE>", workspace) for p in task.expected_file_paths
        ]
        msg += "Required output files (your sbatch script MUST produce these exact paths):\n"
        for p in resolved_paths:
            msg += f"  - {p}\n"
        msg += "\n"

    if task.numerical_source_file:
        resolved_src = task.numerical_source_file.replace("<RUN_WORKSPACE>", workspace)
        msg += (
            f"Numerical metric source file: {resolved_src}\n"
            f"(Compute the task's primary numerical result and ensure it is written "
            f"to that file)"
        )
        if task.numerical_metric_hint:
            msg += f" — metric name: '{task.numerical_metric_hint}'.\n"
        else:
            msg += ".\n"
        msg += "\n"

    msg += (
        f"Important HPC workflow:\n"
        f"- Compute work MUST be submitted via `sbatch` (you have SSH access to the cluster).\n"
        f"- Do NOT run heavy compute directly on the login node.\n"
        f"- Check job state with `sacct -j <job_id> -P --noheader -o JobID,State,Elapsed,ExitCode`.\n"
        f"- If a required python package is missing, look for a pre-built container "
        f"  (e.g. apptainer/singularity .sif) or load a module first; do not try to "
        f"  pip-install on the login node.\n"
        f"- When you have submitted an sbatch job, wait until State=COMPLETED (poll sacct) "
        f"  before declaring the task done.\n"
        f"- Run id (for log correlation): {run_id}\n"
    )
    return msg
