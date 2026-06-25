"""hpc_agent_runner — run the hpc-agent baseline via the fork API (main / no-watcher variants)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from runners.base_runner import BaseRunner, RunResult, TaskSpec, per_run_workspace

log = logging.getLogger("runners.hpc_agent")


class HpcAgentRunner(BaseRunner):
    """Run the hpc-agent baseline via the fork API."""

    PROVIDER = "openai"

    def __init__(
        self,
        fork_base_url: str = "http://localhost:12024",
        paper_user_email: str = "paper@example.com",
        paper_user_password: str = "",
        fork_trace_dir: str = "/home/agent/paper_repo/data/runs",
        variant: str = "hpc-main",
        thread_timeout_s: float = 7200.0,
        **kw: Any,
    ):
        super().__init__(
            llm_endpoint=kw.pop("llm_endpoint", ""),
            llm_api_key=kw.pop("llm_api_key", ""),
            llm_model=kw.pop("llm_model", "gpt-5.5"),
            sacct_host=kw.pop("sacct_host", "cluster"),
            agent_commit_sha=kw.pop("agent_commit_sha", ""),
            fork_commit_sha=kw.pop("fork_commit_sha", ""),
        )
        self.fork_base_url = fork_base_url.rstrip("/")
        self.paper_user_email = paper_user_email
        self.paper_user_password = paper_user_password
        self.fork_trace_dir = fork_trace_dir
        self.variant = variant
        self.thread_timeout_s = thread_timeout_s

    @property
    def BASELINE_SHORT(self) -> str:  # type: ignore[override]
        return "hpc-noW" if self.variant == "hpc-noW" else "hpc-main"

    async def run(
        self,
        task: TaskSpec,
        run_id: str,
        run_dir: Path,
        replicate: int = 1,
    ) -> RunResult:
        tw = self._make_trace_writer(task, run_id, run_dir, replicate)
        tw.start()
        thread_id = ""
        ended_reason = "complete"
        err = ""
        sbatch_ledger: list[str] = []
        turn_count = 0
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError as e:
            err = f"httpx not installed -- pip install httpx>=0.27 then retry: {e}"
            tw.add_event(kind="paper_hpc_agent_runner_error", err=err)
            tw.finish(ended_reason="error")
            return RunResult(
                run_id=run_id, baseline=self.BASELINE_SHORT, task_id=task.task_id,
                replicate=replicate, run_dir=run_dir, ended_reason="error",
                turn_count=0, sbatch_count=0, error=err,
            )

        client: Any = None
        try:
            client = httpx.AsyncClient(base_url=self.fork_base_url, timeout=60.0)
            token = await self._login(client)
            headers = {"Authorization": f"Bearer {token}"}
            watcher_flag = "false" if self.variant == "hpc-noW" else "true"
            headers["X-Paper-Watcher-Enabled"] = watcher_flag
            thread_id = await self._create_thread(client, headers, title=task.task_id)
            tw.add_event(
                kind="paper_hpc_agent_thread_created",
                thread_id=thread_id,
                watcher_enabled=watcher_flag,
            )

            await self._post_run_stream(
                client, headers, thread_id, run_id, task,
                thread_timeout_s=self.thread_timeout_s, trace_writer=tw,
            )

            await self._wait_for_fork_trace(
                run_id, tw, max_wait_s=30.0, thread_id=thread_id,
            )

        except Exception as e:
            log.exception("hpc-agent run failed: %s", e)
            ended_reason = "error"
            err = str(e)[:500]
        finally:
            try:
                fork_trace_path = self._find_fork_trace(run_id, thread_id)
                if fork_trace_path:
                    fork_data = json.loads(fork_trace_path.read_text(encoding="utf-8"))
                    sbatch_ledger = list(
                        fork_data.get("hpc_resources", {}).get("sbatch_list", []) or []
                    )
                    turn_count = int(
                        fork_data.get("agent_behavior", {}).get("turn_count", 0) or 0
                    )
            except Exception as e:
                log.warning("read fork-side trace failed: %s", e)
            try:
                await asyncio.wait_for(
                    self._collect_sacct(self.sacct_host, sbatch_ledger, tw),
                    timeout=60.0,
                )
            except asyncio.TimeoutError:
                log.warning(
                    "_collect_sacct timed out after 60s for run %s; "
                    "writing partial sacct=[] and continuing.", run_id,
                )
                try:
                    tw.set_sacct({"sbatch_records": [], "queried_jobs": sbatch_ledger,
                                  "error": "collector_timeout_60s"})
                except Exception:
                    pass
            try:
                await asyncio.wait_for(
                    self._collect_workdir_meta(
                        self.sacct_host, per_run_workspace(run_id), tw,
                    ),
                    timeout=60.0,
                )
            except asyncio.TimeoutError:
                log.warning(
                    "_collect_workdir_meta timed out after 60s for "
                    "run %s; writing empty workdir_meta and continuing.", run_id,
                )
                try:
                    tw.set_workdir_meta({
                        "run_id": run_id, "scratch_root": per_run_workspace(run_id),
                        "files": [], "total_size_bytes": 0,
                        "error": "collector_timeout_60s",
                    })
                except Exception:
                    pass
            tw.finish(ended_reason=ended_reason)
            try:
                self._link_fork_trace(run_id, thread_id, run_dir, tw)
            except Exception as e:
                log.warning("post-finish fork trace link failed: %s", e)
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    pass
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

    async def _login(self, client: Any) -> str:
        body = {"email": self.paper_user_email, "password": self.paper_user_password}
        resp = await client.post("/auth/login", json=body)
        if resp.status_code != 200:
            raise RuntimeError(
                f"login failed status={resp.status_code} body={resp.text[:200]}"
            )
        data = resp.json()
        return data["access_token"]

    async def _create_thread(self, client: Any, headers: dict, title: str) -> str:
        body = {"title": f"paper-{title}-{int(time.time())}"}
        resp = await client.post("/threads", json=body, headers=headers)
        if resp.status_code not in (200, 201):
            raise RuntimeError(
                f"create_thread failed status={resp.status_code} body={resp.text[:200]}"
            )
        data = resp.json()
        return str(data.get("thread_id") or data["id"])

    async def _post_run_stream(
        self,
        client: Any,
        headers: dict,
        thread_id: str,
        run_id: str,
        task: TaskSpec,
        thread_timeout_s: float,
        trace_writer,
    ) -> None:
        """POST /threads/{tid}/runs/stream and consume the SSE stream until termination."""
        workspace = per_run_workspace(run_id)
        watcher_msg_flag = "false" if self.variant == "hpc-noW" else "true"
        from runners.base_runner import build_benchmark_mode_block
        benchmark_block = build_benchmark_mode_block(task)
        user_msg_text = (
            f"<!-- paper_run_id={run_id} baseline={self.BASELINE_SHORT} "
            f"task_id={task.task_id} replicate=1 -->\n"
            f"<!-- WATCHER_ENABLED: {watcher_msg_flag} -->\n"
            f"{benchmark_block}"
            f"{task.description}\n"
            f"\nOutput workspace: {workspace}\n"
            f"(Create this directory and place ALL output files inside it.)\n"
        )
        if task.expected_file_paths:
            resolved = [p.replace("<RUN_WORKSPACE>", workspace)
                        for p in task.expected_file_paths]
            user_msg_text += "\nRequired output files (sbatch script MUST produce these exact paths):\n"
            for p in resolved:
                user_msg_text += f"  - {p}\n"
        if task.numerical_source_file:
            resolved_src = task.numerical_source_file.replace("<RUN_WORKSPACE>", workspace)
            user_msg_text += f"\nNumerical metric source file: {resolved_src}\n"
            if task.numerical_metric_hint:
                user_msg_text += (
                    f"(metric name: '{task.numerical_metric_hint}'; "
                    f"compute it and write to that file)\n"
                )
        body = {
            "input": {
                "messages": [{"type": "human", "content": user_msg_text}],
            },
            "metadata": {
                "paper_run_id": run_id,
                "baseline": self.BASELINE_SHORT,
                "task_id": task.task_id,
            },
        }
        url = f"/threads/{thread_id}/runs/stream"
        t0 = time.time()
        end_seen = False
        async with client.stream("POST", url, json=body, headers=headers,
                                  timeout=thread_timeout_s) as resp:
            if resp.status_code != 200:
                text = await resp.aread()
                raise RuntimeError(
                    f"runs/stream failed status={resp.status_code} body={text[:200]}"
                )
            async for raw_line in resp.aiter_lines():
                if not raw_line:
                    continue
                if (time.time() - t0) > thread_timeout_s:
                    trace_writer.add_event(kind="paper_hpc_agent_sse_timeout")
                    break
                line = raw_line.strip()
                if line.startswith("event:"):
                    ev_name = line[len("event:"):].strip()
                    if ev_name == "end":
                        end_seen = True
                        trace_writer.add_event(kind="paper_hpc_agent_sse_end")
                elif line.startswith("data:"):
                    pass
        if not end_seen:
            trace_writer.add_event(kind="paper_hpc_agent_sse_stream_dropped")

    async def _wait_for_fork_trace(
        self, run_id: str, trace_writer, max_wait_s: float = 30.0,
        thread_id: str = "",
    ) -> bool:
        """Wait for the fork-side paper_logging.export_after_run hook to write score.json to disk."""
        import asyncio
        deadline = asyncio.get_event_loop().time() + max_wait_s
        root = Path(self.fork_trace_dir)
        polled = 0
        while asyncio.get_event_loop().time() < deadline:
            if thread_id and root.exists():
                try:
                    for d in root.iterdir():
                        if not d.is_dir():
                            continue
                        sf = d / "score.json"
                        if not sf.exists():
                            continue
                        try:
                            data = json.loads(sf.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        if (data.get("run_meta", {}) or {}).get("thread_id") == thread_id:
                            trace_writer.add_event(
                                kind="paper_hpc_agent_fork_trace_ready",
                                waited_s=polled * 0.5,
                                matched_adhoc=d.name,
                            )
                            return True
                except FileNotFoundError:
                    pass
            await asyncio.sleep(0.5)
            polled += 1
        trace_writer.add_event(
            kind="paper_hpc_agent_fork_trace_wait_expired",
            expected_thread_id=thread_id,
            waited_s=max_wait_s,
        )
        return False

    def _find_fork_trace(self, run_id: str, thread_id: str) -> Path | None:
        """The fork side writes the trace to PAPER_TRACE_DIR/<PAPER_RUN_ID>/score.json."""
        root = Path(self.fork_trace_dir)
        exact = root / run_id / "score.json"
        if exact.exists():
            return exact
        if not root.exists():
            return None

        if thread_id:
            try:
                for d in root.iterdir():
                    if not d.is_dir():
                        continue
                    sf = d / "score.json"
                    if not sf.exists():
                        continue
                    try:
                        data = json.loads(sf.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    fork_tid = (data.get("run_meta", {}) or {}).get("thread_id", "")
                    if fork_tid == thread_id:
                        return sf
            except FileNotFoundError:
                return None

        return None

    def _link_fork_trace(
        self, run_id: str, thread_id: str, run_dir: Path, trace_writer,
    ) -> None:
        """Copy the fork-side trace into the runner's own run_dir."""
        fork_trace_path = self._find_fork_trace(run_id, thread_id)
        if not fork_trace_path:
            trace_writer.add_event(
                kind="paper_hpc_agent_fork_trace_not_found",
                expected=str(Path(self.fork_trace_dir) / run_id / "score.json"),
            )
            return
        fork_run_dir = fork_trace_path.parent

        for name in ("trace.json", "llm_log.json", "sacct.json", "events.jsonl",
                      "workdir_meta.json", "score.json"):
            src = fork_run_dir / name
            if src.exists():
                try:
                    dst = run_dir / f"fork_{name}"
                    shutil.copyfile(src, dst)
                except Exception as e:
                    log.warning("copy fork %s failed: %s", name, e)

        canonical_trace = run_dir / "trace.json"
        canonical_score = run_dir / "score.json"
        try:
            runner_trace = {}
            if canonical_trace.exists():
                runner_trace = json.loads(canonical_trace.read_text(encoding="utf-8"))
            runner_score = {}
            if canonical_score.exists():
                runner_score = json.loads(canonical_score.read_text(encoding="utf-8"))

            fork_trace_file = fork_run_dir / "trace.json"
            if fork_trace_file.exists():
                fork_trace = json.loads(fork_trace_file.read_text(encoding="utf-8"))
                merged_trace = dict(runner_trace)
                for key in ("turns", "agent_behavior_summary", "events_summary"):
                    if key in fork_trace:
                        merged_trace[key] = fork_trace[key]
                merged_trace["fork_trace_merged"] = True
                merged_trace["fork_trace_source"] = str(fork_run_dir)
                canonical_trace.write_text(json.dumps(merged_trace, indent=2),
                                            encoding="utf-8")

            fork_score_file = fork_run_dir / "score.json"
            if fork_score_file.exists():
                fork_score = json.loads(fork_score_file.read_text(encoding="utf-8"))
                merged_score = dict(runner_score)
                for key in ("agent_behavior", "hpc_resources"):
                    if key in fork_score:
                        merged_score[key] = fork_score[key]
                merged_score["fork_score_merged"] = True
                canonical_score.write_text(json.dumps(merged_score, indent=2),
                                            encoding="utf-8")

            fork_sacct = fork_run_dir / "sacct.json"
            canonical_sacct = run_dir / "sacct.json"
            if fork_sacct.exists():
                shutil.copyfile(fork_sacct, canonical_sacct)

            fork_events = fork_run_dir / "events.jsonl"
            canonical_events = run_dir / "events.jsonl"
            if fork_events.exists():
                shutil.copyfile(fork_events, canonical_events)

            trace_writer.add_event(
                kind="paper_hpc_agent_fork_trace_merged_to_canonical",
                fork_run_dir=str(fork_run_dir),
                merged_keys=["trace.turns", "trace.agent_behavior_summary",
                             "score.agent_behavior", "score.hpc_resources",
                             "sacct.json", "events.jsonl"],
            )
        except Exception as e:
            log.exception("fork→canonical merge failed: %s", e)
            trace_writer.add_event(
                kind="paper_hpc_agent_fork_merge_failed",
                error=str(e)[:200],
            )

        trace_writer.add_event(
            kind="paper_hpc_agent_fork_trace_linked",
            fork_run_dir=str(fork_run_dir),
        )
