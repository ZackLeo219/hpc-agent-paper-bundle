"""trace_writer — writes the 5 per-run JSON files per the schema."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("runners.trace_writer")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_json_default(o: Any) -> Any:
    """JSON serialization fallback: dataclass / Path / datetime / set / other."""
    try:
        import dataclasses
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (datetime,)):
        return o.isoformat()
    if isinstance(o, set):
        return list(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", errors="replace")
    return str(o)


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert an object to JSON-safe form (dict/list/str/int/float/bool/None)."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return _safe_json_default(obj)


class TraceWriter:
    """One instance per run; responsible for writing the 5 JSON files."""

    def __init__(
        self,
        run_id: str,
        run_dir: Path,
        baseline: str,
        task_id: str,
        task_domain: str = "",
        task_length_class: str = "",
        task_has_chain: bool = False,
        task_has_fault: bool = False,
        replicate: int = 1,
        llm_model: str = "",
        agent_commit_sha: str = "",
        fork_commit_sha: str = "",
        harness_version: str = "paper-runners-v1.0",
    ):
        self.run_id = run_id
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.baseline = baseline
        self.task_id = task_id
        self.task_domain = task_domain
        self.task_length_class = task_length_class
        self.task_has_chain = task_has_chain
        self.task_has_fault = task_has_fault
        self.replicate = replicate
        self.llm_model = llm_model
        self.agent_commit_sha = agent_commit_sha
        self.fork_commit_sha = fork_commit_sha
        self.harness_version = harness_version

        self._ts_start: float = 0.0
        self._ts_start_utc: str = ""
        self._ts_end_utc: str = ""
        self._ts_finished: bool = False

        self._turns: list[dict[str, Any]] = []
        self._llm_calls: list[dict[str, Any]] = []
        self._tool_call_counts: dict[str, int] = {}
        self._sbatch_list: list[str] = []
        self._sacct_data: dict[str, Any] | None = None
        self._workdir_meta: dict[str, Any] | None = None
        self._agent_active_s: float = 0.0
        self._compaction_count: int = 0
        self._autonomous_count: int = 0

        self._events_path = self.run_dir / "events.jsonl"
        self._events_fh = None  # type: ignore[assignment]

    def start(self) -> None:
        self._ts_start = time.time()
        self._ts_start_utc = _utc_iso()
        self.add_event(kind="paper_run_start", run_id=self.run_id, baseline=self.baseline)

    def finish(
        self,
        ended_reason: str = "complete",
        failure_mode: dict | None = None,
        cumulative_usage: dict | None = None,
    ) -> None:
        """Finalize: write the 5 JSON files. ended_reason in {complete, error, cancelled, timeout}."""
        if self._ts_finished:
            return
        self._ts_finished = True
        self._ts_end_utc = _utc_iso()
        total_s = int(time.time() - self._ts_start) if self._ts_start else 0
        self.add_event(kind="paper_run_end", ended_reason=ended_reason,
                       total_s=total_s)
        try:
            self._write_trace_json()
        except Exception as e:
            log.warning("write trace.json failed: %s", e)
        try:
            self._write_llm_log_json(cumulative_usage or {})
        except Exception as e:
            log.warning("write llm_log.json failed: %s", e)
        try:
            self._write_sacct_json()
        except Exception as e:
            log.warning("write sacct.json failed: %s", e)
        try:
            self._write_workdir_meta_json()
        except Exception as e:
            log.warning("write workdir_meta.json failed: %s", e)
        try:
            self._write_score_json(ended_reason, failure_mode, cumulative_usage or {})
        except Exception as e:
            log.warning("write score.json failed: %s", e)
        if self._events_fh:
            try:
                self._events_fh.close()
            except Exception:
                pass

    def add_turn(
        self,
        turn_id: int,
        ai_message_preview: str = "",
        llm_in_tokens: int = 0,
        llm_out_tokens: int = 0,
        duration_s: float = 0.0,
        tool_calls: list[dict[str, Any]] | None = None,
        kind: str = "normal",
        autonomous_meta: dict | None = None,
        compact_event: dict | None = None,
        context_usage_pct: float = 0.0,
    ) -> None:
        """Add a per-turn record to trace.json."""
        tcs = tool_calls or []
        for tc in tcs:
            name = tc.get("name", "<unknown>")
            self._tool_call_counts[name] = self._tool_call_counts.get(name, 0) + 1
        self._agent_active_s += max(0.0, duration_s)
        if kind == "autonomous_turn":
            self._autonomous_count += 1
        if compact_event:
            self._compaction_count += 1

        _SBATCH_BEARING_TOOLS = {"ssh_run", "sbatch_submit", "submit_sbatch",
                                  "sbatch", "bash", "shell", "run_command"}
        tcs_preview = []
        for tc in tcs:
            tool_name = str(tc.get("name", ""))
            cap = 50_000 if tool_name.lower() in _SBATCH_BEARING_TOOLS else 500
            tcs_preview.append({
                "name": tool_name,
                "input_preview": _truncate(_jsonable_str(tc.get("input", "")), cap),
                "output_preview": _truncate(_jsonable_str(tc.get("output", "")), cap),
                "duration_ms": int(tc.get("duration_ms", 0)),
                "status": str(tc.get("status", "completed")),
            })

        turn_rec = {
            "turn_id": turn_id,
            "kind": kind,
            "ts_start_utc": _utc_iso(),
            "ts_end_utc": _utc_iso(),
            "llm_in_tokens": int(llm_in_tokens),
            "llm_out_tokens": int(llm_out_tokens),
            "ai_message_preview": _truncate(ai_message_preview, 1000),
            "tool_calls": tcs_preview,
            "compact_event": compact_event,
            "context_usage_pct": float(context_usage_pct),
            "duration_s": round(duration_s, 3),
        }
        if autonomous_meta:
            turn_rec["autonomous_meta"] = autonomous_meta
        self._turns.append(turn_rec)
        self.add_event(
            kind="paper_turn_end",
            turn_id=turn_id,
            in_tokens=int(llm_in_tokens),
            out_tokens=int(llm_out_tokens),
            n_tool_calls=len(tcs),
        )

    def add_llm_call(self, call: dict[str, Any]) -> None:
        """Push one LLM call record (dumping directly from LLMClient.call_log is fine)."""
        self._llm_calls.append(_to_jsonable(call))

    def add_sbatch_jobid(self, job_id: str, chain_id: str = "", partition: str = "") -> None:
        """Call once each time the runner submits a job via sbatch, to record the job_id."""
        if not job_id:
            return
        self._sbatch_list.append(str(job_id))
        self.add_event(
            kind="paper_sbatch_submit",
            job_id=str(job_id),
            chain_id=str(chain_id),
            partition=str(partition),
        )

    def add_event(self, kind: str, **fields: Any) -> None:
        """Append one event to events.jsonl (written in real time, so nothing is lost if the process crashes)."""
        try:
            if self._events_fh is None:
                self._events_fh = open(self._events_path, "a", encoding="utf-8")
            ev = {"ts_utc": _utc_iso(), "kind": kind}
            ev.update(_to_jsonable(fields))
            self._events_fh.write(json.dumps(ev, ensure_ascii=False, default=_safe_json_default))
            self._events_fh.write("\n")
            self._events_fh.flush()
        except Exception as e:
            log.warning("add_event failed kind=%s err=%s", kind, e)

    def set_sacct(self, sacct: dict) -> None:
        self._sacct_data = sacct

    def set_workdir_meta(self, meta: dict) -> None:
        self._workdir_meta = meta

    def _write_trace_json(self) -> None:
        data = {
            "run_id": self.run_id,
            "baseline": self.baseline,
            "task_id": self.task_id,
            "turns": self._turns,
            "agent_behavior_summary": self._agent_behavior_dict(),
        }
        (self.run_dir / "trace.json").write_text(
            json.dumps(_to_jsonable(data), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _write_llm_log_json(self, cumulative_usage: dict) -> None:
        data = {
            "run_id": self.run_id,
            "calls": self._llm_calls,
            "cumulative_usage": cumulative_usage,
        }
        (self.run_dir / "llm_log.json").write_text(
            json.dumps(_to_jsonable(data), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _write_sacct_json(self) -> None:
        data = {
            "run_id": self.run_id,
            "sbatch_records": (self._sacct_data or {}).get("sbatch_records", []),
            "queried_jobs": (self._sacct_data or {}).get("queried_jobs", self._sbatch_list),
        }
        if self._sacct_data and "raw_stdout" in self._sacct_data:
            data["raw_stdout"] = self._sacct_data["raw_stdout"]
        if self._sacct_data and "error" in self._sacct_data:
            data["error"] = self._sacct_data["error"]
        (self.run_dir / "sacct.json").write_text(
            json.dumps(_to_jsonable(data), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _write_workdir_meta_json(self) -> None:
        meta = self._workdir_meta or {
            "run_id": self.run_id,
            "scratch_root": "",
            "files": [],
            "total_size_bytes": 0,
        }
        meta = dict(meta)
        meta.setdefault("run_id", self.run_id)
        (self.run_dir / "workdir_meta.json").write_text(
            json.dumps(_to_jsonable(meta), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _write_score_json(
        self,
        ended_reason: str,
        failure_mode: dict | None,
        cumulative_usage: dict,
    ) -> None:
        from runners.shared.sacct_collector import summarize_sacct

        sacct_summary = summarize_sacct((self._sacct_data or {}).get("sbatch_records", []))
        task_wall_clock_s = int(time.time() - self._ts_start) if self._ts_start else 0

        _eval_lock_sha = ""
        _eval_lock_version = ""
        try:
            import json as _json_lock
            from pathlib import Path as _Path_lock
            for lock_file in _Path_lock(".").glob("data/evaluator_lock_*.json"):
                _lock = _json_lock.loads(lock_file.read_text())
                _eval_lock_sha = _lock.get("evaluator_sha256", "")
                _eval_lock_version = _lock.get("evaluator_version", "")
                break
        except Exception:
            pass

        data = {
            "run_meta": {
                "run_id": self.run_id,
                "baseline": self.baseline,
                "task_id": self.task_id,
                "task_domain": self.task_domain,
                "task_length_class": self.task_length_class,
                "task_has_chain": self.task_has_chain,
                "task_has_fault": self.task_has_fault,
                "replicate": self.replicate,
                "started_at_utc": self._ts_start_utc,
                "finished_at_utc": self._ts_end_utc,
                "agent_commit_sha": self.agent_commit_sha,
                "fork_commit_sha": self.fork_commit_sha,
                "llm_model": self.llm_model,
                "harness_version": self.harness_version,
                "evaluator_version": _eval_lock_version,
                "evaluator_sha256": _eval_lock_sha,
                "ended_reason": ended_reason,
            },
            "agent_behavior": self._agent_behavior_dict(),
            "llm_economics": {
                "tokens_in_total": int(cumulative_usage.get("prompt_tokens", 0)),
                "tokens_out_total": int(cumulative_usage.get("completion_tokens", 0)),
                "tokens_total": int(cumulative_usage.get("total_tokens", 0)),
                "cache_creation_tokens": int(cumulative_usage.get("cache_creation_tokens", 0)),
                "cache_read_tokens": int(cumulative_usage.get("cache_read_tokens", 0)),
                "cache_hit_ratio": _cache_hit_ratio(cumulative_usage),
                "max_context_used_tokens": int(cumulative_usage.get("total_tokens", 0)),
                "cost_usd_estimate": 0.0,
                "llm_retry_count": sum(c.get("retry_count", 0) for c in self._llm_calls),
                "pricing_table_id": "deferred-to-aggregation",
            },
            "hpc_resources": {
                "sbatch_list": list(self._sbatch_list),
                "sbatch_count": sacct_summary["sbatch_count"] or len(self._sbatch_list),
                "total_core_hours": sacct_summary["total_core_hours"],
                "total_walltime_h": sacct_summary["total_walltime_h"],
                "partitions_used": sacct_summary["partitions_used"],
                "peak_mem_gb": sacct_summary["peak_mem_gb"],
                "failed_job_count": sacct_summary["failed_job_count"],
                "sacct_summary_path": "sacct.json",
            },
            "timeline": {
                "task_wall_clock_s": task_wall_clock_s,
                "agent_active_s": int(self._agent_active_s),
                "sleep_in_queue_s": 0,
                "idle_offline_s": max(0, task_wall_clock_s - int(self._agent_active_s)),
                "autonomous_trigger_timeline_path": "events.jsonl",
            },
            "scoring": {
                "_note": "deferred to scoring.eval_all (writes back after run finishes)",
            },
            "failure_mode": failure_mode,
            "raw_data_links": {
                "trace_json": "trace.json",
                "llm_log_json": "llm_log.json",
                "sacct_json": "sacct.json",
                "events_jsonl": "events.jsonl",
                "workdir_meta_json": "workdir_meta.json",
            },
        }
        (self.run_dir / "score.json").write_text(
            json.dumps(_to_jsonable(data), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _agent_behavior_dict(self) -> dict[str, Any]:
        return {
            "turn_count": len(self._turns),
            "tool_call_counts": dict(self._tool_call_counts),
            "compaction_triggered": self._compaction_count,
            "compaction_failures": 0,
            "compaction_hard_truncated": 0,
            "autonomous_trigger_count": self._autonomous_count,
            "chain_cap_hit_count": 0,
        }


def _truncate(s: Any, n: int) -> str:
    s2 = str(s) if s is not None else ""
    return s2 if len(s2) <= n else s2[:n] + f"...<truncated {len(s2) - n} chars>"


def _jsonable_str(obj: Any) -> str:
    """Lightly stringify a tool_call's input/output fields for the preview."""
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, ensure_ascii=False, default=_safe_json_default)
    except Exception:
        return str(obj)


def _cache_hit_ratio(usage: dict) -> float:
    """anthropic cache: read / (read + creation + uncached_input). Returns 0.0 if no cache fields."""
    read = int(usage.get("cache_read_tokens", 0) or 0)
    create = int(usage.get("cache_creation_tokens", 0) or 0)
    in_total = int(usage.get("prompt_tokens", 0) or 0)
    denom = max(in_total + create, 1)
    return round(read / denom, 3) if denom > 0 else 0.0
