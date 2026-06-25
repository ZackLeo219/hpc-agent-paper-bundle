"""test_each_runner — run a dummy task per runner with mock LLM + mock SSH, validating the trace.json schema."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from runners.base_runner import TaskSpec
from runners.shared.llm_client import LLMCallResult, LLMUsage, MockLLMClient
from runners.shared.ssh_runner import SSHResult


@pytest.fixture
def dummy_task() -> TaskSpec:
    return TaskSpec(
        task_id="T-CHEM-99",
        domain="chem",
        description="echo hello",
        length_class="S",
        expected_walltime_h=0.5,
        max_turn=3,
        sacct_host="mockhost",
    )


@pytest.fixture
def mock_ssh_ok(monkeypatch):
    """Patch ssh_run / remote_cat / remote_find_files / remote_stat to all return success."""
    async def _ssh_run(host, cmd, timeout=300.0, env=None):
        if "sbatch" in cmd:
            return SSHResult(returncode=0, stdout="Submitted batch job 9876543\n", stderr="")
        return SSHResult(returncode=0, stdout=f"mock stdout for: {cmd[:50]}", stderr="")
    async def _cat(host, path, max_bytes=100_000, timeout=30.0):
        return f"mock content of {path}"
    async def _find(host, root, pattern="*", max_depth=5, timeout=60.0):
        return [f"{root}/file1", f"{root}/file2"]
    async def _stat(host, path, timeout=15.0):
        return (True, 1024)
    monkeypatch.setattr("runners.shared.ssh_runner.ssh_run", _ssh_run)
    monkeypatch.setattr("runners.shared.ssh_runner.remote_cat", _cat)
    monkeypatch.setattr("runners.shared.ssh_runner.remote_find_files", _find)
    monkeypatch.setattr("runners.shared.ssh_runner.remote_stat", _stat)
    monkeypatch.setattr("runners.shared.sacct_collector.ssh_run", _ssh_run)
    monkeypatch.setattr("runners.shared.hpc_tools.ssh_run", _ssh_run)
    monkeypatch.setattr("runners.shared.hpc_tools.remote_cat", _cat)
    monkeypatch.setattr("runners.shared.hpc_tools.remote_find_files", _find)
    monkeypatch.setattr("runners.shared.hpc_tools.remote_stat", _stat)
    async def _ssh_stdin(host, cmd, stdin, timeout):
        ids_line = ""
        if "sbatch" in stdin:
            ids_line = "Submitted batch job 9876543\n"
        return {"rc": 0, "stdout": ids_line + "hello\n", "stderr": "", "duration_ms": 5}
    async def _fetch_sacct(host, job_ids, timeout=60.0):
        return {
            "sbatch_records": [{
                "JobID": "9876543", "JobName": "x", "State": "COMPLETED",
                "Elapsed": "00:01:00", "Submit": "", "Start": "", "End": "",
                "NodeList": "n1", "CPUTime": "00:04:00", "MaxRSS": "1G",
                "ExitCode": "0:0", "ReqMem": "8G", "ReqCPUS": "4",
                "ReqGRES": "", "Partition": "normal",
            }],
            "raw_stdout": "mock", "queried_jobs": list(job_ids),
        }
    monkeypatch.setattr("runners.base_runner.fetch_sacct", _fetch_sacct, raising=False)
    monkeypatch.setattr("runners.shared.sacct_collector.fetch_sacct", _fetch_sacct, raising=False)


def _mock_llm_finish(content: str = "done") -> MockLLMClient:
    """create mock LLM that returns 'done' with no tool_calls (forces loop to stop)."""
    return MockLLMClient(scripted_responses=[
        LLMCallResult(
            content=content,
            tool_calls=[],
            usage=LLMUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            finish_reason="stop",
        ),
    ])


def _assert_score_json_schema(run_dir: Path) -> dict:
    """Generic schema assertion."""
    score_path = run_dir / "score.json"
    assert score_path.exists(), f"score.json missing in {run_dir}"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    expected_top = {"run_meta", "agent_behavior", "llm_economics", "hpc_resources",
                    "timeline", "scoring", "failure_mode", "raw_data_links"}
    assert expected_top.issubset(set(score.keys())), \
        f"score.json missing keys: {expected_top - set(score.keys())}"
    rm = score["run_meta"]
    for k in ("run_id", "baseline", "task_id", "ended_reason"):
        assert k in rm
    return score


@pytest.mark.parametrize("runner_module,runner_cls_name,expected_short", [
    ("runners.naive_runner", "NaiveRunner", "naive"),
    ("runners.claude_code_runner", "ClaudeCodeRunner", "claude-code"),
])
def test_loop_runner_smoke(tmp_path, dummy_task, mock_ssh_ok,
                            runner_module, runner_cls_name, expected_short):
    import importlib
    mod = importlib.import_module(runner_module)
    cls = getattr(mod, runner_cls_name)
    runner = cls(
        llm_endpoint="mock://", llm_api_key="mock", llm_model="mock",
        sacct_host="mockhost",
    )
    runner.inject_llm_client(_mock_llm_finish("task complete"))
    run_id = f"test-{expected_short}-1"
    run_dir = tmp_path / run_id
    result = asyncio.run(runner.run(dummy_task, run_id, run_dir, replicate=1))
    assert result.baseline == expected_short
    score = _assert_score_json_schema(run_dir)
    assert score["run_meta"]["baseline"] == expected_short
    assert score["agent_behavior"]["turn_count"] >= 1


def test_hpc_agent_runner_smoke(tmp_path, dummy_task, mock_ssh_ok, monkeypatch):
    from runners.hpc_agent_runner import HpcAgentRunner

    class _MockResp:
        def __init__(self, status: int = 200, body: Any = None, text_body: str = ""):
            self.status_code = status
            self._body = body
            self.text = text_body or json.dumps(body) if body else ""
        def json(self):
            return self._body or {}
        async def aread(self):
            return (self.text or "").encode("utf-8")

    class _MockStreamCtx:
        def __init__(self):
            self.status_code = 200
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            pass
        async def aiter_lines(self):
            for ln in (
                "event: metadata",
                "data: {\"run_id\":\"x\"}",
                "",
                "event: end",
                "data: {}",
                "",
            ):
                yield ln
        async def aread(self):
            return b""

    class _MockClient:
        def __init__(self, **kw):
            self._kw = kw
        async def __aenter__(self):
            return self
        async def __aexit__(self, *a):
            pass
        async def post(self, url, json=None, headers=None, **kw):
            if "auth/login" in url:
                return _MockResp(200, {"access_token": "mock-jwt", "token_type": "bearer"})
            if "/threads" in url and "runs" not in url:
                return _MockResp(201, {"id": "thread-uuid-1"})
            return _MockResp(200, {"ok": True})
        def stream(self, method, url, **kw):
            return _MockStreamCtx()
        async def aclose(self):
            pass

    import httpx as _httpx  # type: ignore[import-not-found]
    monkeypatch.setattr(_httpx, "AsyncClient", _MockClient)

    runner = HpcAgentRunner(
        fork_base_url="http://localhost:12024",
        paper_user_email="paper@example.com",
        paper_user_password="x",
        fork_trace_dir=str(tmp_path / "fork_traces"),
        sacct_host="mockhost",
        variant="hpc-main",
    )
    run_id = "test-hpc-main-1"
    run_dir = tmp_path / run_id
    result = asyncio.run(runner.run(dummy_task, run_id, run_dir, replicate=1))
    assert result.baseline == "hpc-main"
    score = _assert_score_json_schema(run_dir)
    assert score["run_meta"]["baseline"] == "hpc-main"


def test_hpc_agent_runner_variant_no_watcher(tmp_path, dummy_task, mock_ssh_ok, monkeypatch):
    """When variant=hpc-noW, BASELINE_SHORT should return 'hpc-noW'."""
    from runners.hpc_agent_runner import HpcAgentRunner

    class _Stub: pass

    class _MockResp:
        def __init__(self, status=200, body=None, text=""):
            self.status_code = status
            self._body = body or {}
            self.text = text
        def json(self): return self._body
        async def aread(self): return self.text.encode()

    class _MockStreamCtx:
        def __init__(self): self.status_code = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def aiter_lines(self):
            for ln in ("event: end", "data: {}", ""):
                yield ln
        async def aread(self): return b""

    class _MockClient:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, json=None, headers=None, **kw):
            if "auth/login" in url:
                return _MockResp(200, {"access_token": "t"})
            return _MockResp(201, {"id": "tid"})
        def stream(self, method, url, **kw): return _MockStreamCtx()
        async def aclose(self): pass

    import httpx
    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)

    runner = HpcAgentRunner(
        fork_base_url="http://localhost:12024",
        paper_user_email="x", paper_user_password="x",
        fork_trace_dir=str(tmp_path / "fork_traces"),
        sacct_host="mockhost",
        variant="hpc-noW",
    )
    assert runner.BASELINE_SHORT == "hpc-noW"
    run_id = "test-hpc-noW-1"
    run_dir = tmp_path / run_id
    result = asyncio.run(runner.run(dummy_task, run_id, run_dir, replicate=1))
    assert result.baseline == "hpc-noW"


def test_hpc_agent_runner_injects_watcher_header_and_html_comment_main(
    tmp_path, dummy_task, mock_ssh_ok, monkeypatch,
):
    """When variant=hpc-main, the runner should inject the watcher header and HTML comment."""
    from runners.hpc_agent_runner import HpcAgentRunner

    seen_headers: list[dict] = []
    seen_post_bodies: list[dict] = []

    class _MockResp:
        def __init__(self, status=200, body=None):
            self.status_code = status
            self._body = body or {}
        def json(self): return self._body
        async def aread(self): return b""

    class _MockStreamCtx:
        def __init__(self): self.status_code = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def aiter_lines(self):
            for ln in ("event: end", "data: {}", ""):
                yield ln

    class _MockClient:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, json=None, headers=None, **kw):
            seen_headers.append(dict(headers or {}))
            if json is not None:
                seen_post_bodies.append(json)
            if "auth/login" in url:
                return _MockResp(200, {"access_token": "t"})
            return _MockResp(201, {"thread_id": "tid"})
        def stream(self, method, url, **kw):
            seen_headers.append(dict(kw.get("headers") or {}))
            if kw.get("json") is not None:
                seen_post_bodies.append(kw["json"])
            return _MockStreamCtx()
        async def aclose(self): pass

    import httpx
    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)

    runner = HpcAgentRunner(
        fork_base_url="http://localhost:12024",
        paper_user_email="x", paper_user_password="x",
        fork_trace_dir=str(tmp_path / "fork_traces"),
        sacct_host="mockhost",
        variant="hpc-main",
    )
    asyncio.run(runner.run(dummy_task, "test-hpc-main-watcher-1",
                           tmp_path / "rid", replicate=1))

    watcher_header_seen = [
        h.get("X-Paper-Watcher-Enabled") for h in seen_headers
        if h.get("X-Paper-Watcher-Enabled") is not None
    ]
    assert "true" in watcher_header_seen, (
        f"hpc-main variant should inject X-Paper-Watcher-Enabled: true, got headers={seen_headers}"
    )

    user_msg_texts: list[str] = []
    for body in seen_post_bodies:
        for m in (body.get("input") or {}).get("messages", []) or []:
            content = m.get("content") or ""
            if isinstance(content, str):
                user_msg_texts.append(content)
    assert any("<!-- WATCHER_ENABLED: true -->" in t for t in user_msg_texts), (
        f"hpc-main variant user_msg should contain an HTML comment, got texts={user_msg_texts}"
    )


def test_hpc_agent_runner_injects_watcher_header_and_html_comment_now(
    tmp_path, dummy_task, mock_ssh_ok, monkeypatch,
):
    """When variant=hpc-noW, the runner should inject the watcher header and HTML comment."""
    from runners.hpc_agent_runner import HpcAgentRunner

    seen_headers: list[dict] = []
    seen_post_bodies: list[dict] = []

    class _MockResp:
        def __init__(self, status=200, body=None):
            self.status_code = status
            self._body = body or {}
        def json(self): return self._body
        async def aread(self): return b""

    class _MockStreamCtx:
        def __init__(self): self.status_code = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def aiter_lines(self):
            for ln in ("event: end", "data: {}", ""):
                yield ln

    class _MockClient:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, json=None, headers=None, **kw):
            seen_headers.append(dict(headers or {}))
            if json is not None:
                seen_post_bodies.append(json)
            if "auth/login" in url:
                return _MockResp(200, {"access_token": "t"})
            return _MockResp(201, {"thread_id": "tid"})
        def stream(self, method, url, **kw):
            seen_headers.append(dict(kw.get("headers") or {}))
            if kw.get("json") is not None:
                seen_post_bodies.append(kw["json"])
            return _MockStreamCtx()
        async def aclose(self): pass

    import httpx
    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)

    runner = HpcAgentRunner(
        fork_base_url="http://localhost:12024",
        paper_user_email="x", paper_user_password="x",
        fork_trace_dir=str(tmp_path / "fork_traces"),
        sacct_host="mockhost",
        variant="hpc-noW",
    )
    asyncio.run(runner.run(dummy_task, "test-hpc-noW-watcher-2",
                           tmp_path / "rid", replicate=1))

    watcher_header_seen = [
        h.get("X-Paper-Watcher-Enabled") for h in seen_headers
        if h.get("X-Paper-Watcher-Enabled") is not None
    ]
    assert "false" in watcher_header_seen, (
        f"hpc-noW variant should inject X-Paper-Watcher-Enabled: false, got headers={seen_headers}"
    )

    user_msg_texts: list[str] = []
    for body in seen_post_bodies:
        for m in (body.get("input") or {}).get("messages", []) or []:
            content = m.get("content") or ""
            if isinstance(content, str):
                user_msg_texts.append(content)
    assert any("<!-- WATCHER_ENABLED: false -->" in t for t in user_msg_texts), (
        f"hpc-noW variant user_msg should contain an HTML comment (false), got texts={user_msg_texts}"
    )


def test_orchestrate_dry_run(tmp_path, monkeypatch):
    """orchestrate --dry-run should list the plan without actually launching runners."""
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "T-FOO-01.yaml").write_text(
        "task_id: T-FOO-01\ndomain: chem\ndescription: dry\nlength_class: S\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "runs"

    monkeypatch.setenv("OPENAI_API_KEY", "mock")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock")

    from driver import orchestrate as drv
    parser = drv.build_argparser()
    args = parser.parse_args([
        "--dry-run",
        "--runs-dir", str(runs_dir),
        "--tasks-dir", str(tasks_dir),
        "--baselines", "naive",
        "--replicates", "1",
    ])
    cfg = drv.build_default_config(
        runs_dir=str(runs_dir), tasks_dir=str(tasks_dir),
    )
    cfg.only_baselines = ("naive",)
    cfg.only_replicates = (1,)
    rc = asyncio.run(drv.main_async(cfg, args))
    assert rc == 0
