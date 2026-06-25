"""test_base — BaseRunner / TraceWriter / TaskSpec protocol + schema validation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from runners.base_runner import BaseRunner, RunResult, TaskSpec
from runners.shared.llm_client import LLMCallResult, LLMUsage, MockLLMClient
from runners.shared.trace_writer import TraceWriter


def test_taskspec_minimal_init():
    """TaskSpec required fields: task_id/domain/description (length_class has a default)."""
    s = TaskSpec(
        task_id="T-CHEM-99",
        domain="chem",
        description="test",
    )
    assert s.task_id == "T-CHEM-99"
    assert s.length_class == "S"
    assert s.has_chain is False


def test_trace_writer_writes_5_jsons(tmp_path: Path):
    """On finish, TraceWriter should write 5 JSON files."""
    run_id = "test-run-123"
    run_dir = tmp_path / run_id
    tw = TraceWriter(
        run_id=run_id,
        run_dir=run_dir,
        baseline="naive",
        task_id="T-CHEM-99",
        task_domain="chem",
        replicate=1,
        llm_model="gpt-test",
    )
    tw.start()
    tw.add_turn(
        turn_id=0,
        ai_message_preview="hello",
        llm_in_tokens=10,
        llm_out_tokens=5,
        duration_s=1.5,
        tool_calls=[{"name": "ssh_run", "input": {"cmd": "echo hi"}, "output": "hi", "duration_ms": 10}],
    )
    tw.add_llm_call({"model": "gpt-test", "tokens_in": 10, "tokens_out": 5})
    tw.add_sbatch_jobid("1234567", chain_id="1234567", partition="normal")
    tw.add_event(kind="autonomous_trigger", job_id="1234567")
    tw.set_sacct({
        "sbatch_records": [{
            "JobID": "1234567", "JobName": "test", "State": "COMPLETED",
            "Elapsed": "00:05:00", "ReqCPUS": "4", "Partition": "normal",
        }],
    })
    tw.set_workdir_meta({"scratch_root": "/x", "files": [{"abs_path": "/x/y", "size_bytes": 100}], "total_size_bytes": 100})
    tw.finish(ended_reason="complete", cumulative_usage={
        "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
    })

    for fn in ("trace.json", "llm_log.json", "sacct.json", "workdir_meta.json", "score.json"):
        assert (run_dir / fn).exists(), f"missing {fn}"
    assert (run_dir / "events.jsonl").exists()


def test_trace_writer_score_json_matches_docs10_schema(tmp_path: Path):
    """score.json top-level keys align with the schema."""
    run_id = "test-schema-001"
    run_dir = tmp_path / run_id
    tw = TraceWriter(
        run_id=run_id, run_dir=run_dir, baseline="naive",
        task_id="T-X", task_domain="chem", replicate=2,
    )
    tw.start()
    tw.add_turn(turn_id=0, ai_message_preview="x", llm_in_tokens=1, llm_out_tokens=1)
    tw.finish(ended_reason="complete", cumulative_usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})

    score = json.loads((run_dir / "score.json").read_text(encoding="utf-8"))
    expected_top = {
        "run_meta", "agent_behavior", "llm_economics", "hpc_resources",
        "timeline", "scoring", "failure_mode", "raw_data_links",
    }
    assert expected_top.issubset(set(score.keys())), f"missing keys: {expected_top - set(score.keys())}"
    rm = score["run_meta"]
    for k in ("run_id", "baseline", "task_id", "replicate", "started_at_utc",
              "finished_at_utc", "ended_reason", "llm_model"):
        assert k in rm, f"run_meta missing {k}"
    ab = score["agent_behavior"]
    for k in ("turn_count", "tool_call_counts", "compaction_triggered",
              "autonomous_trigger_count"):
        assert k in ab, f"agent_behavior missing {k}"
    le = score["llm_economics"]
    for k in ("tokens_in_total", "tokens_out_total", "tokens_total",
              "cache_hit_ratio", "cost_usd_estimate", "llm_retry_count"):
        assert k in le, f"llm_economics missing {k}"
    hr = score["hpc_resources"]
    for k in ("sbatch_list", "sbatch_count", "total_core_hours",
              "total_walltime_h", "partitions_used", "peak_mem_gb",
              "failed_job_count"):
        assert k in hr, f"hpc_resources missing {k}"
    tl = score["timeline"]
    for k in ("task_wall_clock_s", "agent_active_s", "sleep_in_queue_s", "idle_offline_s"):
        assert k in tl, f"timeline missing {k}"


def test_mock_llm_client_basic():
    """MockLLMClient does not call the external API; it uses scripted responses."""
    client = MockLLMClient(
        scripted_responses=[
            LLMCallResult(
                content="hello",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                finish_reason="stop",
            ),
        ],
    )
    import asyncio
    result = asyncio.run(client.complete(messages=[{"role": "user", "content": "hi"}]))
    assert result.content == "hello"
    assert result.usage.total_tokens == 15
    assert client.cumulative_usage.total_tokens == 15
    assert len(client.call_log) == 1


def test_run_id_format():
    """make_run_id should follow the pattern paper-{b}-{T-id}-R{r}-{ts}."""
    from driver.orchestrate import make_run_id
    rid = make_run_id("hpc-main", "T-CHEM-03", 2)
    assert rid.startswith("paper-hpc-main-T-CHEM-03-R2-")
    assert rid.rsplit("-", 1)[-1].isdigit()


def test_orchestrate_load_task_specs(tmp_path: Path):
    """driver.orchestrate.load_task_specs parses yaml -> TaskSpec."""
    from driver.orchestrate import load_task_specs
    yp = tmp_path / "T-FOO-01.yaml"
    yp.write_text(
        "task_id: T-FOO-01\ndomain: chem\ndescription: test\nlength_class: M\n"
        "has_chain: true\nexpected_walltime_h: 2.0\nmax_turn: 60\n",
        encoding="utf-8",
    )
    specs = load_task_specs(tmp_path)
    assert len(specs) == 1
    s = specs[0]
    assert s.task_id == "T-FOO-01"
    assert s.has_chain is True
    assert s.max_turn == 60


def test_load_task_specs_filters_only_tasks(tmp_path: Path):
    """only_tasks filtering takes effect."""
    from driver.orchestrate import load_task_specs
    (tmp_path / "T-FOO-01.yaml").write_text("task_id: T-FOO-01\ndomain: chem\ndescription: a\n", encoding="utf-8")
    (tmp_path / "T-FOO-02.yaml").write_text("task_id: T-FOO-02\ndomain: chem\ndescription: b\n", encoding="utf-8")
    specs = load_task_specs(tmp_path, only_tasks=["T-FOO-01"])
    assert len(specs) == 1
    assert specs[0].task_id == "T-FOO-01"


def test_retry_classification():
    """is_transient should distinguish transient errors from task-level errors."""
    from driver.retry import TaskLevelFailure, is_transient
    import asyncio
    assert is_transient(asyncio.TimeoutError("conn timeout"))
    assert is_transient(Exception("HTTP 503 service unavailable"))
    assert is_transient(Exception("rate limit exceeded 429"))
    assert is_transient(Exception("connection reset by peer"))
    assert not is_transient(TaskLevelFailure("sbatch FAILED"))
    assert not is_transient(ValueError("bad input"))


def test_semaphore_isolation():
    """openai / anthropic semaphores are isolated and do not block each other."""
    from runners.shared.semaphore import configure_llm_semaphores, get_llm_semaphore
    configure_llm_semaphores({"openai": 2, "anthropic": 5})
    sem_o = get_llm_semaphore("openai")
    sem_a = get_llm_semaphore("anthropic")
    assert sem_o is not sem_a
    assert sem_o._value == 2
    assert sem_a._value == 5


def test_baseline_short_uniqueness():
    """All default baseline short names must be unique."""
    from driver.config import _make_default_baselines
    baselines = _make_default_baselines()
    shorts = [b.short for b in baselines]
    assert len(shorts) == 3, f"expected 3 default baselines, got {len(shorts)}"
    assert len(set(shorts)) == 3, f"baseline short duplicated: {shorts}"
    for name in ("naive", "claude-code", "hpc-main"):
        assert name in shorts, f"missing baseline {name}"
    assert "hpc-noW" not in shorts, "hpc-noW is a B2-ablation-only baseline, not in the default set"
