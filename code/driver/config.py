"""driver/config — baseline configs + LLM endpoint + concurrency cap."""
from __future__ import annotations

import dataclasses
import os
from typing import Type

from runners.base_runner import BaseRunner


@dataclasses.dataclass
class BaselineConfig:
    """Runner factory config for a single baseline."""

    short: str
    runner_cls: Type[BaseRunner]
    provider: str
    model: str
    endpoint: str
    api_key_env: str
    extra: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class OrchestratorConfig:
    """Global driver config."""

    baselines: list[BaselineConfig]
    runs_dir: str = "data/runs"
    tasks_dir: str = "scoring/tasks"
    checkpoint_path: str = "data/runs/done_runs.txt"

    task_concurrency: int = 30
    llm_concurrency_openai: int = 5
    llm_concurrency_anthropic: int = 100

    replicate_ids: tuple[int, ...] = (1, 2, 3)

    max_retries: int = 3
    retry_backoff_s: tuple[float, float, float] = (60.0, 300.0, 1800.0)

    sacct_host: str = "cluster"

    fork_base_url: str = "http://localhost:12024"
    paper_user_email: str = "paper@example.com"
    paper_user_password: str = ""
    fork_trace_dir: str = "data/runs"

    fork_base_url_now: str = "http://localhost:24025"
    paper_user_email_now: str = "paper-smoke-2@example.com"

    only_baselines: tuple[str, ...] = ()
    only_tasks: tuple[str, ...] = ()
    only_replicates: tuple[int, ...] = ()


def _make_default_baselines() -> list[BaselineConfig]:
    """Default baselines for the orchestrator entry point."""
    from runners.claude_code_runner import ClaudeCodeRunner
    from runners.hpc_agent_runner import HpcAgentRunner
    from runners.naive_runner import NaiveRunner

    openai_endpoint = os.getenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
    return [
        BaselineConfig(
            short="naive",
            runner_cls=NaiveRunner,
            provider="openai",
            model=os.getenv("PAPER_GPT_MODEL", "gpt-5.5"),
            endpoint=openai_endpoint,
            api_key_env="OPENAI_API_KEY",
        ),
        BaselineConfig(
            short="claude-code",
            runner_cls=ClaudeCodeRunner,
            provider="anthropic",
            model=os.getenv("PAPER_CLAUDE_MODEL", "claude-opus-4-7"),
            endpoint=os.getenv("ANTHROPIC_API_BASE_URL", ""),
            api_key_env="ANTHROPIC_API_KEY",
        ),
        BaselineConfig(
            short="hpc-main",
            runner_cls=HpcAgentRunner,
            provider="openai",
            model=os.getenv("PAPER_GPT_MODEL", "gpt-5.5"),
            endpoint=openai_endpoint,
            api_key_env="OPENAI_API_KEY",
            extra={"variant": "hpc-main"},
        ),
    ]


def build_default_config(**overrides) -> OrchestratorConfig:
    """Default OrchestratorConfig (default baselines enabled). overrides directly override any field."""
    baselines = _make_default_baselines()
    cfg = OrchestratorConfig(baselines=baselines)
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _make_b2_baselines() -> list[BaselineConfig]:
    """B2 microbench (paper §5.2) — 4-baseline contrast for skill+agent"""
    from runners.claude_code_runner import ClaudeCodeRunner
    from runners.hard_dispatcher_runner import HardDispatcherRunner
    from runners.hpc_agent_runner import HpcAgentRunner
    from runners.naive_runner import NaiveRunner

    openai_endpoint = os.getenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
    return [
        BaselineConfig(
            short="hpc-main",
            runner_cls=HpcAgentRunner,
            provider="openai",
            model=os.getenv("PAPER_GPT_MODEL", "gpt-5.5"),
            endpoint=openai_endpoint,
            api_key_env="OPENAI_API_KEY",
            extra={"variant": "hpc-main"},
        ),
        BaselineConfig(
            short="hard-dispatcher",
            runner_cls=HardDispatcherRunner,
            provider="openai",
            model=os.getenv("PAPER_GPT_MODEL", "gpt-5.5"),
            endpoint=openai_endpoint,
            api_key_env="OPENAI_API_KEY",
        ),
        BaselineConfig(
            short="naive",
            runner_cls=NaiveRunner,
            provider="openai",
            model=os.getenv("PAPER_GPT_MODEL", "gpt-5.5"),
            endpoint=openai_endpoint,
            api_key_env="OPENAI_API_KEY",
        ),
        BaselineConfig(
            short="claude-code",
            runner_cls=ClaudeCodeRunner,
            provider="anthropic",
            model=os.getenv("PAPER_CLAUDE_MODEL", "claude-opus-4-7"),
            endpoint=os.getenv("ANTHROPIC_API_BASE_URL", ""),
            api_key_env="ANTHROPIC_API_KEY",
        ),
    ]


def _make_b2_ablation_baselines() -> list[BaselineConfig]:
    """B2 5-layer ablation: hpc-noW (no watcher / L1 disabled) variant only."""
    from runners.hpc_agent_runner import HpcAgentRunner
    openai_endpoint = os.getenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
    return [
        BaselineConfig(
            short="hpc-noW",
            runner_cls=HpcAgentRunner,
            provider="openai",
            model=os.getenv("PAPER_GPT_MODEL", "gpt-5.5"),
            endpoint=openai_endpoint,
            api_key_env="OPENAI_API_KEY",
            extra={"variant": "hpc-noW"},
        ),
    ]


def build_b2_ablation_config(**overrides) -> OrchestratorConfig:
    """B2 5-layer ablation (hpc-noW × 8 tasks × 3 reps = 24 runs)."""
    baselines = _make_b2_ablation_baselines()
    cfg = OrchestratorConfig(baselines=baselines)
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def build_b2_config(**overrides) -> OrchestratorConfig:
    """B2 microbench config (4 baseline × 8 fault scenarios × 3 rep = 96 runs)."""
    baselines = _make_b2_baselines()
    cfg = OrchestratorConfig(baselines=baselines)
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def build_runner(
    baseline_cfg: BaselineConfig,
    sacct_host: str = "cluster",
    fork_base_url: str = "http://localhost:12024",
    paper_user_email: str = "paper@example.com",
    paper_user_password: str = "",
    fork_trace_dir: str = "data/runs",
    fork_base_url_now: str = "http://localhost:24025",
    paper_user_email_now: str = "paper-smoke-2@example.com",
) -> BaseRunner:
    """Factory: instantiate a runner from baseline_cfg (fresh per call, for isolation)."""
    api_key = os.getenv(baseline_cfg.api_key_env, "")
    if baseline_cfg.short in ("hpc-noW", "hpc-main"):
        variant = baseline_cfg.extra.get("variant", baseline_cfg.short)
        if variant == "hpc-noW":
            sel_base_url = fork_base_url_now
            sel_user = paper_user_email_now
        else:
            sel_base_url = fork_base_url
            sel_user = paper_user_email
        return baseline_cfg.runner_cls(
            fork_base_url=sel_base_url,
            paper_user_email=sel_user,
            paper_user_password=paper_user_password,
            fork_trace_dir=fork_trace_dir,
            sacct_host=sacct_host,
            **baseline_cfg.extra,
        )
    return baseline_cfg.runner_cls(
        llm_endpoint=baseline_cfg.endpoint,
        llm_api_key=api_key,
        llm_model=baseline_cfg.model,
        sacct_host=sacct_host,
        **baseline_cfg.extra,
    )
