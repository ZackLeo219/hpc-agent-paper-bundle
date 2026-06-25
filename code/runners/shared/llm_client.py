"""llm_client — unified OpenAI / Anthropic client wrapper."""
from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterable

from runners.shared.semaphore import llm_slot

log = logging.getLogger("runners.llm_client")


@dataclass
class LLMUsage:
    """Token / cost usage for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    is_estimated: bool = False

    def __add__(self, other: "LLMUsage") -> "LLMUsage":
        return LLMUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            is_estimated=self.is_estimated or other.is_estimated,
        )


_TIKTOKEN_ENC_CACHE: dict[str, Any] = {}


def _get_tiktoken_encoding(model: str = "gpt-5.5"):
    """Lazy-import + cache tiktoken encoding by model family."""
    if "claude" in model.lower():
        enc_name = "cl100k_base"
    else:
        enc_name = "o200k_base"
    if enc_name in _TIKTOKEN_ENC_CACHE:
        return _TIKTOKEN_ENC_CACHE[enc_name]
    try:
        import tiktoken  # type: ignore[import-untyped]
        enc = tiktoken.get_encoding(enc_name)
    except Exception as e:
        log.warning("tiktoken get_encoding('%s') failed: %s; falling back to char-count / 4 estimate", enc_name, e)
        enc = None
    _TIKTOKEN_ENC_CACHE[enc_name] = enc
    return enc


def estimate_tokens(text: str, model: str = "gpt-5.5") -> int:
    """Estimate the token count of a string. Falls back to 4 char/token if tiktoken is missing or encoding fails."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding(model)
    if enc is None:
        return max(2, len(text) // 4)
    try:
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        return max(2, len(text) // 4)


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    model: str = "gpt-5.5",
    system: str = "",
) -> int:
    """Estimate the total prompt tokens of a chat messages list (including role overhead)."""
    total = 0
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content_str = "\n".join(
                str(c.get("text", c)) if isinstance(c, dict) else str(c)
                for c in content
            )
        else:
            content_str = str(content or "")
        total += estimate_tokens(content_str, model=model) + estimate_tokens(role, model=model) + 4
    if system:
        total += estimate_tokens(system, model=model) + 4
    return total + 3


def fill_usage_if_missing(
    usage: LLMUsage,
    messages: list[dict[str, Any]] | None = None,
    completion: str = "",
    model: str = "gpt-5.5",
    system: str = "",
) -> LLMUsage:
    """If LLMUsage is empty (the SDK returned no usage), fill it via tiktoken estimation and mark is_estimated."""
    if usage.prompt_tokens > 0 or usage.completion_tokens > 0:
        return usage
    p = estimate_messages_tokens(messages or [], model=model, system=system)
    c = estimate_tokens(completion, model=model)
    return LLMUsage(
        prompt_tokens=p,
        completion_tokens=c,
        total_tokens=p + c,
        cache_creation_tokens=usage.cache_creation_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        is_estimated=True,
    )


@dataclass
class LLMCallResult:
    """Output of a single LLM call."""

    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    finish_reason: str = "stop"
    retry_count: int = 0
    duration_ms: int = 0
    model: str = ""
    raw_response: Any = None


class LLMClient:
    """Unified cross-provider client base. Baseline runners interact only with this class."""

    provider: str = "base"

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model: str,
        max_retries: int = 3,
        timeout_s: float = 120.0,
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.cumulative_usage = LLMUsage()
        self.call_log: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        seed: int | None = None,
        **kwargs: Any,
    ) -> LLMCallResult:
        """Unified entry point. Subclasses override _do_complete; this handles retry + slot + usage accumulation."""
        async with llm_slot(self.provider):
            return await self._with_retry(
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                **kwargs,
            )

    async def _with_retry(self, **kwargs: Any) -> LLMCallResult:
        """Retry loop: network / 5xx / 429 retried up to max_retries with exponential backoff."""
        last_err: Exception | None = None
        ts_start = time.time()
        for attempt in range(self.max_retries + 1):
            try:
                result = await self._do_complete(**kwargs)
                result.retry_count = attempt
                result.duration_ms = int((time.time() - ts_start) * 1000)
                result.model = self.model
                self.cumulative_usage = self.cumulative_usage + result.usage
                self._record_call(result, ok=True)
                return result
            except _LLMRetryableError as e:
                last_err = e
                if attempt >= self.max_retries:
                    break
                backoff = self._retry_backoff(attempt, e)
                log.warning(
                    "LLM call retryable error attempt=%d/%d backoff=%.1fs err=%s",
                    attempt + 1, self.max_retries, backoff, e,
                )
                await asyncio.sleep(backoff)
                continue
            except Exception as e:
                last_err = e
                log.error("LLM call non-retryable err: %s", e)
                break
        result = LLMCallResult(
            content="",
            finish_reason="error",
            retry_count=self.max_retries,
            duration_ms=int((time.time() - ts_start) * 1000),
            model=self.model,
        )
        self._record_call(result, ok=False, err=str(last_err))
        raise last_err or RuntimeError("LLM call failed without exception object")

    def _retry_backoff(self, attempt: int, err: Exception) -> float:
        """Exponential backoff: 5 / 30 / 120 + jitter. 429 waits an extra 60s."""
        base = (5.0, 30.0, 120.0)[min(attempt, 2)]
        if "429" in str(err) or "rate" in str(err).lower():
            base = max(base, 60.0)
        jitter = random.uniform(0, base * 0.2)
        return base + jitter

    def _record_call(self, result: LLMCallResult, ok: bool, err: str = "") -> None:
        """Accumulate into self.call_log for the trace_writer."""
        rec = {
            "ts_utc": _utc_iso(),
            "model": result.model,
            "tokens_in": result.usage.prompt_tokens,
            "tokens_out": result.usage.completion_tokens,
            "tokens_total": result.usage.total_tokens,
            "cache_creation_tokens": result.usage.cache_creation_tokens,
            "cache_read_tokens": result.usage.cache_read_tokens,
            "tokens_estimated": result.usage.is_estimated,
            "duration_ms": result.duration_ms,
            "retry_count": result.retry_count,
            "finish_reason": result.finish_reason,
            "ok": ok,
        }
        if err:
            rec["error"] = err[:500]
        self.call_log.append(rec)

    async def _do_complete(self, **kwargs: Any) -> LLMCallResult:
        raise NotImplementedError("subclasses must implement _do_complete")


class _LLMRetryableError(Exception):
    """Internal. Network / 5xx / 429 are wrapped in this and caught by the retry loop."""


class OpenAIClient(LLMClient):
    """OpenAI Python SDK (including compatible endpoints such as anon-codex-proxy.example.com / dashscope)."""

    provider = "openai"

    def __init__(self, endpoint: str, api_key: str, model: str = "gpt-5.5", **kw: Any):
        super().__init__(endpoint=endpoint, api_key=api_key, model=model, **kw)
        try:
            from openai import AsyncOpenAI  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError(
                "openai SDK not installed. pip install 'openai>=1.0' then retry"
            ) from e
        self._client = AsyncOpenAI(api_key=api_key, base_url=endpoint, timeout=self.timeout_s)

    async def _do_complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        seed: int | None = None,
        **kwargs: Any,
    ) -> LLMCallResult:
        try:
            kw: dict[str, Any] = dict(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if seed is not None:
                kw["seed"] = int(seed)
            if tools:
                kw["tools"] = tools
                kw["tool_choice"] = "auto"
            if self.model.startswith("gpt-5.5"):
                import os as _os
                kw["reasoning_effort"] = _os.environ.get(
                    "PAPER_REASONING_EFFORT", "xhigh"
                )
            resp = await self._client.chat.completions.create(**kw)
        except Exception as e:
            msg = str(e)
            if any(k in msg.lower() for k in (
                "rate limit", "429", "timeout", "connection", "503", "502", "500",
            )):
                raise _LLMRetryableError(msg) from e
            raise

        choice = resp.choices[0]
        msg = choice.message
        usage_obj = resp.usage
        usage = LLMUsage(
            prompt_tokens=int(getattr(usage_obj, "prompt_tokens", 0)) if usage_obj else 0,
            completion_tokens=int(getattr(usage_obj, "completion_tokens", 0)) if usage_obj else 0,
            total_tokens=int(getattr(usage_obj, "total_tokens", 0)) if usage_obj else 0,
        )
        usage = fill_usage_if_missing(
            usage,
            messages=messages,
            completion=msg.content or "",
            model=self.model,
        )
        tcs = []
        for tc in (msg.tool_calls or []):
            tcs.append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            })
        return LLMCallResult(
            content=msg.content or "",
            tool_calls=tcs,
            usage=usage,
            finish_reason=str(choice.finish_reason or "stop"),
            raw_response=resp,
        )


class AnthropicClient(LLMClient):
    """Anthropic Python SDK, Claude Opus 4.7."""

    provider = "anthropic"

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str = "",
        model: str = "claude-opus-4-7",
        **kw: Any,
    ):
        super().__init__(endpoint=endpoint or "", api_key=api_key, model=model, **kw)
        try:
            from anthropic import AsyncAnthropic  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError(
                "anthropic SDK not installed. pip install 'anthropic>=0.34' then retry"
            ) from e
        kw_init: dict[str, Any] = {"api_key": api_key, "timeout": self.timeout_s}
        if endpoint:
            kw_init["base_url"] = endpoint
        self._client = AsyncAnthropic(**kw_init)

    async def _do_complete(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        system: str = "",
        seed: int | None = None,
        **kwargs: Any,
    ) -> LLMCallResult:
        sys_text = system or ""
        msg_for_api = []
        for m in messages:
            if m.get("role") == "system":
                sys_text = sys_text + "\n" + m.get("content", "") if sys_text else m.get("content", "")
                continue
            msg_for_api.append({"role": m["role"], "content": m["content"]})

        try:
            kw: dict[str, Any] = dict(
                model=self.model,
                messages=msg_for_api,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if sys_text:
                kw["system"] = sys_text
            if tools:
                kw["tools"] = tools
            resp = await self._client.messages.create(**kw)
        except Exception as e:
            msg = str(e)
            if any(k in msg.lower() for k in (
                "rate limit", "429", "timeout", "connection", "503", "502", "500", "overloaded",
            )):
                raise _LLMRetryableError(msg) from e
            raise

        text_parts = []
        tcs = []
        for block in resp.content:
            btype = getattr(block, "type", "")
            if btype == "text":
                text_parts.append(getattr(block, "text", ""))
            elif btype == "tool_use":
                tcs.append({
                    "id": getattr(block, "id", ""),
                    "name": getattr(block, "name", ""),
                    "arguments": getattr(block, "input", {}),
                })

        usage_obj = getattr(resp, "usage", None)
        usage = LLMUsage(
            prompt_tokens=int(getattr(usage_obj, "input_tokens", 0)) if usage_obj else 0,
            completion_tokens=int(getattr(usage_obj, "output_tokens", 0)) if usage_obj else 0,
            cache_creation_tokens=int(getattr(usage_obj, "cache_creation_input_tokens", 0) or 0)
                                    if usage_obj else 0,
            cache_read_tokens=int(getattr(usage_obj, "cache_read_input_tokens", 0) or 0)
                                    if usage_obj else 0,
        )
        usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

        usage = fill_usage_if_missing(
            usage,
            messages=msg_for_api,
            completion="".join(text_parts),
            model=self.model,
            system=sys_text,
        )

        return LLMCallResult(
            content="".join(text_parts),
            tool_calls=tcs,
            usage=usage,
            finish_reason=str(getattr(resp, "stop_reason", "stop") or "stop"),
            raw_response=resp,
        )


class MockLLMClient(LLMClient):
    """Mock client: does not call the external API; returns scripted responses. For pytest."""

    provider = "mock"

    def __init__(
        self,
        endpoint: str = "mock://",
        api_key: str = "mock-key",
        model: str = "mock-model",
        scripted_responses: list[LLMCallResult] | None = None,
        **kw: Any,
    ):
        super().__init__(endpoint=endpoint, api_key=api_key, model=model, **kw)
        self.scripted = scripted_responses or []
        self._call_index = 0

    async def _do_complete(self, **kwargs: Any) -> LLMCallResult:
        if self._call_index >= len(self.scripted):
            return LLMCallResult(
                content="mock-response",
                usage=LLMUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                finish_reason="stop",
            )
        result = self.scripted[self._call_index]
        self._call_index += 1
        return result


def _utc_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_llm_client(
    provider: str,
    endpoint: str = "",
    api_key: str = "",
    model: str = "",
    **kw: Any,
) -> LLMClient:
    """Factory: build the appropriate client from the provider name."""
    p = provider.strip().lower()
    if p == "openai":
        return OpenAIClient(endpoint=endpoint, api_key=api_key, model=model or "gpt-5.5", **kw)
    if p == "anthropic":
        return AnthropicClient(
            endpoint=endpoint or None,
            api_key=api_key,
            model=model or "claude-opus-4-7",
            **kw,
        )
    if p == "mock":
        return MockLLMClient(**kw)
    raise ValueError(f"unknown LLM provider: {provider}")
