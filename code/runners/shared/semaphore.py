"""semaphore — global LLM rate-limit control (bucketed per provider)."""
from __future__ import annotations

import asyncio
import contextlib
from typing import Dict

_DEFAULT_LIMITS: Dict[str, int] = {
    "openai": 5,
    "anthropic": 100,
}

_SEMAPHORES: Dict[str, asyncio.Semaphore] = {}


def configure_llm_semaphores(limits: Dict[str, int] | None = None) -> None:
    """Configure (reset) the global LLM semaphore sizes. Called once at driver startup."""
    global _SEMAPHORES
    _SEMAPHORES = {}
    effective = limits if limits is not None else dict(_DEFAULT_LIMITS)
    for provider, limit in effective.items():
        _SEMAPHORES[provider] = asyncio.Semaphore(max(1, int(limit)))


def get_llm_semaphore(provider: str) -> asyncio.Semaphore:
    """Get the semaphore for the given provider. First access auto-inits from _DEFAULT_LIMITS."""
    if provider not in _SEMAPHORES:
        limit = _DEFAULT_LIMITS.get(provider, 5)
        _SEMAPHORES[provider] = asyncio.Semaphore(limit)
    return _SEMAPHORES[provider]


@contextlib.asynccontextmanager
async def llm_slot(provider: str):
    """Acquire one LLM slot as an async context manager."""
    sem = get_llm_semaphore(provider)
    await sem.acquire()
    try:
        yield
    finally:
        sem.release()


def reset_llm_semaphores() -> None:
    """For unit tests: fully clear the semaphore config; the next get will lazy-init."""
    global _SEMAPHORES
    _SEMAPHORES = {}
