"""driver/retry — transient retry policy (<= 3, exponential backoff)."""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Awaitable, Callable, TypeVar

log = logging.getLogger("driver.retry")

T = TypeVar("T")


TRANSIENT_KEYWORDS = (
    "timeout", "timed out", "rate limit", "429", "503", "502", "500",
    "connection", "broken pipe", "reset by peer", "temporarily unavailable",
    "overloaded", "service unavailable",
)


class TaskLevelFailure(Exception):
    """Task-level failure — e.g. sbatch FAILED inside the runner, or numerical non-convergence; NOT retried."""


class TransientError(Exception):
    """Transient error (network / 5xx / timeout, etc.); should be retried."""


def is_transient(err: BaseException) -> bool:
    """Determine whether an exception is transient."""
    if isinstance(err, TaskLevelFailure):
        return False
    if isinstance(err, TransientError):
        return True
    if isinstance(err, asyncio.TimeoutError):
        return True
    msg = str(err).lower()
    return any(k in msg for k in TRANSIENT_KEYWORDS)


async def run_with_retry(
    fn: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    backoff_s: tuple[float, ...] = (60.0, 300.0, 1800.0),
    label: str = "task",
) -> T:
    """Run fn up to max_retries+1 times; on transient failure, retry with backoff."""
    last_err: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except TaskLevelFailure:
            raise
        except Exception as e:
            last_err = e
            transient = is_transient(e)
            log.warning(
                "[retry] %s attempt=%d/%d transient=%s err=%s",
                label, attempt + 1, max_retries + 1, transient, str(e)[:200],
            )
            if not transient or attempt >= max_retries:
                break
            wait_s = backoff_s[min(attempt, len(backoff_s) - 1)]
            if "429" in str(e) or "rate" in str(e).lower():
                wait_s = max(wait_s, 60.0)
            jitter = random.uniform(0, wait_s * 0.15)
            await asyncio.sleep(wait_s + jitter)
    raise last_err or RuntimeError(f"{label} failed without explicit exception")
