"""runners/shared/codex_usage.py — query anon-codex-proxy.example.com /v1/usage endpoint"""
from __future__ import annotations

import logging
from typing import Any

import httpx

log = logging.getLogger("runners.codex_usage")


USAGE_KEYS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_creation_tokens",
    "total_tokens",
)


async def snapshot_codex_usage(
    api_key: str,
    base_url: str,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """GET {base_url}/usage → returns today.* dict."""
    if not api_key or not base_url:
        return {}
    url = base_url.rstrip("/") + "/usage"
    try:
        async with httpx.AsyncClient(timeout=timeout) as c:
            r = await c.get(url, headers={"Authorization": f"Bearer {api_key}"})
            if r.status_code != 200:
                log.debug("snapshot_codex_usage non-200: %s %s", r.status_code, r.text[:120])
                return {}
            d = r.json()
            today = (d.get("usage") or {}).get("today") or d.get("today") or {}
            if not isinstance(today, dict):
                return {}
            return {k: int(today.get(k, 0) or 0) for k in USAGE_KEYS}
    except Exception as e:
        log.warning("snapshot_codex_usage failed: %s: %s", type(e).__name__, e)
        return {}


def codex_usage_delta(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, int]:
    """Compute per-run delta. Empty dict if either side missing."""
    if not before or not after:
        return {}
    out = {}
    for k in USAGE_KEYS:
        b = int(before.get(k, 0) or 0)
        a = int(after.get(k, 0) or 0)
        out[k] = max(0, a - b)
    return out


def snapshot_codex_usage_sync(api_key: str, base_url: str, timeout: float = 8.0) -> dict[str, Any]:
    """Sync wrapper for non-async contexts (e.g., trace_writer finalize)."""
    if not api_key or not base_url:
        return {}
    url = base_url.rstrip("/") + "/usage"
    try:
        with httpx.Client(timeout=timeout) as c:
            r = c.get(url, headers={"Authorization": f"Bearer {api_key}"})
            if r.status_code != 200:
                return {}
            d = r.json()
            today = (d.get("usage") or {}).get("today") or d.get("today") or {}
            if not isinstance(today, dict):
                return {}
            return {k: int(today.get(k, 0) or 0) for k in USAGE_KEYS}
    except Exception:
        return {}
