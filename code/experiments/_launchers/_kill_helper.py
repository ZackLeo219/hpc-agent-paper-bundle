from __future__ import annotations

import asyncio
import os
import signal
from typing import Optional


async def term_then_kill(proc: asyncio.subprocess.Process,
                         term_grace_s: float = 60.0,
                         post_kill_drain_s: float = 5.0) -> None:
    """SIGTERM the whole process group, wait term_grace_s, then SIGKILL."""
    if proc.returncode is not None:
        return

    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        return

    try:
        await asyncio.wait_for(proc.wait(), timeout=term_grace_s)
        return
    except asyncio.TimeoutError:
        pass

    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=post_kill_drain_s)
    except asyncio.TimeoutError:
        pass


async def kill_pgid(pgid: int,
                    term_grace_s: float = 60.0) -> None:
    """Pgid-only variant for callers that have just a pgid (no Process handle)."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        return

    waited = 0.0
    while waited < term_grace_s:
        await asyncio.sleep(1.0)
        waited += 1.0
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, OSError):
            return

    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass
