"""ssh_runner — thin wrapper over ssh / sftp."""
from __future__ import annotations

import asyncio
import logging
import os
import shlex
from dataclasses import dataclass

log = logging.getLogger("runners.ssh_runner")


@dataclass
class SSHResult:
    """Return structure for ssh_run."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


async def ssh_run(
    host: str,
    cmd: str,
    timeout: float = 300.0,
    env: dict[str, str] | None = None,
) -> SSHResult:
    """ssh <host> <cmd>. Uses the host alias from ~/.ssh/config."""
    ssh_cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "StrictHostKeyChecking=accept-new",
        host,
        cmd,
    ]
    proc_env = {**os.environ, **(env or {})}
    try:
        proc = await asyncio.create_subprocess_exec(
            *ssh_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            return SSHResult(returncode=124, stdout="", stderr="ssh timeout", timed_out=True)
    except FileNotFoundError as e:
        return SSHResult(returncode=127, stdout="", stderr=f"ssh not found: {e}")
    except Exception as e:
        return SSHResult(returncode=1, stdout="", stderr=f"ssh exec error: {e}")
    return SSHResult(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=(stdout_b or b"").decode("utf-8", errors="replace"),
        stderr=(stderr_b or b"").decode("utf-8", errors="replace"),
    )


async def sftp_put(
    host: str,
    local_path: str,
    remote_path: str,
    timeout: float = 120.0,
) -> SSHResult:
    """scp local -> remote. Fails if the remote directory does not exist; mkdir via ssh_run first."""
    cmd = [
        "scp",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-q",
        local_path,
        f"{host}:{remote_path}",
    ]
    return await _run_subprocess(cmd, timeout=timeout)


async def sftp_get(
    host: str,
    remote_path: str,
    local_path: str,
    timeout: float = 120.0,
) -> SSHResult:
    """scp remote -> local. Fails if the local directory does not exist."""
    cmd = [
        "scp",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-q",
        f"{host}:{remote_path}",
        local_path,
    ]
    return await _run_subprocess(cmd, timeout=timeout)


async def remote_cat(
    host: str, path: str, max_bytes: int = 100_000, timeout: float = 30.0,
) -> str:
    """Read a remote file (head -c max_bytes). Returns "" if the file is missing or unreadable."""
    cmd = f"head -c {max_bytes} {shlex.quote(path)} 2>/dev/null"
    r = await ssh_run(host, cmd, timeout=timeout)
    return r.stdout if r.ok else ""


async def remote_stat(
    host: str, path: str, timeout: float = 15.0,
) -> tuple[bool, int]:
    """Remote stat. Returns (exists, size_bytes)."""
    cmd = f"stat -c '%s' {shlex.quote(path)} 2>/dev/null"
    r = await ssh_run(host, cmd, timeout=timeout)
    if not r.ok or not r.stdout.strip():
        return (False, 0)
    try:
        return (True, int(r.stdout.strip()))
    except ValueError:
        return (False, 0)


async def remote_find_files(
    host: str,
    root: str,
    pattern: str = "*",
    max_depth: int = 5,
    timeout: float = 60.0,
) -> list[str]:
    """ssh find <root> -type f -name <pattern> -maxdepth N. Returns a list of absolute paths."""
    safe_pattern = shlex.quote(pattern)
    safe_root = shlex.quote(root)
    cmd = (
        f"find {safe_root} -maxdepth {max_depth} -type f -name {safe_pattern} 2>/dev/null"
    )
    r = await ssh_run(host, cmd, timeout=timeout)
    if not r.ok:
        return []
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


async def remote_mkdir(host: str, path: str, timeout: float = 15.0) -> SSHResult:
    """ssh mkdir -p <path>."""
    cmd = f"mkdir -p {shlex.quote(path)}"
    return await ssh_run(host, cmd, timeout=timeout)


async def remote_sha256(host: str, path: str, timeout: float = 60.0) -> str:
    """ssh sha256sum. Returns '' on failure."""
    cmd = f"sha256sum {shlex.quote(path)} 2>/dev/null"
    r = await ssh_run(host, cmd, timeout=timeout)
    if not r.ok:
        return ""
    parts = r.stdout.split(None, 1)
    if not parts:
        return ""
    return parts[0]


async def _run_subprocess(cmd: list[str], timeout: float) -> SSHResult:
    """Generic subprocess wrapper, used for scp."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            return SSHResult(returncode=124, stdout="", stderr="cmd timeout", timed_out=True)
    except FileNotFoundError as e:
        return SSHResult(returncode=127, stdout="", stderr=f"cmd not found: {e}")
    except Exception as e:
        return SSHResult(returncode=1, stdout="", stderr=f"cmd exec error: {e}")
    return SSHResult(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=(stdout_b or b"").decode("utf-8", errors="replace"),
        stderr=(stderr_b or b"").decode("utf-8", errors="replace"),
    )
