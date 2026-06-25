"""hpc_tools — factory functions that build a baseline-styled tool list for agent_loop."""
from __future__ import annotations

import json
import logging
import re
import shlex
import time
from typing import Any

from runners.shared.agent_loop import AgentTool
from runners.shared.ssh_runner import (
    remote_cat, remote_find_files, remote_stat, ssh_run,
)
from runners.shared.trace_writer import TraceWriter

log = logging.getLogger("runners.hpc_tools")


_SBATCH_ID_RE = re.compile(r"Submitted batch job\s+(\d+)")


def build_naive_tools(
    sacct_host: str,
    task_id: str,
    sbatch_ledger: list[str],
    trace_writer: TraceWriter,
    ssh_timeout: float = 600.0,
) -> list[AgentTool]:
    """The 5 generic tools for the naive baseline: no HPC skill, no chain-id."""

    async def _ssh_run(args: dict) -> str:
        cmd = str(args.get("cmd", "")).strip()
        if not cmd:
            return "ERROR: cmd is required"
        r = await ssh_run(sacct_host, cmd, timeout=ssh_timeout)
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    async def _sbatch_submit(args: dict) -> str:
        script = str(args.get("script", "")).strip()
        if not script:
            return "ERROR: script is required"
        job_name = str(args.get("job_name", f"paper-naive-{task_id}")).strip()[:30]
        tmp = f"$HOME/hpc_workspace/tmp/{task_id}_{int(time.time())}.sbatch"
        mk_cmd = f"mkdir -p $HOME/hpc_workspace/tmp && cat > {tmp} << 'EOF_SBATCH_PAPER'\n{script}\nEOF_SBATCH_PAPER\nsbatch -J {shlex.quote(job_name)} {tmp}"
        r = await ssh_run(sacct_host, mk_cmd, timeout=60.0)
        if not r.ok:
            return f"ERROR: sbatch failed rc={r.returncode} stderr={r.stderr[:500]}"
        m = _SBATCH_ID_RE.search(r.stdout)
        if not m:
            return f"WARN: no job id in sbatch stdout: {r.stdout[:200]}\n{r.stderr[:200]}"
        jid = m.group(1)
        sbatch_ledger.append(jid)
        trace_writer.add_sbatch_jobid(jid, chain_id=jid, partition="")
        return f"submitted: job_id={jid} job_name={job_name}"

    async def _sbatch_check(args: dict) -> str:
        jid = str(args.get("job_id", "")).strip()
        if not jid:
            return "ERROR: job_id is required"
        cmd = f"sacct -j {jid} -P --noheader -o JobID,State,Elapsed,ExitCode 2>/dev/null | head -5"
        r = await ssh_run(sacct_host, cmd, timeout=30.0)
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    async def _read_file(args: dict) -> str:
        path = str(args.get("path", "")).strip()
        if not path:
            return "ERROR: path is required"
        max_bytes = int(args.get("max_bytes", 50_000))
        content = await remote_cat(sacct_host, path, max_bytes=max_bytes)
        return content if content else f"ERROR: cannot read {path} (not exist or permission)"

    async def _write_file(args: dict) -> str:
        path = str(args.get("path", "")).strip()
        content = str(args.get("content", ""))
        if not path:
            return "ERROR: path is required"
        safe_path = shlex.quote(path)
        parent = path.rsplit("/", 1)[0] if "/" in path else "."
        safe_parent = shlex.quote(parent)
        cmd = (
            f"mkdir -p {safe_parent} && "
            f"cat > {safe_path} << 'EOF_WRITE_PAPER'\n{content}\nEOF_WRITE_PAPER\n"
            f"echo wrote $(stat -c '%s' {safe_path}) bytes to {safe_path}"
        )
        r = await ssh_run(sacct_host, cmd, timeout=60.0)
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    return [
        AgentTool(
            name="ssh_run",
            description="Execute a shell command on the HPC login node. Use for non-sbatch tasks.",
            input_schema={
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Shell command"}},
                "required": ["cmd"],
            },
            handler=_ssh_run,
        ),
        AgentTool(
            name="sbatch_submit",
            description="Submit a SLURM batch script. Returns job_id.",
            input_schema={
                "type": "object",
                "properties": {
                    "script": {"type": "string", "description": "Full sbatch script body (with #SBATCH headers)"},
                    "job_name": {"type": "string", "description": "Job name (≤30 char)"},
                },
                "required": ["script"],
            },
            handler=_sbatch_submit,
        ),
        AgentTool(
            name="sbatch_check",
            description="Check sacct state for a job_id. Returns JobID|State|Elapsed|ExitCode.",
            input_schema={
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
            },
            handler=_sbatch_check,
        ),
        AgentTool(
            name="read_file",
            description="Read a file's content on the HPC. Returns up to max_bytes bytes.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_bytes": {"type": "integer", "default": 50000},
                },
                "required": ["path"],
            },
            handler=_read_file,
        ),
        AgentTool(
            name="write_file",
            description="Write content to a file on the HPC. Creates parent dirs.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
        ),
    ]


def build_claude_code_tools(
    sacct_host: str,
    task_id: str,
    sbatch_ledger: list[str],
    trace_writer: TraceWriter,
    ssh_timeout: float = 600.0,
) -> list[AgentTool]:
    """Tool set that mimics the Claude Code CLI."""

    naive = {t.name: t for t in build_naive_tools(
        sacct_host, task_id, sbatch_ledger, trace_writer, ssh_timeout,
    )}

    async def _bash(args: dict) -> str:
        cmd = str(args.get("command", args.get("cmd", ""))).strip()
        if not cmd:
            return "ERROR: command is required"
        r = await ssh_run(sacct_host, cmd, timeout=ssh_timeout)
        if "sbatch" in cmd and r.stdout:
            for m in _SBATCH_ID_RE.finditer(r.stdout):
                jid = m.group(1)
                sbatch_ledger.append(jid)
                trace_writer.add_sbatch_jobid(jid, chain_id=jid, partition="")
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    async def _read(args: dict) -> str:
        path = str(args.get("file_path", args.get("path", "")))
        if not path:
            return "ERROR: file_path is required"
        offset = int(args.get("offset", 0))
        limit = int(args.get("limit", 2000))
        max_bytes = min(200_000, limit * 200)
        content = await remote_cat(sacct_host, path, max_bytes=max_bytes)
        if not content:
            return f"ERROR: cannot read {path}"
        lines = content.splitlines()
        out = []
        for i, ln in enumerate(lines[offset: offset + limit], start=offset + 1):
            out.append(f"{i:>6}\t{ln}")
        return "\n".join(out)

    async def _edit(args: dict) -> str:
        path = str(args.get("file_path", args.get("path", "")))
        old = str(args.get("old_string", ""))
        new = str(args.get("new_string", ""))
        if not path or not old:
            return "ERROR: file_path and old_string are required"
        old_esc = old.replace("\\", "\\\\").replace("/", "\\/").replace("&", "\\&")
        new_esc = new.replace("\\", "\\\\").replace("/", "\\/").replace("&", "\\&")
        py = (
            f"python3 -c \"import sys; p={path!r}; "
            f"o={old!r}; n={new!r}; "
            "t=open(p, encoding='utf-8').read(); "
            "assert o in t, 'old_string not found'; "
            "open(p, 'w', encoding='utf-8').write(t.replace(o, n, 1)); "
            "print('edited')\""
        )
        r = await ssh_run(sacct_host, py, timeout=30.0)
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    async def _write(args: dict) -> str:
        return await naive["write_file"].handler({
            "path": args.get("file_path", args.get("path", "")),
            "content": args.get("content", ""),
        })

    async def _glob(args: dict) -> str:
        pattern = str(args.get("pattern", "*"))
        path = str(args.get("path", "$HOME"))
        files = await remote_find_files(
            sacct_host, root=path, pattern=pattern, max_depth=6, timeout=60.0,
        )
        if not files:
            return "(no matches)"
        return "\n".join(files[:200])

    async def _grep(args: dict) -> str:
        pattern = str(args.get("pattern", ""))
        path = str(args.get("path", "$HOME"))
        if not pattern:
            return "ERROR: pattern required"
        cmd = (
            f"grep -rn --max-count=5 --include='*' "
            f"-- {shlex.quote(pattern)} {shlex.quote(path)} 2>/dev/null | head -100"
        )
        r = await ssh_run(sacct_host, cmd, timeout=60.0)
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    return [
        AgentTool(
            name="Bash",
            description=(
                "Execute a bash command on the HPC. Use for sbatch / sacct / module / "
                "general shell tasks. Don't use Bash for file edits — use Edit / Write."
            ),
            input_schema={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            handler=_bash,
        ),
        AgentTool(
            name="Read",
            description="Read a file with line numbers. Default reads first 2000 lines.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer", "default": 0},
                    "limit": {"type": "integer", "default": 2000},
                },
                "required": ["file_path"],
            },
            handler=_read,
        ),
        AgentTool(
            name="Edit",
            description="Replace old_string with new_string in a file. old_string must be unique.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
            handler=_edit,
        ),
        AgentTool(
            name="Write",
            description="Write content to a file. Overwrites if exists.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
            handler=_write,
        ),
        AgentTool(
            name="Glob",
            description="Find files matching a glob pattern (e.g. **/*.py).",
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
            handler=_glob,
        ),
        AgentTool(
            name="Grep",
            description="Search file contents (ripgrep-style). Returns first 100 matches.",
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
            handler=_grep,
        ),
    ]


def build_codex_tools(
    sacct_host: str,
    task_id: str,
    sbatch_ledger: list[str],
    trace_writer: TraceWriter,
    ssh_timeout: float = 600.0,
) -> list[AgentTool]:
    """OpenAI Codex CLI style (like Claude Code but with OpenAI's naming)."""
    cc = {t.name: t for t in build_claude_code_tools(
        sacct_host, task_id, sbatch_ledger, trace_writer, ssh_timeout,
    )}

    async def _patch(args: dict) -> str:
        """codex's patch-style edit (equivalent to Edit, different name)."""
        return await cc["Edit"].handler(args)

    async def _ls(args: dict) -> str:
        path = str(args.get("path", "$HOME"))
        cmd = f"ls -la {shlex.quote(path)} 2>&1 | head -200"
        r = await ssh_run(sacct_host, cmd, timeout=30.0)
        return _fmt_ssh(r.returncode, r.stdout, r.stderr)

    async def _search(args: dict) -> str:
        """codex's search is just grep."""
        return await cc["Grep"].handler(args)

    return [
        AgentTool(
            name="bash",
            description="Execute a bash command on the cluster login node.",
            input_schema=cc["Bash"].input_schema,
            handler=cc["Bash"].handler,
        ),
        AgentTool(
            name="read",
            description="Read a file's content (first 2000 lines).",
            input_schema=cc["Read"].input_schema,
            handler=cc["Read"].handler,
        ),
        AgentTool(
            name="write",
            description="Write file content.",
            input_schema=cc["Write"].input_schema,
            handler=cc["Write"].handler,
        ),
        AgentTool(
            name="patch",
            description="Apply a string-replacement patch to a file.",
            input_schema=cc["Edit"].input_schema,
            handler=_patch,
        ),
        AgentTool(
            name="ls",
            description="List directory contents.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=_ls,
        ),
        AgentTool(
            name="search",
            description="Grep for a pattern across files.",
            input_schema=cc["Grep"].input_schema,
            handler=_search,
        ),
    ]


def build_openhands_tools(
    sacct_host: str,
    task_id: str,
    sbatch_ledger: list[str],
    trace_writer: TraceWriter,
    ssh_timeout: float = 600.0,
) -> list[AgentTool]:
    """OpenHands CodeAct style — execute_bash / str_replace / write / read / browse."""
    cc = {t.name: t for t in build_claude_code_tools(
        sacct_host, task_id, sbatch_ledger, trace_writer, ssh_timeout,
    )}

    async def _browse(args: dict) -> str:
        """We have no web sandbox, so browse is a stub: it returns a message rather than really fetching the URL."""
        url = str(args.get("url", ""))
        return f"(browse stub) requested URL: {url}; HPC environment has no web sandbox."

    return [
        AgentTool(
            name="execute_bash",
            description="Run a bash command in the agent's sandbox (forwarded to HPC login node).",
            input_schema=cc["Bash"].input_schema,
            handler=cc["Bash"].handler,
        ),
        AgentTool(
            name="read",
            description="Read a file. Returns content with line numbers.",
            input_schema=cc["Read"].input_schema,
            handler=cc["Read"].handler,
        ),
        AgentTool(
            name="write",
            description="Write content to a file. Overwrites if exists.",
            input_schema=cc["Write"].input_schema,
            handler=cc["Write"].handler,
        ),
        AgentTool(
            name="str_replace",
            description="String-replacement edit (old_string → new_string).",
            input_schema=cc["Edit"].input_schema,
            handler=cc["Edit"].handler,
        ),
        AgentTool(
            name="browse",
            description="Browse a URL (HPC env: stub, returns metadata only).",
            input_schema={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=_browse,
        ),
    ]


def _fmt_ssh(rc: int, stdout: str, stderr: str) -> str:
    """Format the ssh result for the LLM. Each section is capped at <= 4 KB."""
    out_parts = [f"[exit_code={rc}]"]
    if stdout:
        out_parts.append(f"[stdout]\n{stdout[:4000]}")
    if stderr:
        out_parts.append(f"[stderr]\n{stderr[:4000]}")
    return "\n".join(out_parts)
