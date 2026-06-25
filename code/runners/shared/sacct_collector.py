"""sacct_collector — pull all sacct fields from the remote host over ssh and write sacct.json."""
from __future__ import annotations

import logging
from typing import Iterable

from runners.shared.ssh_runner import ssh_run

log = logging.getLogger("runners.sacct_collector")


_SACCT_FIELDS = [
    "JobID", "JobName", "State", "Elapsed", "Submit", "Start", "End",
    "NodeList", "CPUTime", "MaxRSS", "ExitCode", "ReqMem", "ReqCPUS",
    "ReqTRES", "Partition",
    "Timelimit",
]

_STDERR_NOISE_PATTERNS = (
    "perl: warning: Setting locale failed",
    "perl: warning: Please check that your locale settings",
    "perl: warning: Falling back to the standard locale",
    'LANGUAGE = (unset)',
    'LC_ALL = (unset)',
    'LANG = "C.UTF-8"',
    "are supported and installed on your system",
)


def _is_stderr_only_noise(stderr: str) -> bool:
    """Determine whether stderr is purely noise like perl locale warnings (no real error)."""
    if not stderr or not stderr.strip():
        return True
    for ln in stderr.splitlines():
        ln_s = ln.strip()
        if not ln_s:
            continue
        if any(p in ln_s for p in _STDERR_NOISE_PATTERNS):
            continue
        return False
    return True


async def fetch_sacct(
    host: str,
    job_ids: Iterable[str],
    timeout: float = 60.0,
) -> dict:
    """Run sacct over a batch of job_ids and return a dict of records."""
    ids = [str(j).strip() for j in job_ids if str(j).strip()]
    if not ids:
        return {"sbatch_records": [], "raw_stdout": "", "queried_jobs": []}
    fields_str = ",".join(_SACCT_FIELDS)
    joined = ",".join(ids)
    cmd = (
        f'sacct -u "$USER" -j {joined} -P --noheader '
        f'-o {fields_str}'
    )
    r = await ssh_run(host, cmd, timeout=timeout)
    if r.timed_out:
        log.warning("sacct timed out on host=%s", host)
        return {
            "sbatch_records": [], "raw_stdout": "",
            "queried_jobs": ids, "error": "sacct timeout",
        }
    if r.returncode != 0 and not _is_stderr_only_noise(r.stderr):
        log.warning(
            "sacct call failed on host=%s: rc=%d err=%s",
            host, r.returncode, r.stderr[:200],
        )
        return {
            "sbatch_records": [], "raw_stdout": "",
            "queried_jobs": ids, "error": r.stderr[:500],
        }
    if r.returncode != 0:
        log.info(
            "sacct returned rc=%d but stderr is pure noise (perl locale), "
            "continuing parse (host=%s)", r.returncode, host,
        )
    records = _parse_sacct_output(r.stdout)
    return {
        "sbatch_records": records,
        "raw_stdout": r.stdout[:50_000],
        "queried_jobs": ids,
    }


def _parse_sacct_output(stdout: str) -> list[dict]:
    """Parse sacct -P --noheader output and return a list."""
    records: list[dict] = []
    for ln in stdout.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split("|")
        if len(parts) != len(_SACCT_FIELDS):
            log.debug("sacct line field mismatch: expected=%d got=%d ln=%r",
                      len(_SACCT_FIELDS), len(parts), ln[:200])
            continue
        rec = dict(zip(_SACCT_FIELDS, parts))
        jid = rec.get("JobID", "")
        if "." in jid:
            continue
        records.append(rec)
    return records


def summarize_sacct(records: list[dict]) -> dict:
    """Summary aligned with the hpc_resources fields."""
    if not records:
        return {
            "sbatch_count": 0,
            "total_core_hours": 0.0,
            "total_walltime_h": 0.0,
            "partitions_used": {},
            "peak_mem_gb": 0.0,
            "failed_job_count": 0,
        }

    from scoring.base import (
        _parse_req_cpus, _parse_req_mem_to_gb, _parse_slurm_duration_to_seconds,
    )

    total_core_h = 0.0
    total_walltime_s = 0
    partitions: dict[str, int] = {}
    peak_mem = 0.0
    failed_count = 0

    for r in records:
        elapsed_s = _parse_slurm_duration_to_seconds(r.get("Elapsed", ""))
        cpus = _parse_req_cpus(r)
        total_core_h += (elapsed_s / 3600.0) * cpus
        total_walltime_s += elapsed_s
        p = r.get("Partition", "")
        if p:
            partitions[p] = partitions.get(p, 0) + 1
        mem = _parse_req_mem_to_gb(r.get("MaxRSS", ""))
        if mem > peak_mem:
            peak_mem = mem
        state = (r.get("State") or "").upper().strip()
        if any(k in state for k in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "CANCELLED")):
            failed_count += 1

    return {
        "sbatch_count": len(records),
        "total_core_hours": round(total_core_h, 3),
        "total_walltime_h": round(total_walltime_s / 3600.0, 3),
        "partitions_used": partitions,
        "peak_mem_gb": round(peak_mem, 2),
        "failed_job_count": failed_count,
    }
