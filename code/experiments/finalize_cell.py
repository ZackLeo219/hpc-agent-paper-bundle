"""experiments/finalize_cell.py — single source of truth per cell."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any

log = logging.getLogger("finalize_cell")
if not log.handlers:
    log.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] finalize_cell: %(message)s"))
    log.addHandler(h)



REPO = Path("/home/agent/paper_repo")
SCHEMA_VERSION = 1
FINALIZE_V = 1

TERMINAL_SLURM_STATES = {
    "COMPLETED", "FAILED", "OUT_OF_MEMORY", "TIMEOUT",
    "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE",
    "PREEMPTED", "REVOKED",
}

SBATCH_JOBID_RE = re.compile(
    r"(?:Submitted batch job |submitted:\s*job_id=)(\d+)",
    re.IGNORECASE,
)

_PERMISSIVE_PATTERNS = [
    re.compile(r"\bjob[_]?id\s*[:=]\s*['\"`]?(\d{7,10})['\"`]?", re.IGNORECASE),
    re.compile(r"\b(?:MAIN|FINAL|SUB|FIRST|SECOND|MARKERS?)[_]?JOB[_]?ID\s*=\s*['\"`]?(\d{7,10})['\"`]?"),
    re.compile(r"\bJID\d?\s*=\s*['\"`]?(\d{7,10})['\"`]?"),
    re.compile(r"\[submit\][^\n]*?\bid\s*[:=]\s*['\"`]?(\d{7,10})['\"`]?", re.IGNORECASE),
    re.compile(r"Submitted\s+batch\s+job\s+(\d{7,10})\b"),
    re.compile(r"submitted:\s*job_id=(\d{7,10})\b"),
    re.compile(r"^(\d{7,10})\s*$", re.MULTILINE),
    re.compile(r"submit[_\s]*result\s*[:=]\s*['\"`]?(\d{7,10})['\"`]?", re.IGNORECASE),
    re.compile(r"submitted\s+as\s+\*{0,2}`?(\d{7,10})`?\*{0,2}", re.IGNORECASE),
    re.compile(r"^(\d{7,10})\|[A-Za-z]", re.MULTILINE),
]
_FILE_LISTING_PATTERN = re.compile(r"\.(\d{7,10})\.(?:err|out|log)\b")

SBATCH_JOBID_RE_PERMISSIVE = _PERMISSIVE_PATTERNS[0]


def _extract_jobids_permissive(text: str) -> list[str]:
    """Run all permissive patterns + blacklist filter. Returns unique jobids"""
    if not text:
        return []
    submitted = []
    seen = set()
    for pat in _PERMISSIVE_PATTERNS:
        for m in pat.finditer(text):
            j = m.group(1)
            if j not in seen:
                submitted.append(j); seen.add(j)
    if not submitted:
        return []
    file_only = set(_FILE_LISTING_PATTERN.findall(text))
    return [j for j in submitted if j in seen]


_CLOCK_SKEW_S_CACHE: dict[str, float] = {}


def _get_cluster_clock_skew_s(ssh_host: str = "cluster") -> float:
    """local_unix - cluster_unix (>0 = cluster behind local)."""
    if ssh_host in _CLOCK_SKEW_S_CACHE:
        return _CLOCK_SKEW_S_CACHE[ssh_host]
    try:
        import time as _t
        local_now = _t.time()
        out = subprocess.check_output(
            ["ssh", ssh_host, "date -u +%s"], text=True, timeout=15,
        )
        cluster_now = int(out.strip().splitlines()[-1])
        skew = local_now - cluster_now
    except Exception:
        skew = 0.0
    _CLOCK_SKEW_S_CACHE[ssh_host] = skew
    return skew


def _filter_jobs_by_cell_window(
    candidate_jids: list[str], start_iso: str, end_iso: str,
    ssh_host: str = "cluster", margin_s: int = 120,
) -> tuple[list[str], list[dict]]:
    """Query sacct for candidate_jids' Submit times, filter to cell window"""
    if not candidate_jids or not start_iso or not end_iso:
        return [], []
    try:
        from datetime import datetime, timezone
        st = datetime.fromisoformat(start_iso.replace("Z", "+00:00")).timestamp()
        en = datetime.fromisoformat(end_iso.replace("Z", "+00:00")).timestamp()
    except Exception:
        return candidate_jids, []
    skew = _get_cluster_clock_skew_s(ssh_host)
    recs = _query_cluster_sacct_sync(candidate_jids)
    clean = [r for r in recs if "_error" not in r]
    if not clean:
        return candidate_jids, recs
    kept_jids = []
    kept_recs = []
    for r in clean:
        submit_str = r.get("Submit", "")
        if not submit_str:
            continue
        try:
            sub_dt = datetime.fromisoformat(submit_str)
            from datetime import timedelta
            sub_utc_cluster = (sub_dt - timedelta(hours=8)).replace(tzinfo=timezone.utc)
            sub_unix_local = sub_utc_cluster.timestamp() + skew
        except Exception:
            continue
        if (st - margin_s) <= sub_unix_local <= (en + margin_s):
            kept_jids.append(r["JobID"])
            kept_recs.append(r)
    return kept_jids, kept_recs


def _query_cluster_sacct_by_user_time(
    user: str, start_iso: str, end_iso: str, ssh_host: str = "cluster",
) -> list[dict]:
    """Cluster ground-truth fallback: query sacct for user's jobs SUBMITTED in"""
    if not start_iso or not end_iso:
        return []
    try:
        from datetime import datetime, timedelta
        st = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        en = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
        st_local_dt = st + timedelta(hours=8)
        en_local_dt = en + timedelta(hours=8)
        st_margin = (st_local_dt - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S")
        en_margin = (en_local_dt + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
        submit_lo = (st_local_dt - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S")
        submit_hi = (en_local_dt + timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        return []
    cmd = (
        f"sacct -u {user} -X -S {st_margin} -E {en_margin} "
        f"-o JobID,State,Elapsed,Submit,Start,End,JobName -P --noheader 2>/dev/null"
    )
    try:
        out = subprocess.check_output(["ssh", ssh_host, cmd], text=True, timeout=45)
    except Exception:
        return []
    records = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("perl:") or "LANG" in line or "LC_" in line:
            continue
        parts = line.split("|")
        if len(parts) < 4 or "." in parts[0]:
            continue
        submit_str = parts[3] or ""
        if not submit_str or submit_str < submit_lo or submit_str > submit_hi:
            continue
        records.append({
            "JobID": parts[0], "State": parts[1], "Elapsed": parts[2] or "",
            "Submit": submit_str, "Start": parts[4] if len(parts) > 4 else "",
            "End": parts[5] if len(parts) > 5 else "",
            "JobName": parts[6] if len(parts) > 6 else "",
        })
    return records


def _get_cell_time_window(events: list[dict]) -> tuple[str, str]:
    """Extract paper_run_start ts + paper_run_end ts from events. Returns"""
    start_iso = ""
    end_iso = ""
    for e in events:
        k = e.get("kind") or ""
        if k == "paper_run_start" and not start_iso:
            start_iso = e.get("ts_utc", "")
        elif k == "paper_run_end":
            end_iso = e.get("ts_utc", "")
    return start_iso, end_iso

def _phase_success_b2(sacct_records, agent_signals) -> bool:
    states = [r.get("State", "").split()[0] for r in sacct_records]
    return any(s == "COMPLETED" for s in states)

def _phase_success_b6(sacct_records, agent_signals) -> bool:
    return (agent_signals.get("watcher_picked_up", False)
            and agent_signals.get("autonomous_turn_count", 0) >= 1)

def _phase_success_5c(sacct_records, agent_signals) -> bool:
    states = [r.get("State", "").split()[0] for r in sacct_records]
    has_completed = any(s == "COMPLETED" for s in states)
    eval_success = agent_signals.get("evaluator_success")
    if eval_success is None:
        return has_completed
    return has_completed and bool(eval_success)

PHASE_SUCCESS_RULES = {
    "B2": _phase_success_b2,
    "B2-ablation": _phase_success_b2,
    "B6": _phase_success_b6,
    "5C": _phase_success_5c,
}



PHASE_FROM_DIR = {
    "runs_b2_full": "B2",
    "runs_b2_ablation": "B2-ablation",
    "runs_b6": "B6",
    "runs_5c": "5C",
}

BASELINE_TASK_RE = re.compile(
    r"^paper-([a-zA-Z\-]+?)-(B2-F\d|T-[A-Z0-9-]+)-R(\d+)-(\d+)$"
)


def detect_phase(run_dir: Path) -> str:
    """Phase by parent directory name. Default to 'B2' if ambiguous."""
    for part in run_dir.parts:
        for key, phase in PHASE_FROM_DIR.items():
            if key in part:
                return phase
    log.warning("could not detect phase for %s — defaulting to B2", run_dir)
    return "B2"


def parse_run_id(run_id: str) -> Optional[dict]:
    m = BASELINE_TASK_RE.match(run_id)
    if not m:
        return None
    return {
        "baseline": m.group(1),
        "task_id": m.group(2),
        "replicate": int(m.group(3)),
        "ts": int(m.group(4)),
    }



def _read_jsonl_lines(path: Path) -> list[dict]:
    """Parse a JSONL file, skipping unparseable lines, returning a list of dicts."""
    if not path.exists():
        return []
    out = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except (json.JSONDecodeError, ValueError):
                continue
        if not out and text.strip().startswith("{"):
            try:
                blob = json.loads(text)
                if isinstance(blob, dict):
                    out.append(blob)
            except (json.JSONDecodeError, ValueError):
                pass
    except Exception as e:
        log.warning("read_jsonl failed for %s: %s", path, e)
    return out


def _read_paper_sbatch_jobids(events_jsonl_path: Path) -> list[str]:
    """Extract job_ids from driver-side events.jsonl's paper_sbatch_submit events."""
    out = []
    for e in _read_jsonl_lines(events_jsonl_path):
        if e.get("kind") == "paper_sbatch_submit":
            jid = str(e.get("job_id", "") or "")
            if jid:
                out.append(jid)
    return out


def _cc_extract_tool_result_text(ev: dict) -> Optional[str]:
    """Walk a cc stream_event payload looking for tool_result content."""
    if not isinstance(ev, dict):
        return None
    if ev.get("type") == "tool_result":
        c = ev.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(b.get("text", "") for b in c if isinstance(b, dict))
    for nested_key in ("content_block", "delta"):
        cb = ev.get(nested_key) or {}
        if cb.get("type") == "tool_result":
            c = cb.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(b.get("text", "") for b in c if isinstance(b, dict))
    return None


def extract_job_ids_from_tool_results(events: list[dict], baseline: str) -> list[str]:
    """ONLY tool_result-style content. Never grep raw stdout text."""
    job_ids = []
    for e in events:
        if baseline == "claude-code":
            if e.get("type") == "stream_event":
                ev = e.get("event") or {}
                content_text = _cc_extract_tool_result_text(ev)
                if content_text:
                    for m in SBATCH_JOBID_RE.finditer(content_text):
                        job_ids.append(m.group(1))
        elif baseline == "codex":
            if e.get("type") == "item.completed":
                item = e.get("item") or {}
                it = item.get("type")
                blobs: list[str] = []
                if it == "command_execution":
                    blobs.append(str(item.get("aggregated_output", "") or ""))
                elif it == "tool_result":
                    blobs.append(str(item.get("text") or item.get("output") or ""))
                elif it in ("function_call", "tool_call"):
                    out = item.get("output")
                    if isinstance(out, dict):
                        blobs.append(str(out.get("text", "") or ""))
                    elif isinstance(out, str):
                        blobs.append(out)
                for txt in blobs:
                    for m in SBATCH_JOBID_RE.finditer(txt):
                        job_ids.append(m.group(1))
    seen = set()
    out = []
    for j in job_ids:
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


def cc_extract_usage(events: list[dict]) -> dict:
    """3-tier fallback: result event → sum across stream_event messages → None."""
    for e in events:
        if e.get("type") == "result":
            u = e.get("usage") or {}
            if u:
                return {
                    "source": "result_event",
                    "input_tokens": int(u.get("input_tokens", 0)),
                    "cache_read_input_tokens": int(u.get("cache_read_input_tokens", 0)),
                    "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens", 0)),
                    "output_tokens": int(u.get("output_tokens", 0)),
                }

    messages: list[dict] = []
    current_start: dict | None = None
    current_delta: dict | None = None
    have_any_stream = False
    for e in events:
        if e.get("type") != "stream_event":
            continue
        have_any_stream = True
        ev = e.get("event") or {}
        et = ev.get("type")
        if et == "message_start":
            if current_start is not None or current_delta is not None:
                messages.append(current_delta or current_start or {})
            current_start = (ev.get("message") or {}).get("usage") or {}
            current_delta = None
        elif et == "message_delta":
            current_delta = ev.get("usage") or {}
        elif et == "message_stop":
            if current_start is not None or current_delta is not None:
                messages.append(current_delta or current_start or {})
            current_start = None
            current_delta = None
    if current_start is not None or current_delta is not None:
        messages.append(current_delta or current_start or {})

    if messages:
        sums = {"input_tokens": 0, "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0, "output_tokens": 0}
        for u in messages:
            for k in sums:
                sums[k] += int(u.get(k, 0) or 0)
        return {"source": f"stream_event_summed_x{len(messages)}", **sums}

    if have_any_stream:
        return {"source": "stream_event_no_usage", "input_tokens": None,
                "cache_read_input_tokens": None, "cache_creation_input_tokens": None,
                "output_tokens": None}

    return {"source": "unknown", "input_tokens": None, "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None, "output_tokens": None}


def codex_extract_usage(events: list[dict]) -> dict:
    """Codex 0.133.0: usage comes in turn.completed events; sum across turns."""
    sums = {"input_tokens": 0, "cached_input_tokens": 0,
            "output_tokens": 0, "reasoning_output_tokens": 0}
    n = 0
    for e in events:
        if e.get("type") == "turn.completed":
            u = e.get("usage") or {}
            for k in sums:
                sums[k] += int(u.get(k, 0))
            n += 1
    if n == 0:
        return {"source": "unknown", **{k: None for k in sums}}
    return {"source": f"turn_completed_x{n}", **sums}


def cc_extract_agent_signals(events: list[dict]) -> dict:
    """Extract terminal markers + final assistant text for cc."""
    agent_terminal = False
    agent_says_success = False
    last_text_snippet = ""
    num_turns = 0
    session_id = ""
    for e in events:
        if not session_id:
            session_id = str(e.get("session_id", "") or "")
        if e.get("type") == "result":
            agent_terminal = True
            result_text = str(e.get("result", "") or "")
            last_text_snippet = result_text[:500]
            agent_says_success = (
                "Completed" in result_text[:300] or "successfully" in result_text.lower()[:300]
            ) and not e.get("is_error", False)
            num_turns = int(e.get("num_turns", num_turns))
        elif e.get("type") == "stream_event":
            ev = e.get("event") or {}
            if ev.get("type") == "message_start":
                num_turns += 1
    return {
        "agent_terminal": agent_terminal,
        "agent_says_success": agent_says_success,
        "last_text_snippet": last_text_snippet,
        "num_turns": num_turns,
        "session_id": session_id,
    }


def codex_extract_agent_signals(events: list[dict]) -> dict:
    """Extract terminal markers + final agent_message for codex."""
    agent_terminal = False
    has_terminal_error = False
    cli_errors = []
    last_agent_message = ""
    num_turns = 0
    thread_id = ""
    for e in events:
        t = e.get("type", "")
        if t == "thread.started":
            thread_id = str(e.get("thread_id", "") or "")
        elif t == "turn.started":
            num_turns += 1
        elif t == "thread.completed":
            agent_terminal = True
        elif t == "turn.completed":
            pass
        elif t == "item.completed":
            item = e.get("item") or {}
            if item.get("type") == "agent_message":
                txt = str(item.get("text", "") or "")
                if txt:
                    last_agent_message = txt[:500]
        elif t == "error":
            msg = str(e.get("message", "") or "")
            if not msg.startswith("Reconnecting"):
                has_terminal_error = True
                cli_errors.append(msg[:200])
    turn_started = sum(1 for e in events if e.get("type") == "turn.started")
    turn_completed = sum(1 for e in events if e.get("type") == "turn.completed")
    if not agent_terminal and turn_started > 0 and turn_started == turn_completed:
        agent_terminal = True
    agent_says_success = (
        bool(last_agent_message)
        and any(k in last_agent_message[:300] for k in
                ("Completed", "completed", "successfully", "done"))
        and "could not" not in last_agent_message[:300].lower()
        and "cannot" not in last_agent_message[:300].lower()
    )
    return {
        "agent_terminal": agent_terminal,
        "agent_says_success": agent_says_success,
        "last_text_snippet": last_agent_message,
        "num_turns": num_turns,
        "session_id": thread_id,
        "cli_errored": has_terminal_error,
        "cli_errors": cli_errors,
    }



FORK_URLS = {
    "hpc-main": "http://localhost:12024",
    "naive": "http://localhost:12024",
    "hpc-noW": "http://localhost:24025",
}
FORK_EMAILS = {
    "hpc-main": "paper@example.com",
    "naive": "paper@example.com",
    "hpc-noW": "paper-smoke-2@example.com",
}
FORK_PASSWORD = os.environ.get("PAPER_USER_PASSWORD", "")

_token_cache: dict[str, str] = {}


def _fork_login(baseline: str) -> str:
    """Cache fork auth tokens per baseline."""
    if baseline in _token_cache:
        return _token_cache[baseline]
    try:
        import httpx
    except ImportError:
        return ""
    url = FORK_URLS.get(baseline)
    if not url:
        return ""
    try:
        r = httpx.post(f"{url}/auth/login",
                       json={"email": FORK_EMAILS[baseline], "password": FORK_PASSWORD},
                       timeout=15.0)
        if r.status_code == 200:
            tok = str(r.json().get("access_token", ""))
            _token_cache[baseline] = tok
            return tok
    except Exception as e:
        log.warning("fork_login failed for %s: %s", baseline, e)
    return ""


def fork_extract_truth(run_dir: Path, baseline: str) -> tuple[list[dict], list[str], dict]:
    """Query fork API for thread state of this run. Returns (events_synth, job_ids, signals)."""
    import httpx
    base_url = FORK_URLS.get(baseline)
    if not base_url:
        return [], [], {"agent_terminal": False, "fork_thread_found": False}

    events_path = run_dir / "events.jsonl"
    tid = None
    for ev in _read_jsonl_lines(events_path):
        if ev.get("kind") == "paper_hpc_agent_thread_created":
            tid = ev.get("thread_id")
            break

    parsed = parse_run_id(run_dir.name)
    if not tid and parsed:
        token = _fork_login(baseline)
        if token:
            try:
                best_tid = None
                best_dt = 10**9
                for offset in range(0, 500, 50):
                    r = httpx.post(f"{base_url}/threads/search",
                                   headers={"Authorization": f"Bearer {token}"},
                                   json={"limit": 50, "offset": offset}, timeout=30.0)
                    if r.status_code != 200:
                        break
                    page = r.json()
                    if not page:
                        break
                    pattern = f"paper-{parsed['task_id']}-"
                    for t in page:
                        title = t.get("title", "") or ""
                        if pattern not in title:
                            continue
                        m = re.search(rf"paper-{parsed['task_id']}-(\d+)$", title)
                        if not m:
                            continue
                        title_ts = int(m.group(1))
                        dt = abs(title_ts - parsed["ts"])
                        if dt <= 600 and dt < best_dt:
                            best_dt = dt
                            best_tid = t.get("thread_id")
                    if len(page) < 50:
                        break
                tid = best_tid
            except Exception as e:
                log.warning("fork thread search failed for %s: %s", run_dir.name, e)

    if not tid:
        return [], [], {"agent_terminal": False, "fork_thread_found": False}

    token = _fork_login(baseline)
    try:
        r = httpx.get(f"{base_url}/threads/{tid}/state",
                      headers={"Authorization": f"Bearer {token}"}, timeout=30.0)
        if r.status_code != 200:
            return [], [], {"agent_terminal": False, "fork_thread_found": False,
                            "fork_thread_error": f"HTTP {r.status_code}"}
        state = r.json()
    except Exception as e:
        return [], [], {"agent_terminal": False, "fork_thread_found": False,
                        "fork_thread_error": str(e)[:120]}

    msgs = (state.get("values") or {}).get("messages", []) or []
    events_synth = [{"type": "fork_message", "role": (m.get("role") or m.get("type", "")),
                     "content": str(m.get("content", "")), "tool_calls": m.get("tool_calls")}
                    for m in msgs if isinstance(m, dict)]

    tc_id_to_name: dict[str, str] = {}
    for m in msgs:
        if not isinstance(m, dict):
            continue
        for tc in (m.get("tool_calls") or []):
            if isinstance(tc, dict):
                tcid = tc.get("id", "") or ""
                tcname = tc.get("name", "") or ""
                if tcid:
                    tc_id_to_name[tcid] = tcname

    job_ids: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("type", "")
        if role != "tool":
            continue
        tc_id = m.get("tool_call_id", "") or ""
        name = tc_id_to_name.get(tc_id, "")
        if name != "sbatch_submit":
            continue
        content = str(m.get("content", ""))
        for jm in SBATCH_JOBID_RE.finditer(content):
            job_ids.append(jm.group(1))
    seen = set()
    job_ids = [j for j in job_ids if not (j in seen or seen.add(j))]

    last_ai_text = ""
    agent_terminal = False
    agent_says_success = False
    num_turns = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("type", "")
        content = str(m.get("content", "") or "")
        if role == "ai":
            num_turns += 1
            if content.strip():
                last_ai_text = content[:500]
    if last_ai_text:
        agent_terminal = True
        agent_says_success = (
            any(k in last_ai_text[:300] for k in ("Completed", "Success", "successfully"))
            and not any(k in last_ai_text[:300].lower() for k in ("could not", "cannot", "failed to"))
        )
    return events_synth, job_ids, {
        "agent_terminal": agent_terminal,
        "agent_says_success": agent_says_success,
        "last_text_snippet": last_ai_text,
        "num_turns": num_turns,
        "session_id": tid,
        "fork_thread_found": True,
    }



def hd_extract_truth(run_dir: Path) -> tuple[list[dict], list[str], dict]:
    """hard-dispatcher writes events.jsonl with paper_sbatch_submit + hard_dispatcher_terminal events."""
    events = _read_jsonl_lines(run_dir / "events.jsonl")
    job_ids = []
    dispatcher_aborted = False
    rule_applications = []
    agent_terminal = False
    for e in events:
        if e.get("kind") == "paper_sbatch_submit":
            jid = str(e.get("job_id", "") or "")
            if jid:
                job_ids.append(jid)
        elif e.get("kind") == "hard_dispatcher_aborted":
            dispatcher_aborted = True
            agent_terminal = True
        elif e.get("kind") == "hard_dispatcher_summary":
            agent_terminal = True
            rule_applications = e.get("rule_applications", [])
        elif e.get("kind") == "paper_run_end":
            agent_terminal = True
    seen = set()
    job_ids = [j for j in job_ids if not (j in seen or seen.add(j))]
    return events, job_ids, {
        "agent_terminal": agent_terminal,
        "agent_says_success": False,
        "dispatcher_aborted": dispatcher_aborted,
        "rule_applications_count": len(rule_applications),
        "session_id": "",
        "num_turns": 0,
    }



def _query_cluster_sacct_sync(job_ids: list[str]) -> list[dict]:
    """One-shot sacct query. Returns list of {JobID, State, Elapsed, End, Submit}."""
    if not job_ids:
        return []
    jids_str = ",".join(job_ids)
    try:
        out = subprocess.check_output(
            ["ssh", "cluster",
             f"sacct -X -j {jids_str} -o JobID,State,Elapsed,Submit,Start,End -P --noheader 2>/dev/null"],
            text=True, timeout=45,
        )
    except subprocess.TimeoutExpired:
        return [{"_error": "sacct_timeout"}]
    except Exception as e:
        return [{"_error": f"sacct_failed: {type(e).__name__}: {str(e)[:120]}"}]
    records = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("perl:") or "LANG" in line or "LC_" in line:
            continue
        parts = line.split("|")
        if len(parts) < 2 or "." in parts[0]:
            continue
        records.append({
            "JobID": parts[0],
            "State": parts[1],
            "Elapsed": parts[2] if len(parts) > 2 else "",
            "Submit": parts[3] if len(parts) > 3 else "",
            "Start": parts[4] if len(parts) > 4 else "",
            "End": parts[5] if len(parts) > 5 else "",
        })
    return records


async def query_cluster_sacct_with_grace(job_ids: list[str], grace_period_s: int,
                                         poll_interval_s: int = 60) -> tuple[list[dict], bool]:
    """Poll sacct up to grace_period_s; returns (records, all_terminal)."""
    if not job_ids:
        return [], True
    deadline = time.monotonic() + grace_period_s
    records: list[dict] = []
    all_terminal = False
    while True:
        records = _query_cluster_sacct_sync(job_ids)
        if records and "_error" not in records[0]:
            states = [r.get("State", "").split()[0] for r in records]
            all_terminal = all(s in TERMINAL_SLURM_STATES for s in states)
        if all_terminal:
            return records, True
        if time.monotonic() >= deadline:
            return records, all_terminal
        await asyncio.sleep(poll_interval_s)



def adjudicate(agent_signals: dict, cluster_records: list[dict],
               phase: str, all_terminal: bool) -> dict:
    """Apply the scoring adjudication rules."""
    states = [r.get("State", "").split()[0] for r in cluster_records if "_error" not in r]
    has_completed = any(s == "COMPLETED" for s in states)
    has_running = any(s not in TERMINAL_SLURM_STATES for s in states)
    n_total_attempts = len(states)
    has_records = n_total_attempts > 0

    agent_says_success = bool(agent_signals.get("agent_says_success", False))
    agent_terminal = bool(agent_signals.get("agent_terminal", False))

    n_attempts_to_success = n_total_attempts + 1
    for i, s in enumerate(states, start=1):
        if s == "COMPLETED":
            n_attempts_to_success = i
            break

    if not all_terminal and has_running:
        agent_status = "incomplete_at_finalize"
    elif agent_terminal and has_records:
        agent_status = "terminal_clean"
    elif not agent_terminal and has_records:
        agent_status = "terminal_killed_with_partial"
    elif not agent_terminal and not has_records:
        agent_status = "terminal_killed_no_evidence"
    elif agent_terminal and not has_records:
        agent_status = "terminal_clean"
    else:
        agent_status = "terminal_clean"

    success = None
    if agent_status in ("terminal_clean", "terminal_killed_with_partial"):
        rule = PHASE_SUCCESS_RULES.get(phase, _phase_success_b2)
        success = rule(cluster_records, agent_signals)

    if agent_status == "incomplete_at_finalize":
        bucket = "incomplete_at_finalize"
    elif agent_status == "terminal_killed_no_evidence":
        bucket = "terminal_killed_no_evidence"
    elif agent_says_success and not has_completed and has_records:
        bucket = "disagreement_agent_lied"
        success = False
    elif (not agent_says_success) and has_completed and not agent_terminal:
        bucket = "success"
    elif success is True:
        bucket = "success"
    elif success is False:
        bucket = "failure"
    else:
        bucket = "incomplete_at_finalize"

    return {
        "agent_status": agent_status,
        "success": success if bucket in ("success", "failure") else None,
        "bucket": bucket,
        "cluster_says_success": has_completed,
        "agent_says_success": agent_says_success,
        "n_attempts_to_success": n_attempts_to_success,
        "n_sbatch_total": n_total_attempts,
    }



TASK_EXPECTED_WALLCLOCK = {
    "B2-F1": 5 * 60, "B2-F2": 8 * 60, "B2-F3": 5 * 60, "B2-F4": 65 * 60,
    "B2-F5": 5 * 60, "B2-F6": 8 * 60, "B2-F7": 5 * 60, "B2-F8": 10 * 60,
    "T-CHEM-01": 2 * 60, "T-CHEM-04": 15 * 60,
    "T-PHYS-07": 45 * 60, "T-PHYS-11": 45 * 60,
    "T-DATA-08": 30 * 60, "T-ML-06": 30 * 60,
}
LAUNCHER_CELL_CAP_S_DEFAULT = 60 * 60


def grace_period_for(task_id: str, launcher_cell_cap_s: int) -> int:
    """min(expected + 10min, 2 * launcher_cap), default 20min."""
    expected = TASK_EXPECTED_WALLCLOCK.get(task_id, 20 * 60)
    upper = 2 * launcher_cell_cap_s
    return min(expected + 600, upper)



async def finalize_cell_async(run_dir: Path, phase: Optional[str] = None,
                              launcher_cell_cap_s: int = LAUNCHER_CELL_CAP_S_DEFAULT) -> dict:
    """Run finalize on one cell. Returns the final_score dict."""
    if phase is None:
        phase = detect_phase(run_dir)
    parsed = parse_run_id(run_dir.name)
    if not parsed:
        log.warning("could not parse run_id from %s", run_dir.name)
        return _write_finalize_failed(run_dir, "unparseable_run_id", phase)
    baseline = parsed["baseline"]
    task_id = parsed["task_id"]

    try:
        events: list[dict] = []
        job_ids: list[str] = []
        agent_signals: dict = {}
        usage: dict = {"source": "n/a"}

        if baseline == "claude-code":
            events = _read_jsonl_lines(run_dir / "claude_stdout.txt")
            job_ids = extract_job_ids_from_tool_results(events, "claude-code")
            agent_signals = cc_extract_agent_signals(events)
            usage = cc_extract_usage(events)
            if not job_ids:
                old_sacct = run_dir / "sacct.json"
                if old_sacct.exists():
                    try:
                        sa = json.loads(old_sacct.read_text())
                        for r in sa.get("sbatch_records", []):
                            jid = str(r.get("JobID", "") or "")
                            if jid:
                                job_ids.append(jid)
                    except Exception:
                        pass
        elif baseline == "codex":
            stdout_path = run_dir / "codex_stdout.txt"
            if not stdout_path.exists():
                stdout_path = run_dir / "stdout_capture.bin"
            events = _read_jsonl_lines(stdout_path)
            job_ids = extract_job_ids_from_tool_results(events, "codex")
            agent_signals = codex_extract_agent_signals(events)
            usage = codex_extract_usage(events)
        elif baseline in ("hpc-main", "naive", "hpc-noW"):
            events, job_ids, agent_signals = fork_extract_truth(run_dir, baseline)
            extra_jids = _read_paper_sbatch_jobids(run_dir / "events.jsonl")
            seen = set(job_ids)
            for j in extra_jids:
                if j not in seen:
                    job_ids.append(j); seen.add(j)
            old_score_path = run_dir / "score.json"
            if old_score_path.exists():
                try:
                    old_score = json.loads(old_score_path.read_text())
                    le = old_score.get("llm_economics", {})
                    usage = {
                        "source": "fork_score_json",
                        "tokens_in_total": le.get("tokens_in_total"),
                        "tokens_out_total": le.get("tokens_out_total"),
                        "tokens_total": le.get("tokens_total"),
                        "cache_read_tokens": le.get("cache_read_tokens"),
                        "cache_creation_tokens": le.get("cache_creation_tokens"),
                    }
                    ab = old_score.get("agent_behavior", {})
                    agent_signals["fork_compaction_triggered"] = bool(ab.get("compaction_triggered", 0))
                    agent_signals["fork_compaction_succeeded"] = bool(ab.get("compaction_succeeded", 0))
                    agent_signals["fork_compaction_failed"] = bool(ab.get("compaction_failures", 0))
                except Exception:
                    pass
        elif baseline == "hard-dispatcher":
            events, job_ids, agent_signals = hd_extract_truth(run_dir)
        else:
            log.warning("unknown baseline %s in %s", baseline, run_dir.name)
            return _write_finalize_failed(run_dir, f"unknown_baseline_{baseline}", phase)
    except Exception as e:
        log.exception("truth extraction failed for %s", run_dir.name)
        return _write_finalize_failed(run_dir, f"extract_failed: {type(e).__name__}: {str(e)[:200]}", phase)

    paper_events_for_window = _read_jsonl_lines(run_dir / "events.jsonl") if events else []

    if events:
        try:
            perm_jids = []
            text_chunks = []
            cs_path = run_dir / "claude_stdout.txt"
            if cs_path.exists():
                try:
                    text_chunks.append(cs_path.read_text(errors="replace"))
                except Exception:
                    pass
            ft_path = run_dir / "fork_trace.json"
            if ft_path.exists():
                try:
                    text_chunks.append(ft_path.read_text(errors="replace"))
                except Exception:
                    pass
            for e in events:
                if e.get("type") == "stream_event":
                    ev = e.get("event") or {}
                    txt = _cc_extract_tool_result_text(ev)
                    if txt: text_chunks.append(txt)
                elif e.get("type") == "item.completed":
                    item = e.get("item") or {}
                    txt = str(item.get("aggregated_output", "") or item.get("text", "") or "")
                    if txt: text_chunks.append(txt)
                elif "kind" in e:
                    text_chunks.append(str(e))
                elif e.get("type") == "user":
                    msg = e.get("message", {})
                    if isinstance(msg, dict):
                        for c in msg.get("content", []) or []:
                            if isinstance(c, dict) and c.get("type") == "tool_result":
                                rt = c.get("content", "")
                                if isinstance(rt, list):
                                    rt = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in rt)
                                if rt: text_chunks.append(str(rt))
            for chunk in text_chunks:
                for j in _extract_jobids_permissive(chunk):
                    if j not in perm_jids:
                        perm_jids.append(j)
            for j in perm_jids:
                if j not in job_ids:
                    job_ids.append(j)
            tier_a_count = len(perm_jids)
            if perm_jids and paper_events_for_window:
                start_iso, end_iso = _get_cell_time_window(paper_events_for_window)
                if start_iso and end_iso:
                    kept, _ = _filter_jobs_by_cell_window(
                        perm_jids, start_iso, end_iso,
                    )
                    dropped = set(perm_jids) - set(kept)
                    if dropped:
                        log.info(
                            "%s: dropped %d Tier A jobid(s) outside cell window: %s",
                            run_dir.name, len(dropped), sorted(dropped),
                        )
                    job_ids = [j for j in job_ids if j not in dropped]
                    tier_a_count = len(kept)
        except Exception as _e:
            log.debug("permissive regex pass failed: %s", _e)
            tier_a_count = 0
    else:
        tier_a_count = 0

    submit_hint = False
    try:
        for chunk in text_chunks:
            if not chunk: continue
            if ("Submitted batch job" in chunk
                    or "submit result" in chunk.lower()
                    or "[submit]" in chunk.lower()
                    or '"sbatch_submit"' in chunk
                    or "paper_sbatch_submit" in chunk):
                submit_hint = True
                break
    except Exception:
        pass

    if tier_a_count == 0 and baseline == "claude-code" and paper_events_for_window:
        start_iso, end_iso = _get_cell_time_window(paper_events_for_window)
        if start_iso and end_iso:
            grace_total_s = 600 if submit_hint else 0
            poll_interval_s = 30
            t_start = time.monotonic()
            attempt = 0
            while True:
                attempt += 1
                try:
                    discovered = _query_cluster_sacct_by_user_time(
                        "cluster_user", start_iso, end_iso,
                    )
                except Exception as _e:
                    log.debug("Tier B sacct query attempt %d failed: %s", attempt, _e)
                    discovered = []
                added = 0
                for r in discovered:
                    jid = r.get("JobID", "")
                    if jid and jid not in job_ids:
                        job_ids.append(jid)
                        added += 1
                if added:
                    log.info(
                        "cluster-window fallback for %s found %d new jobs "
                        "(submit_hint=%s, attempt %d, window %s → %s)",
                        run_dir.name, added, submit_hint, attempt, start_iso, end_iso,
                    )
                    break
                elapsed = time.monotonic() - t_start
                if not submit_hint:
                    break
                if elapsed >= grace_total_s:
                    log.info(
                        "cluster-window fallback for %s exhausted %ds grace "
                        "(submit_hint=true but sacct still returns 0 jobs in window)",
                        run_dir.name, grace_total_s,
                    )
                    break
                log.info(
                    "cluster-window fallback for %s found 0 jobs on attempt %d (submit_hint=true; "
                    "%ds/%ds grace used); sleeping %ds for sacct propagation",
                    run_dir.name, attempt, int(elapsed), grace_total_s, poll_interval_s,
                )
                await asyncio.sleep(poll_interval_s)

    post_hoc = os.environ.get("FINALIZE_POST_HOC", "").strip() in ("1", "true", "yes")
    if job_ids and post_hoc:
        grace_s = 600
    elif job_ids and not post_hoc:
        grace_s = grace_period_for(task_id, launcher_cell_cap_s)
    else:
        grace_s = 0
    try:
        cluster_records, all_terminal = await query_cluster_sacct_with_grace(
            job_ids, grace_period_s=grace_s, poll_interval_s=30,
        )
    except Exception as e:
        log.exception("cluster sacct failed for %s", run_dir.name)
        cluster_records, all_terminal = [{"_error": f"cluster_unreachable: {e}"}], False

    clean_records = [r for r in cluster_records if "_error" not in r]

    adjudication = adjudicate(agent_signals, clean_records, phase, all_terminal)

    (run_dir / "final_thread_state.json").write_text(
        json.dumps({
            "schema_version": SCHEMA_VERSION, "finalize_v": FINALIZE_V,
            "run_id": run_dir.name, "baseline": baseline, "task_id": task_id,
            "n_events": len(events),
            "agent_signals": agent_signals,
            "captured_job_ids": job_ids,
            "usage": usage,
        }, indent=2, default=str), encoding="utf-8")

    (run_dir / "final_sacct.json").write_text(
        json.dumps({
            "schema_version": SCHEMA_VERSION, "finalize_v": FINALIZE_V,
            "run_id": run_dir.name,
            "queried_job_ids": job_ids,
            "sbatch_records": clean_records,
            "all_terminal": all_terminal,
            "grace_period_s": grace_s,
            "source": "finalize_cell_v1",
            "errors": [r for r in cluster_records if "_error" in r],
        }, indent=2, default=str), encoding="utf-8")

    finalize_attempts = []
    existing = run_dir / "final_score.json"
    if existing.exists():
        try:
            old = json.loads(existing.read_text())
            finalize_attempts = old.get("finalize_attempts", [])
        except Exception:
            pass
    finalize_attempts.append(datetime.now(timezone.utc).isoformat())

    final_score = {
        "schema_version": SCHEMA_VERSION, "finalize_v": FINALIZE_V,
        "truth_source": "finalize_cell_v1",
        "finalize_attempts": finalize_attempts,
        "run_id": run_dir.name,
        "baseline": baseline,
        "task_id": task_id,
        "replicate": parsed["replicate"],
        "phase": phase,
        "agent_status": adjudication["agent_status"],
        "bucket": adjudication["bucket"],
        "success": adjudication["success"],
        "agent_says_success": adjudication["agent_says_success"],
        "cluster_says_success": adjudication["cluster_says_success"],
        "n_attempts_to_success": adjudication["n_attempts_to_success"],
        "n_sbatch_total": adjudication["n_sbatch_total"],
        "terminal": all_terminal,
        "captured_job_ids": job_ids,
        "sbatch_states": [r.get("State", "") for r in clean_records],
        "n_events_parsed": len(events),
        "agent_terminal": agent_signals.get("agent_terminal"),
        "agent_num_turns": agent_signals.get("num_turns", 0),
        "agent_last_text_snippet": agent_signals.get("last_text_snippet", "")[:500],
        "session_id": agent_signals.get("session_id", ""),
        "usage": usage,
        "usage_source": usage.get("source"),
        "fork_compaction_triggered": bool(agent_signals.get("fork_compaction_triggered", False)),
        "fork_compaction_succeeded": bool(agent_signals.get("fork_compaction_succeeded", False)),
        "fork_compaction_failed": bool(agent_signals.get("fork_compaction_failed", False)),
        "cluster_errors": [r for r in cluster_records if "_error" in r],
        "finalize_failed": False,
    }
    (run_dir / "final_score.json").write_text(
        json.dumps(final_score, indent=2, default=str), encoding="utf-8")
    return final_score


def _write_finalize_failed(run_dir: Path, reason: str, phase: str) -> dict:
    """Emit a final_score.json with finalize_failed=True so analyzer surfaces it loud."""
    final_score = {
        "schema_version": SCHEMA_VERSION, "finalize_v": FINALIZE_V,
        "truth_source": "finalize_cell_v1",
        "run_id": run_dir.name,
        "phase": phase,
        "finalize_failed": True,
        "finalize_failure_reason": reason,
        "bucket": "finalize_failed",
        "success": None,
        "agent_status": "finalize_failed",
        "finalize_attempts": [datetime.now(timezone.utc).isoformat()],
    }
    try:
        (run_dir / "final_score.json").write_text(
            json.dumps(final_score, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass
    return final_score


def finalize_cell(run_dir: Path, phase: Optional[str] = None,
                  launcher_cell_cap_s: int = LAUNCHER_CELL_CAP_S_DEFAULT) -> dict:
    """Sync wrapper for finalize_cell_async."""
    return asyncio.run(finalize_cell_async(run_dir, phase, launcher_cell_cap_s))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", nargs="+", help="Run finalize on every paper-* under these roots")
    ap.add_argument("--phase", default=None, help="Override phase auto-detection")
    ap.add_argument("--launcher-cap-s", type=int, default=LAUNCHER_CELL_CAP_S_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="Limit to N cells when --all (for testing)")
    ap.add_argument("run_dirs", nargs="*", help="Specific run dirs (paper-*)")
    args = ap.parse_args()

    if not args.all and not args.run_dirs:
        ap.error("provide either --all <root>... or specific run_dirs")

    dirs: list[Path] = []
    if args.run_dirs:
        dirs.extend(Path(d) for d in args.run_dirs)
    if args.all:
        for root in args.all:
            rp = Path(root)
            if rp.is_dir():
                dirs.extend(sorted(rp.glob("paper-*")))
    if args.limit > 0:
        dirs = dirs[: args.limit]

    n_ok = 0; n_fail = 0
    for d in dirs:
        try:
            r = finalize_cell(d, phase=args.phase, launcher_cell_cap_s=args.launcher_cap_s)
            n_ok += 1
            bucket = r.get("bucket", "?")
            log.info("%s: bucket=%s success=%s", d.name, bucket, r.get("success"))
        except Exception as e:
            log.exception("finalize_cell crashed on %s", d.name)
            n_fail += 1

    print(f"\n=== finalized {n_ok} cells, {n_fail} crashed ===")


if __name__ == "__main__":
    main()
