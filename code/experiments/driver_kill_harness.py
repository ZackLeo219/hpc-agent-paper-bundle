"""experiments/driver_kill_harness.py — B6 microbench harness (paper §5.3)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]

log = logging.getLogger("b6_harness")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def launch_driver_subprocess(
    task_id: str,
    replicate: int,
    runs_dir: Path,
    fork_base_url: str,
    fork_user_email: str,
    fork_user_password: str,
    env: dict | None = None,
) -> subprocess.Popen:
    """Spawn `driver.orchestrate` as a subprocess running hpc-main on one task."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "driver.orchestrate",
        "--runs-dir", str(runs_dir),
        "--baselines", "hpc-main",
        "--tasks", task_id,
        "--replicates", str(replicate),
        "--task-concurrency", "1",
        "--no-shuffle",
        "--skip-scoring",
        "--fork-base-url", fork_base_url,
        "--paper-user-email", fork_user_email,
        "--paper-user-password", fork_user_password,
    ]
    log.info("launching driver: %s", " ".join(cmd))
    env = env or dict(os.environ)
    return subprocess.Popen(
        cmd,
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        preexec_fn=os.setsid if os.name == "posix" else None,
    )


def kill_driver_tree(proc: subprocess.Popen) -> bool:
    """SIGKILL the driver subprocess (and its process group on POSIX)."""
    if proc.poll() is not None:
        log.info(
            "driver already exited (rc=%s) before kill — watcher test still "
            "valid if the agent submitted a job (test proceeds)",
            proc.returncode,
        )
        return False
    log.warning("killing driver pid=%s (and process group)", proc.pid)
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
        return True
    except (ProcessLookupError, OSError) as e:
        log.warning("kill error: %s (process likely already dead)", e)
        return False


def _find_thread_id_from_driver_events(driver_runs_dir: Path) -> str | None:
    """Read the driver's events.jsonl for the `paper_hpc_agent_thread_created`"""
    if not driver_runs_dir.exists():
        return None
    for ev_path in sorted(driver_runs_dir.rglob("events.jsonl")):
        try:
            for line in ev_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("kind") == "paper_hpc_agent_thread_created":
                    tid = e.get("thread_id")
                    if tid:
                        return str(tid)
        except Exception:
            continue
    return None


async def fetch_auth_token(
    fork_base_url: str,
    email: str,
    password: str,
) -> str:
    """POST /auth/login → access_token. Empty string on failure."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            r = await client.post(
                f"{fork_base_url}/auth/login",
                json={"email": email, "password": password},
            )
            if r.status_code == 200:
                return str(r.json().get("access_token", ""))
            log.warning("auth/login HTTP %d: %s", r.status_code, r.text[:200])
            return ""
        except Exception as e:
            log.warning("auth/login error: %s", e)
            return ""


async def find_thread_for_run(
    fork_base_url: str,
    auth_token: str,
    task_id: str,
    after_ts_utc: datetime,
    timeout_s: float = 60.0,
) -> str | None:
    """Find the newest thread for the given task created after `after_ts_utc`."""
    deadline = time.monotonic() + timeout_s
    headers = {"Authorization": f"Bearer {auth_token}"}
    pattern = f"paper-{task_id}-"
    async with httpx.AsyncClient(timeout=15.0) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.post(
                    f"{fork_base_url}/threads/search",
                    headers=headers,
                    json={"limit": 50, "offset": 0},
                )
                if r.status_code == 200:
                    candidates: list[tuple[str, str]] = []
                    for t in r.json():
                        title = (t.get("title") or "")
                        if pattern not in title:
                            continue
                        created = t.get("created_at") or ""
                        if not created:
                            continue
                        try:
                            ts = datetime.fromisoformat(created.replace("Z", "+00:00"))
                        except Exception:
                            continue
                        if ts >= after_ts_utc:
                            candidates.append((created, str(t.get("thread_id"))))
                    if candidates:
                        candidates.sort()
                        return candidates[0][1]
                else:
                    log.debug("threads/search HTTP %d: %s", r.status_code, r.text[:200])
            except Exception as e:
                log.debug("find_thread poll err: %s", e)
            await asyncio.sleep(2.0)
    return None


async def fetch_thread_messages(
    fork_base_url: str,
    auth_token: str,
    thread_id: str,
) -> list[dict]:
    """GET /threads/{tid}/state — returns state with `values.messages`."""
    headers = {"Authorization": f"Bearer {auth_token}"}
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.get(
            f"{fork_base_url}/threads/{thread_id}/state",
            headers=headers,
        )
        r.raise_for_status()
        d = r.json()
        msgs = (d.get("values") or {}).get("messages") or []
        return msgs if isinstance(msgs, list) else []


def classify_autonomous_messages(
    messages: list[dict],
    kill_ts_utc: datetime,
) -> tuple[int, datetime | None, bool]:
    """Walk messages; identify autonomous-trigger HumanMessages."""
    # The platform emits this Chinese system-notification marker on watcher-triggered
    # turns; it is kept verbatim so detection matches the real message content.
    marker = "[\u7cfb\u7edf\u901a\u77e5 \u00b7 \u540e\u53f0 watcher \u89e6\u53d1]"
    count = 0
    first_ts = None
    seen_completed = False
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("type", "")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            )
        elif not isinstance(content, str):
            content = str(content)
        if role in ("human", "user") and marker in content:
            count += 1
        # The platform may emit its completion keyword in Chinese, so the success
        # token below is matched as well as "COMPLETED".
        if role in ("ai", "assistant") and (
            "COMPLETED" in content.upper() or "\u6210\u529f" in content
        ):
            seen_completed = True
    return count, first_ts, seen_completed


async def run_one_b6_trial(
    task_id: str,
    kill_at_seconds: int,
    replicate: int,
    wallclock_budget_minutes: int,
    runs_root: Path,
    fork_base_url: str,
    fork_user_email: str,
    fork_user_password: str,
    auth_token: str,
) -> dict:
    """Run one (task, kill_at, replicate) trial; return metrics dict."""
    trial_dir = runs_root / f"B6_{task_id}_kill{kill_at_seconds}_R{replicate}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = trial_dir / "metrics.json"

    metrics: dict = {
        "task_id": task_id,
        "kill_at_seconds": kill_at_seconds,
        "replicate": replicate,
        "wallclock_budget_minutes": wallclock_budget_minutes,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    proc = launch_driver_subprocess(
        task_id=task_id,
        replicate=replicate,
        runs_dir=trial_dir / "driver_runs",
        fork_base_url=fork_base_url,
        fork_user_email=fork_user_email,
        fork_user_password=fork_user_password,
    )
    metrics["driver_pid"] = proc.pid
    metrics["driver_launched_at_utc"] = datetime.now(timezone.utc).isoformat()

    log.info("trial %s: sleeping %ds before kill", trial_dir.name, kill_at_seconds)
    await asyncio.sleep(kill_at_seconds)

    kill_ts_utc = datetime.now(timezone.utc)
    metrics["kill_at_utc"] = kill_ts_utc.isoformat()

    kill_driver_tree(proc)

    wait_s = wallclock_budget_minutes * 60 + 60
    log.info("trial %s: killed, waiting %ds for watcher to detect + autonomous turns",
             trial_dir.name, wait_s)
    await asyncio.sleep(wait_s)
    metrics["reconnect_at_utc"] = datetime.now(timezone.utc).isoformat()

    tid = _find_thread_id_from_driver_events(trial_dir / "driver_runs")
    if tid is None:
        driver_launched_at = datetime.fromisoformat(metrics["driver_launched_at_utc"])
        tid = await find_thread_for_run(
            fork_base_url, auth_token, task_id, driver_launched_at, timeout_s=60,
        )
    if tid is None:
        log.warning("trial %s: could not find thread for task %s",
                    trial_dir.name, task_id)
        metrics.update({
            "reconnect_thread_intact": False,
            "watcher_picked_up": False,
            "autonomous_turn_count": 0,
            "time_to_first_autonomous_turn_s": None,
            "task_completed_post_kill": False,
            "thread_id": None,
            "error": "thread_not_found",
        })
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics

    metrics["thread_id"] = tid

    try:
        messages = await fetch_thread_messages(fork_base_url, auth_token, tid)
        metrics["reconnect_thread_intact"] = True
        metrics["total_messages_at_reconnect"] = len(messages)
    except Exception as e:
        log.exception("trial %s: fetch_thread_messages failed: %s",
                      trial_dir.name, e)
        metrics.update({
            "reconnect_thread_intact": False,
            "error": f"fetch_failed: {type(e).__name__}: {e}",
        })
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics

    auto_count, first_auto_ts, completed = classify_autonomous_messages(
        messages, kill_ts_utc,
    )
    metrics.update({
        "watcher_picked_up": auto_count > 0,
        "autonomous_turn_count": auto_count,
        "time_to_first_autonomous_turn_s": (
            (first_auto_ts - kill_ts_utc).total_seconds()
            if first_auto_ts else None
        ),
        "task_completed_post_kill": completed,
        "recovery_decision_correct": None,
    })
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    log.info("trial %s done: %s", trial_dir.name, {
        k: v for k, v in metrics.items()
        if k in ("watcher_picked_up", "autonomous_turn_count",
                 "time_to_first_autonomous_turn_s", "task_completed_post_kill")
    })
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True,
                        help="Task ID, e.g., T-PHYS-07")
    parser.add_argument("--kill-at", type=int, required=True,
                        help="Seconds after launch to SIGKILL the driver")
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--wallclock-budget-min", type=int, default=60,
                        help="Task expected wallclock (minutes); wait this + 60s before reconnect")
    parser.add_argument("--runs-root", default="data/runs_b6")
    parser.add_argument("--fork-base-url", default="http://localhost:12024")
    parser.add_argument("--fork-user-email", default="paper@example.com")
    parser.add_argument("--fork-user-password",
                        default=os.getenv("PAPER_USER_PASSWORD", ""))
    parser.add_argument("--auth-token",
                        default=os.getenv("PAPER_USER_TOKEN", ""),
                        help="Bearer token for fork API (set via env "
                             "PAPER_USER_TOKEN if not on CLI); auto-fetched "
                             "via /auth/login when empty")
    args = parser.parse_args()

    if not args.auth_token:
        if not args.fork_user_password:
            log.error("auth-token empty AND fork-user-password empty; cannot "
                      "authenticate. Set --fork-user-password or PAPER_USER_TOKEN.")
            sys.exit(2)
        token = asyncio.run(fetch_auth_token(
            args.fork_base_url, args.fork_user_email, args.fork_user_password,
        ))
        if not token:
            log.error("auth/login failed for %s; aborting", args.fork_user_email)
            sys.exit(3)
        args.auth_token = token
        log.info("auth/login OK; token len=%d", len(token))

    if not args.auth_token:
        log.warning("auth-token empty; will try to fetch from fork via "
                    "user/password (not yet impl). Set PAPER_USER_TOKEN env "
                    "for now.")

    runs_root = REPO / args.runs_root
    metrics = asyncio.run(run_one_b6_trial(
        task_id=args.task,
        kill_at_seconds=args.kill_at,
        replicate=args.replicate,
        wallclock_budget_minutes=args.wallclock_budget_min,
        runs_root=runs_root,
        fork_base_url=args.fork_base_url,
        fork_user_email=args.fork_user_email,
        fork_user_password=args.fork_user_password,
        auth_token=args.auth_token,
    ))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
