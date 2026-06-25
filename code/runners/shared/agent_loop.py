"""agent_loop — generic ReAct-style agent loop, reused by the baseline runners."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from typing import Any, Awaitable, Callable

from runners.shared.llm_client import LLMCallResult, LLMClient
from runners.shared.trace_writer import TraceWriter

log = logging.getLogger("runners.agent_loop")


@dataclasses.dataclass
class AgentTool:
    """One per tool."""

    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], Awaitable[str]]


@dataclasses.dataclass
class AgentLoopConfig:
    system_prompt: str
    tools: list[AgentTool]
    max_turn: int = 50
    timeout_s: float = 7200.0
    provider: str = "openai"


@dataclasses.dataclass
class AgentLoopResult:
    final_message: str = ""
    turn_count: int = 0
    timed_out: bool = False
    finished_normally: bool = True
    error: str = ""


async def run_agent_loop(
    llm: LLMClient,
    user_message: str,
    config: AgentLoopConfig,
    trace_writer: TraceWriter,
    seed: int | None = None,
) -> AgentLoopResult:
    """Run a ReAct loop until the LLM stops / max_turn / timeout."""
    t0 = time.time()
    messages: list[dict[str, Any]] = []
    if config.system_prompt:
        messages.append({"role": "system", "content": config.system_prompt})
    messages.append({"role": "user", "content": user_message})

    tools_schema = _build_tools_schema(config.tools, config.provider)
    tool_by_name = {t.name: t for t in config.tools}
    final_msg = ""
    turn_id = 0
    timed_out = False
    err = ""

    while True:
        if turn_id >= config.max_turn:
            log.warning("max_turn=%d hit, stopping", config.max_turn)
            break
        if (time.time() - t0) > config.timeout_s:
            log.warning("loop timeout=%.0fs hit, stopping", config.timeout_s)
            timed_out = True
            break

        turn_start = time.time()
        try:
            resp = await llm.complete(
                messages=messages,
                tools=tools_schema,
                max_tokens=4096,
                temperature=0.2,
                seed=seed,
                system=config.system_prompt if config.provider == "anthropic" else "",
            )
        except Exception as e:
            log.exception("LLM call failed in agent loop: %s", e)
            err = f"llm_error: {e}"
            break

        ai_content = resp.content or ""
        if config.provider == "openai":
            asst_msg: dict[str, Any] = {"role": "assistant", "content": ai_content}
            if resp.tool_calls:
                asst_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": _stringify(tc.get("arguments", {}))},
                    }
                    for tc in resp.tool_calls
                ]
            messages.append(asst_msg)
        else:
            content_blocks: list[dict[str, Any]] = []
            if ai_content:
                content_blocks.append({"type": "text", "text": ai_content})
            for tc in resp.tool_calls:
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc.get("arguments", {}),
                })
            messages.append({"role": "assistant", "content": content_blocks})

        if not resp.tool_calls:
            final_msg = ai_content
            trace_writer.add_turn(
                turn_id=turn_id,
                ai_message_preview=ai_content,
                llm_in_tokens=resp.usage.prompt_tokens,
                llm_out_tokens=resp.usage.completion_tokens,
                duration_s=time.time() - turn_start,
                tool_calls=[],
                kind="normal",
            )
            break

        async def _dispatch(tc: dict) -> tuple[dict, str, int]:
            name = tc.get("name", "")
            args_raw = tc.get("arguments", {})
            args = args_raw if isinstance(args_raw, dict) else _try_json(args_raw)
            tool = tool_by_name.get(name)
            tc0 = time.time()
            if tool is None:
                out = f"ERROR: unknown tool '{name}'"
            else:
                try:
                    out = await tool.handler(args)
                except Exception as e:
                    log.exception("tool %s handler raised: %s", name, e)
                    out = f"ERROR: tool {name} raised: {e}"
            dur_ms = int((time.time() - tc0) * 1000)
            tc_record = {
                "name": name,
                "input": args,
                "output": _truncate(str(out), 1500),
                "duration_ms": dur_ms,
                "status": "completed" if not str(out).startswith("ERROR:") else "error",
            }
            return tc_record, str(out), dur_ms

        results = await asyncio.gather(
            *(_dispatch(tc) for tc in resp.tool_calls),
            return_exceptions=False,
        )

        for tc, (tc_record, out_str, dur_ms) in zip(resp.tool_calls, results):
            if config.provider == "openai":
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": _truncate(out_str, 12_000),
                })
            else:
                messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": _truncate(out_str, 12_000),
                    }],
                })

        trace_writer.add_turn(
            turn_id=turn_id,
            ai_message_preview=ai_content,
            llm_in_tokens=resp.usage.prompt_tokens,
            llm_out_tokens=resp.usage.completion_tokens,
            duration_s=time.time() - turn_start,
            tool_calls=[r[0] for r in results],
            kind="normal",
        )
        turn_id += 1

    return AgentLoopResult(
        final_message=final_msg,
        turn_count=turn_id + (0 if final_msg else 1),
        timed_out=timed_out,
        finished_normally=(not timed_out and not err),
        error=err,
    )


def _build_tools_schema(tools: list[AgentTool], provider: str) -> list[dict]:
    """Convert tools into the provider's tool-schema format."""
    if provider == "openai":
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.input_schema,
        }
        for t in tools
    ]


def _stringify(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


def _try_json(s: Any) -> dict:
    if isinstance(s, dict):
        return s
    if isinstance(s, str):
        try:
            return json.loads(s)
        except Exception:
            return {"_raw": s}
    return {"_raw": str(s)}


def _truncate(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f"...<truncated {len(s) - n} chars>"
