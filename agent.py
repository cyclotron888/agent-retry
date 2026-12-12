"""Raw Python tool-calling loop with Pydantic validation and self-correcting recovery."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import traceback
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SYSTEM_PROMPT = """You are a reliable operations agent.
1. Use the `issue_refund` tool to process refunds.
2. If the tool returns `"status": "error"`, inspect `error_type`, `detail`, `traceback`,
   and `expected_schema`, fix the arguments, and retry the tool call.
3. Once the refund succeeds, respond ONLY with raw JSON matching:
   {"order_id": "ORD-XXXX", "refund_id": "REF-XXXXX", "amount_usd": 24.5,
    "status": "approved", "recovered_from_error": true, "attempts": 2, "summary": "..."}"""

ORDERS: dict[str, int] = {"ORD-4092": 8900, "ORD-1024": 4500}


class RefundArgs(BaseModel):
    """Strict input contract for the issue_refund tool."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD-\d{4}$")
    amount_cents: int = Field(gt=0, le=50_000)
    currency: Literal["USD", "EUR", "GBP"]
    reason: str = Field(min_length=5, max_length=200)
    idempotency_key: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class FinalAnswer(BaseModel):
    """Strict final JSON schema returned once tool execution succeeds."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD-\d{4}$")
    refund_id: str = Field(pattern=r"^REF-\d+$")
    amount_usd: float = Field(gt=0)
    status: Literal["approved", "failed"]
    recovered_from_error: bool
    attempts: int = Field(ge=1)
    summary: str = Field(min_length=5)


TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "issue_refund",
        "description": "Issue a refund in positive integer cents for an existing ORD-XXXX order.",
        "parameters": RefundArgs.model_json_schema(),
    },
}


def issue_refund(args: RefundArgs, *, state: dict[str, Any]) -> dict[str, Any]:
    """Execute the validated refund, optionally simulating a transient gateway failure once."""
    if state.get("fail_gateway") and not args.idempotency_key:
        state["fail_gateway"] = False
        raise ConnectionError("Payment gateway timeout (HTTP 504). Retry with an idempotency_key.")

    total_cents = ORDERS.get(args.order_id)
    if total_cents is None:
        raise KeyError(f"Order '{args.order_id}' not found.")
    if args.amount_cents > total_cents:
        raise ValueError(f"Refund ({args.amount_cents}) exceeds order total ({total_cents}).")

    return {
        "refund_id": "REF-99104",
        "order_id": args.order_id,
        "amount_cents": args.amount_cents,
        "currency": args.currency,
        "status": "approved",
    }


def run_tool(name: str, raw_args: str, *, state: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Decode JSON, validate with Pydantic, execute, and return structured errors on failure."""
    schema = RefundArgs.model_json_schema()
    if name != "issue_refund":
        return False, {"status": "error", "error_type": "UnknownTool", "detail": name}

    try:
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object, got {type(parsed).__name__}")
    except (json.JSONDecodeError, TypeError) as exc:
        return False, {
            "status": "error",
            "error_type": type(exc).__name__,
            "detail": str(exc),
            "expected_schema": schema,
        }

    try:
        validated = RefundArgs.model_validate(parsed)
    except ValidationError as exc:
        return False, {
            "status": "error",
            "error_type": "ValidationError",
            "detail": exc.errors(include_url=False),
            "expected_schema": schema,
        }

    try:
        return True, issue_refund(validated, state=state)
    except Exception as exc:
        return False, {
            "status": "error",
            "error_type": type(exc).__name__,
            "detail": str(exc),
            "traceback": traceback.format_exc(limit=3).strip(),
            "expected_schema": schema,
        }


async def call_llm(
    messages: list[dict[str, Any]],
    *,
    mode: str,
    scenario: str,
    delay: float,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible endpoint with raw httpx, or simulate a Turn-1 failure in demo."""
    if mode == "live":
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY must be set when mode='live'.")
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        payload = {
            "model": model,
            "messages": messages,
            "tools": [TOOL_DEFINITION],
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {api_key}"}

        if http_client is not None:
            resp = await http_client.post(
                f"{base_url}/chat/completions", headers=headers, json=payload
            )
        else:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{base_url}/chat/completions", headers=headers, json=payload
                )
        resp.raise_for_status()
        return dict(resp.json()["choices"][0]["message"])

    if delay > 0:
        await asyncio.sleep(delay)

    tool_msgs = [json.loads(m["content"]) for m in messages if m.get("role") == "tool"]
    if not tool_msgs:
        bad_args = {
            "bad-params": json.dumps(
                {"order_id": "4092", "amount_cents": -2450, "currency": "usd"}
            ),
            "malformed-json": '{"order_id": "ORD-4092", "amount_cents": 2450,',
            "runtime-error": json.dumps(
                {
                    "order_id": "ORD-4092",
                    "amount_cents": 2450,
                    "currency": "USD",
                    "reason": "Damaged arrival",
                }
            ),
        }[scenario]
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "issue_refund", "arguments": bad_args},
                }
            ],
        }

    receipt = next((m for m in reversed(tool_msgs) if m.get("status") == "approved"), None)
    if receipt is None:
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "issue_refund",
                        "arguments": json.dumps(
                            {
                                "order_id": "ORD-4092",
                                "amount_cents": 2450,
                                "currency": "USD",
                                "reason": "Item arrived damaged",
                                "idempotency_key": "retry-ord-4092-01",
                            }
                        ),
                    },
                }
            ],
        }

    return {
        "role": "assistant",
        "content": json.dumps(
            {
                "order_id": receipt["order_id"],
                "refund_id": receipt["refund_id"],
                "amount_usd": receipt["amount_cents"] / 100,
                "status": "approved",
                "recovered_from_error": any(m.get("status") == "error" for m in tool_msgs),
                "attempts": len(tool_msgs),
                "summary": (
                    f"Approved ${receipt['amount_cents'] / 100:.2f} refund "
                    f"({receipt['refund_id']}) after Turn-1 recovery."
                ),
            }
        ),
    }


async def run_agent_stream(
    prompt: str,
    *,
    mode: str = "demo",
    scenario: str = "bad-params",
    max_retries: int = 3,
    max_turns: int = 6,
    delay: float = 0.0,
    http_client: httpx.AsyncClient | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run the self-correcting tool-calling loop and yield structured event dicts."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    state: dict[str, Any] = {"fail_gateway": mode == "demo" and scenario == "runtime-error"}
    retries = 0

    for turn in range(1, max_turns + 1):
        msg = await call_llm(
            messages, mode=mode, scenario=scenario, delay=delay, http_client=http_client
        )
        tool_calls = msg.get("tool_calls") or []

        if tool_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
            had_error = False
            for call in tool_calls:
                name = call["function"]["name"]
                raw_args = call["function"]["arguments"]
                yield {
                    "event": "tool_call",
                    "turn": turn,
                    "data": {"tool": name, "raw_arguments": raw_args},
                }

                ok, result = run_tool(name, raw_args, state=state)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": name,
                        "content": json.dumps(result),
                    }
                )
                if ok:
                    yield {"event": "tool_succeeded", "turn": turn, "data": result}
                else:
                    had_error = True
                    retries += 1
                    yield {"event": "tool_failed", "turn": turn, "data": result}
                    if retries > max_retries:
                        yield {
                            "event": "run_failed",
                            "turn": turn,
                            "data": {"error": f"Exceeded max_retries={max_retries}."},
                        }
                        return
                    yield {
                        "event": "retry_scheduled",
                        "turn": turn,
                        "data": {"next_turn": turn + 1},
                    }
            if not had_error:
                retries = 0
            continue

        raw_content = (msg.get("content") or "").strip()
        try:
            final = FinalAnswer.model_validate_json(raw_content)
        except (ValidationError, ValueError) as exc:
            retries += 1
            yield {"event": "output_failed", "turn": turn, "data": {"error": str(exc)}}
            if retries > max_retries:
                yield {
                    "event": "run_failed",
                    "turn": turn,
                    "data": {"error": f"Invalid final JSON after {max_retries} retries."},
                }
                return
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Fix JSON to match schema ({exc}): "
                        f"{FinalAnswer.model_json_schema()}"
                    ),
                }
            )
            continue

        yield {"event": "final_output", "turn": turn, "data": final.model_dump()}
        return

    yield {
        "event": "run_failed",
        "turn": max_turns,
        "data": {"error": f"Reached max_turns={max_turns}."},
    }


async def _cli() -> None:
    parser = argparse.ArgumentParser(description="Minimal self-correcting tool-calling loop demo.")
    parser.add_argument("--mode", choices=["demo", "live"], default="demo")
    parser.add_argument(
        "--scenario",
        choices=["bad-params", "malformed-json", "runtime-error"],
        default="bad-params",
    )
    parser.add_argument("--delay", type=float, default=1.2)
    parser.add_argument(
        "--prompt",
        default="Issue a $24.50 refund for order ORD-4092 because the item arrived damaged.",
    )
    args = parser.parse_args()

    async for event in run_agent_stream(
        args.prompt, mode=args.mode, scenario=args.scenario, delay=args.delay
    ):
        print(f"\n[Turn {event['turn']}] {event['event']}")
        print(json.dumps(event["data"], indent=2))


if __name__ == "__main__":
    asyncio.run(_cli())
