"""Minimal tests for the simplified 2-file tool-calling retry agent and FastAPI stream."""

from __future__ import annotations

import json

import httpx

from agent import run_agent_stream, run_tool
from server import app


def test_run_tool_catches_json_pydantic_and_runtime_errors() -> None:
    ok_json, err_json = run_tool("issue_refund", '{"order_id": "ORD-4092",', state={})
    assert not ok_json
    assert err_json["error_type"] == "JSONDecodeError"

    ok_val, err_val = run_tool("issue_refund", '{"order_id": "4092"}', state={})
    assert not ok_val
    assert err_val["error_type"] == "ValidationError"

    valid_args = json.dumps(
        {
            "order_id": "ORD-4092",
            "amount_cents": 2450,
            "currency": "USD",
            "reason": "Damaged arrival",
        }
    )
    ok_rt, err_rt = run_tool("issue_refund", valid_args, state={"fail_gateway": True})
    assert not ok_rt
    assert err_rt["error_type"] == "ConnectionError"
    assert "traceback" in err_rt


async def test_demo_scenarios_recover_and_produce_final_json() -> None:
    for scenario in ("bad-params", "malformed-json", "runtime-error"):
        events = [
            ev async for ev in run_agent_stream("Refund ORD-4092", mode="demo", scenario=scenario)
        ]
        names = [ev["event"] for ev in events]
        assert "tool_failed" in names
        assert "retry_scheduled" in names
        assert "tool_succeeded" in names
        assert names[-1] == "final_output"
        assert events[-1]["data"]["recovered_from_error"] is True
        assert events[-1]["data"]["refund_id"] == "REF-99104"


async def test_live_mode_with_mocked_httpx(monkeypatch: object) -> None:
    turns = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turns
        turns += 1
        body = json.loads(request.content.decode("utf-8"))
        if turns == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "issue_refund",
                                            "arguments": '{"order_id": "bad"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if turns == 2:
            assert json.loads(body["messages"][-1]["content"])["error_type"] == "ValidationError"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "c2",
                                        "type": "function",
                                        "function": {
                                            "name": "issue_refund",
                                            "arguments": json.dumps(
                                                {
                                                    "order_id": "ORD-4092",
                                                    "amount_cents": 2450,
                                                    "currency": "USD",
                                                    "reason": "Damaged arrival",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "order_id": "ORD-4092",
                                    "refund_id": "REF-99104",
                                    "amount_usd": 24.5,
                                    "status": "approved",
                                    "recovered_from_error": True,
                                    "attempts": 2,
                                    "summary": "Recovered on turn 2 via live client.",
                                }
                            ),
                        }
                    }
                ]
            },
        )

    monkeypatch.setenv("LLM_API_KEY", "test-key")  # type: ignore[attr-defined]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        events = [
            ev
            async for ev in run_agent_stream(
                "Refund ORD-4092", mode="live", http_client=client
            )
        ]

    assert events[-1]["event"] == "final_output"
    assert events[-1]["data"]["refund_id"] == "REF-99104"


async def test_fastapi_stream_endpoint() -> None:
    transport = httpx.ASGITransport(app=app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        client.stream(
            "POST",
            "/stream",
            json={"mode": "demo", "scenario": "bad-params", "delay": 0.0},
        ) as response,
    ):
        assert response.status_code == 200
        body = (await response.aread()).decode("utf-8")

    assert "event: tool_failed" in body
    assert "event: tool_succeeded" in body
    assert "event: final_output" in body
