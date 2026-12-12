"""Minimal FastAPI SSE server streaming events from agent.py."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import run_agent_stream

app = FastAPI(title="agent-retry-simple")


class RunRequest(BaseModel):
    """Request payload for /stream."""

    prompt: str = Field(
        default="Issue a $24.50 refund for order ORD-4092 because the item arrived damaged."
    )
    mode: Literal["demo", "live"] = "demo"
    scenario: Literal["bad-params", "malformed-json", "runtime-error"] = "bad-params"
    delay: float = Field(default=1.0, ge=0.0, le=3.0)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/stream")
async def stream(req: RunRequest) -> StreamingResponse:
    """Stream each turn, caught validation error, retry, and final JSON over SSE."""
    if req.mode == "live" and not os.getenv("LLM_API_KEY"):
        raise HTTPException(status_code=400, detail="LLM_API_KEY is required for live mode.")

    async def events() -> AsyncIterator[str]:
        async for event in run_agent_stream(
            req.prompt,
            mode=req.mode,
            scenario=req.scenario,
            delay=req.delay,
        ):
            yield f"event: {event['event']}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
