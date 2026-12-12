# agent-retry

The complete raw Python tool-calling loop with strict Pydantic validation, self-correcting `try/except` recovery, and FastAPI SSE streaming — in **two files**:

- [`agent.py`](agent.py) — Pydantic schemas, `try/except` tool runner, raw `httpx` LLM call + demo fault injection, and the self-correcting `for` loop
- [`server.py`](server.py) — FastAPI `/health` and SSE `/stream` endpoint

## Setup

```bash
git clone https://github.com/cyclotron888/agent-retry.git
cd agent-retry
uv sync
```

## Run in Terminal (No API Key Needed)

```bash
uv run python agent.py
```

Try the other two built-in failure modes:

```bash
uv run python agent.py --scenario malformed-json
uv run python agent.py --scenario runtime-error
```

## Stream via FastAPI SSE

Start the server:

```bash
uv run uvicorn server:app --host 127.0.0.1 --port 8000
```

Stream events from a second terminal:

```bash
curl -N -X POST http://127.0.0.1:8000/stream \
  -H "Content-Type: application/json" \
  -d '{"mode":"demo","scenario":"bad-params","delay":1.0}'
```

## Run Against a Live LLM

Set `LLM_API_KEY` (and optionally `LLM_BASE_URL` / `LLM_MODEL` from `.env.example`), then run:

```bash
uv run python agent.py --mode live --delay 0
```

## Test & Lint

```bash
uv run pytest -v
uv run ruff check .
```
