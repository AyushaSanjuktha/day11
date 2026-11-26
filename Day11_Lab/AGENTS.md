# AGENTS.md

## Stack
Python 3.12, uv, Pydantic v2, google-genai (Gemini), scikit-learn, pandas, pytest.

## Commands
- Install: `uv sync`
- Make data splits and few-shot prompt: `uv run python -m src.make_data`
- Tests (no API calls): `uv run pytest`
- Dry run (no API calls): `uv run python -m src.evaluate --dry-run --runs 1`
- Real evaluation: `uv run python -m src.evaluate --runs 3`

## Conventions
- API key only from the environment (`.env`), never in code.
- Prompts live in `prompts/` and are versioned by file name (`*_v1.txt`).
- Few-shot examples come from the training split only, never the test split.
- Model output is validated with Pydantic; invalid output is retried, then falls back.
- Keep changes inside the planned files; run `uv run pytest` before committing.
