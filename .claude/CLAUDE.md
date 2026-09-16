# ATAI Conversational Agent

Movie-domain chatbot for the UZH course Advanced Topics in AI (HS26). Team of two.
It runs on the Speakeasy chat platform and is deployed on Nuvolos. See @../README.md for the stage overview.

## Hard project constraints (never violate)
- NO externally hosted LLM APIs inside the agent (OpenAI, Anthropic, Gemini, etc.). All models must run locally or on Nuvolos (open-weight, e.g. via HuggingFace).
- Never commit credentials. Speakeasy bot credentials live in `.env` (git-ignored). Read config via `python-dotenv`.
- Never commit the dataset, model weights, or vector indexes. Data lives on Nuvolos; its path comes from `DATA_DIR`.
- Every external library must be listed in the README "Libraries used" table with its purpose and stage. Update it whenever you add a dependency.

## Architecture
- `bot/`: Speakeasy plumbing only (login, room polling, sending messages). No answering logic here.
- Answering logic lives in separate modules (`kg/`, `nlq/`, `embeddings/`, `guardrails/`, `recsys/`, `rag/`), each exposing a handler.
- `router/` (Stage 5) picks the handler for each message. Design new modules so they plug into it.
- The bot must serve multiple chatrooms concurrently and must never crash on bad input: wrap handlers, log the error, reply with a friendly fallback.
- Keep response latency low. Timeliness is part of the grade.

## Conventions
- Python 3.11+, type hints, small functions, docstrings on public functions.
- Pin versions in `requirements.txt`.
- Tests live in `tests/`. Example questions and queries from the course project page are the test cases.
- Answers are natural-language sentences, not raw query output.
  - Factual answers: list all results joined with "and".
  - Embedding answers: a single answer plus its entity type.

## Commands
- Run the bot: `python main.py`
- Run tests: `pytest tests/`

## Workflow
- Work on feature branches (`feature/<name>`). Never push directly to `master`.
- Before finishing a task: run the tests and make sure the bot still starts.
- Ask before adding a heavy dependency or changing the module structure.
