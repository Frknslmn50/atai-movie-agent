# ATAI Conversational Agent

Movie-domain conversational agent built for **Advanced Topics in Artificial Intelligence (ATAI), HS 2026, University of Zurich**.

The agent runs on the [Speakeasy](https://speakeasy.ifi.uzh.ch/) platform and is deployed on Nuvolos. It is developed incrementally across five project stages.

## Team

| Name | Role / ownership |
|---|---|
| Furkan Salman | _TBD_ |
| Tamer Türker  | _TBD_ |

## Project stages

| Stage | Capability | Deadline (08:00) | Status |
|---|---|---|---|
| 1 | Plain SPARQL queries over the knowledge graph | 07.10.2026 | ⬜ Not started |
| 2 | Factual QA (NL → SPARQL) + embedding approach | 21.10.2026 | ⬜ Not started |
| 3 | Open-weight LLM with safety guardrails | 11.11.2026 | ⬜ Not started |
| 4 | Conversational movie recommendation | 25.11.2026 | ⬜ Not started |
| 5 | Question routing + RAG on AI ethics & regulation | 09.12.2026 | ⬜ Not started |

## Repository structure

```
atai-agent/
├── bot/          # Speakeasy connection, room polling, message loop
├── kg/           # Knowledge graph loading, SPARQL execution
├── config/       # Settings and paths
├── tests/        # Example queries/questions from the project page
├── reports/      # LaTeX reports per stage
├── main.py       # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

Further modules (`nlq/`, `embeddings/`, `guardrails/`, `recsys/`, `rag/`, `router/`) will be added as the stages progress.

## Setup

### 1. Clone and create an environment

```bash
git clone <repo-url>
cd atai-agent
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure credentials

Copy the example file and fill in the bot account details:

```bash
cp .env.example .env
```

```
SPEAKEASY_URL=https://speakeasy.ifi.uzh.ch
BOT_USERNAME=your-bot-username
BOT_PASSWORD=your-bot-password
DATA_DIR=/path/to/dataset
```

`.env` is git-ignored. **Never commit credentials.**

### 3. Data

The knowledge graph, embeddings, and document collection are provided on Nuvolos and are **not** stored in this repository. Set `DATA_DIR` to their location.

### 4. Run

```bash
python main.py
```

## Development workflow

- Work on feature branches (`feature/<name>`) and merge via pull requests.
- Pin dependency versions in `requirements.txt` so local and Nuvolos runs match.
- Run the tests before merging:

```bash
pytest tests/
```

## Project rules to keep in mind

- **No externally hosted LLMs** (ChatGPT, Claude, Gemini, etc.). All models must run locally or on Nuvolos.
- Late submissions are not evaluated.
- The bot must handle **multiple chatrooms concurrently** and recover gracefully from invalid input.

## Libraries used

Required for the reports: every external library and what it is used for.

| Library | Purpose | Stage |
|---|---|---|
| [speakeasypy](https://github.com/Alan-s-Speakeasy/Speakeasy-Python-Client-Library) | Connecting the bot to Speakeasy (login, room events, sending messages) | 1 |
| python-dotenv | Loading `.env` config in `config/settings.py` | 1 |
| pytest | Running the test suite | 1 |
| [rdflib](https://github.com/RDFLib/rdflib) | Loading `dataset/graph.nt` and running SPARQL queries over the knowledge graph | 1 |
| _add as you go_ | | |
