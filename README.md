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
| 1 | Plain SPARQL queries over the knowledge graph | 07.10.2026 | ✅ Done |
| 2 | Factual QA (NL → SPARQL); no embeddings (none provided) | 21.10.2026 | 🟨 In progress |
| 3 | Open-weight LLM with safety guardrails | 11.11.2026 | ⬜ Not started |
| 4 | Conversational movie recommendation | 25.11.2026 | ⬜ Not started |
| 5 | Question routing + RAG on AI ethics & regulation | 09.12.2026 | ⬜ Not started |

## Repository structure

```
atai-agent/
├── bot/          # Speakeasy connection, room polling, message loop
├── kg/           # Knowledge graph loading, SPARQL execution
├── nlq/          # Natural-language question -> SPARQL (Stage 2)
├── config/       # Settings and paths
├── scripts/      # Dev tools: explore the graph, try questions, review the Q&A log
├── docs/         # Course documents (announcements, evaluation logs)
├── tests/        # Example queries/questions from the project page
├── reports/      # LaTeX reports per stage
├── main.py       # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

Further modules (`embeddings/`, `guardrails/`, `recsys/`, `rag/`, `router/`) will be added as the stages progress.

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

**Grader note:** the course's automated grader cannot pass environment variables, so `main.py` has `BOT_USERNAME` / `BOT_PASSWORD` / `DATA_DIR` constants that are used when the environment doesn't set them. Fill them in **only in the copy on Nuvolos** and keep them out of git (`git update-index --skip-worktree main.py`). The repository keeps empty placeholders.

### 3. Data

The knowledge graph, embeddings, and document collection are provided on Nuvolos and are **not** stored in this repository. Set `DATA_DIR` to their location.

#### Graph cache

Parsing `graph.nt` takes ~2 minutes. The first run saves a pickled copy as `graph.pkl` next to it (or in the system temp folder if the data folder is read-only), and later runs load it in ~15 s. This is automatic: just run `python main.py` or `python -m scripts.try_nlq` once. The cache is git-ignored, specific to your machine and ~450 MB, so don't copy it between machines. Delete it to force a rebuild; it also rebuilds itself when `graph.nt` is newer.

### 4. Run

```bash
python main.py
```

## Testing the question answering by hand

Run these from the repo root (they load the graph through the cache above, ~15 s):

```bash
python -m scripts.try_nlq       # ask questions; !bad [note] / !good flag the last answer
python -m scripts.review_log    # list flagged answers (bad | good | all)
python -i -m scripts.explore    # browse the graph: find(), describe(), ask()
```

Every question and answer is appended to `logs/qa_log.jsonl` (git-ignored). The `nlq-tester` agent in `.claude/agents/` can generate and check questions automatically.

### Regression set

`tests/regression_cases.json` keeps questions with verified answers so a fix can't silently break another question. Its answers were computed independently of `nlq/` (from the graph), not copied from the bot. It has two lists:

- **`pass`**: questions the bot answers correctly today. These must never break. They run as slow tests in `pytest tests`.
- **`pending`**: known failures with their expected answers. They are the fix targets and are not asserted.

After changing anything in `nlq/`, replay everything and read the report:

```bash
python -m scripts.regress            # report only; exits with an error on any regression
python -m scripts.regress --accept   # also save today's answers as the baseline
```

The report lists regressions (must be none), pending cases that now pass, answers that changed since the baseline (read these by hand: a wrong answer is worse than "couldn't find"), and answers slower than 3 s. The baseline is `logs/regress_baseline.json` and is not in git, so each person keeps their own.

**Ratchet rule:** when a change fixes a pending case, move it from `pending` to `pass` in the same commit (use the bot's new reply as `expected`, after checking it is right). Add any new bug you fix as a `pass` case.

## Development workflow

- Work on feature branches (`feature/<name>`) and merge via pull requests.
- Pin dependency versions in `requirements.txt` so local and Nuvolos runs match.
- Run the tests before merging:

```bash
pytest tests/
```

- For any change under `nlq/`, also run `python -m scripts.regress` (see "Regression set" above) and make sure it reports no regressions before opening a PR.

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
| [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz) | Typo-tolerant fuzzy matching of entity mentions against graph labels | 2 |
| _add as you go_ | | |
