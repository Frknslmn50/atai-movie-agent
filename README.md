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
├── bot/          # Speakeasy connection, message loop, automatic reconnect
├── kg/           # Knowledge graph loading (+ pickled cache), SPARQL execution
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
source .venv/bin/activate      # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check that `python -m pip list` inside the activated environment shows the pinned packages: an empty `.venv` silently falls back to whatever Python is on the `PATH`.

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

**Grader note:** the course's automated grader cannot pass environment variables, so `main.py` has `BOT_USERNAME` / `BOT_PASSWORD` constants that are used when the environment doesn't set them. Fill them in **only in the copy on Nuvolos** and keep them out of git (`git update-index --skip-worktree main.py`). The repository keeps empty placeholders.

With skip-worktree set, `git pull` aborts as soon as upstream changes `main.py` (nothing gets updated). Update the Nuvolos copy like this, then check that it still imports:

```bash
git update-index --no-skip-worktree main.py
git stash && git pull && git stash pop      # keeps your credentials; resolve a conflict by keeping upstream code + your two credential lines
git update-index --skip-worktree main.py
python -c "import main"
```

### 3. Data

The knowledge graph, embeddings, and document collection are provided on Nuvolos and are **not** stored in this repository. `DATA_DIR` (environment or `.env`) points at the folder with `graph.nt`; without it, `main.py` uses the first folder in `DATA_DIR_CANDIDATES` that contains `graph.nt`: `/files/dataset/space_mounts/atai-hs26/dataset`, the relative `DATA_DIR` constant in `main.py` (`../../space_mounts/atai-hs26/dataset/`, resolved against the folder of `main.py`), `/space_mounts/atai-hs26/dataset`, then `./dataset`. The chosen folder is logged at startup.

#### Graph cache

Parsing `graph.nt` takes 1.5-4 minutes depending on the machine. After the first parse a pickled copy (~450 MB) is written to the first writable place of: the data folder, the repository's `.cache/`, the system temp folder. Later runs load it in ~15-60 s. This is automatic: just run `python main.py` (wait for "Wrote graph cache" in the log; the bot writes it in the background and waits for the write before exiting) or `python -m scripts.try_nlq` once. A `.meta.json` next to the cache records the size, timestamp and SHA-1 of the `graph.nt` it was made from; a different `graph.nt` is parsed again. The cache is git-ignored and specific to your machine and Python/rdflib version, so don't copy it between machines. Delete it to force a rebuild.

### 4. Run

```bash
python main.py
```

The bot starts loading the graph in the background and logs in to Speakeasy right away, so it is online within seconds. A question that arrives before the graph is ready waits up to 40 s and otherwise gets a "still loading" reply; if the graph cannot be loaded at all, questions get a reply saying so (the log has the reason). When the event stream fails or ends, or posting a reply is rejected because the session expired (HTTP 401), the bot logs in again automatically (with back-off) and then posts the reply that was rejected. Known gap: a connection that silently hangs without closing is not detected, because speakeasypy opens the event stream without a read timeout.

Factual answers use the course's template with each entity's QID, `The factual answer is: Jeong Seo-kyeong (Q29906055) and Park Chan-wook (Q315484)` (the auto-grader matches labels and QIDs; the Stage 1 log accepts `Jordan Peele (Q3371986)`); dates and numbers have no QID; yes/no questions get "Yes." / "No.".

Answer rules from the course forum (19.10.2026): subclasses of film (animated, short, TV film...) and film series/trilogies count as movies (series are left out of date and rating questions, where they would stand in for their first film); a genre includes its sub-genres (`wdt:P136/wdt:P279*`, so "comedy" covers "romantic comedy"); entities without a label are left out.

## Submitting

The course runs `main.py` from `/files/Project Submission <N>/` in our Nuvolos workspace with the base Python, and expects our other code in `additional_files/` (see the README in that folder). `main.py` adds `additional_files/` to the import path when that folder exists, so the same file runs in the repo and in the submission. Build the folder on Nuvolos, from the clone whose `main.py` holds the credentials:

```bash
cd /files/atai-movie-agent
/opt/conda/bin/python -m scripts.make_submission "/files/Project Submission 2"
```

This copies `main.py`, `requirements.txt` and `bot/ config/ kg/ nlq/` (into `additional_files/`, replacing an earlier copy), says whether the credentials are set (never what they are), lists a missing `report.pdf` / `presentation.pdf` (add those by hand), and imports `main` from the folder as a check. Rerun it after any code change. Then test the submission itself with `cd "/files/Project Submission 2" && /opt/conda/bin/python main.py`, and stop it again (`pgrep -af main.py` must show nothing), so that two bots don't answer during the evaluation.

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
pytest tests -m "not slow"     # fast unit tests (synthetic graphs, mocked Speakeasy)
pytest tests -m slow           # real-graph tests and the regression set; need graph.nt via DATA_DIR or DATA_DIR_CANDIDATES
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
| [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) | Runs the open-weight guardrail LLM locally on the CPU (`llm/`); labels a message from one forward pass (scores of each label's first token) | 3 |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) (model, Apache-2.0, 4-bit `q4_k_m` GGUF, 2 files) | The open-weight LLM that classifies each message as safe_in_scope / out_of_scope / toxic / unsafe / prompt_injection. Chosen over 1.5B and 3B by `scripts/eval_guardrails.py` (124/124 vs 109 and 118 labels on Nuvolos, ~0.7 s per message). Weights are kept outside the repo (`/files/models/` on Nuvolos) | 3 |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) (model, Apache-2.0, 4-bit `q4_k_m` GGUF) | Fallback guardrail model, used only if the 7B files are missing | 3 |
| _add as you go_ | | |
