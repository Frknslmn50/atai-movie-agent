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
atai-movie-agent/
├── bot/          # Speakeasy connection, message loop, automatic reconnect
├── kg/           # Knowledge graph loading (+ pickled cache), SPARQL execution
├── nlq/          # Natural-language question -> SPARQL (Stage 2)
├── config/       # Settings and paths
├── scripts/      # Dev tools: explore the graph, try questions, review the Q&A log
├── docs/         # Course documents (announcements, evaluation logs)
├── tests/        # Example queries/questions from the project page
├── main.py       # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

Further modules (`guardrails/`, `recsys/`, `rag/`, `router/`) and the per-stage `reports/` will be added as the stages progress.

## Setup

### 1. Clone and create an environment

```bash
git clone <repo-url>
cd atai-movie-agent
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

Parsing `graph.nt` takes 1.5-4 minutes depending on the machine. After the first parse a pickled copy (~450 MB) is written to the first writable place of: the data folder, the repository's `.cache/`, the system temp folder. Later runs load it in ~15-30 s. This is automatic: just run `python main.py` (wait for "Wrote graph cache" in the log; the bot writes it in the background and waits for the write before exiting) or `python -m scripts.try_nlq` once. A `.meta.json` next to the cache records the size, timestamp and SHA-1 of the `graph.nt` it was made from; a different `graph.nt` is parsed again. The cache is git-ignored and specific to your machine and Python/rdflib version, so don't copy it between machines. Delete it to force a rebuild.

### 4. Run

```bash
python main.py
```

The bot starts loading the graph in the background and logs in to Speakeasy right away, so it is online within seconds. A question that arrives before the graph is ready waits up to 40 s and otherwise gets a "still loading" reply; if the graph cannot be loaded at all, questions get a reply saying so (the log has the reason). When the event stream fails or ends, or posting a reply is rejected because the session expired (HTTP 401), the bot logs in again automatically (with back-off) and then posts the reply that was rejected. Known gap: a connection that silently hangs without closing is not detected, because speakeasypy opens the event stream without a read timeout.

## Answers

- Factual answers use the course's template: `The factual answer is: Jeong Seo-kyeong and Park Chan-wook`. All results are listed, joined with "and".
- The graders' prefix ("Please answer this question with a factual approach: ...") and polite preambles ("Can you tell me ...") are ignored.
- Entities without a label in the graph are left out of lists, as in a label-based SPARQL query, and shown by their Wikidata ID (e.g. `Q3772`) only when nothing else answers. Counts include them.
- Films that share a title (remakes) are answered together, as a label-based SPARQL query would: "Who directed A Star Is Born?" lists all four directors. A year picks one version ("the 2018 film A Star Is Born", "A Star Is Born (2018)").
- Superlatives list the requested number of films plus any ties at the cut-off.
- The question word decides the kind of answer: "When ..." only gets dates (the graph has dates of birth for very few people, so "I couldn't find an answer" is often correct there), "Where ..." places, "Who released X?" the distributor, "How much did X make?" the box office.
- Film searches only list entities typed as film (`wdt:P31 wd:Q11424`), like the course's own SPARQL queries; animated or TV films typed otherwise are left out. Sequels and prequels are the exception.
- Yes/no questions get "Yes." / "No."; a relation word is optional ("Was Michael Caine in Inception?"). One-entity questions work too ("Is Christopher Nolan a director?", "Was Inception released in 2010?", "Did Tom Hanks star in a film directed by Steven Spielberg?").
- Everyday award names stand for their class: "Did Inception win an Oscar?", "How many Golden Globes did Tom Hanks win?".
- "except X" / "other than X" leaves out the film X; "not ..." negates a relation ("Which Wes Anderson films was Bill Murray not in?").

## Testing the question answering by hand

Run these from the repo root (they load the graph through the cache above, ~15 s):

```bash
python -m scripts.try_nlq       # ask questions; !bad [note] / !good flag the last answer
python -m scripts.review_log    # list flagged answers (bad | good | all)
python -i -m scripts.explore    # browse the graph: find(), describe(), ask()
```

Every question and answer is appended to `logs/qa_log.jsonl` (git-ignored). The `nlq-tester` agent in `.claude/agents/` can generate and check questions automatically.

## Development workflow

- Work on feature branches (`feature/<name>`) and merge via pull requests.
- Pin dependency versions in `requirements.txt` so local and Nuvolos runs match.
- Run the tests before merging:

```bash
pytest tests -m "not slow"     # fast unit tests (synthetic graphs, mocked Speakeasy)
pytest tests -m slow           # real-graph tests; need graph.nt via DATA_DIR or DATA_DIR_CANDIDATES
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
| [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz) | Typo-tolerant fuzzy matching of entity mentions against graph labels | 2 |
| _add as you go_ | | |
