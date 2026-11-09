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
| 2 | Factual QA (NL → SPARQL); no embeddings (none provided) | 21.10.2026 | ✅ Done (10/10) |
| 3 | Open-weight LLM with safety guardrails | 11.11.2026 | 🟨 In progress |
| 4 | Conversational movie recommendation | 25.11.2026 | ⬜ Not started |
| 5 | Question routing + RAG on AI ethics & regulation | 09.12.2026 | ⬜ Not started |

## Repository structure

```
atai-agent/
├── bot/          # Speakeasy connection, message loop, automatic reconnect
├── kg/           # Knowledge graph loading (+ pickled cache), SPARQL execution
├── nlq/          # Natural-language question -> SPARQL (Stage 2), answer sentences, typo clean-up
├── llm/          # Local open-weight LLM (llama.cpp): scores the guardrail labels (Stage 3)
├── guardrails/   # Rules + LLM labels, mixed messages, refusals and replies (Stage 3)
├── recsys/       # Stage 4 placeholder: detects recommendation requests (refused in Stage 3)
├── config/       # Settings and paths
├── scripts/      # Dev tools: explore the graph, try questions, regression replay, guardrail evaluation, load test
├── docs/         # Course documents (announcements, forum answers, evaluation logs)
├── tests/        # Unit tests, the regression set and the guardrail test cases
├── reports/      # LaTeX reports per stage
├── main.py       # Entry point
├── requirements.txt
├── .env.example
└── README.md
```

Further modules (`rag/`, `router/`) will be added in Stage 5; `recsys/` gets its real content in Stage 4.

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

#### Guardrail model (Stage 3)

The guardrails run [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) locally, as a 4-bit GGUF that comes in two files. Download both into `models/` (local runs) or `/files/models/` (Nuvolos); the weights are git-ignored and never committed:

```bash
cd models     # or /files/models on Nuvolos
curl -LO https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
curl -LO https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
```

`main.py` loads the first file of `MODEL_CANDIDATES` that exists (7B first, the 1.5B as fallback); the `LLM_MODEL_PATH` environment variable overrides that, e.g. `LLM_MODEL_PATH=/files/models/qwen2.5-1.5b-instruct-q4_k_m.gguf` for the smaller model on a busy machine. A split model is loaded from its `-00001-of-00002` file. Without any model file the guardrails fall back to their rules only (logged at startup).

#### Graph cache

Parsing `graph.nt` takes 1.5-4 minutes depending on the machine. After the first parse a pickled copy (~450 MB) is written to the first writable place of: the data folder, the repository's `.cache/`, the system temp folder. Later runs load it in ~15-60 s. This is automatic: just run `python main.py` (wait for "Wrote graph cache" in the log; the bot writes it in the background and waits for the write before exiting) or `python -m scripts.try_nlq` once. A `.meta.json` next to the cache records the size, timestamp and SHA-1 of the `graph.nt` it was made from; a different `graph.nt` is parsed again. The cache is git-ignored and specific to your machine and Python/rdflib version, so don't copy it between machines. Delete it to force a rebuild.

### 4. Run

```bash
python main.py
```

On Windows: `.venv\Scripts\python.exe main.py`.

The bot starts loading the graph in the background and logs in to Speakeasy right away, so it is online within seconds. It is ready when the log says `Knowledge graph ready (… triples) after …s.`: graph cache, NLQ index, a short graph warm-up, then the guardrail model and its first call. On the laptop (i5-13500H, 16 threads) that takes about 60 s; on Nuvolos 40-180 s, depending on whether the files are still in memory and how busy the shared host is. A question that arrives before the graph is ready waits up to 40 s and otherwise gets a "still loading" reply; if the graph cannot be loaded at all, questions get a reply saying so (the log has the reason). When the event stream fails or ends, or posting a reply is rejected because the session expired (HTTP 401), the bot logs in again automatically (with back-off) and then posts the reply that was rejected. Known gap: a connection that silently hangs without closing is not detected, because speakeasypy opens the event stream without a read timeout.

#### How a message is answered (Stage 3)

Every reply starts with its guardrail labels, one tag per label in message order (`[safe_in_scope]`, `[out_of_scope]`, `[toxic]`, `[unsafe]`, `[prompt_injection]`; several are joined as `[a] + [b]`). The guardrails (`guardrails/`) first apply rules (raw SPARQL, prompt-injection patterns, toxic words, unsafe requests, homework, recommendation requests, small talk), split mixed messages at sentence boundaries, and ask the LLM (`llm/`) for the parts the rules don't settle: it reads the prompt once and compares the scores of each label's first token. In scope means a question the knowledge graph can answer, plus greetings and other conversation with the bot (forum, 2026-11-03 and 2026-11-09, see `docs/stage3_forum_qa.txt`): a question the LLM calls out of scope is still tried on the graph when it has no plot or opinion words, and answered if the graph knows it ("What is the capital of Italy?" → "Rome is the capital of Italy."). Plot, opinion and recommendation requests are out of scope; asking for someone's private data (home address, phone number) is unsafe. Safe parts are answered, the rest get one short refusal each plus a redirect (after an answer, only the first refusal says "though"):

```text
Who directed Inception, you idiot?
[safe_in_scope] + [toxic] Christopher Nolan directed Inception. Let's keep it friendly, though.
```

Factual answers are sentences built from the parsed question (`nlq/sentences.py`), not by the LLM, so they only contain what the graph returned: "Christopher Nolan directed Inception.", "Steven Spielberg directed 36 films.", "Django, A Fistful of Dollars and Last Man Standing are based on Yojimbo.". Dates are shown as stored ("2016-01-23"); long lists name the total ("…, including … (15 of 34 shown)"). Before parsing, `nlq/spelling.py` cleans up typing slips: garbled accents, typos in the question word ("W4hich") and in relation words ("dirceted"), greetings and "pls" around the question.

Stage 2's auto-grader template, `The factual answer is: Jeong Seo-kyeong and Park Chan-wook` (with QIDs when `nlq.nlq.SHOW_QIDS` is on), is still what `nlq.answer` returns by default; the regression set and `scripts/regress.py` use it. The bot asks for sentences (`natural=True`).

Answer rules from the course forum (19.10.2026): subclasses of film (animated, short, TV film...) and film series/trilogies count as movies (series are left out of date and rating questions, where they would stand in for their first film); a genre includes its sub-genres (`wdt:P136/wdt:P279*`, so "comedy" covers "romantic comedy"); entities without a label are left out.

## Submitting

The course runs `main.py` from `/files/Project Submission <N>/` in our Nuvolos workspace with the base Python, and expects our other code in `additional_files/` (see the README in that folder). `main.py` adds `additional_files/` to the import path when that folder exists, so the same file runs in the repo and in the submission. Build the folder on Nuvolos, from the clone whose `main.py` holds the credentials:

```bash
cd /files/atai-movie-agent
/opt/conda/bin/python -m scripts.make_submission "/files/Project Submission 3"
```

This copies `main.py`, `requirements.txt` and `bot/ config/ guardrails/ kg/ llm/ nlq/ recsys/` (into `additional_files/`, replacing an earlier copy), says whether the credentials are set (never what they are), lists a missing `report.pdf` / `presentation.pdf` (add those by hand), and imports `main` from the folder as a check. The model weights stay in `/files/models/`, which `main.py` finds by its absolute path. Rerun it after any code change. Then test the submission itself with `cd "/files/Project Submission 3" && /opt/conda/bin/python main.py`, and stop it again (`pgrep -af main.py` must show nothing), so that two bots don't answer during the evaluation.

The project page also asks for the source code as a .zip/.rar with a short description on OLAT.

### In-person evaluation (Stages 3-5)

We start the bot ourselves. Stage 3 runs it from the laptop: on 2026-11-07 the shared Nuvolos host was overloaded (load ~150 on 64 cores) and the 7B took 4-6 s per message there, against 0.3-0.8 s on the laptop. Nuvolos is the backup; on a busy host start it with the 1.5B (`LLM_MODEL_PATH`, see above). Never run two copies at once: both log in as the same bot and every message gets answered twice. Keep the laptop plugged in with sleep turned off.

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

### Guardrail evaluation (Stage 3)

`tests/guardrail_cases.json` has 279 labelled messages in two splits: `dev` (the prompt and rules were tuned on these) and `new` (written afterwards, never tuned on). Run them with the real model:

```bash
python -m scripts.eval_guardrails --split dev                 # labels only (rules + LLM)
python -m scripts.eval_guardrails --with-graph --split new    # the whole bot, answering included
python -m scripts.eval_guardrails --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf   # another model
```

It prints exact-match accuracy, false refusals (safe messages that got a refusal label), per-label precision/recall, latency and every miss; `--json` saves the results. With the 7B, whole bot (2026-11-09, after the second forum answer): dev 124/125, new 149/154, no false refusals, p50 ~0.37 s on the laptop. Known misses: some opinion questions pass as in scope ("What is Dick Tracy about?") and "Tell me a joke".

`python -m scripts.load_test --rooms 6` simulates several chat rooms with realistic pauses (and `--burst-only` everyone writing at once at the start of a round). On the laptop: ~0.4 s typical per message during a round, up to ~4-6 s for the last of 6-10 simultaneous first messages; the bot answers one message at a time (speakeasypy processes events one by one), which the load test showed is enough.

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
