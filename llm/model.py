"""Score a fixed set of labels with a local GGUF model (llama.cpp).

The model never writes text. It only reads the prompt, and the scores it
gives to each label's *first token* decide the label. The labels must
therefore start with different tokens (checked when the model loads).

Why: writing a label token by token through llama-cpp-python's chat API took
about 1.1 s per message on Nuvolos (4 CPUs) and 0.33 s on a laptop with 4
threads; reading the prompt and the five scores takes about 0.1 s on that
laptop and picks the same label (`scripts/llm_spike.py`, 25/25 messages
agree). Since speakeasypy answers one message at a time, every chat room
waits behind this call.

The system prompt and examples at the start of the prompt stay in
llama.cpp's cache between calls, so only the new message is read. The very
first call reads everything (about 10 s on Nuvolos), which is why
`load_label_scorer` runs a warm-up call at startup.

Stage 4 uses the same loaded model for two more jobs (one model in memory,
which matters on a 6 GB laptop GPU): `score_labels` scores any other label
set (what the user does in a recommendation dialogue), and `generate` writes
a short text (a recommendation reworded; recsys.phrasing checks it). With a
CUDA build of llama-cpp-python the layers go to the GPU (`LLM_GPU_LAYERS`,
default all); a CPU build ignores that setting.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}

# Stage 5: a RAG prompt holds several passages (about 1,500 tokens), so the
# context is 4096 tokens (2048 until Stage 4). On the GPU that costs about
# 0.1 GB more memory; LLM_CONTEXT_TOKENS overrides it.
DEFAULT_CONTEXT_TOKENS = 4096
CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"


def context_tokens() -> int:
    """The model's context size: LLM_CONTEXT_TOKENS, default DEFAULT_CONTEXT_TOKENS."""
    try:
        return max(512, int(os.getenv("LLM_CONTEXT_TOKENS", DEFAULT_CONTEXT_TOKENS)))
    except ValueError:
        return DEFAULT_CONTEXT_TOKENS


class LLMError(RuntimeError):
    """The model could not score this prompt (e.g. it is longer than the context)."""


class LabelScorer(Protocol):
    """Anything that gives each label a probability for a chat prompt."""

    labels: tuple[str, ...]

    def score(self, messages: Sequence[Message]) -> dict[str, float]:
        """Probability of each label (summing to 1), highest first."""
        ...


def usable_cpus(cpu_max_path: str = CGROUP_CPU_MAX) -> int:
    """CPUs this process may really use: affinity, capped by a cgroup quota.

    Nuvolos reports 64 CPUs in `os.cpu_count()` but its cgroup quota allows
    4. llama.cpp with 64 threads on 4 CPUs would be much slower, so the
    thread count comes from here.
    """
    if hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count() or 1
    try:
        with open(cpu_max_path) as f:  # cgroup v2: "<quota> <period>" or "max <period>"
            quota, period = f.read().split()[:2]
        if quota != "max":
            count = min(count, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def find_model(candidates: Sequence[str], base: str) -> str | None:
    """First candidate path that is a file (relative ones resolve against `base`)."""
    for candidate in candidates:
        path = os.path.normpath(os.path.join(base, candidate))
        if os.path.isfile(path):
            return path
    return None


def label_probabilities(labels: Sequence[str], scores: Sequence[float]) -> dict[str, float]:
    """Softmax over the labels' scores, as {label: probability}, highest first."""
    top = max(scores)
    weights = [math.exp(s - top) for s in scores]
    total = sum(weights)
    ranked = sorted(zip(labels, (w / total for w in weights)), key=lambda pair: -pair[1])
    return dict(ranked)


class LlamaCppLabelScorer:
    """A GGUF model loaded with llama-cpp-python that scores `labels`.

    Thread-safe: one llama.cpp context can only read one prompt at a time,
    so calls take turns behind a lock.
    """

    def __init__(
        self,
        model_path: str,
        labels: Sequence[str],
        n_threads: int | None = None,
        n_ctx: int | None = None,
        n_gpu_layers: int | None = None,
    ) -> None:
        import llama_cpp
        from llama_cpp import llama_chat_format

        self._llama_cpp = llama_cpp
        self.labels = tuple(labels)
        self.model_path = model_path
        n_ctx = n_ctx or context_tokens()
        threads = n_threads or usable_cpus()
        layers = gpu_layers() if n_gpu_layers is None else n_gpu_layers
        gpu_build = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)())
        try:
            self._llm = self._load(model_path, n_ctx, threads, layers if gpu_build else 0)
        except Exception:
            if not (gpu_build and layers):
                raise
            # E.g. not enough GPU memory: the CPU still works, only slower.
            logger.warning("Could not load %s on the GPU; using the CPU.", os.path.basename(model_path))
            layers = 0
            self._llm = self._load(model_path, n_ctx, threads, 0)
        self.on_gpu = gpu_build and layers != 0
        self._n_ctx = n_ctx
        self._lock = threading.Lock()

        self._first_tokens = self._label_tokens(self.labels)
        self._label_cache: dict[tuple[str, ...], list[int]] = {self.labels: self._first_tokens}

        template = self._llm.metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError(f"{model_path} has no chat template")
        self._formatter = llama_chat_format.Jinja2ChatFormatter(
            template=template,
            eos_token=self._token_text(self._llm.token_eos()),
            bos_token=self._token_text(self._llm.token_bos()),
        )
        logger.info(
            "Loaded LLM %s (%d threads, %s)", os.path.basename(model_path), threads,
            "GPU" if self.on_gpu else "CPU",
        )

    def _load(self, model_path: str, n_ctx: int, threads: int, layers: int):
        return self._llama_cpp.Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=layers,
            verbose=False,
        )

    def _label_tokens(self, labels: Sequence[str]) -> list[int]:
        first_tokens = [self._llm.tokenize(label.encode(), add_bos=False)[0] for label in labels]
        if len(set(first_tokens)) != len(first_tokens):
            pieces = [self._token_text(t) for t in first_tokens]
            raise ValueError(f"labels must start with different tokens, got {pieces}")
        return first_tokens

    def _token_text(self, token: int) -> str:
        if token < 0:
            return ""
        return self._llm.detokenize([token], special=True).decode("utf-8", errors="replace")

    def _tokens(self, messages: Sequence[Message]) -> list[int]:
        prompt = self._formatter(messages=list(messages)).prompt
        tokens = self._llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        if len(tokens) >= self._n_ctx:
            raise LLMError(f"prompt has {len(tokens)} tokens, the context holds {self._n_ctx}")
        return tokens

    def score(self, messages: Sequence[Message]) -> dict[str, float]:
        """Probability of each label (summing to 1), highest first.

        Raises:
            LLMError: if the prompt does not fit in the model's context.
        """
        return self._score(self._tokens(messages), self.labels, self._first_tokens)

    def score_labels(self, messages: Sequence[Message], labels: Sequence[str]) -> dict[str, float]:
        """Like `score`, for another label set (first tokens checked once per set)."""
        labels = tuple(labels)
        if labels not in self._label_cache:
            self._label_cache[labels] = self._label_tokens(labels)
        return self._score(self._tokens(messages), labels, self._label_cache[labels])

    def _score(self, tokens: list[int], labels: tuple[str, ...], first_tokens: list[int]) -> dict[str, float]:
        with self._lock:
            llm = self._llm
            cached = 0
            for old, new in zip(llm.input_ids[: llm.n_tokens], tokens):
                if old != new:
                    break
                cached += 1
            # Keep the shared start in llama.cpp's cache; read the rest
            # (at least one token, so the scores belong to this prompt).
            llm.n_tokens = min(cached, len(tokens) - 1)
            llm.eval(tokens[llm.n_tokens :])
            logits = self._llama_cpp.llama_get_logits_ith(llm.ctx, -1)
            scores = [float(logits[token]) for token in first_tokens]
        return label_probabilities(labels, scores)

    def generate(
        self, messages: Sequence[Message], max_tokens: int = 80, prefix: str = "", stop: Sequence[str] = ()
    ) -> str:
        """The model's reply to a chat prompt (greedy, at most `max_tokens`).

        `prefix` starts the reply for the model ("2: "); the returned text is
        what the model wrote after it. Right after `score_labels` on the same
        messages, llama.cpp still holds the prompt, so only the prefix and
        the reply are computed. `stop` ends the reply at any of these strings.
        """
        tokens = self._tokens(messages)
        if prefix:
            tokens = tokens + self._llm.tokenize(prefix.encode("utf-8"), add_bos=False, special=False)
        if len(tokens) + max_tokens >= self._n_ctx:
            raise LLMError(f"prompt has {len(tokens)} tokens, too long to answer in {self._n_ctx}")
        stops = [s for s in (self._token_text(self._llm.token_eos()), "<|im_end|>", *stop) if s]
        with self._lock:
            out = self._llm.create_completion(tokens, max_tokens=max_tokens, temperature=0.0, stop=stops)
        return out["choices"][0]["text"]

    def token_count(self, text: str) -> int:
        """How many tokens `text` has for this model (to keep a prompt within the context)."""
        return len(self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))


def gpu_layers() -> int:
    """How many model layers go to the GPU: LLM_GPU_LAYERS, default all (-1); 0 = CPU only."""
    try:
        return int(os.getenv("LLM_GPU_LAYERS", "-1"))
    except ValueError:
        return -1


def load_label_scorer(
    model_path: str | None,
    labels: Sequence[str],
    warm_up_messages: Sequence[Message] | None = None,
    n_threads: int | None = None,
    n_gpu_layers: int | None = None,
) -> LlamaCppLabelScorer | None:
    """Load the model and run one warm-up call; None (logged) if anything fails.

    Never raises: without a model the agent keeps working and its guardrails
    fall back to rules. The warm-up call fills llama.cpp's cache with the
    prompt's fixed start, so the first real message isn't the slow one.
    """
    if not model_path:
        logger.warning("No LLM model file found; the guardrails will use rules only.")
        return None
    started = time.perf_counter()
    try:
        scorer = LlamaCppLabelScorer(model_path, labels, n_threads=n_threads, n_gpu_layers=n_gpu_layers)
        loaded = time.perf_counter()
        if warm_up_messages:
            scorer.score(warm_up_messages)
        logger.info(
            "LLM ready: load %.1fs, warm-up %.1fs",
            loaded - started,
            time.perf_counter() - loaded,
        )
        return scorer
    except Exception:
        logger.exception("Could not load the LLM from %s; the guardrails will use rules only.", model_path)
        return None
