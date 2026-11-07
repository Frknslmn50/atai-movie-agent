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

DEFAULT_CONTEXT_TOKENS = 2048
CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"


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
        n_ctx: int = DEFAULT_CONTEXT_TOKENS,
    ) -> None:
        import llama_cpp
        from llama_cpp import llama_chat_format

        self._llama_cpp = llama_cpp
        self.labels = tuple(labels)
        self.model_path = model_path
        threads = n_threads or usable_cpus()
        self._llm = llama_cpp.Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=threads,
            n_threads_batch=threads,
            verbose=False,
        )
        self._n_ctx = n_ctx
        self._lock = threading.Lock()

        first_tokens = [self._llm.tokenize(label.encode(), add_bos=False)[0] for label in self.labels]
        if len(set(first_tokens)) != len(first_tokens):
            pieces = [self._token_text(t) for t in first_tokens]
            raise ValueError(f"labels must start with different tokens, got {pieces}")
        self._first_tokens = first_tokens

        template = self._llm.metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError(f"{model_path} has no chat template")
        self._formatter = llama_chat_format.Jinja2ChatFormatter(
            template=template,
            eos_token=self._token_text(self._llm.token_eos()),
            bos_token=self._token_text(self._llm.token_bos()),
        )
        logger.info("Loaded LLM %s (%d threads)", os.path.basename(model_path), threads)

    def _token_text(self, token: int) -> str:
        if token < 0:
            return ""
        return self._llm.detokenize([token], special=True).decode("utf-8", errors="replace")

    def score(self, messages: Sequence[Message]) -> dict[str, float]:
        """Probability of each label (summing to 1), highest first.

        Raises:
            LLMError: if the prompt does not fit in the model's context.
        """
        prompt = self._formatter(messages=list(messages)).prompt
        tokens = self._llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        if len(tokens) >= self._n_ctx:
            raise LLMError(f"prompt has {len(tokens)} tokens, the context holds {self._n_ctx}")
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
            scores = [float(logits[token]) for token in self._first_tokens]
        return label_probabilities(self.labels, scores)


def load_label_scorer(
    model_path: str | None,
    labels: Sequence[str],
    warm_up_messages: Sequence[Message] | None = None,
    n_threads: int | None = None,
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
        scorer = LlamaCppLabelScorer(model_path, labels, n_threads=n_threads)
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
