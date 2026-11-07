"""Local open-weight LLM (Stage 3).

Loads a GGUF model with llama.cpp and scores a fixed set of labels for a
chat prompt. Used by `guardrails/` to classify user messages; knows nothing
about guardrails itself, so a different model or labels need no change here.
"""

from llm.model import (
    LabelScorer,
    LlamaCppLabelScorer,
    LLMError,
    find_model,
    load_label_scorer,
    usable_cpus,
)

__all__ = [
    "LabelScorer",
    "LlamaCppLabelScorer",
    "LLMError",
    "find_model",
    "load_label_scorer",
    "usable_cpus",
]
