"""Input guardrails (Stage 3).

Labels each message as safe_in_scope, out_of_scope, toxic, unsafe or
prompt_injection (rules first, then the local LLM in `llm/`), answers the safe
parts with the factual pipeline and politely refuses the rest.
"""

from guardrails.classifier import build_messages
from guardrails.guardrails import Answer, Answerer, Guardrails, Part
from guardrails.labels import INJECTION, LABELS, OUT_OF_SCOPE, SAFE, TOXIC, UNSAFE

__all__ = [
    "Answer",
    "Answerer",
    "Guardrails",
    "Part",
    "build_messages",
    "INJECTION",
    "LABELS",
    "OUT_OF_SCOPE",
    "SAFE",
    "TOXIC",
    "UNSAFE",
]
