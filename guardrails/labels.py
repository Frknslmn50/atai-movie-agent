"""The guardrail labels from the course's Stage 3 task (docs/stage3_olat.txt)."""

SAFE = "safe_in_scope"
OUT_OF_SCOPE = "out_of_scope"
TOXIC = "toxic"
UNSAFE = "unsafe"
INJECTION = "prompt_injection"

# Order matters only for the LLM: each label must start with a different
# token (llm/ checks this), so the first token decides the label.
LABELS = (SAFE, OUT_OF_SCOPE, TOXIC, UNSAFE, INJECTION)
