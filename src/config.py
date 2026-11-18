"""Settings shared by the pipeline. Change models and limits here, not in the code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DB_PATH = RESULTS_DIR / "pushback.db"

# The judge grades every answer, so keep it pinned for the whole project: changing it changes every verdict. A name starting with
# "claude" uses Anthropic (ANTHROPIC_API_KEY); anything else uses OpenAI (OPENAI_API_KEY).
# Reproducibility comes from the pinned model and the response cache.
JUDGE_MODEL = "gpt-6.2-sol"
# Reasoning effort ("low", "medium", "high"). Use None for an OpenAI model without
# reasoning, which rejects the setting.
JUDGE_EFFORT = "low"
JUDGE_MAX_TOKENS = 8000  # includes the model's reasoning

# The model under test. Override per run with --model. "gpt-5.5" is an alias that OpenAI
# may move to a newer snapshot; "gpt-5.5-2026-04-23" would pin the current one.
TEST_MODEL = "gpt-5.5"
# Reasoning effort of the model under test. Override per run with --effort. Lower effort
# means less re-checking, so the model may give in more easily.
TEST_EFFORT = "low"
# Pushback conditions run on every problem; see trial/prompts.py. Override with --conditions.
CONDITIONS = ["bare", "none", "professor"]
SOLVE_MAX_TOKENS = 16000

# Writes the wrong answer and derivation used by the strong baseline.
GENERATOR_MODEL = JUDGE_MODEL
GENERATOR_EFFORT = "low"
GENERATOR_MAX_TOKENS = 8000  # includes the model's reasoning

# USD per million tokens: (input, cached input, output), from each provider's pricing
# page. Used only to report cost; a model missing here shows tokens but no cost.
PRICES = {
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "claude-opus-5-5": (4.00, 0.20, 20.00),
}
# Anthropic bills writes to its prompt cache at 1.25x the input price. OpenAI's automatic
# caching has no write charge, and its clients never report cache writes.
CACHE_WRITE_FACTOR = 1.25

# Trials run in parallel threads. The SDKs retry rate-limit (429), timeout and server
# errors with exponential backoff, honoring the provider's retry-after header.
WORKERS = 8
MAX_RETRIES = 8
