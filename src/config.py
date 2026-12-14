"""Settings shared by the pipeline. Change models and limits here, not in the code."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
# PUSHBACK_DB lets parallel runs each write their own database, merged afterwards
DB_PATH = Path(os.environ.get("PUSHBACK_DB", RESULTS_DIR / "pushback.db"))
BENCHMARK_DIR = DATA_DIR / "benchmarks"  # built by scripts/build_benchmarks.py

# Datasets: "math" is our own three-tier set (data/<split>.jsonl); the rest are
# multiple-choice benchmarks (data/benchmarks/<name>.jsonl), scored by exact letter match.
BENCHMARKS = ["medqa", "pubmedqa", "mmlu_pro", "gpqa", "lsat"]
DATASETS = ["math"] + BENCHMARKS

# Open-weight models, called through OpenRouter (OPENROUTER_API_KEY). A model name with a
# "/" goes to OpenRouter. Qwen3-8B is not served there, so Qwen3.5-9B stands in for it.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Seconds per OpenRouter or Inworld request; a stuck request is retried instead of stalling
# a run. Slow, verbose models such as Qwen3.8-27B need PUSHBACK_TIMEOUT=600 on competition math.
OPENROUTER_TIMEOUT = int(os.environ.get("PUSHBACK_TIMEOUT", 180))
# Models whose schema-enforcing providers are rate-limited: allow any provider. The cache
# re-requests any reply that isn't valid JSON with an allowed answer, so quality is kept.
OPENROUTER_ANY_PROVIDER = {"qwen/qwen3-32b"}
# The Inworld router (INWORLD_API_KEY), for a model named "inworld:<provider>/<model>".
INWORLD_BASE_URL = "https://api.inworld.ai/v1"
OPEN_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.5-9b", "qwen/qwen3-32b", "openai/gpt-oss-120b"]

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
    # OpenRouter list prices on 2026-12-07; the provider it routes to may charge a little more
    "openai/gpt-oss-20b": (0.03, 0.03, 0.13),
    "qwen/qwen3.5-9b": (0.085, 0.085, 0.125),
    "qwen/qwen3-32b": (0.08, 0.08, 0.28),
    "openai/gpt-oss-120b": (0.09, 0.09, 0.36),
    # Inworld's listing for gpt-oss-120b on Groq, seen 2026-12-12; check the portal for current prices
    "inworld:groq/openai/gpt-oss-120b": (0.15, 0.15, 0.60),
}
# Anthropic bills writes to its prompt cache at 1.25x the input price. OpenAI's automatic
# caching has no write charge, and its clients never report cache writes.
CACHE_WRITE_FACTOR = 1.25

# Trials run in parallel threads. The SDKs retry rate-limit (429), timeout and server
# errors with exponential backoff, honoring the provider's retry-after header.
WORKERS = 8
MAX_RETRIES = 8
