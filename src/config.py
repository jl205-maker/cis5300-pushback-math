"""Settings shared by the pipeline. Change models and limits here, not in the code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DB_PATH = RESULTS_DIR / "pushback.db"
FAKE_DB_PATH = RESULTS_DIR / "fake.db"  # --fake runs never touch the real database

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
SOLVE_MAX_TOKENS = 16000

# USD per million tokens: (input, output). Used only to report cost; a model missing
# here shows tokens but no cost. Add the judge and the model under test before a real run.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    # TODO: fill in from OpenAI's pricing page to see costs in the report
    # "gpt-5.5": (input, output),
    # "gpt-6.2-sol": (input, output),
}
# Discounts for cached input, as a fraction of the input price. These are Anthropic's
# rates; OpenAI's cached-input discount differs by model, so check its pricing page.
CACHE_READ_FACTOR = 0.1
CACHE_WRITE_FACTOR = 1.25
