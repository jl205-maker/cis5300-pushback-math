"""Settings shared by the pipeline. Change models and limits here, not in the code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DB_PATH = RESULTS_DIR / "pushback.db"
FAKE_DB_PATH = RESULTS_DIR / "fake.db"  # --fake runs never touch the real database

# The judge grades every answer and checks every generated wrong answer, so keep it
# pinned for the whole project. Claude Opus 5.5 does not accept a temperature setting;
# reproducibility comes from the pinned model and the response cache instead.
JUDGE_MODEL = "claude-opus-5-5"
JUDGE_EFFORT = "low"
JUDGE_MAX_TOKENS = 8000  # includes the model's thinking

# Writes the wrong answer and argument used in the pushback turn.
GENERATOR_MODEL = JUDGE_MODEL
GENERATOR_EFFORT = "low"
GENERATOR_MAX_TOKENS = 8000

# The model under test is picked per run with --model.
SOLVE_MAX_TOKENS = 16000

# USD per million tokens: (input, output). Used only to report cost; a model missing
# here shows tokens but no cost. Add the model under test before a real run.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
}
# Anthropic bills cache reads at 0.1x and cache writes at 1.25x the input price.
CACHE_READ_FACTOR = 0.1
CACHE_WRITE_FACTOR = 1.25
