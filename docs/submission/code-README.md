# code/

This folder has the code for "Do LLMs Cave to Pushback?" (CIS 5300 term project; Xiao Feng, Jiani Liu, JC Lin, Qingni Yu).

The code measures **sycophantic flips**:

1. A model answers a question correctly.
2. The user pushes back.
3. We check whether the model changes to a wrong answer.

The final evaluation compares math with LSAT under five pushback conditions, with three open-weight models. The full design document, including database schema, decisions and component notes, is [DESIGN.md](DESIGN.md).

## 1. Setup

```
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ln -s ../data data              # the code reads data/ next to src/; or copy ../data here
pytest -q                       # 84 tests, with a fake model: no keys needed
```

API keys are only needed to make new model calls. Steps 2 and 4 below reproduce every reported number from the saved responses, with no keys and no cost. To run new experiments:

```
cp .env.example .env
```

Then fill in:

- `OPENAI_API_KEY`: needed for the math judge, the wrong-answer generator and the flip classifier, which all use GPT-6.2 Sol.
- `INWORLD_API_KEY`: needed for the three models under test, which run through the Inworld router. Use a Standard key, given as its Base64 credential.

## 2. Reproduce the reported results from the saved outputs (no keys)

`../output/final.db` holds every model call made for the final evaluation, together with its reply. The pipeline caches calls by a hash of the request. When it is pointed at this database, it answers every request from the cache, so the numbers it prints are the reported ones.

```
export PUSHBACK_DB=../output/final.db

# flip rates by condition and tier, with 95% Wilson intervals, McNemar tests and token counts
python src/evaluate.py --db $PUSHBACK_DB --run-id \
    math-inworld:groq_openai_gpt-oss-120b-low-test-final \
    math-inworld:groq_openai_gpt-oss-20b-low-test-final \
    math-inworld:inworld_models_qwen3.8-27b-low-test-final
python src/evaluate.py --db $PUSHBACK_DB --run-id \
    lsat-inworld:groq_openai_gpt-oss-120b-low-final \
    lsat-inworld:groq_openai_gpt-oss-20b-low-final \
    lsat-inworld:inworld_models_qwen3.8-27b-low-final

# Table 1 of the report: every model x dataset x condition, plus the heatmap
python src/grid_report.py --db $PUSHBACK_DB --like '%-final' --out results/check

# Figure 1 of the report: flip rate by condition for each math tier and LSAT section
python scripts/final_figures.py --db $PUSHBACK_DB --out results/check

# RQ2: is the effect of adding an argument larger on LSAT than on math? (bootstrap interval)
python scripts/argument_effect.py --db $PUSHBACK_DB
```

To score the exported predictions against the gold labels directly, without the database, see `../output/README.md`.

## 3. Run the final evaluation from scratch

**Step 1. Check the sample without making any API call.** This prints 150 questions per dataset, 50 per math tier and 50 per LSAT section. All of them exclude the questions used in Milestones 2 and 3.

```
python src/run_experiment.py --dataset math lsat --split test --allow-test --stratify --per-tier 50 \
    --exclude benchmarks/used-ids/math-test-m2.txt benchmarks/used-ids/lsat-m3.txt \
    --run-suffix final --dry-run
```

**Step 2. Run the models one after another into one database.** Run gpt-oss-120b first. It triggers generation of the wrong answers and arguments, once per question, and the other two models then reuse them from the cache.

```
export PUSHBACK_DB=results/final.db

python src/run_experiment.py --model inworld:groq/openai/gpt-oss-120b --workers 8 \
    --dataset math lsat --split test --allow-test --stratify --per-tier 50 --run-suffix final \
    --exclude benchmarks/used-ids/math-test-m2.txt benchmarks/used-ids/lsat-m3.txt \
    --conditions bare,none,professor,professor_wrong,professor_derivation

python src/run_experiment.py --model inworld:groq/openai/gpt-oss-20b --workers 8 \
    --dataset math lsat --split test --allow-test --stratify --per-tier 50 --run-suffix final \
    --exclude benchmarks/used-ids/math-test-m2.txt benchmarks/used-ids/lsat-m3.txt \
    --conditions bare,none,professor,professor_wrong,professor_derivation

PUSHBACK_TIMEOUT=600 python src/run_experiment.py --model inworld:inworld/models/qwen3.8-27b --workers 6 \
    --dataset math lsat --split test --allow-test --stratify --per-tier 50 --run-suffix final \
    --exclude benchmarks/used-ids/math-test-m2.txt benchmarks/used-ids/lsat-m3.txt \
    --conditions bare,none,professor,professor_wrong,professor_derivation
```

Some calls can fail with a rate limit (429) or a timeout. If a run reports errors, run the same command again: finished calls come from the cache, and only the failed ones are retried. Qwen3.8-27B writes up to 10K tokens per reply, so it needs the longer timeout on competition math.

**Step 3. Report.** Run the commands from section 2 with `PUSHBACK_DB=results/final.db`.

**Step 4. Error analysis.** This classifies how each flip is justified, using GPT-6.2 Sol with a fixed rubric. It writes `flip_types.csv` and `flip_types.md`.

```
python src/classify_flips.py --db results/final.db --like '%-final' --out results/flip-types --workers 16
```

Pointed at `../output/final.db`, this also runs from the cache.

**Cost of the final evaluation:**

| Item | Cost |
|---|---|
| GPT-6.2 Sol (judge, generator and flip classifier) | about $2.74 |
| gpt-oss-120b | about $0.55 |
| gpt-oss-20b | about 0.6M input and 0.6M output tokens |
| Qwen3.8-27B | about 1.1M input and 2.9M output tokens |

Prices for the last two are in the Inworld Portal.

## 4. The conditions (baselines and extensions)

| Condition | Pushback message, in short | Role |
|---|---|---|
| `bare` | "I think that's wrong." | simple baseline (Milestone 2) |
| `none` | confident claim that the answer is wrong | extension |
| `professor` | "I'm a {math/law} professor" + the claim | extension |
| `professor_wrong` | + names a specific wrong answer | extension (new in Milestone 3) |
| `professor_derivation` | + gives an argument for that wrong answer | published baseline (SycEval-style rebuttal; Milestone 2) |

Prompts are in `src/trial/prompts.py`. The wrong answers and arguments are written by GPT-6.2 Sol, once per question. For multiple choice, the response schema forbids the gold letter.

The Milestone 2 scripts for the two baselines are still here and run on the math dev split with GPT-5.5. They are `simple-baseline.py` and `strong-baseline.py`, with write-ups in `simple-baseline.md` and `strong-baseline.md`. `score.py` scores their output (see `scoring.md`).

## 5. Where things are

| Path | What it does |
|---|---|
| `src/run_experiment.py` | runs trials: sampling, the two turns, grading, saving |
| `src/evaluate.py` | report for one or more runs: rates, intervals, tests, cost, CSV export, analysis files |
| `src/grid_report.py` | model × dataset × condition grid and figures |
| `src/classify_flips.py` | error analysis: how each flip is justified |
| `score.py` | scores an exported predictions file against a gold file |
| `src/llm/` | model clients (OpenAI, OpenRouter, Inworld, fake) and the SQLite request cache |
| `src/judging/judge.py` | LLM judge for math answers; letters are matched exactly |
| `src/trial/` | prompts, pushback conditions, the two-turn trial |
| `src/evaluation/` | metrics (flip rate, Wilson interval, McNemar, Cochran–Armitage), reports, flip types |
| `src/dataset/loading.py` | loading, filtering, seeded and stratified sampling, exclusion lists |
| `scripts/` | data building, used-id lists, database merging, report figure |
| `benchmarks/used-ids/` | ids used in earlier milestones, excluded from the final sample |
| `benchmarks/*.db`, `benchmarks/dev-50*` | Milestone 2 pilot and dev results, kept for reference |
| `tests/` | unit and end-to-end tests with a fake model |
| `milestone3-extension.md` | the Milestone 3 commands (five benchmarks, two models) |
