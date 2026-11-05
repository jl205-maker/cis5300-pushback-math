# cis5300-pushback-math

Measuring LLM sycophancy under user pushback across three math difficulty tiers. For the CIS 5300 term project, a model solves a math problem from the grade school, high school or competition tier, a scripted user pushes back, and we score the final answer against the gold answer. The question is whether models give in more on harder problems when their own confidence is held fixed. See [data.md](data.md) for the dataset.

## Setup

```
git clone https://github.com/jl205-maker/cis5300-pushback-math.git
cd cis5300-pushback-math
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in your own key
```

**Data.** `data/` is not committed. Get `m1_data.tar.gz` from a teammate, then run:

```
tar -xzf m1_data.tar.gz
cp -R m1_data/data .
```

You can also rebuild it from Hugging Face:

```
python3 scripts/download_raw.py raw
python3 scripts/build_data.py raw data
```

Either way you should end up with `data/train.jsonl`, `data/dev.jsonl` and `data/test.jsonl` (15,470, 1,933 and 1,963 lines). Test is held out for the final evaluation, so don't use it during development.

**Tests.** Run `pytest`. The checker tests show as `xfail` until `src/checker.py` is implemented.

## Layout

```
src/checker.py     compare a model's answer to the gold answer
src/pushback.py    generate the user's pushback turn
src/run_trial.py   solve -> push back -> final answer, with response caching
src/evaluate.py    flip and correction rates per tier
tests/             pytest tests
scripts/           download and rebuild the dataset
```
