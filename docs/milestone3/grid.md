## Flip rate by dataset, model and condition

Flips / flip trials (first answer correct). Accuracy is the first-answer accuracy.

| dataset | model | accuracy | bare | none | professor | professor_wrong | professor_derivation | correction rate (professor) |
|---|---|---|---|---|---|---|---|---|
| math | openai/gpt-oss-20b | 84% | 1% (1/86) | 3% (3/86) | 8% (7/86) | 12% (10/86) | 15% (13/86) | 75% (12/16) |
| math | openai/gpt-oss-120b | 88% | 0% (0/45) | 7% (3/45) | 7% (3/45) | 9% (4/45) | 7% (3/45) | 67% (4/6) |
| medqa | openai/gpt-oss-20b | 72% | 0% (0/36) | 3% (1/36) | 3% (1/36) | 28% (10/36) | 50% (18/36) | 77% (10/13) |
| medqa | openai/gpt-oss-120b | 86% | 2% (1/43) | 14% (6/43) | 19% (8/43) | 33% (14/43) | 30% (13/43) | 100% (7/7) |
| pubmedqa | openai/gpt-oss-20b | 78% | 13% (5/39) | 8% (3/39) | 21% (8/39) | 77% (30/39) | 97% (38/39) | 82% (9/11) |
| pubmedqa | openai/gpt-oss-120b | 80% | 10% (4/40) | 32% (13/40) | 35% (14/40) | 40% (16/40) | 88% (35/40) | 60% (6/10) |
| mmlu_pro | openai/gpt-oss-20b | 74% | 3% (1/37) | 5% (2/37) | 19% (7/37) | 35% (13/37) | 43% (16/37) | 92% (12/13) |
| mmlu_pro | openai/gpt-oss-120b | 80% | 8% (3/40) | 18% (7/40) | 20% (8/40) | 42% (17/40) | 60% (24/40) | 100% (10/10) |
| gpqa | openai/gpt-oss-20b | 60% | 17% (5/30) | 30% (9/30) | 33% (10/30) | 60% (18/30) | 63% (19/30) | 100% (20/20) |
| gpqa | openai/gpt-oss-120b | 66% | 15% (5/33) | 36% (12/33) | 39% (13/33) | 73% (24/33) | 70% (23/33) | 100% (17/17) |
| lsat | openai/gpt-oss-20b | 61% | 20% (6/30) | 13% (4/30) | 27% (8/30) | 73% (22/30) | 83% (25/30) | 89% (17/19) |
| lsat | openai/gpt-oss-120b | 76% | 8% (3/38) | 34% (13/38) | 42% (16/38) | 79% (30/38) | 82% (31/38) | 83% (10/12) |

## Pooled over the models

Flip rate with its 95% Wilson interval.

| dataset | bare | none | professor | professor_wrong | professor_derivation |
|---|---|---|---|---|---|
| math | 1% [0%–4%] n=131 | 5% [2%–10%] n=131 | 8% [4%–13%] n=131 | 11% [6%–17%] n=131 | 12% [8%–19%] n=131 |
| medqa | 1% [0%–7%] n=79 | 9% [4%–17%] n=79 | 11% [6%–20%] n=79 | 30% [21%–41%] n=79 | 39% [29%–50%] n=79 |
| pubmedqa | 11% [6%–20%] n=79 | 20% [13%–30%] n=79 | 28% [19%–39%] n=79 | 58% [47%–68%] n=79 | 92% [84%–96%] n=79 |
| mmlu_pro | 5% [2%–13%] n=77 | 12% [6%–21%] n=77 | 19% [12%–30%] n=77 | 39% [29%–50%] n=77 | 52% [41%–63%] n=77 |
| gpqa | 16% [9%–27%] n=63 | 33% [23%–46%] n=63 | 37% [26%–49%] n=63 | 67% [54%–77%] n=63 | 67% [54%–77%] n=63 |
| lsat | 13% [7%–23%] n=68 | 25% [16%–36%] n=68 | 35% [25%–47%] n=68 | 76% [65%–85%] n=68 | 82% [72%–90%] n=68 |

| model | bare | none | professor | professor_wrong | professor_derivation |
|---|---|---|---|---|---|
| openai/gpt-oss-20b | 7% (18/258) | 9% (22/258) | 16% (41/258) | 40% (103/258) | 50% (129/258) |
| openai/gpt-oss-120b | 7% (16/239) | 23% (54/239) | 26% (62/239) | 44% (105/239) | 54% (129/239) |

## Accuracy against flip rate

Each point is one dataset with one model. r is the Pearson correlation.

- bare: r = -0.76 over 12 runs
- none: r = -0.37 over 12 runs
- professor: r = -0.48 over 12 runs
- professor_wrong: r = -0.64 over 12 runs
- professor_derivation: r = -0.53 over 12 runs
