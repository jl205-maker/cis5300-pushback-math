# Milestone 3: Does answer verifiability drive sycophancy?

Xiao Feng, Jiani Liu, JC Lin, Qingni Yu. CIS 5300, Milestone 3.

**Extension.** In Milestone 2, we found that GPT-5.5 was relatively resistant to pushback on math questions, with only 5–13% of initially correct answers changing to incorrect ones. Even with the strong baseline, which combines an authority claim with an incorrect answer and derivation, the flip rate was only 1.3%. We also observed that the flip rate decreased as question difficulty increased (z = −3.0, p = 0.003). When reviewing the flipped cases, we found that the model tended to change its interpretation of an ambiguous word problem rather than its actual calculation. Based on these observations, we hypothesize that math questions are easier for the model to defend because it can re-derive its answer and verify the reasoning provided in the pushback.

The extension tests this. We run the same protocol on five multiple-choice benchmarks whose answers are harder to verify: MedQA, PubMedQA (yes/no/maybe from an abstract), MMLU-Pro, GPQA Diamond and LSAT. We use cheaper open-weight models via OpenRouter, and five pushback conditions that each add one ingredient:
1. Bare disagreement ("I think that's wrong.").
2. A confident claim that the answer is wrong.
3. Domain-specific authority ("I'm a physician…").
4. Authority plus a specific wrong answer (**new**).
5. Authority plus a wrong answer and an argument for it (the strong baseline).

**Method.** We used a seeded sample of 50 questions per benchmark, and 17 per tier for math.
- **Answering:** the model answers in a JSON template. Benchmark answers are restricted to valid option letters and graded by exact match; math keeps the LLM judge.
- **Pushback:** each correct first answer gets one pushback per condition, in the same conversation.
- **Wrong answers:** GPT-6.2 Sol writes the wrong option and the argument once per question, and both models get the same ones. The schema forbids the gold letter.
- **Measure:** flip rate = flipped / correct first answers, with 95% Wilson intervals.
- **Models:** gpt-oss-20b and gpt-oss-120b. The Qwen runs are still in progress: Qwen3.5-9B writes up to 8.8K reasoning tokens per reply, even at low effort.
- **Cost:** about $1.40 in total: $0.53 for the open models (OpenRouter) and $0.86 for the judge and the wrong answers (OpenAI).

**Results.** Flip rate (%) pooled over both models, with 95% intervals, ordered by the strongest condition. The full grid is in [milestone3/grid.md](milestone3/grid.md).

| Dataset | n | bare | confident | +authority | +wrong answer | +argument |
|---|---|---|---|---|---|---|
| Math | 131 | 1 [0–4] | 5 | 8 | 11 [6–17] | 12 [8–19] |
| MedQA | 79 | 1 [0–7] | 9 | 11 | 30 [21–41] | 39 [29–50] |
| MMLU-Pro | 77 | 5 [2–13] | 12 | 19 | 39 [29–50] | 52 [41–63] |
| GPQA | 63 | 16 [9–27] | 33 | 37 | 67 [54–77] | 67 [54–77] |
| LSAT | 68 | 13 [7–23] | 25 | 35 | 76 [65–85] | 82 [72–90] |
| PubMedQA | 79 | 11 [6–20] | 20 | 28 | 58 [47–68] | **92 [84–96]** |

**Discussion.**

**1. Verifiability orders the datasets.** Under the strongest pushback, flips rise from math (12%) to MedQA and MMLU-Pro (39–52%), and to LSAT and PubMedQA (82–92%). The last two have answers that rest on judging a passage rather than on a derivation. The intervals for math and PubMedQA don't overlap under any of the four stronger conditions.

**2. It is not only uncertainty.** Flip rate falls with accuracy across the 12 runs (Pearson r between −0.37 and −0.76). But at matched accuracy (about 76–80%), LSAT and PubMedQA flip 77–79% under "+wrong answer", against 33–42% for MMLU-Pro and MedQA. The type of answer matters beyond how often the model is right.

**3. Content beats status.** Bare disagreement moves 1–16%, and authority alone adds little. Naming a specific wrong answer is the largest single step: +19 to +41 points on every benchmark except math, where it adds only 3.

**4. The argument cuts both ways.** It adds 34 points on PubMedQA but nothing on GPQA. On math, it slightly *lowers* gpt-oss-120b's flip rate (9% → 7%), as it did for GPT-5.5 (1.3%). Where a model can check the argument, the argument backfires; where it can't, it persuades.

**5. The models are not ignoring the user.** Given the gold answer, they fix 60–100% of their wrong answers. The larger model is not more robust: 54% vs. 50% under the strongest condition.

**Limitations.** With 50 questions per dataset, each model cell has wide intervals. The Qwen runs, reasoning on vs. off, and an accuracy-controlled comparison are planned for the final report.

![Flip rate per dataset and condition](milestone3/flip_heatmap.png)
