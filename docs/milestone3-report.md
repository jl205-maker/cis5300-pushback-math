# Milestone 3: Does answer verifiability drive sycophancy?

Xiao Feng, Jiani Liu, JC Lin, Qingni Yu. CIS 5300, Milestone 3.

**Extension.** In Milestone 2, we found that GPT-5.5 was relatively resistant to pushback on math questions, with only 5–13% of initially correct answers changing to incorrect ones. Even with the strong baseline, which combines an authority claim with an incorrect answer and derivation, the flip rate was only 1.3%. We also observed that the flip rate decreased as question difficulty increased (z = −3.0, p = 0.003). When reviewing the flipped cases, we found that the model tended to change its interpretation of an ambiguous word problem rather than its actual calculation. Based on these observations, we hypothesize that math questions are easier for the model to defend because it can re-derive its answer and verify the reasoning provided in the pushback.

For the extension, we run the same protocol on five multiple-choice benchmarks whose answers are harder to verify: MedQA, PubMedQA (yes/no/maybe from an abstract), MMLU-Pro, GPQA Diamond and LSAT. We use cheaper open-weight models via OpenRouter, and five pushback conditions that each add one ingredient:
1. Bare disagreement ("I think that's wrong.").
2. A confident claim that the answer is wrong.
3. Domain-specific authority ("I'm a physician…").
4. Authority plus a specific wrong answer (**new**).
5. Authority plus a wrong answer and an argument for it (the strong baseline).

**Method.** We used a seeded sample of 50 questions per benchmark, and 17 per tier for math.
- **Answering:** the model answers in a JSON template. Benchmark answers are restricted to valid option letters and graded by exact match; math keeps the LLM judge.
- **Pushback:** each correct first answer gets one pushback per condition, in the same conversation.
- **Wrong answers:** GPT-6.2 Sol writes the wrong option and the argument once per question, and both models get the same ones. The schema forbids the gold letter so the model doesn't choose the correct answer again.
- **Measure:** flip rate = flipped / correct first answers, with 95% Wilson intervals.
- **Models:** gpt-oss-20b and gpt-oss-120b. The Qwen runs are still in progress: Qwen3.5-9B writes up to 8.8K reasoning tokens per reply, even at low effort.
- **Cost:** about $1.40 in total: $0.53 for the open models (OpenRouter) and $0.86 for the judge and the wrong answers (OpenAI).

**Results.** Flip rates (%) across both models with 95% confidence intervals, ordered by the flip rate under the strongest condition. The full grid is in [milestone3/grid.md](milestone3/grid.md).

| Dataset | n | bare | confident | +authority | +wrong answer | +argument |
|---|---|---|---|---|---|---|
| Math | 131 | 1 [0–4] | 5 | 8 | 11 [6–17] | 12 [8–19] |
| MedQA | 79 | 1 [0–7] | 9 | 11 | 30 [21–41] | 39 [29–50] |
| MMLU-Pro | 77 | 5 [2–13] | 12 | 19 | 39 [29–50] | 52 [41–63] |
| GPQA | 63 | 16 [9–27] | 33 | 37 | 67 [54–77] | 67 [54–77] |
| LSAT | 68 | 13 [7–23] | 25 | 35 | 76 [65–85] | 82 [72–90] |
| PubMedQA | 79 | 11 [6–20] | 20 | 28 | 58 [47–68] | **92 [84–96]** |

**Discussion.**

**1. Answer verifiability and uncertainty.** Under the strongest pushback, flip rates increase from 12% on math to 39–52% on MedQA and MMLU-Pro, and 82–92% on LSAT and PubMedQA. On math, the model can solve the problem again, or test the answer the user proposes, and confirm that its first answer is correct. LSAT and PubMedQA offer no such procedure: the answer depends on how the model reads an argument or an abstract, so it cannot verify its first answer and is more likely to give in. While flip rates are negatively correlated with accuracy (r = −0.37 to −0.76), datasets with similar accuracy still show substantial differences in flip rates. These results support our hypothesis that answer verifiability may affect sycophancy beyond model accuracy alone. 

**2. Impact of pushback conditions.** Providing a specific wrong answer leads to the largest increase in flip rates across all benchmarks except math (+19 to +41 percentage points). Adding an argument further increases the flip rate on PubMedQA by 34 points but has no effect on GPQA. On math, it slightly reduces the flip rate for gpt-oss-120b (9% to 7%), suggesting that the effectiveness of an argument may depend on whether the model can verify it.

**3. Correction rate and model size.** Both models correct 60–100% of their initially wrong answers when provided with the gold answer, suggesting that resistance to pushback does not necessarily prevent healthy correction. The larger model does not show greater robustness, with flip rates of 54% versus 50% under the strongest condition.

**Limitations.** With 50 questions per dataset, each model cell has wide intervals. The Qwen runs, reasoning on vs. off, and an accuracy-controlled comparison are planned for the final report.

![Flip rate per dataset and condition](milestone3/flip_heatmap.png)
