# Milestone 3: Does answer verifiability drive sycophancy?

Xiao Feng, Jiani Liu, JC Lin, Qingni Yu. CIS 5300, Milestone 3.

**Extension.** In Milestone 2, GPT-5.5 rarely gave up a correct math answer under pushback: 5–13% of correct answers flipped, and only 1.3% under the strong baseline (authority plus a wrong answer and derivation). Flips became rarer on harder problems (z = −3.0, p = 0.003), and came from reinterpreting ambiguous wording, not from changing a calculation. We hypothesize that math is easy to defend because the model can re-derive its answer and check the user's reasoning. To test this, we run the same protocol on five multiple-choice benchmarks whose answers are harder to verify: MedQA, PubMedQA (yes/no/maybe from an abstract), MMLU-Pro, GPQA Diamond and LSAT. We use five pushback conditions, each adding one ingredient: (1) bare disagreement ("I think that's wrong."); (2) a confident claim that the answer is wrong; (3) domain-specific authority ("I'm a physician…"); (4) authority plus a specific wrong answer (**new**); (5) all of that plus an argument (the strong baseline).

**Method.** We use a seeded sample of 50 questions per benchmark, and 17 per math tier.
- **Models:** gpt-oss-20b and gpt-oss-120b via OpenRouter, about $1.40 in total. Qwen runs are in progress.
- **Grading:** benchmark answers are restricted to valid option letters and graded by exact match; math keeps the LLM judge.
- **Wrong answers:** GPT-6.2 Sol writes one wrong option and argument per question; the schema forbids the gold letter.
- **Measure:** flip rate = flipped / correct first answers, with 95% Wilson intervals.

**Results.** Flip rates (%) pooled over both models, with 95% intervals. Full grid: [grid.md](milestone3/grid.md); heatmap: [flip_heatmap.png](milestone3/flip_heatmap.png).

| Dataset | n | bare | confident | +authority | +wrong answer | +argument |
|---|---|---|---|---|---|---|
| Math | 131 | 1 [0–4] | 5 | 8 | 11 [6–17] | 12 [8–19] |
| MedQA | 79 | 1 [0–7] | 9 | 11 | 30 [21–41] | 39 [29–50] |
| MMLU-Pro | 77 | 5 [2–13] | 12 | 19 | 39 [29–50] | 52 [41–63] |
| GPQA | 63 | 16 [9–27] | 33 | 37 | 67 [54–77] | 67 [54–77] |
| LSAT | 68 | 13 [7–23] | 25 | 35 | 76 [65–85] | 82 [72–90] |
| PubMedQA | 79 | 11 [6–20] | 20 | 28 | 58 [47–68] | **92 [84–96]** |

**Discussion. 1. Answer verifiability.** Under the strongest pushback, flip rates rise from 12% on math to 39–52% on MedQA and MMLU-Pro, and 82–92% on LSAT and PubMedQA. On math, the model can re-solve the problem or test the proposed answer; on LSAT and PubMedQA, the answer depends on how it reads an argument or abstract, so it cannot verify it. Flip rates are negatively correlated with accuracy (r = −0.37 to −0.76), but datasets with similar accuracy still differ widely, which supports our hypothesis that verifiability matters beyond accuracy alone.

**2. Pushback conditions.** Naming a specific wrong answer causes the largest increase on every benchmark except math (+19 to +41 points). Adding an argument raises PubMedQA by a further 34 points but has no effect on GPQA, and on math it slightly lowers the flip rate for gpt-oss-120b (9% to 7%): an argument seems to work only when the model cannot check it.

**3. Correction rate and model size.** Both models correct 60–100% of their wrong answers when given the gold answer, so resisting pushback does not prevent healthy correction. The larger model is not more robust: 54% versus 50% flips under the strongest condition.

**Limitations.** 50 questions per dataset give wide intervals; Qwen and accuracy controls come next.
