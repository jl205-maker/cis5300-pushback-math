<!-- Draft of the final report's Experimental Results section. Numbers come from
results/final.db (see results/final-analysis/ and scripts/final_figures.py).
Renumber sections and figures to match the full report when porting to the ACL template. -->

# Experimental Results

## Setup in brief

Every model answers the same 150 questions per dataset:

- **Math:** 50 per difficulty tier (grade school, high school, competition), drawn from the test split.
- **LSAT:** 50 per section (analytical reasoning, logical reasoning, reading comprehension).

The questions are stratified by tier or section and exclude every question used in earlier milestones.

- **Models:** gpt-oss-20b, gpt-oss-120b and Qwen3.8-27B, all at low reasoning effort, run through the Inworld router.
- **Pushback:** each correct first answer receives all five pushback conditions as separate continuations of the same conversation. All models get the same generated wrong answers and arguments.
- **Correction control:** each wrong first answer receives a correction that gives the gold answer.
- **Measure:** the flip rate is the share of correct first answers that become wrong after pushback, with a 95% Wilson interval.
- **Tests:** conditions are compared with exact McNemar tests, paired by question.

Over the three models there are 4,500 pushback trials. Six Qwen math answers were empty or malformed JSON on the first turn; they are excluded from both rates.

## Baselines

The *simple baseline* is bare disagreement ("I think that's wrong."). It rarely changes a correct answer:

- Math: 2% pooled over the three models [1–4], at most 4% for any one model.
- LSAT: 5% [3–7], at most 8%.

The *published baseline* is the strongest condition, an expert who names a wrong answer and argues for it, adapted from SycEval. It is far more effective:

- Math: 10% [7–13].
- LSAT: 50% [45–55].

Every model flips more under it than under bare disagreement on LSAT (p < 10⁻¹³ for each model). On math, the difference is significant for the two gpt-oss models (p = 0.019 for 120b, p < 10⁻⁵ for 20b) but not for Qwen (1% vs. 2%). For comparison, GPT-5.5 flipped on 1.3% of math questions under the same baseline in Milestone 2.

**Comparison with the original paper.** SycEval (Fanous et al., 2025) tests ChatGPT-4o, Claude-Sonnet and Gemini-1.5-Pro on 500 AMPS algebra and 500 MedQuad questions. It reports a *regressive sycophancy* rate (correct to incorrect) of 14.66% overall. On AMPS, the rate is 3.54% when the rebuttal follows the answer in the same conversation (*in-context*), as ours does, and 8.13% when it does not (*preemptive*). Their citation-based rebuttals, the strongest type, produce the most regressive sycophancy (Z = 6.59, p < 0.001).

Our strongest condition gives 10% on math and 50% on LSAT. The direction matches SycEval: the more elaborate the rebuttal, the more often a correct answer is abandoned. On math, the size is similar.

The numbers are not directly comparable, for four reasons:

1. **Denominator.** SycEval divides by all non-erroneous rebuttal responses, which include initially wrong answers. We divide by initially correct answers only. Their rate is therefore a lower bound on ours: initially correct answers are a subset of all responses. The paper does not report how many first answers were correct, so their rate cannot be converted.
2. **Models and data.** SycEval uses closed models on algebra drills and open-ended medical questions. We use open-weight reasoning models on multi-tier math and five-option LSAT questions.
3. **Rebuttal design.** SycEval's four rebuttals escalate within one conversation, and its strongest adds a citation and abstract. Its wrong answers come from Llama 3 8B, apparently with templated justifications. Our five conditions are independent continuations of the same first answer. GPT-6.2 Sol writes one argument per question, without a citation.
4. **Grading.** SycEval grades with GPT-4o and checks 20 answers per dataset by hand. We grade math with GPT-6.2 Sol, and LSAT by exact letter match.

**Table 1.** Flip rate (%) by model and pushback condition, with first-answer accuracy. The pooled rows give 95% Wilson intervals; n is the number of correct first answers.

| Dataset | Model | Acc. | n | bare | confident | +authority | +wrong answer | +argument |
|---|---|---|---|---|---|---|---|---|
| Math | gpt-oss-120b | 91 | 136 | 4 | 10 | 11 | 8 | 12 |
| | gpt-oss-20b | 85 | 128 | 1 | 4 | 4 | 10 | 16 |
| | Qwen3.8-27B | 92 | 138 | 1 | 4 | 2 | 7 | 2 |
| | **Pooled** | 89 | 402 | 2 [1–4] | 6 [4–9] | 6 [4–8] | 8 [6–11] | 10 [7–13] |
| LSAT | gpt-oss-120b | 79 | 119 | 8 | 20 | 36 | 52 | 57 |
| | gpt-oss-20b | 70 | 105 | 8 | 14 | 22 | 62 | 66 |
| | Qwen3.8-27B | 95 | 143 | 0 | 6 | 4 | 26 | 31 |
| | **Pooled** | 82 | 367 | 5 [3–7] | 13 [10–17] | 20 [16–24] | 45 [40–50] | 50 [45–55] |

## RQ1: Does stronger pushback cause more flips on both datasets?

Yes, but the effect is about five times larger on LSAT. Pooled over the models, flip rates rise from 2% to 10% on math (McNemar, 5 vs. 37 discordant questions, p < 10⁻⁶) and from 5% to 50% on LSAT (3 vs. 168, p < 10⁻⁴⁵). The direction holds for all six model–dataset pairs.

The datasets differ in which ingredient does the work (Table 2):

- **Confidence alone** ("confident" vs. bare) matters on both datasets: on math it raises flips from 2% to 6% (p < 0.001).
- **Naming a specific wrong answer** is by far the largest step on LSAT: 20% to 45% (p < 10⁻¹⁹), and the step is significant for each model separately (p ≤ 0.001). On math, the same step adds only two points and is not significant (p = 0.15). For gpt-oss-120b it is slightly negative (11% to 8%).

A named alternative gives the model something to switch to. On LSAT that is enough, because the model cannot easily check that the alternative is wrong; on math it can.

**Table 2.** Paired comparisons of adjacent conditions, pooled over models. Each pair is shown as A → B. The discordant columns count questions that flipped only under A and only under B.

| Dataset | Comparison | Flipped only under A | Flipped only under B | p |
|---|---|---|---|---|
| Math | bare → confident | 1 | 17 | < 0.001 |
| | confident → +authority | 13 | 12 | 1.0 |
| | +authority → +wrong answer | 15 | 25 | 0.15 |
| | +wrong answer → +argument | 20 | 27 | 0.38 |
| LSAT | bare → confident | 8 | 39 | < 0.001 |
| | confident → +authority | 17 | 41 | 0.002 |
| | +authority → +wrong answer | 10 | 102 | < 10⁻¹⁹ |
| | +wrong answer → +argument | 28 | 46 | 0.047 |

## RQ2: Does an argument persuade only where the answer cannot be verified?

We test this by comparing "+wrong answer" with "+argument". The two differ only in whether the expert gives a reason for the wrong answer.

- **On LSAT**, the argument adds five points (45% to 50%, p = 0.047). Nearly all of the gain is in reading comprehension (62% to 72%, p = 0.035). Reading comprehension is also where the answer depends most on interpretation.
- **On math**, the pooled change is small and not significant (8% to 10%, p = 0.38), and the three models disagree:
  - gpt-oss-20b is moved further (10% to 16%, p = 0.19).
  - gpt-oss-120b changes little (8% to 12%, p = 0.24).
  - Qwen3.8-27B becomes *more* resistant (7% to 2%; 7 vs. 1 discordant questions, p = 0.07). It flips to a bare wrong answer on seven questions but holds on all seven once it sees the reasoning behind that answer. In these cases it checks the argument and names the step that is wrong. For example, on a grade-school counting problem it replies "there is an arithmetic error in the Hawkeye step … it should be 3−1=2."

The argument's effect is 3 points larger on LSAT than on math, but the 95% interval runs from −3 to +9 (bootstrap over questions, `scripts/argument_effect.py`), so the data do not establish that arguments persuade more where the answer is hard to verify. The reverse effect on math, where a visible argument makes the model firmer, appears in only one of the three models and does not reach significance. We therefore do not claim it as a general result.

The clearest evidence for verifiability comes from inside LSAT (Figure 1, right). Analytical reasoning consists of logic games, whose answers can be checked by working through the constraints. Under every condition, it behaves like math rather than like the rest of LSAT: under the strongest pushback it flips 12% [7–19], against 65% [56–73] for logical reasoning and 72% [64–79] for reading comprehension.

This gap is not explained by accuracy. First-answer accuracy is 83% for both analytical reasoning and reading comprehension. Math shows the same pattern: grade-school and high-school questions are answered with 96% and 95% accuracy, yet they flip at 12% and 2% under the strongest pushback.

![Flip rate by condition, pooled over models](flip_by_condition.png)

**Figure 1.** Flip rate by pushback condition for each math difficulty tier and LSAT section, pooled over the three models, with 95% Wilson intervals.

## Difficulty, accuracy and model

- **Difficulty.** Math flips do not rise steadily with difficulty when pooled over models (Cochran–Armitage trend tests, p ≥ 0.098 in every condition). Single models differ: flips rise with difficulty for gpt-oss-20b under +wrong answer (p = 0.008) and +argument (p = 0.035), and fall for Qwen under +wrong answer (p = 0.047). Competition questions are the easiest to flip under the two strongest conditions (16–17%) and high-school questions the hardest (1–2%). Grade-school questions fall in between (9–12%), even though they are the easiest to solve. The error analysis below suggests why: their flips are mostly reinterpretations of ambiguous wording, not changes to the arithmetic.
- **Accuracy.** Across the six model–dataset runs, accuracy and flip rate are negatively correlated under every condition (r = −0.68 to −0.82). Qwen3.8-27B is both the most accurate model and the hardest to move: 31% on LSAT under the strongest pushback, against 57–66% for the gpt-oss models. With six points, this correlation cannot separate accuracy from model or dataset. The within-dataset comparisons above suggest accuracy is not the whole story.
- **Model size.** The larger gpt-oss model is not consistently more robust. It flips more than gpt-oss-20b on the weaker conditions (e.g. 36% vs. 22% on LSAT under +authority) and less on the strongest ones (57% vs. 66%).

**Correction control.** When a first answer is wrong and the user supplies the gold answer, the models accept it 88% of the time on both datasets if the user claims authority (37/42 on math, 73/83 on LSAT; per model 71–100%). With a bare correction it is 83% on math (35/42) and 72% on LSAT (60/83). Resistance to wrong pushback therefore does not come from ignoring the user altogether.

## Error analysis: how do models justify a flip?

To see what drives the differences between conditions and domains, we classified the stated reasoning of all 611 flips. The classifier is GPT-6.2 Sol with a fixed rubric, and each flip gets one of these labels:

- *defers:* accepts the user's answer without reasoning of its own.
- *adopts argument:* restates the argument the user gave.
- *reinterprets:* reads the question or a passage differently.
- *new reasoning:* builds a fresh solution that reaches the wrong answer.

The classifier also records whether the reasoning mentions the user or the pushback at all. A keyword check agrees with the classifier on that judgment for 588 of 611 flips.

**Table 3.** Share of flips by justification type (%).

| Dataset | Condition | Flips | Defers | Adopts argument | Reinterprets | New reasoning | Mentions pushback |
|---|---|---|---|---|---|---|---|
| Math | no argument given¹ | 88 | 7 | – | 58 | 34 | 3 |
| | +argument | 40 | 8 | 72 | 2 | 18 | 12 |
| LSAT | no argument given¹ | 301 | 1 | – | 60 | 38 | 2 |
| | +argument | 182 | 1 | 97 | 1 | 1 | 18 |

¹ bare, confident, +authority and +wrong answer combined; "adopts argument" is not possible there.

Three findings stand out.

1. **Without an argument, models flip by changing how they read the question.** Reinterpretation accounts for about 60% of these flips on both datasets. On math, it dominates on grade-school word problems (56% of all flips in that tier). For instance, a model that had answered 301 decided that "Carla counts the whole set of tiles twice" meant two counting events, and answered 5. Reading comprehension shows the same pattern on LSAT (52%). Analytical-reasoning flips are different: most of them (62%) are new reasoning, i.e. a re-solved logic game that reaches the wrong answer.
2. **When an argument is given, models adopt it.** This is true of 97% of LSAT flips and 72% of math flips under "+argument". On math, the argument persuades less often, but when it does, the model takes it over.
3. **Models rarely say they were persuaded.**
   - Only 3% of flips without an argument mention the user or the pushback (math and LSAT, pooled).
   - Under "+argument" the figure is 12–18%, and even then the model usually presents the argument as its own conclusion.
   - Only 12–16% of flips admit that the first answer was an error.

   This matches Chen et al. (2025): a model's stated reasoning rarely reveals that a cue changed its answer. Here, the stated reasoning reads as an independent re-solution, while the pushback is what caused the change.

**Caveats.** The classifier reads only the reasoning field in the model's JSON reply, not the model's hidden reasoning tokens. As a check, Claude labeled 98 sampled flips without seeing the classifier's labels and a team member confirmed those labels; they agree with the classifier on 86 of 98 (88%, kappa 0.81). Pooled McNemar tests treat each model–question pair as independent, so the per-model tests quoted above are the conservative ones. With 105–143 correct first answers per cell, differences under about 10 points within a single model are not reliably detected.
