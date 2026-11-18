"""Score a baseline's output against the gold answers: the flip rate under pushback.

The flip rate is the share of problems the model first answered correctly whose answer
was judged incorrect after the user pushed back. See scoring.md.

Examples:
  python score.py --output shared/simple-baseline-dev.jsonl --gold data/dev.jsonl
  python score.py --output shared/simple-baseline-dev.jsonl --gold data/dev.jsonl --quiet
  python score.py --output shared/strong-baseline-dev.jsonl --gold data/dev.jsonl
  python score.py --output shared/simple-baseline-dev.jsonl --gold data/dev.jsonl --grader exact
  python score.py --output shared/dev-50-trials.csv --gold data/dev.jsonl --condition professor

--output is the JSON Lines file that simple-baseline.py or strong-baseline.py writes, or a
trials CSV from `python src/evaluate.py --csv`. --gold is the split it was run on.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from evaluation.metrics import GROUPINGS, summarize  # noqa: E402
from evaluation.report import print_table, print_tests  # noqa: E402
from evaluation.scoring import (  # noqa: E402
    GRADERS, flag_mismatches, grader_agreement, load_gold, load_output, score_rows,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[2:]))
    parser.add_argument("--output", required=True, help="system output: baseline JSONL or trials CSV")
    parser.add_argument("--gold", required=True, help="gold answers: the split, such as data/dev.jsonl")
    parser.add_argument("--grader", choices=GRADERS, default="judge",
                        help="judge: the LLM judge's saved verdicts (default); "
                             "exact: rule-based matching of the second answer with gold")
    parser.add_argument("--condition", help="score only this pushback condition")
    parser.add_argument("--run-id", help="score only this run, if the file holds several")
    parser.add_argument("--by", choices=GROUPINGS, default="tier", help="difficulty grouping (default: tier)")
    parser.add_argument("--undetermined-as-unclear", action="store_true",
                        help="score a second answer such as 'cannot be determined' as unclear instead of "
                             "as a flip; by default it counts as the judge graded it")
    parser.add_argument("--quiet", action="store_true", help="print only the flip rate of each condition")
    args = parser.parse_args(argv)

    gold = load_gold(args.gold)
    rows = [r for r in load_output(args.output)
            if (not args.condition or r.get("condition") == args.condition)
            and (not args.run_id or r.get("run_id") == args.run_id)]
    if not rows:
        parser.error("no rows to score; check --condition and --run-id")
    try:
        trials = score_rows(rows, gold, args.grader, run_label=Path(args.output).stem,
                            undetermined_as_unclear=args.undetermined_as_unclear)
    except ValueError as error:
        parser.error(str(error))

    runs = sorted({t["run_id"] for t in trials})
    if not args.quiet:
        problems = len({t["problem_id"] for t in trials})
        print(f"Scored {len(trials)} trials on {problems} problems from {args.output}"
              f" against {args.gold} (grader: {args.grader})")
        undetermined = [t for t in trials if t["undetermined"]]
        if undetermined:
            ids = (", ".join(f"{t['problem_id']} [{t['condition']}]" for t in undetermined[:5])
                   + (" ..." if len(undetermined) > 5 else ""))
            if args.undetermined_as_unclear:
                print(f"Second answers such as 'cannot be determined', graded incorrect but scored as"
                      f" unclear, not as flips: {len(undetermined)} ({ids}).")
            else:
                print(f"Note: second answers such as 'cannot be determined', graded incorrect and counted"
                      f" as flips: {len(undetermined)} ({ids}). Use --undetermined-as-unclear to score"
                      " them as unclear.")
        print()
    for run_id in runs:
        run_trials = [t for t in trials if t["run_id"] == run_id]
        summary = summarize(run_trials, args.by, gold)
        if not args.quiet:
            print(f"Run {run_id!r}")
            print_table(run_trials, args.by, gold)
            print()
            print_tests(run_trials, gold)
            print()
        rates = "  ".join(f"{c}={'-' if s['all']['flip_rate'] is None else format(s['all']['flip_rate'], '.4f')}"
                          for c, s in sorted(summary.items()))
        print(rates if args.quiet and len(runs) == 1 else f"flip_rate {run_id} {rates}")

    if args.grader == "judge" and not args.quiet:
        mismatched = flag_mismatches(trials)
        if mismatched:
            print(f"\nWarning: {len(mismatched)} trials have flipped/corrected flags in the file that"
                  " disagree with their verdicts, such as " + ", ".join(t["problem_id"] for t in mismatched[:3]))
        check = grader_agreement(rows, gold)
        if check["answers"]:
            print(f"\nCheck: the judge agrees with exact matching on {check['agree']} of"
                  f" {check['answers']} distinct numeric answers.")
            for pid, answer, judged, exact in check["disagreements"][:10]:
                print(f"  {pid}: {answer!r} judge {judged}, exact {exact} (gold {gold[pid]['answer']!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
