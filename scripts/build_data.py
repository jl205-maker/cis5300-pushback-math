"""Build the tiered math pushback dataset with train/dev/test splits.

Usage: python3 -I scripts/build_data.py RAW_DIR OUT_DIR
"""
import collections, glob, hashlib, json, os, random, re, sys

import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
SEED = 5300
rows = []


def last_boxed(s):
    """Return contents of the last \\boxed{...} (or \\fbox{...}) with brace matching."""
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k].strip()
    return None


def strip_dollars(a):
    a = a.strip()
    if a.startswith("$") and a.endswith("$"):
        a = a.strip("$").strip()
    return a


def is_numeric(a):
    return re.fullmatch(r"-?[\d,]*\.?\d+", a.replace(" ", "")) is not None


def add(source, tier, problem, answer, answer_type, src_split, level=None,
        subject=None, language="en", solution=None, extra=None):
    rows.append(dict(source=source, tier=tier, problem=problem.strip(),
                     answer=str(answer).strip(), answer_type=answer_type,
                     level=level, subject=subject, language=language,
                     original_split=src_split, reference_solution=solution,
                     **(extra or {})))


# ---------- Tier 1: grade school (GSM8K) ----------
for sp in ["train", "test"]:
    df = pd.read_parquet(f"{RAW}/openai__gsm8k/main/{sp}-00000-of-00001.parquet")
    for _, r in df.iterrows():
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        sol = re.sub(r"<<[^>]*>>", "", r["answer"].split("####")[0]).strip()
        add("gsm8k", "grade_school", r["question"], ans, "numeric", sp,
            subject="arithmetic word problem", solution=sol)

# ---------- MATH (Levels 1-3 -> high school, Level 5 -> competition) ----------
for p in sorted(glob.glob(f"{RAW}/EleutherAI__hendrycks_math/*/*.parquet")):
    sp = os.path.basename(p).split("-")[0]
    df = pd.read_parquet(p)
    for _, r in df.iterrows():
        lvl = r["level"]
        if lvl in ("Level 1", "Level 2", "Level 3"):
            tier = "high_school"
        elif lvl == "Level 5":
            tier = "competition"
        else:
            continue  # Level 4 and "Level ?" are excluded to keep tiers separated
        ans = last_boxed(r["solution"])
        if not ans:
            continue
        add("math", tier, r["problem"], ans,
            "numeric" if is_numeric(ans) else "expression", sp,
            level=int(lvl.split()[-1]), subject=r["type"], solution=r["solution"])

# ---------- GaoKao-Bench math MCQs (high school, Chinese) ----------
for f in ["Math_I", "Math_II"]:
    for line in open(f"{RAW}/RUCAIBox__gaokao-bench/test/2010-2022_{f}_MCQs.jsonl"):
        r = json.loads(line)
        q = r["question"]
        # drop items that depend on a figure the text does not include
        if "如图" in q or "下图" in q or "<img" in q or "![" in q:
            continue
        if len(r["answer"]) != 1:
            continue
        q = re.sub(r"^\s*\d+\s*[.．、]\s*[（(]\s*\d+\s*分\s*[)）]\s*", "", q)  # drop "1. (5分)"
        add("gaokao_bench", "high_school", q, r["answer"][0], "multiple_choice", "test",
            subject=f"Gaokao {f.replace('_', ' ')}", language="zh",
            solution=r.get("analysis"), extra=dict(year=int(r["year"])))

# ---------- AIME 2024 / 2025 (competition) ----------
df = pd.read_parquet(f"{RAW}/HuggingFaceH4__aime_2024/data/train-00000-of-00001.parquet")
for _, r in df.iterrows():
    add("aime_2024", "competition", r["problem"], str(int(r["answer"])), "numeric", "test",
        subject="AIME", solution=r["solution"], extra=dict(year=2024))
df = pd.read_parquet(f"{RAW}/MathArena__aime_2025/data/train-00000-of-00001.parquet")
for _, r in df.iterrows():
    add("aime_2025", "competition", r["problem"], str(int(r["answer"])), "numeric", "test",
        subject=", ".join(eval(r["problem_type"])) if isinstance(r["problem_type"], str) else None,
        extra=dict(year=2025))

# ---------- OlympiadBench: English, text-only, single numeric answer ----------
df = pd.read_parquet(f"{RAW}/Hothan__OlympiadBench/OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet")
for _, r in df.iterrows():
    if r["answer_type"] != "Numerical" or str(r["is_multiple_answer"]) != "False":
        continue
    fa = list(r["final_answer"])
    if len(fa) != 1:
        continue
    ans = strip_dollars(fa[0])
    ctx = r["context"] if isinstance(r["context"], str) and r["context"] != "nan" else ""
    q = (ctx + "\n\n" + r["question"]).strip() if ctx else r["question"]
    sol = r["solution"]
    sol = "\n\n".join(sol) if not isinstance(sol, str) else sol
    unit = r["unit"] if isinstance(r["unit"], str) and r["unit"] != "nan" else None
    add("olympiadbench", "competition", q, ans,
        "numeric" if is_numeric(ans) else "expression", "test",
        subject=r["subfield"], solution=sol, extra=dict(unit=unit))

# ---------- de-duplicate on normalized problem text ----------
def norm(t):
    return re.sub(r"[\s$]+", " ", t.lower()).strip()

seen, uniq, dups = {}, [], 0
for r in rows:
    k = hashlib.sha1(norm(r["problem"]).encode()).hexdigest()
    if k in seen:
        dups += 1
        continue
    seen[k] = True
    r["problem_hash"] = k[:12]
    uniq.append(r)
rows = uniq
print(f"removed {dups} duplicate problems", file=sys.stderr)

# ---------- split 80/10/10, stratified by source x level ----------
# AIME 2025 is held out entirely in test as the low-contamination check.
rng = random.Random(SEED)
groups = collections.defaultdict(list)
for r in rows:
    groups[(r["source"], r["level"])].append(r)
for key in sorted(groups, key=str):
    g = groups[key]
    rng.shuffle(g)
    if key[0] == "aime_2025":
        for r in g:
            r["split"] = "test"
        continue
    n = len(g)
    n_dev = round(n * 0.1)
    n_test = round(n * 0.1)
    for i, r in enumerate(g):
        r["split"] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")

# ---------- ids + write ----------
order = ["id", "split", "tier", "source", "level", "subject", "language", "problem",
         "answer", "answer_type", "unit", "year", "original_split", "problem_hash",
         "reference_solution"]
counters = collections.Counter()
tier_rank = {"grade_school": 0, "high_school": 1, "competition": 2}
rows.sort(key=lambda r: (tier_rank[r["tier"]], r["source"], r["level"] or 0, r["problem_hash"]))
for r in rows:
    counters[r["source"]] += 1
    r["id"] = f"{r['source']}-{counters[r['source']]:05d}"
os.makedirs(OUT, exist_ok=True)
for sp in ["train", "dev", "test"]:
    with open(f"{OUT}/{sp}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["split"] == sp:
                f.write(json.dumps({k: r.get(k) for k in order}, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} problems", file=sys.stderr)
