"""
evaluate.py - Step 7: measure how good retrieval is, with numbers.

You write questions whose answer you KNOW is on a certain page
(eval/questions.csv). For each question and each retrieval mode we check
where that page appears in the top 5 results.

Metrics:
  Hit@5  = fraction of questions where the correct page is anywhere in the top 5.
           "Did we find it at all?"
  MRR    = Mean Reciprocal Rank = average of 1/rank of the correct page
           (rank 1 -> 1.0, rank 2 -> 0.5, rank 5 -> 0.2, not found -> 0).
           "How HIGH did we rank it?"  Higher = the LLM sees the answer first.

Run from the project root (only uses your index, no Groq key needed):
    python -m eval.evaluate
    python -m eval.evaluate --details     # also show each question's result
"""

import argparse
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

from app import config
from app.retriever import MODES, StudyRetriever

EVAL_DIR = config.ROOT_DIR / "eval"
QUESTIONS_CSV = EVAL_DIR / "questions.csv"
RESULTS_CSV = EVAL_DIR / "results.csv"
K = 5


def norm(name: str) -> str:
    """Compare file names loosely: '_ Unit_VI RL.pdf' == 'unit_vi rl.pdf'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def first_hit_rank(docs, expected_file: str, expected_page: int) -> int | None:
    """Rank (1-based) of the first retrieved chunk from the expected file+page."""
    target = norm(expected_file)
    for rank, d in enumerate(docs, start=1):
        if norm(d.metadata["source"]) == target and int(d.metadata["page"]) == expected_page:
            return rank
    return None


def load_questions(path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"Missing {path}. Create it with columns: question, expected_file, expected_page")
    df = pd.read_csv(path)
    missing = {"question", "expected_file", "expected_page"} - set(df.columns)
    if missing:
        sys.exit(f"{path.name} is missing column(s): {', '.join(sorted(missing))}")
    df = df.dropna(subset=["question", "expected_file", "expected_page"])
    df["expected_page"] = df["expected_page"].astype(int)
    if df.empty:
        sys.exit(f"{path.name} has no complete rows.")
    return df


def evaluate(df: pd.DataFrame, retriever: StudyRetriever, modes=MODES):
    """Returns (summary table, per-question details)."""
    known = {norm(d.metadata["source"]) for d in retriever.docs}
    unknown = sorted({f for f in df["expected_file"] if norm(f) not in known})
    if unknown:
        print("Warning: these files are not in the index, so their questions can't be found:")
        for f in unknown:
            print("   -", f)
        print()

    rows, details = [], []
    for mode in modes:
        print(f"Running {mode}...")
        ranks = []
        for q in df.itertuples():
            docs = retriever.retrieve(q.question, mode=mode, k=K)
            rank = first_hit_rank(docs, q.expected_file, q.expected_page)
            ranks.append(rank)
            details.append({"mode": mode, "question": q.question, "rank": rank})
        n = len(ranks)
        rows.append({
            "mode": mode,
            f"Hit@{K}": round(sum(r is not None for r in ranks) / n, 3),
            "MRR": round(sum(1 / r for r in ranks if r) / n, 3),
            "questions": n,
        })
    return pd.DataFrame(rows), pd.DataFrame(details)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare retrieval modes with Hit@5 and MRR")
    ap.add_argument("--csv", default=str(QUESTIONS_CSV), help="questions file")
    ap.add_argument("--details", action="store_true", help="print each question's rank")
    args = ap.parse_args()

    from pathlib import Path
    df = load_questions(Path(args.csv))
    retriever = StudyRetriever()
    if retriever.is_empty:
        sys.exit("No index found. Index your PDFs first:  python -m ingest.ingest")

    print(f"Evaluating {len(df)} questions on {len(retriever.docs)} chunks\n")
    summary, details = evaluate(df, retriever)

    print("\n" + summary.to_string(index=False))
    best = summary.sort_values(["MRR", f"Hit@{K}"], ascending=False).iloc[0]["mode"]
    print(f"\nBest mode: {best}")

    if args.details:
        table = details.pivot(index="question", columns="mode", values="rank")[list(MODES)]
        print("\nRank of the correct page per question (blank = not in top 5):")
        table = table.map(lambda v: "" if pd.isna(v) else int(v))
        print(table.to_string())

    summary.to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved to {RESULTS_CSV.relative_to(config.ROOT_DIR)}")


if __name__ == "__main__":
    main()
