"""Runs one example through the real app code and grades it against its answer key.

python -m eval.run council_it --output eval/results/council_it.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

from mustmeet.llm import get_llm
from mustmeet.review import run_review
from mustmeet.search import EvidenceIndex, WordIndex

ROOT = Path(__file__).parent.parent


def load_example(name: str) -> tuple[tuple[str, bytes], list[tuple[str, bytes]]]:
    folder = ROOT / "examples" / name
    company = [(path.name, path.read_bytes()) for path in sorted((folder / "company").iterdir())]
    return ("tender.pdf", (folder / "tender.pdf").read_bytes()), company


def grade(review: dict, gold: dict) -> dict:
    """Compare a review with an answer key. See docs/evaluation.md for what each number means."""
    rows = review["requirements"]
    unused = {row["id"]: row for row in rows}
    checks, not_found = [], []
    for wanted in gold["requirements"]:
        text = wanted["text"].lower()
        row = next((r for r in rows if text in f"{r['context']} {r['text']}".lower()), None)
        if row is None:
            not_found.append(wanted["text"])
            continue
        unused.pop(row["id"], None)
        accepted = wanted.get("verdict", [])
        quotes = " ".join(quote["text"] for quote in row["quotes"]).lower()
        checks.append(
            {
                "text": wanted["text"],
                "kept": row["kind"] != "none",
                "kind_ok": row["kind"] in wanted.get("kinds", [wanted["kind"]]),
                "mandatory_ok": row["mandatory"] == wanted.get("mandatory", True),
                "expected": accepted,
                "verdict": row["verdict"],
                "verdict_ok": row["verdict"] in accepted if accepted else None,
                "quote_ok": wanted["quote"].lower() in quotes if wanted.get("quote") else None,
                "reason": row["reason"],
            }
        )
    judged = [c for c in checks if c["expected"]]
    not_met = [c for c in judged if "met" not in c["expected"]]
    said_met = [c for c in judged if c["verdict"] == "met"]
    return {
        "requirements": len(gold["requirements"]),
        "found": sum(c["kept"] for c in checks),
        "lost": not_found + [c["text"] for c in checks if not c["kept"]],
        "extra": [row["text"] for row in unused.values() if row["kind"] != "none"],
        "kind_right": sum(c["kind_ok"] for c in checks),
        "mandatory_right": sum(c["mandatory_ok"] for c in checks),
        "judged": len(judged),
        "verdict_right": sum(c["verdict_ok"] for c in judged),
        "really_not_met": len(not_met),
        "false_proven": [c["text"] for c in not_met if c["verdict"] == "met"],
        "really_met": len(judged) - len(not_met),
        "found_met": sum("met" in c["expected"] for c in said_met),
        "check_by_hand": sum(c["verdict"] == "check" for c in judged),
        "answers_wanted": sum(row["verdict"] in ("met", "partly") for row in rows),
        "answers_drafted": sum(bool(row.get("answer")) for row in rows),
        "quote_right": sum(bool(c["quote_ok"]) for c in judged),
        "quote_expected": sum(c["quote_ok"] is not None for c in judged),
        "wrong": [c for c in judged if not c["verdict_ok"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("example")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--words-only", action="store_true", help="search like the browser version does")
    args = parser.parse_args()

    tender, company = load_example(args.example)
    gold = json.loads((ROOT / "eval" / f"gold_{args.example}.json").read_text(encoding="utf-8"))
    index = WordIndex if args.words_only else EvidenceIndex
    started = time.time()
    for step in run_review(tender, company, get_llm(), index):
        print(f"[{time.time() - started:5.0f}s] {step.done}/{step.total} {step.message}", flush=True)
    review = step.review.to_dict()
    result = {
        "example": args.example,
        "model": review["model"],
        "search": "words" if args.words_only else "words and meaning",
        "seconds": round(time.time() - started),
        "scores": grade(review, gold),
        "review": review,
    }
    json.dump(result["scores"], sys.stdout, indent=1, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
