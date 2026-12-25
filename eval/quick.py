"""Measures the quick check without AI on all five sample cases. Takes a few seconds.

python -m eval.quick --output eval/results/quick.json
"""

import argparse
import json
from pathlib import Path

from eval.run import ROOT, grade, load_example
from mustmeet.review import run_quick

CASES = ["council_it", "university_catering", "bank_security", "energy_grant", "supplier_code"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []
    for name in CASES:
        gold = json.loads((ROOT / "eval" / f"gold_{name}.json").read_text(encoding="utf-8"))
        review = run_quick(*load_example(name)).to_dict()
        scores = grade(review, gold)
        rows = {row["text"]: row for row in review["requirements"]}
        wrong = [row for row in scores["wrong"] if row["verdict"] == "conflict"]
        results.append(
            {
                "example": name,
                "requirements": scores["requirements"],
                "found": scores["found"],
                "kind_right": scores["kind_right"],
                "quote_right": scores["quote_right"],
                "quote_expected": scores["quote_expected"],
                "said_conflict": sum(row["verdict"] == "conflict" for row in rows.values()),
                "wrong_conflict": [row["text"] for row in wrong],
            }
        )
    text = json.dumps(results, indent=1, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
