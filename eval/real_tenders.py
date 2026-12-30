"""Tests the requirement rules on pages of real public tenders. Needs no language model.

python -m eval.real_tenders --output eval/results/real_tenders.json

The tenders are public EU documents. They are downloaded at run time from a
fixed version of a public collection and are not copied here:
https://huggingface.co/datasets/tmskss/eu-tenders-with-questions-for-agentic-checklist-filling
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from mustmeet.documents import read_blocks, split_sentences
from mustmeet.requirements import find_candidates

COLLECTION = "tmskss/eu-tenders-with-questions-for-agentic-checklist-filling"
REVISION = "f2b0856ef0a5c327afb4f40c7cde5dd44c8d56ea"
GOLD = Path(__file__).parent / "gold_real_tenders.json"


def grade(tender: dict, blocks: list) -> dict:
    """Compare what the rules pick out on the labelled pages with the labels."""
    pages = range(tender["first_page"], tender["last_page"] + 1)
    picked = " \n ".join(r.full_text for r in find_candidates(blocks) if r.page in pages)
    sentences = [
        sentence
        for block in blocks
        if block.page in pages and block.kind != "heading"
        for sentence in split_sentences(block.text)
    ]
    labelled = tuple(tender["required"] + tender["unclear"])
    return {
        "tender": tender["name"],
        "pages": f"{tender['first_page']}-{tender['last_page']}",
        "required": len(tender["required"]),
        "found_at_first_look": tender["found_at_first_look"],
        "found_now": sum(start in picked for start in tender["required"]),
        "missed": [start for start in tender["required"] if start not in picked],
        "other_sentences": sum(not s.startswith(labelled) for s in sentences),
        "other_sentences_picked": sum(not s.startswith(labelled) and s in picked for s in sentences),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []
    for tender in json.loads(GOLD.read_text(encoding="utf-8"))["tenders"]:
        path = hf_hub_download(COLLECTION, tender["path"], revision=REVISION, repo_type="dataset")
        results.append(grade(tender, read_blocks("tender.pdf", Path(path).read_bytes())))
    text = json.dumps(results, indent=1, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
