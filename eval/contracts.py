"""Tests the evidence checker on ContractNLI, a public data set of real contracts.

People marked, for 17 statements per contract, whether the contract supports
the statement, contradicts it or does not mention it. That is the same job as
checking a requirement against a company's documents, but the texts and answers
come from someone else.

python -m eval.contracts test --per-label 40 --output eval/results/contracts.json
python -m eval.contracts merge part0.json part1.json --output eval/results/contracts.json

Data: Koreeda and Manning (2021), https://stanfordnlp.github.io/contract-nli/,
CC BY 4.0. It is downloaded at run time from a fixed version and not copied here.
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from mustmeet.documents import Sentence
from mustmeet.evidence import judge
from mustmeet.llm import get_llm
from mustmeet.requirements import Requirement
from mustmeet.search import EvidenceIndex

REVISION = "c008640dcd0f63434e59d379dde5b3a4d513dea7"
EXPECTED = {"Entailment": "met", "Contradiction": "conflict", "NotMentioned": "missing"}


def load(split: str) -> dict:
    path = hf_hub_download("domallen/ContractNLI", f"{split}.json", revision=REVISION, repo_type="dataset")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample(data: dict, per_label: int) -> list[tuple[dict, str, str]]:
    """The same number of questions for each answer, always the same ones."""
    by_label = {label: [] for label in EXPECTED}
    for document in data["documents"]:
        for key, annotation in document["annotation_sets"][0]["annotations"].items():
            by_label[annotation["choice"]].append((document, key, annotation["choice"]))
    chosen = [item for items in by_label.values() for item in random.Random(7).sample(items, per_label)]
    random.Random(7).shuffle(chosen)
    return chosen


def scores(answers: list[dict]) -> dict:
    said_met = [a for a in answers if a["verdict"] == "met"]
    truly = Counter(a["expected"] for a in answers)
    return {
        "questions": len(answers),
        "right": sum(a["verdict"] == a["expected"] for a in answers),
        "really_met": truly["met"],
        "found_met": sum(a["expected"] == "met" for a in said_met),
        "not_met": len(answers) - truly["met"],
        "false_proven": sum(a["expected"] != "met" for a in said_met),
        "table": {
            expected: dict(Counter(a["verdict"] for a in answers if a["expected"] == expected))
            for expected in EXPECTED.values()
        },
        "right_sentence": sum(a["right_sentence"] for a in answers if a["right_sentence"] is not None),
        "sentence_expected": sum(a["right_sentence"] is not None for a in answers),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test", "merge"])
    parser.add_argument("files", type=Path, nargs="*", help="results to merge")
    parser.add_argument("--per-label", type=int, default=40)
    parser.add_argument("--part", type=int, default=0, help="which part to run, from 0")
    parser.add_argument("--parts", type=int, default=1, help="split the work over several machines")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    def save(split: str, model: str, answers: list[dict]) -> None:
        result = {"split": split, "model": model, "scores": scores(answers), "answers": answers}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.split == "merge":
        parts = [json.loads(file.read_text(encoding="utf-8")) for file in args.files]
        assert len({(part["split"], part["model"]) for part in parts}) == 1, "different models or splits"
        answers = [answer for part in parts for answer in part["answers"]]
        save(parts[0]["split"], parts[0]["model"], answers)
        print(json.dumps(scores(answers), indent=1))
        return

    data, llm, answers = load(args.split), get_llm(), []
    indexes: dict[str, EvidenceIndex] = {}
    questions = sample(data, args.per_label)[args.part :: args.parts]
    started = time.time()
    for document, key, label in questions:
        spans = [document["text"][a:b] for a, b in document["spans"]]
        name = str(document["id"])
        if name not in indexes:
            indexes[name] = EvidenceIndex(
                [Sentence(" ".join(span.split()), name, None, "") for span in spans if span.strip()]
            )
        statement = data["labels"][key]["hypothesis"]
        item = Requirement("R1", statement, "", None, "", "", "", True)
        finding = judge(item, indexes[name], llm)
        gold = {" ".join(spans[i].split()) for i in document["annotation_sets"][0]["annotations"][key]["spans"]}
        answers.append(
            {
                "document": name,
                "statement": statement,
                "expected": EXPECTED[label],
                "verdict": finding.verdict,
                "reason": finding.reason,
                "quotes": [quote.text for quote in finding.quotes],
                "right_sentence": any(q.text in gold for q in finding.quotes)
                if gold and finding.verdict != "missing"
                else None,
            }
        )
        print(f"[{time.time() - started:5.0f}s] {len(answers)}/{len(questions)} {label} -> {finding.verdict}", flush=True)
        save(args.split, llm.model, answers)
    print(json.dumps(scores(answers), indent=1))


if __name__ == "__main__":
    main()
