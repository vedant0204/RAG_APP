"""Measure search quality and answer quality on a fixed set of questions.

    python eval/run.py                      search only (no language model)
    python eval/run.py --answers            also ask the language model
    python eval/run.py --questions tuning   use the tuning questions instead
    python eval/run.py --code ../old_copy   measure another copy of the app

Search: is the chunk containing the answer in the results, and is it first?
Answers: an answer counts as correct if it contains the expected facts. For
questions the documents cannot answer, the only correct reply is to say so.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

FOLDER = Path(__file__).parent

REFUSAL = re.compile(
    r"\b(I don't know|I do not know|couldn't find|could not find|cannot answer|can't answer|"
    r"unable to answer|no information|(does|do|is|are)(n't| not) "
    r"(specif|mention|provid|contain|state|say|indicat|includ|given|explicitly|discuss|have))",
    re.IGNORECASE,
)


def normalise(text):
    return " ".join(text.replace("’", "'").split())


def is_correct(question, reply):
    sentences = re.split(r"(?<=[.!?])\s+", normalise(reply))
    answered = " ".join(text for text in sentences if not REFUSAL.search(text))
    if not question.get("answerable", True):
        return bool(REFUSAL.search(normalise(reply)))
    # Small models sometimes answer and then add "the context does not say more".
    # Only the sentences that are not refusals are searched for the facts.
    return all(re.search(pattern, answered, re.IGNORECASE) for pattern in question["answer"])


def evidence_rank(question, chunks):
    """Position (from 1) of the first chunk that contains the answer, or None."""
    for rank, chunk in enumerate(chunks, 1):
        if (
            chunk.metadata["source"] == question["file"]
            and chunk.metadata.get("page") == question.get("page")
            and normalise(question["evidence"]) in normalise(chunk.page_content)
        ):
            return rank
    return None


def measure_search(questions, search):
    answerable = [q for q in questions if q.get("answerable", True)]
    ranks = {q["id"]: evidence_rank(q, search(q["question"])) for q in answerable}
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    return {
        "answerable": len(answerable),
        "found": sum(rank is not None for rank in ranks.values()),
        "found_first": sum(rank == 1 for rank in ranks.values()),
        "mean_reciprocal_rank": round(sum(1 / r for r in ranks.values() if r) / len(ranks), 3),
        "unanswerable": len(unanswerable),
        "stopped_before_model": sum(not search(q["question"]) for q in unanswerable),
        "not_first": {id: rank for id, rank in ranks.items() if rank != 1},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--questions", choices=["test", "tuning"], default="test")
    parser.add_argument("--code", default=str(FOLDER.parent))
    parser.add_argument("--prompt", help="try the prompt in this file (from eval/prompts)")
    parser.add_argument("--output", help="write the results to this JSON file")
    args = parser.parse_args()

    sys.path.insert(0, args.code)
    import rag_logic
    from llm import get_llm

    if args.prompt:
        rag_logic.PROMPT = Path(args.prompt).read_text().strip()
    name = "questions.json" if args.questions == "test" else "tuning_questions.json"
    questions = json.loads((FOLDER / name).read_text())
    store = rag_logic.DocumentStore()
    for path in sorted((FOLDER / "documents").iterdir()):
        store.add_file(path.name, path.read_bytes())

    results = {"questions": args.questions, "chunks": store.count(), "search": {}}
    for mode in getattr(rag_logic, "SEARCH_MODES", [None]):
        options = {"mode": mode} if mode else {}
        measured = measure_search(questions, lambda text: store.search(text, **options))
        results["search"][mode or "default"] = measured
        print(mode or "default", json.dumps(measured))

    if args.answers:
        llm = get_llm()
        rows = []
        for question in questions:
            start = time.perf_counter()
            reply = rag_logic.answer_question(question["question"], store, llm).text
            rows.append(
                {
                    "id": question["id"],
                    "question": question["question"],
                    "reply": reply,
                    "correct": is_correct(question, reply),
                    "seconds": round(time.perf_counter() - start, 1),
                }
            )
            print("ANSWER", json.dumps(rows[-1]), flush=True)
        groups = {"answerable": True, "unanswerable": False}
        correct_ids = {row["id"] for row in rows if row["correct"]}
        summary = {"model": llm.model}
        for group, wanted in groups.items():
            ids = [q["id"] for q in questions if q.get("answerable", True) == wanted]
            summary[group] = {"correct": len(correct_ids & set(ids)), "total": len(ids)}
        seconds = sorted(row["seconds"] for row in rows)
        summary["median_seconds"] = seconds[len(seconds) // 2]
        results["answers"] = summary | {"rows": rows}
        print("SUMMARY", json.dumps(summary))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
