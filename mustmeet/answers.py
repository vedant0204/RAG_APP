"""Drafting the answer to a requirement from the quotes that prove it.

The draft may only repeat facts from the quotes. A draft with a number that is
in no quote is thrown away, because a wrong number in a bid is a false promise.
"""

import re

from mustmeet.llm import LanguageModel, read_json

PROMPT = """You write a company's answer to one requirement. Write one to three plain sentences in the "we" form that show how the company meets it.

Rules:
- Use only facts from the quotes. Do not add promises, reasons or praise.
- Copy numbers, dates and names exactly as they are in the quotes.
- If the quotes show only a part, write about that part only.

Reply with JSON only:
{{"answer": "We ..."}}

Requirement: {requirement}

Quotes from the company's documents:
{quotes}
"""

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    return {number.replace(",", "") for number in _NUMBER.findall(text)}


def draft_answer(requirement: str, quotes: list[dict], llm: LanguageModel) -> str:
    """A short answer, or "" if the model did not stay with the facts."""
    lines = [" ".join(filter(None, [quote.get("header"), quote["text"]])) for quote in quotes]
    source = "\n".join(f"- {line}" for line in lines)
    reply = read_json(llm.generate(PROMPT.format(requirement=requirement, quotes=source), SCHEMA))
    answer = reply.get("answer") if isinstance(reply, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        return ""
    answer = " ".join(answer.split())
    return answer if numbers(answer) <= numbers(source) else ""
