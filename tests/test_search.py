import pytest
from conftest import WordEmbedder, WordReranker

from mustmeet.documents import Sentence
from mustmeet.search import EvidenceIndex, bm25_ranking, make_passages, merge_rankings, words


def test_words_keep_codes_together():
    assert words("Error E-47, AES-256!") == ["error", "e-47", "aes-256"]


def test_bm25_prefers_the_rare_word():
    texts = ["the service desk", "the service in Dublin", "the service team", "bread"]
    assert bm25_ranking("service Dublin", texts)[0] == 1
    assert 3 not in bm25_ranking("service Dublin", texts)
    assert bm25_ranking("x", []) == []


def test_merge_rewards_items_that_are_high_in_both_lists():
    assert merge_rankings([1, 2, 3], [2, 4, 1])[0] == 2


def test_passages_stay_within_one_heading_and_size():
    sentences = [Sentence("a" * 300, "f.pdf", 1, "One")] * 3 + [Sentence("b", "f.pdf", 1, "Two"), Sentence("c", "g.pdf", 1, "Two")]
    assert [len(p.sentences) for p in make_passages(sentences)] == [2, 1, 1, 1]


def test_the_file_name_and_heading_are_searched_too():
    index = EvidenceIndex(
        [Sentence("The limit is £10 million.", "insurance_schedule.pdf", 1, "Public liability"), Sentence("The limit is ten.", "menu.pdf", 1, "Bread")],
        WordEmbedder(),
        WordReranker(),
    )
    assert index.search("public liability insurance")[0].sentences[0].file == "insurance_schedule.pdf"


def test_empty_index():
    assert EvidenceIndex([], WordEmbedder(), WordReranker()).search("x") == []


@pytest.mark.models
def test_the_real_models_find_every_planted_fact():
    """Downloads two small models (about 180 MB) the first time."""
    from mustmeet.documents import read_blocks, read_sentences
    from mustmeet.requirements import find_candidates
    from eval.run import ROOT, load_example
    import json

    for name in ("council_it", "university_catering"):
        tender, company = load_example(name)
        items = find_candidates(read_blocks(*tender))
        index = EvidenceIndex([s for file in company for s in read_sentences(*file)])
        gold = json.loads((ROOT / "eval" / f"gold_{name}.json").read_text(encoding="utf-8"))
        for wanted in gold["requirements"]:
            item = next(i for i in items if wanted["text"].lower() in i.full_text.lower())
            assert item.mandatory == wanted.get("mandatory", True), item.text
            if "quote" in wanted:
                found = " ".join(s.text for p in index.search(item.full_text) for s in p.sentences)
                assert wanted["quote"].lower() in found.lower(), item.text
