from search import bm25_ranking, merge_rankings, words


def test_codes_stay_in_one_piece():
    assert words("Error E-47, form FN-204!") == ["error", "e-47", "form", "fn-204"]


def test_bm25_prefers_rare_words_and_skips_texts_without_a_match():
    texts = ["the printer is on", "the printer shows E-47", "the garden"]
    assert bm25_ranking("printer E-47", texts) == [1, 0]
    assert bm25_ranking("banana", texts) == []
    assert bm25_ranking("printer", []) == []


def test_merging_favours_items_found_by_both_searches():
    assert merge_rankings(["a", "b", "c"], ["d", "b"])[0] == "b"
    assert merge_rankings([], []) == []
