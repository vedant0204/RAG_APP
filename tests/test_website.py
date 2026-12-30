import json

from mustmeet import website


def test_samples_can_be_built_without_word_files(tmp_path):
    website.build(tmp_path, browser_engine=False, word_files=False)
    names = json.loads((tmp_path / "samples" / "files.json").read_text())
    assert not list(tmp_path.rglob("*.docx"))
    for sample, files in names.items():
        assert files == sorted(file.name for file in (tmp_path / "samples" / sample / "company").iterdir())
    assert "case_studies.txt" in names["council_it"]


def test_no_page_has_an_unfilled_mark():
    for name, html in website.pages().items():
        assert "{{" not in html, name
