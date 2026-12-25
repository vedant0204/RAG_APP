"""The local program: the page, the check and who may use it."""

import base64
import json
import threading
import urllib.error
import urllib.request

import pytest
from conftest import FakeLLM

from mustmeet import llm, server, website

TENDER = b"# Cleaning\n\n## Conditions of participation\n\nThe Bidder must hold a licence."
PROOF = b"Our licence is valid until 1 May 2029."


@pytest.fixture
def address(tmp_path, monkeypatch, fake_models):
    monkeypatch.setattr(llm, "get_llm", lambda: FakeLLM({"licence": {"verdict": "met", "sentences": [1], "reason": "Yes."}}))
    website.build(tmp_path / "site", browser_engine=False)
    running = server.make_server(str(tmp_path / "site"), 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}"
    running.shutdown()
    running.server_close()


def send(address, engine="ai", headers=None, tender=TENDER, given=None):
    files = [{"name": name, "data": base64.b64encode(data).decode()} for name, data in [("t.md", tender), ("p.md", PROOF)]]
    request = urllib.request.Request(f"{address}/api/check", json.dumps({"engine": engine, "files": files, "given": given}).encode(), headers or {})
    with urllib.request.urlopen(request) as reply:
        return [json.loads(line) for line in reply]


def test_pages_and_status(address):
    for page in ("index.html", "app.html", "js/app.js", "samples/files.json"):
        with urllib.request.urlopen(f"{address}/{page}") as reply:
            assert reply.status == 200
    with urllib.request.urlopen(f"{address}/api/status") as reply:
        assert json.load(reply)["model"] == "fake"


def test_a_check_streams_its_progress(address):
    steps = send(address)
    assert steps[0]["message"] == "Reading the tender" and steps[-1]["review"]["finished"]
    assert steps[-1]["review"]["requirements"][0]["quotes"][0]["file"] == "p.md"


def test_quick_check_and_unusable_files(address):
    assert send(address, "quick")[0]["review"]["requirements"][0]["verdict"] == "check"
    assert "no requirements found" in send(address, tender=b"Hello.")[0]["error"]


def test_a_typed_deadline_is_used_or_refused(address):
    for engine in ("quick", "ai"):
        assert send(address, engine, given={"deadline": "2027-02-26"})[-1]["review"]["dates"]["deadline"] == "2027-02-26"
    for given in ({"deadline": "soon"}, "2027-02-26"):
        with pytest.raises(urllib.error.HTTPError) as error:
            send(address, given=given)
        assert error.value.code == 400


@pytest.mark.parametrize("headers", [{"Origin": "https://evil.example"}, {"Host": "evil.example"}])
def test_other_websites_are_refused(address, headers):
    with pytest.raises(urllib.error.HTTPError) as error:
        send(address, headers=headers)
    assert error.value.code == 403


def test_every_page_is_complete(tmp_path):
    for name, html in website.pages().items():
        assert "{{" not in html, name
        assert html.count("<h1") == 1, name
