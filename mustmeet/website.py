"""Builds the website: plain files that any web host can serve.

    python -m mustmeet.website dist

The pages share one layout. The app page can check documents without a server:
it runs this same Python package inside the browser with Pyodide.
"""

import argparse
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
import zipfile
from html import escape
from importlib.metadata import distribution
from pathlib import Path

import pypdf

from mustmeet import documents

ROOT = Path(__file__).parent.parent
WEB = ROOT / "web"
RESULTS = ROOT / "eval" / "results"
CACHE = ROOT / ".cache"
PAGES = {"index": "", "case-study": "Case study", "use-cases": "Use cases", "guide": "Guide", "results": "Results"}

# Python for the browser. Pinned, and refused if a single byte is different.
PYODIDE_VERSION = "314.0.8"
PYODIDE_URL = f"https://registry.npmjs.org/pyodide/-/pyodide-{PYODIDE_VERSION}.tgz"
PYODIDE_SHA256 = "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb"
PYODIDE_FILES = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "pyodide-lock.json"]

# The parts of the package that the browser needs. The search models and the
# local server stay out.
BROWSER_MODULES = ["__init__", "answers", "documents", "evidence", "llm", "numbers", "quick", "requirements", "review", "search"]


def measured() -> dict[str, str]:
    """The numbers of the results page. They come from the saved test results, never from hand."""

    def load(name: str):
        return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))

    def table(head: list[str], rows: list[list[str]]) -> str:
        cells = "".join(f"<th>{escape(text)}</th>" for text in head)
        lines = "".join(
            f"<tr><th>{escape(row[0])}</th>" + "".join(f'<td class="num">{escape(text)}</td>' for text in row[1:]) + "</tr>"
            for row in rows
        )
        return f'<div class="tablewrap"><table class="grid"><thead><tr>{cells}</tr></thead><tbody>{lines}</tbody></table></div>'

    contracts = {result["model"]: result["scores"] for result in load("contracts")}
    main = contracts["gemma4:e4b"]
    tenders = load("real_tenders")
    last = tenders[0]  # the last one that was tried, after the rules had learned from the others
    samples = load("samples")
    new = [case["first_run"] for case in samples if case["first_run"]["counts"]]

    def score(run: dict) -> list[str]:
        return [
            f"{run['found']} of {run['requirements']}",
            f"{run['verdict_right']} of {run['judged']}",
            f"{run['false_proven']} of {run['really_not_met']}",
            f"{run['quote_right']} of {run['quote_expected']}",
        ]

    return {
        "wrong_proven": f"{main['false_proven']} of {main['not_met']}",
        "said_proven": f"{main['found_met']} of {main['found_met'] + main['false_proven']}",
        "found_proof": f"{main['found_met']} of {main['really_met']}",
        "first_look": f"{last['found_at_first_look']} of {last['required']}",
        "samples_right": f"{sum(run['verdict_right'] for run in new)} of {sum(run['judged'] for run in new)}",
        "contracts_table": table(
            ["Model", "Wrong “Proven”", "Proof found", "Right sentence", "All three answers right"],
            [
                [
                    {"gemma4:e2b": "Gemma 4 E2B, small", "gemma4:e4b": "Gemma 4 E4B, the default"}.get(name, name),
                    f"{result['false_proven']} of {result['not_met']}",
                    f"{result['found_met']} of {result['really_met']}",
                    f"{result['right_sentence']} of {result['sentence_expected']}",
                    f"{result['right']} of {result['questions']}",
                ]
                for name, result in contracts.items()
            ],
        ),
        "tenders_table": table(
            ["Tender", "Found at first look", "Found after fixing the rules"],
            [
                [tender["tender"], f"{tender['found_at_first_look']} of {tender['required']}", f"{tender['found_now']} of {tender['required']}"]
                for tender in tenders
            ],
        ),
        "samples_table": table(
            ["Sample, first run", "Demands found", "Status right", "Wrong “Proven”", "Right sentence"],
            [[case["name"], *score(case["first_run"])] for case in samples],
        ),
        "words_table": table(
            ["Sample, in the browser", "Demands found", "Status right", "Wrong “Proven”", "Right sentence"],
            [[case["name"], *score(case["words_only"])] for case in samples if case.get("words_only")],
        ),
    }


def pages() -> dict[str, str]:
    """File name and HTML of every page that uses the shared layout."""
    layout = (WEB / "layout.html").read_text(encoding="utf-8")
    numbers = measured()
    built = {}
    for name in PAGES:
        # The first two lines of a page hold its title and description.
        title, description, body = (WEB / "pages" / f"{name}.html").read_text(encoding="utf-8").split("\n", 2)
        links = "".join(
            f'<a href="{other}.html"{" aria-current=page" if other == name else ""}>{text}</a>'
            for other, text in PAGES.items()
            if text
        )
        html = layout
        for mark, value in {"title": title, "description": description, "links": links, "body": body, **numbers}.items():
            html = html.replace(f"{{{{{mark}}}}}", value)
        built[f"{name}.html"] = html
    return built


def _pyodide() -> bytes:
    file = CACHE / f"pyodide-{PYODIDE_VERSION}.tgz"
    if not file.exists():
        CACHE.mkdir(exist_ok=True)
        with urllib.request.urlopen(PYODIDE_URL, timeout=120) as response:
            file.write_bytes(response.read())
    content = file.read_bytes()
    if hashlib.sha256(content).hexdigest() != PYODIDE_SHA256:
        file.unlink()
        raise SystemExit("The Pyodide download is not the expected file.")
    return content


def _add_browser_engine(folder: Path) -> None:
    """Python itself, and in python.json the source text of every module that it can import.

    Text and not a zip file, because some web hosts do not serve archives.
    """
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(_pyodide())) as archive:
        for name in PYODIDE_FILES:
            (folder / name).write_bytes(archive.extractfile(f"package/{name}").read())
        library = zipfile.ZipFile(io.BytesIO(archive.extractfile("package/python_stdlib.zip").read()))
    modules = {name: library.read(name).decode("utf-8") for name in library.namelist() if name.endswith(".py")}
    for name in BROWSER_MODULES:
        modules[f"mustmeet/{name}.py"] = (ROOT / "mustmeet" / f"{name}.py").read_text(encoding="utf-8")
    pdf = Path(pypdf.__file__).parent
    for file in sorted(pdf.rglob("*.py")):
        modules[f"pypdf/{file.relative_to(pdf).as_posix()}"] = file.read_text(encoding="utf-8")
    license_file = next(file for file in distribution("pypdf").files if file.name.startswith("LICENSE"))
    (folder / "LICENSES.txt").write_text(
        f"Pyodide {PYODIDE_VERSION}, Mozilla Public License 2.0, source: https://github.com/pyodide/pyodide\n"
        "Python and its library, PSF License: https://docs.python.org/3/license.html\n\n"
        f"pypdf\n\n{license_file.read_text()}",
        encoding="utf-8",
    )
    (folder / "python.json").write_text(json.dumps(modules, ensure_ascii=False), encoding="utf-8")


def _word_to_text(folder: Path) -> None:
    """Replace the Word files of the samples by text files, for a host that does not serve Word files."""
    for file in list(folder.rglob("*.docx")):
        [(_, text)] = documents.read_pages(file.name, file.read_bytes())
        file.with_suffix(".txt").write_text(text, encoding="utf-8")
        file.unlink()


def build(folder: Path, browser_engine: bool = True, word_files: bool = True) -> None:
    """Write the website into an empty folder."""
    shutil.copytree(WEB, folder, ignore=shutil.ignore_patterns("pages", "layout.html"), dirs_exist_ok=True)
    for name, html in pages().items():
        (folder / name).write_text(html, encoding="utf-8")
    samples = {}
    for sample in sorted((WEB / "samples").glob("*.json")):
        source = ROOT / "examples" / sample.stem
        copy = folder / "samples" / sample.stem
        shutil.copytree(source, copy)
        if not word_files:
            _word_to_text(copy)
        samples[sample.stem] = sorted(file.name for file in (copy / "company").iterdir())
    (folder / "samples" / "files.json").write_text(json.dumps(samples), encoding="utf-8")
    if browser_engine:
        _add_browser_engine(folder / "engine")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the website")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--no-word-files", action="store_true", help="for a web host that does not serve Word files")
    options = parser.parse_args()
    folder = options.folder
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty. Remove it or choose another folder.")
    build(folder, word_files=not options.no_word_files)
    size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
    print(f"Built {folder} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
