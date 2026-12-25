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
from pathlib import Path

import pypdf

ROOT = Path(__file__).parent.parent
WEB = ROOT / "web"
CACHE = ROOT / ".cache"
PAGES = {"index": "", "use-cases": "Use cases", "guide": "How to use it", "results": "Results"}

# Python for the browser. Pinned, and refused if a single byte is different.
PYODIDE_VERSION = "314.0.8"
PYODIDE_URL = f"https://registry.npmjs.org/pyodide/-/pyodide-{PYODIDE_VERSION}.tgz"
PYODIDE_SHA256 = "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb"
PYODIDE_FILES = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]

# The parts of the package that the browser needs. The search models and the
# local server stay out.
BROWSER_MODULES = ["__init__", "answers", "documents", "evidence", "llm", "numbers", "quick", "requirements", "review", "search"]


def pages() -> dict[str, str]:
    """File name and HTML of every page that uses the shared layout."""
    layout = (WEB / "layout.html").read_text(encoding="utf-8")
    built = {}
    for name, label in PAGES.items():
        # The first two lines of a page hold its title and description.
        title, description, body = (WEB / "pages" / f"{name}.html").read_text(encoding="utf-8").split("\n", 2)
        links = "".join(
            f'<a href="{other}.html"{" aria-current=page" if other == name else ""}>{text}</a>'
            for other, text in PAGES.items()
            if text
        )
        html = layout
        for mark, value in {"title": title, "description": description, "links": links, "body": body}.items():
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
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(_pyodide())) as archive:
        for name in PYODIDE_FILES:
            (folder / name).write_bytes(archive.extractfile(f"package/{name}").read())
    with zipfile.ZipFile(folder / "python.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BROWSER_MODULES:
            archive.write(ROOT / "mustmeet" / f"{name}.py", f"mustmeet/{name}.py")
        library = Path(pypdf.__file__).parent
        for file in sorted(library.rglob("*.py")):
            archive.write(file, f"pypdf/{file.relative_to(library)}")


def build(folder: Path, browser_engine: bool = True) -> None:
    """Write the website into an empty folder."""
    shutil.copytree(WEB, folder, ignore=shutil.ignore_patterns("pages", "layout.html"), dirs_exist_ok=True)
    for name, html in pages().items():
        (folder / name).write_text(html, encoding="utf-8")
    samples = {}
    for sample in sorted((WEB / "samples").glob("*.json")):
        source = ROOT / "examples" / sample.stem
        shutil.copytree(source, folder / "samples" / sample.stem)
        samples[sample.stem] = [file.name for file in sorted((source / "company").iterdir())]
    (folder / "samples" / "files.json").write_text(json.dumps(samples), encoding="utf-8")
    if browser_engine:
        _add_browser_engine(folder / "engine")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the website")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty. Remove it or choose another folder.")
    build(folder)
    size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
    print(f"Built {folder} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
