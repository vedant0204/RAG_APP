"""The live app: choose files, watch the check run, work through the result.

The result screen itself is static/review.js, which the online example uses too.
"""

import json
import sys
import threading
from html import escape
from pathlib import Path

import streamlit as st

from mustmeet import llm as llm_module
from mustmeet.documents import SUPPORTED_TYPES, DocumentError
from mustmeet.llm import LLMError
from mustmeet.review import run_review

HERE = Path(__file__).parent
STATIC = HERE / "static"
EXAMPLE = HERE / "examples" / "council_it"
MAX_FILES = 20

st.set_page_config(page_title="MustMeet tender check", page_icon=":material/fact_check:", layout="wide")
st.html(f"<style>{(STATIC / 'app.css').read_text(encoding='utf-8')}</style>")

show_review = st.components.v2.component(
    "mustmeet_review",
    css=(STATIC / "review.css").read_text(encoding="utf-8"),
    js=(STATIC / "vendor" / "write-excel-file.min.js").read_text(encoding="utf-8")
    + "\n"
    + (STATIC / "review.js").read_text(encoding="utf-8")
    + """
export default function ({ data, parentElement }) {
  let root = parentElement.querySelector(".review");
  if (!root) {
    root = document.createElement("div");
    root.className = "review";
    parentElement.append(root);
  }
  mountReview(root, data);
}
""",
)


def safe(text: str) -> str:
    """Stop images and formulas in text that comes from files. Streamlit escapes HTML itself."""
    return text.replace("![", r"!\[").replace("$", r"\$")


class Job:
    """One check, running in the background so that the page stays usable."""

    def __init__(self, tender, company, llm):
        self.message, self.done, self.total = "Starting", 0, 1
        self.review = self.error = None
        self.stopped = False
        self._work = (tender, company, llm)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for step in run_review(*self._work):
                self.message, self.done, self.total = step.message, step.done, step.total
                self.review = step.review
                if self.stopped:
                    return
        except (DocumentError, LLMError) as error:
            self.error = str(error)
        except Exception as error:  # for example a failed download of the search models
            print(f"The check failed: {error!r}", file=sys.stderr)
            self.error = "Something went wrong during the check. Please try again."
        finally:
            self._work = None  # do not keep the files longer than needed


def start(tender, company):
    st.session_state.job = Job(tender, company, llm_module.get_llm())


@st.cache_data
def example_review():
    return json.loads((STATIC / "example.json").read_text(encoding="utf-8"))


def example_files():
    company = sorted((EXAMPLE / "company").iterdir())
    return (
        ("tender.pdf", (EXAMPLE / "tender.pdf").read_bytes()),
        [(path.name, path.read_bytes()) for path in company],
    )


def opening():
    """The first thing visitors see: what the app does, with the example as the picture."""
    rows = [row for row in example_review()["requirements"] if row["kind"] != "none"]
    blocks = "".join(
        f'<i class="{escape(row["verdict"])} {escape(row["kind"])}"></i>' for row in rows
    )
    st.html(
        f"""<div class="opening"><h1>Which requirements of this tender can you prove?</h1>
        <p>MustMeet reads the tender, lists every requirement and looks for proof in your company's
        documents. You see the exact sentence and page, and what would get your bid rejected.</p>
        <div class="blocks" aria-hidden="true">{blocks}</div></div>"""
    )


def start_page():
    opening()
    try:
        llm = llm_module.get_llm()
    except LLMError as error:
        st.error(str(error))
        llm = None

    left, right = st.columns(2, gap="large")
    tender = left.file_uploader("The tender", SUPPORTED_TYPES, help="One PDF, Word, text or Markdown file")
    company = right.file_uploader(
        "Your company's documents",
        SUPPORTED_TYPES,
        accept_multiple_files=True,
        help="For example insurance papers, certificates, policies, case studies and CVs",
    )
    if llm and not llm.is_local:
        st.warning(
            "This online version sends the text to Google's free service, and Google may use it "
            "to improve its products. Do not upload confidential documents here."
        )
    elif llm:
        st.caption(f"The check runs on this computer with {llm.model}. Your files do not leave it.")

    with st.container(horizontal=True):
        if st.button("Check this tender", type="primary", disabled=not (llm and tender and company)):
            if len(company) > MAX_FILES:
                st.error(f"Please add at most {MAX_FILES} company documents.")
            else:
                start((tender.name, tender.getvalue()), [(f.name, f.getvalue()) for f in company])
                st.rerun()
        if st.button("Open a finished example"):
            st.session_state.example = example_review()
            st.rerun()
        if st.button("Run the example live", disabled=not llm):
            start(*example_files())
            st.rerun()


def back_button():
    if st.button("New check", icon=":material/arrow_back:"):
        if job := st.session_state.pop("job", None):
            job.stopped = True
        st.session_state.pop("example", None)
        st.rerun()


def job_page(job: Job):
    running = job.thread.is_alive() and not job.stopped

    @st.fragment(run_every=2 if running else None)
    def progress():
        if running and not job.thread.is_alive():
            st.rerun()  # finished: draw the page once more without the timer
        if job.error:
            st.error(safe(job.error))
        elif job.stopped:
            st.warning("Stopped. Requirements that were not checked are marked as waiting.")
        elif running:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.progress(job.done / job.total, safe(f"{job.message} ({job.done} of {job.total})"))
                if st.button("Stop"):
                    job.stopped = True
                    st.rerun()
        if job.review and job.review.requirements:
            show_review(data=job.review.to_dict(), key="review")

    progress()


if "example" in st.session_state:
    back_button()
    show_review(data=st.session_state.example, key="review")
elif "job" in st.session_state:
    back_button()
    job_page(st.session_state.job)
else:
    start_page()
