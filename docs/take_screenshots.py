"""Take the README screenshots from the running app.

    pip install playwright && playwright install chromium
    streamlit run app.py            (in another terminal)
    python docs/take_screenshots.py
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent.parent
MANUAL = ROOT / "eval" / "documents" / "aerolite_300_manual.pdf"
QUESTION = "How often should the main filter of the Aerolite 300 be replaced?"

with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1200, "height": 800}, device_scale_factor=2)
    page.goto("http://localhost:8501")
    page.get_by_text("Use a sample document").click(timeout=120_000)
    page.get_by_text("Try one of these").wait_for(timeout=60_000)
    page.wait_for_timeout(1000)
    page.screenshot(path=ROOT / "docs" / "start.png")

    page.locator("input[type=file]").first.set_input_files(MANUAL)
    page.get_by_test_id("stText").filter(has_text=MANUAL.name).wait_for(timeout=15_000)
    page.get_by_test_id("stChatInputTextArea").fill(QUESTION)
    page.get_by_test_id("stChatInputTextArea").press("Enter")
    page.get_by_text("Sources:").click(timeout=180_000)
    page.wait_for_timeout(1500)
    page.get_by_test_id("stChatMessage").first.evaluate("e => e.scrollIntoView({block: 'center'})")
    page.wait_for_timeout(500)
    page.screenshot(path=ROOT / "docs" / "answer.png")
    print(page.get_by_test_id("stChatMessage").last.inner_text())
    browser.close()
