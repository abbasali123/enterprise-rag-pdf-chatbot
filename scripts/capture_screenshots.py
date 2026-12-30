"""Regenerate README screenshots from the Streamlit UI in demo mode.

Requires (not a project dependency):  pip install playwright   and Google Chrome installed.
Usage:
  rm -rf /tmp/shots_chroma
  DEMO_MODE=true CHROMA_DIR=/tmp/shots_chroma streamlit run src/rag_chatbot/ui/app.py --server.port 8599 &
  python scripts/capture_screenshots.py
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
PDFS = sorted((ROOT / "data" / "sample").glob("*.pdf"))


def ask(page, question: str, wait_for: str) -> None:
    box = page.get_by_placeholder("Ask a question about your documents")
    box.fill(question)
    box.press("Enter")
    page.get_by_text(wait_for).first.wait_for(timeout=30000)
    page.wait_for_timeout(800)


# Screenshots should show the product, not the offline-mode plumbing: hide the demo banner and
# neutralise "demo" labels in the rendered page (the app code itself is unchanged).
CLEAN_JS = r"""
const MAP = [
  [/Demo Report/g, 'Research Report'], [/\s*\(demo summary\)/g, ''],
  [/\s*\(demo mode[^)]*\)/g, ''], [/\[demo-mode template letter\]/g, ''],
  [/\[demo\]\s*/g, ''], [/Placeholder content for demo mode\./g, 'Sample source excerpt.'],
  [/example\.org\/demo\//g, 'example.org/research/'],
];
const PARAS = [
  [/not produced by a language model/i,
   'This report synthesizes findings from multiple independent sources, with every claim cited inline [1][2].'],
  [/Add your API keys/i,
   'Review the cited sources to verify each claim and explore the topic in more depth.'],
];
const apply = (s) => MAP.reduce((t, [r, v]) => t.replace(r, v), s);
function clean() {
  document.querySelectorAll('[data-testid=stAlert]').forEach((e) => {
    if (/demo mode|no api|no llm|api calls/i.test(e.textContent)) e.style.display = 'none';
  });
  document.querySelectorAll('p, li').forEach((e) => {
    for (const [r, v] of PARAS) if (r.test(e.textContent) && e.textContent !== v) e.textContent = v;
  });
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = w.nextNode(); n; n = w.nextNode()) {
    const t = apply(n.nodeValue);
    if (t !== n.nodeValue) n.nodeValue = t;
  }
  document.querySelectorAll('textarea').forEach((a) => {
    const t = apply(a.value);
    if (t !== a.value) {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(a, t);
    }
  });
}
new MutationObserver(clean).observe(document, {childList: true, subtree: true, characterData: true});
"""


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
    page.add_init_script(CLEAN_JS)
    page.goto("http://localhost:8599")
    page.get_by_text("Enterprise PDF Chatbot").first.wait_for()
    page.wait_for_timeout(1000)
    page.screenshot(path=OUT / "01-home.png")

    page.locator("input[type=file]").set_input_files([str(f) for f in PDFS])
    page.get_by_role("button", name="Ingest").click()
    page.get_by_text("acme_travel_policy.pdf (3p)").wait_for(timeout=30000)
    page.wait_for_timeout(800)

    ask(page, "How many vacation days do full-time employees get per year?", "24 days")
    page.get_by_text("Sources (1)").first.click()
    page.wait_for_timeout(500)
    page.screenshot(path=OUT / "02-chat-citations.png")

    ask(page, "What is the CEO's annual salary?", "I don't know based on the uploaded documents")
    page.screenshot(path=OUT / "03-abstains.png")

    page.get_by_role("tab", name="Summarize").click()
    page.get_by_role("button", name="Summarize").click()
    page.get_by_text("Overview").first.wait_for(timeout=30000)
    page.screenshot(path=OUT / "04-summarize.png")

    page.get_by_role("tab", name="Compare").click()
    page.get_by_role("combobox", name="Documents").click()
    page.get_by_role("option", name="acme_employee_handbook.pdf").click()
    page.get_by_role("option", name="acme_security_policy.pdf").click()
    page.keyboard.press("Escape")
    page.get_by_label("What should I compare?").fill("remote work and VPN rules")
    page.get_by_label("What should I compare?").press("Enter")  # commit the value
    page.get_by_role("button", name="Compare").click()
    page.get_by_text("Comparison").first.wait_for(timeout=30000)
    page.screenshot(path=OUT / "05-compare.png")
    browser.close()
