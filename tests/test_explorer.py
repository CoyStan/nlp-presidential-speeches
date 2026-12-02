"""Browser checks for the web explorer in docs/ (optional).

Skipped unless Playwright and a Chromium-based browser are installed:
    pip install playwright && playwright install chromium
"""

from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
DOCS = Path(__file__).resolve().parents[1] / "docs"
HOST = "http://explorer.test/"


def _serve(route):
    url = route.request.url
    if url.startswith(HOST):
        f = DOCS / url[len(HOST):].split("#")[0]
        route.fulfill(path=str(f), content_type="text/html" if f.suffix == ".html" else "application/json")
    else:
        route.abort()  # no network needed (web fonts fall back to system fonts)


@pytest.fixture(scope="module", params=[(1280, 900), (390, 844)], ids=["desktop", "phone"])
def page(request):
    with sync_api.sync_playwright() as p:
        browser = None
        for kwargs in ({}, {"channel": "chrome"}):
            try:
                browser = p.chromium.launch(**kwargs)
                break
            except Exception:
                continue
        if browser is None:
            pytest.skip("no Chromium browser available")
        w, h = request.param
        pg = browser.new_page(viewport={"width": w, "height": h})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.route("**/*", _serve)
        pg.goto(HOST + "index.html")
        pg.wait_for_selector("#bars li")
        pg.wait_for_selector("#passage .t")
        pg.wait_for_selector("#tkBpe .tk-word")
        pg.errors = errors
        yield pg
        browser.close()


def test_next_word_and_eras(page):
    assert "debt" in page.inner_text("#bars")
    page.click("#eraSeg button[data-era=compare]")
    page.wait_for_selector("#bars.compare li")
    assert page.locator("#bars.compare li").count() >= 5
    page.click("#write")
    assert page.locator("#speeches .speech").count() == 2
    page.click("#eraSeg button[data-era=all]")
    page.wait_for_selector("#bars:not(.compare) li")


def test_tokenizer_jargon_costs_more_tokens(page):
    rows = page.locator("#tpw .tpw-row")
    values = {r.locator(".lab").inner_text(): float(r.locator(".v").inner_text()) for r in rows.all()}
    assert values["Agency jargon"] > values["Plain English"]
    assert values["Spanish"] > values["Plain English"]
    page.fill("#tkText", "FOIA")
    page.wait_for_timeout(50)
    assert "1 of 1 words unknown" in page.inner_text("#tkCountWord")


def test_attention_viewer_updates_on_hover(page):
    page.click("#passages button >> nth=2")
    tok = page.locator("#passage .t").nth(10)
    tok.evaluate("e => e.scrollIntoView({block: 'center'})")
    tok.hover()
    assert "sel" in tok.get_attribute("class")
    assert "the model expected" in page.inner_text("#side")
    page.click("#attMode button[data-mode=surprise]")
    assert page.locator("#passage .t.future").count() == 0


def test_no_errors_or_horizontal_scroll(page):
    assert page.errors == []
    assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
