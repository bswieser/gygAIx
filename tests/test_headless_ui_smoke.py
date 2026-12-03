"""
Headless Playwright UI Rendering Smoke Tests for all 4 views (/, /reader, /graph, /graph3d).

Runs automatically whenever Playwright is installed AND the local Studio server is reachable
at http://127.0.0.1:8765 (skips cleanly on CI or when server is offline).
"""

from __future__ import annotations

import importlib.util
import unittest
import urllib.request

SERVER_URL = "http://127.0.0.1:8765"


def _server_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/api/books", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


@unittest.skipUnless(importlib.util.find_spec("playwright") is not None, "playwright not installed")
@unittest.skipUnless(_server_reachable(), "Studio server not running at http://127.0.0.1:8765")
class TestHeadlessUIRendering(unittest.TestCase):
    def test_all_four_views_render_with_zero_js_or_http_errors(self):
        from playwright.sync_api import sync_playwright

        views = [
            ("studio", f"{SERVER_URL}/"),
            ("reader", f"{SERVER_URL}/reader"),
            ("graph_2d", f"{SERVER_URL}/graph"),
            ("graph_3d", f"{SERVER_URL}/graph3d"),
            ("chat", f"{SERVER_URL}/chat"),
        ]
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            try:
                for name, url in views:
                    page = ctx.new_page()
                    page_errs: list[str] = []
                    console_errs: list[str] = []
                    http_errs: list[str] = []

                    page.on("pageerror", lambda err: page_errs.append(str(err)))
                    page.on("console", lambda msg: console_errs.append(msg.text) if msg.type == "error" else None)
                    page.on("response", lambda r: http_errs.append(f"{r.status} {r.url}") if r.status >= 400 else None)

                    page.goto(url, wait_until="networkidle", timeout=20000)
                    page.wait_for_timeout(600)

                    self.assertEqual(page_errs, [], f"{name} had uncaught JS errors: {page_errs}")
                    self.assertEqual(console_errs, [], f"{name} had console errors: {console_errs}")
                    self.assertEqual(http_errs, [], f"{name} had HTTP >=400 errors: {http_errs}")

                    if name == "studio":
                        self.assertEqual(page.locator("#btnIftttRules").count(), 1)
                        self.assertEqual(page.locator("#btnRefreshLayouts").count(), 1)
                        self.assertEqual(page.locator("#btnVisualAudit").count(), 1)
                        self.assertEqual(page.locator("#chkPreOcrDiff").count(), 1)
                        self.assertIsNotNone(page.locator("#pageCanvas").bounding_box())
                    elif name == "reader":
                        body_txt = page.locator("body").inner_text()
                        self.assertGreater(len(body_txt.strip()), 100)
                        self.assertNotIn("<table", body_txt.lower())
                    elif name == "graph_2d":
                        self.assertGreaterEqual(page.locator("canvas, svg").count(), 1)
                    elif name == "graph_3d":
                        self.assertGreaterEqual(page.locator("canvas").count(), 1)
                    elif name == "chat":
                        self.assertEqual(page.locator("#chatInput").count(), 1)
                        self.assertEqual(page.locator("#btnSend").count(), 1)
                        self.assertEqual(page.locator("#budgetBar").count(), 1)
                        self.assertEqual(page.locator("#slotCharacter").count(), 1)
                    page.close()
            finally:
                browser.close()


if __name__ == "__main__":
    unittest.main()
