"""
Headless Chrome visual & JSON test harness for JS/HTML layout parsers (e.g., tools/xycut.htm).

Usage:
    py tools/test_xycut_headless.py
    py tools/test_xycut_headless.py --pages 1 10 18 34 35 97 204 230
    py tools/test_xycut_headless.py --html tools/xycut.htm --out docs/diagnostics
"""

import argparse
import base64
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

DEFAULT_ROOT = Path(r"D:\D-and-D")
DEFAULT_PAGES = [18, 34, 35, 204, 230]


def run_tests(html_path: Path, dmg_dir: Path, out_dir: Path, pages: list[int]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    html_url = html_path.resolve().as_uri()
    summary = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        # Block external CDN fonts/styles for fast deterministic offline execution
        page.route("https://**", lambda route: route.abort())
        page.goto(html_url, wait_until="domcontentloaded")
        page.wait_for_timeout(400)

        for num in pages:
            pid = f"p-{num}"
            img_path = dmg_dir / pid / f"{pid}.jpg"
            if not img_path.exists():
                print(f"[SKIP] Missing image: {img_path}")
                continue

            page.set_input_files("#imageLoader", str(img_path))
            page.wait_for_timeout(1200)

            payload_txt = page.locator("#jsonPre").text_content() or "{}"
            payload = json.loads(payload_txt)
            meta = payload.get("page_metadata", {})

            data_url = page.evaluate(
                "() => document.getElementById('mainCanvas').toDataURL('image/jpeg', 0.88)"
            )
            b64 = data_url.split(",", 1)[1]
            img_out = out_dir / f"xycut_{pid}.jpg"
            json_out = out_dir / f"xycut_{pid}.json"
            img_out.write_bytes(base64.b64decode(b64))
            json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            summary[pid] = {
                "size": f"{meta.get('source_width')}x{meta.get('source_height')}",
                "leaf_blocks": len(payload.get("content_blocks", [])),
                "structural_groups": len(payload.get("structural_groups", [])),
                "global_lines": len(payload.get("global_lines", [])),
                "overlay": str(img_out),
            }
            print(
                f"[OK] {pid}: {summary[pid]['leaf_blocks']} blocks, "
                f"{summary[pid]['structural_groups']} groups, "
                f"{summary[pid]['global_lines']} lines -> {img_out.name}"
            )

        browser.close()

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Headless Chrome test runner for XY-Cut HTML parsers.")
    parser.add_argument("--html", type=Path, default=DEFAULT_ROOT / "tools" / "xycut.htm")
    parser.add_argument("--dmg-dir", type=Path, default=DEFAULT_ROOT / "dmg")
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT / "docs" / "diagnostics")
    parser.add_argument("--pages", type=int, nargs="+", default=DEFAULT_PAGES)
    args = parser.parse_args()

    run_tests(args.html, args.dmg_dir, args.out, args.pages)


if __name__ == "__main__":
    main()
