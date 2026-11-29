"""
Evaluates the Python Hybrid Layout Engine across the 8 Golden DMG Pages
and saves visual overlays + JSON layouts to docs/golden_eval/.

Usage:
    py tools/eval_golden_pages.py
    py tools/eval_golden_pages.py --pages 1 10 18 34 35 97 204 230
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\D-and-D")
sys.path.insert(0, str(ROOT))

from src.layout_engine import HybridLayoutEngine, render_overlay

GOLDEN_PAGES = [1, 10, 18, 34, 35, 97, 204, 230]


def main():
    parser = argparse.ArgumentParser(description="Evaluate HybridLayoutEngine on Golden Pages.")
    parser.add_argument("--pages", type=int, nargs="+", default=GOLDEN_PAGES)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "golden_eval")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    engine = HybridLayoutEngine()
    summary = {}

    t0 = time.perf_counter()
    for n in args.pages:
        pid = f"p-{n}"
        jpg_path = ROOT / "dmg" / pid / f"{pid}.jpg"
        png_path = ROOT / "dmg" / pid / "original" / f"dmg-{n}.png"
        if not jpg_path.exists():
            print(f"[SKIP] {pid}: missing {jpg_path}")
            continue

        tp = time.perf_counter()
        result = engine.analyze_page(jpg_path, page_id=pid, highres_path=png_path)
        elapsed_ms = (time.perf_counter() - tp) * 1000.0

        json_out = args.out / f"layout_{pid}.json"
        img_out = args.out / f"overlay_{pid}.jpg"
        json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        render_overlay(jpg_path, result, img_out)

        roles = Counter(b["role"] for b in result["blocks"])
        meta = result["page_metadata"]
        summary[pid] = {
            "ms": round(elapsed_ms, 1),
            "page_type": meta["page_type"],
            "rot_deg": meta["body_rotation_deg"],
            "reading_blocks": meta["total_reading_blocks"],
            "roles": dict(roles),
            "orient_diag": result["diagnostics"].get("orientation", {}),
        }
        print(
            f"[OK] {pid:5s} ({elapsed_ms:5.0f}ms) | type={meta['page_type']:19s} | "
            f"rot={meta['body_rotation_deg']:2d}deg | roles={dict(roles)}"
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {total_ms:.0f}ms total. Overlays saved to: {args.out}")


if __name__ == "__main__":
    main()
