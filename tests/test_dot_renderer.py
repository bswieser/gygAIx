"""Unit tests for deterministic DOT / Graphviz diagram-to-PNG rendering & Recreate endpoint."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

import server
from src.dot_renderer import extract_block_dot_source, parse_dot_structure, render_dot_to_png_bytes

_CURVE_DOT = """
digraph Diagram {
  graph [ rankdir=LR ];
  node [shape=point];
  subgraph cluster_axes {
    label = "Axes";
    0 -> 3 [label="X-axis (Integer Value)"];
    12 -> 13 [label="Y-axis (Probability %)"];
  }
  3 [y=0.7]; 4 [y=1.8]; 5 [y=3.5]; 6 [y=5.5]; 7 [y=7.5]; 8 [y=9.5];
  9 [y=11.2]; 10 [y=12.5]; 11 [y=12.2]; 12 [y=11.5]; 13 [y=10.0];
  14 [y=8.0]; 15 [y=5.5]; 16 [y=3.0]; 17 [y=1.5]; 18 [y=0.5];
  3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 -> 10 -> 11 -> 12 -> 13 -> 14 -> 15 -> 16 -> 17 -> 18;
}
"""

_DAG_DOT = """
digraph CombatTurn {
  rankdir=TB;
  A [label="Roll Surprise"];
  B [label="Roll Initiative"];
  C [label="Declare Spells"];
  D [label="Resolve Melee"];
  A -> B [label="if not surprised"];
  B -> C;
  B -> D;
}
"""


class TestDotRenderer(unittest.TestCase):
    def test_extract_and_render_curve_plot_png(self):
        blk = {
            "id": "p-11:block_8",
            "role": "diagram",
            "content": f"![Probability Curve](assets/p-11_block_8.webp)\n\n```dot\n{_CURVE_DOT.strip()}\n```",
        }
        src = extract_block_dot_source(blk)
        self.assertIn("digraph Diagram", src)
        parsed = parse_dot_structure(src)
        self.assertEqual(len(parsed["curve_points"]), 16)

        for theme in ("parchment", "blueprint", "classic_bw"):
            png, meta = render_dot_to_png_bytes(src, width=640, height=400, theme=theme, title="3d6 Distribution")
            self.assertEqual(meta["engine"], "pil_curve_plotter")
            self.assertEqual(meta["theme"], theme)
            im = Image.open(io.BytesIO(png))
            self.assertEqual(im.size, (640, 400))

    def test_render_general_dag_flowchart_png(self):
        png, meta = render_dot_to_png_bytes(_DAG_DOT, width=600, height=420, theme="blueprint", title="Combat Sequence")
        self.assertEqual(meta["backend"], "dot")
        im = Image.open(io.BytesIO(png))
        self.assertGreater(im.size[0], 100)
        self.assertGreater(im.size[1], 100)

    def test_server_recreate_endpoint_routes_dot_backend_without_diffusion(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            bdir = ws / "minibook"
            (bdir / "pages_decoded").mkdir(parents=True)
            (bdir / "recreations").mkdir(parents=True)
            (bdir / "pages_decoded" / "decoded_p-11.json").write_text(
                json.dumps({
                    "page_id": "p-11",
                    "pdf_page": 11,
                    "blocks": [{
                        "id": "p-11:block_8",
                        "role": "diagram",
                        "content": f"![Probability Curve](assets/p-11_block_8.webp)\n\n```dot\n{_CURVE_DOT.strip()}\n```",
                    }],
                }),
                encoding="utf-8",
            )
            with mock.patch.object(server, "WORKSPACE_DIR", ws):
                cli = TestClient(server.app)
                r_js = cli.get("/tools/dot_renderer.js")
                self.assertEqual(r_js.status_code, 200)

                resp = cli.post(
                    "/api/books/minibook/page/11/recreate",
                    json={
                        "block_id": "p-11:block_8",
                        "backend": "dot",
                        "image_model": "parchment",
                        "width": 640,
                        "height": 400,
                    },
                )
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertTrue(data["ok"])
                self.assertEqual(data["meta"]["backend"], "dot")
                self.assertEqual(data["meta"]["engine"], "pil_curve_plotter")
                saved_png = bdir / "recreations" / data["filename"]
                self.assertTrue(saved_png.exists())
                self.assertGreater(saved_png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
