"""
Hybrid Adaptive XY-Cut + Slime Mold Layout Engine (Stage 1 of D&D Book-to-Knowledge Pipeline).

Unifies the proven JS innovations from tools/xycut.htm with the 4 structural fixes from docs/SPEC.md:
  1. Edge-connected perimeter border cleanup (never clips bottom artwork like p-230)
  2. Full-page color cover / plate detection (p-1)
  3. Running header & page number band isolation
  4. Anisotropic word-blob orientation detection (detects 90°-rotated landscape tables like p-204)
  5. Slime-Mold / large-contour illustration pre-masking (protects cartoons, dice rows, full illustrations)
  6. Semantic Strict-Brush line crawler + isTextTexture() stroke filter (ported from xycut.htm)
  7. Adaptive Recursive XY-Cut with depth-0 center-gutter anchor (fixes p-18 3-col table split)
  8. Borderless table column re-aggregation + deterministic tree reading order
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from src.table_strategies import LayoutContext, TableStrategyPipeline


@dataclass
class LayoutConfig:
    work_width: int = 800
    max_depth: int = 5
    min_col_gutter_px: int = 18   # at 1000px reference width; scaled to work_width
    min_row_gutter_px: int = 10   # at 1000px reference width; scaled to work_width
    adaptive_noise: bool = True
    base_noise_tol: float = 0.005
    min_line_len_pct: float = 0.15
    ink_threshold: int = 215
    header_band_pct: float = 0.055
    footer_band_pct: float = 0.045
    table_strategies: tuple[str, ...] = TableStrategyPipeline.DEFAULT_STRATEGIES


@dataclass
class Block:
    id: str
    role: str
    bbox: list[int]                    # [x1, y1, x2, y2] in original full-res page coordinates
    work_bbox: list[int]               # [x1, y1, x2, y2] in working-space (possibly rotated body) coordinates
    density_pct: float
    reading_order: Optional[int] = None
    parent_group_id: Optional[str] = None
    relates_to: Optional[str] = None
    orientation_deg: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class HybridLayoutEngine:
    """Deterministic page decomposition engine producing clean reading-order trees & typed blocks."""

    def __init__(self, config: Optional[LayoutConfig] = None):
        self.cfg = config or LayoutConfig()
        self.strategy_pipeline = TableStrategyPipeline(self.cfg.table_strategies)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze_page(
        self,
        image_path: str | Path,
        page_id: Optional[str] = None,
        highres_path: Optional[str | Path] = None,
        force_rotation_deg: Optional[int] = None,
    ) -> dict[str, Any]:
        image_path = Path(image_path)
        page_id = page_id or image_path.stem

        bgr_orig = cv2.imread(str(image_path))
        if bgr_orig is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        orig_h, orig_w = bgr_orig.shape[:2]

        # If a separate 300-DPI original PNG is supplied, record its scale for lossless cropping
        if highres_path and Path(highres_path).exists():
            with Image.open(highres_path) as hi:
                hi_w, hi_h = hi.size
        else:
            hi_w, hi_h = orig_w, orig_h
            highres_path = image_path

        # Resize to normalized working width
        scale = self.cfg.work_width / float(orig_w)
        work_w = self.cfg.work_width
        work_h = max(1, int(round(orig_h * scale)))
        bgr = cv2.resize(bgr_orig, (work_w, work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Helper to map working coordinates -> full-res (highres) page coordinates
        sx_hi = hi_w / float(work_w)
        sy_hi = hi_h / float(work_h)
        sx_src = orig_w / float(work_w)
        sy_src = orig_h / float(work_h)

        def to_hi(box: list[int]) -> list[int]:
            return [
                int(round(box[0] * sx_hi)),
                int(round(box[1] * sy_hi)),
                int(round(box[2] * sx_hi)),
                int(round(box[3] * sy_hi)),
            ]

        def to_src(box: list[int]) -> list[int]:
            return [
                int(round(box[0] * sx_src)),
                int(round(box[1] * sy_src)),
                int(round(box[2] * sx_src)),
                int(round(box[3] * sy_src)),
            ]

        # 1. Check Full-Page Color Cover / Art Plate (e.g., p-1)
        if self._is_full_page_cover_or_plate(bgr, gray):
            full_work = [0, 0, work_w, work_h]
            block = Block(
                id="block_1",
                role="illustration",
                bbox=to_src(full_work),
                work_bbox=full_work,
                density_pct=100.0,
                reading_order=1,
                meta={"page_type": "cover_or_full_plate", "highres_bbox": to_hi(full_work)},
            )
            return self._build_output(
                page_id=page_id,
                source_path=str(image_path),
                highres_path=str(highres_path),
                orig_size=(orig_w, orig_h),
                hi_size=(hi_w, hi_h),
                work_size=(work_w, work_h),
                page_type="cover_or_full_plate",
                inverted=False,
                body_rotation_deg=0,
                body_roi_work=[0, 0, work_w, work_h],
                global_lines=[],
                illustrations=[full_work],
                blocks=[block],
                structural_groups=[],
            )

        # 2. Inversion check & safe edge-connected border cleanup
        ink_mask, inverted = self._build_clean_ink_mask(gray)

        # 3. Extract Running Header & Page Number bands safely
        header_blocks_work, footer_blocks_work, body_y1, body_y2 = self._extract_header_footer_bands(
            ink_mask, work_w, work_h
        )

        # Tighten body X bounds (excluding tiny margin noise)
        body_mask_raw = ink_mask[body_y1:body_y2, :]
        body_h_raw, body_w_raw = body_mask_raw.shape

        # 4. Detect Body Orientation (0° vs 90° CW for rotated landscape tables like p-204)
        if force_rotation_deg in (0, 90):
            body_rotation_deg = int(force_rotation_deg)
            orient_diag = {"forced_deg": body_rotation_deg}
        else:
            body_rotation_deg, orient_diag = self._detect_body_orientation(body_mask_raw)
        if body_rotation_deg == 90:
            body_mask = cv2.rotate(body_mask_raw, cv2.ROTATE_90_CLOCKWISE)
        else:
            body_mask = body_mask_raw.copy()

        bh, bw = body_mask.shape

        # Helper to map coordinates from (possibly rotated) body_mask back to work_w x work_h
        def body_to_work(box: list[int]) -> list[int]:
            x1, y1, x2, y2 = [int(v) for v in box]
            if body_rotation_deg == 0:
                return [x1, y1 + int(body_y1), x2, y2 + int(body_y1)]
            # Inverse of ROTATE_90_CLOCKWISE:
            # Forward CW: (x_orig, y_orig) -> (x_rot = H_orig - 1 - y_orig, y_rot = x_orig)
            # Inverse CCW: x_orig = y_rot, y_orig = H_orig - 1 - x_rot
            ox1 = int(max(0, min(body_w_raw, y1)))
            ox2 = int(max(0, min(body_w_raw, y2)))
            oy1 = int(max(0, min(body_h_raw, body_h_raw - x2)))
            oy2 = int(max(0, min(body_h_raw, body_h_raw - x1)))
            return [ox1, oy1 + int(body_y1), ox2, oy2 + int(body_y1)]

        # 5. Slime-Mold / Large-Contour Illustration Pre-Masking (skip on rotated full-page tables)
        # Pass body grayscale so light-grey shaded table bands (like PHB tables) are recognized as
        # shaded tables instead of false-triggering as illustrations!
        body_gray = gray[body_y1:body_y2, :] if body_rotation_deg == 0 else cv2.rotate(gray[body_y1:body_y2, :], cv2.ROTATE_90_CLOCKWISE)
        if body_rotation_deg == 0:
            art_boxes, _legacy_shaded = self._detect_illustrations(body_mask, body_gray)
            # Strategy 1 (Raw Grayscale Band Detector with local edge-contrast check — replaces naive binary check!)
            shaded_table_boxes = self.strategy_pipeline.detect_shaded_tables(body_mask, body_gray, art_boxes=art_boxes)
            # Never let a detected shaded table also register as an illustration
            if shaded_table_boxes and art_boxes:
                clean_art = []
                for ab in art_boxes:
                    a_area = max(1, (ab[2] - ab[0]) * (ab[3] - ab[1]))
                    ov_shaded = False
                    for sb in shaded_table_boxes:
                        ix1, iy1 = max(ab[0], sb[0]), max(ab[1], sb[1])
                        ix2, iy2 = min(ab[2], sb[2]), min(ab[3], sb[3])
                        if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1)) / float(a_area) > 0.45:
                            ov_shaded = True
                            break
                    if not ov_shaded:
                        clean_art.append(ab)
                art_boxes = clean_art
        else:
            art_boxes, shaded_table_boxes = [], []

        # 6. Semantic Line Crawler + Texture Filter (port of xycut.htm, skipping protected art)
        global_lines, xy_mask = self._extract_and_erase_lines(body_mask, art_boxes)

        # Strategy 1b: Detect unshaded horizontally ruled tables (e.g. DMG p-77 Psionic Combat Matrix)
        # from >=3 stacked global ruling lines and merge into protected `shaded_table_boxes`!
        if body_rotation_deg == 0 and global_lines:
            ruled_table_boxes = self.strategy_pipeline.detect_ruled_tables(body_mask, global_lines)
            for rtb in ruled_table_boxes:
                # Skip if already mostly covered by a detected grey-band table
                r_area = max(1, (rtb[2] - rtb[0]) * (rtb[3] - rtb[1]))
                already = any(
                    max(0, min(rtb[2], sb[2]) - max(rtb[0], sb[0])) * max(0, min(rtb[3], sb[3]) - max(rtb[1], sb[1])) / float(r_area) > 0.55
                    for sb in shaded_table_boxes
                )
                if not already:
                    shaded_table_boxes.append(rtb)

        # 7. Adaptive Recursive XY-Cut with Depth-0 Center-Gutter Anchor
        # Scale gutter thresholds to body working coordinates
        ref_scale = work_w / 1000.0
        min_col_gutter = max(4, int(round(self.cfg.min_col_gutter_px * ref_scale)))
        min_row_gutter = max(3, int(round(self.cfg.min_row_gutter_px * ref_scale)))

        if body_rotation_deg == 90:
            # Rotated landscape table page: preserve the full table intact instead of slicing columns
            body_nodes, groups = self._segment_rotated_table_page(
                body_mask, xy_mask, global_lines, min_row_gutter
            )
        else:
            body_nodes, groups = self._run_adaptive_xy_cut(
                xy_mask,
                body_mask,
                art_boxes,
                shaded_table_boxes=shaded_table_boxes,
                body_gray=body_gray,
                min_col_gutter=min_col_gutter,
                min_row_gutter=min_row_gutter,
            )

        # 8. Classify roles, attach captions, prune margin slivers, and assign deterministic reading order
        final_blocks: list[Block] = []
        block_idx = 0

        # Running headers (metadata, not in prose reading_order)
        for hb in header_blocks_work:
            block_idx += 1
            final_blocks.append(
                Block(
                    id=f"block_{block_idx}",
                    role="running_header",
                    bbox=to_src(hb),
                    work_bbox=hb,
                    density_pct=self._mask_density_pct(ink_mask, hb),
                    reading_order=None,
                    meta={"highres_bbox": to_hi(hb)},
                )
            )

        # Body blocks in deterministic tree reading order
        order_counter = 0
        body_block_objs: list[Block] = []
        for node in body_nodes:
            b_body = node["bbox"]
            # Prune tiny noise specks or 1-5px margin slivers (preserve narrow bold single-letter
            # alphabetical index dividers like "B", "I", "J", "L", "P" tagged as `header`!)
            nw, nh = b_body[2] - b_body[0], b_body[3] - b_body[1]
            is_alpha_hdr = node["role"] == "header" and nw >= 4 and nh >= 8 and (nw * nh) >= 40
            if not is_alpha_hdr and (nw < 6 or nh < 5 or (nw * nh < 100 and node["role"] != "caption")):
                continue
            if not is_alpha_hdr and (b_body[0] <= 2 or b_body[2] >= bw - 2) and nw < bw * 0.015:
                continue

            b_work = body_to_work(b_body)
            block_idx += 1
            order_counter += 1
            blk = Block(
                id=f"block_{block_idx}",
                role=node["role"],
                bbox=to_src(b_work),
                work_bbox=b_work,
                density_pct=round(node.get("density", 0.0) * 100.0, 1),
                reading_order=order_counter,
                parent_group_id=node.get("parent_group_id"),
                orientation_deg=body_rotation_deg,
                meta={
                    "highres_bbox": to_hi(b_work),
                    "body_bbox": b_body,
                    **node.get("meta", {}),
                },
            )
            body_block_objs.append(blk)

        # Link captions to immediately preceding illustrations
        self._link_captions_and_titles(body_block_objs)
        final_blocks.extend(body_block_objs)

        # Page numbers / footers
        for fb in footer_blocks_work:
            block_idx += 1
            final_blocks.append(
                Block(
                    id=f"block_{block_idx}",
                    role="page_number",
                    bbox=to_src(fb),
                    work_bbox=fb,
                    density_pct=self._mask_density_pct(ink_mask, fb),
                    reading_order=None,
                    meta={"highres_bbox": to_hi(fb)},
                )
            )

        # Map global lines and illustrations to full-res coordinates
        lines_out = []
        for i, ln in enumerate(global_lines):
            lw = body_to_work(ln["bbox"])
            lines_out.append(
                {
                    "id": f"line_{i + 1}",
                    "axis": ln["axis"],
                    "semantic_type": ln["semantic_type"],
                    "bbox": to_src(lw),
                    "work_bbox": lw,
                }
            )

        art_out = [to_src(body_to_work(ab)) for ab in art_boxes]
        groups_out = []
        for g in groups:
            gw = body_to_work(g["bbox"])
            groups_out.append(
                {
                    "group_id": g["id"],
                    "type": g["type"],
                    "bbox": to_src(gw),
                    "work_bbox": gw,
                }
            )

        page_type = "rotated_table" if body_rotation_deg == 90 else self._infer_page_type(body_block_objs)

        return self._build_output(
            page_id=page_id,
            source_path=str(image_path),
            highres_path=str(highres_path),
            orig_size=(orig_w, orig_h),
            hi_size=(hi_w, hi_h),
            work_size=(work_w, work_h),
            page_type=page_type,
            inverted=inverted,
            body_rotation_deg=body_rotation_deg,
            body_roi_work=[0, body_y1, work_w, body_y2],
            global_lines=lines_out,
            illustrations=art_out,
            blocks=final_blocks,
            structural_groups=groups_out,
            diagnostics={"orientation": orient_diag},
        )

    # ------------------------------------------------------------------
    # Step 1: Full-Page Color Cover / Art Plate Detection
    # ------------------------------------------------------------------
    def _is_full_page_cover_or_plate(self, bgr: np.ndarray, gray: np.ndarray) -> bool:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        # High chromatic coverage across the page -> color cover / full-color plate
        vivid_ratio = float(np.mean((sat > 40) & (val > 25)))
        dark_bg_ratio = float(np.mean(gray < 110))
        if vivid_ratio > 0.22:
            return True
        if dark_bg_ratio > 0.65 and float(np.std(bgr)) > 35.0:
            return True
        return False

    # ------------------------------------------------------------------
    # Step 2: Safe Edge-Connected Perimeter Border Cleanup
    # ------------------------------------------------------------------
    def _build_clean_ink_mask(self, gray: np.ndarray) -> tuple[np.ndarray, bool]:
        h, w = gray.shape
        # Check inversion on interior 70% AND outer 4% margin ring:
        # A full-page dark dungeon map inside white paper margins (e.g. DMG p-96) is NOT an inverted page!
        y0, y1 = int(h * 0.15), int(h * 0.85)
        x0, x1 = int(w * 0.15), int(w * 0.85)
        interior = gray[y0:y1, x0:x1]
        rim_m = max(8, int(min(w, h) * 0.035))
        outer_mask = np.ones((h, w), dtype=bool)
        outer_mask[rim_m : h - rim_m, rim_m : w - rim_m] = False
        outer_dark_ratio = float(np.mean(gray[outer_mask] < 110))
        inverted = (float(np.mean(interior < 110)) > 0.55) and (outer_dark_ratio > 0.45)

        if inverted:
            ink = (gray > 110).astype(np.uint8)
        else:
            # Hybrid Otsu + clamped threshold keeps crisp text while ignoring faint paper tone
            otsu_val, _ = cv2.threshold(interior, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = int(min(self.cfg.ink_threshold, max(165, otsu_val - 5)))
            ink = (gray < thresh).astype(np.uint8)

        # Pass A: Peel contiguous thin scanner-edge stripes strictly on the outermost 1..8px frame
        # (ONLY peels rows/cols contiguous with y=0/h-1 or x=0/w-1 that drop sharply to white margin within max_peel)
        max_peel = max(6, int(min(w, h) * 0.010))
        row_d = np.mean(ink, axis=1)
        col_d = np.mean(ink, axis=0)
        if row_d[0] > 0.15:
            for r in range(1, max_peel + 1):
                if row_d[r] < 0.03:
                    ink[:r, :] = 0
                    break
        if row_d[h - 1] > 0.15:
            for r in range(1, max_peel + 1):
                if row_d[h - 1 - r] < 0.03:
                    ink[h - r :, :] = 0
                    break
        if col_d[0] > 0.15:
            for c in range(1, max_peel + 1):
                if col_d[c] < 0.03:
                    ink[:, :c] = 0
                    break
        if col_d[w - 1] > 0.15:
            for c in range(1, max_peel + 1):
                if col_d[w - 1 - c] < 0.03:
                    ink[:, w - c :] = 0
                    break

        # Pass B: Safe Edge-Connected Border Removal (handles straight, L-shaped, U-shaped, & 4-sided O-borders!)
        # Remove ONLY connected dark components touching the outer 2px edge that live almost entirely
        # inside the thin outer perimeter rim (never interior artwork like p-230 or maps like p-96!).
        rim_px = max(12, int(min(w, h) * 0.016))
        rim_zone = np.ones((h, w), dtype=np.uint8)
        rim_zone[rim_px : h - rim_px, rim_px : w - rim_px] = 0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        for lbl in range(1, num_labels):
            cx, cy, cw, ch, area = stats[lbl]
            touches_left = cx <= 1
            touches_right = (cx + cw) >= (w - 2)
            touches_top = cy <= 1
            touches_bottom = (cy + ch) >= (h - 2)
            if not (touches_left or touches_right or touches_top or touches_bottom):
                continue

            fill_ratio = area / float(max(1, cw * ch))
            is_thin_edge_strip = (
                ((touches_left or touches_right) and cw < w * 0.06)
                or ((touches_top or touches_bottom) and ch < h * 0.05)
            )
            is_heavy_scanner_border = (
                ((touches_left or touches_right) and cw < w * 0.12 and ch > h * 0.4 and fill_ratio > 0.55)
                or ((touches_top or touches_bottom) and ch < h * 0.10 and cw > w * 0.4 and fill_ratio > 0.55)
            )
            is_tiny_edge_speck = area < 80

            # Rim-fraction test catches L-shaped, U-shaped, and 4-sided O-shaped thin scanner borders
            # whose combined bbox is huge (e.g., 800x564 on p-37) while >=78% of pixels sit inside the outer rim!
            is_perimeter_frame = False
            if not (is_thin_edge_strip or is_heavy_scanner_border or is_tiny_edge_speck):
                comp_mask = labels[cy : cy + ch, cx : cx + cw] == lbl
                in_rim = int(np.count_nonzero(comp_mask & (rim_zone[cy : cy + ch, cx : cx + cw] > 0)))
                rim_fraction = in_rim / float(max(1, area))
                if rim_fraction >= 0.78:
                    is_perimeter_frame = True

            if is_thin_edge_strip or is_heavy_scanner_border or is_tiny_edge_speck or is_perimeter_frame:
                ink[labels == lbl] = 0

        return ink, inverted

    # ------------------------------------------------------------------
    # Step 3: Running Header & Page Number Band Isolation
    # ------------------------------------------------------------------
    def _extract_header_footer_bands(
        self, ink_mask: np.ndarray, w: int, h: int
    ) -> tuple[list[list[int]], list[list[int]], int, int]:
        # Ignore outermost 8px left/right margins when projecting rows so stray edge flecks can't block gaps
        margin_x = min(8, w // 20)
        h_proj = np.mean(ink_mask[:, margin_x : w - margin_x], axis=1)
        header_boxes: list[list[int]] = []
        footer_boxes: list[list[int]] = []

        # --- Top band: find first ink row within top 5%, then clean gap >= 5px below it ---
        body_y1 = 0
        top_scan_end = int(h * 0.055)
        top_ink_rows = np.where(h_proj[:top_scan_end] > 0.002)[0]
        if len(top_ink_rows) > 0:
            first_y = int(top_ink_rows[0])
            gap_y = self._find_first_clean_h_gap(h_proj, first_y + 4, int(h * 0.075), min_gap=5)
            if gap_y is not None:
                band_ink_rows = np.where(h_proj[first_y:gap_y] > 0.002)[0]
                if len(band_ink_rows) > 0 and (int(band_ink_rows[-1]) + 1) <= int(h * 0.030):
                    cand = self._split_horizontal_band_boxes(ink_mask, first_y, gap_y, min_gap_x=int(w * 0.06))
                    # Running header has 1-2 short boxes in the top band (left/right page title)
                    if 1 <= len(cand) <= 3:
                        header_boxes = cand
                        body_y1 = gap_y

        # --- Bottom band: find last ink row in bottom 6%, then clean gap >= 4px above it ---
        body_y2 = h
        bot_scan_start = int(h * 0.940)
        bot_ink_rows = np.where(h_proj[bot_scan_start:] > 0.001)[0]
        if len(bot_ink_rows) > 0:
            last_y = bot_scan_start + int(bot_ink_rows[-1])
            # Search backwards above last_y for a clean blank gap of >= 4px
            search_up_limit = max(int(h * 0.925), last_y - int(h * 0.038))
            run = 0
            bot_gap = None
            for y in range(last_y - 1, search_up_limit, -1):
                if h_proj[y] <= 0.0015:
                    run += 1
                    if run >= 4:
                        bot_gap = y
                        break
                else:
                    run = 0
            if bot_gap is not None:
                bot_boxes = self._split_horizontal_band_boxes(ink_mask, bot_gap, h, min_gap_x=int(w * 0.04))
                if len(bot_boxes) == 1:
                    bx1, by1, bx2, by2 = bot_boxes[0]
                    cx = 0.5 * (bx1 + bx2) / w
                    if (bx2 - bx1) < w * 0.14 and (by2 - by1) < h * 0.025 and 0.35 <= cx <= 0.65:
                        footer_boxes = bot_boxes
                        body_y2 = bot_gap

        return header_boxes, footer_boxes, body_y1, body_y2

    @staticmethod
    def _find_first_clean_h_gap(h_proj: np.ndarray, start: int, end: int, min_gap: int = 5) -> Optional[int]:
        run = 0
        for y in range(start, min(end, len(h_proj))):
            if h_proj[y] <= 0.002:
                run += 1
                if run >= min_gap:
                    return y
            else:
                run = 0
        return None

    @staticmethod
    def _find_last_clean_h_gap(h_proj: np.ndarray, start: int, end: int, min_gap: int = 5) -> Optional[int]:
        run = 0
        best = None
        for y in range(start, min(end, len(h_proj))):
            if h_proj[y] <= 0.002:
                run += 1
                if run >= min_gap:
                    best = y
            else:
                run = 0
        return best

    @staticmethod
    def _split_horizontal_band_boxes(
        ink_mask: np.ndarray, y1: int, y2: int, min_gap_x: int = 30
    ) -> list[list[int]]:
        band = ink_mask[y1:y2, :]
        v_proj = np.any(band, axis=0)
        xs = np.where(v_proj)[0]
        if len(xs) == 0:
            return []

        boxes = []
        seg_start = int(xs[0])
        prev = int(xs[0])
        for x in xs[1:]:
            x = int(x)
            if x - prev > min_gap_x:
                boxes.append((seg_start, prev + 1))
                seg_start = x
            prev = x
        boxes.append((seg_start, prev + 1))

        out = []
        for bx1, bx2 in boxes:
            sub = band[:, bx1:bx2]
            ys = np.where(np.any(sub, axis=1))[0]
            if len(ys) == 0:
                continue
            by1 = y1 + int(ys[0])
            by2 = y1 + int(ys[-1]) + 1
            if (bx2 - bx1) >= 4 and (by2 - by1) >= 4:
                out.append([bx1, by1, bx2, by2])
        return out

    # ------------------------------------------------------------------
    # Step 4: Anisotropic Word-Blob Body Orientation Detection (0° vs 90°)
    # ------------------------------------------------------------------
    def _detect_body_orientation(self, body_mask: np.ndarray) -> tuple[int, dict[str, Any]]:
        """
        Determines whether body text runs horizontally (0°) or vertically (90°-rotated landscape table).
        Method: Isolate character-sized connected components (ignoring large art & long lines),
        then compare horizontal vs vertical morphological dilation merging:
          - Upright text merges strongly under horizontal dilation (7x1) -> fewer CCs & wider aspect ratio
          - 90°-rotated text merges strongly under vertical dilation (1x7) -> fewer CCs & taller aspect ratio
        """
        h, w = body_mask.shape
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(body_mask, connectivity=8)

        # Keep only character-sized components (avoid illustrations and ruling lines skewing stats)
        char_mask = np.zeros_like(body_mask)
        char_count = 0
        for lbl in range(1, num_labels):
            cx, cy, cw, ch, area = stats[lbl]
            if 2 <= cw <= 20 and 2 <= ch <= 20 and 5 <= area <= 250:
                char_mask[cy : cy + ch, cx : cx + cw] |= (labels[cy : cy + ch, cx : cx + cw] == lbl).astype(np.uint8)
                char_count += 1

        if char_count < 40:
            return 0, {"char_count": char_count, "decision": "too_few_chars"}

        # Compact 5px kernel bridges inter-character gaps WITHOUT bridging inter-line spacing:
        # Upright text -> cc_v / cc_h ~ 3.0–4.3; 90°-rotated text -> cc_v / cc_h ~ 0.35–0.55!
        dil_h = cv2.dilate(char_mask, np.ones((1, 5), np.uint8), iterations=1)
        dil_v = cv2.dilate(char_mask, np.ones((5, 1), np.uint8), iterations=1)

        n_h, _, stats_h, _ = cv2.connectedComponentsWithStats(dil_h, connectivity=8)
        n_v, _, stats_v, _ = cv2.connectedComponentsWithStats(dil_v, connectivity=8)

        ar_h = float(np.median([s[2] / max(1.0, s[3]) for s in stats_h[1:]])) if n_h > 1 else 1.0
        ar_v = float(np.median([s[3] / max(1.0, s[2]) for s in stats_v[1:]])) if n_v > 1 else 1.0

        cc_ratio = (n_v - 1) / float(max(1, n_h - 1))
        ar_ratio = ar_v / max(0.01, ar_h)

        is_rotated_90 = cc_ratio < 0.75
        diag = {
            "char_count": char_count,
            "cc_after_h_dilate": n_h - 1,
            "cc_after_v_dilate": n_v - 1,
            "cc_ratio_v_over_h": round(cc_ratio, 3),
            "aspect_ratio_v_over_h": round(ar_ratio, 3),
            "detected_deg": 90 if is_rotated_90 else 0,
        }
        return (90 if is_rotated_90 else 0), diag

    # ------------------------------------------------------------------
    # Step 5: Slime-Mold / Large-Contour Illustration Pre-Masking
    # ------------------------------------------------------------------
    def _detect_illustrations(
        self, body_mask: np.ndarray, body_gray: Optional[np.ndarray] = None
    ) -> tuple[list[list[int]], list[list[int]]]:
        """
        Identifies illustrations (cartoons, dice rows, full ink drawings) via large non-line
        connected ink contours ("Slime Mold seeds"), while separating out light-grey shaded
        table bands (e.g., Player's Handbook alternating-row tables) into `shaded_table_boxes`.
        """
        h, w = body_mask.shape
        # On normal text/table pages (<28% ink — never dark dungeon maps like DMG p-96!), erase ONLY
        # thin (<=4px) horizontal/vertical table ruling lines BEFORE art-seed CC analysis so a 1-2px
        # horizontal table rule touching a single text row (DMG p-77) never fuses into a fake `illustration`!
        if float(np.mean(body_mask)) < 0.28:
            thick_blob = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
            h_line_raw = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, np.ones((1, max(60, int(w * 0.14))), np.uint8))
            v_line_raw = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, np.ones((max(60, int(h * 0.10)), 1), np.uint8))
            h_thin = cv2.dilate(((h_line_raw > 0) & (thick_blob == 0)).astype(np.uint8), np.ones((3, 1), np.uint8), iterations=1)
            v_thin = cv2.dilate(((v_line_raw > 0) & (thick_blob == 0)).astype(np.uint8), np.ones((1, 3), np.uint8), iterations=1)
            art_scan_mask = ((body_mask > 0) & (h_thin == 0) & (v_thin == 0)).astype(np.uint8)
        else:
            art_scan_mask = body_mask
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(art_scan_mask, connectivity=8)

        seed_mask = np.zeros_like(body_mask)
        shaded_boxes: list[list[int]] = []
        min_art_dim = max(22, int(w * 0.028))  # ~22px at work_w=800 (well above body text height ~10-14px)

        for lbl in range(1, num_labels):
            cx, cy, cw, ch, area = stats[lbl]
            # Exclude straight thin horizontal/vertical ruling lines
            aspect = max(cw / max(1.0, ch), ch / max(1.0, cw))
            if aspect > 8.5 and min(cw, ch) <= 8:
                continue

            # Detect light-grey shaded table row bands (wide uniform light-grey strips with dark text on top)
            # Measure non-text pixels (`>= 105`) and dark ink fraction (`< 105`) so 3-6 row shaded tables
            # (DMG p-76 Assassins / Monsters / Undead, PHB p-20) NEVER become `illustration`!
            fill_ratio = area / float(max(1, cw * ch))
            if body_gray is not None and cw > w * 0.28 and ch <= int(h * 0.15) and fill_ratio > 0.42:
                roi_g = body_gray[cy : cy + ch, cx : cx + cw]
                bg_pix = roi_g[roi_g >= 105]
                dark_frac = float(np.mean(roi_g < 105))
                if bg_pix.size >= 25 and float(np.median(bg_pix)) > 140.0 and float(np.std(bg_pix)) < 42.0 and dark_frac < 0.15:
                    shaded_boxes.append([int(cx), int(cy), int(cx + cw), int(cy + ch)])
                    continue

            # Large continuous ink contour = artwork!
            if (cw >= min_art_dim and ch >= int(min_art_dim * 0.75) and area >= 180) or (
                ch >= int(min_art_dim * 1.45) and cw >= 14 and area >= 160
            ):
                seed_mask[cy : cy + ch, cx : cx + cw] |= (
                    labels[cy : cy + ch, cx : cx + cw] == lbl
                ).astype(np.uint8)

        shaded_merged = self._merge_overlapping_boxes(shaded_boxes, pad=18)

        if not np.any(seed_mask):
            return [], shaded_merged

        # Merge nearby art contours belonging to the same illustration (e.g., 5 polyhedral dice on p-10,
        # or cartoon characters + hatching on p-35, or demon + grass + Darlene signature on p-230)
        kx = max(18, int(w * 0.062))
        ky = max(11, int(w * 0.022))
        closed = cv2.morphologyEx(seed_mask, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))

        n_art, _, art_stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        art_boxes: list[list[int]] = []
        for i in range(1, n_art):
            ax, ay, aw, ah, _ = art_stats[i]
            if aw < w * 0.07 and ah < h * 0.04:
                continue
            if aw * ah < (w * h * 0.004):
                continue

            pad_x = int(w * 0.015)
            pad_y = int(w * 0.012)
            rx1 = max(0, ax - pad_x)
            ry1 = max(0, ay - pad_y)
            rx2 = min(w, ax + aw + pad_x)
            ry2 = min(h, ay + ah + pad_y)

            expanded = self._expand_art_to_nearby_non_text(body_mask, [rx1, ry1, rx2, ry2])
            art_boxes.append(expanded)

        return self._merge_overlapping_boxes(art_boxes, pad=4), shaded_merged

    def _expand_art_to_nearby_non_text(self, body_mask: np.ndarray, box: list[int]) -> list[int]:
        """Tight-trims the art box and absorbs non-text hatching/ground strokes touching its halo."""
        h, w = body_mask.shape
        x1, y1, x2, y2 = box
        # Trim strictly to ink inside box
        sub = body_mask[y1:y2, x1:x2]
        ys, xs = np.where(sub)
        if len(ys) == 0:
            return box
        return [
            max(0, x1 + int(xs.min()) - 2),
            max(0, y1 + int(ys.min()) - 2),
            min(w, x1 + int(xs.max()) + 3),
            min(h, y1 + int(ys.max()) + 3),
        ]

    # ------------------------------------------------------------------
    # Step 6: Semantic Strict-Brush Line Crawler + Texture Filter (xycut.htm)
    # ------------------------------------------------------------------
    def _extract_and_erase_lines(
        self, body_mask: np.ndarray, art_boxes: list[list[int]]
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """
        Fast vectorized + brush-verified line extractor inspired directly by tools/xycut.htm.
        Protects all detected illustration regions from line erasure.
        """
        h, w = body_mask.shape
        work_mask = body_mask.copy()

        # Zero out protected art boxes for line search only
        search_mask = body_mask.copy()
        for ax1, ay1, ax2, ay2 in art_boxes:
            search_mask[ay1:ay2, ax1:ax2] = 0

        min_h_len = max(40, int(w * self.cfg.min_line_len_pct))
        min_v_len = max(40, int(h * self.cfg.min_line_len_pct))
        max_thick = max(3, int(round(6 * (w / 500.0))))

        lines: list[dict[str, Any]] = []

        # Morphological opening extracts candidate solid thin lines instantly in C++ (OpenCV)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))

        h_open = cv2.morphologyEx(search_mask, cv2.MORPH_OPEN, h_kernel)
        v_open = cv2.morphologyEx(search_mask, cv2.MORPH_OPEN, v_kernel)

        for axis, opened in [("horizontal", h_open), ("vertical", v_open)]:
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            for i in range(1, n_lbl):
                lx, ly, lw, lh, _ = stats[i]
                thick = lh if axis == "horizontal" else lw
                length = lw if axis == "horizontal" else lh
                if thick > max_thick:
                    continue
                if self._is_text_texture(search_mask, lx, ly, lw, lh, "h" if axis == "horizontal" else "v"):
                    continue
                lines.append(
                    {
                        "axis": axis,
                        "semantic_type": "solid_line",
                        "bbox": [int(lx), int(ly), int(lx + lw), int(ly + lh)],
                    }
                )
                # Erase line from XY-Cut working mask so it acts as a clean whitespace dam
                ex1 = max(0, lx - 2)
                ey1 = max(0, ly - 2)
                ex2 = min(w, lx + lw + 2)
                ey2 = min(h, ly + lh + 2)
                work_mask[ey1:ey2, ex1:ex2] = 0

        return lines, work_mask

    @staticmethod
    def _is_text_texture(mask: np.ndarray, rx: int, ry: int, rw: int, rh: int, axis: str) -> bool:
        """Exact port of xycut.htm Innovation 2: stroke transition counter."""
        sub = mask[ry : ry + rh, rx : rx + rw]
        if sub.size == 0:
            return False
        length = rw if axis == "h" else rh
        # Count 0 -> 1 transitions along the line axis for each row/col
        if axis == "h":
            transitions = np.sum((sub[:, 1:] == 1) & (sub[:, :-1] == 0), axis=1)
        else:
            transitions = np.sum((sub[1:, :] == 1) & (sub[:-1, :] == 0), axis=0)
        max_strokes = int(np.max(transitions)) if transitions.size > 0 else 0
        max_allowed = max(12, length / 20.0)
        return max_strokes > max_allowed

    # ------------------------------------------------------------------
    # Step 7 & 8: Adaptive Recursive XY-Cut + Center Anchor + Table Re-Merge
    # ------------------------------------------------------------------
    def _run_adaptive_xy_cut(
        self,
        xy_mask: np.ndarray,
        orig_body_mask: np.ndarray,
        art_boxes: list[list[int]],
        min_col_gutter: int,
        min_row_gutter: int,
        shaded_table_boxes: Optional[list[list[int]]] = None,
        body_gray: Optional[np.ndarray] = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        shaded_table_boxes = shaded_table_boxes or []
        h, w = xy_mask.shape
        groups: list[dict[str, Any]] = []
        group_counter = 0

        def trim(rx: int, ry: int, rw: int, rh: int, mask_arr: Optional[np.ndarray] = None) -> Optional[tuple[int, int, int, int]]:
            m = xy_mask if mask_arr is None else mask_arr
            sub = m[ry : ry + rh, rx : rx + rw]
            ys, xs = np.where(sub)
            if len(ys) == 0:
                return None
            tx1 = max(rx, rx + int(xs.min()) - 1)
            ty1 = max(ry, ry + int(ys.min()) - 1)
            tx2 = min(rx + rw, rx + int(xs.max()) + 2)
            ty2 = min(ry + rh, ry + int(ys.max()) + 2)
            return tx1, ty1, tx2 - tx1, ty2 - ty1

        def find_gaps(rx: int, ry: int, rw: int, rh: int, axis: str, min_gap: int, noise_tol: float, mask_arr: Optional[np.ndarray] = None):
            m = xy_mask if mask_arr is None else mask_arr
            sub = m[ry : ry + rh, rx : rx + rw]
            if sub.size == 0:
                return []
            profile = np.mean(sub, axis=0) if axis == "v" else np.mean(sub, axis=1)
            length = len(profile)
            gaps = []
            in_gap = False
            g_start = 0
            for i in range(length):
                if profile[i] <= noise_tol:
                    if not in_gap:
                        in_gap = True
                        g_start = i
                else:
                    if in_gap:
                        in_gap = False
                        g_size = i - g_start
                        if g_start > 2 and i < length - 2 and g_size >= min_gap:
                            gaps.append({"start": g_start, "size": g_size})
            return gaps

        def matching_art_box(bx1: int, by1: int, bx2: int, by2: int) -> Optional[list[int]]:
            area_b = max(1, (bx2 - bx1) * (by2 - by1))
            for ab in art_boxes:
                ix1, iy1 = max(bx1, ab[0]), max(by1, ab[1])
                ix2, iy2 = min(bx2, ab[2]), min(by2, ab[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    area_a = max(1, (ab[2] - ab[0]) * (ab[3] - ab[1]))
                    # If this region is essentially an illustration (without absorbing adjacent text/footnotes above/below!), stop splitting!
                    tight_vert = (by1 >= ab[1] - 18) and (by2 <= ab[3] + 18)
                    if tight_vert and (inter / area_b > 0.72 or (inter / area_a > 0.88 and area_b < area_a * 1.15)):
                        return ab
            return None

        def matching_shaded_box(bx1: int, by1: int, bx2: int, by2: int) -> Optional[list[int]]:
            area_b = max(1, (bx2 - bx1) * (by2 - by1))
            for sb in shaded_table_boxes:
                ix1, iy1 = max(bx1, sb[0]), max(by1, sb[1])
                ix2, iy2 = min(bx2, sb[2]), min(by2, sb[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    area_s = max(1, (sb[2] - sb[0]) * (sb[3] - sb[1]))
                    # Require tight vertical bounds (just like matching_art_box!) so shaded tables
                    # NEVER swallow Table Titles above or Table Notes below!
                    tight_vert = (by1 >= sb[1] - 10) and (by2 <= sb[3] + 10)
                    if tight_vert and (inter / area_b > 0.78 or (inter / area_s > 0.88 and area_b < area_s * 1.15)):
                        return sb
            return None

        def make_leaf(x: int, y: int, rw: int, rh: int, parent_id: Optional[str], forced_role: Optional[str] = None):
            x, y, rw, rh = int(x), int(y), int(rw), int(rh)
            sub = orig_body_mask[y : y + rh, x : x + rw]
            density = float(np.mean(sub)) if sub.size > 0 else 0.0
            role = forced_role
            if role is None:
                # If this leaf overlaps strongly with a shaded alternating-row table band -> table!
                bx1, by1, bx2, by2 = x, y, x + rw, y + rh
                b_area = max(1, rw * rh)
                for sb in shaded_table_boxes:
                    ix1, iy1 = max(bx1, sb[0]), max(by1, sb[1])
                    ix2, iy2 = min(bx2, sb[2]), min(by2, sb[3])
                    if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1)) / b_area > 0.25:
                        role = "table"
                        break
            if role is None:
                role = self._classify_leaf_role(orig_body_mask, [x, y, x + rw, y + rh], density, w, h, body_gray=body_gray)
            return {
                "type": "leaf",
                "role": role,
                "bbox": [x, y, x + rw, y + rh],
                "density": density,
                "parent_group_id": parent_id,
                "meta": {},
            }

        def recurse(rx: int, ry: int, rw: int, rh: int, depth: int, parent_id: Optional[str], mask_arr: Optional[np.ndarray] = None) -> Optional[dict]:
            nonlocal group_counter
            m_cur = xy_mask if mask_arr is None else mask_arr
            trimmed = trim(rx, ry, rw, rh, mask_arr=m_cur)
            if not trimmed:
                return None
            tx, ty, tw, th = trimmed

            # Never slice inside a protected illustration or grey-shaded table!
            art_match = matching_art_box(tx, ty, tx + tw, ty + th)
            if art_match is not None:
                ux1, uy1 = min(tx, art_match[0]), min(ty, art_match[1])
                ux2, uy2 = max(tx + tw, art_match[2]), max(ty + th, art_match[3])
                return make_leaf(ux1, uy1, ux2 - ux1, uy2 - uy1, parent_id, forced_role="illustration")

            shade_match = matching_shaded_box(tx, ty, tx + tw, ty + th)
            if shade_match is not None:
                ux1, uy1 = min(tx, shade_match[0]), min(ty, shade_match[1])
                ux2, uy2 = max(tx + tw, shade_match[2]), max(ty + th, shade_match[3])
                return make_leaf(ux1, uy1, ux2 - ux1, uy2 - uy1, parent_id, forced_role="table")

            if depth >= self.cfg.max_depth:
                return make_leaf(tx, ty, tw, th, parent_id)

            if self.cfg.adaptive_noise:
                local_v_tol = max(0.002, min(0.018, 8.0 / max(1, th)))
                local_h_tol = max(0.001, min(0.003, 2.0 / max(1, tw)))
            else:
                local_v_tol = local_h_tol = self.cfg.base_noise_tol

            protected_boxes = art_boxes + shaded_table_boxes

            def get_safe_v_gaps():
                # Strategy 2: In ANY full-width zone (`tw > 0.72*W`), first check for dominant 2-column
                # center gutter (with 1-line bridge tolerance) so full-width bands never zipper!
                if tw > w * 0.72 and th >= 90:
                    dom = self.strategy_pipeline.find_center_gutter(
                        m_cur, tx, ty, tw, th, w, protected_boxes, min_col_gutter
                    )
                    if dom is not None:
                        return [dom]

                vg = find_gaps(tx, ty, tw, th, "v", min_col_gutter, local_v_tol, mask_arr=m_cur)
                if th < 24:
                    return []
                if depth == 0 and tw > w * 0.75 and len(vg) > 1:
                    center_gaps = [
                        g for g in vg if 0.42 * w <= (tx + g["start"] + g["size"] / 2.0) <= 0.58 * w
                    ]
                    if center_gaps:
                        vg = [max(center_gaps, key=lambda g: g["size"])]
                return [
                    g for g in vg
                    if not any(
                        pb[0] + 6 < (tx + g["start"] + g["size"] // 2) < pb[2] - 6
                        and not (ty + th <= pb[1] or ty >= pb[3])
                        for pb in protected_boxes
                    )
                ]

            def get_safe_h_gaps():
                hg = find_gaps(tx, ty, tw, th, "h", min_row_gutter, local_h_tol, mask_arr=m_cur)
                return [
                    g for g in hg
                    if not any(
                        pb[1] + 6 < (ty + g["start"] + g["size"] // 2) < pb[3] - 6
                        and not (tx + tw <= pb[0] or tx >= pb[2])
                        for pb in protected_boxes
                    )
                ]

            prefer_horizontal = (depth >= 1 and tw < w * 0.65)
            axis: Optional[str] = None
            gaps: list[dict[str, int]] = []

            if prefer_horizontal:
                h_gaps = get_safe_h_gaps()
                if h_gaps:
                    axis, gaps = "h", h_gaps
                else:
                    v_gaps = get_safe_v_gaps()
                    if v_gaps:
                        axis, gaps = "v", v_gaps
            else:
                v_gaps = get_safe_v_gaps()
                if v_gaps:
                    axis, gaps = "v", v_gaps
                else:
                    h_gaps = get_safe_h_gaps()
                    if h_gaps:
                        axis, gaps = "h", h_gaps

            if not axis or not gaps:
                # Dead-end wrap-around illustration/shaded-table carving (fixes DMG p-174 bottom third!):
                # If a protected art/shaded box sits inside this region covering 10%..68% of its area,
                # carve it out as an atomic leaf and recurse cleanly on the residual non-art mask!
                reg_area = max(1, tw * th)
                embedded: list[tuple[str, list[int]]] = []
                for role_tag, plist in (("illustration", art_boxes), ("table", shaded_table_boxes)):
                    for pb in plist:
                        ix1, iy1 = max(tx, pb[0]), max(ty, pb[1])
                        ix2, iy2 = min(tx + tw, pb[2]), min(ty + th, pb[3])
                        if ix2 > ix1 and iy2 > iy1:
                            ov_ratio = ((ix2 - ix1) * (iy2 - iy1)) / float(reg_area)
                            if 0.08 <= ov_ratio <= 0.68:
                                embedded.append((role_tag, [ix1, iy1, ix2, iy2]))
                if embedded and depth < self.cfg.max_depth:
                    res_mask = m_cur.copy()
                    carved_children: list[dict[str, Any]] = []
                    for rtag, eb in embedded:
                        res_mask[eb[1] : eb[3], eb[0] : eb[2]] = 0
                        carved_children.append(
                            make_leaf(eb[0], eb[1], eb[2] - eb[0], eb[3] - eb[1], parent_id, forced_role=rtag)
                        )
                    rem_node = recurse(tx, ty, tw, th, depth + 1, parent_id, mask_arr=res_mask)
                    if rem_node is not None:
                        carved_children.append(rem_node)
                    return {
                        "type": "v_group" if tw > th else "h_group",
                        "id": f"carve_{tx}_{ty}",
                        "bbox": [tx, ty, tx + tw, ty + th],
                        "children": carved_children,
                    }
                return make_leaf(tx, ty, tw, th, parent_id)

            group_counter += 1
            gid = f"group_{group_counter}"
            g_type = "v_group" if axis == "v" else "h_group"
            groups.append({"id": gid, "type": g_type, "bbox": [tx, ty, tx + tw, ty + th]})

            children = []
            cur = tx if axis == "v" else ty
            end = (tx + tw) if axis == "v" else (ty + th)
            for g in gaps:
                g_abs = (tx if axis == "v" else ty) + g["start"]
                if g_abs > cur:
                    if axis == "v":
                        ch_node = recurse(cur, ty, g_abs - cur, th, depth + 1, gid, mask_arr=m_cur)
                    else:
                        ch_node = recurse(tx, cur, tw, g_abs - cur, depth + 1, gid, mask_arr=m_cur)
                    if ch_node:
                        children.append(ch_node)
                cur = g_abs + g["size"]
            if end > cur:
                if axis == "v":
                    ch_node = recurse(cur, ty, end - cur, th, depth + 1, gid, mask_arr=m_cur)
                else:
                    ch_node = recurse(tx, cur, tw, end - cur, depth + 1, gid, mask_arr=m_cur)
                if ch_node:
                    children.append(ch_node)

            if not children:
                return make_leaf(tx, ty, tw, th, parent_id)

            # STEP 8: Borderless Table Column Re-Aggregation (supports single-col AND full-width >=3-col matrices!)
            allow_table_merge = (tw < w * 0.62) or (len(children) >= 3)
            if axis == "v" and allow_table_merge and self._is_split_borderless_table(orig_body_mask, children, w):
                all_boxes = [c["bbox"] for c in children]
                mx1 = min(b[0] for b in all_boxes)
                my1 = min(b[1] for b in all_boxes)
                mx2 = max(b[2] for b in all_boxes)
                my2 = max(b[3] for b in all_boxes)
                sub = orig_body_mask[my1:my2, mx1:mx2]
                density = float(np.mean(sub)) if sub.size > 0 else 0.0
                return {
                    "type": "leaf",
                    "role": "table",
                    "bbox": [mx1, my1, mx2, my2],
                    "density": density,
                    "parent_group_id": parent_id,
                    "meta": {"merged_columns": len(children)},
                }

            return {
                "type": g_type,
                "id": gid,
                "bbox": [tx, ty, tx + tw, ty + th],
                "children": children,
            }

        # Strategy 2: Horizontal Zone Decomposition around full-width art / shaded-table anchors!
        zones = self.strategy_pipeline.build_zones(h, w, art_boxes, shaded_table_boxes)
        zone_nodes: list[dict[str, Any]] = []
        for z in zones:
            if z["kind"] == "anchor":
                ab = z["bbox"]
                zone_nodes.append(
                    make_leaf(ab[0], ab[1], ab[2] - ab[0], ab[3] - ab[1], None, forced_role=z["role"])
                )
                # Sparse Diagonal Illustration Corner Recovery (e.g. DMG p-75 sword over Table I.B!):
                # When a wide illustration's rectangular bbox encloses disconnected text/table blocks
                # tucked into an empty bottom corner beneath a diagonal contour, recover them cleanly!
                if z["role"] == "illustration" and (ab[2] - ab[0]) > w * 0.55 and (ab[3] - ab[1]) >= 90:
                    ax1, ay1, ax2, ay2 = ab
                    sub_m = orig_body_mask[ay1:ay2, ax1:ax2]
                    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(sub_m, connectivity=8)
                    art_cc_mask = np.zeros_like(sub_m)
                    min_ad = max(22, int(w * 0.028))
                    for cid in range(1, n_cc):
                        cx, cy, cw, ch, area = st[cid]
                        if (cw >= min_ad and ch >= int(min_ad * 0.75) and area >= 180) or (
                            ch >= int(min_ad * 1.45) and cw >= 14 and area >= 160
                        ):
                            art_cc_mask[cy : cy + ch, cx : cx + cw] |= (lbls[cy : cy + ch, cx : cx + cw] == cid).astype(np.uint8)
                    art_fill = float(np.mean(art_cc_mask))
                    if 0.01 < art_fill < 0.25:
                        art_dil = cv2.dilate(art_cc_mask, np.ones((11, 15), np.uint8), iterations=1)
                        non_art = ((sub_m > 0) & (art_dil == 0)).astype(np.uint8)
                        # Check bottom-left and bottom-right half-columns for independent text/table clusters
                        ah = ay2 - ay1
                        mid_x = max(1, int(w * 0.50) - ax1)
                        y_low = int(ah * 0.32)
                        for qx1, qx2 in ((0, min(ax2 - ax1, mid_x)), (min(ax2 - ax1, mid_x), ax2 - ax1)):
                            if qx2 - qx1 < 120:
                                continue
                            q_art = art_cc_mask[y_low:, qx1:qx2]
                            q_txt = non_art[y_low:, qx1:qx2]
                            if float(np.mean(q_art)) < 0.015 and int(np.sum(q_txt)) >= 450:
                                # Split recovered corner text vertically by horizontal gaps
                                hp = np.mean(q_txt, axis=1)
                                in_b = False
                                bs = 0
                                sub_bands = []
                                for ry in range(len(hp)):
                                    if hp[ry] > 0.004 and not in_b:
                                        in_b = True
                                        bs = ry
                                    elif hp[ry] <= 0.004 and in_b:
                                        # Only close band if blank gap >= 7px
                                        nxt_ink = next((k for k in range(ry, min(len(hp), ry + 7)) if hp[k] > 0.004), None)
                                        if nxt_ink is None:
                                            if ry - bs >= 8:
                                                sub_bands.append((bs, ry))
                                            in_b = False
                                if in_b and len(hp) - bs >= 8:
                                    sub_bands.append((bs, len(hp)))
                                for by_s, by_e in sub_bands:
                                    b_sub = q_txt[by_s:by_e, :]
                                    xs_b = np.where(np.any(b_sub > 0, axis=0))[0]
                                    if len(xs_b) < 20:
                                        continue
                                    rx1 = ax1 + qx1 + int(xs_b[0])
                                    rx2 = ax1 + qx1 + int(xs_b[-1]) + 1
                                    ry1 = ay1 + y_low + by_s
                                    ry2 = ay1 + y_low + by_e
                                    if (rx2 - rx1) >= 80 and (ry2 - ry1) >= 8:
                                        zone_nodes.append(
                                            make_leaf(rx1, ry1, rx2 - rx1, ry2 - ry1, None, forced_role=None)
                                        )
            else:
                z_root = recurse(0, z["y1"], w, z["y2"] - z["y1"], 0, None)
                if z_root:
                    zone_nodes.append(z_root)

        leaves: list[dict[str, Any]] = []

        def flatten_reading_order(node: Optional[dict]):
            if not node:
                return
            if node["type"] == "leaf":
                leaves.append(node)
                return
            children = node.get("children", [])
            if node["type"] == "h_group":
                children = sorted(children, key=lambda c: c["bbox"][1])
            else:
                children = sorted(children, key=lambda c: c["bbox"][0])
            for c in children:
                flatten_reading_order(c)

        for zn in zone_nodes:
            flatten_reading_order(zn)

        # Strategies 3 & 4: Bottom-Up Small-Block Matrix Reconstitution + Intra-Block Column-Hole Classifier
        ctx = LayoutContext(
            body_mask=orig_body_mask,
            body_gray=body_gray,
            page_w=w,
            page_h=h,
            art_boxes=art_boxes,
            shaded_table_boxes=shaded_table_boxes,
        )
        leaves = self.strategy_pipeline.post_process_leaves(leaves, ctx)
        # Deduplicate near-identical leaf boxes (IoU > 0.85) AND redundant inner same-role fragments
        # (e.g. a small table chunk 100% contained inside its full table box!)
        dedup_leaves: list[dict[str, Any]] = []
        # Sort larger areas first when checking containment so outer container always wins,
        # while preserving original reading order!
        drop_idx: set[int] = set()
        for i, la in enumerate(leaves):
            if i in drop_idx:
                continue
            a = la["bbox"]
            aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
            for j, lb in enumerate(leaves):
                if j <= i or j in drop_idx:
                    continue
                b = lb["bbox"]
                ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                    iou = inter / float(aa + ba - inter)
                    if iou > 0.85:
                        drop_idx.add(j if aa >= ba else i)
                        if i in drop_idx:
                            break
                    elif la.get("role") == lb.get("role") and inter / float(min(aa, ba)) > 0.85:
                        # Drop the smaller redundant inner same-role fragment!
                        if aa >= ba:
                            drop_idx.add(j)
                        else:
                            drop_idx.add(i)
                            break
        dedup_leaves = [lf for idx_k, lf in enumerate(leaves) if idx_k not in drop_idx]

        return dedup_leaves, groups

    def _is_split_borderless_table(
        self, body_mask: np.ndarray, children: list[dict], page_w: int
    ) -> bool:
        """
        Detects when a vertical_group inside a single page column actually represents
        side-by-side columns of a borderless table (e.g., Dice Score | Monster | Number).
        """
        if len(children) < 2:
            return False
        # Never merge if any child is an illustration
        if any(c.get("role") == "illustration" for c in children):
            return False

        boxes = [c["bbox"] for c in children]
        min_y = min(b[1] for b in boxes)
        max_y = max(b[3] for b in boxes)
        span_h = max(1, max_y - min_y)

        # Check vertical alignment: do children occupy overlapping vertical ranges?
        overlaps = []
        for b in boxes:
            overlaps.append((b[3] - b[1]) / float(span_h))
        if float(np.mean(overlaps)) < 0.45:
            return False

        # Check horizontal ink-row alignment between adjacent sibling columns
        profiles = []
        for b in boxes:
            sub = body_mask[min_y:max_y, b[0] : b[2]]
            prof = np.mean(sub, axis=1)
            profiles.append(prof)

        corrs = []
        for i in range(len(profiles) - 1):
            p1, p2 = profiles[i], profiles[i + 1]
            if np.std(p1) > 1e-4 and np.std(p2) > 1e-4:
                c = float(np.corrcoef(p1, p2)[0, 1])
                corrs.append(c)

        # Check tabular widths (at least one narrow column like dice ranges/numbers)
        narrow_cols = sum(1 for b in boxes if (b[2] - b[0]) < page_w * 0.22)

        if narrow_cols >= 1 and (not corrs or max(corrs) > 0.30 or float(np.mean(overlaps)) > 0.70):
            return True
        return False

    # ------------------------------------------------------------------
    # Special Handler: 90°-Rotated Landscape Table Pages (e.g., p-204)
    # ------------------------------------------------------------------
    def _segment_rotated_table_page(
        self,
        body_mask: np.ndarray,
        xy_mask: np.ndarray,
        global_lines: list[dict],
        min_row_gutter: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        On a rotated landscape table page (now rotated upright 90° CW), keep the full table
        intact as a single `table` block while separating any footnote block below a large bottom gap.
        """
        h, w = body_mask.shape
        ys, xs = np.where(body_mask)
        if len(ys) == 0:
            return [], []

        tx1, tx2 = int(xs.min()), int(xs.max()) + 1
        ty1, ty2 = int(ys.min()), int(ys.max()) + 1

        # Look for a major horizontal whitespace gap in the bottom 25% indicating table footnotes
        h_proj = np.mean(body_mask[ty1:ty2, tx1:tx2], axis=1)
        foot_split = None
        search_start = int((ty2 - ty1) * 0.72)
        gap_min = max(min_row_gutter * 2, int((ty2 - ty1) * 0.04))
        run = 0
        for i in range(search_start, len(h_proj)):
            if h_proj[i] <= 0.002:
                run += 1
                if run >= gap_min and foot_split is None:
                    foot_split = ty1 + i
            else:
                run = 0

        nodes = []
        if foot_split is not None and np.any(body_mask[foot_split:ty2, tx1:tx2]):
            # Table block above gap
            sub_t = body_mask[ty1:foot_split, tx1:tx2]
            tys, txs = np.where(sub_t)
            if len(tys) > 0:
                tb = [tx1 + int(txs.min()), ty1 + int(tys.min()), tx1 + int(txs.max()) + 1, ty1 + int(tys.max()) + 1]
                nodes.append(
                    {
                        "type": "leaf",
                        "role": "table",
                        "bbox": tb,
                        "density": float(np.mean(body_mask[tb[1] : tb[3], tb[0] : tb[2]])),
                        "parent_group_id": "group_rot_1",
                        "meta": {"landscape_table": True},
                    }
                )
            # Footnotes below gap
            sub_f = body_mask[foot_split:ty2, tx1:tx2]
            fys, fxs = np.where(sub_f)
            if len(fys) > 0:
                fb = [
                    tx1 + int(fxs.min()),
                    foot_split + int(fys.min()),
                    tx1 + int(fxs.max()) + 1,
                    foot_split + int(fys.max()) + 1,
                ]
                nodes.append(
                    {
                        "type": "leaf",
                        "role": "footnote",
                        "bbox": fb,
                        "density": float(np.mean(body_mask[fb[1] : fb[3], fb[0] : fb[2]])),
                        "parent_group_id": "group_rot_1",
                        "meta": {},
                    }
                )
        else:
            tb = [tx1, ty1, tx2, ty2]
            nodes.append(
                {
                    "type": "leaf",
                    "role": "table",
                    "bbox": tb,
                    "density": float(np.mean(body_mask[ty1:ty2, tx1:tx2])),
                    "parent_group_id": "group_rot_1",
                    "meta": {"landscape_table": True},
                }
            )

        return nodes, [{"id": "group_rot_1", "type": "h_group", "bbox": [tx1, ty1, tx2, ty2]}]

    # ------------------------------------------------------------------
    # Role Classification & Caption/Title Linking
    # ------------------------------------------------------------------
    def _classify_leaf_role(
        self,
        body_mask: np.ndarray,
        bbox: list[int],
        density: float,
        page_w: int,
        page_h: int,
        body_gray: Optional[np.ndarray] = None,
    ) -> str:
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2) / float(max(1, page_w))

        # Centered short title (e.g., AFTERWORD), compact single-line heading, OR bold single-letter
        # alphabetical section divider (e.g. "A", "B", "C", "I", "L", "O" in a Back Index or Glossary!)
        is_centered_title = (0.38 <= cx <= 0.62 and bw < page_w * 0.35 and bh <= int(page_h * 0.025))
        is_compact_header = (bh <= int(page_h * 0.021) and int(page_w * 0.05) <= bw <= int(page_w * 0.42))
        is_single_letter_header = (
            4 <= bw <= int(page_w * 0.032)
            and 8 <= bh <= int(page_h * 0.022)
            and density >= 0.25
        )
        if is_centered_title or is_compact_header or is_single_letter_header:
            return "header"

        # Very dense non-text graphic fallback — NEVER misclassify a uniform light-grey shaded table band as `illustration`!
        if density > 0.55 and bh > int(page_h * 0.05):
            if body_gray is not None and bw >= int(page_w * 0.28):
                roi_g = body_gray[y1:y2, x1:x2]
                if roi_g.size > 0:
                    bg_pix = roi_g[roi_g >= 105]
                    dark_frac = float(np.mean(roi_g < 105))
                    if bg_pix.size >= 25 and float(np.median(bg_pix)) > 140.0 and float(np.std(bg_pix)) < 42.0 and dark_frac < 0.15:
                        return "table"
            return "illustration"

        # Narrow short list/legend block (e.g., "r. = rounds, h. = hours, d. = days")
        if bw < page_w * 0.28 and bh < page_h * 0.08 and density < 0.35:
            return "note_or_legend"

        return "paragraph"

    def _link_captions_and_titles(self, blocks: list[Block]) -> None:
        for i, blk in enumerate(blocks):
            if blk.role != "illustration":
                continue
            bx1, by1, bx2, by2 = blk.work_bbox
            # Check next block in reading order for caption immediately below illustration
            if i + 1 < len(blocks):
                nxt = blocks[i + 1]
                nx1, ny1, nx2, ny2 = nxt.work_bbox
                gap = ny1 - by2
                x_overlap = min(bx2, nx2) - max(bx1, nx1)
                if (
                    nxt.role in ("header", "paragraph", "note_or_legend")
                    and -5 <= gap <= 32
                    and (ny2 - ny1) <= 32
                    and x_overlap > 0
                ):
                    nxt.role = "caption"
                    nxt.relates_to = blk.id

        # Link Table Titles (`header` directly above) AND Table Notes (`note_or_legend` directly below)
        # using spatial X-overlap + Y-gap (works accurately even on 2-column multi-table pages like DMG p-75!).
        tables = [b for b in blocks if b.role == "table"]

        def _x_overlap_ratio(a: list[int], b: list[int]) -> float:
            ov = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            return ov / float(max(1, min(a[2] - a[0], b[2] - b[0])))

        # Pass 1: Link Table Titles (header directly above a table)
        for tbl in tables:
            tx1, ty1, tx2, ty2 = tbl.work_bbox
            best_title = None
            best_gap = 42
            for cand in blocks:
                if cand.id == tbl.id or cand.role not in ("header", "paragraph"):
                    continue
                cx1, cy1, cx2, cy2 = cand.work_bbox
                ch = cy2 - cy1
                gap_above = ty1 - cy2
                if -4 <= gap_above <= best_gap and ch <= 40 and _x_overlap_ratio(tbl.work_bbox, cand.work_bbox) >= 0.35:
                    # Only treat a `paragraph` as a title if it is already `header` or compact 1-2 lines
                    if cand.role == "header" or ch <= 26:
                        # Ensure it isn't actually a note belonging to an even closer table immediately ABOVE cand
                        closer_to_above_tbl = any(
                            other.id != tbl.id
                            and 0 <= (cy1 - other.work_bbox[3]) < gap_above
                            and _x_overlap_ratio(other.work_bbox, cand.work_bbox) >= 0.35
                            for other in tables
                        )
                        if not closer_to_above_tbl:
                            best_gap = gap_above
                            best_title = cand
            if best_title is not None:
                best_title.role = "header"
                best_title.meta["is_table_title"] = True
                best_title.relates_to = tbl.id
                tbl.relates_to = best_title.id

        # Pass 2: Link Table Notes / Legends directly below a table (and fix short notes misclassified as `header`!)
        for tbl in tables:
            tx1, ty1, tx2, ty2 = tbl.work_bbox
            cur_bottom = ty2
            # Allow chaining tightly stacked note lines directly below a table (max 6 consecutive notes)
            for _chain in range(6):
                best_note = None
                best_gap = 36 if _chain == 0 else 20
                for cand in blocks:
                    if cand.id == tbl.id or cand.role in ("table", "illustration", "diagram", "map", "caption"):
                        continue
                    if cand.meta.get("is_table_title"):
                        continue
                    if cand.relates_to == tbl.id:
                        continue
                    cx1, cy1, cx2, cy2 = cand.work_bbox
                    ch = cy2 - cy1
                    gap_below = cy1 - cur_bottom
                    if not (-4 <= gap_below <= best_gap):
                        continue
                    if _x_overlap_ratio(tbl.work_bbox, cand.work_bbox) < 0.35:
                        continue
                    # Do NOT steal a header that is closer to a NEXT table right below it!
                    closer_to_next_tbl = any(
                        other.id != tbl.id
                        and -4 <= (other.work_bbox[1] - cy2) <= 28
                        and (other.work_bbox[1] - cy2) <= gap_below
                        and _x_overlap_ratio(other.work_bbox, cand.work_bbox) >= 0.35
                        for other in tables
                    )
                    if closer_to_next_tbl:
                        continue
                    # Accept existing note/footnote/list, OR short header misclassified below table (e.g. `Missiles: -5...`),
                    # OR compact low-density note paragraph directly below table!
                    is_note_like = (
                        cand.role in ("note_or_legend", "footnote", "list")
                        or (cand.role == "header" and ch <= 46)
                        or (cand.role == "paragraph" and ch <= 46 and cand.density_pct < 20.0)
                    )
                    if is_note_like:
                        best_gap = gap_below
                        best_note = cand
                if best_note is None:
                    break
                if best_note.role != "list":
                    best_note.role = "note_or_legend"
                best_note.relates_to = tbl.id
                cur_bottom = best_note.work_bbox[3]

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _merge_overlapping_boxes(boxes: list[list[int]], pad: int = 0) -> list[list[int]]:
        merged = [[int(v) for v in b] for b in boxes]
        changed = True
        while changed:
            changed = False
            for i in range(len(merged)):
                for j in range(i + 1, len(merged)):
                    a, b = merged[i], merged[j]
                    if not (a[2] + pad < b[0] or a[0] - pad > b[2] or a[3] + pad < b[1] or a[1] - pad > b[3]):
                        merged[i] = [int(min(a[0], b[0])), int(min(a[1], b[1])), int(max(a[2], b[2])), int(max(a[3], b[3]))]
                        merged.pop(j)
                        changed = True
                        break
                if changed:
                    break
        return merged

    @staticmethod
    def _mask_density_pct(mask: np.ndarray, box: list[int]) -> float:
        x1, y1, x2, y2 = box
        sub = mask[y1:y2, x1:x2]
        return round(float(np.mean(sub)) * 100.0, 1) if sub.size > 0 else 0.0

    @staticmethod
    def _infer_page_type(blocks: list[Block]) -> str:
        roles = [b.role for b in blocks]
        if not roles:
            return "blank"
        if roles.count("table") >= 3:
            return "tables_heavy"
        if "illustration" in roles and "paragraph" in roles:
            return "illustrated_prose"
        if "illustration" in roles:
            return "illustration_heavy"
        return "standard_prose"

    @staticmethod
    def _build_output(
        *,
        page_id: str,
        source_path: str,
        highres_path: str,
        orig_size: tuple[int, int],
        hi_size: tuple[int, int],
        work_size: tuple[int, int],
        page_type: str,
        inverted: bool,
        body_rotation_deg: int,
        body_roi_work: list[int],
        global_lines: list[dict],
        illustrations: list[list[int]],
        blocks: list[Block],
        structural_groups: list[dict],
        diagnostics: Optional[dict] = None,
    ) -> dict[str, Any]:
        return {
            "page_metadata": {
                "page_id": page_id,
                "source_path": source_path,
                "highres_path": highres_path,
                "source_width": orig_size[0],
                "source_height": orig_size[1],
                "highres_width": hi_size[0],
                "highres_height": hi_size[1],
                "work_width": work_size[0],
                "work_height": work_size[1],
                "page_type": page_type,
                "inverted": inverted,
                "body_rotation_deg": body_rotation_deg,
                "body_roi_work": body_roi_work,
                "total_blocks": len(blocks),
                "total_reading_blocks": sum(1 for b in blocks if b.reading_order is not None),
                "total_illustrations": len(illustrations),
                "total_global_lines": len(global_lines),
            },
            "blocks": [asdict(b) for b in blocks],
            "illustrations": illustrations,
            "global_lines": global_lines,
            "structural_groups": structural_groups,
            "diagnostics": diagnostics or {},
        }


def render_overlay(
    image_path: str | Path,
    layout_data: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Renders color-coded bounding boxes, role badges, and reading order numbers over the page image."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Role BGR colors
    COLORS = {
        "paragraph": (246, 130, 59),        # Blue
        "list": (238, 211, 34),             # Bright Cyan
        "header": (247, 85, 168),           # Purple
        "table": (11, 158, 245),            # Amber/Orange
        "illustration": (129, 185, 16),     # Emerald Green
        "caption": (212, 182, 6),           # Cyan
        "footnote": (153, 72, 236),         # Pink
        "note_or_legend": (153, 72, 236),   # Pink
        "running_header": (139, 116, 100),  # Slate Gray
        "page_number": (139, 116, 100),     # Slate Gray
    }

    overlay = img.copy()
    meta = layout_data["page_metadata"]

    # Draw structural groups lightly (dashed-look thin lines)
    for g in layout_data.get("structural_groups", []):
        x1, y1, x2, y2 = g["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 180), 1)

    # Draw blocks with translucent fill + crisp outline + reading order badge
    for blk in layout_data.get("blocks", []):
        x1, y1, x2, y2 = blk["bbox"]
        role = blk["role"]
        color = COLORS.get(role, (0, 200, 200))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    cv2.addWeighted(overlay, 0.16, img, 0.84, 0, img)

    for blk in layout_data.get("blocks", []):
        x1, y1, x2, y2 = blk["bbox"]
        role = blk["role"]
        color = COLORS.get(role, (0, 200, 200))
        thickness = 3 if role in ("illustration", "table") else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        order = blk.get("reading_order")
        tag = f"#{order} {role}" if order is not None else role
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1 + th + 2)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(img, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Top status banner
    rot = meta.get("body_rotation_deg", 0)
    banner = (
        f"{meta['page_id']} | type={meta['page_type']} | rot={rot}deg | "
        f"blocks={meta['total_reading_blocks']} | art={meta['total_illustrations']}"
    )
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (20, 20, 30), -1)
    cv2.putText(img, banner, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Hybrid Layout Engine on an image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-overlay", type=Path, default=None)
    args = parser.parse_args()

    engine = HybridLayoutEngine()
    result = engine.analyze_page(args.image)
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        print(json.dumps(result["page_metadata"], indent=2))
    if args.out_overlay:
        render_overlay(args.image, result, args.out_overlay)
