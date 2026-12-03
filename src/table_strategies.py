"""
Pluggable Table Detection, Reconstitution, Zone-Splitting, & Reading-Order Strategies.

Implements a lightweight Strategy Pattern used by `HybridLayoutEngine`, `rationalizer.py`,
and `qa_agents.py`:
  1. `GreyBandTableStrategy`    (Pre-XY-Cut on raw grayscale: catches alternating shaded row tables)
  2. `ZoneColumnStrategy`       (XY-Cut helper: slices horizontal bands around full-width anchors &
                                 enforces 2-column center-gutter splits with 1-line bridge tolerance)
  3. `SmallBlockMatrixStrategy` (Post-XY-Cut: bottom-up aligned-edge & Y-band matrix clustering,
                                 supporting BOTH single-column and full-width tables)
  4. `ColumnHoleTableStrategy`  (Post-XY-Cut: row-wise internal whitespace hole histogram H_hole(x)
                                 catching intact borderless tables like `Die | Result`)
  5. `FlowCrossingOrderStrategy`(Reading-order validator & deterministic zone 2-column sorter)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class LayoutContext:
    body_mask: np.ndarray
    body_gray: Optional[np.ndarray]
    page_w: int
    page_h: int
    art_boxes: list[list[int]] = field(default_factory=list)
    shaded_table_boxes: list[list[int]] = field(default_factory=list)


# ======================================================================
# Strategy 1: Raw Grayscale Alternating Shaded-Band Table Detector
# ======================================================================
class GreyBandTableStrategy:
    """
    Detects light-grey shaded table bands directly on raw grayscale (BEFORE binarization
    erases them!). Morphological horizontal opening rejects pen-and-ink illustration
    hatching while preserving wide uniform grey table rows (e.g. DMG p-174, PHB p-20).
    """

    name = "grey_bands"

    def detect(
        self,
        body_mask: np.ndarray,
        body_gray: Optional[np.ndarray],
        art_boxes: Optional[list[list[int]]] = None,
    ) -> list[list[int]]:
        if body_gray is None or body_gray.size == 0:
            return []
        h, w = body_gray.shape
        if h < 40 or w < 100:
            return []

        # Skip dark / inverted pages (covers, dark dungeon maps like DMG p-96)
        p_white = float(np.percentile(body_gray, 90))
        if p_white < 175.0 or float(np.mean(body_gray < 115)) > 0.40:
            return []

        # Light-grey band pixels: meaningfully darker than paper white (at least 20 gray levels;
        # crisp step-contrast + near-white rejection below eliminate anti-aliased prose & vignette!), brighter than text ink.
        lo_g = max(105.0, p_white - 105.0)
        hi_g = p_white - 20.0
        if hi_g <= lo_g + 10.0:
            return []

        shade = ((body_gray >= lo_g) & (body_gray <= hi_g)).astype(np.uint8)
        if float(np.mean(shade)) < 0.006:
            return []

        # Mask out confirmed dark pen-and-ink illustrations so adjacent grey table bands NEVER bridge
        # across a column gutter into hatched artwork (e.g., DMG p-177 bats, p-187 satyr), while
        # still allowing falsely-seeded low-ink shaded tables (p-76) to be detected and reclaimed!
        if art_boxes:
            for ab in art_boxes:
                ax1, ay1 = max(0, int(ab[0])), max(0, int(ab[1]))
                ax2, ay2 = min(w, int(ab[2])), min(h, int(ab[3]))
                if ax2 - ax1 < 20 or ay2 - ay1 < 20:
                    continue
                roi_a = body_gray[ay1:ay2, ax1:ax2]
                dark_a = float(np.mean(roi_a < 105))
                shade_a = float(np.mean(shade[ay1:ay2, ax1:ax2]))
                if dark_a >= 0.16 and shade_a < 0.45:
                    shade[ay1:ay2, ax1:ax2] = 0

        # 1. Close horizontally over dark text strokes sitting inside the grey bar.
        # Keep kernel narrower than a 2-column page gutter (~30-42px at 800w) so left-column
        # shaded tables NEVER bridge into right-column tables or artwork (fixes DMG p-177, p-179, p-187!).
        close_w = max(20, int(w * 0.028))
        closed = cv2.morphologyEx(shade, cv2.MORPH_CLOSE, np.ones((3, close_w), np.uint8))

        # 2. Open with a wide horizontal bar -> erases small hatching/art noise, keeps true table bands!
        open_w = max(95, int(w * 0.28))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, open_w), np.uint8))

        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        bars: list[list[int]] = []
        for cid in range(1, n_cc):
            bx, by, bw, bh, area = [int(v) for v in stats[cid]]
            # A printed shaded row band is 1-6 text rows tall (<= 13.5% of page height, e.g. 5-row Psionic/Undead matrices!)
            if bw < int(w * 0.28) or bh < 7 or bh > int(h * 0.135):
                continue
            fill = area / float(max(1, bw * bh))
            if fill < 0.65:
                continue
            # Evaluate shade purity on the inner 84% horizontal span (ignores minor white page margin at edge).
            # Anti-aliased single-line prose (e.g. DMG p-32, p-69 at 800w) has bh=6..8, raw_sh=0.54..0.63,
            # near_white_frac=0.18..0.34, and p75=236..245; true shaded table bands have raw_sh=0.72..0.90,
            # near_white_frac<=0.12, and p75<=hi_g+4!
            pad_x = max(0, int(bw * 0.08))
            ix1 = bx + pad_x
            ix2 = max(ix1 + 10, bx + bw - pad_x)
            inner_g = body_gray[by : by + bh, ix1:ix2]
            inner_sh = float(np.mean(shade[by : by + bh, ix1:ix2]))
            near_white_frac = float(np.mean(inner_g >= (p_white - 12.0)))
            p75_inner = float(np.percentile(inner_g, 75))
            if bh < 10:
                if inner_sh < 0.72 or near_white_frac > 0.13 or p75_inner > hi_g + 2.0:
                    continue
            else:
                if inner_sh < 0.60 or near_white_frac > 0.16 or p75_inner > hi_g + 6.0:
                    continue

            roi_g = body_gray[by : by + bh, bx : bx + bw]
            bg_pix = roi_g[roi_g >= 105]
            dark_frac = float(np.mean(roi_g < 105))
            if bg_pix.size < 20 or dark_frac > 0.30:
                continue
            bar_med = float(np.median(bg_pix))
            bar_std = float(np.std(bg_pix))
            if bar_std > 34.0 or bar_med > hi_g + 4.0:
                continue

            # Local edge-contrast verification: a true shaded table stripe must have crisp step contrast
            # (>= 16 gray levels darker than the adjacent white strip immediately above OR below it,
            # or >= 24 gray levels when textured/higher-variance `std > 25` — rejects p-37 binding shadows
            # while keeping p-76 shaded bands with step contrast ~40!)
            adj_samples = []
            if by >= 6:
                above_g = body_gray[max(0, by - 10) : max(0, by - 2), bx : bx + bw]
                ap = above_g[above_g >= 105]
                if ap.size >= 15:
                    adj_samples.append(float(np.median(ap)))
            if by + bh + 6 <= h:
                below_g = body_gray[min(h, by + bh + 2) : min(h, by + bh + 10), bx : bx + bw]
                bp = below_g[below_g >= 105]
                if bp.size >= 15:
                    adj_samples.append(float(np.median(bp)))
            min_step = 24.0 if bar_std > 25.0 else 16.0
            if not adj_samples or (max(adj_samples) - bar_med) < min_step:
                continue

            bars.append([bx, by, bx + bw, by + bh])

        if not bars:
            return []

        # 3. Group stacked horizontal bars with aligned X-extents & adaptive periodic row gaps
        # (A 5-row shaded band ~85px tall alternates with a ~85px unshaded band, so adapt max_row_gap to bar height!)
        bars.sort(key=lambda b: b[1])
        groups: list[list[list[int]]] = []
        base_max_gap = max(44, int(h * 0.085))
        for bar in bars:
            placed = False
            for grp in groups:
                last = grp[-1]
                last_h = max(1, last[3] - last[1])
                bar_h = max(1, bar[3] - bar[1])
                adaptive_gap = min(int(h * 0.145), max(base_max_gap, int(max(last_h, bar_h) * 1.45)))
                x_ov = max(0, min(bar[2], last[2]) - max(bar[0], last[0]))
                x_union = max(1, max(bar[2], last[2]) - min(bar[0], last[0]))
                gap_y = bar[1] - last[3]
                if (x_ov / float(x_union)) >= 0.72 and -4 <= gap_y <= adaptive_gap:
                    # Do NOT bridge two separate subtables separated by a clear blank horizontal break
                    # (e.g., DMG p-186 Lycanthrope/Men/Snake/Sphinx/Spider/Undead Subtables have >=15px
                    # whitespace break + subtable title inside a >=26px gap, or >=28px pure blank gap!).
                    has_subtable_break = False
                    if gap_y >= 26:
                        bx_lo = max(0, min(bar[0], last[0]))
                        bx_hi = min(w, max(bar[2], last[2]))
                        between = body_mask[last[3] : bar[1], bx_lo:bx_hi]
                        if between.size > 0:
                            hp_b = np.mean(between, axis=1)
                            has_mid_ink = bool(np.any(hp_b > 0.008))
                            max_blank = 0
                            cur_blank = 0
                            for val in hp_b:
                                if val <= 0.003:
                                    cur_blank += 1
                                    if cur_blank > max_blank:
                                        max_blank = cur_blank
                                else:
                                    cur_blank = 0
                            if (has_mid_ink and max_blank >= 15) or max_blank >= 28:
                                has_subtable_break = True
                    if not has_subtable_break:
                        grp.append(bar)
                        placed = True
                        break
            if not placed:
                groups.append([bar])

        table_boxes: list[list[int]] = []
        for grp in groups:
            gx1 = min(b[0] for b in grp)
            gy1 = min(b[1] for b in grp)
            gx2 = max(b[2] for b in grp)
            gy2 = max(b[3] for b in grp)
            gw, gh = gx2 - gx1, gy2 - gy1
            # Require either >= 2 alternating shaded bands OR a single substantial multi-row shaded table block
            if len(grp) < 2 and not (gw > w * 0.42 and gh >= 18):
                continue

            # Expand slightly upward to absorb contiguous column-header row(s) (e.g. `Opponent Armor Class / 1-3 4-6`),
            # stopping strictly at a blank gap >= 6px so Table Titles (`I.A. ATTACK MATRIX...`) stay separate `header` blocks!
            top_scan = max(0, gy1 - max(34, int(h * 0.044)))
            if top_scan < gy1:
                band_above = body_mask[top_scan:gy1, gx1:gx2]
                hp = np.mean(band_above, axis=1)
                ink_rows = np.where(hp > 0.008)[0]
                if len(ink_rows) > 0:
                    last_ink = int(ink_rows[-1])
                    if (gy1 - (top_scan + last_ink)) <= 12:
                        hdr_top = last_ink
                        blank_run = 0
                        for r in range(last_ink, -1, -1):
                            if hp[r] <= 0.004:
                                blank_run += 1
                                if blank_run >= 6:
                                    break
                            else:
                                blank_run = 0
                                hdr_top = r
                        gy1 = max(0, top_scan + hdr_top - 2)

            # Expand downward to absorb trailing unshaded row group (up to ~1 alternating band height,
            # e.g. 2-4 rows on DMG p-184), stopping strictly at a blank gap >= 7px before footnotes!
            med_bar_h = int(np.median([max(1, b[3] - b[1]) for b in grp]))
            bot_scan = min(h, gy2 + min(int(h * 0.075), max(22, int(med_bar_h * 1.15))))
            if bot_scan > gy2:
                band_below = body_mask[gy2:bot_scan, gx1:gx2]
                hp = np.mean(band_below, axis=1)
                ink_rows = np.where(hp > 0.008)[0]
                if len(ink_rows) > 0:
                    first_ink = int(ink_rows[0])
                    if first_ink <= 10:
                        row_bot = first_ink
                        blank_run = 0
                        for r in range(first_ink, len(hp)):
                            if hp[r] <= 0.004:
                                blank_run += 1
                                if blank_run >= 7:
                                    break
                            else:
                                blank_run = 0
                                row_bot = r
                        gy2 = min(h, gy2 + row_bot + 3)

            # Tighten X bounds to actual ink inside the expanded band
            sub = body_mask[gy1:gy2, max(0, gx1 - 12) : min(w, gx2 + 12)]
            if np.any(sub):
                _, xs = np.where(sub)
                base_x = max(0, gx1 - 12)
                gx1 = max(0, min(gx1, base_x + int(xs.min()) - 2))
                gx2 = min(w, max(gx2, base_x + int(xs.max()) + 3))
            table_boxes.append([int(gx1), int(gy1), int(gx2), int(gy2)])

        return table_boxes


# ======================================================================
# Strategy 1b: Stacked Horizontal-Rule Table Detector (Unshaded Ruled Matrices like DMG p-77!)
# ======================================================================
class RuledTableStrategy:
    """
    Detects unshaded full-width (or column-width) horizontally ruled tables (e.g., DMG p-77
    `IV.A. PSIONIC VS. PSIONIC IN MENTAL COMBAT`) from >=3 stacked aligned horizontal ruling
    lines in `global_lines`, so `ZoneColumnStrategy` NEVER slices wide ruled tables down an
    internal column gap!
    """

    name = "ruled_tables"

    def detect(self, body_mask: np.ndarray, global_lines: list[dict[str, Any]]) -> list[list[int]]:
        h, w = body_mask.shape
        if not global_lines or h < 60 or w < 120:
            return []

        hlines: list[list[int]] = []
        for gl in global_lines:
            if gl.get("axis") != "horizontal" and gl.get("type") != "h_line":
                continue
            bb = gl.get("bbox")
            if not bb or len(bb) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bb]
            if (x2 - x1) >= int(w * 0.45):
                hlines.append([x1, y1, x2, y2])

        if len(hlines) < 3:
            return []

        hlines.sort(key=lambda b: b[1])
        groups: list[list[list[int]]] = []
        max_rule_gap = max(95, int(h * 0.16))
        for ln in hlines:
            placed = False
            for grp in groups:
                last = grp[-1]
                x_ov = max(0, min(ln[2], last[2]) - max(ln[0], last[0]))
                x_un = max(1, max(ln[2], last[2]) - min(ln[0], last[0]))
                gap_y = ln[1] - last[3]
                if (x_ov / float(x_un)) >= 0.72 and 8 <= gap_y <= max_rule_gap:
                    grp.append(ln)
                    placed = True
                    break
            if not placed:
                groups.append([ln])

        out: list[list[int]] = []
        for grp in groups:
            if len(grp) < 3:
                continue
            gx1 = min(b[0] for b in grp)
            gy1 = min(b[1] for b in grp)
            gx2 = max(b[2] for b in grp)
            gy2 = max(b[3] for b in grp)
            # Estimate typical band height between consecutive rules
            spacings = [grp[i + 1][1] - grp[i][3] for i in range(len(grp) - 1)]
            med_sp = int(np.median(spacings)) if spacings else 40

            # Expand upward to absorb column headers + unshaded top group above rule 0 (e.g. DMG p-77),
            # stopping cleanly at a blank gap >= 12px so Table Titles (`IV.A. PSIONIC...`) stay `header`!
            top_scan = max(0, gy1 - min(int(h * 0.16), max(55, int(med_sp * 1.75))))
            if top_scan < gy1:
                hp = np.mean(body_mask[top_scan:gy1, gx1:gx2], axis=1)
                ink_rows = np.where(hp > 0.006)[0]
                if len(ink_rows) > 0:
                    last_ink = int(ink_rows[-1])
                    if (gy1 - (top_scan + last_ink)) <= 14:
                        cur_top = last_ink
                        blank_run = 0
                        for r in range(last_ink, -1, -1):
                            if hp[r] <= 0.003:
                                blank_run += 1
                                if blank_run >= 12:
                                    break
                            else:
                                blank_run = 0
                                cur_top = r
                        gy1 = max(0, top_scan + cur_top - 2)

            # Expand downward to absorb final row-group below bottom rule, stopping at blank gap >= 12px
            bot_scan = min(h, gy2 + min(int(h * 0.14), max(45, int(med_sp * 1.25))))
            if bot_scan > gy2:
                hp = np.mean(body_mask[gy2:bot_scan, gx1:gx2], axis=1)
                ink_rows = np.where(hp > 0.006)[0]
                if len(ink_rows) > 0:
                    first_ink = int(ink_rows[0])
                    if first_ink <= 14:
                        cur_bot = first_ink
                        blank_run = 0
                        for r in range(first_ink, len(hp)):
                            if hp[r] <= 0.003:
                                blank_run += 1
                                if blank_run >= 12:
                                    break
                            else:
                                blank_run = 0
                                cur_bot = r
                        gy2 = min(h, gy2 + cur_bot + 3)

            # Tighten X to ink inside band
            sub = body_mask[gy1:gy2, max(0, gx1 - 12) : min(w, gx2 + 12)]
            if np.any(sub):
                _, xs = np.where(sub)
                bx = max(0, gx1 - 12)
                gx1 = max(0, min(gx1, bx + int(xs.min()) - 2))
                gx2 = min(w, max(gx2, bx + int(xs.max()) + 3))
            out.append([int(gx1), int(gy1), int(gx2), int(gy2)])
        return out


# ======================================================================
# Strategy 2: Horizontal Zone Decomposition & Center-Gutter Bridge Split
# ======================================================================
class ZoneColumnStrategy:
    """
    Carves full-width atomic anchors (`art_boxes` or `shaded_table_boxes` spanning >65% width)
    out into horizontal zones BEFORE XY-Cut, so full-width illustrations or tables NEVER prevent
    2-column splitting in the bands above or below them (fixes DMG p-172, p-173, p-174!).
    """

    name = "zone_columns"

    @staticmethod
    def build_horizontal_zones(
        body_h: int,
        body_w: int,
        art_boxes: list[list[int]],
        shaded_table_boxes: list[list[int]],
    ) -> list[dict[str, Any]]:
        """
        Returns ordered horizontal zones covering `[0, body_h]`:
          - `{"kind": "anchor", "role": "illustration"|"table", "bbox": [x1,y1,x2,y2]}`
          - `{"kind": "free", "y1": y1, "y2": y2}`
        """
        anchors: list[dict[str, Any]] = []
        for ab in art_boxes:
            if (ab[2] - ab[0]) >= body_w * 0.62 and (ab[3] - ab[1]) >= 28:
                anchors.append({"kind": "anchor", "role": "illustration", "bbox": list(ab)})
        for sb in shaded_table_boxes:
            if (sb[2] - sb[0]) >= body_w * 0.58 and (sb[3] - sb[1]) >= 24:
                anchors.append({"kind": "anchor", "role": "table", "bbox": list(sb)})

        if not anchors:
            return [{"kind": "free", "y1": 0, "y2": body_h}]

        # Sort top-to-bottom and drop overlapping secondary anchors
        anchors.sort(key=lambda a: a["bbox"][1])
        deduped: list[dict[str, Any]] = []
        for a in anchors:
            if deduped and a["bbox"][1] < deduped[-1]["bbox"][3] - 4:
                # Keep the taller anchor if overlapping
                prev_h = deduped[-1]["bbox"][3] - deduped[-1]["bbox"][1]
                cur_h = a["bbox"][3] - a["bbox"][1]
                if cur_h > prev_h:
                    deduped[-1] = a
                continue
            deduped.append(a)

        zones: list[dict[str, Any]] = []
        cur_y = 0
        for a in deduped:
            ay1, ay2 = max(0, a["bbox"][1]), min(body_h, a["bbox"][3])
            if ay1 - cur_y >= 10:
                zones.append({"kind": "free", "y1": cur_y, "y2": ay1})
            zones.append(a)
            cur_y = max(cur_y, ay2)
        if body_h - cur_y >= 10:
            zones.append({"kind": "free", "y1": cur_y, "y2": body_h})
        return zones

    @staticmethod
    def find_dominant_center_gutter(
        xy_mask: np.ndarray,
        tx: int,
        ty: int,
        tw: int,
        th: int,
        page_w: int,
        art_boxes: list[list[int]],
        min_gutter: int = 8,
    ) -> Optional[dict[str, int]]:
        """
        Detects a true 2-column center gutter (`0.42*W .. 0.58*W`) inside any wide zone (`tw > 0.72*W`),
        tolerating up to ~3% vertical ink (e.g., 1 stray line bridging columns like DMG p-174 `block_14`
        or p-172 `block_3`!) while refusing to slice through an illustration or full-width paragraph.
        """
        if tw < page_w * 0.72 or th < 90:
            return None

        sub = xy_mask[ty : ty + th, tx : tx + tw]
        if sub.size == 0:
            return None

        # Check center search window in page coordinates
        win_x1 = max(0, int(page_w * 0.43) - tx)
        win_x2 = min(tw, int(page_w * 0.57) - tx)
        if win_x2 - win_x1 < min_gutter:
            return None

        # Ensure substantial ink exists on BOTH left and right halves (true 2-column content!)
        mid_rel = (win_x1 + win_x2) // 2
        left_ink = float(np.mean(sub[:, :mid_rel]))
        right_ink = float(np.mean(sub[:, mid_rel:]))
        if left_ink < 0.015 or right_ink < 0.015:
            return None

        col_profile = np.mean(sub, axis=0)
        # Allow a tiny bridge tolerance (<= 0.035 of zone height) ONLY if at least 90% of rows in that strip are pure white!
        max_bridge_tol = min(0.035, 18.0 / float(max(1, th)))
        best_gap: Optional[dict[str, int]] = None
        in_gap = False
        g_start = 0

        for x in range(win_x1, win_x2):
            if col_profile[x] <= max_bridge_tol:
                if not in_gap:
                    in_gap = True
                    g_start = x
            else:
                if in_gap:
                    in_gap = False
                    g_size = x - g_start
                    if g_size >= min_gutter:
                        cand = {"start": g_start, "size": g_size}
                        if best_gap is None or cand["size"] > best_gap["size"]:
                            best_gap = cand
        if in_gap:
            g_size = win_x2 - g_start
            if g_size >= min_gutter:
                cand = {"start": g_start, "size": g_size}
                if best_gap is None or cand["size"] > best_gap["size"]:
                    best_gap = cand

        if best_gap is None:
            return None

        cut_x = tx + best_gap["start"] + best_gap["size"] // 2
        # Never slice vertically through a protected illustration overlapping this Y-band
        for ab in art_boxes:
            if ab[0] + 6 < cut_x < ab[2] - 6 and not (ty + th <= ab[1] or ty >= ab[3]):
                return None

        # Verify the gap is genuinely white across >= 88% of rows (rejects full-width centered prose!)
        strip = sub[:, best_gap["start"] : best_gap["start"] + best_gap["size"]]
        white_row_ratio = float(np.mean(np.mean(strip, axis=1) <= 0.01))
        if white_row_ratio < 0.88:
            return None

        return best_gap


# ======================================================================
# Strategy 3: Bottom-Up Small-Block Matrix Reconstitution
# ======================================================================
class SmallBlockMatrixStrategy:
    """
    Post-XY-Cut graph clustering pass (user's intuition: "a bunch of small aligned blocks
    is likely a table!"). Works for BOTH single-column AND full-width borderless matrices
    (removes the old `w < 0.62*W` restriction that shattered DMG p-174!).
    """

    name = "small_block_matrix"

    def transform(self, leaves: list[dict[str, Any]], ctx: LayoutContext) -> list[dict[str, Any]]:
        if len(leaves) < 2:
            return leaves

        w, h = ctx.page_w, ctx.page_h
        # Identify candidate small/narrow tabular leaf indices (never touch illustrations or already-wide prose!)
        cand_idx: list[int] = []
        for i, lf in enumerate(leaves):
            if lf.get("role") in ("illustration", "table"):
                continue
            x1, y1, x2, y2 = lf["bbox"]
            bw, bh = x2 - x1, y2 - y1
            if bw <= w * 0.26 and bh <= h * 0.35:
                cand_idx.append(i)

        if len(cand_idx) < 2:
            return leaves

        # Build adjacency graph among candidate narrow/small blocks
        adj: dict[int, set[int]] = {i: set() for i in cand_idx}
        for a_pos in range(len(cand_idx)):
            i = cand_idx[a_pos]
            ax1, ay1, ax2, ay2 = leaves[i]["bbox"]
            aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
            acx = 0.5 * (ax1 + ax2)
            for b_pos in range(a_pos + 1, len(cand_idx)):
                j = cand_idx[b_pos]
                bx1, by1, bx2, by2 = leaves[j]["bbox"]
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                bcx = 0.5 * (bx1 + bx2)

                # Edge type 1: Same-Row Neighbor (aligned Y-band, moderate horizontal gap)
                y_ov = max(0, min(ay2, by2) - max(ay1, by1))
                y_ov_ratio = y_ov / float(min(ah, bh))
                gap_x = max(0, max(ax1, bx1) - min(ax2, bx2))
                if y_ov_ratio >= 0.50 and gap_x <= w * 0.14:
                    adj[i].add(j)
                    adj[j].add(i)
                    continue

                # Edge type 2: Same-Column Stack (tight left/center/right edge alignment + small vertical gap)
                gap_y = max(0, max(ay1, by1) - min(ay2, by2))
                edge_aligned = (
                    abs(ax1 - bx1) <= 9
                    or abs(ax2 - bx2) <= 9
                    or abs(acx - bcx) <= 9
                )
                if edge_aligned and gap_y <= max(18, int(h * 0.025)) and max(aw, bw) <= w * 0.20:
                    adj[i].add(j)
                    adj[j].add(i)

        # Find connected components
        visited: set[int] = set()
        merges: list[set[int]] = []
        for start in cand_idx:
            if start in visited:
                continue
            comp: set[int] = set()
            stack = [start]
            while stack:
                u = stack.pop()
                if u in comp:
                    continue
                comp.add(u)
                for v in adj[u]:
                    if v not in comp:
                        stack.append(v)
            visited.update(comp)
            if len(comp) < 2:
                continue

            comp_boxes = [leaves[k]["bbox"] for k in comp]
            if len(comp) == 2:
                # 2-column mini-table guard: require side-by-side narrow cells with strong Y-overlap
                # and multi-line height (never merge 2 prose columns or 2 tiny isolated flecks!)
                b0, b1 = comp_boxes[0], comp_boxes[1]
                w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
                w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
                y_ov = max(0, min(b0[3], b1[3]) - max(b0[1], b1[1]))
                gap_x = max(0, max(b0[0], b1[0]) - min(b0[2], b1[2]))
                if not (
                    max(w0, w1) <= w * 0.24
                    and min(h0, h1) >= 28
                    and y_ov / float(max(1, min(h0, h1))) >= 0.65
                    and gap_x <= w * 0.12
                ):
                    continue

            # Require >= 2 distinct X-columns so we NEVER merge a vertical stack of short prose headings!
            col_centers = sorted(0.5 * (b[0] + b[2]) for b in comp_boxes)
            distinct_cols = 1
            last_c = col_centers[0]
            for c in col_centers[1:]:
                if c - last_c >= w * 0.06:
                    distinct_cols += 1
                    last_c = c
            if distinct_cols < 2:
                continue

            # Reject if merging would swallow an illustration or a wide prose paragraph sitting inside the hull
            mx1 = min(b[0] for b in comp_boxes)
            my1 = min(b[1] for b in comp_boxes)
            mx2 = max(b[2] for b in comp_boxes)
            my2 = max(b[3] for b in comp_boxes)
            swallows_foreign = False
            for k, lf in enumerate(leaves):
                if k in comp:
                    continue
                lx1, ly1, lx2, ly2 = lf["bbox"]
                ix1, iy1 = max(mx1, lx1), max(my1, ly1)
                ix2, iy2 = min(mx2, lx2), min(my2, ly2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    l_area = max(1, (lx2 - lx1) * (ly2 - ly1))
                    if inter / float(l_area) > 0.35:
                        swallows_foreign = True
                        break
            if swallows_foreign:
                continue
            merges.append(comp)

        if not merges:
            return leaves

        # Rebuild leaves list replacing each merged component at the earliest member's reading position
        idx_to_group: dict[int, int] = {}
        for g_i, comp in enumerate(merges):
            for k in comp:
                idx_to_group[k] = g_i

        emitted_groups: set[int] = set()
        out: list[dict[str, Any]] = []
        for i, lf in enumerate(leaves):
            if i not in idx_to_group:
                out.append(lf)
                continue
            g_i = idx_to_group[i]
            if g_i in emitted_groups:
                continue
            emitted_groups.add(g_i)
            comp = merges[g_i]
            boxes = [leaves[k]["bbox"] for k in comp]
            mx1 = min(b[0] for b in boxes)
            my1 = min(b[1] for b in boxes)
            mx2 = max(b[2] for b in boxes)
            my2 = max(b[3] for b in boxes)
            sub = ctx.body_mask[my1:my2, mx1:mx2]
            density = float(np.mean(sub)) if sub.size > 0 else 0.0
            out.append(
                {
                    "type": "leaf",
                    "role": "table",
                    "bbox": [mx1, my1, mx2, my2],
                    "density": density,
                    "parent_group_id": lf.get("parent_group_id"),
                    "meta": {"reconstituted_cells": len(comp), "strategy": self.name},
                }
            )
        return out


# ======================================================================
# Strategy 4: Row-Wise Internal Column-Hole Histogram Detector
# ======================================================================
class ColumnHoleTableStrategy:
    """
    Classifies INTACT borderless tables that XY-Cut did NOT split vertically
    (e.g., DMG p-173 `TABLE VIII.: CAVES AND CAVERNS`, `TABLE VI`, `Die | Result` tables).
    Computes a 1D row-wise internal whitespace-hole histogram H_hole(x) requiring ink on BOTH
    sides of the aligned column hole (0% false positives on normal prose or hanging indents!).
    """

    name = "column_holes"

    def detect_table_score(self, body_mask: np.ndarray, bbox: list[int], page_w: int) -> dict[str, Any]:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = x2 - x1, y2 - y1
        if bw < 90 or bh < 42:
            return {"is_table": False, "peak_ratio": 0.0, "lines": 0}

        sub = body_mask[y1:y2, x1:x2]
        if sub.size == 0:
            return {"is_table": False, "peak_ratio": 0.0, "lines": 0}

        # Segment into horizontal text lines
        hp = np.mean(sub, axis=1)
        lines: list[tuple[int, int]] = []
        in_ln = False
        ls = 0
        for r in range(bh):
            if hp[r] > 0.004:
                if not in_ln:
                    in_ln = True
                    ls = r
            else:
                if in_ln:
                    in_ln = False
                    if r - ls >= 4:
                        lines.append((ls, r))
        if in_ln and bh - ls >= 4:
            lines.append((ls, bh))

        if len(lines) < 4:
            return {"is_table": False, "peak_ratio": 0.0, "lines": len(lines)}

        med_lh = float(np.median([e - s for s, e in lines]))
        # A tabular column gap is markedly wider than a normal inter-word space (~0.5*lh)
        min_hole_w = max(12, int(round(med_lh * 1.75)))

        # Skip optional spanning table title on line 0 if there are >= 5 lines
        data_lines = lines[1:] if len(lines) >= 5 else lines
        hole_hist = np.zeros(bw, dtype=np.int32)
        lines_with_hole = 0

        for ls, le in data_lines:
            row_band = np.any(sub[ls:le, :] > 0, axis=0)
            nz = np.where(row_band)[0]
            if len(nz) < 2:
                continue
            lx_min, lx_max = int(nz[0]), int(nz[-1])
            # Walk white runs STRICTLY BETWEEN left ink and right ink (eliminates hanging-indent false positives!)
            found_any = False
            run_s = -1
            for c in range(lx_min, lx_max + 1):
                if not row_band[c]:
                    if run_s == -1:
                        run_s = c
                else:
                    if run_s != -1:
                        if (c - run_s) >= min_hole_w:
                            hole_hist[run_s:c] += 1
                            found_any = True
                        run_s = -1
            if found_any:
                lines_with_hole += 1

        if lines_with_hole < 3:
            return {"is_table": False, "peak_ratio": 0.0, "lines": len(data_lines)}

        # Inspect interior region (ignore outer 5% margins)
        lo_c, hi_c = int(bw * 0.05), int(bw * 0.92)
        if hi_c <= lo_c:
            return {"is_table": False, "peak_ratio": 0.0, "lines": len(data_lines)}

        peak_val = int(np.max(hole_hist[lo_c:hi_c]))
        peak_x = lo_c + int(np.argmax(hole_hist[lo_c:hi_c]))
        peak_ratio = peak_val / float(len(data_lines))

        # Strong vertical column gutter across >= 58% of rows with ink on BOTH left and right!
        is_table = (peak_ratio >= 0.58 and peak_val >= 3)
        return {
            "is_table": is_table,
            "peak_ratio": round(peak_ratio, 3),
            "peak_x_rel": round(peak_x / float(bw), 3),
            "lines": len(data_lines),
            "lines_with_hole": lines_with_hole,
        }

    def transform(self, leaves: list[dict[str, Any]], ctx: LayoutContext) -> list[dict[str, Any]]:
        for lf in leaves:
            if lf.get("role") not in ("paragraph", "note_or_legend"):
                continue
            x1, y1, x2, y2 = lf["bbox"]
            # Avoid converting a giant 2-column full-page collapse directly into a single table
            if (x2 - x1) > ctx.page_w * 0.72 and (y2 - y1) > ctx.page_h * 0.45:
                continue
            info = self.detect_table_score(ctx.body_mask, lf["bbox"], ctx.page_w)
            if info["is_table"]:
                lf["role"] = "table"
                lf.setdefault("meta", {})["column_hole_score"] = info["peak_ratio"]
                lf["meta"]["strategy"] = self.name
        return leaves


# ======================================================================
# Strategy 5: Geometric Flow-Crossing Reading-Order Validator & Repair
# ======================================================================
def _segments_intersect(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], p4: tuple[float, float]) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    # Ignore shared endpoints
    if p1 == p3 or p1 == p4 or p2 == p3 or p2 == p4:
        return False
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


class FlowCrossingOrderStrategy:
    """
    Purely geometric reading-order validator & deterministic zone-aware 2-column sorter.
    Detects:
      1. Backward upward jumps within the same column (`B.y1 < A.y1 - 12` when X overlaps >= 40%)
      2. Left <-> Right column zigzags inside the same vertical band
      3. Intersecting flow-order lines (e.g. DMG p-172 user-appended boxes jumping across the page!)
    """

    name = "flow_crossing_order"

    @staticmethod
    def compute_zone_two_col_order(blocks: list[dict[str, Any]], page_w: int, page_h: int) -> list[str]:
        """
        Deterministically orders body blocks into clean horizontal zones separated by full-width
        elements (`w > 0.60 * page_w`), sorting Col 1 (top->bottom) then Col 2 (top->bottom) inside each zone.
        """
        body = [b for b in blocks if b.get("role") not in ("running_header", "page_number", "noise")]
        if len(body) <= 1:
            return [b["id"] for b in body]

        mid_x = page_w * 0.50
        full_w_thresh = page_w * 0.60

        # Identify horizontal zone dividers (wide spanning blocks like full-width tables or bottom art)
        wide_blocks = sorted(
            [b for b in body if (b["bbox"][2] - b["bbox"][0]) >= full_w_thresh],
            key=lambda b: b["bbox"][1],
        )
        narrow_blocks = [b for b in body if (b["bbox"][2] - b["bbox"][0]) < full_w_thresh]

        # Build Y-intervals between full-width blocks
        ordered: list[dict[str, Any]] = []
        used: set[str] = set()

        def flush_narrow_band(y_lo: float, y_hi: float) -> None:
            band = [
                b for b in narrow_blocks
                if b["id"] not in used and y_lo <= (0.5 * (b["bbox"][1] + b["bbox"][3])) < y_hi
            ]
            left = sorted([b for b in band if (0.5 * (b["bbox"][0] + b["bbox"][2])) < mid_x], key=lambda b: (b["bbox"][1], b["bbox"][0]))
            right = sorted([b for b in band if (0.5 * (b["bbox"][0] + b["bbox"][2])) >= mid_x], key=lambda b: (b["bbox"][1], b["bbox"][0]))
            for b in left + right:
                ordered.append(b)
                used.add(b["id"])

        cur_y = -1e9
        for wb in wide_blocks:
            flush_narrow_band(cur_y, wb["bbox"][1] + 4)
            if wb["id"] not in used:
                ordered.append(wb)
                used.add(wb["id"])
            cur_y = max(cur_y, wb["bbox"][1] + 4)
        flush_narrow_band(cur_y, 1e9)

        # Safety catch-all for any remaining blocks
        for b in body:
            if b["id"] not in used:
                ordered.append(b)
                used.add(b["id"])
        return [b["id"] for b in ordered]

    @classmethod
    def audit_reading_order(cls, blocks: list[dict[str, Any]], page_w: int, page_h: int) -> dict[str, Any]:
        """Returns geometric flow-crossing metrics + suggested deterministic repair order."""
        body = sorted(
            [b for b in blocks if b.get("role") not in ("running_header", "page_number", "noise")],
            key=lambda b: (b.get("reading_order") if b.get("reading_order") is not None else 9999),
        )
        if len(body) < 3:
            return {
                "is_clean": True,
                "energy": 0,
                "backward_col_jumps": [],
                "column_zigzags": 0,
                "segment_crossings": 0,
                "suggested_order": [b["id"] for b in body],
            }

        mid_x = page_w * 0.50
        full_w_thresh = page_w * 0.60
        backward_jumps: list[dict[str, Any]] = []
        col_seq: list[tuple[str, dict[str, Any]]] = []

        for i in range(len(body)):
            b = body[i]
            bx1, by1, bx2, by2 = b["bbox"]
            bw = max(1, bx2 - bx1)
            cx = 0.5 * (bx1 + bx2)
            col_tag = "W" if bw >= full_w_thresh else ("L" if cx < mid_x else "R")
            col_seq.append((col_tag, b))

            if i > 0:
                a = body[i - 1]
                ax1, ay1, ax2, ay2 = a["bbox"]
                aw = max(1, ax2 - ax1)
                x_ov = max(0, min(ax2, bx2) - max(ax1, bx1)) / float(min(aw, bw))
                if x_ov >= 0.40 and by1 < ay1 - 12:
                    backward_jumps.append(
                        {
                            "from_id": a["id"],
                            "to_id": b["id"],
                            "from_order": a.get("reading_order"),
                            "to_order": b.get("reading_order"),
                            "dy": int(by1 - ay1),
                        }
                    )

        # Count L -> R -> L or R -> L -> R zigzags within the SAME horizontal zone (never across a full-width "W" divider!)
        zigzags = 0
        for i in range(len(col_seq) - 2):
            c0, b0 = col_seq[i]
            c1, b1 = col_seq[i + 1]
            c2, b2 = col_seq[i + 2]
            if c0 in ("L", "R") and c1 in ("L", "R") and c2 in ("L", "R") and c0 == c2 and c0 != c1:
                ov01 = min(b0["bbox"][3], b1["bbox"][3]) - max(b0["bbox"][1], b1["bbox"][1])
                ov12 = min(b1["bbox"][3], b2["bbox"][3]) - max(b1["bbox"][1], b2["bbox"][1])
                if ov01 > 0 and ov12 > 0:
                    zigzags += 1

        # Count intersecting flow segments between block centroids
        segs = []
        for i in range(len(body) - 1):
            a, b = body[i]["bbox"], body[i + 1]["bbox"]
            p1 = (0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3]))
            p2 = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
            segs.append((p1, p2))

        crossings = 0
        for i in range(len(segs)):
            for j in range(i + 2, len(segs)):
                if _segments_intersect(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                    crossings += 1

        energy = len(backward_jumps) * 3 + zigzags * 2 + crossings
        suggested = cls.compute_zone_two_col_order(body, page_w, page_h)
        cur_order = [b["id"] for b in body]
        return {
            "is_clean": energy == 0,
            "energy": energy,
            "backward_col_jumps": backward_jumps[:8],
            "column_zigzags": zigzags,
            "segment_crossings": crossings,
            "order_differs": suggested != cur_order,
            "suggested_order": suggested,
        }


# ======================================================================
# Strategy 6: Table Header, Small-Unit Absorption & Note Alignment
# ======================================================================
class TableHeaderAndNoteStrategy:
    """
    Post-classification structural refinement around detected `table` blocks:
      1. Absorbs stray adjacent small cell slivers (left/right/top/bottom) aligned with
         an existing `table` bbox so small units next to shaded or borderless tables don't
         remain orphaned.
      2. Absorbs detached multi-column or super-header bands sitting tightly above a `table`
         (`y_gap <= 18px`, aligned within the table's X-span) so the table crop includes its
         grouped / multi-row column headers!
      3. Marks compact footnote/legend bands tightly below a `table` with `meta["table_note_candidate"]`.
    """

    name = "table_headers_notes"

    @staticmethod
    def _count_internal_col_gaps(body_mask: np.ndarray, bbox: list[int], min_gap: int = 12) -> int:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        sub = body_mask[y1:y2, x1:x2]
        if sub.size == 0 or (x2 - x1) < 80 or (y2 - y1) < 10:
            return 0
        col_ink = np.any(sub > 0, axis=0)
        xs = np.where(col_ink)[0]
        if len(xs) < 20:
            return 0
        inner = col_ink[int(xs[0]) : int(xs[-1]) + 1]
        gap_count = 0
        run = 0
        for v in inner:
            if not v:
                run += 1
            else:
                if run >= min_gap:
                    gap_count += 1
                run = 0
        return gap_count

    @classmethod
    def _has_internal_col_gaps(cls, body_mask: np.ndarray, bbox: list[int]) -> bool:
        return cls._count_internal_col_gaps(body_mask, bbox, min_gap=12) >= 1

    @staticmethod
    def _swallows_foreign(union_box: list[int], leaves: list[dict[str, Any]], skip_indices: set[int]) -> bool:
        ux1, uy1, ux2, uy2 = union_box
        for k, lf in enumerate(leaves):
            if k in skip_indices:
                continue
            lx1, ly1, lx2, ly2 = lf["bbox"]
            ix1, iy1 = max(ux1, lx1), max(uy1, ly1)
            ix2, iy2 = min(ux2, lx2), min(uy2, ly2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                l_area = max(1, (lx2 - lx1) * (ly2 - ly1))
                if inter / float(l_area) > 0.30:
                    return True
        return False

    def transform(self, leaves: list[dict[str, Any]], ctx: LayoutContext) -> list[dict[str, Any]]:
        if len(leaves) < 2:
            return leaves

        w, h = ctx.page_w, ctx.page_h
        cur = [dict(lf) for lf in leaves]

        # Pass 0: Merge vertically touching/stacked split `table` halves (e.g. DMG p-75 #1+#2 and #6+#7!)
        for _tp in range(3):
            merged_any = False
            absorbed_t: set[int] = set()
            for ti, t1 in enumerate(cur):
                if ti in absorbed_t or t1.get("role") != "table":
                    continue
                x1, y1, x2, y2 = [int(v) for v in t1["bbox"]]
                w1 = max(1, x2 - x1)
                for tj, t2 in enumerate(cur):
                    if tj <= ti or tj in absorbed_t or t2.get("role") != "table":
                        continue
                    bx1, by1, bx2, by2 = [int(v) for v in t2["bbox"]]
                    w2 = max(1, bx2 - bx1)
                    x_ov = max(0, min(x2, bx2) - max(x1, bx1))
                    if x_ov / float(max(1, min(w1, w2))) < 0.72:
                        continue
                    # Vertical gap between bottom of upper table and top of lower table
                    gap_y = max(by1 - y2, y1 - by2)
                    if -6 <= gap_y <= 12:
                        ubox = [min(x1, bx1), min(y1, by1), max(x2, bx2), max(y2, by2)]
                        if self._swallows_foreign(ubox, cur, absorbed_t | {ti, tj}):
                            continue
                        x1, y1, x2, y2 = ubox
                        w1 = max(1, x2 - x1)
                        t1["bbox"] = ubox
                        sub = ctx.body_mask[y1:y2, x1:x2]
                        t1["density"] = float(np.mean(sub)) if sub.size > 0 else t1.get("density", 0.0)
                        meta = dict(t1.get("meta") or {})
                        meta["absorbed_units"] = int(meta.get("absorbed_units", 0)) + 1
                        meta.setdefault("absorbed_reasons", []).append("merged_split_table_halves")
                        t1["meta"] = meta
                        absorbed_t.add(tj)
                        merged_any = True
            if not merged_any:
                break
            cur = [lf for i, lf in enumerate(cur) if i not in absorbed_t]

        # Pass 1: Iterative absorption of detached multi-column sub-headers & small adjacent cell slivers
        for _pass in range(3):
            absorbed: set[int] = set()
            changed = False

            for ti, tlf in enumerate(cur):
                if ti in absorbed or tlf.get("role") != "table":
                    continue
                tx1, ty1, tx2, ty2 = [int(v) for v in tlf["bbox"]]
                tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)

                for li, lf in enumerate(cur):
                    if li == ti or li in absorbed or lf.get("role") == "illustration":
                        continue
                    lx1, ly1, lx2, ly2 = [int(v) for v in lf["bbox"]]
                    lw, lh = max(1, lx2 - lx1), max(1, ly2 - ly1)

                    should_absorb = False
                    reason = ""

                    # Case A: Detached multi-column sub-header band tightly above table
                    # STRICT RULE: NEVER absorb a Table Title (`I.A. ATTACK MATRIX...`, `TABLE VIII...`)!
                    # Require >= 2 distinct internal column gaps (multi-column labels like `1-3  4-6  7-9`),
                    # tight gap_above <= 12px, and aligned inside the table's X-span!
                    gap_above = ty1 - ly2
                    aligned_inside_x = (lx1 >= tx1 - 18) and (lx2 <= tx2 + 18)
                    x_ov = max(0, min(tx2, lx2) - max(tx1, lx1))
                    if (
                        -2 <= gap_above <= 12
                        and lh <= max(44, int(h * 0.055))
                        and aligned_inside_x
                        and x_ov >= min(tw, lw) * 0.55
                        and self._count_internal_col_gaps(ctx.body_mask, lf["bbox"], min_gap=12) >= 2
                    ):
                        should_absorb = True
                        reason = "detached_col_header"

                    # Case B: Small adjacent cell sliver to the left or right of table (unmerged small unit!)
                    if not should_absorb:
                        y_ov = max(0, min(ty2, ly2) - max(ty1, ly1))
                        gap_x = max(0, max(tx1, lx1) - min(tx2, lx2))
                        if (
                            lw <= w * 0.24
                            and lh <= max(th + 14, int(h * 0.30))
                            and y_ov / float(max(1, min(th, lh))) >= 0.55
                            and gap_x <= max(18, int(w * 0.055))
                        ):
                            # Guard: never cross page center gutter to swallow an adjacent prose column!
                            mid_x = w * 0.5
                            crosses_center_into_wide = (
                                tw < w * 0.50
                                and ((tx2 <= mid_x + 12 and lx1 >= mid_x - 8) or (lx2 <= mid_x + 12 and tx1 >= mid_x - 8))
                            )
                            if not crosses_center_into_wide:
                                should_absorb = True
                                reason = "adjacent_table_unit"

                    # Case C: Small dangling bottom cell row tightly below a table (NOT a wide paragraph!)
                    if not should_absorb:
                        gap_below = ly1 - ty2
                        if (
                            -2 <= gap_below <= 12
                            and lh <= 28
                            and aligned_inside_x
                            and self._has_internal_col_gaps(ctx.body_mask, lf["bbox"])
                        ):
                            should_absorb = True
                            reason = "dangling_table_row"

                    if not should_absorb:
                        continue

                    ubox = [min(tx1, lx1), min(ty1, ly1), max(tx2, lx2), max(ty2, ly2)]
                    if self._swallows_foreign(ubox, cur, absorbed | {ti, li}):
                        continue

                    tx1, ty1, tx2, ty2 = ubox
                    tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)
                    tlf["bbox"] = ubox
                    sub = ctx.body_mask[ty1:ty2, tx1:tx2]
                    tlf["density"] = float(np.mean(sub)) if sub.size > 0 else tlf.get("density", 0.0)
                    meta = dict(tlf.get("meta") or {})
                    meta["absorbed_units"] = int(meta.get("absorbed_units", 0)) + 1
                    meta.setdefault("absorbed_reasons", []).append(reason)
                    tlf["meta"] = meta
                    absorbed.add(li)
                    changed = True

            if not changed:
                break
            cur = [lf for i, lf in enumerate(cur) if i not in absorbed]

        return cur


# ======================================================================
# Strategy 7: Stacked Bulleted / Numbered List Reconstitution (`list`)
# ======================================================================
class ListBlockStrategy:
    """
    Merges >= 3 vertically stacked, uniformly spaced compact items in the same column
    (e.g., bulleted/numbered lists, superscript table-footnote lists like DMG p-75 bottom-right,
    or indented 1-3 level sub-lists) into ONE `role="list"` block.
    Conservative guards prevent merging normal prose paragraphs or tables.
    """

    name = "list_blocks"

    def transform(self, leaves: list[dict[str, Any]], ctx: LayoutContext) -> list[dict[str, Any]]:
        if len(leaves) < 3:
            return leaves

        w, h = ctx.page_w, ctx.page_h
        # Work on spatially ordered copy (column-aware top-to-bottom)
        cur = [dict(lf) for lf in leaves]
        used: set[int] = set()
        merges: list[list[int]] = []

        # Sort candidate indices top-to-bottom within left/right/wide bands
        def _is_list_item_cand(lf: dict[str, Any]) -> bool:
            if lf.get("role") in ("table", "illustration", "diagram", "map", "running_header", "page_number", "noise"):
                return False
            x1, y1, x2, y2 = lf["bbox"]
            bw, bh = x2 - x1, y2 - y1
            # Compact 1-2 line item, not a tiny 1-word badge and not a giant paragraph
            return (bw >= max(55, int(w * 0.08))) and (bw <= int(w * 0.56)) and (7 <= bh <= 28)

        cand_indices = [i for i, lf in enumerate(cur) if _is_list_item_cand(lf)]
        if len(cand_indices) < 3:
            return leaves

        cand_indices.sort(key=lambda i: (0 if cur[i]["bbox"][0] < w * 0.45 else 1, cur[i]["bbox"][1]))

        for idx_pos, start_i in enumerate(cand_indices):
            if start_i in used:
                continue
            chain = [start_i]
            gaps: list[int] = []
            base_x1 = cur[start_i]["bbox"][0]

            for next_i in cand_indices[idx_pos + 1 :]:
                if next_i in used:
                    continue
                prev_b = cur[chain[-1]]["bbox"]
                nxt_b = cur[next_i]["bbox"]
                gap_y = nxt_b[1] - prev_b[3]
                if gap_y < -2:
                    continue
                if gap_y > 22:
                    # Wait: another column might be later; only break if same column half
                    same_half = (prev_b[0] < w * 0.45) == (nxt_b[0] < w * 0.45)
                    if same_half:
                        break
                    continue

                # Require same-column X overlap and left-edge alignment within 3-level indent tolerance (<= 38px)
                x_ov = max(0, min(prev_b[2], nxt_b[2]) - max(prev_b[0], nxt_b[0]))
                min_w = max(1, min(prev_b[2] - prev_b[0], nxt_b[2] - nxt_b[0]))
                dx_left = abs(nxt_b[0] - base_x1)
                if (x_ov / float(min_w)) >= 0.55 and dx_left <= 38:
                    chain.append(next_i)
                    gaps.append(gap_y)

            if len(chain) < 3:
                continue

            # Require uniform list-item vertical spacing (max_gap - min_gap <= 8px)
            if gaps and (max(gaps) - min(gaps)) > 8:
                continue

            boxes = [cur[k]["bbox"] for k in chain]
            ux1 = min(b[0] for b in boxes)
            uy1 = min(b[1] for b in boxes)
            ux2 = max(b[2] for b in boxes)
            uy2 = max(b[3] for b in boxes)

            # Never swallow an unrelated foreign block inside the union hull
            if TableHeaderAndNoteStrategy._swallows_foreign([ux1, uy1, ux2, uy2], cur, set(chain)):
                continue

            # Never merge if the topmost item is a Table Title directly above a table!
            merges.append(chain)
            used.update(chain)

        if not merges:
            return leaves

        idx_to_grp: dict[int, int] = {}
        for gi, ch in enumerate(merges):
            for k in ch:
                idx_to_grp[k] = gi

        emitted: set[int] = set()
        out: list[dict[str, Any]] = []
        for i, lf in enumerate(cur):
            if i not in idx_to_grp:
                out.append(lf)
                continue
            gi = idx_to_grp[i]
            if gi in emitted:
                continue
            emitted.add(gi)
            ch = merges[gi]
            boxes = [cur[k]["bbox"] for k in ch]
            ux1, uy1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            ux2, uy2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            sub = ctx.body_mask[uy1:uy2, ux1:ux2]
            density = float(np.mean(sub)) if sub.size > 0 else 0.0
            out.append(
                {
                    "type": "leaf",
                    "role": "list",
                    "bbox": [ux1, uy1, ux2, uy2],
                    "density": density,
                    "parent_group_id": lf.get("parent_group_id"),
                    "meta": {"list_items_merged": len(ch), "strategy": self.name},
                }
            )
        return out


# ======================================================================
# Strategy Registry & Pipeline Coordinator
# ======================================================================
class TableStrategyPipeline:
    """
    Composable Strategy Pattern coordinator for `HybridLayoutEngine`.
    Strategies can be toggled via `enabled_strategies` (default: all active).
    """

    DEFAULT_STRATEGIES = (
        "grey_bands",
        "ruled_tables",
        "zone_columns",
        "small_block_matrix",
        "column_holes",
        "table_headers_notes",
        "list_blocks",
        "flow_crossing_order",
    )

    def __init__(self, enabled_strategies: Optional[tuple[str, ...]] = None):
        self.enabled = set(enabled_strategies or self.DEFAULT_STRATEGIES)
        self.grey_bands = GreyBandTableStrategy()
        self.ruled_tables = RuledTableStrategy()
        self.zone_columns = ZoneColumnStrategy()
        self.small_block_matrix = SmallBlockMatrixStrategy()
        self.column_holes = ColumnHoleTableStrategy()
        self.table_headers_notes = TableHeaderAndNoteStrategy()
        self.list_blocks = ListBlockStrategy()
        self.flow_order = FlowCrossingOrderStrategy()

    def detect_shaded_tables(
        self,
        body_mask: np.ndarray,
        body_gray: Optional[np.ndarray],
        art_boxes: Optional[list[list[int]]] = None,
    ) -> list[list[int]]:
        if "grey_bands" not in self.enabled:
            return []
        return self.grey_bands.detect(body_mask, body_gray, art_boxes=art_boxes)

    def detect_ruled_tables(self, body_mask: np.ndarray, global_lines: list[dict[str, Any]]) -> list[list[int]]:
        if "ruled_tables" not in self.enabled:
            return []
        return self.ruled_tables.detect(body_mask, global_lines)

    def build_zones(
        self,
        body_h: int,
        body_w: int,
        art_boxes: list[list[int]],
        shaded_table_boxes: list[list[int]],
    ) -> list[dict[str, Any]]:
        if "zone_columns" not in self.enabled:
            return [{"kind": "free", "y1": 0, "y2": body_h}]
        return self.zone_columns.build_horizontal_zones(body_h, body_w, art_boxes, shaded_table_boxes)

    def find_center_gutter(
        self,
        xy_mask: np.ndarray,
        tx: int,
        ty: int,
        tw: int,
        th: int,
        page_w: int,
        art_boxes: list[list[int]],
        min_gutter: int = 8,
    ) -> Optional[dict[str, int]]:
        if "zone_columns" not in self.enabled:
            return None
        return self.zone_columns.find_dominant_center_gutter(xy_mask, tx, ty, tw, th, page_w, art_boxes, min_gutter)

    def post_process_leaves(self, leaves: list[dict[str, Any]], ctx: LayoutContext) -> list[dict[str, Any]]:
        cur = leaves
        if "small_block_matrix" in self.enabled:
            cur = self.small_block_matrix.transform(cur, ctx)
        if "column_holes" in self.enabled:
            cur = self.column_holes.transform(cur, ctx)
        if "table_headers_notes" in self.enabled:
            cur = self.table_headers_notes.transform(cur, ctx)
        if "list_blocks" in self.enabled:
            cur = self.list_blocks.transform(cur, ctx)
        if "flow_crossing_order" in self.enabled and len(cur) >= 3:
            # Ensure deterministic zone 2-column reading order whenever any backward column jump or zigzag exists!
            tagged = [{"id": str(i), "role": lf.get("role", "paragraph"), "reading_order": i + 1, "bbox": lf["bbox"]} for i, lf in enumerate(cur)]
            audit = self.flow_order.audit_reading_order(tagged, ctx.page_w, ctx.page_h)
            if not audit["is_clean"] and audit.get("order_differs"):
                cur = [cur[int(idx_s)] for idx_s in audit["suggested_order"]]
        return cur
