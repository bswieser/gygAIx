"""
Multi-Signal Signed Heat-Based Chunk Retriever & Lateral Inhibition Engine (`src/heat_retriever.py`).

Implements ADR-013 & ADR-015 (100% content-agnostic, works on ANY manual):
  Pass 1 — Excitatory Injection & Diffusion (`+w`):
    1. Injects positive heat onto atomic Level-0 blocks/factoids from 4 complementary signals:
         - Stage-0 Structural Corridor (TOC / List of Tables / Back-of-Book Index)
         - Top-Down Pyramid + 768-d Dense Vector RAG + FTS5 BM25 (fair cross-book scoring)
         - 5W+1H GraphRAG Intersection (`WHO`, `HOW:level`, `WHAT`)
         - Decaying Multi-Turn Thermal Carryover (`prior_heat * decay`)
    2. Diffuses heat 1 hop across structural & semantic edges (`RELATES_TO`, `NEXT_ON_PAGE`,
       `SEE_ALSO`, `REFERENCES`, `DEFINED_IN_GLOSSARY`) so headers, captions, footnotes, and
       continuations travel with hot blocks while unrelated cold columns stay at 0.0!
  Pass 2 — Signed Lateral Inhibition / "Mexican-Hat" Suppression (`-alpha * w`, ADR-015):
    3. Fires sparse negative inhibitory signals along learned tension edges in SQLite:
         - `DISJOINT_SIBLING`: learned per-book sibling cliques (e.g., classes/factions/levels)
           cool rival concepts without any hardcoded dictionaries (with multi-target exemption!).
         - `CONTRASTS_WITH`: winner-take-all lateral inhibition suppresses colliding homonyms
           in disjoint chapters (`Magic Missile` cools `Missile Discharge`).
         - `OVERRIDES` / `INHIBITS`: suppresses RAW rules replaced by active World House Rules
           or negated by an active counter-rule.
  4. Packs the hottest contiguous block clusters (sorted in natural reading order per page)
     cleanly within the 5-page Rules budget — eliminating unrelated column noise!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from src.factoid_graph import extract_levels_generic

_STRUCTURAL_DIFFUSE_RELS = {"RELATES_TO", "NEXT_ON_PAGE", "SEE_ALSO", "REFERENCES", "DEFINED_IN_GLOSSARY"}


def _slug_simple(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def _singular(s: str) -> str:
    if len(s) >= 5 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
        return s[:-1]
    return s


def retrieve_hot_chunks(
    *,
    sub_queries: list[dict[str, Any]],
    kb: Any,
    book_map_hits: list[dict[str, Any]],
    book_ids: Optional[list[str]] = None,
    who_targets: Optional[list[str]] = None,
    who_exclusions: Optional[list[str]] = None,
    level_targets: Optional[list[int]] = None,
    prefer_tables: bool = False,
    prior_heat: Optional[dict[str, float]] = None,
    active_overrides: Optional[list[str]] = None,
    turn_decay: float = 0.42,
    diffuse_decay: float = 0.52,
    max_hot_blocks: int = 18,
) -> dict[str, Any]:
    """
    Executes Multi-Query Heat-Based Spreading Activation across `kb` (`RulesKnowledgeBase`).

    Each entry in `sub_queries` is `{"role": str, "query": str, "weight": float}`.
    Returns:
      - `hot_blocks`: ranked atomic blocks with `heat`, `signals[]`, `content_markdown`, `pdf_pages`, `printed_pages`
      - `next_heat`: compact `{node_id: heat}` map to carry forward into the next chat turn
      - `pyramid`: merged Book -> Chapter -> Section path across sub-queries
      - `graph_5w1h_stats`: transparent counts of 5W+1H boosts & sibling cools
    """
    allowed_books = {b.strip().lower() for b in (book_ids or []) if b and b.strip()} or None
    heat: dict[str, float] = {}
    signals: dict[str, list[str]] = {}
    node_cache: dict[str, dict[str, Any]] = {}
    merged_books: dict[str, dict[str, Any]] = {}
    merged_chapters: dict[str, dict[str, Any]] = {}
    merged_sections: dict[str, dict[str, Any]] = {}
    used_pyramid = False

    def _inject(nid: str, delta: float, tag: str, meta: Optional[dict[str, Any]] = None) -> None:
        if not nid:
            return
        heat[nid] = heat.get(nid, 0.0) + float(delta)
        if tag:
            lst = signals.setdefault(nid, [])
            if tag not in lst:
                lst.append(tag)
        if meta and nid not in node_cache:
            node_cache[nid] = dict(meta)

    # 1. Decaying Multi-Turn Thermal Carryover (keeps active topic warm on follow-up turns!)
    for nid, prev_h in (prior_heat or {}).items():
        decayed = round(float(prev_h) * turn_decay, 3)
        if decayed >= 0.15:
            _inject(nid, min(0.55, decayed), "thermal_carry")

    # 2. Multi-Query Top-Down Pyramid + 768-d Vector + BM25 Heat Injection (max-capped so multi-query never inflates!)
    rag_peak: dict[str, float] = {}
    for sq in sub_queries:
        q_str = (sq.get("query") or "").strip()
        role_lbl = sq.get("role") or "primary"
        wt = float(sq.get("weight", 1.0))
        if not q_str:
            continue

        def _inject_rag(nid: str, sc_val: float, meta_obj: dict[str, Any]) -> None:
            prev_p = rag_peak.get(nid, 0.0)
            if sc_val > prev_p:
                delta = (sc_val - prev_p) + (0.12 if prev_p > 0 else 0.0)
                rag_peak[nid] = sc_val
            else:
                delta = 0.12
            _inject(nid, delta, f"rag:{role_lbl}", meta_obj)

        if hasattr(kb, "hierarchical_drill_down"):
            pyr = kb.hierarchical_drill_down(
                q_str,
                book_ids=list(allowed_books) if allowed_books else None,
                top_books=3,
                top_chapters=4,
                top_sections=6,
                top_blocks=14,
            )
            if pyr.get("used_pyramid"):
                used_pyramid = True
            for b in pyr.get("books") or []:
                if b["id"] not in merged_books or b["score"] > merged_books[b["id"]]["score"]:
                    merged_books[b["id"]] = b
            for c in pyr.get("chapters") or []:
                if c["id"] not in merged_chapters or c["score"] > merged_chapters[c["id"]]["score"]:
                    merged_chapters[c["id"]] = c
            for s in pyr.get("sections") or []:
                if s["id"] not in merged_sections or s["score"] > merged_sections[s["id"]]["score"]:
                    merged_sections[s["id"]] = s
            for rank, blk in enumerate(pyr.get("blocks") or []):
                sc = float(blk.get("score") or 0.5) * wt * (1.0 - min(0.35, rank * 0.025))
                _inject_rag(blk["id"], sc, blk)
        elif hasattr(kb, "search_rules"):
            single_b = next(iter(allowed_books)) if allowed_books and len(allowed_books) == 1 else None
            hits = kb.search_rules(q_str, book_id=single_b, top_k=12, expand_graph=True, mode="fast")
            for rank, h in enumerate(hits):
                bk = (h.get("book_id") or "").lower()
                if allowed_books and bk not in allowed_books:
                    continue
                cit = h.get("citation") or {}
                pdf_ps = cit.get("pdf_pages") or ([cit["pdf_page"]] if cit.get("pdf_page") else h.get("pages") or [])
                blk = {
                    "id": h["id"],
                    "book_id": bk,
                    "node_type": h.get("node_type") or "rule",
                    "title": h.get("title") or "",
                    "score": float(h.get("score") or 0.5),
                    "printed_pages": h.get("pages") or [],
                    "pdf_pages": [int(p) for p in pdf_ps if isinstance(p, int) and p > 0],
                    "structured_data": h.get("structured_data"),
                    "content_markdown": h.get("content_markdown") or "",
                }
                _inject_rag(blk["id"], blk["score"] * wt, blk)

    # 3. SQLite 5W+1H GraphRAG Intersection + Stage-0 Structural Corridor + 2-Pass Signed Mexican-Hat!
    graph_stats: dict[str, Any] = {
        "corridor_blocks": 0,
        "who_boosted": 0,
        "who_cooled": 0,
        "level_boosted": 0,
        "level_cooled": 0,
        "diffused_blocks": 0,
        "learned_inhibited_siblings": [],
        "sibling_cooled": 0,
        "homonym_inhibited": 0,
        "override_inhibited": 0,
    }
    if hasattr(kb, "_connect"):
        try:
            with kb._connect() as conn:
                # 3a. Stage-0 Structural Corridor Heat (injects heat onto blocks on TOC/Index/Table-List pages!)
                corridor_pages: dict[tuple[str, int], tuple[float, str]] = {}
                for bmh in book_map_hits or []:
                    bk = (bmh.get("book_id") or "").lower()
                    if allowed_books and bk not in allowed_books:
                        continue
                    src = bmh.get("source") or "toc"
                    c_h = 0.55 if src in ("table_list", "executable_table", "back_index") else 0.35
                    for p in (bmh.get("pdf_pages") or [])[:4]:
                        key = (bk, int(p))
                        if key not in corridor_pages or c_h > corridor_pages[key][0]:
                            corridor_pages[key] = (c_h, f"corridor:{src}")

                if corridor_pages:
                    bk_set = sorted({bk for bk, _ in corridor_pages})
                    ph_b = ",".join("?" for _ in bk_set)
                    for r in conn.execute(
                        f"SELECT id, book_id, node_type, title, pages_json, citation_json FROM nodes "
                        f"WHERE node_type NOT IN ('book_summary','chapter_summary','section_summary') AND LOWER(book_id) IN ({ph_b})",
                        bk_set,
                    ).fetchall():
                        bk = (r["book_id"] or "").lower()
                        try:
                            cit = json.loads(r["citation_json"] or "{}")
                            pr_p = json.loads(r["pages_json"] or "[]")
                        except Exception:
                            cit, pr_p = {}, []
                        pdfs = []
                        if isinstance(cit.get("pdf_pages"), list):
                            pdfs.extend(int(x) for x in cit["pdf_pages"] if isinstance(x, int))
                        if isinstance(cit.get("pdf_page"), int):
                            pdfs.append(int(cit["pdf_page"]))
                        if not pdfs:
                            pdfs = [int(x) for x in pr_p if isinstance(x, int)]
                        for pp in pdfs:
                            if (bk, pp) in corridor_pages:
                                ch_val, ch_tag = corridor_pages[(bk, pp)]
                                # Extra heat for tables when user asks for a table/list!
                                bonus = 0.25 if (prefer_tables and r["node_type"] == "table") else 0.0
                                _inject(r["id"], ch_val + bonus, ch_tag)
                                graph_stats["corridor_blocks"] += 1
                                break

                # 3b. True 5W+1H GraphRAG Set Intersection & Rival Cooling (purely from stored `WHO` / `HOW` edges!)
                who_slugs = {_singular(_slug_simple(w)) for w in (who_targets or []) if w}
                excl_slugs = {_singular(_slug_simple(w)) for w in (who_exclusions or []) if w}
                lvl_set = {int(lv) for lv in (level_targets or []) if isinstance(lv, int)}

                who_matched_ids: set[str] = set()
                if who_slugs:
                    who_edge_targets = [f"who:{w}" for w in who_slugs]
                    ph_w = ",".join("?" for _ in who_edge_targets)
                    for er in conn.execute(
                        f"SELECT source FROM edges WHERE rel_type = 'WHO' AND target IN ({ph_w})",
                        who_edge_targets,
                    ).fetchall():
                        who_matched_ids.add(er["source"])

                lvl_matched_ids: set[str] = set()
                if lvl_set:
                    lvl_edge_targets = [f"how:level:{lv}" for lv in lvl_set]
                    ph_l = ",".join("?" for _ in lvl_edge_targets)
                    for er in conn.execute(
                        f"SELECT source FROM edges WHERE rel_type = 'HOW' AND target IN ({ph_l})",
                        lvl_edge_targets,
                    ).fetchall():
                        lvl_matched_ids.add(er["source"])

                # Exact mathematical set intersection (`WHO ∩ HOW:level`) gets highest precision heat!
                if who_matched_ids and lvl_matched_ids:
                    inter_ids = who_matched_ids & lvl_matched_ids
                    # Check which intersection nodes are tables when user wants a list/table
                    inter_types: dict[str, str] = {}
                    if inter_ids:
                        il = list(inter_ids)[:200]
                        ph_i = ",".join("?" for _ in il)
                        inter_types = {
                            r["id"]: r["node_type"]
                            for r in conn.execute(f"SELECT id, node_type FROM nodes WHERE id IN ({ph_i})", il).fetchall()
                        }
                    for nid in inter_ids:
                        tbl_b = 0.45 if (prefer_tables and inter_types.get(nid) == "table") else 0.0
                        _inject(nid, 1.25 + tbl_b, "5w1h:INTERSECTION_WHO_HOW")
                        graph_stats["who_boosted"] += 1
                        graph_stats["level_boosted"] += 1
                    # Boost remaining `WHO`-matched nodes cleanly (progression tables, class headers)
                    for nid in who_matched_ids - inter_ids:
                        if nid in heat or prefer_tables:
                            _inject(nid, 0.55, "5w1h:WHO_match")
                            graph_stats["who_boosted"] += 1
                    # NEVER flood cold rival-class nodes that only matched `HOW:level` without `WHO`!
                    for nid in lvl_matched_ids - inter_ids:
                        if nid in heat:
                            _inject(nid, 0.20, "5w1h:HOW_level_match")
                            graph_stats["level_boosted"] += 1
                else:
                    for nid in who_matched_ids:
                        if nid in heat or prefer_tables:
                            _inject(nid, 0.55, "5w1h:WHO_match")
                            graph_stats["who_boosted"] += 1
                    for nid in lvl_matched_ids:
                        if nid in heat:
                            _inject(nid, 0.45, "5w1h:HOW_level_match")
                            graph_stats["level_boosted"] += 1

                # 3c. Pass 1 Excitatory Diffusion: 1-Hop Spreading Activation Across Structural Edges
                #     Lets headers, captions, and footnotes catch heat from hot tables/rules while cold columns stay 0!
                top_seeds = sorted(
                    ((h, nid) for nid, h in heat.items() if h >= 0.75),
                    reverse=True,
                )[:10]
                if top_seeds:
                    seed_ids = [nid for _, nid in top_seeds]
                    seed_heat = dict((nid, h) for h, nid in top_seeds)
                    ph_s = ",".join("?" for _ in seed_ids)
                    rel_list = sorted(_STRUCTURAL_DIFFUSE_RELS)
                    ph_r = ",".join("?" for _ in rel_list)
                    diff_edges = conn.execute(
                        f"SELECT source, target, rel_type FROM edges WHERE (source IN ({ph_s}) OR target IN ({ph_s})) AND rel_type IN ({ph_r})",
                        seed_ids + seed_ids + rel_list,
                    ).fetchall()
                    for er in diff_edges:
                        u, v, rtype = er["source"], er["target"], er["rel_type"]
                        if u in seed_heat and v not in seed_heat:
                            d_h = min(0.75, round(seed_heat[u] * diffuse_decay, 3))
                            if d_h >= 0.30:
                                _inject(v, d_h, f"diffuse:{rtype}")
                                graph_stats["diffused_blocks"] += 1
                        elif v in seed_heat and u not in seed_heat:
                            d_h = min(0.75, round(seed_heat[v] * diffuse_decay, 3))
                            if d_h >= 0.30:
                                _inject(u, d_h, f"diffuse:{rtype}")
                                graph_stats["diffused_blocks"] += 1

                # ======================================================================
                # 3d. Pass 2 Signed Lateral Inhibition ("Mexican-Hat", ADR-015)
                #     100% learned from SQLite sparse tension edges — ZERO hardcoded domain lists!
                # ======================================================================

                # 2A. Learned Concept Sibling Inhibition (`DISJOINT_SIBLING` for WHO & HOW:level)
                learned_who_sibs: set[str] = set()
                if who_slugs:
                    who_src = [f"who:{w}" for w in who_slugs]
                    ph_ws = ",".join("?" for _ in who_src)
                    for er in conn.execute(
                        f"SELECT target FROM edges WHERE rel_type = 'DISJOINT_SIBLING' AND source IN ({ph_ws})",
                        who_src,
                    ).fetchall():
                        tgt = str(er["target"] or "")
                        if tgt.startswith("who:"):
                            sib_slug = tgt.split(":", 1)[1]
                            # Multi-target exemption: never inhibit a sibling that is ALSO actively requested!
                            if sib_slug and sib_slug not in who_slugs:
                                learned_who_sibs.add(sib_slug)

                inhibited_who_slugs = learned_who_sibs | (excl_slugs - who_slugs)
                graph_stats["learned_inhibited_siblings"] = sorted(learned_who_sibs)[:12]

                inhibited_lvl_nums: set[int] = set()
                if lvl_set:
                    lvl_src = [f"how:level:{lv}" for lv in lvl_set]
                    ph_ls = ",".join("?" for _ in lvl_src)
                    for er in conn.execute(
                        f"SELECT target FROM edges WHERE rel_type = 'DISJOINT_SIBLING' AND source IN ({ph_ls})",
                        lvl_src,
                    ).fetchall():
                        tgt = str(er["target"] or "")
                        if tgt.startswith("how:level:") and tgt.split(":")[-1].isdigit():
                            lv_num = int(tgt.split(":")[-1])
                            if lv_num not in lvl_set:
                                inhibited_lvl_nums.add(lv_num)

                active_ids = [nid for nid, hv in heat.items() if hv > 0.0]
                if active_ids and (inhibited_who_slugs or lvl_set):
                    inhibit_words = sorted({
                        tok
                        for w in inhibited_who_slugs
                        for tok in (w.replace("_", " "), w.replace("_", "-"))
                        if len(tok) >= 3
                    })
                    who_words = sorted({
                        tok
                        for w in who_slugs
                        for tok in (w.replace("_", " "), w.replace("_", "-"))
                        if len(tok) >= 3
                    })
                    for i in range(0, len(active_ids), 400):
                        batch = active_ids[i : i + 400]
                        ph_a = ",".join("?" for _ in batch)
                        e_by_src: dict[str, list[tuple[str, str]]] = {}
                        for er in conn.execute(
                            f"SELECT source, target, rel_type FROM edges WHERE source IN ({ph_a}) AND rel_type IN ('WHO', 'HOW')",
                            batch,
                        ).fetchall():
                            e_by_src.setdefault(er["source"], []).append((er["rel_type"], er["target"]))
                        bc_rows = {
                            r["id"]: f"{r['title'] or ''} {r['breadcrumb_json'] or ''}".lower()
                            for r in conn.execute(f"SELECT id, title, breadcrumb_json FROM nodes WHERE id IN ({ph_a})", batch).fetchall()
                        }
                        for nid in batch:
                            elist = e_by_src.get(nid, [])
                            n_whos = {t.split(":", 1)[1] for rt, t in elist if rt == "WHO" and ":" in t}
                            n_lvls = {
                                int(t.split(":")[-1])
                                for rt, t in elist
                                if rt == "HOW" and t.startswith("how:level:") and t.split(":")[-1].isdigit()
                            }
                            bc_txt = bc_rows.get(nid, "")
                            rival_by_edge = bool(
                                inhibited_who_slugs
                                and (n_whos & inhibited_who_slugs)
                                and not (n_whos & who_slugs)
                            )
                            rival_by_hdr = bool(
                                inhibit_words
                                and not (n_whos & who_slugs)
                                and any(re.search(rf"\b{re.escape(iw)}\b", bc_txt) for iw in inhibit_words)
                                and not any(re.search(rf"\b{re.escape(ww)}\b", bc_txt) for ww in who_words)
                            )
                            if rival_by_edge or rival_by_hdr:
                                _inject(nid, -0.85, "inhibit:DISJOINT_SIBLING_WHO")
                                graph_stats["sibling_cooled"] += 1
                                graph_stats["who_cooled"] += 1
                            wrong_lvl = bool(
                                lvl_set
                                and n_lvls
                                and not (n_lvls & lvl_set)
                                and (not inhibited_lvl_nums or bool(n_lvls & inhibited_lvl_nums))
                            )
                            if wrong_lvl:
                                _inject(nid, -0.55, "inhibit:DISJOINT_SIBLING_LEVEL")
                                graph_stats["level_cooled"] += 1

                # 2B. Winner-Take-All Homonym Lateral Inhibition (`CONTRASTS_WITH`)
                #     Strong winning hot nodes suppress colliding homonyms in disjoint chapters;
                #     equal-heat candidates (e.g. "Compare X vs Y") do NOT mutually suppress!
                top_winners = sorted(
                    ((h, nid) for nid, h in heat.items() if h >= 0.70),
                    reverse=True,
                )[:12]
                if top_winners:
                    win_ids = [nid for _, nid in top_winners]
                    ph_win = ",".join("?" for _ in win_ids)
                    homonym_penalties: dict[str, float] = {}
                    for er in conn.execute(
                        f"SELECT source, target FROM edges WHERE rel_type = 'CONTRASTS_WITH' AND source IN ({ph_win})",
                        win_ids,
                    ).fetchall():
                        u, v = er["source"], er["target"]
                        hu = heat.get(u, 0.0)
                        hv = heat.get(v, 0.0)
                        # Strict winner-take-all asymmetry: only stronger winner suppresses weaker homonym!
                        if hv > 0.0 and hu > hv + 0.08:
                            pen = round(min(1.15, 0.35 + 0.50 * (hu - hv)), 3)
                            if pen > homonym_penalties.get(v, 0.0):
                                homonym_penalties[v] = pen
                    for loser_id, pen in homonym_penalties.items():
                        _inject(loser_id, -pen, "inhibit:CONTRASTS_WITH")
                        graph_stats["homonym_inhibited"] += 1

                # 2C. Explicit Override / House-Rule Suppression (`OVERRIDES`, `INHIBITS`)
                explicit_ovr = {str(x).strip() for x in (active_overrides or []) if str(x).strip()}
                warm_ovr_sources = {nid for nid, h in heat.items() if h >= 0.55}
                ovr_sources = sorted(explicit_ovr | warm_ovr_sources)
                if ovr_sources:
                    suppressed_targets: dict[str, tuple[str, str, float]] = {}
                    for i in range(0, len(ovr_sources), 300):
                        batch = ovr_sources[i : i + 300]
                        ph_o = ",".join("?" for _ in batch)
                        for er in conn.execute(
                            f"SELECT source, target, rel_type FROM edges "
                            f"WHERE rel_type IN ('OVERRIDES', 'INHIBITS') AND source IN ({ph_o})",
                            batch,
                        ).fetchall():
                            u, v, rt = er["source"], er["target"], er["rel_type"]
                            hv = heat.get(v, 0.0)
                            if hv <= 0.0:
                                continue
                            if u in explicit_ovr or heat.get(u, 0.0) >= hv:
                                if v not in suppressed_targets:
                                    suppressed_targets[v] = (u, rt, hv)
                    for target_id, (src_id, rt, old_hv) in suppressed_targets.items():
                        _inject(target_id, -1.25, f"inhibit:{rt}")
                        graph_stats["override_inhibited"] += 1
                        # If an active World House Rule suppressed a warm RAW rule, elevate the House Rule itself!
                        if src_id in explicit_ovr and heat.get(src_id, 0.0) < old_hv + 0.25:
                            _inject(src_id, max(1.10, old_hv + 0.25) - heat.get(src_id, 0.0), f"active:{rt}")

                # 3d. Hydrate full metadata for top hot blocks missing from `node_cache`
                top_ranked_ids = [
                    nid for nid, h in sorted(heat.items(), key=lambda kv: -kv[1])[: max_hot_blocks + 8]
                    if h > 0.15
                ]
                missing = [nid for nid in top_ranked_ids if nid not in node_cache]
                if missing:
                    ph_m = ",".join("?" for _ in missing)
                    for r in conn.execute(f"SELECT * FROM nodes WHERE id IN ({ph_m})", missing).fetchall():
                        bk = (r["book_id"] or "").lower()
                        if allowed_books and bk not in allowed_books:
                            continue
                        if r["node_type"] in ("book_summary", "chapter_summary", "section_summary"):
                            continue
                        cit = json.loads(r["citation_json"] or "{}")
                        pr_p = json.loads(r["pages_json"] or "[]")
                        pdfs: list[int] = []
                        if isinstance(cit.get("pdf_pages"), list):
                            pdfs.extend(int(x) for x in cit["pdf_pages"] if isinstance(x, int) and x > 0)
                        if isinstance(cit.get("pdf_page"), int) and cit["pdf_page"] > 0:
                            pdfs.append(int(cit["pdf_page"]))
                        if not pdfs:
                            pdfs = [int(x) for x in pr_p if isinstance(x, int) and x > 0]
                        node_cache[r["id"]] = {
                            "id": r["id"],
                            "book_id": bk,
                            "node_type": r["node_type"],
                            "title": r["title"],
                            "breadcrumb": json.loads(r["breadcrumb_json"] or "[]"),
                            "printed_pages": pr_p,
                            "pdf_pages": sorted(set(pdfs)),
                            "structured_data": json.loads(r["structured_data_json"]) if r["structured_data_json"] else None,
                            "content_markdown": r["content_markdown"] or "",
                        }
        except Exception:
            pass

    # Assemble final ranked hot blocks (respecting allowed_books + positive heat!)
    hot_blocks: list[dict[str, Any]] = []
    for nid, h_val in sorted(heat.items(), key=lambda kv: -kv[1]):
        if h_val <= 0.15:
            continue
        meta = node_cache.get(nid)
        if not meta:
            continue
        if allowed_books and (meta.get("book_id") or "").lower() not in allowed_books:
            continue
        if meta.get("node_type") in ("book_summary", "chapter_summary", "section_summary"):
            continue
        blk_out = dict(meta)
        blk_out["heat"] = round(h_val, 3)
        blk_out["score"] = round(h_val, 3)
        blk_out["signals"] = signals.get(nid, [])[:5]
        hot_blocks.append(blk_out)
        if len(hot_blocks) >= max_hot_blocks:
            break

    # Compact next-turn thermal map (top 12 hot node IDs normalized <= 1.2)
    next_heat = {
        b["id"]: round(min(1.2, float(b["heat"])), 3)
        for b in hot_blocks[:12]
    }

    return {
        "hot_blocks": hot_blocks,
        "next_heat": next_heat,
        "graph_5w1h_stats": graph_stats,
        "pyramid": {
            "used_pyramid": used_pyramid,
            "books": sorted(merged_books.values(), key=lambda x: -float(x.get("score") or 0))[:3],
            "chapters": sorted(merged_chapters.values(), key=lambda x: -float(x.get("score") or 0))[:4],
            "sections": sorted(merged_sections.values(), key=lambda x: -float(x.get("score") or 0))[:6],
        },
    }


def pack_hot_block_spans(
    hot_blocks: list[dict[str, Any]],
    *,
    max_chars: int = 19000,
    min_heat_ratio: float = 0.35,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Packs the hottest contiguous block clusters (grouped by `(book_id, page)` in natural reading order)
    within the Rules char budget — omitting cold unrelated columns from dense 2-column pages!
    Returns `(formatted_context_markdown, included_blocks)`.
    """
    if not hot_blocks:
        return "", []
    top_h = float(hot_blocks[0].get("heat") or 1.0)
    cutoff = max(0.30, top_h * min_heat_ratio)
    eligible = [b for b in hot_blocks if float(b.get("heat") or 0.0) >= cutoff]
    if not eligible:
        eligible = hot_blocks[:2]

    # Select blocks fitting inside budget (by heat priority), then sort included blocks in reading order!
    chosen: list[dict[str, Any]] = []
    used = 0
    for b in eligible:
        md = (b.get("content_markdown") or "").strip()
        if not md:
            continue
        est = min(len(md), 3400) + 140
        if used + est > max_chars and chosen:
            continue
        chosen.append(b)
        used += est
        if used >= max_chars - 300:
            break

    # Sort chosen blocks naturally by (book_id, first_pdf_page, id) so contiguous blocks read smoothly!
    chosen.sort(key=lambda b: (
        b.get("book_id") or "",
        (b.get("pdf_pages") or [9999])[0],
        b.get("id") or "",
    ))

    parts: list[str] = []
    cur_chars = 0
    for b in chosen:
        rem = max(0, max_chars - cur_chars)
        if rem < 250:
            break
        bk = (b.get("book_id") or "").upper()
        pr = (b.get("printed_pages") or b.get("pdf_pages") or ["?"])[0]
        pdf_p = (b.get("pdf_pages") or ["?"])[0]
        sd = b.get("structured_data") if isinstance(b.get("structured_data"), dict) else {}
        ti = sd.get("table_intent") if isinstance(sd.get("table_intent"), dict) else None
        ti_note = ""
        if ti and ti.get("when_to_use"):
            rb = f" [Roll: {ti['roll_spec']}]" if ti.get("roll_spec") else ""
            ti_note = f"*Table Intent ({ti.get('table_kind')}){rb}: {ti['when_to_use']}*\n"
        md = (b.get("content_markdown") or "").strip()
        if len(md) > min(3400, rem - 120):
            md = md[: max(200, min(3400, rem - 140))].rstrip() + "\n... [trimmed]"
        hdr = f"--- [{bk} p. {pr} (pdf p-{pdf_p}) | {b.get('node_type')} | heat {b.get('heat')}] {b.get('title')} ---"
        chunk = f"{hdr}\n{ti_note}{md}"
        parts.append(chunk)
        cur_chars += len(chunk) + 2

    return "\n\n".join(parts), chosen
