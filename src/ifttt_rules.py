"""
Human-in-the-Loop Correction Telemetry & Safe IFTTT Rule Engine.

Turns manual layout/role edits made in Ingestion Studio into auditable, zero-LLM
`IF <features> THEN <action>` validation rules:
  1. `record_layout_corrections()`: Automatically diffs `old_layout` vs `new_layout`
     on every Save Layout and appends structured events to `workspace/<book_id>/corrections.jsonl`.
  2. `mine_candidate_rules()`: Clusters recurring manual edits (>= min_support) and
     synthesizes tight, conservative IFTTT rules using a strict whitelisted predicate schema.
  3. `backtest_rule()`: Dry-runs any rule in <100ms across all decoded pages in a book,
     measuring `verified_conflicts` (false positives on human-verified pages) and
     `unreviewed_matches` BEFORE the user activates it!
  4. `evaluate_ifttt_rules()`: Safely evaluates active rules during Rationalization
     (`mode="propose"`) and Autonomous Self-Healing (`mode="auto_apply"`).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

VALID_ROLES = {
    "paragraph",
    "list",
    "header",
    "table",
    "illustration",
    "diagram",
    "map",
    "caption",
    "footnote",
    "note_or_legend",
    "running_header",
    "page_number",
    "noise",
}
VALID_MODES = ("propose", "auto_apply", "disabled")
VALID_OPS = ("retag", "delete", "reocr", "flag")

_DICE_ROW_PAT = re.compile(r"(?m)^\s*(?:\d{1,2}\s*[-–]\s*\d{1,2}|\d{1,2})\s{2,}\S")
_TABLE_TITLE_PAT = re.compile(r"\b(?:TABLE|CHART|MATRIX)\s+[IVX0-9A-Z]+", re.I)


# ======================================================================
# 1. Deterministic Block Feature Extraction
# ======================================================================
def extract_block_features(
    lb: dict[str, Any],
    db: Optional[dict[str, Any]],
    layout: dict[str, Any],
) -> dict[str, Any]:
    """Extracts normalized geometric + text features for a single layout block."""
    pm = layout.get("page_metadata") or {}
    sw = float(max(1, int(pm.get("source_width") or 800)))
    sh = float(max(1, int(pm.get("source_height") or 1000)))
    x1, y1, x2, y2 = [float(v) for v in (lb.get("bbox") or [0, 0, 0, 0])]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    content = (db.get("content") or "").strip() if isinstance(db, dict) else ""
    words = re.findall(r"[A-Za-z0-9]+", content)
    alpha_chars = [c for c in content if c.isalpha()]
    upper_ratio = (sum(1 for c in alpha_chars if c.isupper()) / float(len(alpha_chars))) if alpha_chars else 0.0

    # Check proximity to any illustration on the same page
    near_art = False
    for other in layout.get("blocks") or []:
        if other.get("id") == lb.get("id") or other.get("role") != "illustration":
            continue
        ox1, oy1, ox2, oy2 = [float(v) for v in (other.get("bbox") or [0, 0, 0, 0])]
        x_ov = min(x2, ox2) - max(x1, ox1)
        y_gap = min(abs(y1 - oy2), abs(oy1 - y2))
        if x_ov > 0 and y_gap <= sh * 0.045:
            near_art = True
            break

    touches_margin = (x1 <= sw * 0.025) or (x2 >= sw * 0.975) or (y1 <= sh * 0.025) or (y2 >= sh * 0.975)

    return {
        "role": lb.get("role") or "paragraph",
        "x1_norm": round(x1 / sw, 3),
        "y1_norm": round(y1 / sh, 3),
        "x2_norm": round(x2 / sw, 3),
        "y2_norm": round(y2 / sh, 3),
        "w_norm": round(bw / sw, 3),
        "h_norm": round(bh / sh, 3),
        "aspect": round(bw / bh, 2),
        "chars": len(content),
        "word_count": len(words),
        "has_pipes": "|" in content,
        "dice_rows": len(_DICE_ROW_PAT.findall(content)),
        "starts_all_caps": bool(alpha_chars) and upper_ratio >= 0.72,
        "is_table_title_text": bool(_TABLE_TITLE_PAT.search(content[:120])),
        "near_art": near_art,
        "touches_margin": touches_margin,
        "text_preview": content[:140],
    }


# ======================================================================
# 2. Automatic Correction Diff Telemetry (`corrections.jsonl`)
# ======================================================================
def _bbox_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def diff_layouts_to_corrections(
    book_id: str,
    pnum: int,
    old_layout: dict[str, Any],
    new_layout: dict[str, Any],
    decoded: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Compares `old_layout` vs `new_layout` and emits clean structured edit telemetry events."""
    old_blks = {b["id"]: b for b in (old_layout.get("blocks") or [])}
    new_blks = {b["id"]: b for b in (new_layout.get("blocks") or [])}
    dec_by_short = {b["id"].split(":")[-1]: b for b in ((decoded or {}).get("blocks") or [])}

    ts = int(time.time())
    pid = f"p-{pnum}"
    events: list[dict[str, Any]] = []

    # 1. Retags on surviving block IDs
    for bid, nb in new_blks.items():
        ob = old_blks.get(bid)
        if ob and ob.get("role") != nb.get("role"):
            feats = extract_block_features(ob, dec_by_short.get(bid), old_layout)
            events.append(
                {
                    "ts": ts,
                    "book_id": book_id,
                    "page_id": pid,
                    "pdf_page": pnum,
                    "op": "retag",
                    "block_id": bid,
                    "old_role": ob.get("role"),
                    "new_role": nb.get("role"),
                    "features": feats,
                }
            )

    # 2. Deleted blocks (distinguish pure delete vs merged into a surviving/new box)
    removed_ids = [bid for bid in old_blks if bid not in new_blks]
    added_ids = [bid for bid in new_blks if bid not in old_blks]
    for bid in removed_ids:
        ob = old_blks[bid]
        # Check if this box was absorbed into a larger box (merge) rather than deleted
        absorbed = False
        ob_area = max(1, (ob["bbox"][2] - ob["bbox"][0]) * (ob["bbox"][3] - ob["bbox"][1]))
        for nbid, nb in new_blks.items():
            ix1, iy1 = max(ob["bbox"][0], nb["bbox"][0]), max(ob["bbox"][1], nb["bbox"][1])
            ix2, iy2 = min(ob["bbox"][2], nb["bbox"][2]), min(ob["bbox"][3], nb["bbox"][3])
            if ix2 > ix1 and iy2 > iy1:
                if ((ix2 - ix1) * (iy2 - iy1)) / float(ob_area) > 0.70 and _bbox_iou(ob["bbox"], nb["bbox"]) < 0.85:
                    absorbed = True
                    break
        feats = extract_block_features(ob, dec_by_short.get(bid), old_layout)
        events.append(
            {
                "ts": ts,
                "book_id": book_id,
                "page_id": pid,
                "pdf_page": pnum,
                "op": "merge_absorbed" if absorbed else "delete",
                "block_id": bid,
                "old_role": ob.get("role"),
                "new_role": None,
                "features": feats,
            }
        )

    # 3. Added boxes (track user additions)
    for bid in added_ids:
        nb = new_blks[bid]
        feats = extract_block_features(nb, None, new_layout)
        events.append(
            {
                "ts": ts,
                "book_id": book_id,
                "page_id": pid,
                "pdf_page": pnum,
                "op": "add_box",
                "block_id": bid,
                "old_role": None,
                "new_role": nb.get("role"),
                "features": feats,
            }
        )

    # 4. Reading order change (among surviving body blocks)
    old_ord = [
        b["id"]
        for b in sorted(
            [x for x in old_blks.values() if x.get("reading_order") is not None and x["id"] in new_blks],
            key=lambda x: x["reading_order"],
        )
    ]
    new_ord = [
        b["id"]
        for b in sorted(
            [x for x in new_blks.values() if x.get("reading_order") is not None and x["id"] in old_blks],
            key=lambda x: x["reading_order"],
        )
    ]
    if len(old_ord) >= 2 and old_ord != new_ord:
        events.append(
            {
                "ts": ts,
                "book_id": book_id,
                "page_id": pid,
                "pdf_page": pnum,
                "op": "reorder",
                "old_order": old_ord,
                "new_order": new_ord,
            }
        )

    return events


def record_layout_corrections(
    book_root: Path,
    book_id: str,
    pnum: int,
    old_layout: dict[str, Any],
    new_layout: dict[str, Any],
    decoded: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    events = diff_layouts_to_corrections(book_id, pnum, old_layout, new_layout, decoded)
    if not events:
        return []
    log_path = Path(book_root) / "corrections.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return events


def load_corrections(book_root: Path) -> list[dict[str, Any]]:
    log_path = Path(book_root) / "corrections.jsonl"
    if not log_path.exists():
        return []
    out: list[dict[str, Any]] = []
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


# ======================================================================
# 3. Safe Whitelisted IFTTT Rule Evaluation (Zero `eval`)
# ======================================================================
def matches_ifttt_conditions(conds: dict[str, Any], feats: dict[str, Any]) -> bool:
    """Strictly evaluates whitelisted declarative predicates against block features."""
    if not isinstance(conds, dict) or not conds:
        return False
    for key, expected in conds.items():
        if key == "role":
            if feats.get("role") != expected:
                return False
        elif key == "role_in":
            if feats.get("role") not in (expected or []):
                return False
        elif key.endswith("_lt"):
            base = key[:-3]
            if base not in feats or float(feats[base]) >= float(expected):
                return False
        elif key.endswith("_lte"):
            base = key[:-4]
            if base not in feats or float(feats[base]) > float(expected):
                return False
        elif key.endswith("_gt"):
            base = key[:-3]
            if base not in feats or float(feats[base]) <= float(expected):
                return False
        elif key.endswith("_gte"):
            base = key[:-4]
            if base not in feats or float(feats[base]) < float(expected):
                return False
        elif key in ("has_pipes", "starts_all_caps", "is_table_title_text", "near_art", "touches_margin"):
            if bool(feats.get(key)) != bool(expected):
                return False
        elif key == "regex_match":
            try:
                if not re.search(str(expected), feats.get("text_preview") or "", re.I):
                    return False
            except re.error:
                return False
        else:
            # Reject unknown predicate keys conservatively
            return False
    return True


def evaluate_ifttt_rules(
    layout: dict[str, Any],
    decoded: Optional[dict[str, Any]],
    rules: list[dict[str, Any]],
    book_id: str,
    *,
    modes: tuple[str, ...] = ("propose", "auto_apply"),
) -> list[dict[str, Any]]:
    """Evaluates active IFTTT rules on a single page and returns concrete patch proposals."""
    dec_by_short = {b["id"].split(":")[-1]: b for b in ((decoded or {}).get("blocks") or [])}
    blocks = layout.get("blocks") or []
    matches: list[dict[str, Any]] = []
    seen_target: set[tuple[str, str]] = set()

    for rule in rules:
        if not isinstance(rule, dict):
            continue
        mode = rule.get("mode") or "propose"
        if mode not in modes:
            continue
        scope = rule.get("scope") or "global"
        if scope not in ("global", book_id):
            continue
        conds = rule.get("if") or {}
        action = rule.get("then") or {}
        op = action.get("op")
        if op not in VALID_OPS:
            continue

        for lb in blocks:
            bid = lb["id"]
            if (bid, op) in seen_target:
                continue
            feats = extract_block_features(lb, dec_by_short.get(bid), layout)
            if not matches_ifttt_conditions(conds, feats):
                continue
            # Avoid no-op retag
            if op == "retag" and action.get("new_role") == lb.get("role"):
                continue

            seen_target.add((bid, op))
            rname = rule.get("name") or rule.get("id") or "IFTTT Rule"
            if op == "retag":
                new_role = action.get("new_role")
                if new_role not in VALID_ROLES:
                    continue
                matches.append(
                    {
                        "op": "retag",
                        "block_id": bid,
                        "old_role": lb.get("role"),
                        "new_role": new_role,
                        "rule_id": rule.get("id"),
                        "rule_name": rname,
                        "rule_mode": mode,
                        "reason": f"Matched IFTTT rule '{rname}'",
                        "summary": f"[IFTTT: {rname}] Retag {bid}: {lb.get('role')} -> {new_role}",
                        "highlight_ids": [bid],
                    }
                )
            elif op == "delete":
                matches.append(
                    {
                        "op": "delete",
                        "block_id": bid,
                        "rule_id": rule.get("id"),
                        "rule_name": rname,
                        "rule_mode": mode,
                        "reason": f"Matched IFTTT rule '{rname}'",
                        "summary": f"[IFTTT: {rname}] Delete {bid}",
                        "highlight_ids": [bid],
                    }
                )
            elif op == "reocr":
                matches.append(
                    {
                        "op": "reocr",
                        "block_id": bid,
                        "rule_id": rule.get("id"),
                        "rule_name": rname,
                        "rule_mode": mode,
                        "reason": f"Matched IFTTT rule '{rname}'",
                        "summary": f"[IFTTT: {rname}] Re-OCR {bid}",
                        "highlight_ids": [bid],
                    }
                )
            elif op == "flag":
                matches.append(
                    {
                        "op": "flag",
                        "block_id": bid,
                        "rule_id": rule.get("id"),
                        "rule_name": rname,
                        "rule_mode": mode,
                        "reason": f"Matched IFTTT rule '{rname}'",
                        "summary": f"[IFTTT: {rname}] Flag {bid} for review",
                        "highlight_ids": [bid],
                    }
                )
    return matches


# ======================================================================
# 4. Deterministic Pattern Miner (Learns Rules From Recurring Human Edits)
# ======================================================================
def mine_candidate_rules(
    book_root: Path,
    book_id: str,
    *,
    min_support: int = 2,
    existing_rules: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """
    Clusters recurring manual `retag` and `delete` edits in `corrections.jsonl`
    and synthesizes tight, readable IFTTT rule candidates.
    """
    events = load_corrections(book_root)
    if not events:
        return []

    buckets: dict[tuple[str, str, Optional[str]], list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        op = ev.get("op")
        if op == "retag" and ev.get("old_role") and ev.get("new_role"):
            buckets[("retag", ev["old_role"], ev["new_role"])].append(ev)
        elif op == "delete" and ev.get("old_role"):
            buckets[("delete", ev["old_role"], None)].append(ev)

    existing_sigs = {
        (r.get("then", {}).get("op"), r.get("if", {}).get("role"), r.get("then", {}).get("new_role"))
        for r in (existing_rules or [])
        if r.get("mode") != "disabled"
    }

    candidates: list[dict[str, Any]] = []
    for (op, old_role, new_role), grp in buckets.items():
        if len(grp) < min_support:
            continue
        if (op, old_role, new_role) in existing_sigs:
            continue

        feats_list = [e["features"] for e in grp if isinstance(e.get("features"), dict)]
        if len(feats_list) < min_support:
            continue

        conds: dict[str, Any] = {"role": old_role}

        # Add boolean features that hold 100% consistently across every manual fix in this cluster
        for bkey in ("has_pipes", "starts_all_caps", "is_table_title_text", "near_art", "touches_margin"):
            vals = {bool(f.get(bkey)) for f in feats_list}
            if len(vals) == 1:
                v = next(iter(vals))
                # Only include informative positive booleans (or `has_pipes: False` when retagging tables!)
                if v is True or (bkey == "has_pipes" and old_role == "table" and v is False):
                    conds[bkey] = v

        # Add informative numeric bounds when tightly clustered
        dice_vals = [int(f.get("dice_rows") or 0) for f in feats_list]
        if min(dice_vals) >= 2:
            conds["dice_rows_gte"] = min(dice_vals)

        w_vals = [float(f.get("w_norm") or 0) for f in feats_list]
        if max(w_vals) <= 0.12:
            conds["w_norm_lte"] = round(min(0.15, max(w_vals) + 0.02), 3)

        h_vals = [float(f.get("h_norm") or 0) for f in feats_list]
        if max(h_vals) <= 0.045:
            conds["h_norm_lte"] = round(min(0.06, max(h_vals) + 0.01), 3)
        elif min(h_vals) >= 0.055 and old_role == "running_header":
            conds["h_norm_gte"] = round(max(0.04, min(h_vals) - 0.008), 3)

        y1_vals = [float(f.get("y1_norm") or 0) for f in feats_list]
        if min(y1_vals) >= 0.10 and old_role == "running_header":
            conds["y1_norm_gte"] = round(max(0.08, min(y1_vals) - 0.02), 3)

        char_vals = [int(f.get("chars") or 0) for f in feats_list]
        if max(char_vals) <= 15 and op == "delete":
            conds["chars_lte"] = max(20, max(char_vals) + 5)

        pages_seen = sorted({e.get("page_id") for e in grp if e.get("page_id")})
        name = (
            f"Retag {old_role} -> {new_role}" if op == "retag" else f"Delete noisy {old_role}"
        )
        then_obj = {"op": op, **({"new_role": new_role} if new_role else {})}
        candidates.append(
            {
                "id": f"mined_{op}_{old_role}_{new_role or 'del'}",
                "name": name,
                "scope": book_id,
                "mode": "propose",
                "support_count": len(grp),
                "example_pages": pages_seen[:6],
                "if": conds,
                "then": then_obj,
            }
        )

    candidates.sort(key=lambda c: c["support_count"], reverse=True)
    return candidates


# ======================================================================
# 5. Verified-Page Backtest Guard (<100ms Precision Check!)
# ======================================================================
def backtest_rule(
    rule: dict[str, Any],
    book_root: Path,
    book_id: str,
    review_state: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Dry-runs a candidate or active IFTTT rule across ALL decoded pages in `book_root`.
    Measures `verified_conflicts` (false positives on pages the human already marked `verified`)
    and `unreviewed_matches` (pages it would improve).
    """
    book_root = Path(book_root)
    lay_dir = book_root / "layouts"
    dec_dir = book_root / "pages_decoded"
    review_state = review_state or {}

    test_rule = {**rule, "mode": "propose"}
    verified_conflicts: list[dict[str, Any]] = []
    unreviewed_matches: list[dict[str, Any]] = []
    pages_scanned = 0

    if not lay_dir.exists():
        return {
            "pages_scanned": 0,
            "verified_conflicts_count": 0,
            "verified_conflicts": [],
            "unreviewed_matches_count": 0,
            "unreviewed_matches": [],
            "safe_to_auto_apply": True,
        }

    for lpath in sorted(lay_dir.glob("layout_p-*.json"), key=lambda p: int(re.search(r"p-(\d+)", p.name).group(1))):
        pid = lpath.stem.replace("layout_", "")
        dpath = dec_dir / f"decoded_{pid}.json"
        if not dpath.exists():
            continue
        pages_scanned += 1
        try:
            layout = json.loads(lpath.read_text(encoding="utf-8"))
            decoded = json.loads(dpath.read_text(encoding="utf-8"))
        except Exception:
            continue

        hits = evaluate_ifttt_rules(layout, decoded, [test_rule], book_id, modes=("propose",))
        if not hits:
            continue

        st = (review_state.get(pid) or {}).get("status", "unreviewed")
        entry = {"page_id": pid, "hits": len(hits), "sample": hits[0]["summary"]}
        human_layout = bool((layout.get("page_metadata") or {}).get("human_edited_layout"))
        if st == "verified" or decoded.get("human_edited") or human_layout:
            verified_conflicts.append(entry)
        else:
            unreviewed_matches.append(entry)

    return {
        "pages_scanned": pages_scanned,
        "verified_conflicts_count": len(verified_conflicts),
        "verified_conflicts": verified_conflicts[:12],
        "unreviewed_matches_count": len(unreviewed_matches),
        "unreviewed_matches": unreviewed_matches[:20],
        "safe_to_auto_apply": len(verified_conflicts) == 0,
    }


# ======================================================================
# 6. Persistent Rule Store (`knowledge/ifttt_rules.json`)
# ======================================================================
def load_ifttt_rules(rules_path: Path) -> list[dict[str, Any]]:
    rules_path = Path(rules_path)
    if not rules_path.exists():
        return []
    try:
        data = json.loads(rules_path.read_text(encoding="utf-8"))
        return list(data.get("rules") or []) if isinstance(data, dict) else []
    except Exception:
        return []


def save_ifttt_rules(rules_path: Path, rules: list[dict[str, Any]]) -> Path:
    rules_path = Path(rules_path)
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = rules_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"schema_version": "1.0", "rules": rules}, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(rules_path)
    return rules_path


def upsert_ifttt_rule(rules_path: Path, rule: dict[str, Any]) -> dict[str, Any]:
    rules = load_ifttt_rules(rules_path)
    rid = (rule.get("id") or "").strip() or f"ifttt_{uuid.uuid4().hex[:8]}"
    mode = rule.get("mode") if rule.get("mode") in VALID_MODES else "propose"
    op = (rule.get("then") or {}).get("op")
    if op not in VALID_OPS:
        raise ValueError(f"Unsupported IFTTT action op: {op}")
    clean_rule = {
        "id": rid,
        "name": (rule.get("name") or rid).strip(),
        "scope": (rule.get("scope") or "global").strip(),
        "mode": mode,
        "if": dict(rule.get("if") or {}),
        "then": dict(rule.get("then") or {}),
        "updated_at": int(time.time()),
    }
    replaced = False
    for i, r in enumerate(rules):
        if r.get("id") == rid:
            rules[i] = clean_rule
            replaced = True
            break
    if not replaced:
        rules.append(clean_rule)
    save_ifttt_rules(rules_path, rules)
    return clean_rule


def delete_ifttt_rule(rules_path: Path, rule_id: str) -> bool:
    rules = load_ifttt_rules(rules_path)
    new_rules = [r for r in rules if r.get("id") != rule_id]
    if len(new_rules) == len(rules):
        return False
    save_ifttt_rules(rules_path, new_rules)
    return True
