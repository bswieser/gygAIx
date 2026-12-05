/**
 * Live Browser DOT / Graphviz SVG Renderer for gygAIx (Studio, Reader, Chat).
 *
 * 1. Detects numeric `[y=...]` curve-plot DOT graphs (e.g. probability distributions) and
 *    renders a crisp dark-theme SVG XY chart directly.
 * 2. Uses `@viz-js/viz` (real Graphviz compiled to WebAssembly) when loaded from CDN for full
 *    Graphviz SVG layouts of flowcharts, DAGs, and clustered diagrams.
 * 3. Automatically falls back to a zero-dependency pure-JS SVG DAG renderer when offline!
 */
(function (global) {
  "use strict";

  let _vizPromise = null;
  let _uidSeq = 1;

  function _esc(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function _getViz() {
    if (_vizPromise) return _vizPromise;
    if (global.Viz && typeof global.Viz.instance === "function") {
      _vizPromise = global.Viz.instance();
      return _vizPromise;
    }
    return null;
  }

  // Parse basic DOT structure (nodes, labels, numeric y-points, edges, rankdir, axis labels)
  function _parseDotLight(dotSrc) {
    const clean = String(dotSrc || "").replace(/\/\/[^\n]*/g, "").replace(/\/\*[\s\S]*?\*\//g, "");
    const rankdirM = clean.match(/\brankdir\s*=\s*"?(LR|RL|TB|BT)"?/i);
    const rankdir = rankdirM ? rankdirM[1].toUpperCase() : "TB";

    const curvePoints = [];
    const ptRe = /\b(-?\d+(?:\.\d+)?)\s*\[\s*[^\]]*?\by\s*=\s*(-?\d+(?:\.\d+)?)[^\]]*\]/g;
    let m;
    while ((m = ptRe.exec(clean)) !== null) {
      curvePoints.push({ x: parseFloat(m[1]), y: parseFloat(m[2]) });
    }

    let xAxisLbl = "Value";
    let yAxisLbl = "Probability / Y";
    const xLblM = clean.match(/label\s*=\s*"([^"]*X-axis[^"]*)"/i);
    const yLblM = clean.match(/label\s*=\s*"([^"]*Y-axis[^"]*)"/i);
    if (xLblM) xAxisLbl = xLblM[1];
    if (yLblM) yAxisLbl = yLblM[1];

    const nodes = new Map();
    const edges = [];
    const skipIds = new Set(["graph", "node", "edge", "digraph", "subgraph", "strict"]);

    // Edges: A -> B [label="..."] or A -- B
    const edgeChainRe = /([A-Za-z0-9_"]+)(?:\s*(?:->|--)\s*([A-Za-z0-9_"]+))+(?:\s*\[([^\]]*)\])?/g;
    while ((m = edgeChainRe.exec(clean)) !== null) {
      const full = m[0];
      const attrPart = m[3] || "";
      const lblM = attrPart.match(/label\s*=\s*"([^"]*)"/i);
      const edgeLbl = lblM ? lblM[1] : "";
      const chainStr = full.replace(/\[[\s\S]*\]$/, "");
      const parts = chainStr.split(/->|--/).map(p => p.trim().replace(/^"|"$/g, "")).filter(Boolean);
      for (let i = 0; i < parts.length; i++) {
        if (!skipIds.has(parts[i].toLowerCase()) && !nodes.has(parts[i])) {
          nodes.set(parts[i], { id: parts[i], label: parts[i] });
        }
        if (i + 1 < parts.length) {
          edges.push({ from: parts[i], to: parts[i + 1], label: i === parts.length - 2 ? edgeLbl : "" });
        }
      }
    }

    // Node declarations: id [label="..."]
    const nodeDeclRe = /(?:^|[;\n{])\s*("[^"]+"|[A-Za-z0-9_]+)\s*\[([^\]]+)\]/g;
    while ((m = nodeDeclRe.exec(clean)) !== null) {
      const id = m[1].replace(/^"|"$/g, "");
      if (skipIds.has(id.toLowerCase())) continue;
      const attrs = m[2];
      const lblM = attrs.match(/label\s*=\s*"([^"]*)"/i) || attrs.match(/label\s*=\s*([^,\]]+)/i);
      const label = lblM ? lblM[1].trim().replace(/\\n/g, "\n") : id;
      nodes.set(id, { id, label });
    }

    return { rankdir, curvePoints, xAxisLbl, yAxisLbl, nodes: Array.from(nodes.values()), edges };
  }

  function _renderCurveSvg(parsed) {
    const pts = parsed.curvePoints.slice().sort((a, b) => a.x - b.x);
    const W = 580, H = 260;
    const padL = 56, padR = 24, padT = 24, padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const minX = pts[0].x, maxX = pts[pts.length - 1].x || (minX + 1);
    const maxY = Math.max(...pts.map(p => p.y), 1) * 1.12;
    const minY = Math.min(0, ...pts.map(p => p.y));

    const sx = (x) => padL + ((x - minX) / Math.max(1e-6, maxX - minX)) * plotW;
    const sy = (y) => padT + plotH - ((y - minY) / Math.max(1e-6, maxY - minY)) * plotH;

    const polyPts = pts.map(p => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    const areaPts = `${sx(minX).toFixed(1)},${sy(minY).toFixed(1)} ${polyPts} ${sx(maxX).toFixed(1)},${sy(minY).toFixed(1)}`;
    const peak = pts.reduce((a, b) => (b.y > a.y ? b : a), pts[0]);

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const yv = minY + (maxY - minY) * (i / 4);
      const yy = sy(yv).toFixed(1);
      grid += `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="#1f2937" stroke-dasharray="3,3" />`;
      grid += `<text x="${padL - 8}" y="${Number(yy) + 3}" text-anchor="end" fill="#94a3b8" font-size="10">${yv.toFixed(1)}</text>`;
    }
    const stepX = Math.max(1, Math.ceil(pts.length / 10));
    let xTicks = "";
    pts.forEach((p, idx) => {
      if (idx % stepX === 0 || idx === pts.length - 1) {
        const xx = sx(p.x).toFixed(1);
        xTicks += `<text x="${xx}" y="${H - padB + 15}" text-anchor="middle" fill="#94a3b8" font-size="10">${p.x}</text>`;
      }
    });
    const dots = pts.map(p => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3" fill="#38bdf8" stroke="#0b1120" stroke-width="1"><title>X=${p.x}, Y=${p.y}</title></circle>`).join("");

    return `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block;margin:0 auto;background:#0b1120;border-radius:6px;" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="gygCurveFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.38" />
            <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.03" />
          </linearGradient>
        </defs>
        ${grid}
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#475569" stroke-width="1.5" />
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#475569" stroke-width="1.5" />
        <polygon points="${areaPts}" fill="url(#gygCurveFill)" />
        <polyline points="${polyPts}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-linejoin="round" />
        ${dots}
        <circle cx="${sx(peak.x).toFixed(1)}" cy="${sy(peak.y).toFixed(1)}" r="4.5" fill="#fbbf24" />
        <text x="${sx(peak.x).toFixed(1)}" y="${Math.max(14, sy(peak.y) - 9).toFixed(1)}" text-anchor="middle" fill="#fde68a" font-size="10.5" font-weight="700">Peak (${peak.x}, ${peak.y})</text>
        ${xTicks}
        <text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">${_esc(parsed.xAxisLbl)}</text>
        <text x="14" y="${padT + plotH / 2}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600" transform="rotate(-90 14 ${padT + plotH / 2})">${_esc(parsed.yAxisLbl)}</text>
      </svg>
    `;
  }

  function _renderFallbackDagSvg(parsed) {
    const nodes = parsed.nodes;
    const edges = parsed.edges;
    if (!nodes.length) return "";

    // Simple topological level assignment
    const inDeg = new Map(nodes.map(n => [n.id, 0]));
    const adj = new Map(nodes.map(n => [n.id, []]));
    for (const e of edges) {
      if (adj.has(e.from) && inDeg.has(e.to)) {
        adj.get(e.from).push(e.to);
        inDeg.set(e.to, inDeg.get(e.to) + 1);
      }
    }
    const level = new Map();
    const q = nodes.filter(n => inDeg.get(n.id) === 0).map(n => n.id);
    if (!q.length) q.push(nodes[0].id);
    for (const id of q) level.set(id, 0);
    let head = 0;
    while (head < q.length) {
      const u = q[head++];
      const lu = level.get(u) || 0;
      for (const v of adj.get(u) || []) {
        if (!level.has(v) || level.get(v) < lu + 1) {
          level.set(v, Math.min(lu + 1, 12));
          q.push(v);
        }
      }
    }
    for (const n of nodes) if (!level.has(n.id)) level.set(n.id, 0);

    const byLv = new Map();
    for (const n of nodes) {
      const l = level.get(n.id);
      if (!byLv.has(l)) byLv.set(l, []);
      byLv.get(l).push(n);
    }
    const isLR = parsed.rankdir === "LR" || parsed.rankdir === "RL";
    const boxW = 136, boxH = 38, gapX = 52, gapY = 32;
    const pos = new Map();
    let maxW = 320, maxH = 140;

    Array.from(byLv.keys()).sort((a, b) => a - b).forEach((lv, li) => {
      const row = byLv.get(lv);
      row.forEach((n, ri) => {
        const cx = isLR ? (24 + li * (boxW + gapX) + boxW / 2) : (24 + ri * (boxW + gapX) + boxW / 2);
        const cy = isLR ? (24 + ri * (boxH + gapY) + boxH / 2) : (24 + li * (boxH + gapY) + boxH / 2);
        pos.set(n.id, { cx, cy });
        maxW = Math.max(maxW, cx + boxW / 2 + 24);
        maxH = Math.max(maxH, cy + boxH / 2 + 24);
      });
    });

    const edgeSvg = edges.map(e => {
      const a = pos.get(e.from), b = pos.get(e.to);
      if (!a || !b) return "";
      const mx = (a.cx + b.cx) / 2, my = (a.cy + b.cy) / 2;
      const lbl = e.label ? `<text x="${mx}" y="${my - 4}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${_esc(e.label.slice(0, 24))}</text>` : "";
      return `<line x1="${a.cx}" y1="${a.cy}" x2="${b.cx}" y2="${b.cy}" stroke="#64748b" stroke-width="1.6" marker-end="url(#gygArrow)" />${lbl}`;
    }).join("");

    const nodeSvg = nodes.map(n => {
      const p = pos.get(n.id);
      const shortLbl = String(n.label || n.id).replace(/\n/g, " ").slice(0, 22);
      return `
        <rect x="${p.cx - boxW / 2}" y="${p.cy - boxH / 2}" width="${boxW}" height="${boxH}" rx="7" fill="#1e293b" stroke="#38bdf8" stroke-width="1.4" />
        <text x="${p.cx}" y="${p.cy + 4}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">${_esc(shortLbl)}</text>
      `;
    }).join("");

    return `
      <svg viewBox="0 0 ${maxW} ${maxH}" style="width:100%;max-width:${Math.min(760, maxW)}px;height:auto;display:block;margin:0 auto;background:#0b1120;border-radius:6px;" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="gygArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
          </marker>
        </defs>
        ${edgeSvg}
        ${nodeSvg}
      </svg>
    `;
  }

  /**
   * Returns an HTML card string for a ```dot``` code block and schedules async Graphviz WASM
   * SVG upgrade (if `@viz-js/viz` is loaded) while showing instant curve/DAG SVG immediately!
   */
  function renderDotBlockHtml(dotSrc) {
    const id = `gyg-dot-${_uidSeq++}`;
    const parsed = _parseDotLight(dotSrc);
    const isCurve = parsed.curvePoints.length >= 4;
    const initialSvg = isCurve ? _renderCurveSvg(parsed) : _renderFallbackDagSvg(parsed);
    const badge = isCurve ? "DOT Curve Plot (SVG)" : "DOT Diagram (Graphviz SVG)";

    if (!isCurve) {
      setTimeout(() => {
        const host = document.getElementById(id);
        if (!host) return;
        const vp = _getViz();
        if (!vp) return;
        // Inject clean dark-mode defaults so Graphviz SVG matches Studio/Chat/Reader themes
        const themed = String(dotSrc || "").replace(
          /(\b(?:di)?graph\b[^{]*\{)/i,
          '$1\n  graph [bgcolor="transparent", fontname="Helvetica", fontcolor="#e2e8f0"];\n  node [style="filled,rounded", fillcolor="#1e293b", color="#38bdf8", fontname="Helvetica", fontcolor="#e2e8f0"];\n  edge [color="#94a3b8", fontname="Helvetica", fontcolor="#cbd5e1"];\n'
        );
        vp.then((viz) => {
          try {
            const svgEl = viz.renderSVGElement(themed);
            svgEl.style.maxWidth = "100%";
            svgEl.style.height = "auto";
            svgEl.style.display = "block";
            svgEl.style.margin = "0 auto";
            host.innerHTML = "";
            host.appendChild(svgEl);
          } catch (_) {
            // Keep clean fallback DAG SVG if DOT has minor syntax quirks
          }
        }).catch(() => {});
      }, 20);
    }

    return `
      <div class="gyg-dot-card" style="background:#0b1120;border:1px solid #263248;border-radius:8px;padding:10px;margin:8px 0;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:10.5px;color:#7dd3fc;font-weight:700;letter-spacing:0.3px;">
          <span>&#9670; ${badge}</span>
        </div>
        <div id="${id}" style="overflow-x:auto;">${initialSvg || '<div style="color:#94a3b8;font-size:11px;">Rendering DOT diagram...</div>'}</div>
        <details style="margin-top:6px;">
          <summary style="cursor:pointer;font-size:10.5px;color:#94a3b8;user-select:none;">View DOT Source</summary>
          <pre style="background:#070b14;border:1px solid #1f2937;border-radius:6px;padding:8px;overflow-x:auto;font-family:Consolas,monospace;font-size:11px;color:#a5f3fc;margin:6px 0 0;"><code>${_esc(dotSrc)}</code></pre>
        </details>
      </div>
    `;
  }

  global.gygRenderDotBlockHtml = renderDotBlockHtml;
})(window);
