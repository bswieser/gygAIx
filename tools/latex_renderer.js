/**
 * Shared LaTeX Math Renderer for gygAIx (Chat, Studio, Pageless Reader).
 *
 * Renders `$$...$$`, `\[...\]`, `\(...\)`, and safe inline `$...$` expressions:
 *   1. Uses KaTeX (`window.katex.renderToString`) when loaded from CDN for full math typography.
 *   2. Automatically falls back to a crisp zero-dependency pure-HTML math renderer when offline
 *      (fractions, exponents/subscripts, \times, \pm, \text{...}, degrees, inches/feet primes, etc.).
 *   3. Currency-safe: never mistakes `$20, $50` for inline LaTeX!
 *   4. Placeholder-safe: extracts math BEFORE Markdown bold/italic passes so `x_1` or `a * b`
 *      inside equations never gets mangled into `<em>` tags.
 */
(function (global) {
  "use strict";

  function _escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function _fallbackLatexToHtml(expr, displayMode) {
    let s = String(expr || "").trim();
    // Common vulgar fractions first for crisp typography
    const vulgar = {
      "1/2": "&frac12;",
      "1/4": "&frac14;",
      "3/4": "&frac34;",
      "1/3": "&#8531;",
      "2/3": "&#8532;",
      "1/8": "&#8539;",
      "3/8": "&#8540;",
      "5/8": "&#8541;",
      "7/8": "&#8542;",
    };
    // Escaped HTML characters inside expression
    s = _escHtml(s);

    // \text{...}, \mathrm{...}, \textbf{...}, \textit{...}, \operatorname{...}
    s = s.replace(/\\(?:text|mathrm|operatorname)\{([^{}]*)\}/g, '<span class="math-text">$1</span>');
    s = s.replace(/\\textbf\{([^{}]*)\}/g, "<strong>$1</strong>");
    s = s.replace(/\\textit\{([^{}]*)\}/g, "<em>$1</em>");

    // \frac{num}{den} (supports 1 level of nested braces via simple repeat)
    for (let i = 0; i < 3; i++) {
      s = s.replace(/\\d?frac\{([^{}]+)\}\{([^{}]+)\}/g, (_, num, den) => {
        const key = `${num.trim()}/${den.trim()}`;
        if (!displayMode && vulgar[key]) return vulgar[key];
        return `<span class="math-frac"><sup>${num.trim()}</sup>&frasl;<sub>${den.trim()}</sub></span>`;
      });
    }

    // \sqrt{x}
    s = s.replace(/\\sqrt\{([^{}]+)\}/g, "&radic;<span style='text-decoration:overline;'>$1</span>");

    // Symbols & operators
    const symMap = [
      [/\\times\b/g, "&times;"],
      [/\\div\b/g, "&divide;"],
      [/\\pm\b/g, "&plusmn;"],
      [/\\mp\b/g, "&#8723;"],
      [/\\cdot\b/g, "&middot;"],
      [/\\leq?\b/g, "&le;"],
      [/\\geq?\b/g, "&ge;"],
      [/\\neq?\b/g, "&ne;"],
      [/\\approx\b/g, "&asymp;"],
      [/\\infty\b/g, "&infin;"],
      [/\\rightarrow\b|\\to\b/g, "&rarr;"],
      [/\\leftarrow\b/g, "&larr;"],
      [/\\leftrightarrow\b/g, "&harr;"],
      [/\\degree\b|\\circ\b/g, "&deg;"],
      [/\\ldots\b|\\dots\b/g, "&hellip;"],
      [/\\%/g, "%"],
      [/\\,/g, "&#8239;"],
      [/\\;/g, " "],
      [/\\:/g, " "],
      [/\\quad\b/g, "&emsp;"],
      [/\\left\s*/g, ""],
      [/\\right\s*/g, ""],
    ];
    for (const [re, rep] of symMap) s = s.replace(re, rep);

    // Superscripts & subscripts (`^{...}`, `^x`, `_{...}`, `_x`)
    s = s.replace(/\^\{([^{}]+)\}/g, "<sup>$1</sup>");
    s = s.replace(/\^([A-Za-z0-9+\-*])/g, "<sup>$1</sup>");
    s = s.replace(/_\{([^{}]+)\}/g, "<sub>$1</sub>");
    s = s.replace(/_([A-Za-z0-9])/g, "<sub>$1</sub>");

    // Tabletop inch/foot primes (`''` -> `″`, `'` -> `′`)
    s = s.replace(/''/g, "&Prime;").replace(/'/g, "&prime;");

    // Clean any stray unmatched braces left by simple commands
    s = s.replace(/\\([#$&_{}])/g, "$1");

    const cls = displayMode ? "gyg-math gyg-math-display" : "gyg-math gyg-math-inline";
    const style = displayMode
      ? "display:block;text-align:center;margin:8px 0;font-family:Cambria,'Times New Roman',Georgia,serif;font-size:1.08em;"
      : "font-family:Cambria,'Times New Roman',Georgia,serif;";
    return `<span class="${cls}" style="${style}">${s}</span>`;
  }

  function renderLatexExpr(expr, displayMode) {
    const clean = String(expr || "").trim();
    if (!clean) return "";
    if (global.katex && typeof global.katex.renderToString === "function") {
      try {
        return global.katex.renderToString(clean, {
          displayMode: Boolean(displayMode),
          throwOnError: false,
          strict: "ignore",
          trust: false,
        });
      } catch (_) {
        // Fall through to pure-HTML renderer
      }
    }
    return _fallbackLatexToHtml(clean, Boolean(displayMode));
  }

  // Heuristic guard so currency like "$20, $50" NEVER triggers inline `$...$` math!
  function _looksLikeInlineMath(inner) {
    const t = String(inner || "");
    if (!t || /^\s|\s$/.test(t)) return false;
    if (t.length > 160) return false;
    // Reject obvious currency span like "20, " or "50 to "
    if (/^\d[\d,.]*\s*(?:,|to|or|and|-)\s*$/i.test(t)) return false;
    // Accept if it has LaTeX commands, super/subscripts, operators, fractions, or prime quotes
    return /[\\^_=+\-*/'<>]|\\frac|\\text|\d+d\d+/i.test(t);
  }

  /**
   * Extracts LaTeX math spans from `rawText` (BEFORE escaping/Markdown), runs `mdTransformFn`
   * on the safe placeholder string, and restores beautifully rendered KaTeX / HTML math!
   */
  function renderMarkdownInlineWithMath(rawText, mdTransformFn) {
    const placeholders = [];
    let work = String(rawText || "");

    const stash = (expr, displayMode) => {
      const idx = placeholders.length;
      placeholders.push(renderLatexExpr(expr, displayMode));
      return `@@GYGMATH${idx}@@`;
    };

    // 1. Display math: `$$ ... $$` and `\[ ... \]`
    work = work.replace(/\$\$([\s\S]+?)\$\$/g, (_, inner) => stash(inner, true));
    work = work.replace(/\\\[([\s\S]+?)\\\]/g, (_, inner) => stash(inner, true));

    // 2. Inline `\(...\)` (very common in olmocr2 output!)
    work = work.replace(/\\\(([^)\n]+?)\\\)/g, (_, inner) => stash(inner, false));

    // 3. Inline `$ ... $` (skip escaped `\$` and currency spans)
    work = work.replace(/(^|[^\\$])\$([^$\n]+?)\$/g, (full, pre, inner) => {
      if (!_looksLikeInlineMath(inner)) return full;
      return pre + stash(inner, false);
    });

    let html = typeof mdTransformFn === "function" ? mdTransformFn(work) : _escHtml(work);

    // Restore rendered math HTML cleanly
    html = html.replace(/@@GYGMATH(\d+)@@/g, (_, i) => placeholders[Number(i)] || "");
    return html;
  }

  global.gygRenderLatexExpr = renderLatexExpr;
  global.gygRenderInlineWithMath = renderMarkdownInlineWithMath;
})(window);
