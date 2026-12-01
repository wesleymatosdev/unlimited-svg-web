// Pure text helpers for the live preview — no DOM, no ONNX Runtime — so `node --test` can cover them
// (test/svgtools.test.mjs). app.mjs owns the DOM side (parseError, renderSvg).

// The complete <svg>…</svg> block of a finished output, or null.
export function extractSvg(text) {
  const m = /<svg\b[\s\S]*?<\/svg>/.exec(text);
  return m ? m[0] : null;
}

// Elements still open at the end of the text, outermost first (the model writes <defs><linearGradient>… before any
// shape, so for a long time the stack is ['svg', 'defs', 'linearGradient']).
export function openElements(t) {
  const stack = [];
  for (const m of t.matchAll(/<(\/?)([a-zA-Z][\w:-]*)\b[^>]*?(\/?)>/g)) {
    if (m[1]) { const k = stack.lastIndexOf(m[2]); if (k >= 0) stack.length = k; } // closing tag: pop to its match
    else if (!m[3]) stack.push(m[2]);                                               // opening tag unless self-closing
  }
  return stack;
}

// The text from <svg on, minus a trailing incomplete tag; null before <svg appears.
export function prefixOf(text) {
  const i = text.indexOf('<svg');
  return i < 0 ? null : text.slice(i).replace(/<[^>]*$/, '');
}

// A prefix of the output turned into a parseable document: close whatever is still open, innermost first.
export function repairPartial(text) {
  let t = prefixOf(text);
  if (t === null) return null;
  if (/<\/svg>\s*$/.test(t)) return t;
  // Close any element, not only <g>: a single unclosed non-<g> element used to make every prefix inside <defs>
  // unparseable (blank preview).
  const stack = openElements(t);
  for (let k = stack.length - 1; k >= 0; k--) t += `</${stack[k]}>`;
  return t;
}

// A bare & or < in text (or an attribute) is invalid XML and makes the parser reject the whole document (blank
// pane for the rest of the run, and an unopenable file). Escape only those; entities and tags are left alone.
export function sanitizeXml(t) {
  return t.replace(/&(?!(?:[a-zA-Z][\w.-]*|#\d+|#x[0-9a-fA-F]+);)/g, '&amp;') // & not starting an entity
          .replace(/<(?![a-zA-Z\/?!])/g, '&lt;');                               // < not starting a tag
}
