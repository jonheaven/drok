// canon.js — retrieval over Drok's inscribed canon, and citation marking of answers.
// ES module, no dependencies. Deterministic: same canon + same query => same passages.
//
//   const idx = buildCanonIndex([{ path, title, text }]);
//   const hits = idx.search('what are the rules', 3);   // [{ doc, title, line, text, score }]
//   const spans = idx.cite(answerText);                 // [{ start, end, doc, title, line }]

const WORD = /[\p{L}\p{N}']+/gu;
const STOP = new Set('a an and are as at be by for from has have in is it its of on or that the this to was were will with i you he she they we what who how why'.split(' '));

export function words(text) {
  return (text.toLowerCase().match(WORD) || []);
}

export function buildCanonIndex(docs) {
  const passages = [];
  for (const d of docs) {
    const lines = d.text.split('\n');
    lines.forEach((line, i) => {
      if (line.trim()) passages.push({ doc: d.path, title: d.title, line: i + 1, text: line.trim() });
    });
  }
  const df = new Map();
  const tfs = passages.map((p) => {
    const tf = new Map();
    for (const w of words(p.text)) if (!STOP.has(w)) tf.set(w, (tf.get(w) || 0) + 1);
    for (const w of tf.keys()) df.set(w, (df.get(w) || 0) + 1);
    return tf;
  });
  const N = passages.length || 1;
  const avgLen = passages.reduce((s, p) => s + words(p.text).length, 0) / N || 1;

  function search(query, k = 3) {
    const q = [...new Set(words(query).filter((w) => !STOP.has(w)))];
    const scored = passages.map((p, i) => {
      const tf = tfs[i];
      const len = words(p.text).length;
      let s = 0;
      for (const w of q) {
        const f = tf.get(w) || 0;
        if (!f) continue;
        const idf = Math.log(1 + (N - df.get(w) + 0.5) / (df.get(w) + 0.5));
        s += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * len / avgLen));
      }
      return { ...p, score: s, i };
    }).filter((p) => p.score > 0);
    scored.sort((a, b) => b.score - a.score || a.i - b.i);
    return scored.slice(0, k).map(({ i, ...p }) => p);
  }

  // Mark runs of at least `minWords` consecutive words in `answer` that appear verbatim
  // (case-insensitive, same word order) in one canon passage.
  function cite(answer, minWords = 5) {
    const toks = [];
    for (const m of answer.matchAll(WORD)) toks.push({ w: m[0].toLowerCase(), start: m.index, end: m.index + m[0].length });
    const pw = passages.map((p) => words(p.text));
    const spans = [];
    let i = 0;
    while (i < toks.length) {
      let best = null;
      pw.forEach((ws, pi) => {
        for (let j = 0; j < ws.length; j++) {
          let n = 0;
          while (i + n < toks.length && j + n < ws.length && toks[i + n].w === ws[j + n]) n++;
          if (n >= minWords && (!best || n > best.n)) best = { n, pi };
        }
      });
      if (best) {
        const p = passages[best.pi];
        spans.push({ start: toks[i].start, end: toks[i + best.n - 1].end, doc: p.doc, title: p.title, line: p.line });
        i += best.n;
      } else i++;
    }
    return spans;
  }

  return { passages, search, cite };
}

// Turn an answer and its citation spans into safe HTML: cited runs become <mark> with a title.
export function citedHtml(answer, spans) {
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  let out = '';
  let at = 0;
  for (const s of spans) {
    out += esc(answer.slice(at, s.start));
    out += `<mark title="${esc(`${s.title} (${s.doc}, line ${s.line})`)}">${esc(answer.slice(s.start, s.end))}</mark>`;
    at = s.end;
  }
  return out + esc(answer.slice(at));
}
