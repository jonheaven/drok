// drok.js — Drok runtime (tokenizer, .drokw reader, deterministic forward pass, sampler).
// ES module, no dependencies. Runs in browsers and in Node 18+.
// Bit-for-bit match with model/reference.py and runtime/c/drok.c (docs/SPEC.md section 7).
//
//   import { loadDrok } from './drok.js';
//   const drok = await loadDrok({ tokenizer: Uint8Array, weights: Uint8Array });
//   const r = await drok.generate({ prompt: 'Drok is', seed: 42, tempMilli: 800, topK: 40, maxNew: 64 });

export const DROK_RUNTIME_VERSION = '1.0.0';

// ------------------------------------------------------------------ deterministic math
const LN2_HI = 6.93147180369123816490e-01;
const LN2_LO = 1.90821492927058770002e-10;
const INV_LN2 = 1.44269504088896338700e+00;
const PIO2_HI = 1.57079632673412561417e+00;
const PIO2_LO = 6.07710050650619224932e-11;
const INV_PIO2 = 6.36619772367581382433e-01;
export const LN_ROPE_BASE_10000 = 9.21034037197618236e+00;

const POW2_POS = new Float64Array(1024);
const POW2_NEG = new Float64Array(1075);
{
  let v = 1.0;
  for (let k = 0; k < 1024; k++) { POW2_POS[k] = v; v = v * 2.0; }
  v = 1.0;
  for (let k = 0; k < 1075; k++) { POW2_NEG[k] = v; v = v * 0.5; }
}
const pow2 = (k) => (k >= 0 ? POW2_POS[k] : POW2_NEG[-k]);
const rint = (x) => (x >= 0 ? Math.floor(x + 0.5) : -Math.floor(-x + 0.5));

export function detExp(x) {
  if (x > 709.0) x = 709.0;
  if (x < -745.0) return 0.0;
  const k = rint(x * INV_LN2);
  const r = (x - k * LN2_HI) - k * LN2_LO;
  let p = 1.0 / 6227020800.0;
  p = p * r + 1.0 / 479001600.0;
  p = p * r + 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  if (k < -1074) return 0.0;
  if (k < -1000) return (p * pow2(k + 200)) * pow2(-200);
  return p * pow2(k);
}

function sinPoly(r) {
  const r2 = r * r;
  let p = -1.0 / 1307674368000.0;
  p = p * r2 + 1.0 / 6227020800.0;
  p = p * r2 - 1.0 / 39916800.0;
  p = p * r2 + 1.0 / 362880.0;
  p = p * r2 - 1.0 / 5040.0;
  p = p * r2 + 1.0 / 120.0;
  p = p * r2 - 1.0 / 6.0;
  return r + r * (r2 * p);
}
function cosPoly(r) {
  const r2 = r * r;
  let p = 1.0 / 20922789888000.0;
  p = p * r2 - 1.0 / 87178291200.0;
  p = p * r2 + 1.0 / 479001600.0;
  p = p * r2 - 1.0 / 3628800.0;
  p = p * r2 + 1.0 / 40320.0;
  p = p * r2 - 1.0 / 720.0;
  p = p * r2 + 1.0 / 24.0;
  p = p * r2 - 0.5;
  return 1.0 + r2 * p;
}
export function detSinCos(x) {
  const k = rint(x * INV_PIO2);
  const r = (x - k * PIO2_HI) - k * PIO2_LO;
  const q = k & 3;
  const s = sinPoly(r), c = cosPoly(r);
  if (q === 0) return [s, c];
  if (q === 1) return [c, -s];
  if (q === 2) return [-s, -c];
  return [-c, s];
}

export class XorShift32 {
  constructor(seed) {
    const s = seed >>> 0;
    this.x = s ? s : 0x9e3779b9;
  }
  nextU32() {
    let x = this.x;
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;
    this.x = x;
    return x;
  }
  uniform() { return (this.nextU32() >>> 8) * (1.0 / 16777216.0); }
}

// ------------------------------------------------------------------ helpers
const te = new TextEncoder();
const td = new TextDecoder('utf-8', { fatal: false });

export async function sha256Hex(bytes) {
  const c = globalThis.crypto && globalThis.crypto.subtle;
  if (!c) throw new Error('WebCrypto (crypto.subtle) is not available; open the page over https or localhost');
  const h = await c.digest('SHA-256', bytes);
  return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function f16ToF64(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * pow2(-24);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1024 + m) * pow2(e - 25);
}

// ------------------------------------------------------------------ tokenizer
const L = 0, D = 1, P = 2, S = 3, W = 4;
function byteClass(b) {
  if (b === 0x20) return S;
  if (b === 0x09 || b === 0x0a || b === 0x0b || b === 0x0c || b === 0x0d) return W;
  if (b >= 0x30 && b <= 0x39) return D;
  if ((b >= 0x41 && b <= 0x5a) || (b >= 0x61 && b <= 0x7a) || b >= 0x80) return L;
  return P;
}
const isWord = (c) => c === L || c === D || c === P;

export function pretokenize(data) {
  const out = [];
  const n = data.length;
  let i = 0;
  while (i < n) {
    const start = i;
    let c = byteClass(data[i]);
    if (data[i] === 0x20 && i + 1 < n && isWord(byteClass(data[i + 1]))) { i++; c = byteClass(data[i]); }
    if (isWord(c)) {
      while (i < n && byteClass(data[i]) === c) i++;
    } else {
      while (i < n) {
        const ci = byteClass(data[i]);
        if (ci !== S && ci !== W) break;
        if (data[i] === 0x20 && i > start && i + 1 < n && isWord(byteClass(data[i + 1]))) break;
        i++;
      }
    }
    out.push(data.subarray(start, i));
  }
  return out;
}

const U_LETTER = 1, U_NUMBER = 2, U_SPACE = 3;
const CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].map((w) => Array.from(w, (c) => c.codePointAt(0)));

// GPT-2 pre-tokenizer split over code points (see model/tokenizer.py gpt2_split).
export function gpt2Split(cp, cl) {
  const n = cp.length, ends = [];
  let i = 0;
  while (i < n) {
    if (cp[i] === 0x27) {
      let hit = 0;
      for (const w of CONTRACTIONS) {
        if (i + w.length <= n && w.every((c, q) => cp[i + q] === c)) { hit = w.length; break; }
      }
      if (hit) { i += hit; ends.push(i); continue; }
    }
    const j = (cp[i] === 0x20 && i + 1 < n && cl[i + 1] !== U_SPACE) ? i + 1 : i;
    const c = cl[j];
    if (c !== U_SPACE) {
      let e = j; while (e < n && cl[e] === c) e++;
      i = e; ends.push(i); continue;
    }
    let e = i; while (e < n && cl[e] === U_SPACE) e++;
    if (e < n && e - i > 1) e--;
    i = e; ends.push(i);
  }
  return ends;
}

export class Tokenizer {
  constructor(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'DTOK') throw new Error('not a Drok tokenizer');
    const version = dv.getUint16(4, true);
    this.version = version;
    this.ranks = new Map();   // pair key -> rank
    this.result = [];          // rank -> merged id
    this.vocab = [];
    this.special = [];
    this.cache = new Map();
    if (version === 1) {
      const n = dv.getUint32(6, true);
      this.base = Array.from({ length: 256 }, (_, i) => i);
      for (let i = 0; i < 256; i++) { this.vocab.push(Uint8Array.of(i)); this.special.push(false); }
      for (let r = 0; r < n; r++) {
        const a = dv.getUint16(10 + 4 * r, true), b = dv.getUint16(12 + 4 * r, true);
        if (!this.ranks.has(a * 4294967296 + b)) this.ranks.set(a * 4294967296 + b, r);
        this.result.push(256 + r);
        const va = this.vocab[a], vb = this.vocab[b];
        const m = new Uint8Array(va.length + vb.length); m.set(va); m.set(vb, va.length);
        this.vocab.push(m); this.special.push(false);
      }
      this.eot = this.vocab.length;
      this.vocab.push(new Uint8Array(0)); this.special.push(true);
      this.bos = this.eos = this.eot;
      this.vocabSize = this.eot + 1;
      return;
    }
    if (version !== 2) throw new Error('unsupported tokenizer version ' + version);
    let p = 6;
    this.pretok = bytes[p]; p += 1;
    if (this.pretok !== 1) throw new Error('unsupported pre-tokenizer ' + this.pretok);
    this.vocabSize = dv.getUint32(p, true); this.bos = dv.getUint32(p + 4, true); this.eos = dv.getUint32(p + 8, true); p += 12;
    this.eot = this.eos;
    this.base = [];
    for (let i = 0; i < 256; i++) { this.base.push(dv.getUint32(p, true)); p += 4; }
    const nm = dv.getUint32(p, true); p += 4;
    for (let r = 0; r < nm; r++) {
      const a = dv.getUint32(p, true), b = dv.getUint32(p + 4, true), res = dv.getUint32(p + 8, true); p += 12;
      if (!this.ranks.has(a * 4294967296 + b)) this.ranks.set(a * 4294967296 + b, r);
      this.result.push(res);
    }
    for (let i = 0; i < this.vocabSize; i++) {
      const flags = bytes[p], ln = dv.getUint16(p + 1, true); p += 3;
      this.special.push((flags & 1) === 1);
      this.vocab.push(bytes.slice(p, p + ln)); p += ln;
    }
    const nr = dv.getUint32(p, true); p += 4;
    this.rlo = new Uint32Array(nr); this.rhi = new Uint32Array(nr); this.rcl = new Uint8Array(nr);
    for (let i = 0; i < nr; i++) { this.rlo[i] = dv.getUint32(p, true); this.rhi[i] = dv.getUint32(p + 4, true); this.rcl[i] = bytes[p + 8]; p += 9; }
    if (p !== bytes.length) throw new Error('trailing bytes in tokenizer');
  }
  uclass(cp) {
    let lo = 0, hi = this.rlo.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (cp < this.rlo[mid]) hi = mid - 1; else if (cp > this.rhi[mid]) lo = mid + 1; else return this.rcl[mid];
    }
    return 0;
  }
  // Pieces for version 2: Digits(individual) then the GPT-2 split; each piece as UTF-8 bytes.
  pieces(text) {
    const cps = Array.from(text, (c) => c.codePointAt(0));
    const cls = cps.map((c) => this.uclass(c));
    const out = [];
    let s = 0;
    while (s < cps.length) {
      let e = s;
      if (cls[s] === U_NUMBER) e = s + 1; else while (e < cps.length && cls[e] !== U_NUMBER) e++;
      const seg = cps.slice(s, e), ends = gpt2Split(seg, cls.slice(s, e));
      let prev = 0;
      for (const en of ends) { out.push(te.encode(String.fromCodePoint(...seg.slice(prev, en)))); prev = en; }
      s = e;
    }
    return out;
  }
  encodeChunk(chunk) {
    let key = '';
    for (let i = 0; i < chunk.length; i++) key += String.fromCharCode(chunk[i]);
    const hit = this.cache.get(key);
    if (hit) return hit;
    let ids = Array.from(chunk, (b) => this.base[b]);
    while (ids.length >= 2) {
      let bestRank = -1, bestA = 0, bestB = 0;
      for (let j = 0; j + 1 < ids.length; j++) {
        const r = this.ranks.get(ids[j] * 4294967296 + ids[j + 1]);
        if (r !== undefined && (bestRank < 0 || r < bestRank)) { bestRank = r; bestA = ids[j]; bestB = ids[j + 1]; }
      }
      if (bestRank < 0) break;
      const nid = this.result[bestRank];
      const merged = [];
      for (let j = 0; j < ids.length;) {
        if (j + 1 < ids.length && ids[j] === bestA && ids[j + 1] === bestB) { merged.push(nid); j += 2; } else { merged.push(ids[j]); j += 1; }
      }
      ids = merged;
    }
    if (this.cache.size < 100000) this.cache.set(key, ids);
    return ids;
  }
  encode(text) {
    const out = [];
    if (this.version === 2) {
      const str = typeof text === 'string' ? text : td.decode(text);
      for (const ch of this.pieces(str)) for (const id of this.encodeChunk(ch)) out.push(id);
      return out;
    }
    const data = typeof text === 'string' ? te.encode(text) : text;
    for (const ch of pretokenize(data)) for (const id of this.encodeChunk(ch)) out.push(id);
    return out;
  }
  decodeBytes(ids) {
    let n = 0;
    for (const i of ids) if (!this.special[i]) n += this.vocab[i].length;
    const out = new Uint8Array(n);
    let p = 0;
    for (const i of ids) if (!this.special[i]) { out.set(this.vocab[i], p); p += this.vocab[i].length; }
    return out;
  }
  decode(ids) { return td.decode(this.decodeBytes(ids)); }
}

// ------------------------------------------------------------------ .drokw reader
function huffmanDecode(bytes, nbits, lengths, count, out, bias) {
  let maxlen = 0;
  for (const l of lengths) if (l > maxlen) maxlen = l;
  const cnt = new Int32Array(maxlen + 1);
  for (const l of lengths) if (l) cnt[l]++;
  const pairs = [];
  lengths.forEach((l, s) => { if (l) pairs.push([l, s]); });
  pairs.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  const sorted = pairs.map((p) => p[1]);
  const first = new Int32Array(maxlen + 2), index = new Int32Array(maxlen + 2);
  let code = 0, idx = 0;
  for (let l = 1; l <= maxlen; l++) { first[l] = code; index[l] = idx; code = (code + cnt[l]) << 1; idx += cnt[l]; }
  let pos = 0;
  for (let k = 0; k < count; k++) {
    let c = 0, l = 1;
    for (; l <= maxlen; l++) {
      c = (c << 1) | ((bytes[pos >> 3] >> (7 - (pos & 7))) & 1);
      pos++;
      const off = c - first[l];
      if (off < cnt[l]) { out[k] = sorted[index[l] + off] - bias; break; }
    }
    if (l > maxlen) throw new Error('bad Huffman stream');
  }
  if (pos !== nbits) throw new Error('Huffman stream length mismatch');
}

export function readDrokw(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'DRKW') throw new Error('not a .drokw file');
  const version = dv.getUint16(4, true);
  if (version !== 1) throw new Error('unsupported .drokw version ' + version);
  const clen = dv.getUint32(6, true);
  let p = 10;
  const config = JSON.parse(td.decode(bytes.subarray(p, p + clen)));
  p += clen;
  const n = dv.getUint32(p, true); p += 4;
  const tensors = {};
  for (let t = 0; t < n; t++) {
    const ln = bytes[p]; p += 1;
    const name = td.decode(bytes.subarray(p, p + ln)); p += ln;
    const kind = bytes[p], ndim = bytes[p + 1]; p += 2;
    const shape = [];
    for (let d = 0; d < ndim; d++) { shape.push(dv.getUint32(p, true)); p += 4; }
    const count = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(count);
    if (kind === 0) {
      for (let i = 0; i < count; i++) data[i] = dv.getFloat32(p + 4 * i, true);
      p += 4 * count;
    } else if (kind === 1) {
      const bits = bytes[p], group = dv.getUint16(p + 1, true), ng = dv.getUint32(p + 3, true); p += 7;
      const scales = new Float64Array(ng);
      for (let g = 0; g < ng; g++) scales[g] = f16ToF64(dv.getUint16(p + 2 * g, true));
      p += 2 * ng;
      const nsym = dv.getUint16(p, true); p += 2;
      const lengths = Array.from(bytes.subarray(p, p + nsym)); p += nsym;
      const nbits = dv.getUint32(p, true); p += 4;
      const nbytes = (nbits + 7) >> 3;
      const q = new Int32Array(count);
      huffmanDecode(bytes.subarray(p, p + nbytes), nbits, lengths, count, q, 1 << (bits - 1));
      p += nbytes;
      for (let i = 0; i < count; i++) data[i] = q[i] * scales[(i / group) | 0];
    } else throw new Error('unknown tensor kind ' + kind);
    tensors[name] = { shape, data };
  }
  if (p !== bytes.length) throw new Error('trailing bytes in .drokw');
  return { config, tensors };
}

// ------------------------------------------------------------------ model
function matvec(W, rows, cols, x, out) {
  for (let o = 0; o < rows; o++) {
    let acc = 0.0;
    const base = o * cols;
    for (let i = 0; i < cols; i++) acc += W[base + i] * x[i];
    out[o] = acc;
  }
}
function rmsnorm(x, w, eps, out) {
  let ss = 0.0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const r = 1.0 / Math.sqrt(ss / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = (x[i] * r) * w[i];
}

export class DrokModel {
  constructor(weightsBytes) {
    const { config, tensors } = readDrokw(weightsBytes);
    this.cfg = config;
    const c = config;
    this.d = c.d_model; this.H = c.n_heads; this.f = c.ffn_hidden;
    this.KV = c.n_kv_heads ?? c.n_heads;                // grouped-query attention when KV < H
    this.hd = c.head_dim ?? c.d_model / c.n_heads;
    this.half = (c.rope_style ?? 'interleaved') === 'half';
    this.qd = this.H * this.hd; this.kvd = this.KV * this.hd;
    this.V = c.vocab_size; this.eps = c.norm_eps; this.ctx = c.ctx_len;
    const T = (n) => { if (!tensors[n]) throw new Error('missing tensor ' + n); return tensors[n].data; };
    this.embed = T('embed');
    this.layers = [];
    for (let i = 0; i < c.n_layers; i++) {
      const p = `layers.${i}.`;
      this.layers.push({
        attn_norm: T(p + 'attn_norm'), wq: T(p + 'wq'), wk: T(p + 'wk'), wv: T(p + 'wv'), wo: T(p + 'wo'),
        ffn_norm: T(p + 'ffn_norm'), w1: T(p + 'w1'), w3: T(p + 'w3'), w2: T(p + 'w2'),
      });
    }
    this.norm = T('norm');
    this.head = tensors.lm_head ? tensors.lm_head.data : this.embed;   // tied unless lm_head is present
    const lnBase = c.rope_ln_base ?? (c.rope_base === 10000 ? LN_ROPE_BASE_10000 : Math.log(c.rope_base));
    this.inv = new Float64Array(this.hd / 2);
    for (let j = 0; j < this.hd / 2; j++) this.inv[j] = detExp(-((2 * j) / this.hd) * lnBase);
    this.kc = this.layers.map(() => new Float64Array(this.ctx * this.kvd));
    this.vc = this.layers.map(() => new Float64Array(this.ctx * this.kvd));
    const d = this.d, f = this.f;
    this.buf = {
      x: new Float64Array(d), h: new Float64Array(d), q: new Float64Array(this.qd), k: new Float64Array(this.kvd),
      v: new Float64Array(this.kvd), att: new Float64Array(this.qd), o: new Float64Array(d), g: new Float64Array(f),
      u: new Float64Array(f), a: new Float64Array(f), scores: new Float64Array(this.ctx), logits: new Float64Array(this.V),
      sin: new Float64Array(this.hd / 2), cos: new Float64Array(this.hd / 2),
    };
    this.pos = 0;
  }
  reset() { this.pos = 0; }
  rope(v, heads) {
    const { sin, cos } = this.buf;
    const half = this.hd / 2;
    for (let h = 0; h < heads; h++) {
      const base = h * this.hd;
      for (let j = 0; j < half; j++) {
        const i0 = this.half ? base + j : base + 2 * j, i1 = this.half ? base + j + half : base + 2 * j + 1;
        const a = v[i0], b = v[i1];
        v[i0] = a * cos[j] - b * sin[j];
        v[i1] = a * sin[j] + b * cos[j];
      }
    }
  }
  step(token) {
    if (this.pos >= this.ctx) throw new Error('context is full');
    const { x, h, q, k, v, att, o, g, u, a, scores, logits, sin, cos } = this.buf;
    const d = this.d, f = this.f, H = this.H, hd = this.hd, pos = this.pos, qd = this.qd, kvd = this.kvd, grp = H / this.KV;
    for (let i = 0; i < d; i++) x[i] = this.embed[token * d + i];
    for (let j = 0; j < hd / 2; j++) { const sc = detSinCos(pos * this.inv[j]); sin[j] = sc[0]; cos[j] = sc[1]; }
    const scale = 1.0 / Math.sqrt(hd);
    for (let li = 0; li < this.layers.length; li++) {
      const Lr = this.layers[li];
      rmsnorm(x, Lr.attn_norm, this.eps, h);
      matvec(Lr.wq, qd, d, h, q); this.rope(q, H);
      matvec(Lr.wk, kvd, d, h, k); this.rope(k, this.KV);
      matvec(Lr.wv, kvd, d, h, v);
      const KC = this.kc[li], VC = this.vc[li];
      KC.set(k, pos * kvd); VC.set(v, pos * kvd);
      for (let hh = 0; hh < H; hh++) {
        const b = hh * hd, kvh = ((hh / grp) | 0) * hd;
        for (let s = 0; s <= pos; s++) {
          let acc = 0.0;
          const kb = s * kvd + kvh;
          for (let e = 0; e < hd; e++) acc += q[b + e] * KC[kb + e];
          scores[s] = acc * scale;
        }
        let m = scores[0];
        for (let s = 0; s <= pos; s++) if (scores[s] > m) m = scores[s];
        let z = 0.0;
        for (let s = 0; s <= pos; s++) { scores[s] = detExp(scores[s] - m); }
        for (let s = 0; s <= pos; s++) z += scores[s];
        for (let e = 0; e < hd; e++) {
          let acc = 0.0;
          for (let s = 0; s <= pos; s++) acc += (scores[s] / z) * VC[s * kvd + kvh + e];
          att[b + e] = acc;
        }
      }
      matvec(Lr.wo, d, qd, att, o);
      for (let i = 0; i < d; i++) x[i] = x[i] + o[i];
      rmsnorm(x, Lr.ffn_norm, this.eps, h);
      matvec(Lr.w1, f, d, h, g);
      matvec(Lr.w3, f, d, h, u);
      for (let j = 0; j < f; j++) a[j] = (g[j] / (1.0 + detExp(-g[j]))) * u[j];
      matvec(Lr.w2, d, f, a, o);
      for (let i = 0; i < d; i++) x[i] = x[i] + o[i];
    }
    rmsnorm(x, this.norm, this.eps, h);
    matvec(this.head, this.V, d, h, logits);
    this.pos++;
    return logits;
  }
}

export function sample(logits, tempMilli, topK, rng) {
  const n = logits.length;
  if (tempMilli <= 0) {
    let best = 0;
    for (let i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  const temp = tempMilli / 1000;
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) z[i] = logits[i] / temp;
  let order = Array.from({ length: n }, (_, i) => i);
  order.sort((x, y) => (z[y] - z[x]) || (x - y));
  if (topK > 0 && topK < n) order = order.slice(0, topK);
  const m = z[order[0]];
  const ex = order.map((i) => detExp(z[i] - m));
  let tot = 0.0;
  for (const e of ex) tot += e;
  const target = rng.uniform() * tot;
  let cum = 0.0;
  for (let j = 0; j < order.length; j++) { cum += ex[j]; if (cum > target) return order[j]; }
  return order[order.length - 1];
}

export async function logitsHash(logits) {
  const b = new Uint8Array(logits.length * 8);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < logits.length; i++) dv.setFloat64(8 * i, logits[i], true);
  return sha256Hex(b);
}

export async function transcriptId({ manifestId, prompt, seed, tempMilli, topK, ids, modelKey = '' }) {
  // keys in sorted order, no spaces: matches model/reference.py transcript_id
  const json = '{"k":' + topK + ',"m":' + JSON.stringify(manifestId) + ',"o":[' + ids.join(',') + '],"p":' +
    JSON.stringify(prompt) + ',"s":' + seed + ',"t":' + tempMilli + ',"w":' + JSON.stringify(modelKey) + '}';
  return sha256Hex(te.encode(json));
}

export class Drok {
  constructor({ tokenizer, weights }) {
    this.tok = new Tokenizer(tokenizer);
    this.model = new DrokModel(weights);
    if (this.model.V !== this.tok.vocabSize) throw new Error(`vocab mismatch: model ${this.model.V}, tokenizer ${this.tok.vocabSize}`);
  }
  // Async generator friendly API; onToken(text, id) is called for each new token.
  // chat, if given, is the model's {pre, post} id lists from the manifest (SPEC 7.5).
  async generate({ prompt = '', seed = 42, tempMilli = 0, topK = 0, maxNew = 64, onToken, yieldEvery = 4, manifestId = '', modelKey = '', chat = null } = {}) {
    const m = this.model;
    m.reset();
    const rng = new XorShift32(seed);
    const ids = [...(chat ? chat.pre : [this.tok.bos]), ...this.tok.encode(prompt), ...(chat ? chat.post : [])];
    for (const t of ids) if (!Number.isInteger(t) || t < 0 || t >= m.V) throw new Error('chat template has a bad token id');
    if (ids.length >= m.ctx) throw new Error('prompt is longer than the context');
    let logits;
    for (const t of ids) logits = m.step(t);
    const firstLogitsSha256 = await logitsHash(logits);
    const out = [];
    for (let n = 0; n < maxNew && m.pos < m.ctx; n++) {
      const nxt = sample(logits, tempMilli, topK, rng);
      if (nxt === this.tok.eos) break;
      out.push(nxt);
      if (onToken) onToken(this.tok.decode(out), nxt);
      logits = m.step(nxt);
      if (yieldEvery && n % yieldEvery === 0) await new Promise((r) => setTimeout(r, 0));
    }
    const text = this.tok.decode(out);
    const transcript = await transcriptId({ manifestId, prompt, seed, tempMilli, topK, ids: out, modelKey });
    return { ids: out, text, firstLogitsSha256, transcript };
  }
}

export async function loadDrok({ tokenizer, weights }) {
  return new Drok({ tokenizer, weights });
}
