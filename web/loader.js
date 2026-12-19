// loader.js — install Drok straight from the Dogecoin chain, checking every byte.
// ES module, no dependencies, browsers and Node 18+. Normative behaviour: docs/SPEC.md section 9.
//
//   import { installDrok, bootDrok } from './loader.js';
//   const inst = await installDrok({ manifestId, manifestSha256, onProgress: console.log });
//   const { drok, golden } = await bootDrok(inst);      // golden.ok must be true
//
// Trust model. The page pins the manifest by inscription id AND by sha256, and the manifest
// pins every piece by sha256 (plus a Merkle root over all of them). So any mirror is safe to
// read from: a wrong byte from any source is detected and that source is skipped. With the
// 'rawtx' and 'core-rest' sources the loader needs no inscription indexer at all: it rebuilds
// each inscription from raw transactions, checking that every transaction hashes to its txid.

export const DROK_LOADER_VERSION = '1.0.0';

export const DEFAULT_SOURCES = [
  { kind: 'content', base: '' },                          // the host that served this page
  { kind: 'content', base: 'https://drok.lol' },          // Drok's home; proxies /content to dogex
  { kind: 'content', base: 'https://dogex.command.dog' }, // dogex: GET /content/{id}
  { kind: 'rawtx', base: 'https://dogex.command.dog' },   // dogex: GET /api/tx/{txid}/raw -> {hex}
];

// ------------------------------------------------------------------ hashing
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);

// Plain-JS SHA-256, used where WebCrypto is missing (pages opened over plain http).
function sha256Sync(data) {
  const H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const len = data.length;
  const padded = new Uint8Array(((len + 9 + 63) >> 6) << 6);
  padded.set(data);
  padded[len] = 0x80;
  const dv = new DataView(padded.buffer);
  dv.setUint32(padded.length - 8, Math.floor(len / 0x20000000));
  dv.setUint32(padded.length - 4, (len << 3) >>> 0);
  const W = new Uint32Array(64);
  for (let off = 0; off < padded.length; off += 64) {
    for (let t = 0; t < 16; t++) W[t] = dv.getUint32(off + t * 4);
    for (let t = 16; t < 64; t++) {
      const a = W[t - 15], b = W[t - 2];
      const s0 = ((a >>> 7) | (a << 25)) ^ ((a >>> 18) | (a << 14)) ^ (a >>> 3);
      const s1 = ((b >>> 17) | (b << 15)) ^ ((b >>> 19) | (b << 13)) ^ (b >>> 10);
      W[t] = (W[t - 16] + s0 + W[t - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let t = 0; t < 64; t++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K[t] + W[t]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const t2 = (S0 + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }
  const out = new Uint8Array(32);
  const ov = new DataView(out.buffer);
  for (let i = 0; i < 8; i++) ov.setUint32(i * 4, H[i]);
  return out;
}

export async function sha256(bytes) {
  const s = globalThis.crypto && globalThis.crypto.subtle;
  if (s) return new Uint8Array(await s.digest('SHA-256', bytes));
  return sha256Sync(bytes);
}
export const hex = (b) => Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
export const unhex = (h) => Uint8Array.from(h.match(/../g) || [], (x) => parseInt(x, 16));
export async function sha256Hex(bytes) { return hex(await sha256(bytes)); }

// Merkle root over piece hashes (SPEC 8.3): leaves are the raw 32-byte sha256 of each piece in
// manifest order; parent = sha256(left || right); an odd node is paired with itself.
export async function merkleRoot(leafHexes) {
  let level = leafHexes.map(unhex);
  if (!level.length) return hex(new Uint8Array(32));
  while (level.length > 1) {
    const next = [];
    for (let i = 0; i < level.length; i += 2) {
      const l = level[i], r = level[i + 1] || level[i];
      const cat = new Uint8Array(64); cat.set(l); cat.set(r, 32);
      next.push(await sha256(cat));
    }
    level = next;
  }
  return hex(level[0]);
}

// ------------------------------------------------------------------ raw transactions
function parseTxVin0(raw) {
  let p = 4;
  const rv = () => {
    const b = raw[p++];
    if (b < 0xfd) return b;
    if (b === 0xfd) { const v = raw[p] | (raw[p + 1] << 8); p += 2; return v; }
    const v = (raw[p] | (raw[p + 1] << 8) | (raw[p + 2] << 16)) + raw[p + 3] * 0x1000000; p += 4; return v;
  };
  const nIn = rv();
  if (nIn < 1) throw new Error('transaction has no inputs');
  const prev = hex(raw.slice(p, p + 32).reverse());
  p += 36;
  const sl = rv();
  return { prev, script: raw.subarray(p, p + sl) };
}

function scriptPushes(s) {
  const out = [];
  let i = 0;
  while (i < s.length) {
    const op = s[i++];
    let n;
    if (op === 0) { out.push(0); continue; }
    if (op <= 75) n = op;
    else if (op === 0x4c) { n = s[i]; i += 1; }
    else if (op === 0x4d) { n = s[i] | (s[i + 1] << 8); i += 2; }
    else if (op === 0x4e) { n = (s[i] | (s[i + 1] << 8) | (s[i + 2] << 16)) + s[i + 3] * 0x1000000; i += 4; }
    else if (op >= 0x51 && op <= 0x60) { out.push(op - 0x50); continue; }
    else throw new Error('non-push opcode in scriptSig');
    out.push(s.subarray(i, i + n)); i += n;
  }
  return out;
}
const asNum = (x) => (typeof x === 'number' ? x : x.reduceRight((acc, b) => acc * 256 + b, 0));
const isMarker = (x) => typeof x !== 'number' && x.length === 3 &&
  ((x[0] === 0x6f && x[1] === 0x72 && x[2] === 0x64) || (x[0] === 0x64 && x[1] === 0x6f && x[2] === 0x67));

// Rebuild a classic Doginal (doginals.js layout) from its reveal transaction backwards.
export async function rebuildInscription(inscriptionId, getRawTx) {
  let txid = inscriptionId.split('i')[0];
  const partials = [];
  for (let guard = 0; ; guard++) {
    if (guard > 10000) throw new Error('inscription chain too long');
    const raw = await getRawTx(txid);
    const id = hex((await sha256(await sha256(raw))).reverse());
    if (id !== txid) throw new Error(`raw tx does not hash to ${txid}`);
    const vin0 = parseTxVin0(raw);
    const pushes = scriptPushes(vin0.script).slice(0, -2); // drop signature and lock script
    partials.push(pushes);
    if (pushes.length && isMarker(pushes[0])) break;
    txid = vin0.prev;
  }
  const pushes = partials.reverse().flat();
  const mime = typeof pushes[2] === 'number' ? '' : new TextDecoder().decode(pushes[2]);
  const parts = [];
  let expect = null;
  for (let j = 3; j + 1 < pushes.length; j += 2) {
    const cd = asNum(pushes[j]);
    if (expect !== null && cd !== expect - 1) throw new Error('countdown out of order');
    expect = cd;
    if (typeof pushes[j + 1] !== 'number') parts.push(pushes[j + 1]);
    if (cd === 0) break;
  }
  return { mime, body: concat(parts) };
}

export function concat(parts) {
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

// ------------------------------------------------------------------ sources
function joinUrl(base, path) {
  if (!base) return path;
  return base.replace(/\/+$/, '') + path;
}

async function getBytes(url, fetchImpl, timeoutMs) {
  const ctl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timer = ctl ? setTimeout(() => ctl.abort(), timeoutMs) : null;
  try {
    const r = await fetchImpl(url, ctl ? { signal: ctl.signal } : undefined);
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
    return new Uint8Array(await r.arrayBuffer());
  } finally { if (timer) clearTimeout(timer); }
}

function rawTxGetter(src, fetchImpl, timeoutMs) {
  return async (txid) => {
    if (src.kind === 'core-rest') {
      // Dogecoin Core with -rest and -txindex. Core sends no CORS headers, so from a browser
      // this needs a same-origin proxy; from Node or a local tool it works directly.
      const t = new TextDecoder().decode(await getBytes(joinUrl(src.base, `/rest/tx/${txid}.hex`), fetchImpl, timeoutMs));
      return unhex(t.trim());
    }
    const j = JSON.parse(new TextDecoder().decode(await getBytes(joinUrl(src.base, `/api/tx/${txid}/raw`), fetchImpl, timeoutMs)));
    return unhex(j.hex || j.raw || j);
  };
}

export async function fetchInscription(id, sources, { fetchImpl = globalThis.fetch, timeoutMs = 30000 } = {}) {
  const errors = [];
  for (const src of sources) {
    try {
      if (src.kind === 'content') {
        return { bytes: await getBytes(joinUrl(src.base, `/content/${id}`), fetchImpl, timeoutMs), source: src };
      }
      const r = await rebuildInscription(id, rawTxGetter(src, fetchImpl, timeoutMs));
      return { bytes: r.body, mime: r.mime, source: src };
    } catch (e) { errors.push(`${src.kind} ${src.base || '(same host)'}: ${e.message}`); }
  }
  throw new Error(`no source returned ${id}: ${errors.join('; ')}`);
}

// Fetch one inscription whose sha256 is known, trying sources until one gives the right bytes.
export async function fetchVerified(id, sha256Expected, sources, opts = {}) {
  const errors = [];
  for (let i = 0; i < sources.length; i++) {
    let got;
    try { got = await fetchInscription(id, [sources[i]], opts); } catch (e) { errors.push(e.message); continue; }
    const h = await sha256Hex(got.bytes);
    if (h === sha256Expected) return got;
    errors.push(`${sources[i].kind} ${sources[i].base || '(same host)'} returned bytes with sha256 ${h}`);
  }
  throw new Error(`could not get verified bytes for ${id}: ${errors.join('; ')}`);
}

// ------------------------------------------------------------------ cache (browser only)
// Content-addressed by sha256 and re-checked on read, so a tampered cache cannot hurt.
function idb() {
  if (typeof indexedDB === 'undefined') return null;
  return new Promise((res) => {
    const r = indexedDB.open('drok-pieces', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('p');
    r.onsuccess = () => res(r.result);
    r.onerror = () => res(null);
  });
}
async function cacheGet(db, key) {
  if (!db) return null;
  return new Promise((res) => {
    const q = db.transaction('p').objectStore('p').get(key);
    q.onsuccess = () => res(q.result ? new Uint8Array(q.result) : null);
    q.onerror = () => res(null);
  });
}
async function cachePut(db, key, bytes) {
  if (!db) return;
  await new Promise((res) => {
    const t = db.transaction('p', 'readwrite');
    t.objectStore('p').put(bytes, key);
    t.oncomplete = res; t.onerror = res;
  });
}

// ------------------------------------------------------------------ install
const HEX64 = /^[0-9a-f]{64}$/;
const ID = /^[0-9a-f]{64}i\d+$/;

function checkFileEntry(f, need) {
  need(typeof f.path === 'string' && HEX64.test(f.sha256) && Number.isInteger(f.size), `file ${f.path}`);
  need(Array.isArray(f.pieces) && f.pieces.length, `file ${f.path} has no pieces`);
  for (const p of f.pieces) need(ID.test(p.id) && HEX64.test(p.sha256), `piece of ${f.path}`);
}

export function validateManifest(m) {
  const need = (c, msg) => { if (!c) throw new Error(`bad manifest: ${msg}`); };
  need(m && m.p === 'drok', 'p must be "drok"');
  need(m.v === 1, 'unsupported manifest version');
  need(Array.isArray(m.files) && m.files.length, 'no shared files');
  m.files.forEach((f) => checkFileEntry(f, need));
  need(Array.isArray(m.models) && m.models.length, 'no models');
  for (const md of m.models) {
    need(typeof md.key === 'string' && md.tokenizer && md.weights, `model ${md.key}`);
    need(md.table && HEX64.test(md.table.sha256) && Array.isArray(md.table.pieces) && md.table.pieces.length, `table of ${md.key}`);
    for (const p of md.table.pieces) need(ID.test(p.id) && HEX64.test(p.sha256), `table piece of ${md.key}`);
    if (md.chat) for (const k of ['pre', 'post']) need(Array.isArray(md.chat[k]) && md.chat[k].every((t) => Number.isInteger(t) && t >= 0 && t < md.config.vocab_size), `chat of ${md.key}`);
  }
  need(m.models.some((md) => md.key === m.default_model), 'default_model');
  need(HEX64.test(m.merkle_root), 'merkle_root');
  need(m.files.some((f) => f.path === m.entry.runtime), 'entry.runtime');
  return m;
}

// Fetch pieces with a few workers; each piece must match its hash (and is cached by it).
async function fetchPieces(jobs, sources, opts, onPiece) {
  const out = new Array(jobs.length);
  const used = {};
  let next = 0, fromCache = 0;
  async function worker() {
    while (next < jobs.length) {
      const i = next++;
      const p = jobs[i];
      let b = await cacheGet(opts.db, p.sha256);
      if (b && (await sha256Hex(b)) === p.sha256) fromCache++;
      else {
        const r = await fetchVerified(p.id, p.sha256, sources, opts);
        b = r.bytes;
        const key = `${r.source.kind} ${r.source.base || '(same host)'}`;
        used[key] = (used[key] || 0) + 1;
        await cachePut(opts.db, p.sha256, b);
      }
      out[i] = b;
      onPiece(b, p);
    }
  }
  await Promise.all(Array.from({ length: Math.min(opts.concurrency || 6, jobs.length) }, worker));
  return { bytes: out, used, fromCache };
}

async function assemble(entry, parts) {
  const whole = concat(parts);
  if (whole.length !== entry.size || (await sha256Hex(whole)) !== entry.sha256) throw new Error(`${entry.path} failed its hash`);
  return whole;
}

// Step 1: read the manifest and every model's piece table, and check the Merkle root over the
// whole release. Downloads a few small inscriptions; no weights yet.
export async function openRelease({
  manifestId, manifestSha256, sources = DEFAULT_SOURCES, onProgress = () => {},
  useCache = true, fetchImpl = globalThis.fetch, timeoutMs = 30000, concurrency = 6,
}) {
  const opts = { fetchImpl, timeoutMs, concurrency, db: useCache ? await idb() : null };
  onProgress({ stage: 'manifest', id: manifestId });
  const mf = await fetchVerified(manifestId, manifestSha256, sources, opts);
  const manifest = validateManifest(JSON.parse(new TextDecoder().decode(mf.bytes)));

  onProgress({ stage: 'tables' });
  const models = [];
  for (const md of manifest.models) {
    const got = await fetchPieces(md.table.pieces, sources, opts, () => {});
    const table = JSON.parse(new TextDecoder().decode(await assemble({ path: `table of ${md.key}`, ...md.table }, got.bytes)));
    if (table.p !== 'drok-table' || table.v !== 1 || table.model !== md.key) throw new Error(`table of ${md.key} does not match`);
    table.files.forEach((f) => checkFileEntry(f, (c, msg) => { if (!c) throw new Error(`bad table: ${msg}`); }));
    for (const path of [md.tokenizer, md.weights]) if (!table.files.some((f) => f.path === path)) throw new Error(`table of ${md.key} lacks ${path}`);
    models.push({ ...md, files: table.files });
  }
  const leaves = [
    ...manifest.files.flatMap((f) => f.pieces.map((p) => p.sha256)),
    ...models.flatMap((md) => [...md.table.pieces.map((p) => p.sha256), ...md.files.flatMap((f) => f.pieces.map((p) => p.sha256))]),
  ];
  if (leaves.length !== manifest.piece_count || (await merkleRoot(leaves)) !== manifest.merkle_root) {
    throw new Error('manifest merkle_root does not match the release');
  }
  return { manifestId, manifest, models, sources, opts };
}

// A suggestion only; the page lets people pick. Uses what the browser tells us about the device.
// Phones get the smallest download: browsers there allow far less memory per page.
export function recommendModel(models, { memoryGb, cores, mobile } = {}) {
  const nav = typeof navigator !== 'undefined' ? navigator : {};
  const mem = memoryGb ?? nav.deviceMemory ?? 4;
  const cpu = cores ?? nav.hardwareConcurrency ?? 4;
  const phone = mobile ?? (nav.userAgentData?.mobile ?? /Mobi|Android|iPhone|iPad/.test(nav.userAgent || ''));
  const bySize = [...models].sort((a, b) => a.download_bytes - b.download_bytes);
  if (phone || mem <= 2) return bySize[0];
  if (mem >= 8 && cpu >= 8) return [...models].sort((a, b) => b.params - a.params || a.download_bytes - b.download_bytes)[0];
  return models[0];
}

// Step 2: download and check the shared files plus one model's files.
export async function installModel(release, key, { onProgress = () => {} } = {}) {
  const t0 = Date.now();
  const { manifest } = release;
  const model = release.models.find((m) => m.key === (key || manifest.default_model));
  if (!model) throw new Error(`no model ${key} in this release`);
  const entries = [...manifest.files, ...model.files];
  const jobs = entries.flatMap((f) => f.pieces);
  const total = jobs.reduce((s, p) => s + p.size, 0);
  let done = 0, bytes = 0;
  const got = await fetchPieces(jobs, release.sources, release.opts, (b) => {
    done++; bytes += b.length;
    onProgress({ stage: 'pieces', done, of: jobs.length, bytes, total, model: model.key });
  });
  const files = {};
  let at = 0;
  for (const f of entries) {
    files[f.path] = await assemble(f, got.bytes.slice(at, at + f.pieces.length));
    at += f.pieces.length;
  }
  onProgress({ stage: 'verified', pieces: jobs.length, bytes: total });
  return { manifestId: release.manifestId, manifest, model, files,
    report: { pieces: jobs.length, bytes: total, fromCache: got.fromCache, sources: got.used, ms: Date.now() - t0 } };
}

// Both steps in one call. `model` is a key; leave it out for the release's default.
export async function installDrok(opts) {
  const release = await openRelease(opts);
  return installModel(release, opts.model, opts);
}

// Import a verified JavaScript file as a module (data: URL, which works in browsers and Node).
export async function importVerified(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  const b64 = typeof btoa === 'function' ? btoa(s) : Buffer.from(bytes).toString('base64');
  return import(`data:text/javascript;base64,${b64}`);
}

// Load the runtime from the verified files, build the model, and run its golden test vector.
export async function bootDrok(inst, { onProgress = () => {} } = {}) {
  const m = inst.manifest, md = inst.model;
  const rt = await importVerified(inst.files[m.entry.runtime]);
  onProgress({ stage: 'model' });
  const drok = await rt.loadDrok({ tokenizer: inst.files[md.tokenizer], weights: inst.files[md.weights] });
  let golden = { ok: null };
  if (md.golden) {
    const g = md.golden;
    onProgress({ stage: 'selftest' });
    const r = await drok.generate({ prompt: g.prompt, seed: g.seed, tempMilli: g.temp_milli, topK: g.top_k, maxNew: g.max_new, yieldEvery: 0, chat: md.chat || null });
    const ok = r.firstLogitsSha256 === g.first_logits_sha256 && JSON.stringify(r.ids) === JSON.stringify(g.ids);
    golden = { ok, expected: g.first_logits_sha256, got: r.firstLogitsSha256, text: r.text };
    if (!ok) throw new Error('golden self-test failed: this runtime does not reproduce the inscribed answer');
  }
  const decoder = new TextDecoder();
  const canon = (m.canon || []).map((c) => ({ path: c.path, title: c.title, text: decoder.decode(inst.files[c.path]) }));
  return { drok, runtime: rt, golden, canon };
}
