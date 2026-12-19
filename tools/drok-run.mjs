// node tools/drok-run.mjs TOK WEIGHTS PROMPT SEED TEMP_MILLI TOPK MAX [PRE_IDS POST_IDS [MANIFEST_ID MODEL_KEY]]
import { readFileSync } from 'node:fs';
import { loadDrok } from '../runtime/drok.js';
const [tok, w, prompt, seed, temp, topk, max, pre, post, manifestId = '', modelKey = ''] = process.argv.slice(2);
const ids = (x) => (!x || x === '-' ? [] : x.split(',').map(Number));
const chat = pre !== undefined ? { pre: ids(pre), post: ids(post) } : null;
const drok = await loadDrok({ tokenizer: new Uint8Array(readFileSync(tok)), weights: new Uint8Array(readFileSync(w)) });
const t0 = Date.now();
const r = await drok.generate({ prompt, seed: +seed, tempMilli: +temp, topK: +topk, maxNew: +max, yieldEvery: 0, manifestId, modelKey,
  chat });
console.log(JSON.stringify({ ids: r.ids, text: r.text, first_logits_sha256: r.firstLogitsSha256, transcript: r.transcript, ms: Date.now() - t0 }));
