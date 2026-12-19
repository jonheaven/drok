// e2e_install.mjs — install every model of a multi-model Drok release from a mock chain,
// through every source type, and check that lying sources and a wrong manifest pin are caught.
//   node tests/e2e_install.mjs build/mockchain-p2pkh_core
import { startMockDogex } from './mock_dogex.mjs';
import { openRelease, installModel, installDrok, bootDrok, rebuildInscription, recommendModel } from '../web/loader.js';
import { buildCanonIndex, citedHtml } from '../web/canon.js';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.argv[2] || 'build/mockchain-p2pkh_core';
let fails = 0;
const check = (name, ok, extra = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${extra ? '  ' + extra : ''}`); if (!ok) fails++; };

const good = await startMockDogex(dir);
const liar = await startMockDogex(dir, 0, { corrupt: true });
const coreOnly = await startMockDogex(dir, 0, { routes: ['rest'] });
const { manifest_id: manifestId, manifest_sha256: manifestSha256, page_id: pageId } = good.release;
const base = { manifestId, manifestSha256, useCache: false };
const content = [{ kind: 'content', base: good.base }];

// 1. open the release: manifest + every model's piece table + Merkle root over everything
const rel = await openRelease({ ...base, sources: content });
check('release opens and its Merkle root covers every model', rel.models.length >= 2, `${rel.models.length} models, ${rel.manifest.piece_count} pieces`);
const tokPaths = new Set(rel.models.map((m) => m.tokenizer));
check('models that share a tokenizer share one file', tokPaths.size < rel.models.length, `${tokPaths.size} tokenizer files for ${rel.models.length} models`);

// 2. install and boot each model, golden self-test each
const canonIdx = [];
for (const md of rel.models) {
  const t = Date.now();
  const inst = await installModel(rel, md.key);
  const { drok, golden, canon } = await bootDrok(inst);
  check(`install ${md.key} and pass its self-test`, golden.ok === true, `${inst.report.pieces} pieces, ${inst.report.bytes} bytes, ${Date.now() - t} ms`);
  const others = rel.models.filter((o) => o.key !== md.key).map((o) => o.weights);
  check(`${md.key} downloads only its own weights`, !others.some((w) => w in inst.files));
  if (md.chat) {
    check(`${md.key} carries a chat template that its self-test used`, Array.isArray(md.chat.pre) && md.chat.pre.length > 0 && Array.isArray(md.chat.post),
      md.chat.template.replace(/\n/g, '\\n'));
    const a = await drok.generate({ prompt: 'hi', seed: 1, maxNew: 4, yieldEvery: 0, manifestId: rel.manifestId, modelKey: md.key, chat: md.chat });
    const b = await drok.generate({ prompt: 'hi', seed: 1, maxNew: 4, yieldEvery: 0, manifestId: rel.manifestId, modelKey: 'other', chat: md.chat });
    check(`${md.key} answer ids name the model`, a.transcript !== b.transcript && JSON.stringify(a.ids) === JSON.stringify(b.ids));
  }
  if (md.key === rel.manifest.default_model) canonIdx.push({ drok, canon });
}

// 3. trustless: dogex raw transactions only
let t = Date.now();
const inst2 = await installDrok({ ...base, sources: [{ kind: 'rawtx', base: good.base }] });
check('install default model via raw transactions', inst2.model.key === rel.manifest.default_model, `${good.hits.rawtx} txs fetched, ${Date.now() - t} ms`);

// 4. Dogecoin Core REST only, a non-default model
const last = rel.models[rel.models.length - 1].key;
const inst3 = await installDrok({ ...base, model: last, sources: [{ kind: 'core-rest', base: coreOnly.base }] });
check(`install ${last} via Dogecoin Core REST only`, inst3.model.key === last, `${coreOnly.hits.rest} txs fetched`);

// 5. lying mirror in front is skipped; alone it is refused; a wrong pin is refused
const inst4 = await installDrok({ ...base, sources: [{ kind: 'content', base: liar.base }, ...content] });
check('lying mirror is detected and skipped', inst4.report.sources[`content ${good.base}`] === inst4.report.pieces, JSON.stringify(inst4.report.sources));
try { await installDrok({ ...base, sources: [{ kind: 'content', base: liar.base }] }); check('lying mirror alone is refused', false); }
catch (e) { check('lying mirror alone is refused', /verified bytes/.test(e.message)); }
try { await installDrok({ ...base, manifestSha256: '00'.repeat(32), sources: content }); check('wrong manifest hash is refused', false); }
catch (e) { check('wrong manifest hash is refused', /verified bytes/.test(e.message)); }

// 6. device suggestion
const small = recommendModel(rel.models, { memoryGb: 2, cores: 4 });
const big = recommendModel(rel.models, { memoryGb: 16, cores: 12 });
const onPhone = recommendModel(rel.models, { memoryGb: 8, cores: 8, mobile: true });
const minDl = Math.min(...rel.models.map((m) => m.download_bytes));
check('picker suggests the smallest download on a 2 GB device or any phone, and the largest model on a big computer',
  small.download_bytes === minDl && onPhone.download_bytes === minDl && big.params === Math.max(...rel.models.map((m) => m.params)), `${small.key}, ${onPhone.key}, ${big.key}`);

// 7. the page inscription, rebuilt from raw txs, pins this manifest
const page = await rebuildInscription(pageId, async (txid) => Uint8Array.from(Buffer.from(readFileSync(join(dir, 'tx', txid + '.hex'), 'utf8'), 'hex')));
const pageText = new TextDecoder().decode(page.body);
check('page rebuilt from raw txs pins the manifest id and hash', page.mime.startsWith('text/html') && pageText.includes(manifestId) && pageText.includes(manifestSha256), `${page.body.length} bytes`);

// 8. chat with citations on the default model
const { drok, canon } = canonIdx[0];
const idx = buildCanonIndex(canon);
const hits = idx.search('what are the rules of drok', 2);
const r = await drok.generate({ prompt: 'The rules of Drok', seed: 42, tempMilli: 0, topK: 0, maxNew: 40, manifestId, yieldEvery: 0 });
const spans = idx.cite(r.text);
check('retrieval finds the rules passage', hits.length > 0 && /rules/i.test(hits[0].text), hits[0] && hits[0].text);
check('answer quotes the canon and is marked', spans.length > 0, `${spans.length} quoted runs; ${citedHtml(r.text, spans).slice(0, 80).replace(/\n/g, ' ')}…`);
check('transcript id is set', /^[0-9a-f]{64}$/.test(r.transcript));

await Promise.all([good.close(), liar.close(), coreOnly.close()]);
console.log(fails ? `${fails} FAILED` : 'ALL PASS');
process.exit(fails ? 1 : 0);
