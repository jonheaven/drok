// drok-install.mjs — install Drok from the chain on the command line, verify it, and chat.
// Works on Windows, macOS and Linux with Node 18+.
//
//   node tools/drok-install.mjs --manifest <id>i0 --sha256 <hex> [--dogex https://dogex.command.dog]
//        [--node http://127.0.0.1:22555] [--model drok-q4] [--list] [--out drok-release] [--prompt "Drok is"]
//
// --node uses your own Dogecoin Core (-rest -txindex) and no indexer at all.
import { openRelease, installModel, recommendModel, bootDrok } from '../web/loader.js';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import os from 'node:os';

const argv = process.argv.slice(2);
const args = Object.fromEntries(argv.reduce((a, v, i) => (v.startsWith('--') ? [...a, [v.slice(2), argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : true]] : a), []));
if (!args.manifest || !args.sha256) { console.error('usage: --manifest <id>i0 --sha256 <hex> [--dogex URL] [--node URL] [--model KEY] [--list] [--out DIR] [--prompt TEXT]'); process.exit(2); }
const sources = [];
if (args.node) sources.push({ kind: 'core-rest', base: args.node });
const dogex = args.dogex || 'https://dogex.command.dog';
sources.push({ kind: 'content', base: dogex }, { kind: 'rawtx', base: dogex });

const release = await openRelease({ manifestId: args.manifest, manifestSha256: args.sha256, sources, useCache: false });
if (args.list) {
  const rec = recommendModel(release.models, { memoryGb: Math.round(os.totalmem() / 2 ** 30), cores: os.cpus().length });
  for (const m of release.models) console.log(`${m.key}${m === rec ? ' (suggested)' : ''}: ${m.label}, ${(m.params / 1e6).toFixed(1)}M params, ${(m.download_bytes / 1e6).toFixed(2)} MB. ${m.guidance || ''}`);
  process.exit(0);
}
const inst = await installModel(release, args.model, {
  onProgress: (p) => { if (p.stage === 'pieces') process.stderr.write(`\r${p.model}: ${p.done}/${p.of} pieces, ${(p.bytes / 1e6).toFixed(2)} MB`); } });
process.stderr.write('\n');
const out = args.out || 'drok-release';
for (const [path, bytes] of Object.entries(inst.files)) { mkdirSync(dirname(join(out, path)), { recursive: true }); writeFileSync(join(out, path), bytes); }
const { drok, golden } = await bootDrok(inst);
console.log(`installed ${inst.manifest.name} ${inst.manifest.version} (${inst.model.key}) into ${out}: ${inst.report.pieces} pieces verified, merkle root ${inst.manifest.merkle_root}`);
console.log(`self-test: ${golden.ok ? 'passed' : 'not in manifest'}`);
if (args.prompt) {
  const r = await drok.generate({ prompt: args.prompt, seed: 42, tempMilli: 800, topK: 40, maxNew: 120, manifestId: args.manifest, modelKey: inst.model.key, chat: inst.model.chat || null, yieldEvery: 0 });
  console.log(args.prompt + r.text);
  console.log(`transcript ${r.transcript}`);
}
