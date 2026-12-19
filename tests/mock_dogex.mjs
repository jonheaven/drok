// mock_dogex.mjs — serves a mock chain directory with the same routes dogex and Dogecoin Core use.
//   GET /content/{id}            inscription bytes (dogex)
//   GET /api/tx/{txid}/raw       {"txid","hex"} (dogex)
//   GET /rest/tx/{txid}.hex      raw hex (Dogecoin Core REST)
//   GET /                        the Drok page inscription, as /content/{page_id} would serve it
// Options: corrupt=true flips one byte of every /content response (a lying mirror).
//   node tests/mock_dogex.mjs build/mockchain 8811
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

export function startMockDogex(dir, port = 0, { corrupt = false, routes = ['content', 'rawtx', 'rest'] } = {}) {
  const release = JSON.parse(readFileSync(join(dir, 'release.json'), 'utf8'));
  const hits = { content: 0, rawtx: 0, rest: 0 };
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    const send = (code, body, type = 'application/octet-stream') => {
      res.writeHead(code, { 'content-type': type, 'access-control-allow-origin': '*' });
      res.end(body);
    };
    let m;
    if (url.pathname === '/' && existsSync(join(dir, 'content', release.page_id))) {
      return send(200, readFileSync(join(dir, 'content', release.page_id)), 'text/html;charset=utf-8');
    }
    if (routes.includes('content') && (m = url.pathname.match(/^\/content\/([0-9a-f]{64}i\d+)$/))) {
      const f = join(dir, 'content', m[1]);
      if (!existsSync(f)) return send(404, 'not found', 'text/plain');
      hits.content++;
      const b = readFileSync(f);
      if (corrupt && b.length) b[b.length >> 1] ^= 0xff;
      return send(200, b, readFileSync(join(dir, 'mime', m[1]), 'utf8'));
    }
    if (routes.includes('rawtx') && (m = url.pathname.match(/^\/api\/tx\/([0-9a-f]{64})\/raw$/))) {
      const f = join(dir, 'tx', m[1] + '.hex');
      if (!existsSync(f)) return send(404, 'not found', 'text/plain');
      hits.rawtx++;
      return send(200, JSON.stringify({ txid: m[1], hex: readFileSync(f, 'utf8') }), 'application/json');
    }
    if (routes.includes('rest') && (m = url.pathname.match(/^\/rest\/tx\/([0-9a-f]{64})\.hex$/))) {
      const f = join(dir, 'tx', m[1] + '.hex');
      if (!existsSync(f)) return send(404, 'not found', 'text/plain');
      hits.rest++;
      return send(200, readFileSync(f, 'utf8') + '\n', 'text/plain');
    }
    send(404, 'not found', 'text/plain');
  });
  return new Promise((resolve) => server.listen(port, '127.0.0.1', () => {
    resolve({ server, release, hits, base: `http://127.0.0.1:${server.address().port}`, close: () => new Promise((r) => server.close(r)) });
  }));
}

if (process.argv[1] && process.argv[1].endsWith('mock_dogex.mjs')) {
  const s = await startMockDogex(process.argv[2] || 'build/mockchain', +(process.argv[3] || 8811));
  console.log(`mock dogex on ${s.base} (page at ${s.base}/ , manifest ${s.release.manifest_id})`);
}
