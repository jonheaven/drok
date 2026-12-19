# Splitting drok.lol: the model at the root, the NFT tool at imagine.drok.lol

Prepared 13 December 2026. Nothing here has been pushed, deployed, or changed in DNS or hosting.
Jon said the collection tool has no users yet, so no redirects or migration notices are needed.

## What ends up where

| Address | What it serves | Code |
|---|---|---|
| `drok.lol` | The inscribed Drok page, byte for byte, plus the spec, plan and command-line installer. `/content/*` and `/api/tx/*/raw` pass through to dogex, so the page's own-host source works here. | `drok/site/` (this folder): `sh site/build.sh build/release` writes `site/public/`; `site/vercel.json` holds the pass-through rules |
| `imagine.drok.lol` | The Grok Imagine collective collection tool, unchanged apart from its domain | `jonheaven/drok.lol`: the Vite app in `frontend/`, the Python service in `backend/` and `drokimagine/` |

The page at the root is the same file as the page inscription. It still checks every byte by
hash, so the site is a convenience and not a trust point.

## Hosting

1. Make a new Vercel project for the model site with `drok/site` as its root and
   `outputDirectory: public`. Point `drok.lol` at it.
2. Keep the existing Vercel project for the collection tool and give it the domain
   `imagine.drok.lol` in place of `drok.lol`. Its `vercel.json` needs no change.
3. DNS: a CNAME for `imagine` to Vercel. The apex stays on Vercel and moves to the new project.

## Domain changes in jonheaven/drok.lol

Every file that names the domain, found by searching the repo at commit `82553d2`:

- Site address used to build links (change to `https://imagine.drok.lol`):
  `frontend/src/lib/seo.ts` (`SITE_ORIGIN`), `frontend/src/lib/share-x.ts` (`SITE`),
  `frontend/src/lib/drok-backend-health.ts` (fallback origin), and the canonical link in
  `frontend/index.html`.
- Descriptions and prompts that say "drok.lol" in words: `frontend/index.html` (description and
  keywords), `seo.ts`, `frontend/src/pages/CollectiveProjectPage.tsx`,
  `frontend/src/content/founder-catalog.ts`, `collections/founder_catalog.json`,
  `backend/propose_engine.py` (the prompt Grok gets), `backend/seed_founder_collections.py`.
- `frontend/src/lib/project-api.ts` sends `source: 'drok.lol'` with each project. It is a data
  tag, so check what the backend does with it before changing it; leaving it is harmless.
- Public files: `frontend/public/robots.txt`, `sitemap.xml`, `llms.txt`, `llms-full.txt`,
  `.well-known/llms.txt`, `humans.txt`.
- Docs: `frontend/README.md`, `docs/ARCHITECTURE.md`, `docs/developer_guide.md`, `docs/FORGE.md`,
  `docs/audit.md`.

`frontend/src/shims/next-navigation.ts` only mentions the name in a comment.

The collection tool also calls itself "Ðrok". With the model taking the Drok name, a name such
as "Ðrok Imagine" keeps the family tie without the clash. That's Jon's call; it is a text change
in the same files.

## Signed-message prefixes (change both sides together)

Wallets sign these lines, and the backend checks them, so the frontend and backend must change
in the same deploy or signatures will fail:

| Prefix now | Suggested | Frontend | Backend |
|---|---|---|---|
| `drok.lol fund v1` | `imagine.drok.lol fund v1` | `frontend/src/lib/funding-api.ts` | `backend/doge_message.py` |
| `drok.lol slot QA v1` | `imagine.drok.lol slot QA v1` | `frontend/src/lib/slot-qa-api.ts` | `backend/slot_qa.py` |

Since nobody has signed with the old prefixes yet, the backend doesn't need to accept both.

## command.dog API namespace (optional)

The collection tool's API lives at `https://api.command.dog/v1/drok/*` (see
`frontend/.env.production`, `VITE_DROK_API_BASE`). With the Drok name moving to the model,
renaming the route group to `/v1/imagine/*` avoids confusion later. That touches the route
registration in `command.dog/api`, the proxy to the Python service, `VITE_DROK_API_BASE` and
`VITE_DROK_CDN_BASE`, and the `/v1/drok/files/...` image paths. It can wait; nothing breaks if
it stays.

## Order

1. Change the domain and prefixes in `jonheaven/drok.lol` on a branch; deploy it to
   `imagine.drok.lol` and check funding and slot QA signatures end to end.
2. Build the model site from a real release (`site/build.sh`), deploy it to a new project, then
   move the apex.
3. Optional: rename the API namespace.

Each push, deploy and DNS change waits for Jon's yes.
