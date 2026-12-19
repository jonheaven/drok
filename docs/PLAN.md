# Drok: plan

A language model that lives on Dogecoin, installs itself from the chain in a browser, checks
every byte before it runs, and gives the same answer on every machine. Its home is drok.lol.

Prepared 13 December 2026 for Jon. Nothing has been inscribed, broadcast, pushed or posted.

---

## 1. What Brok actually did

Brok is the project behind tetsuo's post. What I could check, and where from:

| Claim | Status | Source |
|---|---|---|
| 65 Bitcoin inscriptions: canon texts, model weights, a spec, a C runner, training code, tests, and a page that loads everything from the chain and runs it in the browser | Stated on the project site | [brok.agenc.ag](https://brok.agenc.ag/) (a stored copy from before inscription; the live site would not load from here) |
| Funding by one fan-out transaction, then a commit and reveal per piece; the last two pieces are a manifest listing the SHA-256 of every piece, and the page | Stated on the project site | same |
| The page reads the chain through mempool.space, with blockstream.info as fallback | Stated on the project site | same |
| Makers: Tetsuo (Snowcra5h) and Boob Lazar | Stated on the project site | same |
| 15.7M parameters, a transformer they trained themselves on 631M FineWeb-Edu tokens | Reported by AGI Hunt | [AGI Hunt post](https://agihunt.info/en/p/1a26943d3ef1502a74f43afde98), [AGI Hunt event](https://agihunt.info/en/e/1a26944be7c7d4118cdd3e0acf7) |
| Pretrained on about 2.4 billion FineWeb-Edu tokens, then tuned on 14 Bitcoin and cypherpunk texts (the whitepaper, the Genesis message, the Cypherpunk Manifesto, Hashcash, b-money, Bit Gold and others); about 8.2 MB in 65 inscriptions | Reported by KuCoin and TokenPost (the token count conflicts with AGI Hunt's) | [KuCoin](https://www.kucoin.com/news/flash/ai-developer-mints-small-open-source-llm-on-bitcoin-community-converts-to-tradable-rune), [TokenPost](https://www.tokenpost.com/news/technology/74470) |
| The community etched a BROK rune and bridged it to a Solana token; tetsuo distanced himself from one BROK token on 16 December | Reported | same, and [Solana Compass](https://solanacompass.com/projects/tetsuo) |
| Brok v2: about 1B parameters (1,006,751,232), "almost done" on 18 December, also for Bitcoin | Reported by AGI Hunt from tetsuo's post | [AGI Hunt](https://agihunt.info/en/p/1a287e460a152cfefb8ec2cc305) |
| Tetsuo Wave: a 106M-parameter diffusion model that turns a text prompt into a stereo sound file that draws an animation on an oscilloscope; first said to be for Bitcoin, then for Solana, where it has only run on a local test network | Reported by AGI Hunt and Solana Compass | [AGI Hunt, 14 Dec](https://agihunt.info/en/p/1a272fd0f91ac0e86a194857935), [AGI Hunt, 16 Dec](https://agihunt.info/en/p/1a27e8ac184562906485a74514e) |
| All 65 inscriptions confirmed on 12 December 2026 | Reported by AGI Hunt | same |
| Total size "62.9 MB" | Doubtful: it conflicts with "roughly two blocks" of space and with 15.7M parameters at about 3–4 bits each (6–8 MB) | same |
| "Largest language model on Bitcoin that I know of… This post runs it" | Tetsuo's own words, seen only as a link title | [X post](https://x.com/tetsuoai/status/2131856775532228714) |
| Independent confirmation | Crypto Briefing calls it an unconfirmed proof of concept | [Crypto Briefing](https://cryptobriefing.com/developer-inscribes-ai-model-bitcoin-blockchain/) |

What I could not check: the X thread and its replies (X blocks automated reading), the code
itself, the exact architecture, the license on Brok's weights, and the inscription ids.

**Training cost.** Claims that Brok cost "half a million" to train don't fit its size. Training
takes about 6 × parameters × tokens operations: 15.7M parameters on 2.4B tokens is about
2.3 × 10^17, under an hour on one rented high-end GPU, so a few dollars. A 1B model on 20 to 100
billion tokens comes to a few hundred to about a thousand dollars of GPU time. These are my
estimates; tetsuo hasn't published costs. Karpathy's
[nanochat](https://github.com/karpathy/nanochat/discussions/1) trains a small chat model for
about $100, which fits.

**Takeaways for Drok.** Brok's core idea is sound and is what we copy: content-address every
piece, put the hashes in a manifest, and make the page the installer. Its weak spots are what we
improve: it depends on two public explorer APIs, it does not say that the page pins the
manifest's hash, it ships one small model, and it says nothing about getting the same answer on
different machines.

---

## 2. Which model Drok runs

Drok does not need a big training run. It takes an open model that is already trained and
adds a short tune on Drok's canon; only the small phone model is trained from scratch.

**Choice: SmolLM2-135M-Instruct**, from Hugging Face's SmolLM2 family.

| | |
|---|---|
| License | Apache 2.0 (weights and tokenizer), so it can be inscribed and shared forever |
| Pretraining | About 2 trillion tokens: FineWeb-Edu, DCLM, The Stack, and Hugging Face's own filtered sets |
| Instruction tuning | Supervised on smol-smoltalk, then preference-tuned (DPO) on UltraFeedback |
| Shape | 135M parameters, 30 layers, width 576, 9 query heads sharing 3 key/value heads, 49,152-token vocabulary, 8,192-token context (Drok uses 2,048) |
| Compared with Brok | About 8.6 times the parameters and about 3,000 times the training text |

Sources: the SmolLM2 model cards and config files on Hugging Face (read through stored copies;
this session can't reach huggingface.co).

Other options I checked:

| Option | Why not first |
|---|---|
| Karpathy's stories15M / 42M / 110M | MIT, but trained only on TinyStories (children's stories written by GPT-3.5 and GPT-4), and it uses Meta's Llama 2 tokenizer, whose license needs its own check and whose format Drok's runtimes don't read yet |
| Brok's own weights | License not seen; Bitcoin-specific |
| Train our own 15.7M model with a small tokenizer (Brok's approach) | Weaker than learning from SmolLM2; replaced by Drok Phone (section 4) |
| SmolLM2-360M or SmolLM2-1.7B (same family, Apache 2.0) | Bigger headline to match Brok v2, but about 190 MB (roughly 2,200 DOGE) or about 890 MB (roughly 10,300 DOGE) at 4-bit, scaled from the 135M measurement; 1.7B is slow in a browser until weights stay packed |

**The canon tune.** `model/train.py --init-hf` starts from SmolLM2's weights and trains a few
thousand steps on the canon mixed with general text, so Drok learns its canon and voice without
forgetting English. Tested end to end on a synthetic SmolLM2-shaped model; not yet run on the
real weights (section 9).

---

## 3. What Drok is

- **The models.** Llama-style decoder transformers (RMSNorm, RoPE, SwiGLU, grouped key/value
  heads), stored at 3 to 5 bits per weight with Huffman coding. One release can carry several.
- **The tokenizer.** SmolLM2's own byte-level BPE, converted to Drok's format and matched
  token for token.
- **The chat format.** SmolLM2-Instruct expects `<|im_start|>user … <|im_end|>` turns. The
  manifest stores each model's chat template as token ids, so the page, the C runner and the
  self-test all wrap questions the same way, with Drok's own system line.
- **The canon.** Texts Drok is tuned on and quotes, inscribed beside it.
- **The runtimes.** A browser runtime (`runtime/drok.js`) and a C runner (`runtime/c/drok.c`),
  both bit for bit identical to the Python reference.
- **The release.** Every file is cut into pieces of at most 32 KB, so each piece fits one
  inscription chain of at most 24 transactions (under Dogecoin's limit of 25 unconfirmed
  ancestors). Each model has a piece table; a manifest lists the shared files, each model and
  its table, and a Merkle root over every piece. A page inscription pins the manifest by id and
  SHA-256 and installs everything.

### How install works

1. You open the page inscription (at drok.lol, on doginals.lol, on dogex, or anywhere).
2. It fetches the manifest and checks it against the hash baked into the page, then reads each
   model's piece table and checks the Merkle root over the whole release.
3. It suggests a model for your device (memory and CPU cores), and you can pick another. Each
   choice shows its download size and who it suits.
4. It fetches the shared pieces and the chosen model's pieces from whichever source answers, and
   checks every hash. A wrong byte from any source is caught and that source is skipped.
5. It loads the runtime from the verified bytes, builds the model, and runs a test question
   whose exact answer is written in the manifest. If this device doesn't reproduce it bit for
   bit, Drok does not start.
6. You chat. Answers that quote the canon are highlighted with their source, and every answer
   gets an id, naming the release, the model and the settings, that anyone can recompute.

### Where Drok goes beyond Brok

| | Brok (as reported) | Drok |
|---|---|---|
| Model | Trained from scratch, 15.7M parameters; v2 about 1B | SmolLM2, trained on about 800 times more text, tuned on the canon; a size for every device in one release |
| Where bytes come from | mempool.space, blockstream.info | Any `/content` host (drok.lol, dogex, the page's own host), dogex raw transactions, or your own Dogecoin Core node with no indexer |
| Trust in those sources | Hash check per piece | Page pins the manifest by id and hash; piece, file and Merkle checks; lying sources skipped (built and tested) |
| Same answer everywhere | Not claimed | Bit-exact in Python, browser JS and C (built and tested) |
| Proof an answer is real | None | Answer id over release, model, prompt, settings and output, recomputable by anyone (built and tested) |
| Self-check after install | Not mentioned | Golden question with its exact answer in the manifest (built and tested) |
| Where people use it | One page | drok.lol, an "Ask Drok" tab in wow, a doginals.lol page (planned) |
| On-chain art | Tetsuo Wave: oscilloscope art, not yet on chain | Idea: Drok Imagine, a small image model inscribed beside Drok; art made in the browser and inscribed as a Doginal with an answer id proving the on-chain model made it (not started) |

---

## 4. The lineup, size and cost

Jon chose all three (19 December 2026): Drok, Drok Lite and Drok Phone. The page suggests one for
the device and people can pick another. Shared files (canon, runtimes, spec, training code) and
the tokenizer are inscribed once for all three.

- **Drok:** SmolLM2-135M-Instruct tuned on the canon, 4-bit. The default on laptops and desktops.
- **Drok Lite:** the same model at 3-bit: a smaller download, slightly rougher answers.
- **Drok Phone:** 18.5M parameters, trained from scratch in SmolLM2's layout (8 layers, width
  256, 4 query heads sharing 2 key/value heads) while learning from Drok's own outputs. It uses
  the same tokenizer and chat format, so it adds no tokenizer and answers in the same style. The
  default on phones and tablets.

Sizes measured by writing SmolLM2-135M-shaped weights in Drok's real format; fees priced piece by
piece with a port of command.dog's own estimator at the stack's floor of 0.01 DOGE per kB.
Real weights may come out a few percent larger or smaller after Huffman coding.

| Piece of the release | Size | Inscriptions | Transactions | Fees (DOGE) |
|---|---|---|---|---|
| **Drok, 4-bit** (5-bit embedding; 4.15 bits per weight overall) | 69.8 MB | 2,131 | 49,006 | 809.3 |
| **Drok Lite, 3-bit** (4-bit embedding; 3.23 bits per weight overall) | 54.3 MB | 1,659 | 38,145 | 629.9 |
| **Drok Phone, 4-bit** (4-bit embedding) | 9.1 MB | 279 | 6,399 | 105.7 |
| Tokenizer (shared) | about 0.9 MB | 28 | 632 | about 10.4 |
| Shared files: canon, runtimes, spec, code | about 0.15 MB | 17 | about 300 | about 1.7 |
| Piece tables (one per model) | about 0.69 MB | 22 | about 520 | about 8.0 |
| Manifest and page | about 0.05 MB | 2 | about 40 | about 0.6 |
| **All three** | **about 135 MB** | **about 4,140** | **about 95,100** | **about 1,566** |

The phone model's size was measured on random weights in its real shape. Without it, the two
SmolLM2 sizes come to about 126 MB and about 1,460 DOGE.

Notes:
- I did not look up the DOGE price, so these are in DOGE only.
- These are fees only. command.dog also needs enough DOGE on hand to fund each chain.
- About 95,100 transactions is a lot of chained mempool traffic. command.dog should run chains a
  batch at a time and wait for confirmations between batches; phase 1 is about 4,115 items, so
  it splits into three command.dog jobs of up to 2,000.
- command.dog's quote for its P2SH mode undercounts real transaction size by about a third. Its
  default `p2pkh_core` mode, which the job files here use, is estimated correctly.

**Speed and memory** (measured in Node with the same runtime, SmolLM2-135M shape): about 6
tokens a second on this cloud machine, and about 1.2 seconds to build the model once the pieces
are downloaded. In a browser the model takes about 540 MB of memory as unpacked weights, plus
about 190 MB for a full 2,048-token context. That is fine on laptops and desktops; on phones it
is doubtful, which is why a small phone model is worth considering. Keeping weights packed in
memory would cut this to well under 100 MB, at some cost in speed (section 9).

Drok Phone, measured the same way: about 42 tokens a second on this machine and under half a
second to build, with about 74 MB of weights and about 34 MB for a full context in a browser.
Phones are slower than this machine, but it is light enough for them.

### Why we don't need a big training run

Hugging Face already paid for SmolLM2's pretraining (about 2 trillion tokens, roughly 800 times
what Brok v0.1 saw) and released the weights under Apache 2.0. Drok only adds a short canon
tune, and Drok Phone is small. Estimates for one rented high-end GPU, not measured:

- Canon tune of Drok (1,000 steps of 16 rows of 1,024 tokens): well under an hour.
- Drok Phone (15,000 steps of 64 rows of 1,024 tokens, about 1 billion tokens, with Drok
  running alongside as its teacher): a few hours.
- Together, tens of dollars of rented GPU time, or a night on a gaming PC with 16 GB of video
  memory.

---

## 5. The canon

The canon is what makes Drok Dogecoin's model rather than a generic one. Proposal:

1. Dogecoin's own history: the original announcement, the "Do only good everyday" ethos, the
   community's founding stories.
2. How Dogecoin and Doginals work, written plainly (our own text, so we own the license).
3. Drok's own rules and spec (already drafted for the test canon).
4. Public-domain classics with a dog or a coin in them, for range.

Each text needs a license we can inscribe forever. Our own writing and public-domain texts are
safe; anything else needs permission first. The texts in `canon/fixture/` are placeholders I
wrote for tests only.

---

## 6. How it plugs into your stack

**drok.lol.** The model takes the main domain and the Drok name. The Grok Imagine collection
tool moves to imagine.drok.lol. Since nobody else uses it yet, no redirects are needed.
drok.lol's root serves the inscribed page byte for byte, with `/content` passed through to dogex,
so the page works there exactly as it does on chain. The loader already lists
`https://drok.lol` as a source. The steps are in `docs/DROK_LOL_SPLIT.md`.

**dogex (indexer).** Already has what Drok needs: `GET /content/{id}` with permissive CORS and
immutable caching, `GET /api/tx/{txid}/raw`, and an envelope parser that reads both inscription
layouts Drok can be written in. No change is required. Nice to have: a `/r/drok/{manifest}`
route that returns the manifest plus the status of every piece.

**command.dog (backend).** `package/pack.py` writes ready `POST /v1/inscribe-jobs` bodies for
phase 1 (all pieces, split into jobs of 2,000), and `package/finalize.py` writes phase 2 (piece
tables), phase 3 (manifest) and phase 4 (page) once the earlier ids exist. Uses the default
`p2pkh_core` mode and the `ord` marker. Suggested fix: the P2SH quote heuristic. With the NFT
tool moving, its `/v1/drok` routes could become `/v1/imagine` (see the split plan).

**wow (wallet).** An "Ask Drok" tab: import `loader.js` from its inscription, install once,
keep pieces in the browser cache, chat offline. Later, wow can sign and inscribe attestations
("I verified this release", "this answer came from Drok").

**doginals.lol (dApp).** A `/drok` page that frames the page inscription, shows every piece with
its id, and has a "verify the release" button that recomputes the Merkle root live.

---

## 7. Release steps

1. **Canon.** Pick and license the texts (decision 2).
2. **Build the three models** on a machine with an NVIDIA GPU (16 GB of video memory; with 8 to
   12 GB add `--small-gpu`). Jon's laptop GPU is too small, so the plan is a rented cloud GPU;
   the browser-only steps are in `docs/CLOUD_BUILD.md`. One command does every step, and works
   on Windows:
   ```
   pip install torch numpy safetensors huggingface_hub datasets tokenizers
   python tools/build_models.py --work build/v1 --canon "canon/*.txt"
   ```
   It downloads SmolLM2-135M-Instruct, converts its tokenizer, prepares about 600M tokens of
   FineWeb-Edu text and 200,000 smol-smoltalk chats, tunes Drok, exports Drok and Drok Lite,
   trains and exports Drok Phone, and packs phase 1 into `build/v1/release/`. Each step can be
   rerun alone with `--only`, or resumed with `--from`; `--dry-run` prints the commands.
   The data step first checks that Hugging Face's own tokenizer and Drok's give the same ids.
   I couldn't check the training datasets' licenses from here; they are used only for training
   and are not inscribed.
3. **Check quality.** Ask each model a set of Dogecoin and canon questions; compare 4-bit, 3-bit
   and phone answers.
4. **Test locally.** `sh tests/run_all.sh`, then serve a mock chain of the real release with
   `node tests/mock_dogex.mjs` and try the page in a browser on a computer and a phone.
5. **Inscribe phase 1** through command.dog (needs your yes and funding).
6. **Finalize.** `finalize.py tables`, inscribe; `finalize.py manifest`, inscribe;
   `finalize.py page`, inscribe.
7. **Verify on mainnet.** `node tools/drok-install.mjs --manifest <id> --sha256 <hash>`.
8. **Launch.** drok.lol, the doginals.lol page, the wow tab, an announcement (each needs your yes).

---

## 8. What's built and tested

All in `/mnt/project-files/drok/`:

- Open-model converter (`model/convert_hf.py`): reads Hugging Face safetensors (float32,
  float16, bfloat16, single or sharded) and SmolLM2's tokenizer, and refuses anything it can't
  reproduce exactly.
- Model, training with `--init-hf`, exporter, weight format, Python reference; grouped
  key/value heads, both RoPE layouts, untied output heads, chat templates.
- Training on chat conversations (loss on the assistant's words only), mixing general text,
  canon and chat by weight, learning from a teacher model, gradient accumulation and saved
  partial checkpoints; the Drok Phone preset.
- Data preparation (`model/prep_data.py`) and the one-command build (`tools/build_models.py`).
- Browser runtime and C runner, bit-exact with the reference.
- Packer for several models with shared files and tokenizers, piece tables, manifest, page,
  command.dog job files, fee estimator.
- Chain loader: release opening, device-based model suggestion, per-model install, hash checks,
  Merkle root, raw-transaction rebuild for both inscription layouts, Dogecoin Core REST, browser
  cache. Canon retrieval and citation marking, the page with a model picker, and a command-line
  installer.
- Mock chain generator (never broadcast) and mock dogex server.

Tests (`sh tests/run_all.sh`), 111 checks, all passing:
- Tokenizer and weight format round trips; both inscription layouts rebuilt from raw
  transactions at sizes from 1 byte to 32 KB.
- Python, JavaScript and C give the same tokens and logits hash on five settings each (one with
  a chat template) for five test models, including SmolLM2-shaped and phone-shaped ones.
- The converted tokenizer matches the GPT-2 split rules on 5,014 strings and a plain Hugging
  Face-style BPE; the converted model matches an independent Hugging Face-style forward pass to
  about 3 parts in 10^15; a canon tune from it runs and lowers the loss.
- Chat rows learn only the assistant's words and match the release's chat template token for
  token; the open model tunes on canon and chat together; a phone-shaped model trains from
  scratch while learning from it, and exports.
- The build script runs end to end on a synthetic SmolLM2-shaped model and packs Drok, Drok Lite
  and Drok Phone with one shared tokenizer and no local file paths in the weights.
- A mock release of five models installed through `/content`, through raw
  transactions, through Core REST only, with a lying mirror (caught and skipped), with a lying
  mirror alone (refused) and with a wrong manifest hash (refused). Each model downloads only its
  own weights and passes its self-test; answer ids name the model; phones are offered the
  smallest download.

---

## 9. What's left

- Run `tools/build_models.py` for real (needs a GPU and Hugging Face downloads, which this
  session can't reach), then measure quality for all three models.
- Write and license the real canon.
- Try the page in a real browser. I ran the same loader and runtime in Node, but couldn't run a
  headless browser here.
- Keep weights packed in memory, for phones.
- Inscribe the four phases and verify on mainnet.
- Split drok.lol (docs/DROK_LOL_SPLIT.md), build the wow tab and the doginals.lol page.
- Attestations and the OP_RETURN anchor (specified in SPEC section 10, not built).

---

## 10. Decisions for Jon

Decided: all three models (Drok, Drok Lite, Drok Phone), 19 December 2026.

1. **Where the models get built.** Your own PC with an NVIDIA GPU, or a rented cloud GPU (tens of
   dollars, your account). This session has no GPU and can't reach Hugging Face.
2. **Canon.** Which texts, and confirm we only use our own or public-domain writing.
3. **License.** MIT for code is what the files say now; SmolLM2's weights stay Apache 2.0 and the
   canon needs a choice.
4. **GitHub.** Where the code goes (new repo or inside an existing one). Nothing is pushed yet.
5. **Inscribing.** When you're ready, and from which wallet or command.dog account.

---

## 11. Risks

- **Quality.** SmolLM2-135M answers simple questions and chats; it is not a large assistant,
  and 3-bit loses some quality (to be measured on the real weights).
- **Phones.** Drok needs about 700 MB of memory, so phones get Drok Phone; how well an 18.5M
  model answers is to be measured.
- **Mempool limits.** Each piece is kept under 24 chained transactions; about 95,100
  transactions in total need batching.
- **Name confusion** with Brok, and during the move of the NFT tool to imagine.drok.lol.
- **Brok facts** come from the project site and news sites; X could not be read from here.
- **Competition.** Brok v2 is about 1B parameters. Matching that on Dogecoin means SmolLM2-1.7B
  (roughly 10,300 DOGE) or a mid step with SmolLM2-360M (roughly 2,200 DOGE).
