# Drok specification, version 1

Status: draft for review. Everything in this document is normative unless marked as a note.
The reference implementations are `model/*.py` (Python), `runtime/drok.js` (JavaScript) and
`runtime/c/drok.c` (C). Where this text and the Python reference disagree, the Python
reference wins and this text is a bug.

Changes in this draft: several models per release with piece tables (sections 2, 8), grouped
key/value heads, the half RoPE layout and untied output heads (4), tokenizer version 2 for
converted open models (5.4), chat templates and the model key in answer ids (7.5, 7.6), and
four inscription phases (8.4).

The key words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

## 1. What Drok is

Drok is a release: one or more small decoder-only language models plus the texts they were
tuned on, the code that runs them and the code that trained them, all stored as Doginal
inscriptions on Dogecoin. Files every model uses are inscribed once. Each model has a piece
table naming its tokenizer and weight pieces. One manifest inscription names the shared pieces,
every model and its table, and a Merkle root over every piece. One page inscription pins the
manifest, lets the reader pick a model, and installs it in a browser from the chain.

A conforming runtime, given the same weights, tokenizer, prompt, seed, temperature and top-k,
MUST produce exactly the same token ids as the reference. This is what lets anyone check an
answer someone else got (section 7.6).

## 2. Release layout

| path in release        | role        | content                                        |
|------------------------|-------------|------------------------------------------------|
| `canon/*.txt`          | canon       | UTF-8 texts the models were tuned on and cite  |
| `tokenizers/<V>-<h>.bin` | tokenizer | section 5; `V` is the vocabulary size and `h` the first 12 hex digits of its SHA-256, so models that share a tokenizer share the file |
| `models/<key>.drokw`   | weights     | section 6, one per model                       |
| `runtime/drok.js`      | runtime     | ES module, the browser runtime                 |
| `web/loader.js`        | loader      | ES module, section 9                           |
| `web/canon.js`         | canon-tools | ES module, retrieval and citation marking      |
| `runtime/c/drok.c`     | c-runner    | C99 runner, same output as the browser         |
| `model/*.py`           | training    | tokenizer, model, training, conversion, export, reference |
| `docs/SPEC.md`         | spec        | this document                                  |

Each file is cut into pieces of at most `P` bytes (section 8.1). Each piece is one inscription.
Tokenizer and weight files are listed in their model's piece table (section 8.2); every other
file is listed in the manifest.

## 3. Inscription format

Drok uses classic scriptSig Doginals, the layouts dogex reads (`src/indexer/envelope.rs`).
Two writers produce them, and a loader MUST accept both:

- **command.dog `p2pkh_core`** (the default inscribe mode, `api/src/inscribe_jobs/wallet_chain.rs`):
  content in 240-byte chunks, 6 chunks per transaction. The first transaction's scriptSig starts
  `push("ord") push(u16 LE transaction count) push(mime)`. Every transaction then carries
  `(count, chunk)` pairs, where `count` is the number of chunks still to come (encoded as OP_0,
  OP_1..OP_16, or a 1- or 2-byte little-endian push), followed by the signature and public key.
  Each transaction spends output 0 of the one before it.
- **doginals.js P2SH**: the script `push("ord") push_num(n_chunks) push(mime) (push_num(countdown) push(chunk))*`
  spread over a chain of P2SH spends of up to 1500 bytes of pushes each, each followed by a
  signature push and the redeem script push, after one commit transaction.

In both, the inscription id is the txid of the last transaction followed by `i0`.

Drok pieces MUST use marker `ord` (dogex also reads `dog`). Pieces SHOULD NOT carry a
content-encoding tag in version 1 (note: Brotli for text is a candidate for version 2;
dogex already serves tag 9 as `Content-Encoding`).

Rebuilding an inscription from raw transactions (used by section 9.3):

1. Start at the reveal txid. Fetch its raw bytes and check that the double SHA-256 of the raw
   bytes, byte-reversed, equals the txid. A mismatch MUST abort.
2. Parse input 0's scriptSig as pushes (OP_0, direct pushes 1–75, PUSHDATA1/2/4, OP_1..OP_16).
   Any other opcode MUST abort. Drop the last two pushes (signature and public key, or signature and redeem script).
3. If the first remaining push is `ord` or `dog`, stop. Otherwise move to input 0's previous
   txid and repeat.
4. Concatenate the pushes in chain order (earliest first). Push 1 is a count whose meaning
   differs between the two writers and MUST be ignored; push 2 is the MIME type. Then read (countdown, chunk) pairs; countdowns MUST strictly decrease by 1.
   Stop after countdown 0. The content is the concatenation of the chunks.

## 4. Model

Decoder-only transformer. All matrices are stored as `[out, in]` and have no bias.

- Embedding `embed[V, d]`. The output projection is `lm_head[V, d]` if that tensor is
  present, otherwise `embed` (tied).
- `n_layers` blocks, each: `x += Wo · Attn(RoPE(Wq·h), RoPE(Wk·h), Wv·h)` with
  `h = RMSNorm(x)`; then `x += W2 · (SiLU(W1·h) ⊙ (W3·h))` with `h = RMSNorm(x)`.
- Final `RMSNorm`, then logits `= head · h`.
- Causal attention with `H = n_heads` query heads and `KV = n_kv_heads` key/value heads, each
  of width `hd = head_dim`. `H` MUST be a multiple of `KV`; query head `h` reads key/value head
  `floor(h / (H / KV))`. `Wq` is `[H·hd, d]`, `Wk` and `Wv` are `[KV·hd, d]`, `Wo` is `[d, H·hd]`.
- RoPE rotates pairs within each head. `rope_style` `"interleaved"` pairs `(2j, 2j+1)`;
  `"half"` pairs `(j, j + hd/2)` (the Hugging Face Llama layout). Frequency
  `inv[j] = exp(-(2j / hd) · ln_base)` for `j < hd/2`.
- RMSNorm: `r = 1 / sqrt(mean(x²) + eps)`, output `(x · r) · w`.

Config keys (stored in the weights header, section 6): `vocab_size`, `d_model`, `n_layers`,
`n_heads`, `ffn_hidden`, `ctx_len`, `rope_base`, `norm_eps`; optional `n_kv_heads` (default
`n_heads`), `head_dim` (default `d / n_heads`), `rope_style` (default `"interleaved"`),
`rope_ln_base` (default: section 7.4) and `source` (a free-text note of where the weights came
from, such as an open model's name and license).

Parameter count: `V·d + L·(2d + d·H·hd + 2·d·KV·hd + H·hd·d + 3d·F) + d`, plus `V·d` if
`lm_head` is present.

Note: `model/convert_hf.py` maps a Hugging Face `LlamaForCausalLM` (no biases, no RoPE scaling,
SiLU) onto this model; SmolLM2 uses `rope_style "half"`, `n_kv_heads` 3 of 9 and tied
embeddings.

## 5. Tokenizer

Two versions exist. Every tokenizer has a `bos` id (fed before the prompt when no chat
template is used, section 7.5) and an `eos` id (generation stops there).

Version 1 is Drok's own byte-level BPE. Ids 0–255 are bytes. Id `256 + r` is merge `r`. The id
after the last merge is `<|eot|>`; `vocab_size = 256 + merges + 1`; `bos = eos = <|eot|>`.

### 5.1 Pre-tokenizer, version 1

Byte classes: space (0x20) is S; 0x09–0x0D are W; `0`–`9` are D; `A`–`Z`, `a`–`z` and every
byte ≥ 0x80 are L; everything else is P. L, D and P are word classes.

Scan left to right. At position `i`:
- If the byte is a space and the next byte is in a word class, the chunk starts at the space
  and takes its class from the next byte; move past the space.
- If the class is a word class, extend while the class is the same.
- Otherwise extend over S and W bytes, stopping before a space that is followed by a word-class
  byte (unless that space is the chunk's first byte).

### 5.2 Encoding a chunk, version 1

Start from the chunk's bytes as ids. Repeatedly find the adjacent pair with the lowest merge
rank; if none, stop. Replace every non-overlapping occurrence of that pair, scanning left to
right, by its merge id.

### 5.3 File format, version 1

```
"DTOK"  u16 version=1  u32 n_merges  (u16 left, u16 right) × n_merges
```
All integers little-endian.

### 5.4 Version 2: converted open-model tokenizers

Version 2 holds a GPT-2-style byte-level BPE converted from a Hugging Face `tokenizer.json`
(`model/convert_hf.py tokenizer`, which refuses any tokenizer whose normalizer or
pre-tokenizer it does not reproduce exactly).

```
"DTOK"  u16 version=2  u8 pretok=1  u32 vocab_size  u32 bos  u32 eos
u32 base_id[256]                              id of each single byte
u32 n_merges  (u32 a, u32 b, u32 result) × n_merges     rank = index
vocab_size × (u8 flags, u16 len, bytes[len])  flags bit 0: special
u32 n_ranges  (u32 lo, u32 hi, u8 class) × n_ranges     class 1 letter, 2 number, 3 space
```

Pre-tokenizer `pretok 1` (SmolLM2's): work on Unicode code points of the UTF-8 text. First every
code point of class number is its own piece. Then split each remaining run by the GPT-2 rule
`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`, where letter,
number and space mean the classes in the range table (space is Unicode White_Space) and
everything outside the table is "other". The contractions match ASCII lowercase only.

Encoding a piece: map its bytes to `base_id`, then repeatedly merge the adjacent pair with the
lowest rank (if a pair appears more than once in the merge list, the lowest rank wins) into its
`result`, left to right, until no pair has a rank. Special tokens are never produced from text;
they enter only through chat templates (section 7.5). Decoding concatenates the bytes of every
non-special token.

## 6. Weights

### 6.1 Quantization

Every 2-D tensor is quantized in groups along its rows. The group size `g` is the largest of
64, 32, 16, 8 that divides the row length. For `b` bits, `q ∈ [-2^(b-1), 2^(b-1)-1]`. Each
group has one float16 scale `s`; the writer picks `s` from the grid
`amax · f / qmax`, `f ∈ {0.55, 0.575, …, 1.0}` by least squared error (note: the writer's
choice is not normative; only the layout and the dequantization are). The dequantized value
is `float32(q) · float32(s)`, computed in float32, which is exact.

1-D tensors (the norms) are stored as raw float32.

### 6.2 File format (`.drokw`)

```
"DRKW"  u16 version=1  u32 config_len  config_json[config_len]  u32 n_tensors
per tensor:
  u8 name_len  name  u8 kind  u8 ndim  u32 dims[ndim]
  kind 0 (f32):   f32 data[prod(dims)]
  kind 1 (quant): u8 bits  u16 group  u32 n_groups  f16 scales[n_groups]
                  u16 nsym  u8 code_len[nsym]  u32 n_bits  bitstream[ceil(n_bits/8)]
```
`config_json` is compact UTF-8 JSON with sorted keys. Tensors appear in canonical order:
`embed`, then for each layer `i`: `layers.i.attn_norm, wq, wk, wv, wo, ffn_norm, w1, w3, w2`,
then `norm`, then `lm_head` if the output projection is untied. No bytes may follow the last
tensor.

### 6.3 Entropy coding

Symbols are `q + 2^(b-1)`, so `nsym = 2^b`. Codes are canonical Huffman: sort symbols with
nonzero length by (length, symbol); the first gets code 0; each next code is
`(previous + 1) << (len - previous_len)`. Code lengths are at most 24. The bitstream is the
codes of all values in row-major order, most significant bit first.

## 7. Deterministic inference

### 7.1 Number format

All activations, the KV cache and every intermediate value are IEEE-754 binary64. Weights
are dequantized to float32 and widened to binary64 when used. Implementations MUST NOT use
fused multiply-add or reassociate sums (C: `-ffp-contract=off`, no `-ffast-math`).

### 7.2 Operation order

- Dot products and matrix-vector products accumulate from `0.0` in ascending input index.
- RMSNorm sums squares in ascending index; `r = 1.0 / sqrt(ss / n + eps)` with IEEE `sqrt`.
- Attention for head `h` at position `p`: scores `s_t = (Σ_e q_e·k_{t,e}) · (1/sqrt(head_dim))`
  for `t = 0..p`; `m = max s_t` scanning in order; `e_t = det_exp(s_t - m)`; `z = Σ e_t` in
  order; output `o_e = Σ_t (e_t / z) · v_{t,e}` in ascending `t`.
- SwiGLU: `a = (g / (1 + det_exp(-g))) · u`.
- Residual adds are elementwise.

### 7.3 `det_exp`

Clamp `x` to at most 709; return 0 below -745. `k = rint(x · INV_LN2)` with halves rounded away
from zero; `r = (x - k·LN2_HI) - k·LN2_LO`; `p` is the degree-13 Taylor polynomial of `e^r` in
Horner form (coefficients `1/13!` down to `1`); result `p · 2^k` using an exact power-of-two
table, with `(p · 2^(k+200)) · 2^-200` when `k < -1000`, and 0 when `k < -1074`. The constants
are those in `model/detmath.py`.

### 7.4 `det_sincos` and RoPE

`k = rint(x · INV_PIO2)`, `r = (x - k·PIO2_HI) - k·PIO2_LO`, quadrant `k mod 4`, and the
polynomials `_sin_poly` (to `r^15`) and `_cos_poly` (to `r^16`) in `model/detmath.py`.
`inv[j] = det_exp(-(2j / head_dim) · ln_base)`. `ln_base` is the config's `rope_ln_base` when
present (a binary64 value written by the converter, so no runtime computes a logarithm),
otherwise `9.21034037197618236` (`ln 10000`) when `rope_base` is 10000. The angle at position
`p` is `float(p) · inv[j]`. Rotation of the pair `(a, b)` chosen by `rope_style` (section 4):
`(a, b) → (a·c - b·s, a·s + b·c)`.

### 7.5 Sampling

- Input: if the model has a chat template (section 8.2, `chat`), the ids are
  `chat.pre ‖ encode(prompt) ‖ chat.post`; otherwise `bos ‖ encode(prompt)`. A conforming
  runtime MUST use exactly the manifest's ids and MUST NOT build its own template.
- `temp ≤ 0`: greedy argmax, first index on ties.
- Otherwise `z_i = logit_i / temp` with `temp = temp_milli / 1000`; order indices by
  `(-z_i, i)`; keep the first `top_k` if `0 < top_k < V`; `e = det_exp(z - z_max)` in that
  order; `target = u · Σe` with `u` from the PRNG; return the first index whose running sum
  exceeds `target`, or the last kept index.
- PRNG: xorshift32 (`x ^= x<<13; x ^= x>>17; x ^= x<<5`, 32-bit), seed 0 replaced by
  `0x9E3779B9`, `u = (x >> 8) · 2^-24`.
- Generation stops at `eos` (not included in the output), at `max_new` tokens, or at `ctx_len`
  positions.

### 7.6 Answer ids (transcripts)

The first-logits hash is the SHA-256 of the logits after the prompt, as little-endian binary64.

A transcript id names one answer:
```
sha256(UTF-8(JSON {"k":top_k,"m":manifest_id,"o":[ids],"p":prompt,"s":seed,"t":temp_milli,"w":model_key}))
```
JSON with sorted keys, no spaces, non-ASCII characters written as themselves. `prompt` is the
text the model was given (including any canon passages the page added), before the chat
template. `model_key` is the model's `key` in the manifest. Anyone holding the release can
recompute an answer from these fields and check its id.

## 8. Packaging

### 8.1 Piece size

A piece is at most `P = 32,768` bytes. At that size one piece needs at most 24 transactions
in a chain, under Dogecoin Core's default limit of 25 unconfirmed ancestors, so each piece can
be inscribed without waiting for a confirmation. `package/doginals.py max_piece_bytes()`
computes the exact limit (32,920 bytes for `application/octet-stream`).

A file of at most `P` bytes is one piece inscribed with the file's own MIME type, so it can be
opened directly through `/content/<id>`. Larger files are cut into `P`-byte pieces with MIME
`application/octet-stream`.

### 8.2 Manifest and piece tables

A file entry is
`{"path", "role", "mime", "size", "sha256", "pieces": [{"id": "<txid>i<n>", "size", "sha256"}]}`.

A **piece table** is one per model, compact UTF-8 JSON with sorted keys:
`{"p": "drok-table", "v": 1, "model": <key>, "files": [<tokenizer entry>, <weights entry>]}`.
A table of at most `P` bytes is one inscription with MIME `application/json`; a larger one is
cut into `P`-byte pieces with MIME `application/octet-stream`.

The **manifest** is one inscription, MIME `application/json`, compact UTF-8 JSON with sorted keys:

```json
{
  "p": "drok", "v": 1, "name": "...", "version": "1.0.0", "license": "...", "home": "https://drok.lol",
  "entry": {"runtime": "runtime/drok.js", "loader": "web/loader.js", "canon_tools": "web/canon.js",
            "c_runner": "runtime/c/drok.c", "cli": "tools/drok-install.mjs", "spec": "docs/SPEC.md"},
  "canon": [{"path": "canon/...", "title": "...", "size": 0, "sha256": "..."}],
  "files": [<file entry>, ...],
  "models": [{
    "key": "drok-q4", "label": "Drok, 4-bit", "guidance": "who it suits",
    "params": 0, "bits_per_param": 0.0, "config": { ... }, "download_bytes": 0,
    "tokenizer": "tokenizers/...", "weights": "models/drok-q4.drokw",
    "table": {"size": 0, "sha256": "...", "pieces": [{"id": "...", "size": 0, "sha256": "..."}]},
    "chat": {"template": "...{prompt}...", "pre": [ids], "post": [ids]},
    "golden": {"prompt": "...", "seed": 42, "temp_milli": 0, "top_k": 0, "max_new": 16,
               "ids": [ ... ], "first_logits_sha256": "..."}
  }],
  "default_model": "drok-q4",
  "piece_count": 0, "merkle_root": "...", "supersedes": null
}
```

- `files` holds the shared files only. Each model's tokenizer and weights are found in its
  table, by the paths in `tokenizer` and `weights`.
- `download_bytes` is the shared files plus that model's tokenizer and weights.
- `chat` is optional. `template` is for people to read; `pre` and `post` are what runtimes use
  (section 7.5). `package/pack.py` builds them by replacing special-token names in the template
  with their ids and encoding the text between them.
- `golden` is run with the model's `chat`, if any.
- `supersedes` is the manifest id of the release this one replaces, or null.

### 8.3 Merkle root

Leaves are the raw 32-byte SHA-256 of every piece in this order: the pieces of each shared file
in manifest order; then for each model in manifest order, the pieces of its table, then the
pieces of each file in its table in table order. A file shared by two models (a tokenizer) is
listed in both tables and so appears twice. A parent is `SHA-256(left ‖ right)`; a level with
an odd count pairs its last node with itself. The root of one leaf is that leaf. `piece_count`
is the number of leaves. The Merkle root is a single 32-byte name for the whole release, small
enough to anchor in an `OP_RETURN` (section 10).

### 8.4 Inscription phases

1. Phase 1: every piece of every file (`package/pack.py`), each file once. Order does not
   matter. command.dog takes up to 2,000 items per job, so large releases have several jobs.
2. Phase 2: the piece tables, built from phase 1's ids (`package/finalize.py tables`).
3. Phase 3: the manifest, built from the ids of phases 1 and 2 (`package/finalize.py manifest`).
4. Phase 4: the page, which embeds the manifest id and the manifest's SHA-256
   (`package/finalize.py page`). The page inlines the loader and canon tools so it is one
   inscription; it MUST fit one piece.

### 8.5 Large releases

The manifest MUST fit one piece. Because weight pieces are listed in piece tables, a manifest
grows only with shared files and table pieces: a release with two SmolLM2-sized models has a
manifest of roughly 20 KB.

## 9. Loader

### 9.0 Steps

1. `openRelease`: fetch and check the manifest (9.1), fetch and check every model's piece table,
   and check `piece_count` and the Merkle root over the whole release. No weights yet.
2. `recommendModel`: a suggestion only. On a phone or tablet, or with 2 GB of memory or less, the
   smallest download; with
   8 GB or more and 8 or more cores, the most parameters; otherwise the default model. The page
   MUST let the reader pick any model.
3. `installModel`: fetch and check the shared files and the chosen model's tokenizer and
   weights. Pieces of other models MUST NOT be fetched.
4. `bootDrok`: import the runtime from the verified bytes, build the model, and run the
   self-test (9.3).

### 9.1 Pinning

The page MUST embed both the manifest inscription id and the manifest SHA-256. The loader
MUST check the manifest bytes against that hash before parsing them, check `p` and `v`, check
the Merkle root against the listed piece hashes, check every piece against its SHA-256, and
check every reassembled file against its size and SHA-256. Any failure MUST stop the install.

### 9.2 Sources

The loader tries sources in order for each inscription and moves on when one fails or returns
bytes with the wrong hash:

- `content`: `GET {base}/content/{id}` (dogex and ord-style servers). Base `""` is the page's
  own host. The default list also has `https://drok.lol`, which passes `/content` through to
  dogex, and dogex itself.
- `rawtx`: `GET {base}/api/tx/{txid}/raw` returning `{"hex": ...}` (dogex), then section 3's rebuild.
- `core-rest`: `GET {base}/rest/tx/{txid}.hex` (Dogecoin Core with `-rest -txindex`), then
  section 3's rebuild.

Because every byte is pinned by hash, no source is trusted. The raw-transaction sources need
no inscription indexer at all.

### 9.3 Self-test

After install, the loader MUST run the model's `golden` prompt, with its `chat` ids if any, and
compare the first-logits hash and the token ids. A runtime that fails the self-test MUST NOT be offered to the user.

### 9.4 Cache

A browser MAY cache pieces keyed by SHA-256 and MUST re-check the hash on read.

## 10. Attestations (draft, not built yet)

An attestation is a small JSON inscription `{"p":"drok-att","v":1,"m":<manifest id>,"op":...}`:
- `op: "verify"` with `merkle_root`: someone checked the release.
- `op: "answer"` with `transcript`, `prompt`, `seed`, `temp_milli`, `top_k`, `ids`: a recorded
  answer anyone can recompute.
An optional `OP_RETURN` anchor `"DROK" ‖ version byte ‖ merkle_root` (37 bytes) lets a node
find releases without an inscription indexer.
