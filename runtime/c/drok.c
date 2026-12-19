/* drok.c — Drok reference runner in C99, no dependencies.
 *
 * Bit-for-bit match with runtime/drok.js and model/reference.py (docs/SPEC.md section 7).
 * Build with floating-point contraction off so a*b+c is never fused:
 *
 *   cc -O2 -std=c99 -ffp-contract=off -o drok drok.c -lm
 *   ./drok TOKENIZER.bin WEIGHTS.drokw "prompt" [seed] [temp_milli] [top_k] [max_new]
 *
 * Prints the generated text, then a line "first_logits_sha256 <hex>" and "ids <...>".
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__FP_FAST_FMA) && !defined(DROK_ALLOW_FMA)
/* The macro only says FMA exists; contraction is controlled by -ffp-contract=off. */
#endif

static void die(const char *m) { fprintf(stderr, "drok: %s\n", m); exit(1); }

static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open file");
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) die("read failed");
    fclose(f);
    *len = (size_t)n;
    return b;
}
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }

/* ---------------------------------------------------------------- deterministic math */
static const double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10,
                    INV_LN2 = 1.44269504088896338700e+00, PIO2_HI = 1.57079632673412561417e+00,
                    PIO2_LO = 6.07710050650619224932e-11, INV_PIO2 = 6.36619772367581382433e-01,
                    LN_ROPE_BASE_10000 = 9.21034037197618236e+00;
static double POW2_POS[1024], POW2_NEG[1075];
static void init_pow2(void) {
    double v = 1.0;
    for (int k = 0; k < 1024; k++) { POW2_POS[k] = v; v = v * 2.0; }
    v = 1.0;
    for (int k = 0; k < 1075; k++) { POW2_NEG[k] = v; v = v * 0.5; }
}
static double pow2i(long k) { return k >= 0 ? POW2_POS[k] : POW2_NEG[-k]; }
static double rint_away(double x) { return x >= 0 ? floor(x + 0.5) : -floor(-x + 0.5); }

static double det_exp(double x) {
    if (x > 709.0) x = 709.0;
    if (x < -745.0) return 0.0;
    double k = rint_away(x * INV_LN2);
    double r = (x - k * LN2_HI) - k * LN2_LO;
    double p = 1.0 / 6227020800.0;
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
    long ki = (long)k;
    if (ki < -1074) return 0.0;
    if (ki < -1000) return (p * pow2i(ki + 200)) * pow2i(-200);
    return p * pow2i(ki);
}
static double sin_poly(double r) {
    double r2 = r * r, p = -1.0 / 1307674368000.0;
    p = p * r2 + 1.0 / 6227020800.0;
    p = p * r2 - 1.0 / 39916800.0;
    p = p * r2 + 1.0 / 362880.0;
    p = p * r2 - 1.0 / 5040.0;
    p = p * r2 + 1.0 / 120.0;
    p = p * r2 - 1.0 / 6.0;
    return r + r * (r2 * p);
}
static double cos_poly(double r) {
    double r2 = r * r, p = 1.0 / 20922789888000.0;
    p = p * r2 - 1.0 / 87178291200.0;
    p = p * r2 + 1.0 / 479001600.0;
    p = p * r2 - 1.0 / 3628800.0;
    p = p * r2 + 1.0 / 40320.0;
    p = p * r2 - 1.0 / 720.0;
    p = p * r2 + 1.0 / 24.0;
    p = p * r2 - 0.5;
    return 1.0 + r2 * p;
}
static void det_sincos(double x, double *s, double *c) {
    double k = rint_away(x * INV_PIO2);
    double r = (x - k * PIO2_HI) - k * PIO2_LO;
    long q = ((long)k) & 3;
    double sp = sin_poly(r), cp = cos_poly(r);
    if (q == 0) { *s = sp; *c = cp; }
    else if (q == 1) { *s = cp; *c = -sp; }
    else if (q == 2) { *s = -sp; *c = -cp; }
    else { *s = -cp; *c = sp; }
}

/* xorshift32 */
static uint32_t rng_x;
static void rng_seed(uint32_t s) { rng_x = s ? s : 0x9E3779B9u; }
static uint32_t rng_next(void) { uint32_t x = rng_x; x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng_x = x; return x; }
static double rng_uniform(void) { return (double)(rng_next() >> 8) * (1.0 / 16777216.0); }

/* ---------------------------------------------------------------- sha256 */
typedef struct { uint32_t h[8]; uint8_t buf[64]; uint64_t len; size_t n; } sha_t;
static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(sha_t *s, const uint8_t *b) {
    uint32_t w[64], a, bb, c, d, e, f, g, h;
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)b[4*i] << 24 | (uint32_t)b[4*i+1] << 16 | (uint32_t)b[4*i+2] << 8 | b[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3), s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    a = s->h[0]; bb = s->h[1]; c = s->h[2]; d = s->h[3]; e = s->h[4]; f = s->h[5]; g = s->h[6]; h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += bb; s->h[2] += c; s->h[3] += d; s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}
static void sha_init(sha_t *s) {
    static const uint32_t iv[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    memcpy(s->h, iv, sizeof iv); s->len = 0; s->n = 0;
}
static void sha_update(sha_t *s, const uint8_t *d, size_t n) {
    for (size_t i = 0; i < n; i++) { s->buf[s->n++] = d[i]; if (s->n == 64) { sha_block(s, s->buf); s->n = 0; } }
    s->len += n;
}
static void sha_hex(sha_t *s, char out[65]) {
    uint64_t bits = s->len * 8;
    uint8_t pad = 0x80, z = 0;
    sha_update(s, &pad, 1);
    while (s->n != 56) sha_update(s, &z, 1);
    uint8_t l[8];
    for (int i = 0; i < 8; i++) l[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_update(s, l, 8);
    for (int i = 0; i < 8; i++) sprintf(out + 8 * i, "%08x", s->h[i]);
}

/* ---------------------------------------------------------------- tokenizer */
typedef struct {
    int version, pretok, n_merges, vocab_size, bos, eos;
    int base[256];
    int *ma, *mb, *mr;          /* merge (a, b) -> result id, rank = index */
    int *hk, hcap;              /* open-addressing map: pair -> rank */
    uint8_t **vb; int *vl; uint8_t *special;
    uint32_t *rlo, *rhi; uint8_t *rcl; int nr;   /* code point classes (version 2) */
} tok_t;
enum { CL, CD, CP, CS, CW };
static int bclass(uint8_t b) {
    if (b == 0x20) return CS;
    if (b == 9 || b == 10 || b == 11 || b == 12 || b == 13) return CW;
    if (b >= 0x30 && b <= 0x39) return CD;
    if ((b >= 0x41 && b <= 0x5a) || (b >= 0x61 && b <= 0x7a) || b >= 0x80) return CL;
    return CP;
}
static int isword(int c) { return c == CL || c == CD || c == CP; }

static uint64_t pair_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }
static size_t pair_slot(const tok_t *t, uint64_t k) { return (size_t)((k * 0x9E3779B97F4A7C15ULL) >> 20) & (size_t)(t->hcap - 1); }
static void tok_index(tok_t *t) {
    t->hcap = 1; while (t->hcap < 2 * t->n_merges + 2) t->hcap <<= 1;
    t->hk = malloc(sizeof(int) * (size_t)t->hcap);
    for (int i = 0; i < t->hcap; i++) t->hk[i] = -1;
    for (int r = 0; r < t->n_merges; r++) {
        size_t s = pair_slot(t, pair_key(t->ma[r], t->mb[r]));
        while (t->hk[s] >= 0) { if (t->ma[t->hk[s]] == t->ma[r] && t->mb[t->hk[s]] == t->mb[r]) break; s = (s + 1) & (size_t)(t->hcap - 1); }
        if (t->hk[s] < 0) t->hk[s] = r;   /* keep the lowest rank for a repeated pair */
    }
}
static int tok_rank(const tok_t *t, int a, int b) {
    size_t s = pair_slot(t, pair_key(a, b));
    while (t->hk[s] >= 0) { int r = t->hk[s]; if (t->ma[r] == a && t->mb[r] == b) return r; s = (s + 1) & (size_t)(t->hcap - 1); }
    return -1;
}
static void tok_load(tok_t *t, const uint8_t *b, size_t len) {
    memset(t, 0, sizeof *t);
    if (len < 10 || memcmp(b, "DTOK", 4)) die("bad tokenizer");
    t->version = rd16(b + 4);
    if (t->version == 1) {
        t->n_merges = (int)rd32(b + 6);
        t->ma = malloc(sizeof(int) * t->n_merges); t->mb = malloc(sizeof(int) * t->n_merges); t->mr = malloc(sizeof(int) * t->n_merges);
        t->bos = t->eos = 256 + t->n_merges; t->vocab_size = t->eos + 1;
        t->vb = malloc(sizeof(uint8_t *) * t->vocab_size); t->vl = calloc((size_t)t->vocab_size, sizeof(int));
        t->special = calloc((size_t)t->vocab_size, 1); t->special[t->eos] = 1; t->vb[t->eos] = NULL;
        for (int i = 0; i < 256; i++) { t->base[i] = i; t->vb[i] = malloc(1); t->vb[i][0] = (uint8_t)i; t->vl[i] = 1; }
        for (int r = 0; r < t->n_merges; r++) {
            int a = rd16(b + 10 + 4 * r), c = rd16(b + 12 + 4 * r), id = 256 + r;
            t->ma[r] = a; t->mb[r] = c; t->mr[r] = id;
            t->vl[id] = t->vl[a] + t->vl[c];
            t->vb[id] = malloc((size_t)t->vl[id]);
            memcpy(t->vb[id], t->vb[a], (size_t)t->vl[a]); memcpy(t->vb[id] + t->vl[a], t->vb[c], (size_t)t->vl[c]);
        }
    } else if (t->version == 2) {
        size_t p = 6;
        t->pretok = b[p]; p += 1;
        if (t->pretok != 1) die("unsupported pre-tokenizer");
        t->vocab_size = (int)rd32(b + p); t->bos = (int)rd32(b + p + 4); t->eos = (int)rd32(b + p + 8); p += 12;
        for (int i = 0; i < 256; i++) { t->base[i] = (int)rd32(b + p); p += 4; }
        t->n_merges = (int)rd32(b + p); p += 4;
        t->ma = malloc(sizeof(int) * t->n_merges); t->mb = malloc(sizeof(int) * t->n_merges); t->mr = malloc(sizeof(int) * t->n_merges);
        for (int r = 0; r < t->n_merges; r++) { t->ma[r] = (int)rd32(b + p); t->mb[r] = (int)rd32(b + p + 4); t->mr[r] = (int)rd32(b + p + 8); p += 12; }
        t->vb = malloc(sizeof(uint8_t *) * t->vocab_size); t->vl = malloc(sizeof(int) * t->vocab_size); t->special = malloc((size_t)t->vocab_size);
        for (int i = 0; i < t->vocab_size; i++) {
            t->special[i] = b[p] & 1; t->vl[i] = rd16(b + p + 1); p += 3;
            t->vb[i] = malloc((size_t)t->vl[i] + 1); memcpy(t->vb[i], b + p, (size_t)t->vl[i]); p += (size_t)t->vl[i];
        }
        t->nr = (int)rd32(b + p); p += 4;
        t->rlo = malloc(4 * (size_t)t->nr); t->rhi = malloc(4 * (size_t)t->nr); t->rcl = malloc((size_t)t->nr);
        for (int i = 0; i < t->nr; i++) { t->rlo[i] = rd32(b + p); t->rhi[i] = rd32(b + p + 4); t->rcl[i] = b[p + 8]; p += 9; }
        if (p != len) die("trailing bytes in tokenizer");
    } else die("unsupported tokenizer version");
    tok_index(t);
}
static int encode_chunk(const tok_t *t, const uint8_t *c, int n, int *out) {
    int *ids = malloc(sizeof(int) * (size_t)(n ? n : 1)), m = n;
    for (int i = 0; i < n; i++) ids[i] = t->base[c[i]];
    while (m >= 2) {
        int best = -1, ba = 0, bb = 0;
        for (int j = 0; j + 1 < m; j++) {
            int r = tok_rank(t, ids[j], ids[j + 1]);
            if (r >= 0 && (best < 0 || r < best)) { best = r; ba = ids[j]; bb = ids[j + 1]; }
        }
        if (best < 0) break;
        int w = 0;
        for (int j = 0; j < m;) {
            if (j + 1 < m && ids[j] == ba && ids[j + 1] == bb) { ids[w++] = t->mr[best]; j += 2; } else ids[w++] = ids[j++];
        }
        m = w;
    }
    memcpy(out, ids, sizeof(int) * (size_t)m);
    free(ids);
    return m;
}
/* ---- version 2 pre-tokenizer: Digits(individual) then the GPT-2 split, over code points */
enum { U_OTHER = 0, U_LETTER = 1, U_NUMBER = 2, U_SPACE = 3 };
static int uclass(const tok_t *t, uint32_t cp) {
    int lo = 0, hi = t->nr - 1;
    while (lo <= hi) { int mid = (lo + hi) / 2; if (cp < t->rlo[mid]) hi = mid - 1; else if (cp > t->rhi[mid]) lo = mid + 1; else return t->rcl[mid]; }
    return U_OTHER;
}
static int utf8_decode(const uint8_t *d, int n, uint32_t *cps, int *offs) {
    int k = 0, i = 0;
    while (i < n) {
        uint8_t c = d[i]; uint32_t cp; int l;
        if (c < 0x80) { cp = c; l = 1; }
        else if ((c >> 5) == 6 && i + 1 < n) { cp = ((uint32_t)(c & 0x1f) << 6) | (d[i + 1] & 0x3f); l = 2; }
        else if ((c >> 4) == 14 && i + 2 < n) { cp = ((uint32_t)(c & 0x0f) << 12) | ((uint32_t)(d[i + 1] & 0x3f) << 6) | (d[i + 2] & 0x3f); l = 3; }
        else if ((c >> 3) == 30 && i + 3 < n) { cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(d[i + 1] & 0x3f) << 12) | ((uint32_t)(d[i + 2] & 0x3f) << 6) | (d[i + 3] & 0x3f); l = 4; }
        else die("prompt is not valid UTF-8");
        cps[k] = cp; offs[k] = i; k++; i += l;
    }
    offs[k] = n;
    return k;
}
static const char *CONTR[] = { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
static int gpt2_split(const uint32_t *cp, const int *cl, int n, int *ends) {   /* returns piece count; ends[] are code point indexes */
    int i = 0, k = 0;
    while (i < n) {
        if (cp[i] == 0x27) {
            int hit = 0;
            for (int w = 0; w < 7 && !hit; w++) {
                int L = (int)strlen(CONTR[w]), ok = i + L <= n;
                for (int q = 0; ok && q < L; q++) if (cp[i + q] != (uint32_t)(unsigned char)CONTR[w][q]) ok = 0;
                if (ok) hit = L;
            }
            if (hit) { i += hit; ends[k++] = i; continue; }
        }
        int j = (cp[i] == 0x20 && i + 1 < n && cl[i + 1] != U_SPACE) ? i + 1 : i;
        int c = cl[j];
        if (c != U_SPACE) {
            int e = j; while (e < n && cl[e] == c) e++;
            i = e; ends[k++] = i; continue;
        }
        int e = i; while (e < n && cl[e] == U_SPACE) e++;
        if (e < n && e - i > 1) e--;
        i = e; ends[k++] = i;
    }
    return k;
}
static int tok_encode(const tok_t *t, const uint8_t *d, int n, int *out) {
    int i = 0, k = 0;
    if (t->version == 2) {
        uint32_t *cps = malloc(sizeof(uint32_t) * (size_t)(n + 1)); int *offs = malloc(sizeof(int) * (size_t)(n + 1));
        int nc = utf8_decode(d, n, cps, offs);
        int *cl = malloc(sizeof(int) * (size_t)(nc + 1)), *ends = malloc(sizeof(int) * (size_t)(nc + 1));
        for (int q = 0; q < nc; q++) cl[q] = uclass(t, cps[q]);
        int s = 0;
        while (s < nc) {                 /* segment: a run without numbers, or one number character */
            int e = s;
            if (cl[s] == U_NUMBER) e = s + 1; else while (e < nc && cl[e] != U_NUMBER) e++;
            int np = gpt2_split(cps + s, cl + s, e - s, ends), prev = s;
            for (int q = 0; q < np; q++) {
                int pe = s + ends[q];
                k += encode_chunk(t, d + offs[prev], offs[pe] - offs[prev], out + k);
                prev = pe;
            }
            s = e;
        }
        free(cps); free(offs); free(cl); free(ends);
        return k;
    }
    while (i < n) {
        int start = i, c = bclass(d[i]);
        if (d[i] == 0x20 && i + 1 < n && isword(bclass(d[i + 1]))) { i++; c = bclass(d[i]); }
        if (isword(c)) { while (i < n && bclass(d[i]) == c) i++; }
        else {
            while (i < n) {
                int ci = bclass(d[i]);
                if (ci != CS && ci != CW) break;
                if (d[i] == 0x20 && i > start && i + 1 < n && isword(bclass(d[i + 1]))) break;
                i++;
            }
        }
        k += encode_chunk(t, d + start, i - start, out + k);
    }
    return k;
}

/* ---------------------------------------------------------------- weights */
typedef struct { char name[64]; int ndim; uint32_t shape[4]; size_t count; float *data; } tensor_t;
static double f16_to_f64(uint16_t h) {
    double s = (h & 0x8000) ? -1.0 : 1.0;
    int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) return s * (double)m * pow2i(-24);
    if (e == 31) die("non-finite scale");
    return s * (double)(1024 + m) * pow2i(e - 25);
}
static int cfg_opt(const char *json, const char *key, double *out) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    *out = strtod(p + strlen(pat), NULL);
    return 1;
}
static long cfg_num(const char *json, const char *key, double *out) {
    if (!cfg_opt(json, key, out)) die("config key missing");
    return 0;
}
typedef struct {
    int d, H, KV, hd, f, V, L, ctx, half; double eps, rope_base, ln_base;
    tensor_t *t; int nt;
} model_t;
static float *T_opt(model_t *m, const char *name) {
    for (int i = 0; i < m->nt; i++) if (!strcmp(m->t[i].name, name)) return m->t[i].data;
    return NULL;
}
static float *T(model_t *m, const char *name) {
    float *p = T_opt(m, name);
    if (!p) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    return p;
}
static void load_weights(model_t *m, const uint8_t *b, size_t len) {
    if (len < 14 || memcmp(b, "DRKW", 4) || rd16(b + 4) != 1) die("bad .drokw");
    uint32_t clen = rd32(b + 6);
    char *cj = malloc(clen + 1); memcpy(cj, b + 10, clen); cj[clen] = 0;
    double v;
    cfg_num(cj, "d_model", &v); m->d = (int)v;
    cfg_num(cj, "n_heads", &v); m->H = (int)v;
    cfg_num(cj, "ffn_hidden", &v); m->f = (int)v;
    cfg_num(cj, "vocab_size", &v); m->V = (int)v;
    cfg_num(cj, "n_layers", &v); m->L = (int)v;
    cfg_num(cj, "ctx_len", &v); m->ctx = (int)v;
    cfg_num(cj, "norm_eps", &m->eps);
    cfg_num(cj, "rope_base", &m->rope_base);
    m->hd = m->d / m->H; m->KV = m->H;
    if (cfg_opt(cj, "head_dim", &v)) m->hd = (int)v;
    if (cfg_opt(cj, "n_kv_heads", &v)) m->KV = (int)v;
    if (!cfg_opt(cj, "rope_ln_base", &m->ln_base)) m->ln_base = m->rope_base == 10000.0 ? LN_ROPE_BASE_10000 : log(m->rope_base);
    m->half = strstr(cj, "\"rope_style\":\"half\"") != NULL;
    free(cj);
    size_t p = 10 + clen;
    m->nt = (int)rd32(b + p); p += 4;
    m->t = calloc((size_t)m->nt, sizeof(tensor_t));
    for (int ti = 0; ti < m->nt; ti++) {
        tensor_t *t = &m->t[ti];
        int ln = b[p++];
        if (ln >= 64) die("tensor name too long");
        memcpy(t->name, b + p, (size_t)ln); t->name[ln] = 0; p += (size_t)ln;
        int kind = b[p], nd = b[p + 1]; p += 2;
        t->ndim = nd; t->count = 1;
        for (int k = 0; k < nd; k++) { t->shape[k] = rd32(b + p); p += 4; t->count *= t->shape[k]; }
        t->data = malloc(sizeof(float) * t->count);
        if (kind == 0) {
            for (size_t i = 0; i < t->count; i++) { uint32_t u = rd32(b + p + 4 * i); memcpy(&t->data[i], &u, 4); }
            p += 4 * t->count;
        } else if (kind == 1) {
            int bits = b[p], group = rd16(b + p + 1); uint32_t ng = rd32(b + p + 3); p += 7;
            double *sc = malloc(sizeof(double) * ng);
            for (uint32_t g = 0; g < ng; g++) sc[g] = f16_to_f64(rd16(b + p + 2 * g));
            p += 2 * ng;
            int nsym = rd16(b + p); p += 2;
            const uint8_t *lens = b + p; p += (size_t)nsym;
            uint32_t nbits = rd32(b + p); p += 4;
            const uint8_t *st = b + p; p += (nbits + 7) / 8;
            int maxlen = 0, cnt[33] = {0}, first[34] = {0}, index[34] = {0};
            for (int s = 0; s < nsym; s++) { if (lens[s] > maxlen) maxlen = lens[s]; if (lens[s]) cnt[lens[s]]++; }
            int *sorted = malloc(sizeof(int) * (size_t)nsym), ns = 0;
            for (int l = 1; l <= maxlen; l++) for (int s = 0; s < nsym; s++) if (lens[s] == l) sorted[ns++] = s;
            int code = 0, idx = 0;
            for (int l = 1; l <= maxlen; l++) { first[l] = code; index[l] = idx; code = (code + cnt[l]) << 1; idx += cnt[l]; }
            size_t pos = 0; int bias = 1 << (bits - 1);
            for (size_t k = 0; k < t->count; k++) {
                int c = 0, l = 1;
                for (; l <= maxlen; l++) {
                    c = (c << 1) | ((st[pos >> 3] >> (7 - (pos & 7))) & 1);
                    pos++;
                    int off = c - first[l];
                    if (off < cnt[l]) { t->data[k] = (float)((double)(sorted[index[l] + off] - bias) * sc[k / (size_t)group]); break; }
                }
                if (l > maxlen) die("bad Huffman stream");
            }
            if (pos != nbits) die("Huffman length mismatch");
            free(sorted); free(sc);
        } else die("unknown tensor kind");
    }
    if (p != len) die("trailing bytes in .drokw");
}

/* ---------------------------------------------------------------- forward */
static void matvec(const float *W, int rows, int cols, const double *x, double *out) {
    for (int o = 0; o < rows; o++) {
        double acc = 0.0;
        const float *r = W + (size_t)o * cols;
        for (int i = 0; i < cols; i++) acc += (double)r[i] * x[i];
        out[o] = acc;
    }
}
static void rmsnorm(const double *x, const float *w, int n, double eps, double *out) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    double r = 1.0 / sqrt(ss / (double)n + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] * r) * (double)w[i];
}

typedef struct { model_t *m; double *kc, *vc, *inv, *x, *h, *q, *k, *v, *att, *o, *g, *u, *a, *sc, *logits, *sn, *cs; int pos; } state_t;
static void state_init(state_t *s, model_t *m) {
    s->m = m; s->pos = 0;
    size_t cd = (size_t)m->ctx * m->KV * m->hd * m->L;
    s->kc = calloc(cd, sizeof(double)); s->vc = calloc(cd, sizeof(double));
    s->inv = malloc(sizeof(double) * m->hd / 2);
    for (int j = 0; j < m->hd / 2; j++) s->inv[j] = det_exp(-((double)(2 * j) / (double)m->hd) * m->ln_base);
#define AL(n) malloc(sizeof(double) * (size_t)(n))
    int qd = m->H * m->hd, kvd = m->KV * m->hd;
    s->x = AL(m->d); s->h = AL(m->d); s->q = AL(qd); s->k = AL(kvd); s->v = AL(kvd); s->att = AL(qd); s->o = AL(m->d);
    s->g = AL(m->f); s->u = AL(m->f); s->a = AL(m->f); s->sc = AL(m->ctx); s->logits = AL(m->V); s->sn = AL(m->hd / 2); s->cs = AL(m->hd / 2);
}
static void rope(state_t *s, double *v, int heads) {
    model_t *m = s->m;
    int half = m->hd / 2;
    for (int h = 0; h < heads; h++) {
        int base = h * m->hd;
        for (int j = 0; j < half; j++) {
            int i0 = m->half ? base + j : base + 2 * j, i1 = m->half ? base + j + half : base + 2 * j + 1;
            double a = v[i0], b = v[i1];
            v[i0] = a * s->cs[j] - b * s->sn[j];
            v[i1] = a * s->sn[j] + b * s->cs[j];
        }
    }
}
static double *step(state_t *s, int token) {
    model_t *m = s->m;
    int d = m->d, f = m->f, H = m->H, hd = m->hd, pos = s->pos, qd = H * hd, kvd = m->KV * hd, grp = H / m->KV;
    char nm[64];
    if (pos >= m->ctx) die("context is full");
    float *E = T(m, "embed");
    for (int i = 0; i < d; i++) s->x[i] = (double)E[(size_t)token * d + i];
    for (int j = 0; j < hd / 2; j++) det_sincos((double)pos * s->inv[j], &s->sn[j], &s->cs[j]);
    double scale = 1.0 / sqrt((double)hd);
    for (int li = 0; li < m->L; li++) {
#define LT(n) (snprintf(nm, sizeof nm, "layers.%d." n, li), T(m, nm))
        rmsnorm(s->x, LT("attn_norm"), d, m->eps, s->h);
        matvec(LT("wq"), qd, d, s->h, s->q); rope(s, s->q, H);
        matvec(LT("wk"), kvd, d, s->h, s->k); rope(s, s->k, m->KV);
        matvec(LT("wv"), kvd, d, s->h, s->v);
        double *KC = s->kc + (size_t)li * m->ctx * kvd, *VC = s->vc + (size_t)li * m->ctx * kvd;
        memcpy(KC + (size_t)pos * kvd, s->k, sizeof(double) * kvd);
        memcpy(VC + (size_t)pos * kvd, s->v, sizeof(double) * kvd);
        for (int hh = 0; hh < H; hh++) {
            int b = hh * hd, kb = (hh / grp) * hd;
            for (int t = 0; t <= pos; t++) {
                double acc = 0.0;
                for (int e = 0; e < hd; e++) acc += s->q[b + e] * KC[(size_t)t * kvd + kb + e];
                s->sc[t] = acc * scale;
            }
            double mx = s->sc[0], z = 0.0;
            for (int t = 0; t <= pos; t++) if (s->sc[t] > mx) mx = s->sc[t];
            for (int t = 0; t <= pos; t++) s->sc[t] = det_exp(s->sc[t] - mx);
            for (int t = 0; t <= pos; t++) z += s->sc[t];
            for (int e = 0; e < hd; e++) {
                double acc = 0.0;
                for (int t = 0; t <= pos; t++) acc += (s->sc[t] / z) * VC[(size_t)t * kvd + kb + e];
                s->att[b + e] = acc;
            }
        }
        matvec(LT("wo"), d, qd, s->att, s->o);
        for (int i = 0; i < d; i++) s->x[i] = s->x[i] + s->o[i];
        rmsnorm(s->x, LT("ffn_norm"), d, m->eps, s->h);
        matvec(LT("w1"), f, d, s->h, s->g);
        matvec(LT("w3"), f, d, s->h, s->u);
        for (int j = 0; j < f; j++) s->a[j] = (s->g[j] / (1.0 + det_exp(-s->g[j]))) * s->u[j];
        matvec(LT("w2"), d, f, s->a, s->o);
        for (int i = 0; i < d; i++) s->x[i] = s->x[i] + s->o[i];
    }
    rmsnorm(s->x, T(m, "norm"), d, m->eps, s->h);
    float *head = T_opt(m, "lm_head");
    matvec(head ? head : E, m->V, d, s->h, s->logits);
    s->pos++;
    return s->logits;
}

/* ---------------------------------------------------------------- sampling */
static const double *g_z;
static int cmp_z(const void *a, const void *b) {
    int i = *(const int *)a, j = *(const int *)b;
    if (g_z[i] > g_z[j]) return -1;
    if (g_z[i] < g_z[j]) return 1;
    return i - j;
}
static int sample(const double *logits, int n, int temp_milli, int top_k) {
    if (temp_milli <= 0) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    double temp = (double)temp_milli / 1000.0;
    double *z = malloc(sizeof(double) * n); int *ord = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) { z[i] = logits[i] / temp; ord[i] = i; }
    g_z = z; qsort(ord, (size_t)n, sizeof(int), cmp_z);
    int k = (top_k > 0 && top_k < n) ? top_k : n;
    double mx = z[ord[0]], tot = 0.0, *ex = malloc(sizeof(double) * k);
    for (int j = 0; j < k; j++) ex[j] = det_exp(z[ord[j]] - mx);
    for (int j = 0; j < k; j++) tot += ex[j];
    double target = rng_uniform() * tot, cum = 0.0;
    int pick = ord[k - 1];
    for (int j = 0; j < k; j++) { cum += ex[j]; if (cum > target) { pick = ord[j]; break; } }
    free(z); free(ord); free(ex);
    return pick;
}

/* "1,381,232" -> ids; every id must be below V. Returns the count. */
static int parse_ids(const char *s, int *out, int V) {
    int n = 0;
    while (*s) {
        char *e; long v = strtol(s, &e, 10);
        if (e == s || v < 0 || v >= V) die("bad chat token id");
        out[n++] = (int)v; s = e;
        if (*s == ',') s++; else if (*s) die("bad chat token list");
    }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s TOKENIZER WEIGHTS PROMPT [seed] [temp_milli] [top_k] [max_new] [pre_ids] [post_ids]\n"
                            "  pre_ids, post_ids: a model's chat ids from the manifest, comma separated (\"-\" for none)\n", argv[0]); return 2; }
    init_pow2();
    uint32_t seed = argc > 4 ? (uint32_t)strtoul(argv[4], NULL, 10) : 42;
    int temp = argc > 5 ? atoi(argv[5]) : 0, topk = argc > 6 ? atoi(argv[6]) : 0, maxn = argc > 7 ? atoi(argv[7]) : 64;
    size_t tl, wl;
    uint8_t *tb = read_file(argv[1], &tl), *wb = read_file(argv[2], &wl);
    tok_t tok; tok_load(&tok, tb, tl);
    model_t m; load_weights(&m, wb, wl);
    if (m.V != tok.vocab_size) die("vocab mismatch between tokenizer and weights");
    state_t s; state_init(&s, &m);
    rng_seed(seed);
    int plen = (int)strlen(argv[3]);
    /* With chat ids, the input is pre + prompt + post exactly; without, it is bos + prompt. */
    int chat = argc > 8;
    const char *pre = chat && strcmp(argv[8], "-") ? argv[8] : "", *post = argc > 9 && strcmp(argv[9], "-") ? argv[9] : "";
    int *ids = malloc(sizeof(int) * (size_t)(plen + 2 + (int)strlen(pre) + (int)strlen(post)));
    int n = chat ? parse_ids(pre, ids, m.V) : (ids[0] = tok.bos, 1);
    n += tok_encode(&tok, (const uint8_t *)argv[3], plen, ids + n);
    n += parse_ids(post, ids + n, m.V);
    if (n == 0) die("empty input");
    if (n >= m.ctx) die("prompt is longer than the context");
    double *logits = NULL;
    for (int i = 0; i < n; i++) logits = step(&s, ids[i]);
    sha_t sh; sha_init(&sh);
    for (int i = 0; i < m.V; i++) { uint8_t b8[8]; uint64_t u; memcpy(&u, &logits[i], 8); for (int k = 0; k < 8; k++) b8[k] = (uint8_t)(u >> (8 * k)); sha_update(&sh, b8, 8); }
    char hex[65]; sha_hex(&sh, hex);
    int *out = malloc(sizeof(int) * (size_t)(maxn + 1)), no = 0;
    fputs(argv[3], stdout);
    for (int k = 0; k < maxn && s.pos < m.ctx; k++) {
        int nx = sample(logits, m.V, temp, topk);
        if (nx == tok.eos) break;
        out[no++] = nx;
        if (!tok.special[nx]) { fwrite(tok.vb[nx], 1, (size_t)tok.vl[nx], stdout); fflush(stdout); }
        logits = step(&s, nx);
    }
    printf("\nfirst_logits_sha256 %s\nids", hex);
    for (int i = 0; i < no; i++) printf(" %d", out[i]);
    printf("\n");
    return 0;
}
