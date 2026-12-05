// DwightGPT in plain JavaScript: byte-level BPE tokenizer + Llama-style GPT forward pass with a KV cache.
// Works in browsers (module / worker) and in Node for testing.

const SPECIALS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"];
// Same pre-tokenization as tinygpt/tokenizer.py (Python `re` unicode semantics).
const SPLIT = /'(?:s|t|re|ve|m|ll|d)| ?[\p{L}\p{M}\p{Nl}\p{No}]+| ?\p{Nd}{1,3}| ?[^\s\p{L}\p{M}\p{N}_]+|\s+(?!\S)|\s+/gu;

export class Tokenizer {
  constructor(data) {
    this.merges = new Map();
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab[i] = Uint8Array.of(i);
    const ms = data.merges.slice().sort((a, b) => a[2] - b[2]);
    for (const [a, b, i] of ms) {
      this.merges.set(a * 65536 + b, i);
      const va = this.vocab[a], vb = this.vocab[b], v = new Uint8Array(va.length + vb.length);
      v.set(va); v.set(vb, va.length); this.vocab[i] = v;
    }
    const base = 256 + ms.length;
    this.special = {};
    SPECIALS.forEach((t, k) => { this.special[t] = base + k; this.vocab[base + k] = new TextEncoder().encode(t); });
    this.eot = this.special["<|endoftext|>"];
    this.cache = new Map();
    this.enc = new TextEncoder();
    this.dec = new TextDecoder("utf-8");
  }
  encodeChunk(chunk) {
    const hit = this.cache.get(chunk);
    if (hit) return hit;
    let ids = Array.from(this.enc.encode(chunk));
    while (ids.length >= 2) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.merges.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1], out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(bestRank); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    this.cache.set(chunk, ids);
    return ids;
  }
  encodeOrdinary(text) {
    const out = [];
    for (const m of text.matchAll(SPLIT)) out.push(...this.encodeChunk(m[0]));
    return out;
  }
  encode(text) {
    const re = /(<\|endoftext\|>|<\|user\|>|<\|assistant\|>|<\|pad\|>)/;
    const out = [];
    for (const part of text.split(re)) {
      if (!part) continue;
      if (part in this.special) out.push(this.special[part]);
      else out.push(...this.encodeOrdinary(part));
    }
    return out;
  }
  decode(ids) {
    let n = 0;
    for (const i of ids) n += this.vocab[i].length;
    const buf = new Uint8Array(n);
    let o = 0;
    for (const i of ids) { buf.set(this.vocab[i], o); o += this.vocab[i].length; }
    return this.dec.decode(buf);
  }
}

export function formatChat(prompt) {
  return `<|user|>${prompt.trim()}\n<|assistant|>`;
}

// ---------------------------------------------------------------- fp16 -> fp32
function halfToFloatTable() {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) t[h] = s * Math.pow(2, -14) * (f / 1024);
    else if (e === 31) t[h] = f ? NaN : s * Infinity;
    else t[h] = s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return t;
}

export class Model {
  constructor(manifest, buffer) {
    const c = (this.cfg = manifest.config);
    const half = new Uint16Array(buffer);
    const table = halfToFloatTable();
    this.w = {};
    for (const t of manifest.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = table[half[t.offset + i]];
      this.w[t.name] = a;
    }
    this.nParams = manifest.tensors.reduce((s, t) => s + t.shape.reduce((a, b) => a * b, 1), 0);
    this.hd = c.n_embd / c.n_head;
    this.kvDim = c.n_kv_head * this.hd;
    this.hidden = this.w["blocks.0.mlp.down.weight"].length / c.n_embd;
    const half_hd = this.hd / 2;
    this.cos = new Float32Array(c.block_size * half_hd);
    this.sin = new Float32Array(c.block_size * half_hd);
    for (let p = 0; p < c.block_size; p++)
      for (let j = 0; j < half_hd; j++) {
        const inv = 1 / Math.pow(c.rope_theta, (2 * j) / this.hd);
        // Match PyTorch: freqs computed in fp32.
        const f = Math.fround(p * Math.fround(inv));
        this.cos[p * half_hd + j] = Math.cos(f);
        this.sin[p * half_hd + j] = Math.sin(f);
      }
    const C = c.n_embd;
    this.x = new Float32Array(C); this.xn = new Float32Array(C);
    this.q = new Float32Array(C); this.kv = new Float32Array(2 * this.kvDim);
    this.att = new Float32Array(C); this.tmp = new Float32Array(C);
    this.gu = new Float32Array(2 * this.hidden); this.h = new Float32Array(this.hidden);
    this.scores = new Float32Array(c.block_size);
    this.logits = new Float32Array(c.vocab_size);
    this.reset();
  }
  reset() {
    const c = this.cfg;
    this.pos = 0;
    this.kc = []; this.vc = [];
    for (let l = 0; l < c.n_layer; l++) {
      this.kc.push(new Float32Array(c.block_size * this.kvDim));
      this.vc.push(new Float32Array(c.block_size * this.kvDim));
    }
  }
  static matvec(out, W, x, nOut, nIn) {
    for (let o = 0; o < nOut; o++) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      const base = o * nIn;
      let i = 0;
      for (; i + 3 < nIn; i += 4) {
        s0 += W[base + i] * x[i]; s1 += W[base + i + 1] * x[i + 1];
        s2 += W[base + i + 2] * x[i + 2]; s3 += W[base + i + 3] * x[i + 3];
      }
      for (; i < nIn; i++) s0 += W[base + i] * x[i];
      out[o] = s0 + s1 + s2 + s3;
    }
  }
  rmsnorm(out, x, w) {
    let ss = 0;
    for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const r = 1 / Math.sqrt(ss / x.length + 1e-6);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * r * w[i];
  }
  rope(v, nHeads, pos) {
    const hh = this.hd / 2, cs = this.cos, sn = this.sin, b = pos * hh;
    for (let h = 0; h < nHeads; h++) {
      const o = h * this.hd;
      for (let j = 0; j < hh; j++) {
        const x1 = v[o + 2 * j], x2 = v[o + 2 * j + 1], c = cs[b + j], s = sn[b + j];
        v[o + 2 * j] = x1 * c - x2 * s;
        v[o + 2 * j + 1] = x1 * s + x2 * c;
      }
    }
  }
  // Feed one token; returns logits for the next token (Float32Array, reused buffer).
  step(token) {
    const c = this.cfg, C = c.n_embd, hd = this.hd, w = this.w, pos = this.pos;
    if (pos >= c.block_size) throw new Error("context full");
    const x = this.x;
    x.set(w["tok_emb.weight"].subarray(token * C, token * C + C));
    const rep = c.n_head / c.n_kv_head, scale = 1 / Math.sqrt(hd);
    for (let l = 0; l < c.n_layer; l++) {
      const p = `blocks.${l}.`;
      this.rmsnorm(this.xn, x, w[p + "norm1.weight"]);
      Model.matvec(this.q, w[p + "attn.q_proj.weight"], this.xn, C, C);
      Model.matvec(this.kv, w[p + "attn.kv_proj.weight"], this.xn, 2 * this.kvDim, C);
      this.rope(this.q, c.n_head, pos);
      this.rope(this.kv, c.n_kv_head, pos); // first kvDim entries are keys
      const kc = this.kc[l], vc = this.vc[l];
      kc.set(this.kv.subarray(0, this.kvDim), pos * this.kvDim);
      vc.set(this.kv.subarray(this.kvDim), pos * this.kvDim);
      for (let h = 0; h < c.n_head; h++) {
        const kvh = Math.floor(h / rep), qo = h * hd, ko = kvh * hd;
        let mx = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0;
          const kb = t * this.kvDim + ko;
          for (let d = 0; d < hd; d++) s += this.q[qo + d] * kc[kb + d];
          s *= scale; this.scores[t] = s; if (s > mx) mx = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { const e = Math.exp(this.scores[t] - mx); this.scores[t] = e; sum += e; }
        for (let d = 0; d < hd; d++) this.att[qo + d] = 0;
        for (let t = 0; t <= pos; t++) {
          const a = this.scores[t] / sum, vb = t * this.kvDim + ko;
          for (let d = 0; d < hd; d++) this.att[qo + d] += a * vc[vb + d];
        }
      }
      Model.matvec(this.tmp, w[p + "attn.o_proj.weight"], this.att, C, C);
      for (let i = 0; i < C; i++) x[i] += this.tmp[i];
      this.rmsnorm(this.xn, x, w[p + "norm2.weight"]);
      const H = this.hidden;
      Model.matvec(this.gu, w[p + "mlp.gate_up.weight"], this.xn, 2 * H, C);
      for (let i = 0; i < H; i++) { const g = this.gu[i]; this.h[i] = (g / (1 + Math.exp(-g))) * this.gu[H + i]; }
      Model.matvec(this.tmp, w[p + "mlp.down.weight"], this.h, C, H);
      for (let i = 0; i < C; i++) x[i] += this.tmp[i];
    }
    this.rmsnorm(this.xn, x, w["norm_f.weight"]);
    Model.matvec(this.logits, w["tok_emb.weight"], this.xn, c.vocab_size, C); // tied lm_head
    this.pos++;
    return this.logits;
  }
}

export function sample(logits, temperature, topP, rand = Math.random) {
  const n = logits.length;
  if (temperature <= 0) { let b = 0; for (let i = 1; i < n; i++) if (logits[i] > logits[b]) b = i; return b; }
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
  const probs = new Float32Array(n); let sum = 0;
  for (let i = 0; i < n; i++) { const e = Math.exp((logits[i] - mx) / temperature); probs[i] = e; sum += e; }
  for (let i = 0; i < n; i++) probs[i] /= sum;
  let idx;
  if (topP < 1) {
    idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    let cum = 0, k = 0, kept = 0;
    // Keep tokens whose preceding cumulative mass is <= topP (same rule as model.py).
    for (; k < n; k++) { if (cum > topP) break; cum += probs[idx[k]]; }
    idx = idx.slice(0, k);
    for (const i of idx) kept += probs[i];
    let r = rand() * kept;
    for (const i of idx) { r -= probs[i]; if (r <= 0) return i; }
    return idx[idx.length - 1];
  }
  let r = rand();
  for (let i = 0; i < n; i++) { r -= probs[i]; if (r <= 0) return i; }
  return n - 1;
}

// Generator: yields decoded text so far, stopping at <|endoftext|> or <|user|>.
export function* generate(model, tok, promptIds, { maxNewTokens = 300, temperature = 0.8, topP = 0.95 } = {}) {
  model.reset();
  const ids = promptIds.slice(-model.cfg.block_size);
  let logits;
  for (const t of ids) logits = model.step(t);
  const stop = new Set([tok.eot, tok.special["<|user|>"]]);
  const out = [];
  for (let i = 0; i < maxNewTokens; i++) {
    const nxt = sample(logits, temperature, topP);
    if (stop.has(nxt)) break;
    out.push(nxt);
    yield tok.decode(out);
    if (model.pos >= model.cfg.block_size) break;
    logits = model.step(nxt);
  }
}
