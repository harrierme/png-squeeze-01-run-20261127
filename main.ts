// png-squeeze entry: lossless PNG re-compressor written from scratch.
// Strategy: analyse each 1280x720 RGBA screenshot, try candidate PNG forms
// (palette by count / by luminance, grey, grey+alpha, RGB, RGBA, tRNS key),
// pick per-row filters by minimum-sum / fewest-pairs, screen forms with
// zlib level 6, then compress the winner with a from-scratch optimal-parse
// DEFLATE (hash-chain LZ77 + dynamic-programming parse + dynamic Huffman,
// one DP pass driven by a greedy parse's frequencies), falling back to
// zlib level 9 per image. Fully deterministic: every limit is a work count,
// never a clock reading. No clock, no randomness, no environment input.
import { readFileSync, readdirSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync } from 'node:zlib';

const W = 1280;
const H = 720;

// ---------- CRC-32 (PNG) ----------
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------- PNG writer ----------
const SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
function pngOf(chunks) {
  let size = SIG.length;
  for (const [, d] of chunks) size += 12 + d.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIG, 0);
  let at = SIG.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0); out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2); out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}
function ihdrOf(width, height, ct) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width); v.setUint32(4, height);
  d[8] = 8; d[9] = ct;
  return d;
}

// ---------- PNG decoder (to RGBA) ----------
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}
function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIG.length;
  let header = null, palette = null, trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), ct: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  const { width, height, ct } = header;
  const bpp = CHANNELS[ct];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride, p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    else if (ft === 2) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    else if (ft === 3) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    else for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? samples[o + i - bpp] : 0;
      const b = y > 0 ? samples[p + i] : 0;
      const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
      samples[o + i] = raw[src + i] + paeth(a, b, c);
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (ct === 6) rgba.set(samples);
  else if (ct === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (ct === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (ct === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { rgba, width, height };
}

// ---------- image analysis ----------
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.keys()].map((c) => {
      const b = new Uint8Array(Uint32Array.of(c).buffer);
      return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
    });
  }
  return { opaque, grey, colours };
}
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}
function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}
function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

// ---------- PNG row filters ----------
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  else if (type === 2) for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  else if (type === 3) for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  else for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev === null ? 0 : prev[i];
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    out[i] = cur[i] - paeth(a, b, c);
  }
}
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) { const v = row[i]; s += v < 128 ? v : 256 - v; }
  return s;
}
function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) { seen[pair] = stamp; n++; }
  }
  return n;
}
// Filter whole image: choice is a fixed type, 'minsum' or 'pairs'.
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [0, 1, 2, 3, 4].map(() => new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      const cost = choice === 'minsum' ? signedSum(trial[t]) : pairsOf(trial[t], seen, ++stamp);
      if (cost < best) { best = cost; type = t; }
    }
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}

// ---------- DEFLATE tables (RFC 1951) ----------
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_CODE_OF = new Int16Array(259);
const LEN_EXTRA_OF = new Int16Array(259);
for (let c = 0; c < 29; c++) {
  const base = LEN_BASE[c];
  const end = c === 28 ? 258 : LEN_BASE[c + 1] - 1;
  for (let l = base; l <= end; l++) { LEN_CODE_OF[l] = 257 + c; LEN_EXTRA_OF[l] = LEN_EXTRA[c]; }
}
const DIST_CODE_OF = new Int16Array(32769);
const DIST_EXTRA_OF = new Int16Array(32769);
for (let c = 0; c < 30; c++) {
  const base = DIST_BASE[c];
  const end = c === 29 ? 32768 : DIST_BASE[c + 1] - 1;
  for (let d = base; d <= end; d++) { DIST_CODE_OF[d] = c; DIST_EXTRA_OF[d] = DIST_EXTRA[c]; }
}
// Length-code boundaries: the lengths where the length symbol changes, plus 258.
const LEN_BOUNDS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];

// ---------- Huffman code lengths from frequencies (length-limited, zlib-style) ----------
function buildLengths(freq, maxBits) {
  const n = freq.length;
  const lens = new Int16Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lens;
  if (syms.length === 1) {
    lens[syms[0]] = 1;
    // Need a second code for a valid prefix code: give length 1 to another symbol.
    const other = syms[0] === 0 ? 1 : 0;
    if (other < n) lens[other] = 1;
    return lens;
  }
  // Binary heap of tree nodes: [freq, symbol-or--1, left, right, depth]
  const heap = [];
  const nodes = [];
  const push = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (nodes[heap[p]][0] <= nodes[heap[i]][0]) break;
      const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && nodes[heap[l]][0] < nodes[heap[m]][0]) m = l;
        if (r < heap.length && nodes[heap[r]][0] < nodes[heap[m]][0]) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
      }
    }
    return top;
  };
  for (const s of syms) { nodes.push([freq[s], s, -1, -1]); push(nodes.length - 1); }
  while (heap.length > 1) {
    const a = pop(), b = pop();
    nodes.push([nodes[a][0] + nodes[b][0], -1, a, b]);
    push(nodes.length - 1);
  }
  const root = heap[0];
  const depth = new Int16Array(nodes.length);
  const stack = [root];
  let maxDepth = 0;
  while (stack.length) {
    const u = stack.pop();
    const nd = nodes[u];
    if (nd[1] >= 0) {
      lens[nd[1]] = depth[u];
      if (depth[u] > maxDepth) maxDepth = depth[u];
    } else {
      depth[nd[2]] = depth[u] + 1; depth[nd[3]] = depth[u] + 1;
      stack.push(nd[2]); stack.push(nd[3]);
    }
  }
  if (maxDepth <= maxBits) return lens;
  // Length limiting (zlib gen_bitlen): clamp overlong depths to maxBits and
  // count them as overflow, then move leaves down until the code is complete:
  // each step takes one leaf from the longest non-max length, gives it a
  // brother one level down, and drops one clamped code from maxBits.
  const bl = new Int32Array(maxBits + 1);
  let overflow = 0;
  for (const s of syms) {
    if (lens[s] > maxBits) { bl[maxBits]++; overflow++; }
    else bl[lens[s]]++;
  }
  do {
    let bits = maxBits - 1;
    while (bl[bits] === 0) bits--;
    bl[bits]--;
    bl[bits + 1] += 2;
    bl[maxBits]--;
    overflow -= 2;
  } while (overflow > 0);
  // Reassign lengths: most frequent symbols get the shortest lengths.
  const order = [...syms].sort((a, b) => freq[b] - freq[a] || a - b);
  let k = 0;
  for (let l = 1; l <= maxBits; l++) {
    for (let j = 0; j < bl[l]; j++) lens[order[k++]] = l;
  }
  // GUARD (R4): the clamp-and-rebalance loop above does NOT guarantee a
  // complete prefix code for every frequency distribution — e.g. clFreq
  // [55,1,1,2,2,15,11,11,7,18,59,55,0,0,0,0,1,11,1] with maxBits 7 yields
  // Kraft sum 129/128 (oversubscribed), which zlib rejects with "invalid
  // code lengths set" and costs the whole entry (passed=0). Validate the
  // Kraft sum in exact integer arithmetic (sum of 2^(maxBits-len) must
  // equal 2^maxBits); if it is not 1, replace the lengths with a balanced
  // complete code (most frequent symbols shortest), which is complete by
  // construction: with L=ceil(log2(n)) and a=2^L-n symbols at length L-1,
  // Kraft = (2a + (n-a)) / 2^L = 1, and L <= maxBits for every caller
  // (lit n<=288/maxBits 15, dist n<=30/15, code-length n<=19/7).
  // This sits inside buildLengths so it covers EVERY call site (lit,
  // dist, and code-length code) with no call-site changes; the plain
  // Huffman path above is complete by construction and needs no repair.
  // When the sum is already 1 this is a pure no-op (practice bytes
  // unchanged). A repaired block is slightly larger, never invalid.
  let kraft = 0;
  for (const s of syms) kraft += 1 << (maxBits - lens[s]);
  if (kraft !== (1 << maxBits)) {
    const L = Math.ceil(Math.log2(syms.length));
    const a = (1 << L) - syms.length;
    for (let i = 0; i < order.length; i++) lens[order[i]] = i < a ? L - 1 : L;
  }
  return lens;
}
function canonicalCodes(lens) {
  const max = Math.max(...lens);
  const blCount = new Int32Array(max + 1);
  for (let i = 0; i < lens.length; i++) if (lens[i] > 0) blCount[lens[i]]++;
  const next = new Int32Array(max + 1);
  let code = 0;
  for (let b = 1; b <= max; b++) { code = (code + blCount[b - 1]) << 1; next[b] = code; }
  const codes = new Int32Array(lens.length);
  for (let i = 0; i < lens.length; i++) if (lens[i] > 0) codes[i] = next[lens[i]]++;
  return codes;
}
// Reverse bits (DEFLATE writes Huffman codes MSB-first within the code).
function revBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}

// ---------- bit writer ----------
class BitWriter {
  constructor(cap) { this.buf = new Uint8Array(cap); this.pos = 0; this.bitBuf = 0; this.bitCnt = 0; }
  grow(need) {
    if (this.pos + need + 8 > this.buf.length) {
      const nb = new Uint8Array(Math.max(this.buf.length * 2, this.pos + need + 1024));
      nb.set(this.buf.subarray(0, this.pos));
      this.buf = nb;
    }
  }
  bits(v, n) {
    this.bitBuf |= (v << this.bitCnt) >>> 0;
    this.bitCnt += n;
    while (this.bitCnt >= 8) {
      this.grow(1);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8; this.bitCnt -= 8;
    }
  }
  huff(code, len) { this.bits(revBits(code, len), len); }
  finish() {
    if (this.bitCnt > 0) { this.grow(1); this.buf[this.pos++] = this.bitBuf & 0xff; this.bitBuf = 0; this.bitCnt = 0; }
    return this.buf.subarray(0, this.pos);
  }
}

// Fixed Huffman tables (RFC 1951).
const FIX_LIT_LEN = new Int16Array(288);
const FIX_LIT_CODE = new Int16Array(288);
{
  for (let i = 0; i < 288; i++) FIX_LIT_LEN[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  const c = canonicalCodes(FIX_LIT_LEN);
  FIX_LIT_CODE.set(c);
}
const FIX_DIST_LEN = new Int16Array(30).fill(5);
const FIX_DIST_CODE = canonicalCodes(FIX_DIST_LEN);

// Encode one parsed block (arrays of ops) with given lit/dist lengths+codes.
function encodeBlockOps(bw, ops, litLen, litCode, distLen, distCode) {
  for (let k = 0; k < ops.length; k++) {
    const op = ops[k];
    if (op >= 0) { bw.huff(litCode[op], litLen[op]); }
    else {
      const len = -op >> 16, dist = -op & 0xffff;
      const lc = LEN_CODE_OF[len];
      bw.huff(litCode[lc], litLen[lc]);
      if (LEN_EXTRA_OF[len]) bw.bits(len - LEN_BASE[lc - 257], LEN_EXTRA_OF[len]);
      const dc = DIST_CODE_OF[dist];
      bw.huff(distCode[dc], distLen[dc]);
      if (DIST_EXTRA_OF[dist]) bw.bits(dist - DIST_BASE[dc], DIST_EXTRA_OF[dist]);
    }
  }
  bw.huff(litCode[256], litLen[256]);
}

// RLE-encode the lit+dist code-length sequence for a dynamic block header.
function rleCodeLens(lens) {
  const out = [];
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    let run = 1;
    while (i + run < lens.length && lens[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const t = Math.min(r, 138); out.push([18, t - 11]); r -= t; }
      if (r >= 3) { out.push([17, r - 3]); r = 0; }
      while (r > 0) { out.push([0, 0]); r--; }
    } else {
      out.push([v, 0]);
      let r = run - 1;
      while (r >= 3) { const t = Math.min(r, 6); out.push([16, t - 3]); r -= t; }
      while (r > 0) { out.push([v, 0]); r--; }
    }
    i += run;
  }
  return out;
}
const CLEN_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function dynamicHeader(litLen, distLen) {
  let hlit = 288;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const all = new Int16Array(hlit + hdist);
  all.set(litLen.subarray(0, hlit), 0);
  all.set(distLen.subarray(0, hdist), hlit);
  const rle = rleCodeLens(all);
  const clFreq = new Int32Array(19);
  for (const [s] of rle) clFreq[s]++;
  const clLen = buildLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CLEN_ORDER[hclen - 1]] === 0) hclen--;
  let headerBits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const [s, extra] of rle) {
    headerBits += clLen[s];
    if (s === 16) headerBits += 2;
    else if (s === 17) headerBits += 3;
    else if (s === 18) headerBits += 7;
  }
  return { hlit, hdist, hclen, clLen, clCode, rle, headerBits };
}
function encodeBlockDynamic(bw, isLast, ops, litLen, distLen) {
  const hdr = dynamicHeader(litLen, distLen);
  const litCode = canonicalCodes(litLen);
  const distCode = canonicalCodes(distLen);
  bw.bits(isLast ? 1 : 0, 1);
  bw.bits(2, 2);
  bw.bits(hdr.hlit - 257, 5);
  bw.bits(hdr.hdist - 1, 5);
  bw.bits(hdr.hclen - 4, 4);
  for (let i = 0; i < hdr.hclen; i++) bw.bits(hdr.clLen[CLEN_ORDER[i]], 3);
  for (const [s, extra] of hdr.rle) {
    bw.huff(hdr.clCode[s], hdr.clLen[s]);
    if (s === 16) bw.bits(extra, 2);
    else if (s === 17) bw.bits(extra, 3);
    else if (s === 18) bw.bits(extra, 7);
  }
  encodeBlockOps(bw, ops, litLen, litCode, distLen, distCode);
}
// Exact bit cost of encoding ops with the given tables (excluding the 3
// block-header bits for fixed, including them for dynamic via headerBits).
function opsBitCost(ops, litLen, distLen) {
  let bits = litLen[256];
  for (let k = 0; k < ops.length; k++) {
    const op = ops[k];
    if (op >= 0) bits += litLen[op];
    else {
      const len = -op >> 16, dist = -op & 0xffff;
      bits += litLen[LEN_CODE_OF[len]] + LEN_EXTRA_OF[len];
      bits += distLen[DIST_CODE_OF[dist]] + DIST_EXTRA_OF[dist];
    }
  }
  return bits;
}
function encodeBlockFixed(bw, isLast, ops) {
  bw.bits(isLast ? 1 : 0, 1);
  bw.bits(1, 2);
  encodeBlockOps(bw, ops, FIX_LIT_LEN, FIX_LIT_CODE, FIX_DIST_LEN, FIX_DIST_CODE);
}

// ---------- LZ77 hash chains ----------
// Chains hold ONLY positions already passed by the query: positions are
// inserted progressively (ensureInserted) as the parse advances, so a query
// at position i never walks past future positions. head/prev are reused
// across blocks and passes; head is reset and `next` rewound per pass.
function makeChains(n) {
  return { head: new Int32Array(32768), prev: new Int32Array(n), next: 0 };
}
function ensureInserted(ch, data, g) {
  while (ch.next < g) {
    const j = ch.next++;
    if (j + 2 < data.length) {
      const h = hashAt(data, j);
      ch.prev[j] = ch.head[h];
      ch.head[h] = j;
    }
  }
}
function hashAt(data, i) {
  const v = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
  return ((v * 2654435761) >>> 17) & 32767;
}
// Longest match at global position i (cap maxLen), walking at most maxChain
// valid candidates. Stops early once a match of goodLen is found: longer
// matches are rarely worth the extra search. Returns {len, dist}.
function longestMatch(data, chains, i, maxLen, maxChain, goodLen, work) {
  const n = data.length;
  if (i + 2 >= n) return { len: 0, dist: 0 };
  let bestLen = 2, bestDist = 0;
  let p = chains.head[hashAt(data, i)];
  let tried = 0;
  while (p >= 0 && tried < maxChain) {
    if (p >= i) { p = chains.prev[p]; continue; }
    const dist = i - p;
    if (dist > 32768) break;
    tried++;
    work.steps++;
    if (data[p + bestLen] !== data[i + bestLen]) { p = chains.prev[p]; continue; }
    let l = 0;
    const cap = Math.min(maxLen, n - i);
    while (l < cap && data[p + l] === data[i + l]) l++;
    if (l > bestLen) {
      bestLen = l; bestDist = dist;
      if (l >= cap || l >= goodLen) break;
    }
    p = chains.prev[p];
  }
  return bestLen >= 3 ? { len: bestLen, dist: bestDist } : { len: 0, dist: 0 };
}
// Pareto match info at position i: for each length-code boundary b, the
// smallest distance achieving a match of at least b, plus the longest length
// and the smallest distance achieving it.
// Scratch reused by boundaryMatches (single-threaded; consumed immediately).
const BM_BD = new Int32Array(LEN_BOUNDS.length);
const BM_BDALL = new Int32Array(259);
function boundaryMatches(data, chains, i, maxLen, maxChain, goodLen, work) {
  const bd = BM_BD.fill(-1);
  // bdAll[l] = smallest distance achieving a match of at least l (3..258).
  // Filled in O(bestLen) total: each length is written once, when the running
  // best first passes it (candidates arrive in increasing distance order).
  const bdAll = BM_BDALL.fill(-1);
  let bestLen = 2, bestDist = 0;
  let p = chains.head[hashAt(data, i)];
  let tried = 0;
  while (p >= 0 && tried < maxChain) {
    if (p >= i) { p = chains.prev[p]; continue; }
    const dist = i - p;
    if (dist > 32768) break;
    tried++;
    work.steps++;
    if (data[p + bestLen] !== data[i + bestLen]) { p = chains.prev[p]; continue; }
    let l = 0;
    const cap = Math.min(maxLen, data.length - i);
    while (l < cap && data[p + l] === data[i + l]) l++;
    if (l > bestLen) {
      for (let b = 0; b < LEN_BOUNDS.length; b++) {
        if (LEN_BOUNDS[b] > bestLen && LEN_BOUNDS[b] <= l) bd[b] = dist;
      }
      for (let L = bestLen + 1; L <= l; L++) bdAll[L] = dist;
      bestLen = l; bestDist = dist;
      if (l >= cap || l >= goodLen) break;
    }
    p = chains.prev[p];
  }
  return { bd, bdAll, bestLen, bestDist };
}

// Greedy parse of one block (global offsets s..s+len): ops are literals
// (>= 0) or -(len << 16 | dist). Also fills frequencies.
function greedyParse(data, chains, s, len, maxChain, work, litFreq, distFreq, winStart) {
  const ops = [];
  const end = s + len;
  chains.head.fill(-1);
  chains.next = winStart;
  let i = s;
  while (i < end) {
    ensureInserted(chains, data, i);
    const m = longestMatch(data, chains, i, Math.min(258, end - i), maxChain, 64, work);
    if (m.len >= 3) {
      ops.push(-((m.len << 16) | m.dist));
      litFreq[LEN_CODE_OF[m.len]]++;
      distFreq[DIST_CODE_OF[m.dist]]++;
      i += m.len;
    } else {
      ops.push(data[i]);
      litFreq[data[i]]++;
      i++;
    }
  }
  litFreq[256]++;
  return ops;
}

// Optimal-parse (DP) one block. litCost/distCost/lenCost are per-symbol bit
// costs (Float64 arrays indexed by symbol / length / distance). Returns ops.
function dpParse(data, chains, s, len, maxChain, work, litCost, distCost, lenCost, winStart, fullRelax) {
  const end = s + len;
  chains.head.fill(-1);
  chains.next = winStart;
  const cost = new Float64Array(len + 1).fill(Infinity);
  const chLen = new Uint16Array(len + 1);
  const chDist = new Int32Array(len + 1);
  cost[0] = 0;
  for (let i = 0; i < len; i++) {
    const ci = cost[i];
    if (!isFinite(ci)) continue;
    const g = s + i;
    // Literal.
    const nc = ci + litCost[data[g]];
    if (nc < cost[i + 1]) { cost[i + 1] = nc; chLen[i + 1] = 0; }
    // Matches.
    const rem = len - i;
    if (rem >= 3 && g + 2 < data.length) {
      ensureInserted(chains, data, g);
      const { bd, bdAll, bestLen, bestDist } = boundaryMatches(data, chains, g, Math.min(258, rem), maxChain, 128, work);
      if (fullRelax || bestLen <= 48) {
        // Short match: relax at every length (exact endpoints matter here).
        for (let L = 3; L <= bestLen && L <= rem; L++) {
          const d = bdAll[L];
          if (d < 0) continue;
          const c2 = ci + lenCost[L] + distCost[d];
          if (c2 < cost[i + L]) { cost[i + L] = c2; chLen[i + L] = L; chDist[i + L] = d; }
        }
      } else {
        // Long match: relax at length-code boundaries and at bestLen.
        for (let b = 0; b < LEN_BOUNDS.length; b++) {
          const L = LEN_BOUNDS[b];
          if (L > rem || L > bestLen || bd[b] < 0) continue;
          const d = bd[b];
          const c2 = ci + lenCost[L] + distCost[d];
          if (c2 < cost[i + L]) { cost[i + L] = c2; chLen[i + L] = L; chDist[i + L] = d; }
        }
        if (bestLen >= 3 && bestLen <= rem && !LEN_BOUNDS.includes(bestLen)) {
          const c2 = ci + lenCost[bestLen] + distCost[bestDist];
          if (c2 < cost[i + bestLen]) { cost[i + bestLen] = c2; chLen[i + bestLen] = bestLen; chDist[i + bestLen] = bestDist; }
        }
      }
    }
  }
  // Backtrack.
  const ops = [];
  let j = len;
  while (j > 0) {
    const L = chLen[j];
    if (L === 0) { ops.push(data[s + j - 1]); j--; }
    else { ops.push(-((L << 16) | chDist[j])); j -= L; }
  }
  ops.reverse();
  return ops;
}

function opsFrequencies(ops, litFreq, distFreq) {
  litFreq.fill(0); distFreq.fill(0);
  for (let k = 0; k < ops.length; k++) {
    const op = ops[k];
    if (op >= 0) litFreq[op]++;
    else {
      const len = -op >> 16, dist = -op & 0xffff;
      litFreq[LEN_CODE_OF[len]]++;
      distFreq[DIST_CODE_OF[dist]]++;
    }
  }
  litFreq[256]++;
}

// Optimal-parse DEFLATE of the whole filtered stream, in row-aligned blocks.
// opts: {maxChain, greedyChain, blockRows, stride, maxSteps}. Returns the
// zlib stream (Uint8Array) or null when the work budget is exceeded.
function optimalDeflate(data, opts) {
  const work = { steps: 0 };
  const chains = makeChains(data.length);
  const n = data.length;
  const stride = opts.stride; // bytes per row including filter byte
  const rows = Math.floor(n / stride);
  const rowsPerBlock = Math.max(1, Math.floor((opts.blockBytes || 65536) / stride));
  const bw = new BitWriter(n + 65536);
  const litFreq = new Int32Array(288);
  const distFreq = new Int32Array(30);
  let offset = 0;
  for (let r0 = 0; r0 < rows; r0 += rowsPerBlock) {
    const r1 = Math.min(rows, r0 + rowsPerBlock);
    const s = r0 * stride;
    const len = (r1 - r0) * stride;
    const isLast = r1 === rows;
    if (work.steps > opts.maxSteps) return null;
    // Pass 1: greedy parse for frequency estimates.
    litFreq.fill(0); distFreq.fill(0);
    greedyParse(data, chains, s, len, opts.greedyChain, work, litFreq, distFreq, Math.max(0, s - 32768));
    const litLen1 = buildLengths(litFreq, 15);
    const distLen1 = buildLengths(distFreq, 15);
    // Per-symbol bit costs for the DP.
    const litCost = new Float64Array(288);
    for (let i = 0; i < 288; i++) litCost[i] = litLen1[i] || 15;
    const distCost = new Float64Array(32769);
    for (let d = 1; d <= 32768; d++) distCost[d] = (distLen1[DIST_CODE_OF[d]] || 15) + DIST_EXTRA_OF[d];
    const lenCost = new Float64Array(259);
    for (let l = 3; l <= 258; l++) lenCost[l] = (litLen1[LEN_CODE_OF[l]] || 15) + LEN_EXTRA_OF[l];
    // Pass 2: DP optimal parse (optionally a second DP pass with costs
    // rebuilt from the first parse's frequencies, keeping the better parse).
    let ops = dpParse(data, chains, s, len, opts.maxChain, work, litCost, distCost, lenCost, Math.max(0, s - 32768), opts.fullRelax);
    if (work.steps > opts.maxSteps) return null;
    // Extra DP passes with costs rebuilt from the previous parse's
    // frequencies (zopfli-style iteration), keeping the better parse.
    const costOf = (o) => {
      opsFrequencies(o, litFreq, distFreq);
      if (distFreq.every((f) => f === 0)) distFreq[0] = 1;
      const ll = buildLengths(litFreq, 15), dl = buildLengths(distFreq, 15);
      return dynamicHeader(ll, dl).headerBits + opsBitCost(o, ll, dl);
    };
    let bestCost = costOf(ops);
    for (let it = 1; it < (opts.iterations || 1); it++) {
      opsFrequencies(ops, litFreq, distFreq);
      const litLen2 = buildLengths(litFreq, 15);
      const distLen2 = buildLengths(distFreq, 15);
      const litCost2 = new Float64Array(288);
      for (let i = 0; i < 288; i++) litCost2[i] = litLen2[i] || 15;
      const distCost2 = new Float64Array(32769);
      for (let d = 1; d <= 32768; d++) distCost2[d] = (distLen2[DIST_CODE_OF[d]] || 15) + DIST_EXTRA_OF[d];
      const lenCost2 = new Float64Array(259);
      for (let l = 3; l <= 258; l++) lenCost2[l] = (litLen2[LEN_CODE_OF[l]] || 15) + LEN_EXTRA_OF[l];
      const ops2 = dpParse(data, chains, s, len, opts.maxChain, work, litCost2, distCost2, lenCost2, Math.max(0, s - 32768), opts.fullRelax);
      if (work.steps > opts.maxSteps) return null;
      const c2 = costOf(ops2);
      if (c2 < bestCost) { bestCost = c2; ops = ops2; }
    }
    // Rebuild Huffman from the DP parse; encode dynamic vs fixed, keep smaller.
    opsFrequencies(ops, litFreq, distFreq);
    if (distFreq.every((f) => f === 0)) distFreq[0] = 1;
    const litLen = buildLengths(litFreq, 15);
    const distLen = buildLengths(distFreq, 15);
    const dynBits = dynamicHeader(litLen, distLen).headerBits + opsBitCost(ops, litLen, distLen);
    const fixBits = 3 + opsBitCost(ops, FIX_LIT_LEN, FIX_DIST_LEN);
    if (dynBits <= fixBits) encodeBlockDynamic(bw, isLast, ops, litLen, distLen);
    else encodeBlockFixed(bw, isLast, ops);
    offset += len;
  }
  void offset;
  const body = bw.finish();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(body, 2);
  new DataView(out.buffer).setUint32(2 + body.length, adler32(data));
  return out;
}

// ---------- form screening + final compression ----------
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ ct: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: [0, 1, 2, 4, 'minsum', 'pairs'] });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 4, 'minsum', 'pairs'] });
  return forms;
}
const chunkBytes = (f) => (f.plte === null ? 0 : 12 + f.plte.length) + (f.trns === null ? 0 : 12 + f.trns.length);

function compressImage(rgba, width, height) {
  const forms = formsOf(rgba);
  let best = null;
  for (const form of forms) {
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const zlib = deflateSync(data, { level: 6, memLevel: 8 });
      const bytes = zlib.length + chunkBytes(form);
      if (best === null || bytes < best.bytes) best = { form, data, bytes };
    }
  }
  const { form, data } = best;
  const z9 = deflateSync(data, { level: 9, memLevel: 8 });
  let idat = z9;
  // Optimal-parse deflate: generous on small (palette/grey) data, cheaper
  // on large RGB/RGBA data. Work-bounded; falls back to zlib 9 on excess.
  const small = form.bpp === 1;
  const opts = small
    ? { stride: width * form.bpp + 1, maxChain: 128, greedyChain: 16, maxSteps: 150000000, fullRelax: false, iterations: 1, blockBytes: 262144 }
    : { stride: width * form.bpp + 1, maxChain: 64, greedyChain: 8, maxSteps: 150000000, fullRelax: false, iterations: 1, blockBytes: 262144 };
  // Optimal-parse deflate; on any failure or work-budget excess, fall back
  // to the zlib level 9 stream (kept when it is smaller).
  let opt = null;
  try { opt = optimalDeflate(data, opts); } catch (e) { opt = null; }
  if (opt !== null && opt.length < idat.length) idat = opt;
  const chunks = [['IHDR', ihdrOf(width, height, form.ct)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// Fallback: fixed-Paeth RGBA + zlib 9 (always valid).
function fallbackPng(rgba, width, height) {
  const samples = rgba;
  const data = filtered(samples, width, height, 4, 4);
  const idat = deflateSync(data, { level: 9, memLevel: 8 });
  return pngOf([['IHDR', ihdrOf(width, height, 6)], ['IDAT', idat], ['IEND', new Uint8Array(0)]]);
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const file = join(I, id, 'image.png');
  let out;
  try {
    const { rgba, width, height } = decodePng(new Uint8Array(readFileSync(file)));
    out = compressImage(rgba, width, height);
  } catch (e) {
    // Last resort: copy input bytes through (valid stored PNG) so the
    // instance is at least answered in format.
    out = new Uint8Array(readFileSync(file));
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), out);
}
