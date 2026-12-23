// Listens to raw samples in a background worker. Sends back the tempo, the beat and the genres.
// Beat: BeatNet (Heydari et al., CC BY 4.0). Genres: Harmonic CNN trained on MSD and MTG-Jamendo
// (Won et al., MIT) and YAMNet (Google, Apache 2.0), stored at 8 bits. Nothing leaves the device.
'use strict';
const TAU = Math.PI * 2;
let man, bin = {}, models = {}, tfReady = null;

// ---------- signal tools ----------
class FFT {
  constructor(n) { this.n = n; this.c = new Float64Array(n / 2); this.s = new Float64Array(n / 2); for (let i = 0; i < n / 2; i++) { this.c[i] = Math.cos(TAU * i / n); this.s[i] = -Math.sin(TAU * i / n); } this.rev = new Uint32Array(n); for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; this.rev[i] = j; } }
  run(re, im) {
    const { n, c, s, rev } = this;
    for (let i = 1; i < n; i++) { const j = rev[i]; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let len = 2; len <= n; len <<= 1) { const h = len >> 1, st = n / len; for (let i = 0; i < n; i += len) for (let k = 0, w = 0; k < h; k++, w += st) { const p = i + k, q = p + h, x = re[q] * c[w] - im[q] * s[w], y = re[q] * s[w] + im[q] * c[w]; re[q] = re[p] - x; im[q] = im[p] - y; re[p] += x; im[p] += y; } }
  }
}
// Magnitudes of a transform of any length (Bluestein)
class OddFFT {
  constructor(n) {
    this.n = n; this.m = 4096; this.f = new FFT(this.m); this.wr = new Float64Array(n); this.wi = new Float64Array(n);
    for (let i = 0; i < n; i++) { const a = Math.PI * ((i * i) % (2 * n)) / n; this.wr[i] = Math.cos(a); this.wi[i] = -Math.sin(a); }
    this.br = new Float64Array(this.m); this.bi = new Float64Array(this.m); this.br[0] = 1;
    for (let i = 1; i < n; i++) { this.br[i] = this.br[this.m - i] = this.wr[i]; this.bi[i] = this.bi[this.m - i] = -this.wi[i]; }
    this.f.run(this.br, this.bi); this.re = new Float64Array(this.m); this.im = new Float64Array(this.m);
  }
  mag(x, out, bins) {
    const { n, m, wr, wi, br, bi, re, im } = this; re.fill(0); im.fill(0);
    for (let i = 0; i < n; i++) { re[i] = x[i] * wr[i]; im[i] = x[i] * wi[i]; }
    this.f.run(re, im);
    for (let i = 0; i < m; i++) { const a = re[i] * br[i] - im[i] * bi[i]; im[i] = -(re[i] * bi[i] + im[i] * br[i]); re[i] = a; }
    this.f.run(re, im);
    for (let i = 0; i < bins; i++) out[i] = Math.hypot(re[i], im[i]) / m;
  }
}
// Changes the sample rate of a stream with a windowed sinc
class Resampler {
  constructor(from, to) { this.step = from / to; const cut = Math.min(1, to / from) * 0.95; this.half = Math.ceil(12 / cut); this.res = 512; this.tab = new Float32Array((this.half + 1) * this.res + 2); for (let i = 0; i < this.tab.length; i++) { const x = i / this.res, w = x < this.half ? 0.5 + 0.5 * Math.cos(Math.PI * x / this.half) : 0; this.tab[i] = (x ? Math.sin(Math.PI * x * cut) / (Math.PI * x) : cut) * w; } this.buf = new Float32Array(0); this.pos = this.half; }
  push(x) {
    const b = new Float32Array(this.buf.length + x.length); b.set(this.buf); b.set(x, this.buf.length); const out = [];
    let p = this.pos;
    for (; p + this.half + 1 < b.length; p += this.step) { const lo = Math.ceil(p - this.half), hi = Math.floor(p + this.half); let s = 0; for (let i = lo; i <= hi; i++) s += b[i] * this.tab[(Math.abs(i - p) * this.res + 0.5) | 0]; out.push(s); }
    const cut = Math.max(0, Math.floor(p) - this.half - 1); this.buf = b.slice(cut); this.pos = p - cut; return Float32Array.from(out);
  }
}

// ---------- beat ----------
const WL = 1411, HOP = 441, FPS = 50, sig = (z) => 1 / (1 + Math.exp(-z));
function half(v) { const s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 31, f = v & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -14 * (f / 1024); }
class BeatNet {
  constructor(spec, buf) {
    this.w = {}; for (const k in spec) { const [o, sh] = spec[k], n = sh.reduce((a, b) => a * b, 1), u = new Uint16Array(buf, o, n); this.w[k] = Float32Array.from(u, half); }
    this.h = [new Float32Array(150), new Float32Array(150)]; this.c = [new Float32Array(150), new Float32Array(150)]; this.g = new Float32Array(600);
  }
  step(f) {
    const w = this.w, x = new Float32Array(262);
    for (let c = 0; c < 2; c++) for (let j = 0; j < 131; j++) { let best = 0; for (let q = 0; q < 2; q++) { let s = w['conv1.bias'][c]; for (let k = 0; k < 10; k++) s += w['conv1.weight'][c * 10 + k] * f[j * 2 + q + k]; if (s > best) best = s; } x[c * 131 + j] = best; }
    let y = new Float32Array(150); const L = w['linear0.weight'], B = w['linear0.bias'];
    for (let i = 0; i < 150; i++) { let s = B[i]; for (let j = 0, p = i * 262; j < 262; j++) s += L[p + j] * x[j]; y[i] = s; }
    for (let l = 0; l < 2; l++) {
      const a = w['lstm.weight_ih_l' + l], b = w['lstm.weight_hh_l' + l], u = w['lstm.bias_ih_l' + l], v = w['lstm.bias_hh_l' + l], h = this.h[l], c = this.c[l], g = this.g;
      for (let i = 0; i < 600; i++) { let s = u[i] + v[i]; for (let j = 0, p = i * 150; j < 150; j++) s += a[p + j] * y[j] + b[p + j] * h[j]; g[i] = s; }
      for (let i = 0; i < 150; i++) { c[i] = sig(g[150 + i]) * c[i] + sig(g[i]) * Math.tanh(g[300 + i]); h[i] = sig(g[450 + i]) * Math.tanh(c[i]); }
      y = h;
    }
    const z = [0, 1, 2].map((i) => { let s = w['linear.bias'][i]; for (let j = 0; j < 150; j++) s += w['linear.weight'][i * 150 + j] * y[j]; return s; }), m = Math.max(...z), e = z.map((q) => Math.exp(q - m));
    return (e[0] + e[1]) / (e[0] + e[1] + e[2]);
  }
}
const win = Float64Array.from({ length: WL }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / (WL - 1)));
const TEMPO_HINT = { 'Drum and bass': 174, Dubstep: 141, 'Hip-hop': 92, House: 125, Techno: 133, 'Tech house': 128, 'Hard techno': 153, Hardcore: 175, Trance: 138 };
class Tempo {
  constructor() { this.fft = new OddFFT(WL); this.mag = new Float64Array(705); this.ring = new Float32Array(0); this.fr = new Float32Array(WL); this.prev = null; this.frames = 0; this.gain2 = 0; this.reset(); }
  reset() { this.env = []; this.flux = []; this.list = []; this.shown = 0; this.off = 0; this.lost = 0; this.twice = 0; }
  push(x) { const b = new Float32Array(this.ring.length + x.length); b.set(this.ring); b.set(x, this.ring.length); let p = 0; for (; p + WL <= b.length; p += HOP) this.frame(b.subarray(p, p + WL)); this.ring = b.slice(p); }
  frame(x) {
    let e = 0; for (let i = 0; i < WL; i++) e += x[i] * x[i]; e /= WL; this.gain2 += (e - this.gain2) * (this.frames < 60 ? 1 / (this.frames + 1) : 0.008); const g = 0.12 / Math.sqrt(this.gain2 + 1e-9);
    for (let i = 0; i < WL; i++) this.fr[i] = x[i] * win[i] * g;
    this.fft.mag(this.fr, this.mag, 705); const fb = man.beat.fb, n = fb.length, f = new Float32Array(n * 2); let fl = 0;
    for (let i = 0; i < n; i++) { const [o, w] = fb[i]; let s = 0; for (let j = 0; j < w.length; j++) s += this.mag[o + j] * w[j]; f[i] = Math.log10(1 + s); if (this.prev) { f[n + i] = Math.max(0, f[i] - this.prev[i]); fl += f[n + i]; } }
    this.prev = f; this.frames++;
    if (bin.beat && !models.beat) models.beat = man.beat.w.map((s) => new BeatNet(s, bin.beat));
    let a = null; if (models.beat) { a = 0; for (const m of models.beat) a += m.step(f); a /= models.beat.length; }
    this.env.push(a); this.flux.push(fl); if (this.env.length > FPS * 12) { this.env.shift(); this.flux.shift(); }
  }
  read(hint) {
    const n0 = this.env.length; if (n0 < FPS * 4) return null;
    // the network needs about a second to settle; until it is there, plain loudness jumps do the job
    let ok = 0; for (let i = n0 - 1; i >= 0 && this.env[i] !== null; i--) ok++;
    const src = ok > FPS * 4.5 ? this.env.slice(n0 - ok + 25) : this.flux.slice(1), long = this.solve(src, hint), short = this.solve(src.slice(-FPS * 6), hint);
    if (!long) return null;
    // a new song or a real change of tempo: the last seconds win over the older ones
    if (short && src.length > FPS * 8 && Math.abs(Math.log2(short.bpm / long.bpm)) > 0.045 && Math.abs(Math.abs(Math.log2(short.bpm / long.bpm)) - 1) > 0.06) { if (++this.lost > 4) { this.env = this.env.slice(-FPS * 6); this.flux = this.flux.slice(-FPS * 6); this.lost = 0; } } else this.lost = 0;
    if (long.conf < 0.1) return { bpm: this.shown, conf: long.conf, ago: long.ago };
    // half and double fit the same music: stay with the first reading, unless the style settles it
    if (hint !== this.hint) { this.hint = hint; if (TEMPO_HINT[hint]) { this.list = []; this.shown = 0; } }
    let now = long.bpm, ago = long.ago; if (this.shown) for (const f of [2, 0.5]) if (Math.abs(Math.log2(now * f / this.shown)) < 0.05) { if (++this.twice > 14) { this.twice = 0; this.list = []; this.shown = 0; } else now *= f; break; } else if (f === 0.5) this.twice = 0;
    // The number on screen follows the average of the last readings, and moves only once they agree
    this.list.push(now); if (this.list.length > 8) this.list.shift(); const all = [...this.list].sort((a, b) => a - b), ref = this.shown || all[all.length >> 1];
    // average only readings that agree, never 70 with 140
    const q = this.list.map((v) => [v, v * 2, v / 2].find((w) => Math.abs(w / ref - 1) < 0.03)).filter(Boolean).sort((a, b) => a - b);
    if (q.length < 2 && !TEMPO_HINT[hint]) { if (this.list.length > 6) { this.list = []; this.shown = 0; } return { bpm: this.shown, conf: long.conf, ago }; }
    if (!q.length) return { bpm: this.shown, conf: long.conf, ago };
    const cut = q.length >> 2, core = q.slice(cut, q.length - cut), mid = core.reduce((a, b) => a + b, 0) / core.length;
    if (!this.shown) { if (this.list.length > 1 || TEMPO_HINT[hint]) this.shown = mid; } else if (Math.abs(mid - Math.round(this.shown)) > 0.6) { if (++this.off > 3) { this.shown = mid; this.off = 0; } } else { this.off = 0; this.shown = Math.round(this.shown) + Math.max(-0.45, Math.min(0.45, mid - Math.round(this.shown))); }
    return { bpm: this.shown, conf: long.conf, ago };
  }
  solve(e, hint) {
    const n = e.length; let m = 0; for (const v of e) m += v / n; const x = Float32Array.from(e, (v) => v - m), L = Math.min(n - 20, 250), A = new Float32Array(L);
    for (let l = 0; l < L; l++) { let s = 0; for (let i = l; i < n; i++) s += x[i] * x[i - l]; A[l] = s / (n - l); }
    if (!(A[0] > 0)) return null;
    const at = (l) => { const i = l | 0; return i + 1 < L ? A[i] * (1 - l + i) + A[i + 1] * (l - i) : null; }, mid = TEMPO_HINT[hint] ?? 120, wide = TEMPO_HINT[hint] ? 0.45 : 0.9;
    let best = 0, bs = -9, raw = 0;
    for (let b = 60; b < 200; b += 0.25) { let s = 0, c = 0; for (let k = 1; k < 5; k++) { const v = at(3000 / b * k); if (v !== null) { s += v; c++; } } if (!c) continue; s /= c; const q = s * Math.exp(-0.5 * (Math.log2(b / mid) / wide) ** 2); if (q > bs) { bs = q; best = b; raw = s; } }
    // sharpen: the tempo whose beats line up best over the whole stretch
    let fb = best, fs = -1, ph = 0;
    for (let b = best * 0.975; b <= best * 1.025; b += 0.03) { let p = 0, ang = 0; for (let h = 1; h < 4; h++) { let c = 0, s = 0; const w = TAU * h * b / 3000; for (let i = 0; i < n; i++) { c += x[i] * Math.cos(w * i); s += x[i] * Math.sin(w * i); } p += c * c + s * s; if (h === 1) ang = Math.atan2(s, c); } if (p > fs) { fs = p; fb = b; ph = ang; } }
    const P = 3000 / fb, last = ((n - 1 - ph / TAU * P) % P + P) % P;
    return { bpm: fb, conf: Math.max(0, raw / A[0]), ago: last / FPS };
  }
}

// ---------- genres ----------
const f512 = new FFT(512), hann = Float64Array.from({ length: 512 }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / 512));
function prepare(name) { // 8-bit weights back to numbers, on the graphics chip
  const m = man[name], buf = bin[name], t = (l) => {
    const n = l.s.reduce((a, b) => a * b, 1), q = new Int8Array(buf, l.q, n), k = new Float32Array(buf, l.k, l.n), w = new Float32Array(n);
    if (l.dw) for (let i = 0; i < n; i++) w[i] = q[i] * k[(i % (l.s[2] * l.s[3])) / l.s[3] | 0]; else for (let i = 0; i < n; i++) w[i] = q[i] * k[i % l.n];
    return { ...l, w: tf.tensor(w, l.s), b: tf.tensor(new Float32Array(buf, l.b, l.n).slice()) };
  };
  if (name === 'yam') return { L: m.L.map(t), mel: new Float32Array(buf, m.mel, 64 * 257), mb: new Float32Array(buf, m.mb, 64), win: new Float32Array(buf, m.win, 400), lo: m.lo, hi: m.hi };
  const fb = []; // the model's own harmonic filters
  for (let h = 1; h < 7; h++) for (let i = 0; i < 128; i++) { const f0 = h * 440 * 2 ** ((24 + i / 2 - 69) / 12), bw = (0.1079 * f0 + 24.7) / m.Q, row = []; let o = -1; for (let j = 0; j < 257; j++) { const f = j * 8000 / 256, v = Math.min(1 - 2 * (f - f0) / bw, 1 + 2 * (f - f0) / bw); if (v > 0) { if (o < 0) o = j; row.push(v); } else if (o >= 0) break; } fb.push([o, row]); }
  return { L: m.L.map((l) => l.map(t)), d1: t(m.d1), d2: t(m.d2), fb, g: m.g, o: m.o };
}
function tagInput(m, x) {
  const T = 313, out = new Float32Array(128 * T * 6), re = new Float64Array(512), im = new Float64Array(512), n = x.length;
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < 512; i++) { let p = t * 256 - 256 + i; if (p < 0) p = -p; if (p >= n) p = 2 * n - 2 - p; re[i] = x[p] * hann[i]; im[i] = 0; }
    f512.run(re, im); for (let j = 0; j < 257; j++) re[j] = re[j] * re[j] + im[j] * im[j];
    for (let h = 0; h < 6; h++) for (let i = 0; i < 128; i++) { const [o, w] = m.fb[h * 128 + i]; let s = 0; if (o >= 0) for (let j = 0; j < w.length; j++) s += re[o + j] * w[j]; out[(i * T + t) * 6 + h] = 10 * Math.log10(Math.max(s, 1e-10)) * m.g[h] + m.o[h]; }
  }
  return out;
}
async function runTags(name, x) {
  const m = models[name] ??= prepare(name), inp = tagInput(m, x);
  const y = tf.tidy(() => {
    let v = tf.tensor(inp, [1, 128, 313, 6]); const cv = (a, l) => tf.add(tf.conv2d(a, l.w, 1, 'same'), l.b);
    m.L.forEach((l, i) => { v = l.length === 1 ? tf.relu(cv(v, l[0])) : tf.relu(tf.add(v, cv(tf.relu(cv(v, l[0])), l[1]))); const p = i < 5 ? [2, 2] : [2, 3]; v = tf.maxPool(v, p, p, 'valid'); });
    v = tf.max(v, [1, 2]); v = tf.relu(tf.add(tf.matMul(v, m.d1.w), m.d1.b)); return tf.sigmoid(tf.add(tf.matMul(v, m.d2.w), m.d2.b));
  });
  const r = await y.data(); y.dispose(); return r;
}
async function runYam(x) {
  const m = models.yam ??= prepare('yam'), N = Math.max(1, Math.floor((x.length - 15600) / 7800) + 1), inp = new Float32Array(N * 96 * 64), re = new Float64Array(512), im = new Float64Array(512);
  for (let k = 0; k < N; k++) for (let t = 0; t < 96; t++) {
    re.fill(0); im.fill(0); for (let i = 0; i < 400; i++) re[i] = (x[k * 7800 + t * 160 + i] || 0) * m.win[i];
    f512.run(re, im); for (let j = 0; j < 257; j++) re[j] = Math.hypot(re[j], im[j]);
    for (let b = 0; b < 64; b++) { let s = m.mb[b]; for (let j = 0, p = b * 257; j < 257; j++) s += m.mel[p + j] * re[j]; inp[(k * 96 + t) * 64 + b] = Math.min(m.hi, Math.max(m.lo, Math.log(s))); }
  }
  const y = tf.tidy(() => {
    let v = tf.tensor(inp, [N, 96, 64, 1]);
    m.L.forEach((l, i) => { if (i === 27) return; const st = i === 0 || [3, 7, 11, 23].includes(i) ? 2 : 1; v = tf.clipByValue(tf.add(l.dw ? tf.depthwiseConv2d(v, l.w, st, 'same') : tf.conv2d(v, l.w, st, 'same'), l.b), 0, l.c); });
    const d = m.L[27]; return tf.mean(tf.sigmoid(tf.add(tf.matMul(tf.mean(v, [1, 2]), d.w), d.b)), 0);
  });
  const r = await y.data(); y.dispose(); return r;
}
// label: tags in each model, and the tempo that the style lives at
const STYLES = {
  House: [['House'], ['house'], ['House music'], [124, 7]], Techno: [[], ['techno'], ['Techno'], [133, 10]], Trance: [[], ['trance'], ['Trance music'], [137, 7]],
  'Drum and bass': [[], [], ['Drum and bass'], [173, 8]], Dubstep: [[], [], ['Dubstep'], [141, 6]], Electro: [['electro'], [], ['Electronic dance music'], [122, 10]],
  Electronic: [['electronic', 'electronica'], ['electronic'], ['Electronic music', 'Electronica']], Ambient: [['ambient'], ['ambient'], ['Ambient music']], Chillout: [['chillout', 'chill'], ['chillout', 'downtempo', 'lounge'], []],
  'Hip-hop': [['Hip-Hop'], ['hiphop'], ['Hip hop music']], 'R&B': [['rnb'], [], ['Rhythm and blues']], Soul: [['soul'], [], ['Soul music']], Funk: [['funk'], ['funk'], ['Funk']], Disco: [[], [], ['Disco'], [118, 10]],
  Pop: [['pop'], ['pop'], ['Pop music']], Rock: [['rock', 'classic rock'], ['rock'], ['Rock music']], Indie: [['indie', 'indie rock'], ['indie'], ['Independent music']], Metal: [['metal', 'heavy metal'], ['metal'], ['Heavy metal']], Punk: [['punk'], [], ['Punk rock']],
  Jazz: [['jazz'], ['jazz'], ['Jazz']], Blues: [['blues'], [], ['Blues']], Classical: [[], ['classical'], ['Classical music']], Country: [['country'], [], ['Country']], Folk: [['folk'], ['folk'], ['Folk music']], Reggae: [[], ['reggae'], ['Reggae']],
  Latin: [[], [], ['Music of Latin America', 'Salsa music']], Flamenco: [[], [], ['Flamenco']], Afrobeat: [[], [], ['Afrobeat', 'Music of Africa']], Bollywood: [[], [], ['Music of Bollywood']], Soundtrack: [[], ['soundtrack'], ['Soundtrack music']],
};
const RARE = { Electronic: 0.85, Ambient: 0.92, Flamenco: 0.75, Latin: 0.8, Afrobeat: 0.7, Bollywood: 0.8, Disco: 0.8 }, CLUB = ['House', 'Techno', 'Trance', 'Drum and bass', 'Dubstep', 'Hip-hop', 'Electro', 'Disco'];
function rank(out, bpm) {
  const pick = (name, tags) => { let v = null; if (out[name]) for (const t of tags) v = Math.max(v ?? 0, out[name][man[name].tags.indexOf(t)]); return v; }, r = [], plain = {};
  for (const k in STYLES) {
    const [a, b, c, t] = STYLES[k]; let s = 0, w = 0;
    for (const [name, tags, wt, ref] of [['msd', a, 1, 0.18], ['jam', b, 0.8, 0.35], ['yam', c, 1, 0.05]]) { const v = pick(name, tags); if (v !== null) { s += wt * v / (v + ref); w += wt; } }
    if (!w) continue; s = plain[k] = s / w * (RARE[k] ?? 1);
    if (t && bpm) { const d = Math.min(...[bpm, bpm * 2, bpm / 2].map((q) => Math.abs(q - t[0]))); s *= 0.55 + 0.6 * Math.exp(-0.5 * (d / t[1]) ** 2); }
    r.push([k, s]);
  }
  r.sort((x, y) => y[1] - x[1]);
  // "Electronic" says little: name the exact style first when there is one
  const club = r.find((q) => CLUB.includes(q[0])), e = r.findIndex((q) => q[0] === 'Electronic');
  if (club && club[1] > 0.25 && r.indexOf(club) > e && club[1] > r[e][1] * 0.42) { const [x] = r.splice(e, 1); const at = r.indexOf(club); if (r.slice(0, at).every((q) => q[1] - club[1] < 0.12)) { r.splice(at, 1); r.unshift(club); } r.splice(1, 0, x); }
  // House and techno both strong at a house tempo is tech house
  const h = r.find((q) => q[0] === 'House'), t = r.find((q) => q[0] === 'Techno');
  if (h && t && bpm > 119 && bpm < 134 && Math.min(h[1], t[1]) > 0.3 && Math.min(h[1], t[1]) > Math.max(h[1], t[1]) * 0.6 && Math.max(h[1], t[1]) >= r[0][1] - 0.12) r.unshift(['Tech house', Math.max(r[0][1], (h[1] + t[1]) / 2 + 0.1)]);
  // Fast club music. The models were trained before hard techno had a name, so the tempo settles which kind it is.
  const fast = bpm >= 71.5 && bpm <= 100 ? bpm * 2 : bpm, club4 = Math.max(plain.Electronic ?? 0, plain.Techno ?? 0, plain.House ?? 0, plain.Electro ?? 0), other = Math.max(...['Rock', 'Metal', 'Punk', 'Pop', 'Indie', 'Hip-hop', 'R&B', 'Soul', 'Funk', 'Jazz', 'Blues', 'Classical', 'Country', 'Folk', 'Reggae', 'Latin', 'Flamenco', 'Soundtrack', 'Ambient', 'Chillout'].map((k) => plain[k] ?? 0));
  const four = Math.max(plain.Techno ?? 0, plain.House ?? 0, (plain.Electro ?? 0) * 0.8), name = fast >= 143 && fast < 165 ? 'Hard techno' : fast >= 165 && fast <= 200 ? 'Hardcore' : null;
  if (name && club4 > 0.35 && club4 > other * 1.1 && four > (bpm < 101 ? 0.35 : 0.18) && (plain['Drum and bass'] ?? 0) < four * 0.8 && (plain.Dubstep ?? 0) < four && !((plain.Trance ?? 0) > four * 1.15 && fast < 152)) {
    const rest = r.filter((q) => !['Electro', 'House', 'Drum and bass', 'Dubstep'].includes(q[0]) || q[1] > club4), i = rest.findIndex((q) => q[0] === 'Techno'); if (i > 0) rest.unshift(...rest.splice(i, 1)); return [[name, Math.max(r[0][1], club4)], ...rest];
  }
  return r;
}

// ---------- the session ----------
let S = null;
function begin(rate) { S = { a: new Resampler(rate, 22050), b: new Resampler(rate, 16000), tempo: new Tempo(), pcm: new Float32Array(16000 * 5), have: 0, heard: 0, next: 5, sum: null, count: 0, recent: [], lock: null, doubt: 0, quiet: 0, tick: 0, busy: false, level: 0 }; }
function song() { S.heard = 0; S.next = 5; S.sum = null; S.count = 0; S.recent = []; S.lock = null; S.doubt = 0; postMessage({ type: 'new' }); }
const mix = (list) => { const o = {}; for (const n of ['msd', 'jam', 'yam']) { const h = list.filter((q) => q[n]); if (h.length) { o[n] = new Float32Array(h[0][n].length); for (const q of h) for (let i = 0; i < o[n].length; i++) o[n][i] += q[n][i] / h.length; } } return o; };
async function listen(x, when) {
  if (!S) return; let e = 0; for (const v of x) e += v * v; const rms = Math.sqrt(e / x.length); S.level += (rms - S.level) * 0.2; const dt = x.length / S.a.step / 22050;
  const calm = rms < 0.0009; S.quiet = calm ? S.quiet + dt : 0;
  S.tempo.push(S.a.push(x)); const y = S.b.push(x); S.pcm.copyWithin(0, y.length); S.pcm.set(y, S.pcm.length - y.length); S.have += dt; if (!calm) S.heard += dt;
  if (S.quiet > 2.5) { if (S.heard || S.lock) { S.tempo.reset(); song(); } S.heard = 0; }
  if ((S.tick += dt) >= 0.5) { S.tick = 0; const t = S.quiet > 1 ? null : S.tempo.read(S.lock?.[0]); postMessage({ type: 'beat', bpm: t?.bpm || 0, conf: t?.conf || 0, ago: t?.ago || 0, when, quiet: S.quiet > 1.5 }); }
  if (S.heard >= S.next && !S.busy && tfReady && (bin.yam || bin.msd || bin.jam)) { const me = S; S.next = S.heard + (S.lock ? 5 : 2.5); S.busy = true; try { await judge(me); } catch (err) { postMessage({ type: 'error', text: String(err.message || err) }); } me.busy = false; }
}
async function judge(me) {
  const x = me.pcm.slice(); let e = 0; for (const v of x) e += v * v; const g = 0.12 / Math.sqrt(e / x.length + 1e-9); for (let i = 0; i < x.length; i++) x[i] *= g;
  const o = {}; if (bin.yam) o.yam = await runYam(x); if (bin.msd) o.msd = await runTags('msd', x); if (bin.jam) o.jam = await runTags('jam', x);
  if (S !== me || !me.heard) return; me.recent.push(o); if (me.recent.length > 5) me.recent.shift();
  const all = bin.yam && bin.msd && bin.jam, r = rank(mix(me.recent), me.tempo.shown), sure = r[0][1], gap = sure - (['Tech house', 'Hard techno', 'Hardcore'].includes(r[0][0]) ? r.find((q) => !['Tech house', 'Hard techno', 'Hardcore', 'House', 'Techno', 'Electronic', 'Electro', 'Trance'].includes(q[0])) : r[1])[1];
  if (!me.lock) { const n = me.recent.length; if (all && ((sure > 0.42 && gap > 0.07) || (sure > 0.3 && n >= 3) || n >= 5)) { me.lock = r.slice(0, 3).filter((q, i) => !i || q[1] > sure * 0.3).map((q) => q[0]); me.recent = me.recent.slice(-3); } }
  else { // only a clearly different song changes it
    const now = rank(mix(me.recent.slice(-3)), me.tempo.shown), old = (now.find((q) => q[0] === me.lock[0]) ?? now.find((q) => me.lock.includes(q[0])) ?? [0, 0])[1]; me.doubt = now[0][1] > 0.4 && old < now[0][1] * 0.5 && !me.lock.includes(now[0][0]) ? me.doubt + 1 : 0;
    if (me.doubt > 2) { me.lock = now.slice(0, 3).filter((q, i) => !i || q[1] > now[0][1] * 0.3).map((q) => q[0]); me.doubt = 0; }
  }
  postMessage({ type: 'genre', lock: me.lock, scores: r.slice(0, 5), bpm: me.tempo.shown });
}
let line = Promise.resolve();
onmessage = ({ data: d }) => {
  if (d.type === 'init') { man = d.man; try { importScripts(d.tf); tfReady = false; tf.ready().then(() => { tfReady = tf.getBackend(); postMessage({ type: 'ready', backend: tfReady }); }); } catch (e) { postMessage({ type: 'error', text: 'runtime: ' + (e.message || e) }); } }
  else if (d.type === 'model') bin[d.name] = d.buf;
  else if (d.type === 'start') begin(d.rate);
  else if (d.type === 'audio') listen(d.pcm, d.when);
  else if (d.type === 'stop') S = null;
  else if (d.type === 'probe') (async () => { postMessage({ type: 'probe', yam: await runYam(d.pcm), msd: await runTags('msd', d.pcm), jam: await runTags('jam', d.pcm) }); })().catch((e) => postMessage({ type: 'error', text: String(e.stack || e) }));
};
