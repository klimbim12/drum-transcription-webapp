/* Drum transcription engine: madmom-compatible log-filtered spectrogram, ADTOF Frame_RNN inference
   (CNN in TensorFlow.js, BiGRU in plain JS), madmom-style peak picking, beat grid, quantization. */
(function (G) {
  'use strict';
  const SR = 44100, HOP = 441, FS = 2048, NB = 84;
  const CLASSES = ['K', 'S', 'T', 'H', 'C'];
  const THRESH = [0.22, 0.24, 0.32, 0.22, 0.30];

  // ---------- FFT (radix-2, in place) ----------
  function makeFFT(n) {
    const rev = new Uint32Array(n), lg = Math.log2(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < lg; b++) r |= ((i >> b) & 1) << (lg - 1 - b); rev[i] = r; }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
    return function (re, im) {
      for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let s = 0; s < n; s += size) {
          for (let k = 0; k < half; k++) {
            const wr = cos[k * step], wi = sin[k * step], a = s + k, b = a + half;
            const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
            re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
          }
        }
      }
    };
  }

  // Returns {log: Float32Array(T*84) log10(1+x), lin: Float32Array(T*84) filtered magnitude, T}
  async function spectrogram(x, fb, onProgress) {
    const T = Math.ceil(x.length / HOP);
    const fft = makeFFT(FS), win = new Float64Array(FS);
    for (let i = 0; i < FS; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FS - 1));
    const re = new Float64Array(FS), im = new Float64Array(FS), mag = new Float64Array(FS / 2);
    const log = new Float32Array(T * NB), lin = new Float32Array(T * NB);
    for (let t = 0; t < T; t++) {
      const start = t * HOP - FS / 2;
      for (let i = 0; i < FS; i++) { const j = start + i; re[i] = (j >= 0 && j < x.length ? x[j] : 0) * win[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < FS / 2; k++) mag[k] = Math.hypot(re[k], im[k]);
      for (let b = 0; b < NB; b++) {
        const [s, w] = fb[b]; let acc = 0;
        for (let i = 0; i < w.length; i++) acc += mag[s + i] * w[i];
        lin[t * NB + b] = acc; log[t * NB + b] = Math.log10(acc + 1);
      }
      if (onProgress && t % 2000 === 0) { onProgress(t / T); await new Promise(r => setTimeout(r, 0)); }
    }
    return { log, lin, T };
  }

  // ---------- model ----------
  function loadWeights(manifest, buffer) {
    const f = new Float32Array(buffer); let o = 0; const W = {};
    for (const m of manifest) { const n = m.shape.reduce((a, b) => a * b, 1); W[m.name] = { shape: m.shape, data: f.subarray(o, o + n) }; o += n; }
    return W;
  }
  function getByPrefix(W, prefix) { return Object.keys(W).filter(k => k.startsWith(prefix)); }

  // CNN part with tfjs: input logspec (T x 84) -> features (T x 640)
  async function cnnFeatures(tf, W, log, T, onProgress) {
    const names = Object.keys(W);
    const conv = ['conv10', 'conv20', 'conv11', 'conv21'];
    const bns = ['batch_normalization', 'batch_normalization_1', 'batch_normalization_2', 'batch_normalization_3'];
    const t = {};
    tf.tidy(() => {
      conv.forEach(c => { t[c + 'k'] = tf.keep(tf.tensor(W[c + '/kernel:0'].data, W[c + '/kernel:0'].shape)); t[c + 'b'] = tf.keep(tf.tensor(W[c + '/bias:0'].data)); });
      bns.forEach(b => ['gamma', 'beta', 'moving_mean', 'moving_variance'].forEach(p => { t[b + p] = tf.keep(tf.tensor(W[b + '/' + p + ':0'].data)); }));
    });
    const out = new Float32Array(T * 640);
    const CH = 1500, M = 8;
    for (let s = 0; s < T; s += CH) {
      const a = Math.max(0, s - M), e = Math.min(T, s + CH + M);
      const res = tf.tidy(() => {
        let x = tf.tensor4d(log.subarray(a * NB, e * NB), [1, e - a, NB, 1]);
        for (let i = 0; i < 4; i++) {
          x = tf.relu(tf.add(tf.conv2d(x, t[conv[i] + 'k'], 1, 'same'), t[conv[i] + 'b']));
          const b = bns[i];
          x = tf.batchNorm(x, t[b + 'moving_mean'], t[b + 'moving_variance'], t[b + 'beta'], t[b + 'gamma'], 0.001);
          if (i % 2 === 1) x = tf.maxPool(x, [1, 3], [1, 3], 'same');
        }
        return x.reshape([e - a, 640]);
      });
      const d = await res.data(); res.dispose();
      const off = s - a, n = Math.min(CH, T - s);
      out.set(d.subarray(off * 640, (off + n) * 640), s * 640);
      if (onProgress) onProgress(Math.min(1, (s + CH) / T));
      await new Promise(r => setTimeout(r, 0));
    }
    Object.values(t).forEach(v => v.dispose());
    return out;
  }

  // GRU (Keras, reset_after=True). x: T x inDim (Float32Array). returns T x units
  function gruLayer(tf, x, T, inDim, k, rk, bias, units, reverse) {
    const u3 = units * 3;
    const xp = tf.tidy(() => tf.add(tf.matMul(tf.tensor2d(x, [T, inDim]), tf.tensor2d(k, [inDim, u3])), tf.tensor1d(bias.subarray(0, u3))));
    const X = xp.dataSync(); xp.dispose();
    const rb = bias.subarray(u3, 2 * u3);
    const out = new Float32Array(T * units), h = new Float32Array(units), inner = new Float32Array(u3);
    for (let step = 0; step < T; step++) {
      const t = reverse ? T - 1 - step : step;
      for (let j = 0; j < u3; j++) inner[j] = rb[j];
      for (let i = 0; i < units; i++) { const hi = h[i]; if (hi === 0) continue; const row = i * u3; for (let j = 0; j < u3; j++) inner[j] += hi * rk[row + j]; }
      const base = t * u3;
      for (let j = 0; j < units; j++) {
        const z = 1 / (1 + Math.exp(-(X[base + j] + inner[j])));
        const r = 1 / (1 + Math.exp(-(X[base + units + j] + inner[units + j])));
        const hh = Math.tanh(X[base + 2 * units + j] + r * inner[2 * units + j]);
        h[j] = z * h[j] + (1 - z) * hh;
      }
      out.set(h, t * units);
    }
    return out;
  }

  async function runModel(tf, W, log, T, onProgress) {
    const p = onProgress || (() => {});
    let x = await cnnFeatures(tf, W, log, T, f => p(0.6 * f));
    let dim = 640;
    const gruNames = ['bidirectional', 'bidirectional_1', 'bidirectional_2'];
    for (let L = 0; L < 3; L++) {
      const pre = gruNames[L] + '/';
      const fw = getByPrefix(W, pre + 'forward'), bw = getByPrefix(W, pre + 'backward');
      const pick = (arr, s) => W[arr.find(n => n.endsWith(s))].data;
      const f = gruLayer(tf, x, T, dim, pick(fw, '/kernel:0'), pick(fw, 'recurrent_kernel:0'), pick(fw, '/bias:0'), 60, false);
      await new Promise(r => setTimeout(r, 0));
      const b = gruLayer(tf, x, T, dim, pick(bw, '/kernel:0'), pick(bw, 'recurrent_kernel:0'), pick(bw, '/bias:0'), 60, true);
      const y = new Float32Array(T * 120);
      for (let t = 0; t < T; t++) { y.set(f.subarray(t * 60, t * 60 + 60), t * 120); y.set(b.subarray(t * 60, t * 60 + 60), t * 120 + 60); }
      x = y; dim = 120; p(0.6 + 0.13 * (L + 1));
      await new Promise(r => setTimeout(r, 0));
    }
    const dk = W['denseOutput/kernel:0'].data, db = W['denseOutput/bias:0'].data;
    const act = new Float32Array(T * 5);
    for (let t = 0; t < T; t++) for (let c = 0; c < 5; c++) {
      let s = db[c]; for (let i = 0; i < 120; i++) s += x[t * 120 + i] * dk[i * 5 + c];
      act[t * 5 + c] = 1 / (1 + Math.exp(-s));
    }
    p(1);
    return act;
  }

  // ---------- madmom NotePeakPicking (smooth 0, pre_avg .1, post_avg .01, pre_max .02, post_max .01, combine .02) ----------
  function peakPick(act, T, c, thr) {
    const a = new Float32Array(T); for (let t = 0; t < T; t++) a[t] = act[t * 5 + c];
    const preA = 10, postA = 1, preM = 2, postM = 1;
    const det = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      let s = 0; for (let i = t - preA; i <= t + postA; i++) if (i >= 0 && i < T) s += a[i];
      const avg = s / (preA + postA + 1);
      det[t] = a[t] >= avg + thr ? a[t] : 0;
    }
    const peaks = [];
    for (let t = 0; t < T; t++) {
      if (det[t] <= 0) continue;
      let mx = 0; for (let i = t - preM; i <= t + postM; i++) if (i >= 0 && i < T && det[i] > mx) mx = det[i];
      if (det[t] === mx) peaks.push(t);
    }
    // combine within 0.02 s ('left')
    const out = []; let last = -1e9;
    for (const t of peaks) { if ((t - last) / 100 > 0.02) { out.push(t); last = t; } }
    return out;
  }

  // ---------- feature helpers ----------
  function bandIdx(centers, lo, hi) { const r = []; centers.forEach((c, i) => { if (c >= lo && c < hi) r.push(i); }); return r; }
  function levelDb(lin, T, t, idx) { t = Math.max(0, Math.min(T - 1, t)); let s = 0; for (const b of idx) s += lin[t * NB + b] * lin[t * NB + b]; return 10 * Math.log10(s + 1e-9); }
  function median(a) { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }
  function percentile(a, q) { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; }

  // Detect events from activations + spectral features. Returns raw events (time-based, not yet on grid).
  function detectEvents(act, lin, T, centers, audio) {
    const fft16 = audio ? makeFFT(16384) : null;
    const B = {
      mid: bandIdx(centers, 350, 1000), air: bandIdx(centers, 7000, 16000), hi: bandIdx(centers, 3000, 7000),
      low: bandIdx(centers, 40, 120), tom: bandIdx(centers, 60, 450)
    };
    const raw = [];
    CLASSES.forEach((cl, c) => {
      for (const t of peakPick(act, T, c, THRESH[c])) {
        // refine a little: true attack is within the frame; keep frame time
        raw.push({ frame: t, time: t / 100, cls: cl, activation: act[t * 5 + c] });
      }
    });
    raw.sort((a, b) => a.time - b.time);
    // per-class features
    for (const e of raw) {
      const t = e.frame;
      if (e.cls === 'S') { e.level = Math.max(levelDb(lin, T, t, B.mid), levelDb(lin, T, t + 1, B.mid), levelDb(lin, T, t + 2, B.mid)); }
      if (e.cls === 'H' || e.cls === 'C') {
        const on = Math.max(levelDb(lin, T, t, B.air), levelDb(lin, T, t + 1, B.air));
        const pre = levelDb(lin, T, t - 3, B.air);
        const sus = (levelDb(lin, T, t + 9, B.air) + levelDb(lin, T, t + 10, B.air) + levelDb(lin, T, t + 11, B.air)) / 3;
        const tail = (levelDb(lin, T, t + 40, B.air) + levelDb(lin, T, t + 50, B.air)) / 2;
        e.air_on = on; e.hh_drop = on - sus; e.hh_sus = sus - pre; e.tail_drop = on - tail; e.level = on;
      }
      if (e.cls === 'T') {
        // pitch: strongest band 60-450 Hz averaged over 30-130 ms after onset
        let best = -1, bv = -1;
        for (const b of B.tom) { let s = 0; for (let k = 3; k <= 13; k++) { const tt = Math.min(T - 1, t + k); s += lin[tt * NB + b]; } if (s > bv) { bv = s; best = b; } }
        e.pitch = best >= 0 ? centers[best] : 0;
        if (audio) { // finer pitch: 100 ms window from +25 ms, zero-padded FFT, parabolic peak 60-450 Hz
          const N = 16384, L = 4410, st = Math.round((e.time + 0.025) * SR);
          const re = new Float64Array(N), im = new Float64Array(N);
          for (let i = 0; i < L; i++) { const j = st + i; re[i] = (j < audio.length ? audio[j] : 0) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (L - 1))); }
          fft16(re, im);
          const k0 = Math.floor(60 * N / SR), k1 = Math.ceil(450 * N / SR); let bk = k0, bm = -1; const m = k => Math.hypot(re[k], im[k]);
          for (let k = k0; k <= k1; k++) { const v = m(k); if (v > bm) { bm = v; bk = k; } }
          const a = Math.log(m(bk - 1) + 1e-12), b = Math.log(bm + 1e-12), c = Math.log(m(bk + 1) + 1e-12), d = a - 2 * b + c;
          e.pitch = (bk + (d < 0 ? 0.5 * (a - c) / d : 0)) * SR / N;
        }
        e.level = levelDb(lin, T, t + 1, B.tom);
      }
      if (e.cls === 'K') e.level = levelDb(lin, T, t + 1, B.low);
    }
    return raw;
  }

  // Assign instruments & dynamics. Uses whole-track statistics (adaptive thresholds).
  function classify(raw, beatPeriod) {
    const events = [];
    const sn = raw.filter(e => e.cls === 'S').map(e => e.level);
    const snMed = median(sn);
    // tom clustering by pitch (up to 3 groups)
    const toms = raw.filter(e => e.cls === 'T');
    // k-means on log pitch (k = number of distinct pitch bands, max 3)
    const lp = toms.map(e => Math.log2(Math.max(30, e.pitch)));
    const distinct = [...new Set(lp)].sort((x, y) => x - y);
    const k = Math.min(3, distinct.length);
    let cent = k === 0 ? [] : k === 1 ? [distinct[0]] : k === 2 ? [distinct[0], distinct.at(-1)] : [distinct[0], median(lp), distinct.at(-1)];
    for (let it = 0; it < 20 && k > 1; it++) {
      const sum = cent.map(() => 0), cnt = cent.map(() => 0);
      for (const v of lp) { let bi = 0; cent.forEach((c, i) => { if (Math.abs(v - c) < Math.abs(v - cent[bi])) bi = i; }); sum[bi] += v; cnt[bi]++; }
      cent = cent.map((c, i) => cnt[i] ? sum[i] / cnt[i] : c);
    }
    const tomName = pitch => {
      const v = Math.log2(Math.max(30, pitch)); let bi = 0; cent.forEach((c, i) => { if (Math.abs(v - c) < Math.abs(v - cent[bi])) bi = i; });
      if (k <= 1) return 'tom_high';
      if (k === 2) return bi === 0 ? 'tom_floor' : 'tom_high';
      return ['tom_floor', 'tom_mid', 'tom_high'][bi];
    };
    // cymbals: ride if in a run of >=4 cymbal hits with spacing <= 1 beat and moderate tail; crash otherwise
    const cy = raw.filter(e => e.cls === 'C');
    const isRide = new Set();
    let run = [];
    const flush = () => { if (run.length >= 4) { const firstStrong = run[0]; run.forEach((e, i) => { if (i > 0 || run.length > 6) isRide.add(e); }); if (firstStrong.tail_drop < 8) isRide.delete(firstStrong); } run = []; };
    for (const e of cy) { if (run.length && e.time - run.at(-1).time > beatPeriod * 1.05) flush(); run.push(e); }
    flush();
    for (const e of raw) {
      const ev = { time: +e.time.toFixed(3), model_class: e.cls, model_activation: +e.activation.toFixed(3), dynamic: 'normal', articulations: [], confidence: e.activation > (THRESH[CLASSES.indexOf(e.cls)] + 0.2) ? 'high' : 'low' };
      if (e.cls === 'K') ev.instrument = 'kick';
      else if (e.cls === 'S') {
        ev.instrument = 'snare'; ev.level_db = +e.level.toFixed(1);
        if (e.level < snMed - 7) ev.dynamic = 'ghost';
        else if (e.level > snMed + 6) ev.articulations.push('accent');
      } else if (e.cls === 'T') { ev.instrument = tomName(e.pitch); ev.pitch_hz = +e.pitch.toFixed(1); }
      else if (e.cls === 'H') {
        ev.hh_drop_db = +e.hh_drop.toFixed(1); ev.hh_sus_db = +e.hh_sus.toFixed(1);
        // open/half-open only when nothing else in the slot masks the air band
        const masked = raw.some(o => o !== e && 'STC'.includes(o.cls) && Math.abs(o.time - e.time) < 0.035);
        ev.instrument = 'hihat_closed';
        if (!masked && e.hh_sus >= 10) ev.instrument = e.hh_drop < 6 ? 'hihat_open' : e.hh_drop < 10 ? 'hihat_half_open' : 'hihat_closed';
        if (raw.some(o => o.cls === 'C' && Math.abs(o.time - e.time) < 0.035) && e.hh_drop < 10) ev.drop = 'H coincides with a cymbal hit (likely cymbal bleed)';
      } else if (e.cls === 'C') {
        ev.instrument = isRide.has(e) ? 'ride' : 'crash';
        ev.tail_drop_db = +e.tail_drop.toFixed(1);
      }
      events.push(ev);
    }
    // hi-hat duplicates of a cymbal at the same moment (open hat bleeding) are kept only if both strong
    return events;
  }

  // ---------- tempo & beats ----------
  function onsetEnvelope(act, T) {
    const o = new Float32Array(T);
    for (let t = 0; t < T; t++) o[t] = 1.0 * act[t * 5] + 0.8 * act[t * 5 + 1] + 0.5 * act[t * 5 + 3] + 0.5 * act[t * 5 + 2] + 0.6 * act[t * 5 + 4];
    return o;
  }
  function estimateTempo(o, T, hintBpm) {
    // autocorrelation 50..220 BPM
    const minL = Math.floor(6000 / 220), maxL = Math.ceil(6000 / 50);
    const mean = o.reduce((a, b) => a + b, 0) / T;
    const x = Float32Array.from(o, v => v - mean);
    const ac = new Float64Array(maxL + 1);
    for (let L = minL; L <= maxL; L++) { let s = 0; for (let t = 0; t + L < T; t++) s += x[t] * x[t + L]; ac[L] = s; }
    let best = 0, bv = -1e18;
    for (let L = minL; L <= maxL; L++) {
      const bpm = 6000 / L;
      const center = hintBpm || 120;
      const w = Math.exp(-0.5 * Math.pow(Math.log2(bpm / center) / (hintBpm ? 0.15 : 0.9), 2));
      const v = ac[L] * w;
      if (v > bv) { bv = v; best = L; }
    }
    // fine (parabolic) period
    let L = best;
    if (L > minL && L < maxL) { const a = ac[L - 1], b = ac[L], c = ac[L + 1]; const d = (a - 2 * b + c); if (d < 0) L = L + 0.5 * (a - c) / d; }
    return 6000 / L;
  }
  // Ellis dynamic-programming beat tracker on the onset envelope
  function trackBeats(o, T, bpm, tight) {
    const period = 6000 / bpm; tight = tight || 400;
    const score = new Float64Array(T), back = new Int32Array(T).fill(-1);
    // normalize envelope
    let sd = 0; for (let t = 0; t < T; t++) sd += o[t] * o[t]; sd = Math.sqrt(sd / T) || 1;
    for (let t = 0; t < T; t++) {
      const lo = Math.round(t - 2 * period), hi = Math.round(t - period / 2);
      let bv = -1e18, bi = -1;
      for (let p = Math.max(0, lo); p <= hi; p++) {
        const v = score[p] - tight * Math.pow(Math.log((t - p) / period), 2);
        if (v > bv) { bv = v; bi = p; }
      }
      score[t] = o[t] / sd + (bi >= 0 ? Math.max(0, bv) : 0);
      back[t] = bv > 0 ? bi : -1;
    }
    // best end within the last period
    let end = T - 1, ev = -1e18;
    for (let t = Math.max(0, Math.floor(T - period)); t < T; t++) if (score[t] > ev) { ev = score[t]; end = t; }
    const beats = []; let t = end;
    while (t >= 0) { beats.push(t); t = back[t]; }
    beats.reverse();
    return beats.map(f => f / 100);
  }
  function extendBeats(beats, tStart, tEnd) {
    const b = [...beats];
    const per = n => (b[Math.min(b.length - 1, n + 4)] - b[n]) / Math.min(4, b.length - 1 - n) || 0.5;
    while (b[0] > tStart - 0.02) { const p = (b[Math.min(4, b.length - 1)] - b[0]) / Math.min(4, b.length - 1); b.unshift(b[0] - p); }
    while (b[b.length - 1] < tEnd + 0.05) { const n = b.length; const p = (b[n - 1] - b[Math.max(0, n - 5)]) / Math.min(4, n - 1); b.push(b[n - 1] + p); }
    return b.map(v => +v.toFixed(4));
  }
  // choose which beat (mod 4) is the downbeat
  function downbeatPhase(beats, events, beatsPerBar) {
    beatsPerBar = beatsPerBar || 4;
    const near = (t) => { let lo = 0, hi = beats.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (beats[m] < t) lo = m + 1; else hi = m; } let i = lo; if (i > 0 && Math.abs(beats[i - 1] - t) < Math.abs(beats[i] - t)) i--; return Math.abs(beats[i] - t) < 0.07 ? i : -1; };
    const sc = new Float64Array(beatsPerBar);
    for (const e of events) {
      const i = near(e.time); if (i < 0) continue;
      for (let ph = 0; ph < beatsPerBar; ph++) {
        const pos = ((i - ph) % beatsPerBar + beatsPerBar) % beatsPerBar;
        if (e.instrument === 'kick' && pos === 0) sc[ph] += 1;
        if (e.instrument === 'crash' && pos === 0) sc[ph] += 2.5;
        if (e.instrument === 'snare' && e.dynamic !== 'ghost' && (pos === 1 || pos === 3)) sc[ph] += 1;
        if (e.instrument === 'snare' && e.dynamic !== 'ghost' && pos === 0) sc[ph] -= 0.5;
      }
    }
    let best = 0; for (let p = 1; p < beatsPerBar; p++) if (sc[p] > sc[best]) best = p;
    return best;
  }

  // Measure segmentation by DP over beats: 4/4 preferred; 2/4, 3/4 and a pickup only when the drums clearly say so.
  // forced: {beatIndex: beatsInMeasure}
  function segmentMeasures(beats, events, forced) {
    forced = forced || {};
    const nb = beats.length - 1;
    const near = (t) => { let lo = 0, hi = beats.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (beats[m] < t) lo = m + 1; else hi = m; } let i = lo; if (i > 0 && Math.abs(beats[i - 1] - t) < Math.abs(beats[i] - t)) i--; return Math.abs(beats[i] - t) < 0.07 ? i : -1; };
    const D = new Float64Array(beats.length + 8), Sn = new Float64Array(beats.length + 8);
    for (const e of events) {
      if (e.deleted || e.drop) continue;
      const i = near(e.time); if (i < 0) continue;
      if (e.instrument === 'kick') D[i] += 1;
      if (e.instrument === 'crash') D[i] += 2.5;
      if (e.instrument === 'snare' && e.dynamic !== 'ghost') Sn[i] += 1;
    }
    const ms = (i, L) => {
      let v = D[i] - 0.6 * Sn[i];
      if (L === 4) v += Sn[i + 1] + Sn[i + 3];
      else if (L === 2) v += Sn[i + 1];
      else if (L === 3) v += Sn[i + 1] + 0.5 * Sn[i + 2];
      else v += Sn[i + 1] + Sn[i + 3];
      return v;
    };
    const NEG = -1e18, best = new Float64Array(nb + 1).fill(NEG), from = new Int32Array(nb + 1).fill(-1);
    best[0] = 0; from[0] = -1;
    for (let p = 1; p <= Math.min(3, nb); p++) { best[p] = -0.5; from[p] = -2; } // pickup of p beats
    for (let i = 0; i < nb; i++) {
      if (best[i] === NEG) continue;
      const opts = forced[i] ? [forced[i]] : [4, 2, 3];
      for (const L of opts) {
        const j = Math.min(nb, i + L);
        const pen = forced[i] ? -50 : (L === 4 ? 0 : 8);
        const v = best[i] + ms(i, L) - pen;
        if (v > best[j] + 1e-9) { best[j] = v; from[j] = i; }
      }
    }
    const segs = []; let j = nb;
    while (j > 0) { const i = from[j]; if (i === -2) { segs.push({ i: 0, L: j, pickup: true }); break; } if (i < 0) break; segs.push({ i, L: j - i }); j = i; }
    segs.reverse();
    const measures = []; let n = 1;
    for (const s of segs) {
      if (s.pickup) measures.push({ n: 0, beat_idx: 0, beats: s.L, pickup: true, start: beats[0] });
      else measures.push({ n: n++, beat_idx: s.i, beats: s.L, start: beats[s.i], ...(forced[s.i] ? { forced: true } : {}) });
    }
    return measures;
  }

  // ---------- grid & quantization ----------
  // state: {beats:[t], downbeat: index of first downbeat beat, meterOverrides: {measureNo: beats}}
  function buildMeasures(beats, firstDownbeat, overrides, defaultBeats) {
    defaultBeats = defaultBeats || 4;
    const measures = [];
    let i = firstDownbeat % defaultBeats; // allow pickup measure if firstDownbeat>0
    if (i > 0) measures.push({ n: 0, beat_idx: 0, beats: i, pickup: true });
    let n = 1;
    while (i < beats.length - 1) {
      const nb = (overrides && overrides[n]) || defaultBeats;
      if (i + nb > beats.length - 1) { if (i < beats.length - 1) measures.push({ n, beat_idx: i, beats: nb, partial: true }); break; }
      measures.push({ n, beat_idx: i, beats: nb }); i += nb; n++;
    }
    measures.forEach(m => { m.start = beats[m.beat_idx]; });
    return measures;
  }
  const GRIDS = [4, 3, 8, 6];
  const GRID_PENALTY = { 4: 0, 3: 0.006, 8: 0.010, 6: 0.012 }; // seconds-equivalent
  function quantize(events, beats, measures, beatSubdiv) {
    // map each event to beat index + fraction
    const nb = beats.length;
    const beatOf = t => { let lo = 0, hi = nb - 2; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (beats[m] <= t) lo = m; else hi = m - 1; } return lo; };
    const perBeat = new Map();
    for (const e of events) {
      if (e.deleted) continue;
      let b = beatOf(e.time); if (e.time < beats[0]) b = 0;
      const dur = beats[b + 1] - beats[b];
      let frac = (e.time - beats[b]) / dur;
      if (frac > 0.96 && b + 1 < nb - 1) { b += 1; frac = 0; }
      e._b = b; e._frac = Math.max(0, frac); e._dur = dur;
      if (!perBeat.has(b)) perBeat.set(b, []);
      perBeat.get(b).push(e);
    }
    const chosen = {};
    for (const [b, evs] of perBeat) {
      let sub;
      if (beatSubdiv && beatSubdiv[b]) sub = beatSubdiv[b];
      else if (evs.some(e => e.manual)) sub = evs.find(e => e.manual).subdivision || 4;
      else {
        let best = 4, bc = 1e9;
        const err = g => Math.max(...evs.map(e => { const s = e._frac * g; const r = Math.round(s); return Math.abs(s - r) / g * e._dur; }));
        const e4 = err(4);
        for (const g of GRIDS) { const c = err(g) + GRID_PENALTY[g]; if (c < bc - 1e-9) { bc = c; best = g; } }
        // require a clear improvement before leaving 16ths
        if (best !== 4 && !(err(best) < e4 * 0.6 && e4 > 0.022)) best = 4;
        sub = best;
      }
      chosen[b] = sub;
      for (const e of evs) {
        let pos = Math.round(e._frac * sub);
        let bb = b;
        if (pos >= sub) { bb = b + 1; pos = 0; }
        e.beat_index = bb; e.subdivision = pos === 0 && bb !== b ? (chosen[bb] || 4) : sub; e.position = pos;
        e.quant_error_ms = +((e._frac - (pos + (bb !== b ? sub : 0)) / sub) * e._dur * 1000).toFixed(1);
      }
    }
    // measure / beat numbers
    const mOfBeat = new Map();
    measures.forEach(m => { for (let k = 0; k < m.beats; k++) mOfBeat.set(m.beat_idx + k, [m.n, k + 1]); });
    for (const e of events) {
      if (e.deleted) continue;
      const mb = mOfBeat.get(e.beat_index) || [null, null];
      e.measure = mb[0]; e.beat = mb[1];
      delete e._b; delete e._frac; delete e._dur;
    }
    // make subdivisions consistent within a beat (an event rolled to next beat may carry another grid)
    const subOf = {};
    for (const e of events) { if (e.deleted) continue; const s = subOf[e.beat_index]; if (!s || (e.position !== 0 && s !== e.subdivision)) subOf[e.beat_index] = e.subdivision; }
    for (const e of events) { if (e.deleted) continue; const s = subOf[e.beat_index]; if (e.position === 0) e.subdivision = s; }
    return subOf;
  }

  // collapse duplicates (same instrument, same slot) and flag flams (same drum twice within 50 ms)
  function cleanup(events) {
    const key = e => e.beat_index + ':' + (e.position / e.subdivision).toFixed(4) + ':' + e.instrument;
    const seen = new Map(); const out = []; const notes = [];
    for (const e of events) {
      if (e.deleted) continue;
      if (e.drop && !e.manual) { notes.push({ type: 'dropped', time: e.time, measure: e.measure, note: e.drop }); continue; }
      const k = key(e);
      if (seen.has(k)) {
        const o = seen.get(k);
        if (Math.abs(o.time - e.time) < 0.05 && Math.abs(o.time - e.time) >= 0.012 && ['snare', 'tom_high', 'tom_mid', 'tom_floor'].includes(e.instrument)) { // flam
          const keep = o.time < e.time ? e : o; if (!keep.articulations.includes('flam')) keep.articulations.push('flam');
          if (keep !== o) { out[out.indexOf(o)] = keep; seen.set(k, keep); }
        } else if (e.model_activation > o.model_activation && !o.manual) { out[out.indexOf(o)] = e; seen.set(k, e); }
        notes.push({ type: 'duplicate', time: e.time, note: 'merged duplicate ' + e.instrument });
        continue;
      }
      seen.set(k, e); out.push(e);
    }
    // at most two hand-played voices per slot (plus kick / pedal hat)
    const PRI = { snare: 0, tom_high: 1, tom_mid: 1, tom_floor: 1, crash: 2, ride: 3, ride_bell: 3, hihat_open: 4, hihat_half_open: 4, hihat_closed: 5, sticks: 0, cross_stick: 0 };
    const slots = new Map();
    for (const e of out) { if (e.instrument === 'kick' || e.instrument === 'hihat_pedal') continue; const k = e.beat_index + ':' + (e.position / e.subdivision).toFixed(4); if (!slots.has(k)) slots.set(k, []); slots.get(k).push(e); }
    const removed = new Set();
    for (const arr of slots.values()) {
      if (arr.length <= 2) continue;
      arr.sort((a, b) => (b.manual ? 1 : 0) - (a.manual ? 1 : 0) || PRI[a.instrument] - PRI[b.instrument] || b.model_activation - a.model_activation);
      for (const e of arr.slice(2)) { removed.add(e); notes.push({ type: 'dropped', time: e.time, measure: e.measure, note: e.instrument + ' dropped: more than two hand-played voices at once' }); }
    }
    return { events: out.filter(e => !removed.has(e)), notes };
  }

  G.DrumEngine = { SR, HOP, NB, CLASSES, THRESH, spectrogram, loadWeights, runModel, peakPick, detectEvents, classify, onsetEnvelope, estimateTempo, trackBeats, extendBeats, downbeatPhase, segmentMeasures, buildMeasures, quantize, cleanup, median, percentile };
})(typeof globalThis !== 'undefined' ? globalThis : window);
