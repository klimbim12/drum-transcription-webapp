{
'use strict';
const E = window.DrumEngine, S = window.DrumScore;
const $ = s => document.querySelector(s);
const VF = () => window.Vex && (window.Vex.Flow || window.Vex);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtT = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = t - m * 60; return m + ':' + (s < 10 ? '0' : '') + s.toFixed(1); };

const st = {
  title: '', audio: null, audioURL: null, mono: null,
  cache: null,           // {act, lin, T}
  thresholds: E.THRESH.slice(),
  bpm: 0, beats: null, forced: {}, beatSub: {}, sectionEdits: {},
  base: [],              // detected/imported events (unquantized)
  added: [], removed: new Set(),
  events: [], measures: [], byMeasure: new Map(), uncertainties: [], dropped: [],
  sel: null, loop: false, geo: [], useRepeat: false, source: null,
  undo: [], redo: []
};
let model = null, weights = null, fb = null, centers = null, downloads = null;
const inClaude = !!(window.claude && window.claude.use);

// ---------- capability ----------
(async () => { try { if (window.claude && claude.use) downloads = await claude.use('downloads'); } catch (e) { downloads = null; } updateExportButtons(); })();

// ---------- progress ----------
const steps = [['decode', '음원 읽기'], ['spec', '스펙트로그램'], ['model', 'ADTOF 드럼 인식'], ['beats', '템포와 마디'], ['score', '악보 그리기']];
function showProgress(active, frac, note) {
  const box = $('#progress'); box.hidden = false;
  const ai = steps.findIndex(s => s[0] === active);
  box.innerHTML = steps.map((s, i) => `<li class="${i < ai ? 'done' : i === ai ? 'now' : ''}"><span>${esc(s[1])}</span>${i === ai && frac != null ? `<i style="width:${Math.round(frac * 100)}%"></i>` : ''}</li>`).join('') + (note ? `<p>${esc(note)}</p>` : '');
}
function hideProgress() { $('#progress').hidden = true; }
function toast(msg, bad) { const t = $('#toast'); t.textContent = msg; t.className = bad ? 'bad' : ''; t.hidden = false; clearTimeout(toast._t); toast._t = setTimeout(() => t.hidden = true, 4200); }

// ---------- resources ----------
async function loadResources() {
  if (weights) return;
  const get = async (u, type) => { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); if (type === 'b64') { const t = (await r.text()).trim(); const bin = atob(t); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; } return r.json(); };
  const [man, buf, f, c] = await Promise.all([get('model/adtof_manifest.json'), get('model/adtof_weights.b64.txt', 'b64'), get('model/filterbank.json'), get('model/centers.json')]);
  weights = E.loadWeights(man, buf); fb = f; centers = c;
  try { await tf.setBackend('webgl'); await tf.ready(); } catch (e) { await tf.setBackend('cpu'); }
}

// ---------- analysis ----------
async function analyzeFile(file) {
  stopAudio();
  st.title = $('#title').value.trim() || file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
  $('#title').value = st.title;
  setAudio(file);
  try {
    showProgress('decode', null, '모델을 불러오는 중이에요.');
    await loadResources();
    const ab = await file.arrayBuffer();
    const ctx = new OfflineAudioContext(2, 44100, 44100);
    const buf = await ctx.decodeAudioData(ab);
    const n = buf.length, ch = buf.numberOfChannels, mono = new Float32Array(n);
    for (let c = 0; c < ch; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) mono[i] += d[i] / ch; }
    st.mono = mono;
    showProgress('spec', 0);
    const S0 = await E.spectrogram(mono, fb, f => showProgress('spec', f));
    showProgress('model', 0, '드럼 전용 모델(ADTOF)이 킥, 스네어, 탐, 하이햇, 심벌을 찾고 있어요.');
    const t0 = performance.now();
    const act = await E.runModel(tf, weights, S0.log, S0.T, f => showProgress('model', f, '드럼 전용 모델(ADTOF)이 킥, 스네어, 탐, 하이햇, 심벌을 찾고 있어요.'));
    st.cache = { act, lin: S0.lin, T: S0.T, ms: performance.now() - t0 };
    showProgress('beats', null);
    await new Promise(r => setTimeout(r, 0));
    st.beats = null; st.forced = {}; st.beatSub = {}; st.sectionEdits = {}; st.added = []; st.removed = new Set(); st.undo = []; st.redo = [];
    st.source = { kind: 'audio', file: file.name, duration: n / 44100 };
    detect();
    trackTempo();
    showProgress('score', null);
    await new Promise(r => setTimeout(r, 0));
    rebuild();
    hideProgress();
    showWork();
  } catch (err) {
    console.error(err); hideProgress();
    toast('분석하지 못했어요: ' + (err && err.message || err), true);
  }
}

function detect() {
  const c = st.cache; if (!c) return;
  const save = E.THRESH.slice();
  E.THRESH.splice(0, 5, ...st.thresholds);
  const raw = E.detectEvents(c.act, c.lin, c.T, centers, st.mono);
  E.THRESH.splice(0, 5, ...save);
  const bp = st.bpm ? 60 / st.bpm : 0.5;
  st.base = E.classify(raw, bp).map(e => ({ ...e, key: e.instrument + '@' + e.time.toFixed(3) }));
}
function trackTempo(forceBpm) {
  const c = st.cache;
  const hint = forceBpm || +$('#bpmHint').value || 0;
  const o = E.onsetEnvelope(c.act, c.T);
  const bpm = forceBpm || E.estimateTempo(o, c.T, hint || 0);
  let beats = E.trackBeats(o, c.T, bpm);
  const ts = st.base.map(e => e.time);
  beats = E.extendBeats(beats, Math.min(...ts), Math.max(...ts));
  st.beats = beats;
  st.bpm = 60 / E.median(beats.slice(1).map((b, i) => b - beats[i]));
  detect(); // re-classify with the beat period (ride/crash runs)
}

// ---------- rebuild everything from base + edits ----------
function currentEvents() {
  const evs = st.base.filter(e => !st.removed.has(e.key)).map(e => ({ ...e, articulations: [...(e.articulations || [])] }));
  for (const a of st.added) evs.push({ ...a, articulations: [...(a.articulations || [])] });
  evs.sort((a, b) => a.time - b.time);
  return evs;
}
function rebuild() {
  if (!st.beats) return;
  let evs = currentEvents();
  const measures = E.segmentMeasures(st.beats, evs, st.forced);
  E.quantize(evs, st.beats, measures, st.beatSub);
  const cl = E.cleanup(evs);
  evs = cl.events.filter(e => e.measure != null);
  evs.forEach((e, i) => e.id = i);
  if (measures[0] && measures[0].pickup && !evs.some(e => e.measure === 0)) measures.shift();
  st.measures = measures; st.events = evs; st.dropped = cl.notes;
  st.byMeasure = new Map();
  for (const e of evs) { if (!st.byMeasure.has(e.measure)) st.byMeasure.set(e.measure, []); st.byMeasure.get(e.measure).push(e); }
  // trim trailing empty measures
  while (st.measures.length > 1 && !(st.byMeasure.get(st.measures.at(-1).n) || []).length) st.measures.pop();
  if (st.measures.length) st.measures.at(-1).isLast = true;
  assignSections();
  buildUncertainties();
  renderScore();
  renderInfo();
  renderEditor();
}

function assignSections() {
  let label = 0, lastStart = -99;
  const L = i => String.fromCharCode(65 + (i % 26)) + (i >= 26 ? Math.floor(i / 26) : '');
  st.sections = [];
  for (const m of st.measures) {
    delete m.section;
    const evs = st.byMeasure.get(m.n) || [];
    const crash1 = evs.some(e => e.instrument === 'crash' && e.beat === 1 && e.position === 0);
    const auto = m.n === 1 || (crash1 && m.n - lastStart >= 4 && (m.n - lastStart) % 2 === 0);
    const ed = st.sectionEdits[m.n];
    if (ed === '') continue;
    if (ed || (auto && m.n >= 1)) {
      m.section = ed || L(label++); lastStart = m.n;
      st.sections.push({ label: m.section, start_bar: m.n, start_time: +m.start.toFixed(3) });
    }
  }
  st.sections.forEach((s, i) => { s.end_bar = i + 1 < st.sections.length ? st.sections[i + 1].start_bar - 1 : st.measures.at(-1).n; });
}

function buildUncertainties() {
  const U = [];
  const th = {}; E.CLASSES.forEach((c, i) => th[c] = st.thresholds[i]);
  for (const m of st.measures) if (m.beats !== 4 && !m.forced && !m.pickup) U.push({ bars: [m.n], time: m.start.toFixed(2) + 's', type: 'meter', note: `${m.beats}/4 마디로 판단했어요. 앞뒤 마디와 함께 확인해 주세요.` });
  for (const e of st.events) {
    if (e.manual) continue;
    if (e.model_class && e.model_activation < th[e.model_class] + 0.12) U.push({ bars: [e.measure], time: e.time.toFixed(2) + 's', type: 'low_confidence', note: `${S.INST[e.instrument]?.ko || e.instrument} 신뢰도 낮음 (${e.model_activation})`, ev: e.id });
    if (Math.abs(e.quant_error_ms) > 35) U.push({ bars: [e.measure], time: e.time.toFixed(2) + 's', type: 'timing', note: `${S.INST[e.instrument]?.ko || e.instrument}: 박자 격자와 ${Math.round(Math.abs(e.quant_error_ms))}ms 어긋남`, ev: e.id });
  }
  const seen = new Set();
  for (const e of st.events) {
    if ((e.subdivision === 3 || e.subdivision === 6 || e.subdivision === 8) && !e.manual) {
      const k = e.measure + ':' + e.beat; if (seen.has(k)) continue; seen.add(k);
      U.push({ bars: [e.measure], time: e.time.toFixed(2) + 's', type: 'subdivision', note: `${e.beat}박: ${e.subdivision === 8 ? '32분음표' : '셋잇단'}로 기보 (16분보다 잘 맞음)` });
    }
  }
  for (const d of st.dropped) if (d.type === 'dropped') U.push({ bars: [d.measure], time: (+d.time).toFixed(2) + 's', type: 'dropped', note: d.note.replace('H coincides with a cymbal hit (likely cymbal bleed)', '심벌과 겹친 하이햇 감지를 제외 (심벌 잔향 가능성)').replace(/(\w+) dropped: more than two hand-played voices at once/, (_, k) => (S.INST[k]?.ko || k) + ' 제외: 손으로 동시에 칠 수 있는 수(2개) 초과') });
  st.uncertainties = U.sort((a, b) => parseFloat(a.time) - parseFloat(b.time));
}

// ---------- score rendering ----------
function perLine() { return 4; }
function renderScore() {
  const box = $('#score'); const V = VF(); if (!V) return;
  const svgHost = $('#svgHolder'); svgHost.innerHTML = '';
  const width = Math.max(860, box.clientWidth - 2);
  const scale = 0.92;
  const lineH = 150;
  const model = { measures: st.measures, byMeasure: st.byMeasure };
  const opts = { width, scale, perLine: perLine(), lineHeight: lineH, bpm: st.bpm, useRepeat: st.useRepeat, left: 4 };
  const P = S.plan(V, model, opts);
  const r = new V.Renderer(svgHost, V.Renderer.Backends.SVG);
  r.resize(width, P.lines.length * lineH * scale + 30);
  const ctx = r.getContext(); ctx.scale(scale, scale);
  st.geo = S.draw(V, ctx, P, 0, P.lines.length, opts).geo;
  drawOverlay();
}
function drawOverlay() {
  const sel = $('#selBox'), g = st.geo.find(x => x.n === st.sel);
  if (g) { Object.assign(sel.style, { left: g.x + 'px', top: (g.y + 4) + 'px', width: g.w + 'px', height: (g.h - 18) + 'px' }); sel.hidden = false; } else sel.hidden = true;
}

// ---------- info panel ----------
function renderInfo() {
  const n = st.events.length;
  const counts = {}; st.events.forEach(e => counts[e.instrument] = (counts[e.instrument] || 0) + 1);
  $('#stats').innerHTML = [
    ['템포', st.bpm ? '♩ = ' + st.bpm.toFixed(1) : '-'],
    ['마디', st.measures.filter(m => !m.pickup).length],
    ['음표', n],
    ['확인 필요', st.uncertainties.length]
  ].map(([k, v]) => `<div><b>${esc(v)}</b><span>${esc(k)}</span></div>`).join('');
  $('#counts').innerHTML = S.ORDER.filter(k => counts[k]).map(k => `<span>${esc(S.INST[k].ko)} <b>${counts[k]}</b></span>`).join('');
  const types = { meter: '박자표', low_confidence: '낮은 신뢰도', timing: '타이밍', subdivision: '셋잇단/32분', dropped: '제외된 감지' };
  const filt = $('#uFilter').value;
  const list = st.uncertainties.filter(u => !filt || u.type === filt);
  $('#uFilter').innerHTML = `<option value="">전체 (${st.uncertainties.length})</option>` + Object.entries(types).map(([k, v]) => { const c = st.uncertainties.filter(u => u.type === k).length; return c ? `<option value="${k}" ${k === filt ? 'selected' : ''}>${v} (${c})</option>` : ''; }).join('');
  $('#ulist').innerHTML = list.slice(0, 300).map(u => `<li><button data-bar="${u.bars[0]}" data-t="${esc(u.time)}"><b>${u.bars[0]}마디</b> <span>${esc(u.time)}</span> ${esc(u.note)}</button></li>`).join('') + (list.length > 300 ? `<li class="more">외 ${list.length - 300}개는 JSON에 있어요.</li>` : '');
  $('#tempoVal').textContent = st.bpm ? st.bpm.toFixed(1) : '';
  E.CLASSES.forEach((c, i) => { const el = $('#th' + c); if (el) { el.value = st.thresholds[i]; el.disabled = !st.cache; $('#thv' + c).textContent = st.thresholds[i].toFixed(2); } });
}

// ---------- editor (grid for the selected measure) ----------
const ROWS = ['crash', 'ride', 'hihat_open', 'hihat_half_open', 'hihat_closed', 'tom_high', 'tom_mid', 'snare', 'tom_floor', 'kick', 'hihat_pedal'];
function measureByN(n) { return st.measures.find(m => m.n === n); }
function renderEditor() {
  const m = measureByN(st.sel), box = $('#editor');
  if (!m) { box.hidden = true; return; }
  box.hidden = false;
  $('#edTitle').textContent = `${m.n}마디 · ${fmtT(m.start)}`;
  $('#edMeter').value = String(m.beats);
  $('#edSection').value = m.section || '';
  const evs = st.byMeasure.get(m.n) || [];
  const subs = []; for (let k = 0; k < m.beats; k++) { const e = evs.find(x => x.beat === k + 1); subs.push(st.beatSub[m.beat_idx + k] || (e ? e.subdivision : 4)); }
  let h = '<table class="grid"><thead><tr><th></th>';
  subs.forEach((g, k) => { h += `<th colspan="${g}" class="bh"><select data-beat="${k}" aria-label="${k + 1}박 분할">${[[4, '16분'], [3, '셋잇단'], [6, '16분 셋잇단'], [8, '32분']].map(([v, t]) => `<option value="${v}" ${v === g ? 'selected' : ''}>${k + 1}박 ${t}</option>`).join('')}</select></th>`; });
  h += '</tr></thead><tbody>';
  for (const ins of ROWS) {
    h += `<tr><th>${esc(S.INST[ins].ko)}</th>`;
    subs.forEach((g, k) => {
      for (let p = 0; p < g; p++) {
        const e = evs.find(x => x.instrument === ins && x.beat === k + 1 && Math.abs(x.position / x.subdivision - p / g) < 1e-6);
        const cls = e ? (e.dynamic === 'ghost' ? 'on ghost' : (e.articulations || []).includes('accent') ? 'on acc' : 'on') : '';
        const unc = e && st.uncertainties.some(u => u.ev === e.id) ? ' unc' : '';
        h += `<td class="${cls}${unc}${p === 0 ? ' b0' : ''}"><button data-ins="${ins}" data-beat="${k}" data-pos="${p}" data-g="${g}" aria-label="${esc(S.INST[ins].ko)} ${k + 1}박 ${p + 1}/${g}">${e ? (e.dynamic === 'ghost' ? '( )' : (e.articulations || []).includes('accent') ? '>' : '●') : ''}</button></td>`;
      }
    });
    h += '</tr>';
  }
  h += '</tbody></table>';
  $('#gridWrap').innerHTML = h;
}
function snapshot() { return JSON.stringify({ added: st.added, removed: [...st.removed], forced: st.forced, beatSub: st.beatSub, sectionEdits: st.sectionEdits }); }
function restore(s) { const o = JSON.parse(s); st.added = o.added; st.removed = new Set(o.removed); st.forced = o.forced; st.beatSub = o.beatSub; st.sectionEdits = o.sectionEdits; }
function edit(fn) { st.undo.push(snapshot()); if (st.undo.length > 200) st.undo.shift(); st.redo = []; fn(); rebuild(); }
function toggleCell(ins, k, p, g) {
  const m = measureByN(st.sel); if (!m) return;
  const bi = m.beat_idx + k, t0 = st.beats[bi], t1 = st.beats[bi + 1];
  const evs = st.byMeasure.get(m.n) || [];
  const cur = evs.find(x => x.instrument === ins && x.beat === k + 1 && Math.abs(x.position / x.subdivision - p / g) < 1e-6);
  edit(() => {
    st.beatSub[bi] = g;
    const time = +(t0 + (t1 - t0) * p / g).toFixed(4);
    const removeCur = () => { if (cur.manual) st.added = st.added.filter(a => a.key !== cur.key); else st.removed.add(cur.key); };
    if (!cur) st.added.push({ key: 'm' + Date.now() + Math.random().toString(36).slice(2, 6), time, instrument: ins, dynamic: 'normal', articulations: [], manual: true, subdivision: g, model_activation: 1, confidence: 'manual' });
    else if (ins === 'snare' || ins.startsWith('tom')) { // normal -> accent -> ghost -> off
      const acc = (cur.articulations || []).includes('accent');
      removeCur();
      if (cur.dynamic === 'ghost') return;
      const nx = { key: 'm' + Date.now() + Math.random().toString(36).slice(2, 6), time: cur.time, instrument: ins, manual: true, subdivision: g, model_activation: cur.model_activation, confidence: 'manual', articulations: [], dynamic: 'normal' };
      if (!acc) nx.articulations = ['accent']; else nx.dynamic = 'ghost';
      st.added.push(nx);
    } else if (ins === 'kick' || ins === 'hihat_closed' || ins === 'crash' || ins === 'ride') {
      const acc = (cur.articulations || []).includes('accent');
      removeCur();
      if (!acc) st.added.push({ key: 'm' + Date.now(), time: cur.time, instrument: ins, manual: true, subdivision: g, model_activation: cur.model_activation, confidence: 'manual', articulations: ['accent'], dynamic: 'normal' });
    } else removeCur();
  });
}

// ---------- audio ----------
const au = new Audio(); au.preload = 'auto';
try { au.preservesPitch = true; } catch (e) {}
function setAudio(file) { if (st.audioURL) URL.revokeObjectURL(st.audioURL); st.audioURL = URL.createObjectURL(file); au.src = st.audioURL; st.audio = file; $('#playBtn').disabled = false; }
function stopAudio() { au.pause(); }
function measureAt(t) { let m = null; for (const x of st.measures) { if (x.start <= t + 1e-3) m = x; else break; } return m; }
function measureEnd(m) { const i = m.beat_idx + m.beats; return st.beats[Math.min(i, st.beats.length - 1)]; }
async function togglePlay() {
  if (!st.audio) return;
  if (au.paused) { try { await au.play(); } catch (e) { toast('재생을 시작하지 못했어요.', true); } } else au.pause();
}
au.addEventListener('play', () => { $('#playBtn').textContent = '일시정지'; tick(); });
au.addEventListener('pause', () => { $('#playBtn').textContent = '재생'; });
function tick() {
  const t = au.currentTime;
  $('#time').textContent = fmtT(t) + ' / ' + fmtT(au.duration || 0);
  if (st.loop && st.sel != null) {
    const m = measureByN(st.sel); const ls = st.loopRange || [m, m];
    const a = ls[0].start, b = measureEnd(ls[1]);
    if (t >= b || t < a - 0.5) au.currentTime = a;
  }
  const m = measureAt(t), cur = $('#cursor');
  const g = m && st.geo.find(x => x.n === m.n);
  if (g) {
    const k = Math.max(0, Math.min(m.beats - 1, st.beats.findIndex((b, i) => i >= m.beat_idx && st.beats[i + 1] > t) - m.beat_idx));
    const bi = m.beat_idx + k, f = Math.max(0, Math.min(1, (t - st.beats[bi]) / (st.beats[bi + 1] - st.beats[bi])));
    const xs = g.beatX.map((x, i) => x != null ? x : g.noteStart + (g.noteEnd - g.noteStart) * i / m.beats);
    const x0 = xs[k] ?? g.noteStart, x1 = k + 1 < xs.length ? xs[k + 1] : g.noteEnd;
    Object.assign(cur.style, { left: (x0 + (x1 - x0) * f - 4) + 'px', top: (g.y + 8) + 'px', height: (g.h - 26) + 'px' });
    cur.hidden = false;
    if ($('#follow').checked && !au.paused) {
      const box = $('#score'), r = box.getBoundingClientRect(), y = r.top + g.y + window.scrollY;
      const vy = y - window.scrollY;
      if (vy < 90 || vy > window.innerHeight - 160) window.scrollTo({ top: y - 140, behavior: 'smooth' });
    }
  } else cur.hidden = true;
  if (!au.paused) requestAnimationFrame(tick);
}

// ---------- JSON ----------
function toJSON() {
  return {
    title: st.title,
    source_file: st.source && st.source.file,
    generator: 'Drum transcription web app (ADTOF Frame_RNN in TensorFlow.js + madmom-compatible features)',
    analysis: {
      tempo_bpm: +st.bpm.toFixed(2), notated_bpm: Math.round(st.bpm),
      time_signature: summarizeMeter(), measures: st.measures.length,
      grid_offset_note: 'times in seconds from file start; model frame rate 100 fps',
      tools: ['ADTOF Frame_RNN (adtofAll) in TensorFlow.js', 'madmom-compatible log-filtered spectrogram (2048/441, 12 bands/oct)', 'dynamic-programming beat tracker + measure segmentation'],
      thresholds: Object.fromEntries(E.CLASSES.map((c, i) => [c, st.thresholds[i]])),
      ghost_rule: 'snare 350-1000 Hz level more than 7 dB below the track median', hihat_rule: 'open if 7-16 kHz level 90-110 ms after onset >= 10 dB above pre-onset and drops < 6 dB; half-open 6-10 dB; only when nothing else masks the slot', tom_rule: 'pitch 60-450 Hz from 100 ms zero-padded FFT, k-means into floor/mid/high'
    },
    measures: st.measures.map(m => ({ n: m.n, beat_idx: m.beat_idx, beats: m.beats, start: +m.start.toFixed(3), section: m.section || sectionOf(m.n), ...(m.pickup ? { pickup: true } : {}), ...(m.forced ? { forced: true } : {}) })),
    sections: st.sections,
    beats: st.beats.map((t, i) => ({ i, time: +t.toFixed(4) })),
    events: st.events.map(e => ({ id: e.id, time: e.time, measure: e.measure, beat: e.beat, subdivision: e.subdivision, position: e.position, quant_error_ms: e.quant_error_ms, instrument: e.instrument, model_class: e.model_class || null, dynamic: e.dynamic, articulations: e.articulations || [], model_activation: e.model_activation, confidence: e.confidence, ...(e.pitch_hz ? { pitch_hz: e.pitch_hz } : {}), ...(e.level_db != null ? { level_db: e.level_db } : {}), ...(e.hh_drop_db != null ? { hh_drop_db: e.hh_drop_db, hh_sus_db: e.hh_sus_db } : {}), ...(e.manual ? { manual: true } : {}) })),
    uncertainties: st.uncertainties.map(({ ev, ...u }) => u),
    app_state: { forced_meters: st.forced, beat_subdivisions: st.beatSub, section_edits: st.sectionEdits, removed: [...st.removed], added: st.added, base_events: st.base.map(({ key, ...e }) => e) }
  };
}
function sectionOf(n) { let s = null; for (const x of st.sections) if (x.start_bar <= n) s = x.label; return s; }
function summarizeMeter() { const odd = st.measures.filter(m => m.beats !== 4 && !m.pickup); return '4/4' + (odd.length ? ' (' + odd.map(m => 'bar ' + m.n + ': ' + m.beats + '/4').join(', ') + ')' : ''); }
function importJSON(obj) {
  if (!obj || !Array.isArray(obj.events) || !Array.isArray(obj.beats)) throw new Error('채보 JSON 형식이 아니에요');
  stopAudio();
  st.title = obj.title || '드럼 악보'; $('#title').value = st.title;
  st.cache = null;
  st.beats = obj.beats.map(b => typeof b === 'number' ? b : b.time);
  const as = obj.app_state || {};
  const baseSrc = as.base_events || obj.events;
  st.base = baseSrc.map(e => ({ time: e.time, instrument: e.instrument, dynamic: e.dynamic || 'normal', articulations: e.articulations || [], model_class: e.model_class, model_activation: e.model_activation ?? 1, confidence: e.confidence || 'high', pitch_hz: e.pitch_hz, level_db: typeof e.level_db === 'number' ? e.level_db : undefined, subdivision: e.subdivision, key: e.instrument + '@' + (+e.time).toFixed(3) }));
  // keep the file's own grid choices
  st.beatSub = as.beat_subdivisions || {};
  if (!as.beat_subdivisions && obj.measures) {
    const mi = new Map(obj.measures.map(m => [m.n, m]));
    for (const e of obj.events) { const m = mi.get(e.measure); if (m && e.subdivision && e.subdivision !== 4) st.beatSub[m.beat_idx + e.beat - 1] = e.subdivision; }
  }
  st.forced = as.forced_meters || {};
  if (!as.forced_meters && obj.measures) for (const m of obj.measures) st.forced[m.beat_idx] = m.beats;
  st.sectionEdits = as.section_edits || {};
  if (!as.section_edits && obj.sections) { st.sections0 = obj.sections; for (const m of obj.measures || []) st.sectionEdits[m.n] = ''; for (const s of obj.sections) st.sectionEdits[s.start_bar] = s.label; }
  st.removed = new Set(as.removed || []); st.added = as.added || [];
  st.bpm = (obj.analysis && obj.analysis.tempo_bpm) || 60 / E.median(st.beats.slice(1).map((b, i) => b - st.beats[i]));
  st.source = { kind: 'json', file: obj.source_file };
  st.undo = []; st.redo = [];
  rebuild(); showWork();
  toast(st.audio ? '채보 JSON을 불러왔어요.' : '채보 JSON을 불러왔어요. 같은 곡 음원을 올리면 함께 재생할 수 있어요.');
}

// ---------- exports ----------
function updateExportButtons() {
  const ok = !!downloads || !inClaude;
  $('#pdfBtn').disabled = !ok || !st.measures.length; $('#jsonBtn').disabled = !ok || !st.measures.length;
  $('#dlNote').hidden = ok;
}
const fileBase = () => (st.title || 'Drums').replace(/[\\/:*?"<>|]+/g, '').trim().replace(/\s+/g, '_') + '_Drums';
async function saveFile(name, data) {
  if (!downloads) { // ordinary web page: plain browser download
    const blob = data instanceof Blob ? data : new Blob([data], { type: /\.json$/.test(name) ? 'application/json' : 'application/octet-stream' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    toast(name + ' 파일을 저장했어요.'); return;
  }
  try { await downloads.save({ filename: name, data }); toast(name + ' 저장을 요청했어요.'); }
  catch (e) { if (e && e.code === 'declined') return; toast('저장하지 못했어요 (' + (e && e.code || e) + ')', true); }
}
async function exportJSON() { await saveFile(fileBase() + '.json', JSON.stringify(toJSON(), null, 1)); }
async function copyJSON() { try { await navigator.clipboard.writeText(JSON.stringify(toJSON())); toast('JSON을 복사했어요.'); } catch (e) { toast('복사하지 못했어요.', true); } }

function textImage(lines, widthPx) { // render (Korean) text to PNG data URL for the PDF
  const scale = 3, c = document.createElement('canvas');
  const H = lines.reduce((a, l) => a + l.size * 1.45, 0) + 6;
  c.width = widthPx * scale; c.height = Math.ceil(H * scale);
  const g = c.getContext('2d'); g.scale(scale, scale); g.fillStyle = '#111'; g.textBaseline = 'top';
  let y = 2;
  for (const l of lines) { g.font = `${l.weight || 400} ${l.size}px "IBM Plex Sans KR", "Noto Sans KR", sans-serif`; g.textAlign = l.align || 'center'; const x = l.align === 'left' ? 0 : l.align === 'right' ? widthPx : widthPx / 2; g.fillText(l.text, x, y); y += l.size * 1.45; }
  return { url: c.toDataURL('image/png'), w: widthPx, h: H };
}
async function exportPDF() {
  const V = VF(); if (!V || !window.jspdf) { toast('PDF 도구를 불러오지 못했어요.', true); return; }
  showProgress('score', null, 'PDF를 만드는 중이에요.');
  await new Promise(r => setTimeout(r, 30));
  try {
    const blob = await buildPDF();
    hideProgress();
    await saveFile(fileBase() + '.pdf', blob);
  } catch (e) { console.error(e); hideProgress(); toast('PDF를 만들지 못했어요: ' + e.message, true); }
}
async function buildPDF() {
  const V = VF();
  {
    const { jsPDF } = window.jspdf;
    const PW = 794, PH = 1123, MX = 46, scale = 0.7, lineH = 150;
    const pdf = new jsPDF({ unit: 'pt', format: 'a4', compress: true });
    const k = 595.28 / PW;
    const model = { measures: st.measures, byMeasure: st.byMeasure };
    const opts = { width: PW - MX, scale, perLine: 4, lineHeight: lineH, useRepeat: st.useRepeat, left: MX };
    const P = S.plan(V, model, opts);
    const top1 = 190, top = 64, bottom = 70;
    const fit1 = Math.floor((PH - top1 - bottom) / (lineH * scale)), fit = Math.floor((PH - top - bottom) / (lineH * scale));
    const pages = []; let i = 0;
    while (i < P.lines.length) { const n = pages.length ? fit : fit1; pages.push([i, Math.min(P.lines.length, i + n)]); i += n; }
    const host = document.createElement('div'); host.style.cssText = 'position:absolute;left:-10000px;top:0;width:' + PW + 'px';
    document.body.appendChild(host);
    const title = textImage([{ text: st.title || '드럼 악보', size: 26, weight: 700 }, { text: 'Drums', size: 15 }], PW - 2 * MX);
    const legend = textImage([{ text: '킥: 첫째 칸 · 스네어: 셋째 칸 · 하이탐: 넷째 칸 · 미드탐: 넷째 줄 · 플로어탐: 둘째 칸 · 하이햇: 오선 위 x (o 오픈, ø 하프오픈) · 라이드: 다섯째 줄 x · 크래시: 덧줄 x · ( ): 고스트 · >: 악센트', size: 8.5, align: 'left' }, { text: `자동 채보 (ADTOF + 브라우저 분석). 확인이 필요한 부분 ${st.uncertainties.length}곳은 JSON에 마디 번호와 시간으로 적혀 있어요.`, size: 8.5, align: 'left' }], PW - 2 * MX);
    for (const [pi, [a, b]] of pages.entries()) {
      if (pi > 0) pdf.addPage();
      host.innerHTML = '';
      const r = new V.Renderer(host, V.Renderer.Backends.SVG); r.resize(PW, PH);
      const ctx = r.getContext(); ctx.scale(scale, scale);
      S.draw(V, ctx, P, a, b, { ...opts, startY: pi === 0 ? top1 : top, bpm: pi === 0 ? st.bpm : 0 });
      ctx.save(); ctx.setFont('Arial', 12); ctx.fillText(`${pi + 1} / ${pages.length}`, (PW / 2 - 14) / scale, (PH - 28) / scale); ctx.restore();
      const svg = host.querySelector('svg');
      svg.querySelectorAll('text').forEach(t => { t.setAttribute('font-family', 'helvetica'); const fs = t.getAttribute('font-size') || '10pt'; const v = parseFloat(fs) * (/pt$/.test(fs) ? 4 / 3 : 1); t.setAttribute('font-size', String(v)); t.setAttribute('fill', '#000'); t.removeAttribute('stroke'); t.removeAttribute('stroke-width'); });
      await pdf.svg(svg, { x: 0, y: 0, width: 595.28, height: 841.89 });
      if (pi === 0) { pdf.addImage(title.url, 'PNG', MX * k, 36 * k, title.w * k, title.h * k); pdf.addImage(legend.url, 'PNG', MX * k, (PH - 62) * k, legend.w * k, legend.h * k); }
      else { const t = textImage([{ text: st.title || '', size: 10, align: 'left' }], 400); pdf.addImage(t.url, 'PNG', MX * k, 24 * k, t.w * k, t.h * k); }
    }
    host.remove();
    return pdf.output('blob');
  }
}

// ---------- view ----------
function showWork() { $('#start').hidden = true; $('#work').hidden = false; document.body.classList.add('has-score'); renderScore(); updateExportButtons(); }
function selectMeasure(n, seek) {
  st.sel = n; drawOverlay(); renderEditor();
  const m = measureByN(n);
  if (seek && m && st.audio) au.currentTime = Math.max(0, m.start - 0.05), tick();
}

// ---------- events ----------
$('#file').addEventListener('change', e => { const f = e.target.files[0]; if (f) analyzeFile(f); e.target.value = ''; });
$('#jsonFile').addEventListener('change', async e => { const f = e.target.files[0]; e.target.value = ''; if (!f) return; try { importJSON(JSON.parse(await f.text())); } catch (err) { toast('JSON을 읽지 못했어요: ' + err.message, true); } });
$('#audioOnly').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) { setAudio(f); toast('음원을 연결했어요. 재생할 수 있어요.'); } });
const drop = $('#drop');
['dragover', 'dragenter'].forEach(t => document.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => document.addEventListener(t, e => { e.preventDefault(); if (t === 'drop' || e.target === document.documentElement) drop.classList.remove('over'); }));
document.addEventListener('drop', async e => {
  const f = e.dataTransfer && e.dataTransfer.files[0]; if (!f) return;
  if (/\.json$/i.test(f.name)) { try { importJSON(JSON.parse(await f.text())); } catch (err) { toast('JSON을 읽지 못했어요: ' + err.message, true); } }
  else analyzeFile(f);
});
$('#playBtn').addEventListener('click', togglePlay);
$('#speed').addEventListener('change', e => { au.playbackRate = +e.target.value; });
$('#loopBtn').addEventListener('click', () => { st.loop = !st.loop; $('#loopBtn').setAttribute('aria-pressed', st.loop); if (st.loop && st.sel == null && st.measures.length) selectMeasure(measureAt(au.currentTime)?.n ?? st.measures[0].n); });
$('#scoreSvg').addEventListener('click', e => {
  const r = $('#scoreSvg').getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const g = st.geo.find(g => x >= g.x && x < g.x + g.w && y >= g.y && y < g.y + g.h);
  if (!g) return;
  if (e.shiftKey && st.sel != null) { const a = measureByN(st.sel), b = measureByN(g.n); st.loopRange = a.start <= b.start ? [a, b] : [b, a]; toast(`${st.loopRange[0].n}–${st.loopRange[1].n}마디 구간을 반복해요.`); st.loop = true; $('#loopBtn').setAttribute('aria-pressed', true); return; }
  st.loopRange = null; selectMeasure(g.n, true);
});
$('#gridWrap').addEventListener('click', e => { const b = e.target.closest('button[data-ins]'); if (b) toggleCell(b.dataset.ins, +b.dataset.beat, +b.dataset.pos, +b.dataset.g); });
$('#gridWrap').addEventListener('change', e => { const s = e.target.closest('select[data-beat]'); if (!s) return; const m = measureByN(st.sel); edit(() => { st.beatSub[m.beat_idx + +s.dataset.beat] = +s.value; }); });
$('#edMeter').addEventListener('change', e => { const m = measureByN(st.sel); if (!m) return; const bi = m.beat_idx; edit(() => { st.forced[bi] = +e.target.value; }); const nm = st.measures.find(x => x.beat_idx === bi); if (nm) selectMeasure(nm.n); });
$('#edSection').addEventListener('change', e => { const m = measureByN(st.sel); if (!m) return; edit(() => { st.sectionEdits[m.n] = e.target.value.trim().slice(0, 12); }); });
$('#edClose').addEventListener('click', () => { st.sel = null; drawOverlay(); renderEditor(); });
$('#edPrev').addEventListener('click', () => { const i = st.measures.findIndex(m => m.n === st.sel); if (i > 0) selectMeasure(st.measures[i - 1].n, true); });
$('#edNext').addEventListener('click', () => { const i = st.measures.findIndex(m => m.n === st.sel); if (i >= 0 && i < st.measures.length - 1) selectMeasure(st.measures[i + 1].n, true); });
$('#undoBtn').addEventListener('click', () => { if (!st.undo.length) return; st.redo.push(snapshot()); restore(st.undo.pop()); rebuild(); });
$('#redoBtn').addEventListener('click', () => { if (!st.redo.length) return; st.undo.push(snapshot()); restore(st.redo.pop()); rebuild(); });
$('#ulist').addEventListener('click', e => { const b = e.target.closest('button[data-bar]'); if (!b) return; selectMeasure(+b.dataset.bar, true); const g = st.geo.find(x => x.n === +b.dataset.bar); if (g) { const r = $('#score').getBoundingClientRect(); window.scrollTo({ top: r.top + window.scrollY + g.y - 120, behavior: 'smooth' }); } });
$('#uFilter').addEventListener('change', renderInfo);
$('#x2').addEventListener('click', () => { if (!st.beats) return; edit(() => { const b = []; st.beats.forEach((t, i) => { b.push(t); if (i + 1 < st.beats.length) b.push((t + st.beats[i + 1]) / 2); }); st.beats = b; st.bpm *= 2; st.forced = {}; st.beatSub = {}; }); });
$('#half').addEventListener('click', () => { if (!st.beats) return; edit(() => { st.beats = st.beats.filter((t, i) => i % 2 === 0); st.bpm /= 2; st.forced = {}; st.beatSub = {}; }); });
$('#retrack').addEventListener('click', () => { if (!st.cache) { toast('음원 분석 결과가 있어야 다시 계산할 수 있어요.', true); return; } const v = +$('#bpmHint').value; edit(() => { st.forced = {}; st.beatSub = {}; trackTempo(v || 0); }); });
E.CLASSES.forEach((c, i) => {
  const el = $('#th' + c); if (!el) return;
  el.addEventListener('input', () => { $('#thv' + c).textContent = (+el.value).toFixed(2); });
  el.addEventListener('change', () => { if (!st.cache) return; edit(() => { st.thresholds[i] = +el.value; detect(); }); });
});
$('#thReset').addEventListener('click', () => { if (!st.cache) return; edit(() => { st.thresholds = E.THRESH.slice(); detect(); }); });
$('#repeat').addEventListener('change', e => { st.useRepeat = e.target.checked; renderScore(); });
$('#title').addEventListener('change', e => { st.title = e.target.value.trim(); });
$('#pdfBtn').addEventListener('click', exportPDF);
$('#jsonBtn').addEventListener('click', exportJSON);
$('#copyBtn').addEventListener('click', copyJSON);
$('#newBtn').addEventListener('click', () => { $('#start').hidden = false; $('#work').hidden = true; stopAudio(); window.scrollTo(0, 0); });
document.addEventListener('keydown', e => {
  if (e.target.closest('input,select,textarea')) return;
  if (e.code === 'Space' && st.audio) { e.preventDefault(); togglePlay(); }
  if ((e.ctrlKey || e.metaKey) && e.key === 'z') { e.preventDefault(); $(e.shiftKey ? '#redoBtn' : '#undoBtn').click(); }
  if (e.key === 'ArrowRight' && st.sel != null) $('#edNext').click();
  if (e.key === 'ArrowLeft' && st.sel != null) $('#edPrev').click();
});
let rz; const ro = new ResizeObserver(() => { clearTimeout(rz); rz = setTimeout(() => { if (st.measures.length && !$('#work').hidden) renderScore(); }, 150); }); ro.observe($('#score'));
window.__drumApp = { st, importJSON, analyzeFile, exportPDF, buildPDF, toJSON, rebuild };
}
