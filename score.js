/* Drum score rendering with VexFlow 4 (PAS-style drum notation). */
(function (G) {
  'use strict';
  const INST = {
    crash:           { key: 'a/5/x2', v: 1, ko: '크래시' },
    china:           { key: 'b/5/x3', v: 1, ko: '차이나' },
    splash:          { key: 'b/5/x2', v: 1, ko: '스플래시' },
    hihat_closed:    { key: 'g/5/x2', v: 1, ko: '하이햇' },
    hihat_half_open: { key: 'g/5/x2', v: 1, ko: '하이햇 하프오픈' },
    hihat_open:      { key: 'g/5/x2', v: 1, ko: '오픈 하이햇' },
    ride:            { key: 'f/5/x2', v: 1, ko: '라이드' },
    ride_bell:       { key: 'f/5/d2', v: 1, ko: '라이드 벨' },
    tom_high:        { key: 'e/5', v: 1, ko: '하이탐' },
    tom_mid:         { key: 'd/5', v: 1, ko: '미드탐' },
    snare:           { key: 'c/5', v: 1, ko: '스네어' },
    cross_stick:     { key: 'c/5/x3', v: 1, ko: '크로스 스틱' },
    sticks:          { key: 'c/5/x3', v: 1, ko: '스틱 카운트' },
    tom_floor:       { key: 'a/4', v: 1, ko: '플로어탐' },
    kick:            { key: 'f/4', v: 2, ko: '킥' },
    hihat_pedal:     { key: 'd/4/x2', v: 2, ko: '페달 하이햇' },
  };
  const ORDER = ['crash', 'china', 'splash', 'ride', 'ride_bell', 'hihat_open', 'hihat_half_open', 'hihat_closed', 'tom_high', 'tom_mid', 'snare', 'cross_stick', 'tom_floor', 'kick', 'hihat_pedal'];

  // duration name for a span of `k` grid slots of grid g (g slots per beat)
  function durFor(k, g) {
    const beats = k / g; // in quarter notes
    const tern = g % 3 === 0;
    const b = tern ? beats * 3 / 2 : beats; // undo tuplet ratio (3 in the time of 2)
    const table = [[1, 'q'], [0.75, '8d'], [0.5, '8'], [0.375, '16d'], [0.25, '16'], [0.125, '32']];
    for (const [v, d] of table) if (Math.abs(b - v) < 1e-6) return d;
    return null;
  }
  function fillSpan(k, g) { // split k slots into representable durations, largest first
    const out = []; let rem = k;
    while (rem > 0) { let s = rem; while (s > 0 && !durFor(s, g)) s--; if (s === 0) break; out.push(s); rem -= s; }
    return out;
  }
  // reduce a grid to the coarsest that still holds every position
  function reduceGrid(positions, g) {
    const cands = g % 3 === 0 ? [3, 6].filter(x => x <= g) : [1, 2, 4, 8].filter(x => x <= g);
    if (positions.every(p => p === 0)) return 1;
    for (const c of cands) if (g % c === 0 && positions.every(p => (p * c) % g === 0)) return c;
    return g;
  }

  // Build tickables for one voice in one beat. slots: Map(pos -> events[]) on grid g.
  function beatTickables(VF, slots, g, voice, opt) {
    const res = { notes: [], tuplet: null };
    const pos = [...slots.keys()].sort((a, b) => a - b);
    if (!pos.length) {
      if (voice === 2) { res.notes.push({ ghost: true, dur: 'q' }); return res; }
      res.notes.push({ rest: true, dur: 'q' }); return res;
    }
    const rg = reduceGrid(pos, g);
    const P = pos.map(p => p * rg / g);
    const list = [];
    if (P[0] > 0) for (const s of fillSpan(P[0], rg)) list.push({ rest: true, slots: s });
    P.forEach((p, i) => {
      const next = i + 1 < P.length ? P[i + 1] : rg;
      const spans = fillSpan(next - p, rg);
      list.push({ events: slots.get(pos[i]), slots: spans[0] });
      for (const s of spans.slice(1)) list.push({ rest: true, slots: s });
    });
    list.forEach(x => { x.dur = rg === 1 ? 'q' : durFor(x.slots, rg); });
    res.notes = list; res.tern = rg % 3 === 0; res.g = rg;
    return res;
  }

  function makeStaveNote(VF, item, voice) {
    const up = voice === 1;
    if (item.ghost) return new VF.GhostNote({ duration: item.dur });
    if (item.rest) {
      const n = new VF.StaveNote({ keys: [up ? 'c/5' : 'e/4'], duration: item.dur + 'r', stem_direction: up ? 1 : -1 });
      return n;
    }
    const evs = [...item.events].sort((a, b) => ORDER.indexOf(b.instrument) - ORDER.indexOf(a.instrument));
    const keys = evs.map(e => (INST[e.instrument] || INST.snare).key);
    // de-duplicate identical keys (e.g. two hi-hat variants)
    const uk = [], ue = [];
    keys.forEach((k, i) => { if (!uk.includes(k)) { uk.push(k); ue.push(evs[i]); } });
    const n = new VF.StaveNote({ keys: uk, duration: item.dur, stem_direction: up ? 1 : -1, auto_stem: false });
    let accent = false, open = null;
    ue.forEach((e, i) => {
      if (e.dynamic === 'ghost') { n.addModifier(new VF.Parenthesis(VF.Modifier.Position.LEFT), i); n.addModifier(new VF.Parenthesis(VF.Modifier.Position.RIGHT), i); }
      if ((e.articulations || []).includes('accent')) accent = true;
      if (e.instrument === 'hihat_open') open = 'o';
      if (e.instrument === 'hihat_half_open') open = 'h';
      if ((e.articulations || []).includes('flam')) {
        const gn = new VF.GraceNote({ keys: [uk[i]], duration: '8', slash: true, stem_direction: up ? 1 : -1 });
        n.addModifier(new VF.GraceNoteGroup([gn], false), 0);
      }
      if (e.uncertain && opt_markUncertain) n.setKeyStyle(i, { fillStyle: '#d2421b', strokeStyle: '#d2421b' });
    });
    if (accent) n.addModifier(new VF.Articulation('a>').setPosition(up ? VF.Modifier.Position.ABOVE : VF.Modifier.Position.BELOW), 0);
    if (open === 'o') n.addModifier(new VF.Articulation('brassMuteOpen').setPosition(VF.Modifier.Position.ABOVE), 0);
    if (open === 'h') n.addModifier(new VF.Annotation('ø').setFont('Arial', 11).setVerticalJustification(VF.Annotation.VerticalJustify.TOP), 0);
    return n;
  }
  let opt_markUncertain = false;

  // Collect events per measure / beat / voice
  function measureContent(model, m) {
    const beats = [];
    for (let k = 0; k < m.beats; k++) beats.push({ g: 4, v1: new Map(), v2: new Map() });
    for (const e of model.byMeasure.get(m.n) || []) {
      const k = e.beat - 1; if (k < 0 || k >= m.beats) continue;
      const b = beats[k]; b.g = e.subdivision || 4;
      const v = (INST[e.instrument] || INST.snare).v === 2 ? b.v2 : b.v1;
      const p = Math.round(e.position * 1);
      if (!v.has(p)) v.set(p, []);
      v.get(p).push(e);
    }
    // keep a single grid per beat (largest wins)
    for (const b of beats) {
      const all = [...b.v1.keys(), ...b.v2.keys()];
      b.sig = all.length;
    }
    return beats;
  }

  function measureSignature(model, m) {
    return (model.byMeasure.get(m.n) || []).map(e => [e.instrument, e.beat, e.position / e.subdivision, e.dynamic, (e.articulations || []).join('.')].join(',')).sort().join('|') + '#' + m.beats;
  }

  // Build VexFlow voices for a measure. returns {voices, beams, tuplets, beatFirst:[note per beat], minWidth}
  function buildMeasure(VF, model, m, useRepeat, prevSig) {
    const sig = measureSignature(model, m);
    const isRepeat = useRepeat && prevSig === sig && (model.byMeasure.get(m.n) || []).length > 0 && m.beats === 4;
    const num = m.beats, ts = num + '/4';
    if (isRepeat) {
      const rn = new VF.RepeatNote('1', { duration: 'w', align_center: true });
      const v = new VF.Voice({ num_beats: num, beat_value: 4 }).setMode(VF.Voice.Mode.SOFT).addTickables([rn]);
      return { voices: [v], beams: [], tuplets: [], beatNotes: [[rn]], sig, repeat: true };
    }
    const beats = measureContent(model, m);
    const vs = { 1: [], 2: [] }, beams = [], tuplets = [], beatNotes = [];
    const v1Empty = beats.every(b => b.v1.size === 0), v2Empty = beats.every(b => b.v2.size === 0);
    beats.forEach((b, k) => {
      beatNotes[k] = [];
      for (const voice of [1, 2]) {
        const slots = voice === 1 ? b.v1 : b.v2;
        if (voice === 1 && v1Empty && num === 4) { if (k === 0) { const r = new VF.StaveNote({ keys: ['b/4'], duration: 'wr', align_center: true }); vs[1].push(r); beatNotes[k].push(r); } continue; }
        if (voice === 2 && v2Empty) { const gn = new VF.GhostNote({ duration: 'q' }); vs[2].push(gn); continue; }
        const bt = beatTickables(VF, slots, b.g, voice);
        const notes = bt.notes.map(it => makeStaveNote(VF, it, voice));
        notes.forEach((n, i) => { n.__events = bt.notes[i].events || null; });
        vs[voice].push(...notes);
        if (voice === 1 || !beatNotes[k].length) beatNotes[k].push(notes[0]);
        if (bt.tern && notes.length > 0) tuplets.push(new VF.Tuplet(notes, { num_notes: bt.g === 3 ? 3 : 6, notes_occupied: bt.g === 3 ? 2 : 4, bracketed: false, location: voice === 1 ? 1 : -1, ratioed: false }));
        // beam notes shorter than a quarter, trimmed of outer rests
        const real = notes.filter(n => !(n instanceof VF.GhostNote));
        let a = 0, z = real.length - 1;
        while (a <= z && real[a].isRest()) a++;
        while (z >= a && real[z].isRest()) z--;
        const grp = real.slice(a, z + 1);
        if (grp.length >= 2 && grp.every(n => n.getIntrinsicTicks() < 4096)) {
          const bm = new VF.Beam(grp, false); bm.render_options.beam_width = 4; beams.push(bm);
        }
      }
    });
    const voices = [];
    for (const voice of [1, 2]) {
      const v = new VF.Voice({ num_beats: num, beat_value: 4 }).setMode(VF.Voice.Mode.SOFT);
      v.addTickables(vs[voice]); voices.push(v);
    }
    return { voices, beams, tuplets, beatNotes, sig };
  }

  // Lay out the whole score. opts: {width, perLine, scale, startY, useRepeat, title...}
  // Returns {height, measures:[{n, x, y, w, h, beatX:[...] }]} and draws into ctx (if given)
  // Plan line breaks: up to perLine measures, fewer when the content needs more room.
  function plan(VF, model, opts) {
    const scale = opts.scale || 1;
    const W = opts.width / scale;
    const left = opts.left != null ? opts.left / scale : 10, right = 10;
    const usable = W - left - right;
    const per = opts.perLine || 4;
    const ms = opts.measures || model.measures;
    let prevSig = null, prevBeats = null;
    const items = ms.map(m => {
      const b = buildMeasure(VF, model, m, opts.useRepeat, prevSig); prevSig = b.sig;
      const f = new VF.Formatter(); f.joinVoices(b.voices);
      const it = { m, b, minW: Math.max(f.preCalculateMinTotalWidth(b.voices), 40) + 18, showTS: m.beats !== prevBeats };
      prevBeats = m.beats; return it;
    });
    const lines = []; let cur = [], sum = 0;
    for (const it of items) {
      const need = it.minW + (it.showTS ? 26 : 0) + (it.m.section ? 4 : 0) + (cur.length === 0 ? 40 : 0);
      if (cur.length && cur.length >= per) { lines.push(cur); cur = []; sum = 0; }
      it.extra = (it.showTS ? 26 : 0) + (it.m.section ? 4 : 0) + (cur.length === 0 ? 40 : 0);
      cur.push(it); sum += it.minW + it.extra;
    }
    if (cur.length) lines.push(cur);
    return { lines, usable, left, scale, per };
  }
  // Draw lines [from, to) of a plan starting at opts.startY. Returns geometry in CSS px.
  function draw(VF, ctx, P, from, to, opts) {
    const lineH = opts.lineHeight || 150, scale = P.scale;
    let y = (opts.startY || 0) / scale; const geo = [];
    for (let li = from; li < to; li++) {
      const items = P.lines[li];
      const totalMin = items.reduce((a, it) => a + it.minW + it.extra, 0);
      const last = li === P.lines.length - 1;
      const target = !last ? P.usable : Math.min(P.usable, Math.max(totalMin, P.usable * items.length / P.per));
      const freeW = target - totalMin, sumMin = items.reduce((a, it) => a + it.minW, 0);
      let x = P.left;
      for (const it of items) {
        // spare room: shared partly equally, partly by content; too little room: shrink each bar by its content
        it.w = freeW >= 0 ? it.minW + it.extra + freeW * (0.4 / items.length + 0.6 * it.minW / sumMin)
                          : it.extra + it.minW * (target - items.reduce((a, q) => a + q.extra, 0)) / sumMin;
        it.x = x; it.y = y; x += it.w;
      }
      if (ctx) drawLine(VF, ctx, items, li, opts);
      for (const it of items) {
        const beatX = it.b.beatNotes.map(ns => ns && ns[0] ? safeX(ns[0]) : null);
        geo.push({ n: it.m.n, x: it.x * scale, y: it.y * scale, w: it.w * scale, h: lineH * scale, beatX: beatX.map(v => v == null ? null : v * scale), noteStart: (it.noteStart || it.x) * scale, noteEnd: (it.noteEnd || it.x + it.w) * scale, repeat: !!it.b.repeat });
      }
      y += lineH;
    }
    return { height: y * scale, geo };
  }
  function layout(VF, model, opts) {
    const P = plan(VF, model, opts);
    return Object.assign(draw(VF, opts.ctx, P, 0, P.lines.length, opts), { lines: P.lines.length });
  }
  function safeX(n) { try { return n.getAbsoluteX(); } catch (e) { return null; } }

  function drawLine(VF, ctx, items, li, opts) {
    items.forEach((it, j) => {
      const st = new VF.Stave(it.x, it.y + 34, it.w, { space_above_staff_ln: 3 });
      if (j === 0) st.addClef('percussion');
      if (it.showTS) st.addTimeSignature(it.m.beats + '/4');
      if (j === 0 && it.m.n > 1) st.setMeasure(it.m.n);
      if (it.m.n === 0) st.setMeasure(0);
      if (it.m.section) st.setSection(it.m.section, 0, 0, 12, true);
      if (li === 0 && j === 0 && opts.bpm) st.setTempo({ duration: 'q', bpm: Math.round(opts.bpm) }, -12);
      if (it.m.isLast) st.setEndBarType(VF.Barline.type.END);
      st.setContext(ctx).draw();
      it.noteStart = st.getNoteStartX(); it.noteEnd = st.getNoteEndX();
      const fmt = new VF.Formatter();
      fmt.joinVoices(it.b.voices).format(it.b.voices, Math.max(20, st.getNoteEndX() - st.getNoteStartX() - 12), { align_rests: false });
      it.b.voices.forEach(v => v.draw(ctx, st));
      it.b.beams.forEach(b => b.setContext(ctx).draw());
      it.b.tuplets.forEach(t => t.setContext(ctx).draw());
      if (it.m.highlight) { ctx.save(); ctx.setFillStyle('rgba(210,66,27,0.12)'); ctx.fillRect(it.x, it.y + 18, it.w, 40); ctx.restore(); }
    });
  }

  G.DrumScore = { INST, ORDER, layout, plan, draw, buildMeasure, measureSignature, durFor, fillSpan, reduceGrid, setMarkUncertain: v => { opt_markUncertain = v; } };
})(typeof globalThis !== 'undefined' ? globalThis : window);
