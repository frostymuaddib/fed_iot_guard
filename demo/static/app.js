(() => {
  'use strict';
  const T = window.T;
  const NS = 'http://www.w3.org/2000/svg';
  const $ = (s) => document.querySelector(s);

  // ---------------------------------------------------------------- helpers
  function svg(tag, attrs = {}, parent = null) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function html(tag, attrs = {}, children = []) {
    const e = document.createElement(tag);
    for (const k in attrs) {
      if (k === 'text') e.textContent = attrs[k];
      else if (k === 'html') e.innerHTML = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    for (const c of [].concat(children)) if (c) e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    return e;
  }
  const pct = (v, d = 0) => (v == null ? '–' : (100 * v).toFixed(d) + '%');
  const store = {
    get(k, def) { try { const v = localStorage.getItem(k); return v == null ? def : JSON.parse(v); } catch (e) { return def; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } },
  };
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

  async function post(path, body = {}) {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return r.json();
  }

  // ---------------------------------------------------------------- constants
  const N_DEVICES = T.devices.length;
  const DEVICE_TYPES = ['doorbell', 'thermostat', 'doorbell', 'baby', 'camera', 'camera', 'webcam', 'camera', 'camera'];
  const SPEEDS = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4];
  const LRS = [0.01, 0.05, 0.1, 0.5]; // learning-rate choices; 0.5 is the paper's value
  const DEFAULT_LR = 0.01;
  const lrText = (v) => String(v).replace('.', ',');
  const PRESETS = {
    normal: { n_malicious: 0, attack: 'none', update_factor: 1, aggregation: 'mean', short: T.presetsShort.normal },
    attack: { n_malicious: 2, attack: 'label_flip', update_factor: 5, aggregation: 'mean', short: T.presetsShort.attack },
    defense: { n_malicious: 2, attack: 'label_flip', update_factor: 5, aggregation: 'median', short: T.presetsShort.defense },
  };
  const MAX_RUNS = 3; // validated categorical slots for overlaid lines

  // ---------------------------------------------------------------- state
  const state = {
    status: { data: 'loading', running: false, paused: false },
    phase: null,
    round: 0,
    setup: null,
    runKey: null,
    runs: store.get('fl-demo-runs-v2', []),
    ended: null, // 'done' | 'stopped' | 'error'
    norms: null,
    scatter: null,
    lastLog: '',
  };

  // ---------------------------------------------------------------- header
  $('#title').textContent = T.title;
  document.title = T.pageTitle;
  document.documentElement.lang = T.lang;
  $('#theme').title = T.themeToggle;
  $('#theme').setAttribute('aria-label', T.themeToggle);
  $('#diagram').setAttribute('aria-label', T.diagram.aria);
  $('#subtitle').textContent = T.subtitle;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('fl-demo-theme', next); } catch (e) { /* ignore */ }
    renderCharts();
  });

  function renderStatus() {
    const pill = $('#status');
    let cls = '', txt = T.status.ready;
    const s = state.status;
    if (s.data === 'loading') { cls = 'loading'; txt = T.status.loading; }
    else if (String(s.data).startsWith('error')) { cls = 'error'; txt = T.status.error; }
    else if (s.running && s.paused) { cls = 'paused'; txt = T.status.paused; }
    else if (s.running) { cls = 'running'; txt = T.status.running; }
    else if (state.ended === 'done') txt = T.status.done;
    else if (state.ended === 'stopped') txt = T.status.stopped;
    else if (state.ended === 'error') { cls = 'error'; txt = T.status.error; }
    pill.className = 'pill ' + cls;
    pill.querySelector('.txt').textContent = txt;
    updateButtons();
  }

  // ---------------------------------------------------------------- controls
  const controls = {};
  function buildControls() {
    const root = $('#controls');

    const preset = html('select', { id: 'preset' });
    for (const k of ['normal', 'attack', 'defense', 'custom']) preset.appendChild(html('option', { value: k, text: T.presets[k] }));
    const presetField = html('label', { class: 'field' }, [T.controls.preset, preset]);

    const adv = html('details', { class: 'adv' });
    adv.appendChild(html('summary', { text: T.controls.advanced }));

    const num = (id, min, max, step = 1) => html('input', { id, type: 'number', min, max, step });
    const sel = (id, opts) => {
      const s = html('select', { id });
      for (const [v, label] of opts) s.appendChild(html('option', { value: v, text: label }));
      return s;
    };
    const rounds = num('rounds', 2, 40);
    const nMal = num('n_malicious', 0, 3);
    const attack = sel('attack', [['label_flip', T.attacks.label_flip], ['cancel', T.attacks.cancel]]);
    const factor = num('update_factor', 1, 20, 0.5);
    const agg = sel('aggregation', Object.entries(T.aggregations));
    const testDev = sel('test_device', T.devices.map((d, i) => [String(i), d]));
    const lr = sel('lr', LRS.map((v) => [String(v), T.lrOptions[String(v)] || lrText(v)]));
    const epochs = num('local_epochs', 1, 5);

    adv.appendChild(html('div', { class: 'field-row' }, [
      html('label', { class: 'field' }, [T.controls.rounds, rounds]),
      html('label', { class: 'field' }, [T.controls.malicious, nMal]),
    ]));
    adv.appendChild(html('label', { class: 'field' }, [T.controls.attack, attack]));
    adv.appendChild(html('div', { class: 'field-row' }, [
      html('label', { class: 'field' }, [T.controls.factor, factor]),
      html('label', { class: 'field' }, [T.controls.aggregation, agg]),
    ]));
    adv.appendChild(html('div', { class: 'field-row' }, [
      html('label', { class: 'field' }, [T.controls.lr, lr]),
      html('label', { class: 'field' }, [T.controls.epochs, epochs]),
    ]));
    adv.appendChild(html('label', { class: 'field' }, [T.controls.testDevice, testDev]));
    const speed = html('input', { type: 'range', min: 0, max: SPEEDS.length - 1, step: 1, id: 'speed' });
    const speedOut = html('output', { id: 'speed-out' });
    root.appendChild(html('div', { class: 'controls-row' }, [
      presetField,
      html('div', { class: 'field' }, [T.controls.speed, html('div', { class: 'speed' }, [speed, speedOut])]),
    ]));
    root.appendChild(adv);

    const start = html('button', { class: 'btn primary', id: 'btn-start', text: T.controls.start });
    const pause = html('button', { class: 'btn', id: 'btn-pause', text: T.controls.pause });
    const stop = html('button', { class: 'btn', id: 'btn-stop', text: T.controls.stop });
    const tryBtn = html('button', { class: 'btn try', id: 'btn-try', text: '▶ ' + T.predict.button });
    root.appendChild(html('div', { class: 'buttons' }, [start, pause, stop, tryBtn]));
    const clear = html('button', { class: 'link-btn', id: 'btn-clear', text: T.controls.clear });
    root.appendChild(html('div', { class: 'controls-foot' }, [clear, html('span', { class: 'hint', text: T.controls.shortcut })]));

    Object.assign(controls, { preset, rounds, lr, epochs, nMal, attack, factor, agg, testDev, speed, speedOut, start, pause, stop, clear, tryBtn });
    tryBtn.addEventListener('click', openPredict);

    // defaults (remembered per browser)
    const saved = store.get('fl-demo-controls', null);
    preset.value = saved ? saved.preset : 'normal';
    rounds.value = saved ? saved.rounds : 10;
    lr.value = saved && LRS.includes(Number(saved.lr)) ? String(saved.lr) : String(DEFAULT_LR);
    epochs.value = saved && saved.local_epochs ? saved.local_epochs : 1;
    testDev.value = saved ? saved.test_device : '8';
    speed.value = saved ? saved.speed : SPEEDS.indexOf(1);
    applyPreset(saved && saved.preset === 'custom' ? saved : null);
    showSpeed();

    preset.addEventListener('change', () => { applyPreset(null); saveControls(); });
    for (const c of [nMal, attack, factor, agg]) c.addEventListener('change', () => { preset.value = 'custom'; syncEnabled(); saveControls(); });
    for (const c of [rounds, lr, epochs, testDev]) c.addEventListener('change', () => { saveControls(); if (!state.status.running) buildDiagram(defaultSetup()); });
    speed.addEventListener('input', () => {
      showSpeed(); saveControls();
      if (state.status.running) post('/api/speed', { speed: currentSpeed() });
    });
    start.addEventListener('click', startRun);
    pause.addEventListener('click', togglePause);
    stop.addEventListener('click', () => post('/api/stop'));
    clear.addEventListener('click', () => {
      state.runs = state.runs.filter((r) => r.key === state.runKey && state.status.running);
      store.set('fl-demo-runs-v2', state.runs);
      renderCharts();
    });
    document.addEventListener('keydown', (e) => {
      if (predictOpen()) {
        if (e.code === 'Escape') closePredict();
        return;
      }
      if (e.code === 'Space' && !/INPUT|SELECT|TEXTAREA|BUTTON/.test(document.activeElement.tagName)) {
        e.preventDefault();
        if (state.status.running) togglePause(); else startRun();
      }
    });
  }

  function applyPreset(custom) {
    const p = custom || PRESETS[controls.preset.value];
    if (p) {
      controls.nMal.value = p.n_malicious;
      controls.attack.value = p.attack === 'none' ? 'label_flip' : p.attack;
      controls.factor.value = p.update_factor;
      controls.agg.value = p.aggregation;
    }
    syncEnabled();
  }
  function syncEnabled() {
    const noAttack = Number(controls.nMal.value) === 0;
    controls.attack.disabled = noAttack;
    controls.factor.disabled = noAttack;
  }
  const currentSpeed = () => SPEEDS[Number(controls.speed.value)];
  function showSpeed() { controls.speedOut.textContent = String(currentSpeed()).replace('.', ',') + '×'; }
  function saveControls() {
    store.set('fl-demo-controls', {
      preset: controls.preset.value, rounds: controls.rounds.value, lr: controls.lr.value, local_epochs: controls.epochs.value,
      test_device: controls.testDev.value, speed: controls.speed.value,
      n_malicious: Number(controls.nMal.value), attack: controls.attack.value, update_factor: Number(controls.factor.value),
      aggregation: controls.agg.value,
    });
  }
  function readConfig() {
    const n = Math.max(0, Math.min(3, Number(controls.nMal.value) || 0));
    const presetKey = controls.preset.value;
    const cfg = {
      rounds: Math.max(2, Math.min(40, Number(controls.rounds.value) || 10)),
      n_malicious: n,
      attack: n > 0 ? controls.attack.value : 'none',
      update_factor: Number(controls.factor.value) || 1,
      aggregation: controls.agg.value,
      test_device: Number(controls.testDev.value),
      speed: currentSpeed(),
      seed: 42,
      lr: LRS.includes(Number(controls.lr.value)) ? Number(controls.lr.value) : DEFAULT_LR,
      local_epochs: Math.max(1, Math.min(5, Math.round(Number(controls.epochs.value) || 1))),
    };
    // Non-default training settings are appended to the run's name, so overlaid runs in the charts can be told apart
    const extra = (cfg.lr !== DEFAULT_LR ? ' · ' + T.custom.lrShort + ' ' + lrText(cfg.lr) : '')
      + (cfg.local_epochs !== 1 ? ' · ' + cfg.local_epochs + ' ' + T.custom.epochsShort : '');
    cfg.label = (presetKey !== 'custom' ? T.presets[presetKey]
      : T.aggregations[cfg.aggregation] + (n > 0 ? ' · ' + n + ' ' + T.custom.maliciousCount + ' · ' + T.attacks[cfg.attack].split(' (')[0].toLowerCase() : '')) + extra;
    cfg.short = (presetKey !== 'custom' ? PRESETS[presetKey].short : T.aggShort[cfg.aggregation] + (n > 0 ? ' · ' + T.custom.attackShort : '')) + extra;
    return cfg;
  }
  async function startRun() {
    if (state.status.data !== 'ready') return;
    saveControls();
    const r = await post('/api/start', readConfig());
    if (r.error) alert(r.error);
  }
  function togglePause() {
    if (!state.status.running) return;
    post(state.status.paused ? '/api/resume' : '/api/pause');
  }
  function updateButtons() {
    if (!controls.start) return;
    const s = state.status;
    controls.start.disabled = s.data !== 'ready';
    controls.start.textContent = s.running ? '↻ ' + T.controls.start : T.controls.start;
    controls.pause.disabled = !s.running;
    controls.pause.textContent = s.paused ? T.controls.resume : T.controls.pause;
    controls.stop.disabled = !s.running;
    controls.tryBtn.disabled = !(state.hasModel || s.has_model);
  }

  // ---------------------------------------------------------------- narration
  function buildSteps() {
    const ol = $('#steps');
    T.steps.forEach((s, i) => {
      ol.appendChild(html('li', { 'data-step': s.key }, [html('span', { class: 'n', text: String(i + 1) }), s.label]));
    });
  }
  function setPhase(phase) {
    state.phase = phase;
    document.querySelectorAll('#steps li').forEach((li) => li.classList.toggle('active', li.dataset.step === phase));
    narrate();
  }
  function narrate() {
    const N = T.narration;
    const s = state.setup;
    const bad = s && s.n_malicious > 0;
    let txt;
    if (state.status.data === 'loading') txt = N.loading + (state.lastLog ? ' (' + state.lastLog + ')' : '');
    else if (state.ended === 'done') txt = N.done;
    else if (state.ended === 'stopped') txt = N.stopped;
    else if (!s) txt = N.idle;
    else switch (state.phase) {
      case 'broadcast': txt = N.broadcast; break;
      case 'train': txt = bad ? (s.attack === 'cancel' ? N.trainCancel : N.trainBad) : N.train; break;
      case 'upload': txt = bad ? N.uploadBad : N.upload; break;
      case 'aggregate': txt = s.aggregation === 'mean' ? (bad ? N.aggregate.meanBad : N.aggregate.mean) : N.aggregate[s.aggregation]; break;
      case 'evaluate': txt = state.round === 0 ? N.start : N.evaluate; break;
      default: txt = N.idle;
    }
    $('#narration').textContent = txt;
    const rl = $('#round-label');
    rl.textContent = s ? T.diagram.round + ' ' + state.round + ' / ' + s.rounds : '';
  }

  // ---------------------------------------------------------------- diagram
  const D = { W: 1000, H: 640, cx: 395, cy: 318, rx: 315, ry: 228, nodeR: 40 };
  let dg = null; // references to diagram elements

  function icon(type, parent) {
    const g = svg('g', { class: 'icon' }, parent);
    switch (type) {
      case 'doorbell':
        svg('rect', { x: -9, y: -16, width: 18, height: 32, rx: 5 }, g);
        svg('circle', { cx: 0, cy: 5, r: 4.5 }, g);
        svg('circle', { class: 'fill', cx: 0, cy: -8, r: 2 }, g);
        break;
      case 'thermostat':
        svg('circle', { cx: 0, cy: 0, r: 15 }, g);
        svg('path', { d: 'M -9 5 A 10 10 0 1 1 9 5' }, g);
        svg('path', { d: 'M 0 0 L 5 -6' }, g);
        svg('circle', { class: 'fill', cx: 0, cy: 0, r: 2.2 }, g);
        break;
      case 'baby':
        svg('rect', { x: -15, y: -11, width: 30, height: 21, rx: 3 }, g);
        svg('path', { d: 'M -5 14 L 5 14 M 0 10 L 0 14 M 9 -11 L 13 -18' }, g);
        svg('path', { d: 'M 0 4 C -7 -1 -6 -7 -2 -6 C -1 -6 0 -5 0 -4 C 0 -5 1 -6 2 -6 C 6 -7 7 -1 0 4 Z' }, g);
        break;
      case 'webcam':
        svg('circle', { cx: 0, cy: -4, r: 12 }, g);
        svg('circle', { cx: 0, cy: -4, r: 5 }, g);
        svg('path', { d: 'M -4 8 L -9 17 L 9 17 L 4 8' }, g);
        break;
      default: // camera
        svg('path', { d: 'M -16 -9 L 10 -9 L 10 5 L -16 5 Z' }, g);
        svg('path', { d: 'M 10 -5 L 17 -9 L 17 5 L 10 1' }, g);
        svg('circle', { cx: -3, cy: -2, r: 3.5 }, g);
        svg('path', { d: 'M -8 5 L -8 15 L 4 15' }, g);
    }
    return g;
  }

  function defaultSetup() {
    const test = Number(controls.testDev ? controls.testDev.value : 8);
    const clients = [];
    for (let d = 0; d < N_DEVICES; d++) if (d !== test) clients.push({ id: clients.length, device: d, malicious: false });
    return { clients, test_device: test, rounds: Number(controls.rounds ? controls.rounds.value : 10), aggregation: controls.agg ? controls.agg.value : 'mean', n_malicious: 0, placeholder: true };
  }

  function buildDiagram(setup) {
    const root = $('#diagram');
    root.innerHTML = '';
    const links = svg('g', {}, root);
    const packets = svg('g', {}, root); // below the nodes: packets slide out of / into them
    const nodes = svg('g', {}, root);
    const n = setup.clients.length;
    const clientEls = [];
    const pos = [];

    // unseen device on the right, outside of the federation
    const ux = 872, uy = D.cy;
    svg('line', { class: 'link test', x1: D.cx, y1: D.cy, x2: ux, y2: uy }, links);

    setup.clients.forEach((c, i) => {
      const a = -Math.PI / 2 + Math.PI / n + (2 * Math.PI * i) / n;
      const x = D.cx + D.rx * Math.cos(a), y = D.cy + D.ry * Math.sin(a);
      pos.push([x, y]);
      svg('line', { class: 'link', x1: D.cx, y1: D.cy, x2: x, y2: y }, links);

      const g = svg('g', { class: 'client' + (c.malicious ? ' malicious' : ''), transform: `translate(${x},${y})` }, nodes);
      const circ = 2 * Math.PI * (D.nodeR + 6);
      svg('circle', { class: 'node-bg', r: D.nodeR }, g);
      const ring = svg('circle', { class: 'progress-ring', r: D.nodeR + 6, transform: 'rotate(-90)', 'stroke-dasharray': circ, 'stroke-dashoffset': circ }, g);
      icon(DEVICE_TYPES[c.device], g);

      // "data stays here": a small database with a lock
      const db = svg('g', { transform: `translate(${D.nodeR - 4},${-D.nodeR + 2})` }, g);
      svg('title', {}, db).textContent = T.diagram.dataStays;
      svg('path', { class: 'data-icon', d: 'M -8 -6 L -8 6 A 8 3 0 0 0 8 6 L 8 -6 A 8 3 0 0 0 -8 -6 A 8 3 0 0 0 8 -6' }, db);
      svg('path', { class: 'data-icon', d: 'M -8 0 A 8 3 0 0 0 8 0' }, db);

      const below = y > D.cy - 10;
      const ty = below ? D.nodeR + 22 : -D.nodeR - 34;
      const name = svg('text', { class: 'node-name', y: ty, 'text-anchor': 'middle' }, g);
      svg('tspan', { class: 'node-num' }, name).textContent = (i + 1) + ' · ';
      svg('tspan', {}, name).textContent = T.devices[c.device];
      const sub = svg('text', { class: 'node-sub', y: ty + 19, 'text-anchor': 'middle' }, g);
      if (c.malicious) {
        // on the side of the node opposite to its name, so it never leaves the canvas
        const b = svg('text', { class: 'badge-bad', y: below ? -D.nodeR - 14 : D.nodeR + 26, 'text-anchor': 'middle' }, g);
        b.textContent = '⚠ ' + T.diagram.malicious;
      }
      svg('title', {}, g).textContent = (c.name || T.devices[c.device]) + (c.n_train ? ` — ${c.n_train} ${T.diagram.trainRecords}` : '');
      clientEls.push({ g, ring, circ, sub });
    });

    // server
    const sg = svg('g', { class: 'server', transform: `translate(${D.cx},${D.cy})` }, nodes);
    svg('circle', { class: 'spin-ring', r: 124 }, sg);
    svg('rect', { class: 'server-box', x: -114, y: -64, width: 228, height: 128, rx: 16 }, sg);
    const si = svg('g', { class: 'icon', transform: 'translate(0,-38)' }, sg);
    svg('rect', { x: -13, y: -12, width: 26, height: 10, rx: 2 }, si);
    svg('rect', { x: -13, y: 1, width: 26, height: 10, rx: 2 }, si);
    svg('circle', { class: 'fill', cx: 8, cy: -7, r: 1.6 }, si);
    svg('circle', { class: 'fill', cx: 8, cy: 6, r: 1.6 }, si);
    svg('text', { class: 'server-title', y: -2, 'text-anchor': 'middle' }, sg).textContent = T.diagram.server;
    const sSub = svg('text', { class: 'server-sub', y: 18, 'text-anchor': 'middle' }, sg);
    sSub.textContent = T.diagram.serverSub + ' · ' + T.aggShort[setup.aggregation];
    const sAcc = svg('text', { class: 'server-acc', y: 43, 'text-anchor': 'middle' }, sg);
    sAcc.textContent = T.diagram.globalModel + ': –';

    // unseen device
    const ug = svg('g', { class: 'client unseen', transform: `translate(${ux},${uy})` }, nodes);
    svg('circle', { class: 'node-bg', r: D.nodeR }, ug);
    icon(DEVICE_TYPES[setup.test_device], ug);
    svg('text', { class: 'node-name', y: D.nodeR + 22, 'text-anchor': 'middle' }, ug).textContent = T.devices[setup.test_device];
    svg('text', { class: 'node-sub', y: D.nodeR + 41, 'text-anchor': 'middle' }, ug).textContent = T.diagram.unseen;
    svg('text', { class: 'caption', y: D.nodeR + 59, 'text-anchor': 'middle' }, ug).textContent = T.diagram.unseenSub;
    const uAcc = svg('text', { class: 'server-acc', y: -D.nodeR - 16, 'text-anchor': 'middle' }, ug);

    svg('text', { class: 'caption', x: 16, y: D.H - 14 }, root).textContent = '🔒 ' + T.diagram.dataStays;

    dg = { setup, clientEls, pos, packets, server: sg, sAcc, unseen: ug, uAcc, upos: [ux, uy] };
  }

  function buildDiagramLegend() {
    const L = T.diagram;
    $('#diagram-legend').append(
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:var(--model)' }), L.legendModel]),
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:var(--update)' }), L.legendUpdate]),
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:var(--critical)' }), '⚠ ' + L.legendBad]),
      html('span', {}, [html('i', { class: 'sw-line' }), L.legendTest]),
    );
  }

  // Packets moving along the links
  let animToken = 0;
  function animatePackets(list, dur) {
    const token = ++animToken;
    const t0 = performance.now();
    const items = list.map((p) => {
      const c = svg('circle', { class: 'packet', r: p.r || 8, fill: p.color, cx: p.from[0], cy: p.from[1] }, dg.packets);
      return { ...p, c };
    });
    function frame(now) {
      if (token !== animToken) { items.forEach((p) => p.c.remove()); return; }
      let alive = false;
      for (const p of items) {
        const t = Math.max(0, Math.min(1, (now - t0 - (p.delay || 0)) / Math.max(dur - (p.delay || 0), 1)));
        const k = ease(t);
        p.c.setAttribute('cx', p.from[0] + (p.to[0] - p.from[0]) * k);
        p.c.setAttribute('cy', p.from[1] + (p.to[1] - p.from[1]) * k);
        p.c.setAttribute('opacity', t >= 1 ? 0 : 1);
        if (t < 1) alive = true;
      }
      if (alive) requestAnimationFrame(frame); else items.forEach((p) => p.c.remove());
    }
    requestAnimationFrame(frame);
  }

  function setRing(i, frac) {
    const e = dg.clientEls[i];
    e.ring.setAttribute('stroke-dashoffset', e.circ * (1 - frac));
  }

  // ---------------------------------------------------------------- run bookkeeping
  function currentRun() { return state.runs.find((r) => r.key === state.runKey); }
  function startRunRecord(key, cfg) {
    // re-running a scenario replaces its previous line instead of adding a duplicate
    state.runs = state.runs.filter((r) => r.key === key || r.label !== cfg.label);
    let run = state.runs.find((r) => r.key === key);
    if (!run) {
      while (state.runs.length >= MAX_RUNS) state.runs.shift();
      const used = new Set(state.runs.map((r) => r.slot));
      let slot = 1; while (used.has(slot)) slot++;
      run = { key, slot, label: cfg.label, short: cfg.short, rounds: cfg.rounds, clients: [], unseen: [] };
      state.runs.push(run);
    }
    run.clients = []; run.unseen = [];
    state.runKey = key;
  }
  function persistRuns() { store.set('fl-demo-runs-v2', state.runs); }

  // ---------------------------------------------------------------- charts
  const tooltip = $('#tooltip');
  function showTip(evt, title, rows) {
    tooltip.innerHTML = '';
    tooltip.appendChild(html('div', { class: 't-title', text: title }));
    for (const [sw, label, value] of rows) {
      tooltip.appendChild(html('div', { class: 't-row' }, [
        html('span', {}, [sw ? html('i', { class: 'key-line', style: `border-color:${sw}` }) : null, ' ' + label]),
        html('b', { text: value }),
      ]));
    }
    tooltip.hidden = false;
    const pad = 14;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    const r = tooltip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tooltip.style.left = x + 'px'; tooltip.style.top = y + 'px';
  }
  const hideTip = () => { tooltip.hidden = true; };

  function chartShell(id, title, note) {
    const root = $('#' + id);
    root.innerHTML = '';
    root.appendChild(html('h3', { text: title }));
    root.appendChild(html('p', { class: 'note', text: note }));
    const legend = html('div', { class: 'chart-legend' });
    root.appendChild(legend);
    const s = svg('svg', { viewBox: '0 0 420 185' });
    root.appendChild(s);
    return { root, legend, s, W: 420, H: 185 };
  }

  function lineChart(id, title, field) {
    const c = chartShell(id, title, T.charts.accNote);
    const m = { l: 40, r: 142, t: 10, b: 24 };
    const iw = c.W - m.l - m.r, ih = c.H - m.t - m.b;
    const runs = state.runs.filter((r) => r[field].length);
    const xMax = Math.max(2, ...state.runs.map((r) => r.rounds || 0));
    const X = (v) => m.l + (v / xMax) * iw;
    const Y = (v) => m.t + (1 - v) * ih;

    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg('line', { class: v === 0 ? 'baseline' : 'gridline', x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v) }, c.s);
      svg('text', { class: 'tick', x: m.l - 6, y: Y(v) + 4, 'text-anchor': 'end' }, c.s).textContent = pct(v);
    }
    svg('text', { class: 'tick', x: m.l + iw - 4, y: Y(0.5) + 14, 'text-anchor': 'end' }, c.s).textContent = T.charts.random;
    const step = xMax <= 12 ? 1 : xMax <= 24 ? 2 : 5;
    for (let r = 0; r <= xMax; r += step) svg('text', { class: 'tick', x: X(r), y: c.H - 8, 'text-anchor': 'middle' }, c.s).textContent = r;
    svg('text', { class: 'tick', x: m.l + iw + 16, y: c.H - 8, 'text-anchor': 'start' }, c.s).textContent = T.charts.round;

    if (!runs.length) {
      svg('text', { class: 'empty', x: m.l + iw / 2, y: m.t + ih / 2 - 16, 'text-anchor': 'middle' }, c.s).textContent = T.charts.empty;
    }
    // legend (always for >= 2 series; single series is named by the title)
    for (const r of runs) {
      const item = html('span', { title: r.label }, [html('i', { class: 'key-line', style: `border-color:var(--series-${r.slot})` }), r.short]);
      c.legend.appendChild(item);
    }

    const ends = [];
    for (const r of runs) {
      const pts = r[field];
      const color = `var(--series-${r.slot})`;
      svg('path', { class: 'series-line', stroke: color, d: pts.map(([x, y], i) => (i ? 'L' : 'M') + X(x) + ' ' + Y(y)).join(' ') }, c.s);
      const last = pts[pts.length - 1];
      svg('circle', { class: 'marker', cx: X(last[0]), cy: Y(last[1]), r: 4.5, fill: color }, c.s);
      ends.push({ y: Y(last[1]), x: X(last[0]), text: r.short + ' ' + pct(last[1]), color });
    }
    // direct labels at line ends, with leader lines when they would collide
    ends.sort((a, b) => a.y - b.y);
    let prev = -Infinity;
    for (const e of ends) {
      const ly = Math.max(e.y, prev + 15);
      prev = ly;
      const lx = m.l + iw + 8;
      if (Math.abs(ly - e.y) > 2 || e.x < m.l + iw - 1) svg('line', { class: 'crosshair', x1: e.x + 5, y1: e.y, x2: lx - 2, y2: ly - 4 }, c.s);
      svg('text', { class: 'direct-label small', x: lx, y: ly }, c.s).textContent = e.text;
    }

    // hover: crosshair + tooltip with every run's value at that round
    const cross = svg('line', { class: 'crosshair', y1: m.t, y2: m.t + ih, opacity: 0 }, c.s);
    const hit = svg('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent' }, c.s);
    hit.addEventListener('mousemove', (evt) => {
      if (!runs.length) return;
      const box = c.s.getBoundingClientRect();
      const sx = ((evt.clientX - box.left) / box.width) * c.W;
      const round = Math.max(0, Math.min(xMax, Math.round(((sx - m.l) / iw) * xMax)));
      cross.setAttribute('x1', X(round)); cross.setAttribute('x2', X(round)); cross.setAttribute('opacity', 1);
      const rows = runs.map((r) => {
        const p = r[field].find(([x]) => x === round);
        return [`var(--series-${r.slot})`, r.short, p ? pct(p[1], 1) : '–'];
      });
      showTip(evt, T.charts.round + ' ' + round, rows);
    });
    hit.addEventListener('mouseleave', () => { cross.setAttribute('opacity', 0); hideTip(); });
  }

  function normsChart() {
    const title = T.charts.norms + (state.norms ? ` (${T.diagram.round.toLowerCase()} ${state.norms.round})` : '');
    const c = chartShell('chart-norms', title, T.charts.normsNote);
    c.legend.append(
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:var(--series-1);border-radius:3px;width:10px;height:10px' }), T.charts.honest]),
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:var(--critical);border-radius:3px;width:10px;height:10px' }), '⚠ ' + T.charts.bad]),
    );
    const m = { l: 40, r: 10, t: 14, b: 30 };
    const iw = c.W - m.l - m.r, ih = c.H - m.t - m.b;
    if (!state.norms || !state.setup) {
      svg('line', { class: 'baseline', x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih }, c.s);
      svg('text', { class: 'empty', x: m.l + iw / 2, y: m.t + ih / 2, 'text-anchor': 'middle' }, c.s).textContent = T.charts.empty;
      return;
    }
    const { values } = state.norms;
    const clients = state.setup.clients;
    const vmax = Math.max(...values) * 1.1 || 1;
    const nice = niceMax(vmax);
    const Y = (v) => m.t + ih - (v / nice) * ih;
    for (let k = 0; k <= 4; k++) {
      const v = (nice * k) / 4;
      svg('line', { class: k === 0 ? 'baseline' : 'gridline', x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v) }, c.s);
      svg('text', { class: 'tick', x: m.l - 6, y: Y(v) + 4, 'text-anchor': 'end' }, c.s).textContent = fmtTick(v, nice / 4);
    }
    const band = iw / values.length;
    const bw = Math.min(24, band - 8);
    values.forEach((v, i) => {
      const x = m.l + band * i + (band - bw) / 2;
      const bad = clients[i] && clients[i].malicious;
      const y = Y(v), h = Math.max(1, m.t + ih - y);
      const r = Math.min(4, h);
      // rounded data-end, square at the baseline
      const d = `M${x},${m.t + ih} L${x},${y + r} Q${x},${y} ${x + r},${y} L${x + bw - r},${y} Q${x + bw},${y} ${x + bw},${y + r} L${x + bw},${m.t + ih} Z`;
      svg('path', { d, fill: bad ? 'var(--critical)' : 'var(--series-1)' }, c.s);
      svg('text', { class: 'tick', x: x + bw / 2, y: c.H - 12, 'text-anchor': 'middle' }, c.s).textContent = (bad ? '⚠' : '') + (i + 1);
      if (bad) svg('text', { class: 'direct-label', x: x + bw / 2, y: y - 5, 'text-anchor': 'middle' }, c.s).textContent = fmtNum(v);
      const hit = svg('rect', { x: m.l + band * i, y: m.t, width: band, height: ih, fill: 'transparent' }, c.s);
      hit.addEventListener('mousemove', (evt) => showTip(evt, (i + 1) + ' · ' + T.devices[clients[i].device],
        [[null, bad ? '⚠ ' + T.charts.bad : T.charts.honest, ''], [null, T.charts.updateSize, fmtNum(v)]]));
      hit.addEventListener('mouseleave', hideTip);
    });
    svg('text', { class: 'tick', x: m.l + iw, y: c.H - 0, 'text-anchor': 'end' }, c.s).textContent = T.charts.client;
  }

  function scatterChart() {
    const title = T.charts.scatter + (state.scatter ? ` (${T.diagram.round.toLowerCase()} ${state.scatter.round})` : '');
    const c = chartShell('chart-scatter', title, T.charts.scatterNote);
    c.legend.append(
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:var(--series-1)' }), T.charts.honest]),
      html('span', {}, ['✕ ', '⚠ ' + T.charts.bad]),
      html('span', {}, [html('i', { class: 'sw-dot', style: 'background:transparent;border:2.5px solid var(--text-primary)' }), T.charts.aggResult]),
    );
    const m = { l: 10, r: 10, t: 10, b: 10 };
    const iw = c.W - m.l - m.r, ih = c.H - m.t - m.b;
    const cx = m.l + iw / 2, cy = m.t + ih / 2;
    svg('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'none', class: 'gridline', rx: 6 }, c.s);
    svg('line', { class: 'gridline', x1: cx, x2: cx, y1: m.t, y2: m.t + ih }, c.s);
    svg('line', { class: 'gridline', x1: m.l, x2: m.l + iw, y1: cy, y2: cy }, c.s);
    if (!state.scatter || !state.setup) {
      svg('text', { class: 'empty', x: cx, y: cy - 10, 'text-anchor': 'middle' }, c.s).textContent = T.charts.empty;
      return;
    }
    const { points, agg, norms } = state.scatter;
    const all = points.concat([agg]);
    const ext = Math.max(1e-9, ...all.map(([x, y]) => Math.max(Math.abs(x), Math.abs(y)))) * 1.15;
    const sx = (iw / 2) / ext, sy = (ih / 2) / ext;
    const s = Math.min(sx, sy);
    const P = ([x, y]) => [cx + x * s, cy - y * s];
    const clients = state.setup.clients;
    points.forEach((p, i) => {
      const [x, y] = P(p);
      const bad = clients[i] && clients[i].malicious;
      let mark;
      if (bad) {
        mark = svg('g', {}, c.s);
        svg('path', { d: `M${x - 6},${y - 6} L${x + 6},${y + 6} M${x + 6},${y - 6} L${x - 6},${y + 6}`, stroke: 'var(--surface-1)', 'stroke-width': 6, 'stroke-linecap': 'round' }, mark);
        svg('path', { d: `M${x - 6},${y - 6} L${x + 6},${y + 6} M${x + 6},${y - 6} L${x - 6},${y + 6}`, stroke: 'var(--critical)', 'stroke-width': 3, 'stroke-linecap': 'round' }, mark);
        svg('text', { class: 'direct-label', x: x + 10, y: y + 4 }, c.s).textContent = '⚠' + (i + 1);
      } else {
        mark = svg('circle', { class: 'marker', cx: x, cy: y, r: 5.5, fill: 'var(--series-1)' }, c.s);
      }
      const hit = svg('circle', { cx: x, cy: y, r: 12, fill: 'transparent' }, c.s);
      hit.addEventListener('mousemove', (evt) => showTip(evt, (i + 1) + ' · ' + T.devices[clients[i].device],
        [[null, bad ? '⚠ ' + T.charts.bad : T.charts.honest, ''], [null, T.charts.updateSize, fmtNum(norms[i])]]));
      hit.addEventListener('mouseleave', hideTip);
    });
    const [ax, ay] = P(agg);
    svg('circle', { cx: ax, cy: ay, r: 9, fill: 'none', stroke: 'var(--surface-1)', 'stroke-width': 6 }, c.s);
    svg('circle', { cx: ax, cy: ay, r: 9, fill: 'none', stroke: 'var(--text-primary)', 'stroke-width': 2.5 }, c.s);
    const lbl = svg('text', { class: 'direct-label', x: ax + 13, y: ay - 8 }, c.s);
    lbl.textContent = T.charts.aggResult;
    if (ax > c.W - 130) { lbl.setAttribute('x', ax - 13); lbl.setAttribute('text-anchor', 'end'); }
  }

  function niceMax(v) {
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const k of [1, 2, 2.5, 5, 10]) if (k * p >= v) return k * p;
    return 10 * p;
  }
  function fmtNum(v) {
    const txt = v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v >= 0.01 ? v.toFixed(2) : v === 0 ? '0' : v.toPrecision(2);
    return txt.replace('.', ',');
  }
  function fmtTick(v, step) {
    const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return v.toFixed(decimals).replace('.', ',');
  }

  function renderTable() {
    $('#table-summary').textContent = T.charts.table;
    const wrap = $('#table-wrap');
    wrap.innerHTML = '';
    const runs = state.runs.filter((r) => r.clients.length);
    if (!runs.length) { wrap.textContent = T.charts.empty; return; }
    const maxR = Math.max(...runs.map((r) => r.clients.length)) - 1;
    const table = html('table');
    const h1 = html('tr', {}, [html('th', { text: T.charts.round })]);
    for (const r of runs) {
      h1.appendChild(html('th', { text: r.short + ' — ' + T.charts.colClients }));
      h1.appendChild(html('th', { text: r.short + ' — ' + T.charts.colUnseen }));
    }
    table.appendChild(html('thead', {}, [h1]));
    const tb = html('tbody');
    for (let k = 0; k <= maxR; k++) {
      const tr = html('tr', {}, [html('td', { text: String(k) })]);
      for (const r of runs) {
        const a = r.clients.find(([x]) => x === k), b = r.unseen.find(([x]) => x === k);
        tr.appendChild(html('td', { text: a ? pct(a[1], 1) : '–' }));
        tr.appendChild(html('td', { text: b ? pct(b[1], 1) : '–' }));
      }
      tb.appendChild(tr);
    }
    table.appendChild(tb);
    wrap.appendChild(table);
  }

  function renderCharts() {
    lineChart('chart-clients', T.charts.accClients, 'clients');
    lineChart('chart-unseen', T.charts.accUnseen, 'unseen');
    normsChart();
    scatterChart();
    renderTable();
  }

  // ---------------------------------------------------------------- events from the server
  function handle(ev) {
    switch (ev.type) {
      case 'status':
        state.status = ev;
        renderStatus();
        narrate();
        if (ev.data === 'ready' && !state.setup && !ev.running && dg && dg.setup.placeholder) buildDiagram(defaultSetup());
        break;
      case 'log':
        state.lastLog = ev.text;
        narrate();
        break;
      case 'run_start':
        state.hasModel = false;
        updateButtons();
        state.ended = null;
        state.norms = null; state.scatter = null;
        startRunRecord(ev.run_key, ev.config);
        renderCharts();
        break;
      case 'setup':
        state.setup = ev;
        state.round = 0;
        buildDiagram(ev);
        renderCharts();
        break;
      case 'round_start':
        state.round = ev.round;
        narrate();
        break;
      case 'phase':
        if (!dg) break;
        setPhase(ev.phase);
        dg.server.classList.toggle('aggregating', ev.phase === 'aggregate');
        dg.unseen.classList.toggle('testing', ev.phase === 'evaluate');
        dg.clientEls.forEach((e) => e.g.classList.toggle('training', ev.phase === 'train'));
        if (ev.phase === 'broadcast') {
          dg.clientEls.forEach((e, i) => { setRing(i, 0); e.sub.textContent = ''; e.sub.classList.remove('bad'); });
          animatePackets(dg.pos.map((p, i) => ({ from: [D.cx, D.cy], to: p, color: 'var(--model)', delay: i * 35 })), ev.dur || 1000);
        } else if (ev.phase === 'upload') {
          const honestNorms = ev.norms.filter((_, i) => !state.setup.clients[i].malicious);
          const ref = honestNorms.length ? honestNorms.slice().sort((a, b) => a - b)[Math.floor(honestNorms.length / 2)] : 1;
          animatePackets(dg.pos.map((p, i) => {
            const bad = state.setup.clients[i].malicious;
            const r = Math.max(6, Math.min(20, 8 * Math.sqrt((ev.norms[i] || ref) / (ref || 1))));
            return { from: p, to: [D.cx, D.cy], color: bad ? 'var(--critical)' : 'var(--update)', r, delay: i * 35 };
          }), ev.dur || 1000);
          state.norms = { round: ev.round, values: ev.norms };
          normsChart();
        } else if (ev.phase === 'evaluate' && ev.round > 0) {
          animatePackets([{ from: [D.cx, D.cy], to: dg.upos, color: 'var(--model)' }], 700 / Math.max(state.status.speed || 1, 0.25));
        }
        break;
      case 'train_progress':
        if (!dg) break;
        dg.clientEls.forEach((_, i) => setRing(i, ev.progress));
        break;
      case 'local_done':
        if (!dg) break;
        ev.local_acc.forEach((a, i) => {
          const e = dg.clientEls[i];
          setRing(i, 1);
          e.sub.textContent = T.diagram.localModel + ' ' + pct(a);
          e.sub.classList.toggle('bad', a < 0.5);
        });
        break;
      case 'aggregated':
        state.scatter = { round: ev.round, points: ev.points, agg: ev.agg_point, norms: ev.norms };
        scatterChart();
        break;
      case 'global_eval': {
        if (!state.hasModel) { state.hasModel = true; updateButtons(); }
        if (!dg) break;
        dg.sAcc.textContent = T.diagram.globalModel + ': ' + pct(ev.local.acc);
        dg.uAcc.textContent = T.diagram.accuracy + ' ' + pct(ev.unseen.acc);
        const run = currentRun();
        if (run) {
          run.clients = run.clients.filter(([x]) => x !== ev.round).concat([[ev.round, ev.local.acc]]);
          run.unseen = run.unseen.filter(([x]) => x !== ev.round).concat([[ev.round, ev.unseen.acc]]);
          persistRuns();
        }
        lineChart('chart-clients', T.charts.accClients, 'clients');
        lineChart('chart-unseen', T.charts.accUnseen, 'unseen');
        renderTable();
        break;
      }
      case 'done':
      case 'stopped':
      case 'error':
        state.ended = ev.type;
        state.phase = null;
        if (dg) {
          dg.server.classList.remove('aggregating');
          dg.unseen.classList.remove('testing');
          dg.clientEls.forEach((e) => e.g.classList.remove('training'));
        }
        document.querySelectorAll('#steps li').forEach((li) => li.classList.remove('active'));
        if (ev.type === 'error') $('#narration').textContent = T.status.error + ': ' + ev.text;
        else narrate();
        renderStatus();
        break;
    }
  }

  // ---------------------------------------------------------------- "try the model"
  // Real records from the unknown device (never used in training) are sent through the current global model.
  let predictToken = 0;
  function buildPredict() {
    const P = T.predict;
    const list = html('div', { class: 'predict-list', id: 'predict-list' });
    const head = html('div', { class: 'prow prow-head shown' }, [
      html('span', { text: P.truth }), html('span', { text: P.input }), html('span', { text: P.output }), html('span', { text: '' }),
    ]);
    const again = html('button', { class: 'btn primary', id: 'predict-again', text: '↻ ' + P.again });
    const close = html('button', { class: 'btn', id: 'predict-close', text: P.close });
    const dialog = html('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'predict-title' }, [
      html('h2', { id: 'predict-title', text: P.title }),
      html('p', { class: 'predict-sub', id: 'predict-sub' }),
      head, list,
      html('div', { class: 'predict-foot' }, [html('span', { id: 'predict-summary', class: 'predict-summary' }), html('div', { class: 'buttons' }, [again, close])]),
    ]);
    const backdrop = html('div', { class: 'modal-backdrop', id: 'predict', hidden: '' }, [dialog]);
    backdrop.addEventListener('click', (e) => { if (e.target === backdrop) closePredict(); });
    again.addEventListener('click', runPredict);
    close.addEventListener('click', closePredict);
    document.body.appendChild(backdrop);
  }
  const predictOpen = () => !$('#predict').hidden;
  function openPredict() { $('#predict').hidden = false; runPredict(); }
  function closePredict() { predictToken++; $('#predict').hidden = true; controls.tryBtn.focus(); }

  function featureStrip(values) {
    // the 115 input numbers after scaling to 0–1, one thin bar each
    const s = svg('svg', { viewBox: '0 0 230 36', class: 'strip', 'aria-hidden': 'true', preserveAspectRatio: 'none' });
    svg('line', { class: 'baseline', x1: 0, x2: 230, y1: 35.5, y2: 35.5 }, s);
    values.forEach((v, i) => svg('rect', { x: i * 2, y: 35 - v * 33, width: 1.4, height: Math.max(0.5, v * 33), fill: 'var(--series-1)' }, s));
    return s;
  }

  async function runPredict() {
    const P = T.predict;
    const token = ++predictToken;
    const list = $('#predict-list');
    list.innerHTML = '';
    $('#predict-summary').textContent = '';
    let res;
    const instant = state.autoTried && !state.autoDone; // `?try=1`: everything drawn during page load, for screenshots
    try {
      if (instant) {
        state.autoDone = true;
        const x = new XMLHttpRequest();
        x.open('POST', '/api/predict', false);
        x.setRequestHeader('Content-Type', 'application/json');
        x.send(JSON.stringify({ n_each: 4 }));
        res = JSON.parse(x.responseText);
      } else {
        const r = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ n_each: 4 }) });
        res = await r.json();
      }
    } catch (e) { res = { error: String(e) }; }
    if (token !== predictToken) return;
    if (res.error) { $('#predict-sub').textContent = P.noModel; return; }
    $('#predict-sub').textContent = P.subtitle.replace('{round}', res.round).replace('{device}', T.devices[res.device_id])
      + (res.label ? ' ' + P.scenario + ': ' + res.label + '.' : '');

    const step = instant ? 0 : 900 / Math.max(currentSpeed(), 0.25);
    const wait = (ms) => (ms > 0 ? new Promise((r) => setTimeout(r, ms)) : null);
    let ok = 0;
    for (let k = 0; k < res.items.length; k++) {
      const it = res.items[k];
      const truth = html('span', { class: 'chip ' + (it.attack ? 'attack' : 'normal'), text: (it.attack ? '⚠ ' : '') + (T.traffic[it.kind] || it.kind) });
      const fill = html('div', { class: 'meter-fill ' + (it.score > 0.5 ? 'attack' : 'normal') });
      const meter = html('div', { class: 'meter' }, [fill, html('div', { class: 'meter-tick', title: P.threshold })]);
      const value = html('span', { class: 'meter-value', text: P.attackProb + ' ' + it.score.toFixed(2).replace('.', ',') });
      const verdict = html('span', { class: 'verdict' });
      const row = html('div', { class: 'prow' }, [
        html('div', {}, [truth]),
        html('div', {}, [featureStrip(it.features)]),
        html('div', { class: 'out' }, [meter, value]),
        verdict,
      ]);
      list.appendChild(row);
      if (instant) row.classList.add('shown'); else requestAnimationFrame(() => row.classList.add('shown'));
      if (step) await wait(step * 0.35);
      if (token !== predictToken) return;
      fill.style.width = (100 * it.score).toFixed(1) + '%';
      if (step) await wait(step * 0.65);
      if (token !== predictToken) return;
      verdict.append(
        html('b', { class: it.score > 0.5 ? 'v-attack' : 'v-normal', text: (it.score > 0.5 ? '⚠ ' + P.verdictAttack : P.verdictNormal) }),
        html('span', { class: it.correct ? 'v-ok' : 'v-bad', text: it.correct ? P.correct : P.wrong }),
      );
      if (it.correct) ok++;
    }
    $('#predict-summary').textContent = P.summary.replace('{ok}', ok).replace('{n}', res.items.length);
  }

  function connect() {
    const es = new EventSource('/api/events');
    es.onmessage = (e) => handle(JSON.parse(e.data));
    es.onerror = () => { /* EventSource reconnects automatically */ };
  }

  // ---------------------------------------------------------------- init
  buildPredict();
  buildControls();
  buildSteps();
  buildDiagramLegend();
  buildDiagram(defaultSetup());
  renderCharts();
  renderStatus();
  narrate();
  connect();
  // `?try=1` in the address opens "try the model" right away (used to check the window with screenshots)
  if (new URLSearchParams(location.search).has('try')) { state.autoTried = true; openPredict(); }
})();
