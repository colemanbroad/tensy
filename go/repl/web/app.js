(() => {
  'use strict';

  // ---- Presets ----
  const PRESETS = [
    {
      id: 'wave2d',
      label: '2D Wave Interference',
      fn: 'wave_field',
      dims: 'y=64 x=64',
      statics: '',
      dtype: 'f32',
      gradWrt: '',
      inputPreset: '',
      cmap: 'rdbu',
      scale: 'sym',
      code: `# 2D Standing Wave Interference + Radial Envelope
type Y int
y : Y
type X int
x : X

wave_field(freq : float) -> [y x]float
    yn[y] = (2.0 * y / (|y| - 1)) - 1.0
    xn[x] = (2.0 * x / (|x| - 1)) - 1.0
    r1 = sqrt((xn + 0.35)^2 + (yn + 0.2)^2)
    r2 = sqrt((xn - 0.35)^2 + (yn - 0.25)^2)
    env = exp(-1.6 * (xn^2 + yn^2))
    k = 18.0 + 4.0 * freq
    (sin(k * r1) + cos(k * r2)) * env
`,
    },
    {
      id: 'lsd3d',
      label: '3D Local Shape Descriptors (lsd3d)',
      example: 'lsd.tensy',
      fn: 'lsd3d',
      dims: 'z=12 y=24 x=24 d=3 kz=11 ky=17 kx=17 lb=8',
      statics: '',
      dtype: 'f32',
      gradWrt: '',
      inputPreset: 'lsd3d',
      cmap: 'rdbu',
      scale: 'sym',
    },
    {
      id: 'attn',
      label: 'Causal Self-Attention [b h pos pos\']',
      fn: 'causal_attn',
      dims: 'b=2 h=4 pos=24 c=16',
      statics: '',
      dtype: 'f32',
      gradWrt: '',
      inputPreset: '',
      cmap: 'viridis',
      scale: 'auto',
      code: `# Multi-Head Causal Self-Attention Weights
# Scrub b (Batch) and h (Head) sliders to inspect attention maps.
type Batch int
b : Batch
type Head int
h : Head
type Seq int
pos pos' : Seq
type HeadDim int
c : HeadDim

causal_attn(q[b h pos c], k[b h pos' c]) -> [b h pos pos']float
    sc = (q *c k) / sqrt(c)
    mask[pos pos'] = sc if pos' <= pos else -1e9
    softmax{pos'}(mask)
`,
    },
    {
      id: 'act1d',
      label: '1D Activations & Softmax Curves',
      fn: 'activations',
      dims: 'i=96',
      statics: '',
      dtype: 'f32',
      gradWrt: '',
      inputPreset: 'ramp',
      cmap: 'viridis',
      scale: 'auto',
      code: `# 1D Activation Functions over a linear ramp x in [-4, 4]
type Axis int
i : Axis

type Curves
    gelu_y    : [i]float
    silu_y    : [i]float
    softmax_y : [i]float
    tanh_y    : [i]float

activations(x[i]) -> Curves
    Curves(
        gelu_y    = gelutanh(x),
        silu_y    = silu(x),
        softmax_y = softmax{i}(x),
        tanh_y    = tanh(x)
    )
`,
    },
    {
      id: 'components3d',
      label: '3D Connected Components',
      example: 'components.tensy',
      fn: 'components',
      dims: 'z=12 h=20 w=20',
      statics: 'steps=28',
      dtype: 'f32',
      gradWrt: '',
      inputPreset: 'components3d',
      cmap: 'turbo',
      scale: 'clip',
    },
    {
      id: 'moe',
      label: 'MoE Capacity Dispatch (Switch)',
      example: 'moe.tensy',
      fn: 'moe_capacity',
      dims: 'n=24 m=16 f=32 e=4',
      statics: 'k=2 cap=16',
      dtype: 'f32',
      gradWrt: '',
      inputPreset: '',
      cmap: 'rdbu',
      scale: 'sym',
    },
    {
      id: 'gpt2',
      label: 'GPT-2 Loss + Go AD Gradients',
      example: 'gpt2.tensy',
      fn: 'gptloss',
      dims: 'b=2 pos=12 dim=24 h=4 c=6 f=48 l=2 vo=32',
      statics: '',
      dtype: 'f32',
      gradWrt: 'p',
      inputPreset: '',
      cmap: 'rdbu',
      scale: 'sym',
    },
  ];

  // ---- Colormap LUTs (256 RGB stops) ----
  const CMAP_STOPS = {
    viridis: [
      [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142],
      [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89],
      [180, 222, 44], [253, 231, 37],
    ],
    magma: [
      [0, 0, 4], [24, 15, 61], [68, 15, 118], [114, 31, 129],
      [158, 47, 127], [205, 64, 113], [241, 96, 93], [253, 149, 103],
      [254, 201, 141], [252, 253, 191],
    ],
    rdbu: [
      [33, 102, 172], [67, 147, 195], [146, 197, 222], [209, 229, 240],
      [247, 247, 247], [253, 219, 199], [244, 165, 130], [214, 96, 77],
      [178, 24, 43],
    ],
    turbo: [
      [48, 18, 59], [70, 107, 227], [40, 188, 235], [50, 242, 152],
      [164, 252, 60], [238, 207, 58], [251, 126, 33], [208, 47, 5],
      [122, 4, 3],
    ],
    gray: [
      [12, 14, 20], [64, 70, 82], [130, 138, 152], [200, 208, 220], [250, 252, 255],
    ],
  };

  function buildLUT(stops) {
    const lut = new Uint8ClampedArray(256 * 3);
    const n = stops.length - 1;
    for (let i = 0; i < 256; i++) {
      const t = (i / 255) * n;
      const idx = Math.min(n - 1, Math.floor(t));
      const f = t - idx;
      const a = stops[idx];
      const b = stops[idx + 1];
      lut[i * 3] = Math.round(a[0] + (b[0] - a[0]) * f);
      lut[i * 3 + 1] = Math.round(a[1] + (b[1] - a[1]) * f);
      lut[i * 3 + 2] = Math.round(a[2] + (b[2] - a[2]) * f);
    }
    return lut;
  }

  const LUTS = {};
  for (const [k, s] of Object.entries(CMAP_STOPS)) LUTS[k] = buildLUT(s);

  // ---- Application State ----
  const state = {
    presetId: 'wave2d',
    inputPreset: '',
    checkData: null,
    runData: null,
    selectedList: 'outputs', // 'outputs' | 'inputs'
    selectedIdx: 0,
    plotMode: 'auto', // 'auto' | 'heatmap' | 'line' | 'hist' | 'table'
    cmap: 'rdbu',
    scale: 'sym',
    axisY: 0,
    axisX: 1,
    sliceIndices: {}, // axisIdx -> int
    playTimer: null,
    pinnedRow: null, // for 1D cross-section drawer on heatmap click
    diagMode: 'svg',
    diagData: null,
    scalarHistory: {}, // key -> float[]
    lastPlotGeom: null,
  };

  // ---- DOM References ----
  const $ = (id) => document.getElementById(id);
  const elPreset = $('preset-select');
  const elDType = $('dtype-select');
  const elGrad = $('grad-select');
  const elRemat = $('remat-check');
  const elSeed = $('seed-input');
  const elReroll = $('reroll-btn');
  const elRunBtn = $('run-btn');
  const elTimings = $('timings');
  const elStatus = $('server-status');

  const elFn = $('fn-select');
  const elDims = $('dims-input');
  const elStatics = $('statics-input');
  const elProbes = $('probes-input');
  const elEditor = $('code-editor');
  const elHighlight = $('code-highlight');
  const elGutter = $('editor-gutter');
  const elHoverCard = $('hover-card');
  const elDiagBar = $('diag-bar');

  const elOutPills = $('output-pills');
  const elInPills = $('input-pills');
  const elInStripRow = $('input-strip-row');
  const elSliceBar = $('slice-bar');
  const elStatsBar = $('stats-bar');
  const elCmap = $('cmap-select');
  const elScale = $('scale-select');

  const elCanvasWrap = $('canvas-wrap');
  const elCanvas = $('plot-canvas');
  const elTooltip = $('plot-tooltip');
  const elScalarView = $('scalar-view');
  const elTableView = $('table-view');
  const elErrorView = $('error-view');

  const elProfileBar = $('profile-bar');
  const elProfileTitle = $('profile-title');
  const elProfileCanvas = $('profile-canvas');
  const elProfileClose = $('profile-close');

  const elShapesContent = $('shapes-content');
  const elDiagContent = $('diagram-content');
  const elAdCode = $('ad-code-view');
  const elAdSubtitle = $('ad-subtitle');
  const elMlirBadges = $('mlir-badges');
  const elMlirCode = $('mlir-code-view');
  const elPrecEditor = $('prec-editor');
  const elSchedEditor = $('sched-editor');
  const elSchedDefault = $('sched-default-view');
  const elSchedNotes = $('sched-notes-view');

  // ---- Helpers ----
  function escHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function fmtNum(v) {
    if (!Number.isFinite(v)) return String(v);
    const av = Math.abs(v);
    if (av === 0) return '0';
    if (av >= 1e5 || av < 1e-3) return v.toExponential(3);
    if (Math.abs(v - Math.round(v)) < 1e-9 && av < 1e6) return String(Math.round(v));
    return v.toFixed(4).replace(/\.?0+$/, '');
  }

  function parseKV(str) {
    const out = {};
    for (const part of String(str || '').split(/[\s,;]+/)) {
      if (!part) continue;
      const eq = part.indexOf('=');
      if (eq <= 0) continue;
      const k = part.slice(0, eq).trim();
      const v = parseInt(part.slice(eq + 1).trim(), 10);
      if (k && Number.isFinite(v)) out[k] = v;
    }
    return out;
  }

  function hashColorIdx(ax) {
    const base = ax.replace(/['"]+$/, '');
    let h = 0;
    for (let i = 0; i < base.length; i++) h = (h * 31 + base.charCodeAt(i)) | 0;
    return Math.abs(h) % 6;
  }

  // ---- Tensy Syntax Highlighting ----
  const KEYWORDS = new Set([
    'to', 'in', 'for', 'scan', 'of', 'with', 'type', 'if', 'else', 'sum', 'mean', 'max', 'min', 'prod',
    'assert', 'grad', 'stopgrad', 'ravel', 'not', 'and', 'or', 'true', 'false', 'rank',
  ]);
  const TYPES = new Set(['float', 'int', 'bool']);

  function highlightTensy(code, errLines = new Set(), knownAxes = new Set()) {
    const lines = code.split('\n');
    const out = [];
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      let html = '';
      let i = 0;
      while (i < line.length) {
        const ch = line[i];
        if (ch === '#') {
          html += `<span class="tok-com">${escHtml(line.slice(i))}</span>`;
          break;
        }
        // Numbers
        if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(line[i + 1] || ''))) {
          let j = i;
          while (j < line.length && /[0-9.eE+-]/.test(line[j])) {
            if ((line[j] === '+' || line[j] === '-') && line[j - 1] !== 'e' && line[j - 1] !== 'E') break;
            j++;
          }
          html += `<span class="tok-num">${escHtml(line.slice(i, j))}</span>`;
          i = j;
          continue;
        }
        // Identifiers
        if (/[A-Za-z_]/.test(ch)) {
          let j = i;
          while (j < line.length && /[A-Za-z0-9_']/.test(line[j])) j++;
          const word = line.slice(i, j);
          const nextCh = line[j] || '';
          const base = word.replace(/'+/g, '');
          if (KEYWORDS.has(word)) {
            html += `<span class="tok-kw">${escHtml(word)}</span>`;
          } else if (TYPES.has(word)) {
            html += `<span class="tok-ty">${escHtml(word)}</span>`;
          } else if (/^[A-Z]/.test(word)) {
            html += `<span class="tok-dom">${escHtml(word)}</span>`;
          } else if (nextCh === '(' || nextCh === '{') {
            html += `<span class="tok-fn">${escHtml(word)}</span>`;
          } else if (knownAxes.has(word) || knownAxes.has(base)) {
            html += `<span class="tok-ax${hashColorIdx(word)}">${escHtml(word)}</span>`;
          } else {
            html += escHtml(word);
          }
          i = j;
          continue;
        }
        // Operators
        if ('->=<>*+/|^!?:'.includes(ch)) {
          html += `<span class="tok-op">${escHtml(ch)}</span>`;
          i++;
          continue;
        }
        html += escHtml(ch);
        i++;
      }
      if (errLines.has(li + 1)) {
        out.push(`<span class="line-err">${html || ' '}</span>`);
      } else {
        out.push(html);
      }
    }
    return out.join('\n') + '\n';
  }

  function refreshEditorView() {
    const code = elEditor.value;
    const lineCount = code.split('\n').length;
    let gut = '';
    for (let i = 1; i <= lineCount; i++) gut += i + '\n';
    elGutter.textContent = gut;

    const errLines = new Set();
    const knownAxes = new Set();
    if (state.checkData) {
      for (const d of state.checkData.diags || []) {
        if (d.Severity === 'error' && d.Line > 0) errLines.add(d.Line);
      }
      for (const ax of Object.keys(state.checkData.domains || {})) knownAxes.add(ax);
    }
    elHighlight.innerHTML = highlightTensy(code, errLines, knownAxes);
    syncEditorScroll();
  }

  function syncEditorScroll() {
    elHighlight.scrollTop = elEditor.scrollTop;
    elHighlight.scrollLeft = elEditor.scrollLeft;
    elGutter.scrollTop = elEditor.scrollTop;
  }

  // ---- Live Caret Hover Inspector (Shapes + Per-Axis Domains) ----
  function updateHoverCard() {
    if (!state.checkData) {
      elHoverCard.classList.add('hidden');
      return;
    }
    const text = elEditor.value;
    const pos = elEditor.selectionStart;
    if (pos == null) return;

    // Extract word at caret
    let s = pos, e = pos;
    while (s > 0 && /[A-Za-z0-9_']/.test(text[s - 1])) s--;
    while (e < text.length && /[A-Za-z0-9_']/.test(text[e])) e++;
    const word = text.slice(s, e);
    if (!word) {
      elHoverCard.classList.add('hidden');
      return;
    }

    // Current line number (1-based)
    const curLine = text.slice(0, pos).split('\n').length;
    const funcs = state.checkData.funcs || [];
    const doms = state.checkData.domains || {};

    // Find enclosing function
    let encFn = null;
    for (const f of funcs) {
      if (f.line <= curLine) encFn = f;
    }

    let head = '';
    let sub = '';
    let axes = [];

    if (encFn) {
      // Check locals
      if (encFn.locals && encFn.locals[word]) {
        head = `${word} : ${encFn.locals[word]}`;
        sub = `local in ${encFn.name}`;
        axes = extractAxesFromShape(encFn.locals[word]);
      } else {
        // Check params
        for (const p of encFn.params || []) {
          const [pname, pshape] = p.split(' : ');
          if (pname === word) {
            head = p;
            sub = `param of ${encFn.name}`;
            axes = extractAxesFromShape(pshape || '');
            break;
          }
        }
      }
    }
    // Function name hover
    if (!head) {
      const fnMatch = funcs.find((f) => f.name === word);
      if (fnMatch) {
        head = `${fnMatch.name}(${(fnMatch.params || []).join(', ')}) -> ${fnMatch.return}`;
        sub = 'function';
        axes = extractAxesFromShape(fnMatch.return || '');
      }
    }
    // Axis / domain hover
    if (!head) {
      const base = word.replace(/'+/g, '');
      if (doms[word] || doms[base]) {
        const d = doms[word] || doms[base];
        head = `${word} : ${d}`;
        sub = 'index domain';
      }
    }

    if (!head) {
      elHoverCard.classList.add('hidden');
      return;
    }

    let domHtml = '';
    const seen = new Set();
    for (const ax of axes) {
      const base = ax.replace(/'+/g, '');
      const d = doms[ax] || doms[base];
      if (d && !seen.has(ax)) {
        seen.add(ax);
        domHtml += `<span class="hc-dom">${escHtml(ax)} : ${escHtml(d)}</span>`;
      }
    }
    elHoverCard.innerHTML =
      `<div class="hc-head">${escHtml(head)}</div>` +
      `<div class="muted">${escHtml(sub)}</div>` +
      (domHtml ? `<div class="hc-doms">${domHtml}</div>` : '');
    elHoverCard.classList.remove('hidden');
  }

  function extractAxesFromShape(shapeStr) {
    const m = String(shapeStr).match(/\[([^\]]*)\]/);
    if (!m) return [];
    return m[1].trim().split(/\s+/).filter((a) => a && a !== '...');
  }

  // ---- API Calls ----
  let checkTimer = null;
  function scheduleCheck() {
    clearTimeout(checkTimer);
    checkTimer = setTimeout(doCheck, 240);
  }

  async function doCheck() {
    try {
      const resp = await fetch('/api/check', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: elEditor.value }),
      });
      const data = await resp.json();
      state.checkData = data;
      renderDiagnostics(data);
      updateFuncSelectors(data);
      renderShapesTab(data);
      refreshEditorView();
      updateHoverCard();
    } catch (err) {
      elDiagBar.innerHTML = `<span class="diag-item error">Server unreachable: ${escHtml(err.message)}</span>`;
    }
  }

  function renderDiagnostics(data) {
    const diags = data.diags || [];
    if (diags.length === 0) {
      const fnCount = (data.funcs || []).length;
      const axCount = Object.keys(data.domains || {}).length;
      elDiagBar.innerHTML = `<span class="diag-ok">✓ Type-checked cleanly · ${fnCount} fn · ${axCount} indices</span>`;
      return;
    }
    elDiagBar.innerHTML = diags
      .map(
        (d) =>
          `<div class="diag-item ${escHtml(d.Severity || 'error')}" data-line="${d.Line || 1}">` +
          `<span class="diag-loc">L${d.Line}:${d.Col}</span>` +
          `<span>${escHtml(d.Message)}</span></div>`
      )
      .join('');
    elDiagBar.querySelectorAll('.diag-item').forEach((el) => {
      el.addEventListener('click', () => {
        const line = parseInt(el.dataset.line, 10) || 1;
        jumpToLine(line);
      });
    });
  }

  function jumpToLine(lineNum) {
    const lines = elEditor.value.split('\n');
    let offset = 0;
    for (let i = 0; i < Math.min(lineNum - 1, lines.length); i++) offset += lines[i].length + 1;
    elEditor.focus();
    elEditor.setSelectionRange(offset, offset);
    elEditor.scrollTop = Math.max(0, (lineNum - 4) * 19.5);
    syncEditorScroll();
  }

  function updateFuncSelectors(data) {
    const funcs = data.funcs || [];
    const prevFn = elFn.value;
    elFn.innerHTML = '';
    for (const f of funcs) {
      const opt = document.createElement('option');
      opt.value = f.name;
      opt.textContent = `${f.name} -> ${f.return}`;
      elFn.appendChild(opt);
    }
    if (funcs.some((f) => f.name === prevFn)) {
      elFn.value = prevFn;
    } else if (funcs.length > 0) {
      elFn.value = funcs[funcs.length - 1].name;
    }
    updateGradOptions();
  }

  function updateGradOptions() {
    const prevGrad = elGrad.value;
    const funcs = (state.checkData && state.checkData.funcs) || [];
    const curFn = funcs.find((f) => f.name === elFn.value);
    elGrad.innerHTML = '<option value="">off</option>';
    if (curFn) {
      for (const p of curFn.params || []) {
        const pname = p.split(' : ')[0].trim();
        if (!pname) continue;
        const opt = document.createElement('option');
        opt.value = pname;
        opt.textContent = `∂ / ∂${pname}`;
        elGrad.appendChild(opt);
      }
    }
    if ([...elGrad.options].some((o) => o.value === prevGrad)) {
      elGrad.value = prevGrad;
    }
  }

  function renderShapesTab(data) {
    const funcs = data.funcs || [];
    const doms = data.domains || {};

    let html = '<div class="info-card"><h4>File-Scoped Indices</h4><div class="kv-grid">';
    const axKeys = Object.keys(doms).sort();
    if (axKeys.length === 0) {
      html += '<span class="muted">No index declarations in buffer.</span>';
    } else {
      for (const ax of axKeys) {
        const d = doms[ax];
        html += `<div class="kv-row"><span class="tok-ax${hashColorIdx(ax)}">${escHtml(ax)}</span><span class="tok-dom">${escHtml(d)}</span></div>`;
      }
    }
    html += '</div></div>';

    for (const f of funcs) {
      html += `<div class="info-card"><h4>${escHtml(f.name)}(${escHtml((f.params || []).join(', '))}) → ${escHtml(f.return)}</h4>`;
      const lkeys = Object.keys(f.locals || {}).sort();
      if (lkeys.length > 0) {
        html += '<div class="kv-grid">';
        for (const k of lkeys) {
          const ppath = `${f.name}/${k}`;
          html += `<div class="kv-row probe-row" data-probe="${escHtml(ppath)}" title="Click to probe & plot ${escHtml(ppath)}"><span>${escHtml(k)}</span><span class="tok-ty">${escHtml(f.locals[k])}</span></div>`;
        }
        html += '</div>';
      } else {
        html += '<span class="muted">Single-expression body.</span>';
      }
      html += '</div>';
    }
    elShapesContent.innerHTML = html;
    elShapesContent.querySelectorAll('.probe-row').forEach((row) => {
      row.addEventListener('click', () => {
        const ppath = row.dataset.probe;
        const cur = (elProbes.value || '').split(/[\s,]+/).filter(Boolean);
        if (!cur.includes(ppath)) {
          cur.push(ppath);
          elProbes.value = cur.join(', ');
        }
        document.querySelector('.tab[data-tab="vis"]')?.click();
        runCode();
      });
    });
  }

  // ---- Execute on OpenXLA PJRT ----
  async function runCode() {
    stopPlayback();
    elRunBtn.disabled = true;
    elStatus.classList.add('busy');
    elErrorView.classList.add('hidden');
    state.pinnedRow = null;
    elProfileBar.classList.add('hidden');

    const payload = {
      code: elEditor.value,
      fn: elFn.value,
      dims: parseKV(elDims.value),
      statics: parseKV(elStatics.value),
      dtype: elDType.value,
      gradWrt: elGrad.value,
      remat: elRemat.checked,
      seed: parseInt(elSeed.value, 10) || 42,
      inputPreset: state.inputPreset,
      probes: (elProbes.value || '').split(/[\s,]+/).filter(Boolean),
      precision: elPrecEditor.value,
      schedule: elSchedEditor ? elSchedEditor.value : '',
    };

    try {
      const resp = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      state.runData = data;

      if (!data.ok) {
        showRunError(data.error || 'Compilation failed');
        if (data.mlir) renderMLIR(data.mlir, data.mlirStats);
        if (data.adCode) renderAD(data.adCode, payload.gradWrt);
        return;
      }

      // Render timing badges
      const xlaBadge = data.cachedXla
        ? `<span class="t-badge cached" title="Reused compiled PJRT executable from cache">XLA cached</span>`
        : `<span class="t-badge" title="OpenXLA PJRT CPU compile time">XLA ${data.compileXlaMs.toFixed(1)}ms</span>`;
      elTimings.innerHTML =
        `<span class="t-badge" title="Go check + AD + StableHLO emit">Go ${data.compileGoMs.toFixed(1)}ms</span>` +
        xlaBadge +
        `<span class="t-badge fast" title="PJRT native CPU execution time">Exec ${data.execMs.toFixed(2)}ms</span>`;

      // Record scalar history
      for (const out of data.outputs || []) {
        if ((out.dims || []).length === 0 && (out.values || []).length === 1) {
          const hk = `${data.entryFn}:${out.path}`;
          if (!state.scalarHistory[hk]) state.scalarHistory[hk] = [];
          state.scalarHistory[hk].push(out.values[0]);
          if (state.scalarHistory[hk].length > 40) state.scalarHistory[hk].shift();
        }
      }

      // Populate pills and pick default tensor
      renderTensorPills(data);
      selectTensor('outputs', Math.min(state.selectedIdx, Math.max(0, (data.outputs || []).length - 1)), true);

      // Update inspector tabs
      renderMLIR(data.mlir || '', data.mlirStats);
      if (data.adCode) {
        renderAD(data.adCode, payload.gradWrt || 'expanded');
      } else {
        elAdSubtitle.textContent = 'Run with AD grad enabled or click Generate AD.';
        elAdCode.textContent = '';
      }
      if (data.diagramGraph) {
        state.diagData = { graph: data.diagramGraph, ascii: data.diagramAscii || '' };
        renderDiagram();
      }
      if (elSchedDefault) elSchedDefault.textContent = data.defaultSchedule || '';
      if (elSchedNotes) {
        elSchedNotes.textContent = (data.notes && data.notes.length) ? data.notes.join('\n') : 'None.';
      }
    } catch (err) {
      showRunError('Request failed: ' + err.message);
    } finally {
      elRunBtn.disabled = false;
      elStatus.classList.remove('busy');
    }
  }

  function showRunError(msg) {
    elCanvasWrap.classList.add('hidden');
    elScalarView.classList.add('hidden');
    elTableView.classList.add('hidden');
    elSliceBar.classList.add('hidden');
    elErrorView.classList.remove('hidden');
    elErrorView.textContent = msg;
    elStatsBar.innerHTML = `<span style="color:var(--red)">Execution error</span>`;
  }

  function renderTensorPills(data) {
    const mkPills = (list, kind, el) => {
      el.innerHTML = '';
      (list || []).forEach((t, idx) => {
        const btn = document.createElement('button');
        const isProbe = (t.path || '').startsWith('probe:');
        btn.className = `t-pill ${kind === 'inputs' ? 'input-pill' : ''} ${isProbe ? 'probe-pill' : ''}`;
        const shapeTxt = t.axes && t.axes.length ? `[${t.axes.join(' ')}]` : 'scalar';
        const dimTxt = t.dims && t.dims.length ? `(${t.dims.join('×')})` : '';
        btn.innerHTML = `<span>${escHtml(t.path || 'out')}</span><span class="t-shape">${escHtml(shapeTxt)}${escHtml(dimTxt)}</span>`;
        btn.addEventListener('click', () => selectTensor(kind, idx, false));
        el.appendChild(btn);
      });
    };
    mkPills(data.outputs, 'outputs', elOutPills);
    mkPills(data.inputs, 'inputs', elInPills);
    elInStripRow.classList.toggle('hidden', !(data.inputs && data.inputs.length));
  }

  function currentTensor() {
    if (!state.runData || !state.runData.ok) return null;
    const arr = state.selectedList === 'inputs' ? state.runData.inputs : state.runData.outputs;
    return (arr && arr[state.selectedIdx]) || null;
  }

  function pickDefaultAxes(t) {
    const axes = t.axes || [];
    const nd = (t.dims || []).length;
    if (nd < 2) return [0, 0];
    const preferredPairs = [
      ['y', 'x'],
      ['h', 'w'],
      ['pos', "pos'"],
      ['q', 'k'],
      ['n', 'm'],
    ];
    for (const [ayName, axName] of preferredPairs) {
      const iy = axes.indexOf(ayName);
      const ix = axes.indexOf(axName);
      if (iy >= 0 && ix >= 0 && iy !== ix) return [iy, ix];
    }
    return [nd - 2, nd - 1];
  }

  function selectTensor(listKind, idx, resetSlices) {
    stopPlayback();
    const prevT = currentTensor();
    const prevYName = prevT && prevT.axes && prevT.axes[state.axisY];
    const prevXName = prevT && prevT.axes && prevT.axes[state.axisX];
    const prevByName = {};
    if (prevT && prevT.axes) {
      for (let i = 0; i < prevT.axes.length; i++) {
        if (state.sliceIndices[i] !== undefined) prevByName[prevT.axes[i]] = state.sliceIndices[i];
      }
    }

    state.selectedList = listKind;
    state.selectedIdx = idx;
    state.pinnedRow = null;
    elProfileBar.classList.add('hidden');

    elOutPills.querySelectorAll('.t-pill').forEach((b, i) => b.classList.toggle('active', listKind === 'outputs' && i === idx));
    elInPills.querySelectorAll('.t-pill').forEach((b, i) => b.classList.toggle('active', listKind === 'inputs' && i === idx));

    const t = currentTensor();
    if (!t) return;
    const nd = (t.dims || []).length;
    const axes = t.axes || [];

    // Try matching previous Y/X axes by name when switching tensors (handles physical layout permutations like [h z w] vs [z h w])
    const matchedY = !resetSlices && prevYName ? axes.indexOf(prevYName) : -1;
    const matchedX = !resetSlices && prevXName ? axes.indexOf(prevXName) : -1;
    if (matchedY >= 0 && matchedX >= 0 && matchedY !== matchedX) {
      state.axisY = matchedY;
      state.axisX = matchedX;
    } else {
      const [dy, dx] = pickDefaultAxes(t);
      state.axisY = dy;
      state.axisX = dx;
    }

    const nextSlices = {};
    for (let i = 0; i < nd; i++) {
      const ax = axes[i] || '';
      const maxIdx = Math.max(0, t.dims[i] - 1);
      if (!resetSlices && prevByName[ax] !== undefined) {
        nextSlices[i] = Math.min(maxIdx, prevByName[ax]);
      } else {
        // Default spatial depth/height slices to the center so 3D volumes aren't blank at boundary 0
        nextSlices[i] = (ax === 'z' || ax === 'y' || ax === 'h') ? Math.floor(t.dims[i] / 2) : 0;
      }
    }
    state.sliceIndices = nextSlices;

    buildSliceControls(t);
    renderCurrentTensor();
  }

  // ---- N-D Slice Explorer Controls ----
  function buildSliceControls(t) {
    const nd = (t.dims || []).length;
    if (nd < 3) {
      elSliceBar.classList.add('hidden');
      elSliceBar.innerHTML = '';
      return;
    }
    elSliceBar.classList.remove('hidden');
    elSliceBar.innerHTML = '';

    const axisLabel = (i) => {
      const a = (t.axes && t.axes[i]) || `d${i}`;
      const dom = t.domains && t.domains[i] ? `:${t.domains[i]}` : '';
      return `${a}${dom} (${t.dims[i]})`;
    };

    // Y and X axis pickers
    const mkPicker = (label, cur, onChange) => {
      const wrap = document.createElement('span');
      wrap.className = 'slice-ctrl';
      wrap.innerHTML = `<span class="ctrl-label">${label}</span>`;
      const sel = document.createElement('select');
      sel.className = 'select';
      for (let i = 0; i < nd; i++) {
        const opt = document.createElement('option');
        opt.value = i;
        opt.textContent = axisLabel(i);
        if (i === cur) opt.selected = true;
        sel.appendChild(opt);
      }
      sel.addEventListener('change', () => onChange(parseInt(sel.value, 10)));
      wrap.appendChild(sel);
      return wrap;
    };

    elSliceBar.appendChild(
      mkPicker('Y', state.axisY, (v) => {
        if (v === state.axisX) state.axisX = state.axisY;
        state.axisY = v;
        buildSliceControls(t);
        renderCurrentTensor();
      })
    );
    elSliceBar.appendChild(
      mkPicker('X', state.axisX, (v) => {
        if (v === state.axisY) state.axisY = state.axisX;
        state.axisX = v;
        buildSliceControls(t);
        renderCurrentTensor();
      })
    );

    const sliderAxes = [];
    for (let i = 0; i < nd; i++) {
      if (i === state.axisY || i === state.axisX) continue;
      sliderAxes.push(i);
      const maxIdx = Math.max(0, t.dims[i] - 1);
      const curVal = Math.min(maxIdx, state.sliceIndices[i] || 0);
      state.sliceIndices[i] = curVal;

      const wrap = document.createElement('span');
      wrap.className = 'slice-ctrl';
      const ax = (t.axes && t.axes[i]) || `d${i}`;
      const dom = t.domains && t.domains[i] ? ` (${t.domains[i]})` : '';
      const lbl = document.createElement('span');
      lbl.className = `tok-ax${hashColorIdx(ax)}`;
      lbl.textContent = `${ax}${dom}`;

      const rng = document.createElement('input');
      rng.type = 'range';
      rng.min = 0;
      rng.max = maxIdx;
      rng.value = curVal;
      rng.dataset.axis = String(i);

      const valEl = document.createElement('span');
      valEl.className = 'slice-val';
      valEl.textContent = `${curVal}/${maxIdx}`;

      rng.addEventListener('input', () => {
        const v = parseInt(rng.value, 10);
        state.sliceIndices[i] = v;
        valEl.textContent = `${v}/${maxIdx}`;
        renderCurrentTensor();
      });

      wrap.appendChild(lbl);
      wrap.appendChild(rng);
      wrap.appendChild(valEl);
      elSliceBar.appendChild(wrap);
    }

    // Play/Pause button sweeping the first slider axis with size > 1 (prefer 'z')
    const animAxis =
      sliderAxes.find((i) => (t.axes && t.axes[i] === 'z') && t.dims[i] > 1) ??
      sliderAxes.find((i) => t.dims[i] > 1);

    if (animAxis !== undefined) {
      const btn = document.createElement('button');
      btn.className = 'play-btn';
      btn.textContent = state.playTimer ? '⏸ Pause' : `▶ Sweep ${(t.axes && t.axes[animAxis]) || 'slice'}`;
      btn.addEventListener('click', () => {
        if (state.playTimer) {
          stopPlayback();
          btn.textContent = `▶ Sweep ${(t.axes && t.axes[animAxis]) || 'slice'}`;
        } else {
          btn.textContent = '⏸ Pause';
          state.playTimer = setInterval(() => {
            const cur = state.sliceIndices[animAxis] || 0;
            const nxt = (cur + 1) % t.dims[animAxis];
            state.sliceIndices[animAxis] = nxt;
            const inp = elSliceBar.querySelector(`input[data-axis="${animAxis}"]`);
            if (inp) {
              inp.value = nxt;
              inp.nextElementSibling.textContent = `${nxt}/${t.dims[animAxis] - 1}`;
            }
            renderCurrentTensor();
          }, 260);
        }
      });
      elSliceBar.appendChild(btn);
    }
  }

  function stopPlayback() {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  // ---- Tensor Slicing & Value Scaling ----
  function computeStrides(dims) {
    const s = new Array(dims.length).fill(1);
    for (let i = dims.length - 2; i >= 0; i--) s[i] = s[i + 1] * dims[i + 1];
    return s;
  }

  function extract2DSlice(t) {
    const dims = t.dims;
    const strides = computeStrides(dims);
    const ay = state.axisY;
    const ax = state.axisX;
    const H = dims[ay];
    const W = dims[ax];
    const sy = strides[ay];
    const sx = strides[ax];

    let base = 0;
    for (let i = 0; i < dims.length; i++) {
      if (i !== ay && i !== ax) base += (state.sliceIndices[i] || 0) * strides[i];
    }

    const vals = t.values || [];
    const grid = new Float64Array(H * W);
    for (let r = 0; r < H; r++) {
      const rBase = base + r * sy;
      for (let c = 0; c < W; c++) {
        const idx = rBase + c * sx;
        grid[r * W + c] = idx < vals.length ? vals[idx] : 0;
      }
    }
    return { grid, H, W, ay, ax };
  }

  function computeRange(arr, mode) {
    let mn = Infinity, mx = -Infinity;
    const finite = [];
    let hasSentinel = false;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (Math.abs(v) >= 1e8) hasSentinel = true;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      if (mode === 'clip') finite.push(v);
    }
    if (!Number.isFinite(mn)) return [0, 1];
    if (mode === 'clip' && finite.length > 0) {
      if (hasSentinel) {
        const nonBg = finite.filter((v) => Math.abs(v) < 1e8);
        if (nonBg.length > 0) {
          mn = nonBg[0];
          mx = nonBg[0];
          for (let i = 1; i < nonBg.length; i++) {
            if (nonBg[i] < mn) mn = nonBg[i];
            if (nonBg[i] > mx) mx = nonBg[i];
          }
        }
      } else if (finite.length > 8) {
        finite.sort((a, b) => a - b);
        mn = finite[Math.floor(finite.length * 0.01)];
        mx = finite[Math.min(finite.length - 1, Math.floor(finite.length * 0.99))];
      }
    } else if (mode === 'sym') {
      const m = Math.max(Math.abs(mn), Math.abs(mx));
      mn = -m;
      mx = m;
    }
    if (mx - mn < 1e-12) {
      mn -= 0.5;
      mx += 0.5;
    }
    return [mn, mx];
  }

  // ---- Main Render Dispatch ----
  function renderCurrentTensor() {
    const t = currentTensor();
    if (!t) return;

    // Render stats bar
    const axesDesc = (t.axes || [])
      .map((a, i) => {
        const dom = t.domains && t.domains[i] ? `:${t.domains[i]}` : '';
        return `${a}${dom}=${t.dims[i]}`;
      })
      .join(' · ');
    elStatsBar.innerHTML =
      `<span class="stat-kv"><span class="stat-k">tensor</span><span class="stat-v" style="color:var(--cyan)">${escHtml(t.path || 'out')}</span></span>` +
      `<span class="stat-kv"><span class="stat-k">shape</span><span class="stat-v">[${escHtml(axesDesc || 'scalar')}] ${escHtml(t.dtype)}</span></span>` +
      `<span class="stat-kv"><span class="stat-k">min</span><span class="stat-v">${fmtNum(t.min)}</span></span>` +
      `<span class="stat-kv"><span class="stat-k">max</span><span class="stat-v">${fmtNum(t.max)}</span></span>` +
      `<span class="stat-kv"><span class="stat-k">mean</span><span class="stat-v">${fmtNum(t.mean)}</span></span>` +
      `<span class="stat-kv"><span class="stat-k">std</span><span class="stat-v">${fmtNum(t.std)}</span></span>`;

    const nd = (t.dims || []).length;
    let mode = state.plotMode;
    if (mode === 'auto') {
      if (nd === 0) mode = 'scalar';
      else if (nd === 1) mode = 'line';
      else mode = 'heatmap';
    }
    if (mode === 'heatmap' && nd < 2) mode = nd === 1 ? 'line' : 'scalar';

    elErrorView.classList.add('hidden');
    elScalarView.classList.toggle('hidden', mode !== 'scalar');
    elTableView.classList.toggle('hidden', mode !== 'table');
    elCanvasWrap.classList.toggle('hidden', mode === 'scalar' || mode === 'table');

    if (mode === 'scalar') {
      renderScalar(t);
    } else if (mode === 'table') {
      renderTable(t);
    } else if (mode === 'line') {
      render1DLine(t);
    } else if (mode === 'hist') {
      renderHistogram(t);
    } else {
      render2DHeatmap(t);
    }
  }

  // ---- 0D Scalar + Sparkline ----
  function renderScalar(t) {
    const val = (t.values && t.values[0]) ?? 0;
    const hk = `${state.runData.entryFn}:${t.path}`;
    const hist = state.scalarHistory[hk] || [val];
    let sparkSvg = '';
    if (hist.length > 1) {
      const W = 460, H = 74, pad = 8;
      const mn = Math.min(...hist), mx = Math.max(...hist);
      const span = Math.max(1e-12, mx - mn);
      const pts = hist.map((v, i) => {
        const x = pad + (i / (hist.length - 1)) * (W - 2 * pad);
        const y = H - pad - ((v - mn) / span) * (H - 2 * pad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      });
      sparkSvg = `
        <div class="sparkline-card">
          <div class="muted" style="font-size:11px;margin-bottom:6px">Run History (${hist.length} runs · min ${fmtNum(mn)}, max ${fmtNum(mx)})</div>
          <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
            <polyline fill="none" stroke="#7aa2f7" stroke-width="2" points="${pts.join(' ')}" />
            ${pts.map((p) => { const [cx, cy] = p.split(','); return `<circle cx="${cx}" cy="${cy}" r="3" fill="#7dcfff"/>`; }).join('')}
          </svg>
        </div>`;
    }
    elScalarView.innerHTML =
      `<div class="scalar-meta">${escHtml(state.runData.entryFn)} → ${escHtml(t.path || 'output')} (${escHtml(t.dtype)})</div>` +
      `<div class="scalar-value">${fmtNum(val)}</div>` +
      sparkSvg;
  }

  // ---- Canvas DPI Helper ----
  function prepareCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  // ---- 1D Interactive Line Chart ----
  function render1DLine(t) {
    const { ctx, w, h } = prepareCanvas(elCanvas);
    let data = t.values || [];
    let xLabel = (t.axes && t.axes[0]) || 'index';
    if ((t.dims || []).length >= 2) {
      // Plot flattened slice or row 0 of current 2D slice
      const sl = extract2DSlice(t);
      data = sl.grid;
      xLabel = `${t.axes[sl.ay] || 'y'}×${t.axes[sl.ax] || 'x'} (${data.length})`;
    } else if (t.domains && t.domains[0]) {
      xLabel = `${xLabel} : ${t.domains[0]}`;
    }

    const pad = { l: 64, r: 24, t: 24, b: 42 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const [mn, mx] = computeRange(data, state.scale);

    // Gridlines & Y ticks
    ctx.font = '11px ui-monospace, Menlo, monospace';
    ctx.strokeStyle = '#1f2738';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const f = i / 5;
      const y = pad.t + ph * (1 - f);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillStyle = '#8b97b3';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(fmtNum(mn + f * (mx - mn)), pad.l - 8, y);
    }

    // Zero baseline if visible
    if (mn < 0 && mx > 0) {
      const zy = pad.t + ph * (1 - (0 - mn) / (mx - mn));
      ctx.strokeStyle = '#3a4663';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, zy);
      ctx.lineTo(pad.l + pw, zy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Area + Line
    const n = data.length;
    if (n > 0) {
      const xOf = (i) => pad.l + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
      const yOf = (v) => pad.t + ph * (1 - (v - mn) / (mx - mn));

      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = xOf(i), y = yOf(data[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#7aa2f7';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Subtle gradient fill
      ctx.lineTo(xOf(n - 1), pad.t + ph);
      ctx.lineTo(xOf(0), pad.t + ph);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
      grad.addColorStop(0, 'rgba(122, 162, 247, 0.28)');
      grad.addColorStop(1, 'rgba(122, 162, 247, 0.01)');
      ctx.fillStyle = grad;
      ctx.fill();

      if (n <= 96) {
        ctx.fillStyle = '#7dcfff';
        for (let i = 0; i < n; i++) {
          ctx.beginPath();
          ctx.arc(xOf(i), yOf(data[i]), 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // X ticks & label
    ctx.fillStyle = '#8b97b3';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = Math.min(8, Math.max(2, n));
    for (let k = 0; k < xTicks; k++) {
      const idx = Math.round((k / (xTicks - 1)) * Math.max(0, n - 1));
      const x = pad.l + (n <= 1 ? pw / 2 : (idx / (n - 1)) * pw);
      ctx.fillText(String(idx), x, pad.t + ph + 8);
    }
    ctx.fillStyle = '#e0af68';
    ctx.fillText(xLabel, pad.l + pw / 2, pad.t + ph + 24);

    state.lastPlotGeom = { kind: 'line', pad, pw, ph, data, mn, mx, xLabel };
  }

  // ---- 2D / N-D Slice Heatmap ----
  function render2DHeatmap(t) {
    const { ctx, w, h } = prepareCanvas(elCanvas);
    const sl = extract2DSlice(t);
    const { grid, H, W, ay, ax } = sl;
    // Use full tensor range so colors stay consistent when scrubbing N-D slices
    const [mn, mx] = computeRange(t.values && t.values.length ? t.values : grid, state.scale);
    const lut = LUTS[state.cmap] || LUTS.viridis;

    const pad = { l: 58, r: 76, t: 24, b: 42 };
    const availW = Math.max(40, w - pad.l - pad.r);
    const availH = Math.max(40, h - pad.t - pad.b);

    // Keep reasonable aspect ratio so 24×24 volumes look square while wide matrices fill nicely
    const aspect = W / H;
    let drawW = availW, drawH = availH;
    if (aspect >= 0.4 && aspect <= 2.5) {
      if (availW / availH > aspect) {
        drawW = Math.floor(availH * aspect);
      } else {
        drawH = Math.floor(availW / aspect);
      }
    }
    const ox = pad.l + Math.floor((availW - drawW) / 2);
    const oy = pad.t + Math.floor((availH - drawH) / 2);

    // Render offscreen W×H ImageData and scale crisply onto main canvas
    const off = document.createElement('canvas');
    off.width = W;
    off.height = H;
    const octx = off.getContext('2d');
    const img = octx.createImageData(W, H);
    const span = mx - mn;

    for (let i = 0; i < H * W; i++) {
      const v = grid[i];
      if (!Number.isFinite(v) || (state.scale === 'clip' && Math.abs(v) >= 1e8)) {
        img.data[i * 4] = 16;
        img.data[i * 4 + 1] = 20;
        img.data[i * 4 + 2] = 30;
        img.data[i * 4 + 3] = 255;
        continue;
      }
      const norm = Math.max(0, Math.min(1, (v - mn) / span));
      const ci = Math.round(norm * 255) * 3;
      img.data[i * 4] = lut[ci];
      img.data[i * 4 + 1] = lut[ci + 1];
      img.data[i * 4 + 2] = lut[ci + 2];
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, ox, oy, drawW, drawH);

    // Border frame
    ctx.strokeStyle = '#3a4663';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox - 0.5, oy - 0.5, drawW + 1, drawH + 1);

    // Pinned cross-section highlight row
    if (state.pinnedRow != null && state.pinnedRow >= 0 && state.pinnedRow < H) {
      const py = oy + ((state.pinnedRow + 0.5) / H) * drawH;
      ctx.strokeStyle = 'rgba(125, 207, 255, 0.85)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ox, py);
      ctx.lineTo(ox + drawW, py);
      ctx.stroke();
      ctx.setLineDash([]);
      renderCrossSection(t, sl, state.pinnedRow);
    }

    // Axis Labels & Ticks
    const yName = (t.axes && t.axes[ay]) || 'y';
    const xName = (t.axes && t.axes[ax]) || 'x';
    const yDom = t.domains && t.domains[ay] ? ` : ${t.domains[ay]}` : '';
    const xDom = t.domains && t.domains[ax] ? ` : ${t.domains[ax]}` : '';

    ctx.font = '11px ui-monospace, Menlo, monospace';
    ctx.fillStyle = '#8b97b3';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('0', ox, oy + drawH + 6);
    ctx.fillText(String(W - 1), ox + drawW, oy + drawH + 6);
    ctx.fillStyle = '#73daca';
    ctx.fillText(`${xName}${xDom} (${W})`, ox + drawW / 2, oy + drawH + 20);

    ctx.fillStyle = '#8b97b3';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText('0', ox - 7, oy + 6);
    ctx.fillText(String(H - 1), ox - 7, oy + drawH - 6);

    ctx.save();
    ctx.translate(ox - 34, oy + drawH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = '#e0af68';
    ctx.textAlign = 'center';
    ctx.fillText(`${yName}${yDom} (${H})`, 0, 0);
    ctx.restore();

    // Vertical Colorbar
    const cbX = ox + drawW + 14;
    const cbW = 13;
    const cbOff = document.createElement('canvas');
    cbOff.width = 1;
    cbOff.height = 256;
    const cbCtx = cbOff.getContext('2d');
    const cbImg = cbCtx.createImageData(1, 256);
    for (let i = 0; i < 256; i++) {
      const ci = (255 - i) * 3;
      cbImg.data[i * 4] = lut[ci];
      cbImg.data[i * 4 + 1] = lut[ci + 1];
      cbImg.data[i * 4 + 2] = lut[ci + 2];
      cbImg.data[i * 4 + 3] = 255;
    }
    cbCtx.putImageData(cbImg, 0, 0);
    ctx.drawImage(cbOff, cbX, oy, cbW, drawH);
    ctx.strokeStyle = '#3a4663';
    ctx.strokeRect(cbX - 0.5, oy - 0.5, cbW + 1, drawH + 1);

    ctx.fillStyle = '#8b97b3';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(fmtNum(mx), cbX + cbW + 5, oy);
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtNum((mn + mx) / 2), cbX + cbW + 5, oy + drawH / 2);
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmtNum(mn), cbX + cbW + 5, oy + drawH);

    state.lastPlotGeom = { kind: 'heatmap', ox, oy, drawW, drawH, H, W, grid, ay, ax, t, sl };
  }

  // ---- 1D Cross-Section Drawer (when user clicks a heatmap row) ----
  function renderCrossSection(t, sl, row) {
    elProfileBar.classList.remove('hidden');
    const yName = (t.axes && t.axes[sl.ay]) || 'y';
    const xName = (t.axes && t.axes[sl.ax]) || 'x';
    elProfileTitle.textContent = `1D Cross-Section at ${yName}=${row} along ${xName} (0..${sl.W - 1})`;

    const { ctx, w, h } = prepareCanvas(elProfileCanvas);
    const pad = { l: 54, r: 16, t: 10, b: 22 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const slice = new Float64Array(sl.W);
    for (let c = 0; c < sl.W; c++) slice[c] = sl.grid[row * sl.W + c];
    const [mn, mx] = computeRange(slice, 'auto');

    ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.fillStyle = '#8b97b3';
    ctx.textAlign = 'right';
    ctx.fillText(fmtNum(mx), pad.l - 6, pad.t + 8);
    ctx.fillText(fmtNum(mn), pad.l - 6, pad.t + ph);

    ctx.beginPath();
    for (let c = 0; c < sl.W; c++) {
      const x = pad.l + (sl.W === 1 ? pw / 2 : (c / (sl.W - 1)) * pw);
      const y = pad.t + ph * (1 - (slice[c] - mn) / (mx - mn));
      if (c === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#73daca';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // ---- Histogram ----
  function renderHistogram(t) {
    const { ctx, w, h } = prepareCanvas(elCanvas);
    const vals = (t.values || []).filter((v) => Number.isFinite(v) && (state.scale !== 'clip' || Math.abs(v) < 1e8));
    const pad = { l: 56, r: 22, t: 22, b: 42 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const [mn, mx] = computeRange(vals, state.scale === 'sym' ? 'sym' : 'auto');
    const bins = 48;
    const counts = new Int32Array(bins);
    for (let i = 0; i < vals.length; i++) {
      const f = (vals[i] - mn) / (mx - mn);
      const b = Math.max(0, Math.min(bins - 1, Math.floor(f * bins)));
      counts[b]++;
    }
    const maxC = Math.max(1, ...counts);

    const bw = pw / bins;
    for (let i = 0; i < bins; i++) {
      const bh = (counts[i] / maxC) * ph;
      ctx.fillStyle = '#7aa2f7';
      ctx.fillRect(pad.l + i * bw + 1, pad.t + ph - bh, Math.max(1, bw - 2), bh);
    }

    // Mean vertical line
    if (t.mean >= mn && t.mean <= mx) {
      const mxPos = pad.l + ((t.mean - mn) / (mx - mn)) * pw;
      ctx.strokeStyle = '#e0af68';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(mxPos, pad.t);
      ctx.lineTo(mxPos, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.font = '11px ui-monospace, Menlo, monospace';
    ctx.fillStyle = '#8b97b3';
    ctx.textAlign = 'center';
    ctx.fillText(fmtNum(mn), pad.l, pad.t + ph + 16);
    ctx.fillText(fmtNum((mn + mx) / 2), pad.l + pw / 2, pad.t + ph + 16);
    ctx.fillText(fmtNum(mx), pad.l + pw, pad.t + ph + 16);
    ctx.textAlign = 'right';
    ctx.fillText(String(maxC), pad.l - 6, pad.t + 10);
    ctx.fillText('0', pad.l - 6, pad.t + ph);

    state.lastPlotGeom = { kind: 'hist', pad, pw, ph, counts, mn, mx, bins };
  }

  // ---- Numeric Table View ----
  function renderTable(t) {
    const nd = (t.dims || []).length;
    if (nd === 0) {
      elTableView.innerHTML = `<pre class="mono">${fmtNum((t.values || [])[0] ?? 0)}</pre>`;
      return;
    }
    if (nd === 1) {
      const n = Math.min(256, t.dims[0]);
      let html = `<table class="num-table"><thead><tr><th>${escHtml((t.axes && t.axes[0]) || 'i')}</th><th>value</th></tr></thead><tbody>`;
      for (let i = 0; i < n; i++) {
        html += `<tr><td>${i}</td><td>${fmtNum(t.values[i])}</td></tr>`;
      }
      html += '</tbody></table>';
      elTableView.innerHTML = html;
      return;
    }
    const sl = extract2DSlice(t);
    const H = Math.min(48, sl.H);
    const W = Math.min(32, sl.W);
    const yName = (t.axes && t.axes[sl.ay]) || 'y';
    const xName = (t.axes && t.axes[sl.ax]) || 'x';
    let html = `<table class="num-table"><thead><tr><th>${escHtml(yName)}\\${escHtml(xName)}</th>`;
    for (let c = 0; c < W; c++) html += `<th>${c}</th>`;
    html += '</tr></thead><tbody>';
    for (let r = 0; r < H; r++) {
      html += `<tr><th>${r}</th>`;
      for (let c = 0; c < W; c++) {
        html += `<td>${fmtNum(sl.grid[r * sl.W + c])}</td>`;
      }
      html += '</tr>';
    }
    html += '</tbody></table>';
    if (sl.H > H || sl.W > W) {
      html += `<p class="muted" style="margin-top:8px">Showing top-left ${H}×${W} of ${sl.H}×${sl.W}.</p>`;
    }
    elTableView.innerHTML = html;
  }

  // ---- Interactive Canvas Hover & Click ----
  elCanvas.addEventListener('mousemove', (ev) => {
    const g = state.lastPlotGeom;
    if (!g) return;
    const rect = elCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;

    let text = '';
    if (g.kind === 'heatmap') {
      if (x >= g.ox && x <= g.ox + g.drawW && y >= g.oy && y <= g.oy + g.drawH) {
        const c = Math.min(g.W - 1, Math.max(0, Math.floor(((x - g.ox) / g.drawW) * g.W)));
        const r = Math.min(g.H - 1, Math.max(0, Math.floor(((y - g.oy) / g.drawH) * g.H)));
        const v = g.grid[r * g.W + c];
        const coords = [];
        const nd = g.t.dims.length;
        for (let i = 0; i < nd; i++) {
          const ax = (g.t.axes && g.t.axes[i]) || `d${i}`;
          const iv = i === g.ay ? r : i === g.ax ? c : (state.sliceIndices[i] || 0);
          coords.push(`${ax}=${iv}`);
        }
        text = `(${coords.join(', ')}) = ${fmtNum(v)}  [click row for 1D slice]`;
      }
    } else if (g.kind === 'line') {
      if (x >= g.pad.l && x <= g.pad.l + g.pw && y >= g.pad.t && y <= g.pad.t + g.ph && g.data.length > 0) {
        const idx = Math.round(((x - g.pad.l) / g.pw) * (g.data.length - 1));
        const clamped = Math.max(0, Math.min(g.data.length - 1, idx));
        text = `[${clamped}] = ${fmtNum(g.data[clamped])}`;
      }
    } else if (g.kind === 'hist') {
      if (x >= g.pad.l && x <= g.pad.l + g.pw && y >= g.pad.t && y <= g.pad.t + g.ph) {
        const b = Math.min(g.bins - 1, Math.max(0, Math.floor(((x - g.pad.l) / g.pw) * g.bins)));
        const lo = g.mn + (b / g.bins) * (g.mx - g.mn);
        const hi = g.mn + ((b + 1) / g.bins) * (g.mx - g.mn);
        text = `[${fmtNum(lo)}, ${fmtNum(hi)}]: ${g.counts[b]} elems`;
      }
    }

    if (!text) {
      elTooltip.classList.add('hidden');
      return;
    }
    elTooltip.textContent = text;
    elTooltip.classList.remove('hidden');
    elTooltip.style.left = `${Math.min(rect.width - 260, x + 14)}px`;
    elTooltip.style.top = `${Math.max(8, y - 30)}px`;
  });

  elCanvas.addEventListener('mouseleave', () => elTooltip.classList.add('hidden'));

  elCanvas.addEventListener('click', (ev) => {
    const g = state.lastPlotGeom;
    if (!g || g.kind !== 'heatmap') return;
    const rect = elCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (x >= g.ox && x <= g.ox + g.drawW && y >= g.oy && y <= g.oy + g.drawH) {
      const r = Math.min(g.H - 1, Math.max(0, Math.floor(((y - g.oy) / g.drawH) * g.H)));
      state.pinnedRow = r;
      renderCurrentTensor();
    }
  });

  elProfileClose.addEventListener('click', () => {
    state.pinnedRow = null;
    elProfileBar.classList.add('hidden');
    renderCurrentTensor();
  });

  // ---- Penrose Diagram Renderer (SVG + ASCII + Mermaid + DOT) ----
  async function fetchDiagram() {
    try {
      const resp = await fetch('/api/diagram', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: elEditor.value, fn: elFn.value }),
      });
      const data = await resp.json();
      if (data.error) {
        elDiagContent.innerHTML = `<div class="error-view">${escHtml(data.error)}</div>`;
        return;
      }
      state.diagData = data;
      renderDiagram();
    } catch (err) {
      elDiagContent.innerHTML = `<div class="error-view">${escHtml(err.message)}</div>`;
    }
  }

  function renderDiagram() {
    if (!state.diagData) return;
    if (state.diagMode === 'ascii') {
      elDiagContent.innerHTML = `<pre class="code-viewer mono">${escHtml(state.diagData.ascii || '')}</pre>`;
      return;
    }
    if (state.diagMode === 'mermaid') {
      elDiagContent.innerHTML = `<pre class="code-viewer mono">${escHtml(state.diagData.mermaid || 'Click Refresh Diagram to load Mermaid output.')}</pre>`;
      return;
    }
    if (state.diagMode === 'dot') {
      elDiagContent.innerHTML = `<pre class="code-viewer mono">${escHtml(state.diagData.dot || 'Click Refresh Diagram to load DOT output.')}</pre>`;
      return;
    }
    // Render crisp layered SVG directly from diagram.Graph
    const g = state.diagData.graph;
    if (!g || !g.Nodes || g.Nodes.length === 0) {
      elDiagContent.innerHTML = '<p class="muted">No contraction graph nodes for this function.</p>';
      return;
    }

    // Topological layering via longest path from inputs
    const inDeg = {};
    const adj = {};
    const layer = {};
    for (const n of g.Nodes) {
      inDeg[n.ID] = 0;
      adj[n.ID] = [];
      layer[n.ID] = 0;
    }
    for (const e of g.Edges || []) {
      if (adj[e.From]) adj[e.From].push(e.To);
      if (inDeg[e.To] !== undefined) inDeg[e.To]++;
    }
    const q = g.Nodes.filter((n) => inDeg[n.ID] === 0).map((n) => n.ID);
    while (q.length > 0) {
      const u = q.shift();
      for (const v of adj[u] || []) {
        layer[v] = Math.max(layer[v], layer[u] + 1);
        inDeg[v]--;
        if (inDeg[v] === 0) q.push(v);
      }
    }

    const byLayer = {};
    let maxL = 0;
    for (const n of g.Nodes) {
      const l = layer[n.ID] || 0;
      maxL = Math.max(maxL, l);
      if (!byLayer[l]) byLayer[l] = [];
      byLayer[l].push(n);
    }

    const nodeW = 152, nodeH = 44, gapX = 30, gapY = 66, pad = 28;
    let maxRowW = 480;
    const pos = {};
    for (let l = 0; l <= maxL; l++) {
      const row = byLayer[l] || [];
      const rowW = row.length * nodeW + Math.max(0, row.length - 1) * gapX;
      maxRowW = Math.max(maxRowW, rowW + pad * 2);
    }
    for (let l = 0; l <= maxL; l++) {
      const row = byLayer[l] || [];
      const rowW = row.length * nodeW + Math.max(0, row.length - 1) * gapX;
      const startX = (maxRowW - rowW) / 2;
      row.forEach((n, idx) => {
        pos[n.ID] = {
          x: startX + idx * (nodeW + gapX) + nodeW / 2,
          y: pad + l * (nodeH + gapY) + nodeH / 2,
        };
      });
    }
    const svgH = pad * 2 + (maxL + 1) * nodeH + maxL * gapY;

    const kindColors = {
      param: '#73daca',
      input: '#73daca',
      contract: '#e0af68',
      reduce: '#bb9af7',
      call: '#7aa2f7',
      out: '#9ece6a',
      op: '#7dcfff',
    };

    let edgesSvg = '';
    for (const e of g.Edges || []) {
      const a = pos[e.From], b = pos[e.To];
      if (!a || !b) continue;
      const y1 = a.y + nodeH / 2, y2 = b.y - nodeH / 2;
      const my = (y1 + y2) / 2;
      const isC = e.Kind === 'contract' || (e.Contracted && e.Contracted.length > 0);
      const stroke = isC ? '#e0af68' : '#4a5878';
      const label = (e.Contracted && e.Contracted.length ? `*${e.Contracted.join(' ')}` : (e.Axes || []).join(' '));
      edgesSvg += `<path d="M${a.x},${y1} C${a.x},${my} ${b.x},${my} ${b.x},${y2}" fill="none" stroke="${stroke}" stroke-width="${isC ? 2.2 : 1.5}" />`;
      if (label) {
        const lx = (a.x + b.x) / 2;
        edgesSvg += `<rect x="${lx - 28}" y="${my - 9}" width="56" height="16" rx="4" fill="#0c0f17" stroke="${stroke}" stroke-width="0.8"/>`;
        edgesSvg += `<text x="${lx}" y="${my + 3}" text-anchor="middle" font-family="ui-monospace,Menlo,monospace" font-size="10" fill="${isC ? '#e0af68' : '#8b97b3'}">${escHtml(label.slice(0, 10))}</text>`;
      }
    }

    let nodesSvg = '';
    for (const n of g.Nodes) {
      const p = pos[n.ID];
      const col = kindColors[n.Kind] || '#7aa2f7';
      const axesStr = n.Axes && n.Axes.length ? `[${n.Axes.join(' ')}]` : 'scalar';
      nodesSvg += `<g transform="translate(${p.x - nodeW / 2}, ${p.y - nodeH / 2})">
        <rect width="${nodeW}" height="${nodeH}" rx="8" fill="#131722" stroke="${col}" stroke-width="1.6"/>
        <text x="${nodeW / 2}" y="18" text-anchor="middle" font-family="ui-monospace,Menlo,monospace" font-size="11.5" font-weight="700" fill="#e2e8f5">${escHtml(n.Label.slice(0, 19))}</text>
        <text x="${nodeW / 2}" y="34" text-anchor="middle" font-family="ui-monospace,Menlo,monospace" font-size="10" fill="${col}">${escHtml(axesStr.slice(0, 22))}</text>
      </g>`;
    }

    elDiagContent.innerHTML = `<div class="diagram-svg-wrap"><svg width="${maxRowW}" height="${svgH}" viewBox="0 0 ${maxRowW} ${svgH}">${edgesSvg}${nodesSvg}</svg></div>`;
  }

  // ---- AD & MLIR Renderers ----
  function renderAD(code, wrt) {
    elAdSubtitle.textContent = wrt ? `Generated Tensy AD (wrt ${wrt}${elRemat.checked ? ', --remat' : ', residual-saving'})` : 'Generated Tensy AD';
    const knownAxes = new Set(Object.keys((state.checkData && state.checkData.domains) || {}));
    elAdCode.innerHTML = highlightTensy(code, new Set(), knownAxes);
  }

  function renderMLIR(mlir, stats) {
    elMlirCode.textContent = mlir;
    if (!stats) {
      elMlirBadges.innerHTML = '';
      return;
    }
    const items = [
      ['lines', stats.lines],
      ['KB', (stats.bytes / 1024).toFixed(1)],
      ['dots', stats.dots],
      ['convs', stats.convs],
      ['scatters', stats.scatters],
      ['whiles', stats.whiles],
      ['ifs', stats.ifs],
      ['transposes', stats.transposes, stats.transposes === 0],
    ];
    elMlirBadges.innerHTML = items
      .map(([k, v, isZero]) => `<span class="m-badge ${isZero ? 'zero' : ''}">${k} <strong>${v}</strong></span>`)
      .join('');
  }

  // ---- Preset Loader ----
  async function loadPreset(id, autoRun = true) {
    const p = PRESETS.find((x) => x.id === id) || PRESETS[0];
    state.presetId = p.id;
    state.inputPreset = p.inputPreset || '';
    elPreset.value = p.id;

    let code = p.code || '';
    if (p.example) {
      const resp = await fetch(`/api/example?name=${encodeURIComponent(p.example)}`);
      const data = await resp.json();
      if (data.code) code = data.code;
    }

    elEditor.value = code;
    elDims.value = p.dims || '';
    elStatics.value = p.statics || '';
    elProbes.value = '';
    elPrecEditor.value = '';
    elDType.value = p.dtype || 'f32';
    state.cmap = p.cmap || 'viridis';
    state.scale = p.scale || 'auto';
    elCmap.value = state.cmap;
    elScale.value = state.scale;

    refreshEditorView();
    await doCheck();
    if (p.fn) elFn.value = p.fn;
    updateGradOptions();
    elGrad.value = p.gradWrt || '';
    if (autoRun) await runCode();
  }

  // ---- Event Wiring ----
  PRESETS.forEach((p) => {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.label;
    elPreset.appendChild(opt);
  });

  elPreset.addEventListener('change', () => loadPreset(elPreset.value, true));
  elRunBtn.addEventListener('click', runCode);
  elReroll.addEventListener('click', () => {
    elSeed.value = String(Math.floor(Math.random() * 90000) + 1);
    runCode();
  });
  elFn.addEventListener('change', () => updateGradOptions());

  elEditor.addEventListener('input', () => {
    refreshEditorView();
    scheduleCheck();
  });
  elEditor.addEventListener('scroll', syncEditorScroll);
  elEditor.addEventListener('click', updateHoverCard);
  elEditor.addEventListener('keyup', updateHoverCard);

  // Tab indentation + Cmd/Ctrl+Enter run shortcut
  elEditor.addEventListener('keydown', (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
      ev.preventDefault();
      runCode();
      return;
    }
    if (ev.key === 'Tab') {
      ev.preventDefault();
      const s = elEditor.selectionStart;
      const e = elEditor.selectionEnd;
      elEditor.value = elEditor.value.slice(0, s) + '    ' + elEditor.value.slice(e);
      elEditor.selectionStart = elEditor.selectionEnd = s + 4;
      refreshEditorView();
      scheduleCheck();
    }
  });

  document.addEventListener('keydown', (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
      ev.preventDefault();
      runCode();
    }
  });

  // Tabs
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach((t) => t.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
      tab.classList.add('active');
      $(`panel-${tab.dataset.tab}`).classList.add('active');
      if (tab.dataset.tab === 'vis') renderCurrentTensor();
      if (tab.dataset.tab === 'diagram' && !state.diagData) fetchDiagram();
    });
  });

  // Plot mode segmented buttons
  document.querySelectorAll('#plot-mode-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#plot-mode-group .seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.plotMode = btn.dataset.mode;
      renderCurrentTensor();
    });
  });

  elCmap.addEventListener('change', () => {
    state.cmap = elCmap.value;
    renderCurrentTensor();
  });
  elScale.addEventListener('change', () => {
    state.scale = elScale.value;
    renderCurrentTensor();
  });

  // Diagram view mode buttons
  document.querySelectorAll('#diag-mode-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#diag-mode-group .seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.diagMode = btn.dataset.dmode;
      if ((state.diagMode === 'mermaid' || state.diagMode === 'dot') && (!state.diagData || !state.diagData.mermaid)) {
        fetchDiagram();
      } else {
        renderDiagram();
      }
    });
  });
  $('diag-refresh-btn').addEventListener('click', fetchDiagram);

  // Generate AD on demand
  $('ad-gen-btn').addEventListener('click', async () => {
    const wrt = elGrad.value || (elGrad.options[1] && elGrad.options[1].value) || '';
    const resp = await fetch('/api/ad', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code: elEditor.value, fn: elFn.value, wrt, expand: !wrt, remat: elRemat.checked }),
    });
    const data = await resp.json();
    if (data.error) {
      elAdCode.textContent = 'AD error: ' + data.error;
    } else {
      renderAD(data.code, wrt || 'expanded');
    }
  });

  $('ad-copy-btn').addEventListener('click', () => navigator.clipboard?.writeText(elAdCode.textContent || ''));
  $('mlir-copy-btn').addEventListener('click', () => navigator.clipboard?.writeText(elMlirCode.textContent || ''));
  $('sched-use-default-btn')?.addEventListener('click', () => {
    if (elSchedEditor && elSchedDefault) elSchedEditor.value = elSchedDefault.textContent || '';
  });
  $('sched-clear-btn')?.addEventListener('click', () => {
    elPrecEditor.value = '';
    if (elSchedEditor) elSchedEditor.value = '';
    runCode();
  });
  $('sched-apply-btn')?.addEventListener('click', runCode);

  window.addEventListener('resize', () => {
    if (state.runData && state.runData.ok) renderCurrentTensor();
  });

  // Boot with 2D Wave Interference preset
  loadPreset('wave2d', true);
})();
