/* ==========================================================================
   MemoryGym Interactive Laboratory v2 — Client Application (100% Offline)
   - Tab 1: 6 Live Mathematical Instruments (pure JS + SVG)
   - Tab 2: Phase 02 Theory Verification Scoreboard (6/6 checks)
   - Tab 3: Phase 03 Track 1 & Track 2 Interactive SVG Charts & Tables
   - Tab 4: Phase 04 Pareto Frontier (Log/Linear Y) & Structural+Episodic
   - Tab 5: Phase 05 Frontiers, Ablations, Shannon Cliff, Amortized FLOPs & IB
   ========================================================================== */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  // Operator metadata & colorblind-friendly scientific palette
  const OPERATOR_STYLE = {
    softmax_attention: { label: "Softmax Attention (KV)", color: "#0f766e", dash: "" },
    softmax_bounded: { label: "Softmax Bounded (FIFO)", color: "#0891b2", dash: "5,3" },
    tied_kv_attention: { label: "Tied KV Attention (K=V)", color: "#dc2626", dash: "2,2" },
    linear_attention: { label: "Linear Attention (Additive)", color: "#d97706", dash: "" },
    linear_bias: { label: "Linear Attention + Bias", color: "#b45309", dash: "4,2" },
    delta_rule: { label: "Delta Rule (NLMS)", color: "#2563eb", dash: "" },
    delta_bias: { label: "Delta Rule (NLMS) + Bias", color: "#1d4ed8", dash: "4,2" },
    gated_delta_rule: { label: "Gated Delta Rule", color: "#7c3aed", dash: "" },
    structural_episodic: { label: "Structural+Episodic (RLS)", color: "#059669", dash: "" },
    structural_episodic_delta: { label: "Structural+Episodic (Delta)", color: "#65a30d", dash: "6,2" },
    // Phase 04 ablations
    rls_only: { label: "RLS Only (0 Slots)", color: "#0369a1", dash: "3,2" },
    rls_slots_no_huber: { label: "RLS + Slots (No Huber)", color: "#ca8a04", dash: "5,2" },
    rls_huber_no_drift: { label: "RLS + Huber (No Drift)", color: "#4d7c0f", dash: "2,2" },
    rls_no_gate: { label: "RLS + Slots (No Gate)", color: "#0d9488", dash: "6,3" },
    // Phase 05 frontier operators
    online_ridge_regression: { label: "Online Ridge (RLS)", color: "#0284c7", dash: "" },
    online_ridge_forgetting: { label: "Online Ridge (Forgetting)", color: "#0ea5e9", dash: "5,3" },
    decoupled_erase_write: { label: "Decoupled Erase-Write (EDA)", color: "#e11d48", dash: "" },
    multi_timescale_ssm: { label: "Multi-Timescale SSM", color: "#9333ea", dash: "" },
    ttt_nonlinear_episodic: { label: "TTT-MLP + Episodic", color: "#10b981", dash: "" },
    sparse_memory_moe: { label: "Sparse Memory-MoE", color: "#f97316", dash: "" },
  };

  const FALLBACK_COLORS = [
    "#0f766e", "#2563eb", "#d97706", "#dc2626", "#7c3aed", "#059669", "#0891b2", "#db2777", "#ea580c", "#4f46e5",
  ];

  function getOpStyle(name, idx = 0) {
    if (OPERATOR_STYLE[name]) return OPERATOR_STYLE[name];
    return {
      label: formatLabel(name),
      color: FALLBACK_COLORS[idx % FALLBACK_COLORS.length],
      dash: "",
    };
  }

  function formatLabel(str) {
    return String(str || "")
      .replace(/_/g, " ")
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    if (Math.abs(n) !== 0 && Math.abs(n) < 1e-3) return n.toExponential(2);
    if (Math.abs(n) >= 10000) return n.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (Math.abs(n) >= 100) return n.toFixed(1);
    return n.toFixed(digits);
  }

  function fmtBytes(b) {
    if (b === null || b === undefined || Number.isNaN(Number(b))) return "—";
    const n = Number(b);
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${Math.round(n)} B`;
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${(Number(v) * 100).toFixed(1)}%`;
  }

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = String(text);
    return node;
  }

  function clearEl(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  // Global application state
  const state = {
    results: null,
    activeTab: "tab-labs",
    hiddenSeries: {}, // chartId -> Set(operatorName)
    chartOptions: {
      m1CapMetric: "recall_acc",
      m1CorrMetric: "recall_acc",
      m5Metric: "acc",
      m3Metric: "recoverable_bits",
      m2Metric: "cosine_sim",
      m7Slice: "early_acc",
      t2Task: "m1_e2e",
      paretoMode: "pareto_m4",
      paretoYScale: "log",
      worldMetric: "unseen_ood_mse",
      // Phase 05 options
      shannonCliffMetric: "info_retention_ratio",
      p5NlMetric: "unseen_ood_mse",
      p5M8Metric: "new_rule_ood_mse",
      p5AmortMetric: "read_flops_per_query",
      p5IbWorld: "all",
      p5M6Metric: "acc",
      p5M5tMetric: "edited_acc",
    },
    lab1: { context: "A", query: "DAX", beta: 6.0 },
    lab2: { mode: "tied", theta: 35 },
    lab3: { n: 256, bits: 16, budgetBytes: 512 },
    lab4: { rule: "delta", vx: -1.0, vy: 0.0, eta: 1.0, rho: 0.0 },
    lab5: { mode: "coupled", theta: 30, beta: 1.0, offset: 35 },
    lab6: { a: 0.90, overlay: "on" },
  };

  // =========================================================================
  // TOOLTIP ENGINE
  // =========================================================================
  const tooltipEl = document.getElementById("chart-tooltip");

  function showTooltip(evt, title, color, rows) {
    if (!tooltipEl) return;
    tooltipEl.innerHTML = "";
    const titleDiv = document.createElement("div");
    titleDiv.className = "tooltip-title";
    if (color) {
      const dot = document.createElement("span");
      dot.className = "op-dot";
      dot.style.background = color;
      titleDiv.appendChild(dot);
    }
    titleDiv.appendChild(document.createTextNode(title));
    tooltipEl.appendChild(titleDiv);

    for (const [k, v] of rows) {
      const r = document.createElement("div");
      r.className = "tooltip-row";
      const s1 = document.createElement("span");
      s1.textContent = k;
      const s2 = document.createElement("span");
      s2.textContent = v;
      r.appendChild(s1);
      r.appendChild(s2);
      tooltipEl.appendChild(r);
    }

    tooltipEl.classList.remove("hidden");
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    if (!tooltipEl || tooltipEl.classList.contains("hidden")) return;
    const pad = 14;
    const rect = tooltipEl.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tooltipEl.style.left = `${Math.max(8, x)}px`;
    tooltipEl.style.top = `${Math.max(8, y)}px`;
  }

  function hideTooltip() {
    if (tooltipEl) tooltipEl.classList.add("hidden");
  }

  // =========================================================================
  // SEGMENTED CONTROL HELPER
  // =========================================================================
  function wireSegmented(containerId, onChange) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn || !container.contains(btn)) return;
      container.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      onChange(btn.dataset.val);
    });
  }

  function setSegmentedActive(containerId, val) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.val === val);
    });
  }

  // =========================================================================
  // TAB 1: INTERACTIVE MATH LABS (LABS 1.1 – 1.6)
  // =========================================================================

  // --- Lab 1.1: Programmable Associative Memory ---
  const FRUITS = {
    Apple: { x: 1.0, y: 0.25, color: "#dc2626" },
    Banana: { x: -0.65, y: 0.9, color: "#d97706" },
    Mango: { x: -0.4, y: -0.9, color: "#059669" },
  };
  const CONTEXT_TABLES = {
    A: { DAX: "Apple", BLIK: "Banana", ZORP: "Mango" },
    B: { DAX: "Mango", BLIK: "Apple", ZORP: "Banana" },
  };
  const SYMBOLS = ["DAX", "BLIK", "ZORP"];

  function renderLab1() {
    const { context, query, beta } = state.lab1;
    const table = CONTEXT_TABLES[context];
    document.getElementById("lab1-beta-val").textContent = beta.toFixed(1);
    document.getElementById("lab1-mapping-text").textContent =
      `Context ${context}: DAX → ${table.DAX} · BLIK → ${table.BLIK} · ZORP → ${table.ZORP}`;

    const logits = SYMBOLS.map((sym) => beta * (sym === query ? 1.0 : 0.0));
    const maxLogit = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const weights = exps.map((e) => e / sumExp);

    let yx = 0, yy = 0, entropy = 0;
    SYMBOLS.forEach((sym, i) => {
      const fruit = FRUITS[table[sym]];
      yx += weights[i] * fruit.x;
      yy += weights[i] * fruit.y;
      if (weights[i] > 1e-12) entropy -= weights[i] * Math.log2(weights[i]);
    });

    const targetFruit = FRUITS[table[query]];
    const err = Math.hypot(yx - targetFruit.x, yy - targetFruit.y);

    const wContainer = document.getElementById("lab1-weights");
    wContainer.innerHTML = "";
    SYMBOLS.forEach((sym, i) => {
      const fName = table[sym];
      const fColor = FRUITS[fName].color;
      const pct = weights[i] * 100;
      const row = document.createElement("div");
      row.className = "weight-row";
      row.innerHTML = `
        <span class="mono">${sym}&rarr;${fName}</span>
        <div class="weight-track"><div class="weight-fill" style="width:${pct.toFixed(1)}%;background:${fColor};"></div></div>
        <span class="mono" style="text-align:right;font-weight:${sym === query ? "700" : "400"}">${pct.toFixed(1)}%</span>
      `;
      wContainer.appendChild(row);
    });

    document.getElementById("lab1-y-vec").textContent = `(${yx.toFixed(2)}, ${yy.toFixed(2)})`;
    document.getElementById("lab1-err").textContent = err.toFixed(4);
    document.getElementById("lab1-ent").textContent = `${entropy.toFixed(2)} bits`;

    const svg = document.getElementById("lab1-svg");
    clearEl(svg);
    const W = 360, H = 320, pad = 38;
    const toX = (x) => pad + ((x + 1.3) / 2.6) * (W - 2 * pad);
    const toY = (y) => H - pad - ((y + 1.3) / 2.6) * (H - 2 * pad);

    for (const v of [-1, -0.5, 0, 0.5, 1]) {
      svg.appendChild(el("line", { x1: toX(v), y1: pad, x2: toX(v), y2: H - pad, stroke: "var(--grid-line)", "stroke-width": 1 }));
      svg.appendChild(el("line", { x1: pad, y1: toY(v), x2: W - pad, y2: toY(v), stroke: "var(--grid-line)", "stroke-width": 1 }));
    }
    svg.appendChild(el("line", { x1: pad, y1: toY(0), x2: W - pad, y2: toY(0), stroke: "var(--axis-line)", "stroke-width": 1.2, "stroke-dasharray": "3,3" }));
    svg.appendChild(el("line", { x1: toX(0), y1: pad, x2: toX(0), y2: H - pad, stroke: "var(--axis-line)", "stroke-width": 1.2, "stroke-dasharray": "3,3" }));
    svg.appendChild(el("text", { x: W - pad + 4, y: toY(0) + 4, fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, "v₁"));
    svg.appendChild(el("text", { x: toX(0) + 5, y: pad - 6, fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, "v₂"));

    const pts = Object.values(FRUITS).map((f) => `${toX(f.x).toFixed(1)},${toY(f.y).toFixed(1)}`).join(" ");
    svg.appendChild(el("polygon", { points: pts, fill: "var(--accent)", "fill-opacity": 0.06, stroke: "var(--border-strong)", "stroke-dasharray": "4,3", "stroke-width": 1.1 }));

    const rx = toX(yx), ry = toY(yy);
    SYMBOLS.forEach((sym, i) => {
      const f = FRUITS[table[sym]];
      svg.appendChild(el("line", {
        x1: toX(f.x), y1: toY(f.y), x2: rx, y2: ry,
        stroke: f.color, "stroke-width": Math.max(1, weights[i] * 5.5), "stroke-opacity": Math.max(0.18, weights[i]),
      }));
    });

    SYMBOLS.forEach((sym) => {
      const fName = table[sym];
      const f = FRUITS[fName];
      const cx = toX(f.x), cy = toY(f.y);
      const isTarget = sym === query;
      if (isTarget) {
        svg.appendChild(el("circle", { cx, cy, r: 14, fill: "none", stroke: f.color, "stroke-width": 2, "stroke-dasharray": "3,2", opacity: 0.85 }));
      }
      svg.appendChild(el("circle", { cx, cy, r: 7, fill: f.color, stroke: "var(--surface)", "stroke-width": 2 }));
      const labelY = f.y < 0 ? cy + 20 : cy - 13;
      svg.appendChild(el("text", {
        x: cx, y: labelY, "text-anchor": "middle", fill: "var(--ink)", "font-size": 11, "font-weight": isTarget ? 700 : 500,
      }, `${fName} (${sym})`));
    });

    svg.appendChild(el("line", { x1: toX(0), y1: toY(0), x2: rx, y2: ry, stroke: "var(--ink)", "stroke-width": 2, opacity: 0.7 }));
    svg.appendChild(el("circle", { cx: rx, cy: ry, r: 6.5, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 2 }));
    svg.appendChild(el("text", {
      x: rx + 10, y: ry - 8, fill: "var(--ink)", "font-size": 11, "font-weight": 700, class: "mono",
    }, `y(${yx.toFixed(2)},${yy.toFixed(2)})`));
  }

  // --- Lab 1.2: Tied vs Decoupled Memory Geometry ---
  function renderLab2() {
    const { mode, theta } = state.lab2;
    document.getElementById("lab2-theta-val").textContent = `${theta}°`;
    const rad = (theta * Math.PI) / 180;
    const qx = Math.cos(rad), qy = Math.sin(rad);
    const tx = -qy, ty = qx;

    let M;
    const badge = document.getElementById("lab2-badge");
    if (mode === "tied") {
      M = [[1, 0], [0, 1]];
      badge.textContent = "Symmetric PSD (M = Mᵀ ⪰ 0)";
      badge.className = "badge badge-warn";
    } else {
      M = [[0, -1], [1, 0]];
      badge.textContent = "Decoupled Skew-Symmetric (90°)";
      badge.className = "badge badge-pass";
    }

    const ox = M[0][0] * qx + M[0][1] * qy;
    const oy = M[1][0] * qx + M[1][1] * qy;
    const rayleigh = qx * ox + qy * oy;
    const cosAng = Math.max(-1, Math.min(1, rayleigh / (Math.hypot(qx, qy) * Math.hypot(ox, oy) + 1e-12)));
    const degAng = (Math.acos(cosAng) * 180) / Math.PI;
    const targetErr = Math.hypot(ox - tx, oy - ty);

    document.getElementById("lab2-matrix").innerHTML = `
      <div>${M[0][0].toFixed(1)}</div><div>${M[0][1].toFixed(1)}</div>
      <div>${M[1][0].toFixed(1)}</div><div>${M[1][1].toFixed(1)}</div>
    `;
    document.getElementById("lab2-sym").textContent = mode === "tied" ? "Symmetric (PSD)" : "Skew-Symmetric";
    document.getElementById("lab2-eigs").textContent = mode === "tied" ? "λ = 1.0, 1.0 (real ≥ 0)" : "λ = +i, −i (complex)";
    document.getElementById("lab2-rayleigh").textContent = `${rayleigh.toFixed(3)} ${mode === "tied" ? "(≥ 0 forced)" : "(= 0 exact)"}`;
    document.getElementById("lab2-angle").textContent = `${degAng.toFixed(1)}°`;
    document.getElementById("lab2-err").textContent = targetErr.toFixed(4);

    const svg = document.getElementById("lab2-svg");
    clearEl(svg);
    const W = 360, H = 320, cx = W / 2, cy = H / 2, R = 108;
    const px = (x) => cx + x * R;
    const py = (y) => cy - y * R;

    const defs = el("defs");
    function addMarker(id, color) {
      const m = el("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
      m.appendChild(el("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: color }));
      defs.appendChild(m);
    }
    addMarker("arr-q", "#2563eb");
    addMarker("arr-out", mode === "tied" ? "#dc2626" : "#059669");
    addMarker("arr-tgt", "#64748b");
    svg.appendChild(defs);

    if (mode === "tied") {
      const perpX = -qy, perpY = qx;
      const a1 = [px(perpX * 1.02), py(perpY * 1.02)];
      const a2 = [px(-perpX * 1.02), py(-perpY * 1.02)];
      const pathD = `M ${cx} ${cy} L ${a1[0].toFixed(1)} ${a1[1].toFixed(1)} A ${(R * 1.02).toFixed(1)} ${(R * 1.02).toFixed(1)} 0 0 1 ${a2[0].toFixed(1)} ${a2[1].toFixed(1)} Z`;
      svg.appendChild(el("path", { d: pathD, fill: "#dc2626", "fill-opacity": 0.08 }));
      svg.appendChild(el("text", {
        x: px(qx * 0.56), y: py(qy * 0.56), "text-anchor": "middle", fill: "#dc2626", "font-size": 10, class: "mono", opacity: 0.85,
      }, "qᵀMq ≥ 0"));
    }

    svg.appendChild(el("line", { x1: cx - R - 22, y1: cy, x2: cx + R + 22, y2: cy, stroke: "var(--axis-line)", "stroke-width": 1, "stroke-dasharray": "3,3" }));
    svg.appendChild(el("line", { x1: cx, y1: cy - R - 22, x2: cx, y2: cy + R + 22, stroke: "var(--axis-line)", "stroke-width": 1, "stroke-dasharray": "3,3" }));
    svg.appendChild(el("circle", { cx, cy, r: R, fill: "none", stroke: "var(--border-strong)", "stroke-width": 1.5 }));

    svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(tx), y2: py(ty), stroke: "#64748b", "stroke-width": 2, "stroke-dasharray": "5,4", "marker-end": "url(#arr-tgt)" }));
    svg.appendChild(el("text", { x: px(tx * 1.18), y: py(ty * 1.18) + 4, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, "Rq (90°)"));

    svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(qx), y2: py(qy), stroke: "#2563eb", "stroke-width": 2.8, "marker-end": "url(#arr-q)" }));
    svg.appendChild(el("text", { x: px(qx * 1.17), y: py(qy * 1.17) + 4, "text-anchor": "middle", fill: "#2563eb", "font-size": 11.5, "font-weight": 700, class: "mono" }, "q"));

    const outScale = mode === "tied" ? 0.86 : 1.0;
    const outColor = mode === "tied" ? "#dc2626" : "#059669";
    svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(ox * outScale), y2: py(oy * outScale), stroke: outColor, "stroke-width": 3, "marker-end": "url(#arr-out)" }));
    const lblScale = mode === "tied" ? 0.72 : 1.2;
    svg.appendChild(el("text", {
      x: px(ox * lblScale) + (mode === "tied" ? -qy * 14 : 0),
      y: py(oy * lblScale) + (mode === "tied" ? -qx * 14 : 0) + 4,
      "text-anchor": "middle", fill: outColor, "font-size": 11.5, "font-weight": 700, class: "mono",
    }, "Mq"));
    svg.appendChild(el("circle", { cx, cy, r: 3.5, fill: "var(--ink)" }));
  }

  // --- Lab 1.3: Memory Capacity & Shannon Bound Lab (clean non-overlapping labels) ---
  function renderLab3() {
    const { n, bits, budgetBytes } = state.lab3;
    document.getElementById("lab3-n-val").textContent = String(n);
    document.getElementById("lab3-budget-val").textContent = `${budgetBytes} B`;

    const reqBits = n * bits;
    const availBits = budgetBytes * 8;
    const compRatio = reqBits / availBits;
    const ratePerVal = availBits / n;
    const dCoords = bits / 8;
    const ratePerCoord = availBits / (n * dCoords);
    const dMin = Math.min(1.0, Math.pow(2, -2 * ratePerCoord));
    const feasible = availBits >= reqBits;

    document.getElementById("lab3-req-bits").textContent = `${reqBits.toLocaleString()} bits`;
    document.getElementById("lab3-avail-bits").textContent = `${availBits.toLocaleString()} bits`;
    document.getElementById("lab3-ratio").textContent = `${compRatio.toFixed(2)}×`;
    document.getElementById("lab3-rate").textContent = `${ratePerVal.toFixed(2)} b/val`;
    document.getElementById("lab3-dmin").textContent = feasible ? "0.0000 (lossless)" : dMin.toFixed(4);
    document.getElementById("lab3-feas").textContent = feasible ? "FEASIBLE" : "IMPOSSIBLE";

    const badge = document.getElementById("lab3-badge");
    if (feasible) {
      badge.textContent = "Shannon Feasible (B ≥ Nb)";
      badge.className = "badge badge-pass";
    } else {
      badge.textContent = `Shannon Impossible (${compRatio.toFixed(1)}× over capacity)`;
      badge.className = "badge badge-fail";
    }

    const svg = document.getElementById("lab3-svg");
    clearEl(svg);
    const W = 360, H = 320;
    const m = { t: 24, r: 20, b: 42, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const maxR = 4.5;

    const xOfD = (d) => m.l + d * pw;
    const yOfR = (r) => m.t + ph - (Math.min(maxR, Math.max(0, r)) / maxR) * ph;

    for (let r = 0; r <= 4; r += 1) {
      const y = yOfR(r);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x: m.l - 7, y: y + 3.5, "text-anchor": "end", fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, r.toFixed(0)));
    }
    for (const d of [0, 0.25, 0.5, 0.75, 1.0]) {
      const x = xOfD(d);
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x, y: H - m.b + 15, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, d.toFixed(2)));
    }

    const curvePts = [];
    const steps = 80;
    for (let i = 1; i <= steps; i++) {
      const d = i / steps;
      const r = 0.5 * Math.log2(1 / d);
      if (r <= maxR + 0.05) curvePts.push([xOfD(d), yOfR(r)]);
    }
    const dAtTop = Math.pow(2, -2 * maxR);
    curvePts.unshift([xOfD(dAtTop), yOfR(maxR)]);

    const areaD =
      `M ${m.l} ${yOfR(maxR)} L ${curvePts[0][0].toFixed(1)} ${curvePts[0][1].toFixed(1)} ` +
      curvePts.map((p) => `L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ") +
      ` L ${xOfD(1.0)} ${yOfR(0)} L ${m.l} ${yOfR(0)} Z`;
    svg.appendChild(el("path", { d: areaD, fill: "#dc2626", "fill-opacity": 0.11 }));
    svg.appendChild(el("text", {
      x: m.l + 10, y: H - m.b - 14, fill: "#dc2626", "font-size": 10, "font-weight": 700, class: "mono", opacity: 0.9,
    }, "SHANNON IMPOSSIBLE"));

    // R(D) curve
    const lineD = curvePts.map((p, i) => `${i === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d: lineD, fill: "none", stroke: "#0f766e", "stroke-width": 2.5 }));

    // Horizontal line at current available rate per coord
    const clampedR = Math.min(maxR, ratePerCoord);
    const yBudget = yOfR(clampedR);
    svg.appendChild(el("line", {
      x1: m.l, y1: yBudget, x2: W - m.r, y2: yBudget,
      stroke: feasible ? "#059669" : "#d97706", "stroke-width": 1.8, "stroke-dasharray": "5,3",
    }));

    // Clean collision-free placement for ACHIEVABLE REGION vs Budget R label
    const achY = yBudget < m.t + 44 ? yOfR(2.1) : m.t + 16;
    svg.appendChild(el("text", {
      x: W - m.r - 6, y: achY, "text-anchor": "end", fill: "#059669", "font-size": 10, "font-weight": 700, class: "mono", opacity: 0.9,
    }, "ACHIEVABLE REGION"));

    const budgetLblY = yBudget < m.t + 20 ? yBudget + 13 : yBudget - 6;
    svg.appendChild(el("text", {
      x: W - m.r - 6, y: budgetLblY, "text-anchor": "end",
      fill: feasible ? "#059669" : "#d97706", "font-size": 10, "font-weight": 700, class: "mono",
    }, `Budget R = ${ratePerCoord.toFixed(2)} b/coord`));

    const opX = xOfD(dMin);
    const opY = yOfR(clampedR);
    svg.appendChild(el("line", { x1: opX, y1: opY, x2: opX, y2: H - m.b, stroke: "var(--ink)", "stroke-dasharray": "2,2", opacity: 0.6 }));
    svg.appendChild(el("circle", { cx: opX, cy: opY, r: 6, fill: feasible ? "#059669" : "#dc2626", stroke: "var(--surface)", "stroke-width": 2 }));
    svg.appendChild(el("text", {
      x: Math.min(W - m.r - 40, Math.max(m.l + 40, opX)), y: H - m.b - 28, "text-anchor": "middle",
      fill: "var(--ink)", "font-size": 10, "font-weight": 700, class: "mono",
    }, `D*=${dMin.toFixed(2)}`));

    svg.appendChild(el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.4 }));
    svg.appendChild(el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.4 }));
    svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11 }, "Normalized Distortion D / σ²"));
    svg.appendChild(el("text", {
      x: 13, y: m.t + ph / 2, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11,
      transform: `rotate(-90 13 ${m.t + ph / 2})`,
    }, "Rate R(D) [bits / coord]"));
  }

  // --- Lab 1.4: Memory Rewriting Lab (Additive vs Delta Rule) ---
  function renderLab4() {
    const { rule, vx, vy, eta, rho } = state.lab4;
    document.getElementById("lab4-vx-val").textContent = vx.toFixed(2);
    document.getElementById("lab4-vy-val").textContent = vy.toFixed(2);
    document.getElementById("lab4-eta-val").textContent = eta.toFixed(2);
    document.getElementById("lab4-rho-val").textContent = rho.toFixed(2);

    const k1 = [1.0, 0.0];
    const k2 = [rho, Math.sqrt(Math.max(0, 1 - rho * rho))];
    const v1Old = [1.0, 0.0], v2 = [0.0, 1.0], v1New = [vx, vy];

    function outer(v, k, scale = 1.0) {
      return [[scale * v[0] * k[0], scale * v[0] * k[1]], [scale * v[1] * k[0], scale * v[1] * k[1]]];
    }
    function matAdd(A, B) {
      return [[A[0][0] + B[0][0], A[0][1] + B[0][1]], [A[1][0] + B[1][0], A[1][1] + B[1][1]]];
    }
    function matVec(M, k) {
      return [M[0][0] * k[0] + M[0][1] * k[1], M[1][0] * k[0] + M[1][1] * k[1]];
    }

    let M = [[0, 0], [0, 0]];
    if (rule === "additive") {
      M = matAdd(M, outer(v1Old, k1, 1.0));
      M = matAdd(M, outer(v2, k2, 1.0));
      M = matAdd(M, outer(v1New, k1, eta));
    } else {
      const p1 = matVec(M, k1);
      M = matAdd(M, outer([v1Old[0] - p1[0], v1Old[1] - p1[1]], k1, 1.0));
      const p2 = matVec(M, k2);
      M = matAdd(M, outer([v2[0] - p2[0], v2[1] - p2[1]], k2, 1.0));
      const pr = matVec(M, k1);
      M = matAdd(M, outer([v1New[0] - pr[0], v1New[1] - pr[1]], k1, eta));
    }

    const ret1 = matVec(M, k1), ret2 = matVec(M, k2);
    const err1 = Math.hypot(ret1[0] - v1New[0], ret1[1] - v1New[1]);
    const err2 = Math.hypot(ret2[0] - v2[0], ret2[1] - v2[1]);

    document.getElementById("lab4-ret1").textContent = `(${ret1[0].toFixed(2)}, ${ret1[1].toFixed(2)})`;
    document.getElementById("lab4-err1").textContent = err1.toFixed(4);
    document.getElementById("lab4-ret2").textContent = `(${ret2[0].toFixed(2)}, ${ret2[1].toFixed(2)})`;
    document.getElementById("lab4-err2").textContent = err2.toFixed(4);

    const badge = document.getElementById("lab4-badge");
    if (rule === "additive") {
      badge.textContent = "Additive: Ghost Superposition";
      badge.className = "badge badge-warn";
    } else if (rho > 0.05) {
      badge.textContent = "Delta: Non-Orthogonal Interference";
      badge.className = "badge badge-info";
    } else {
      badge.textContent = "Delta: Exact Erasure & Rewrite";
      badge.className = "badge badge-pass";
    }

    const svg = document.getElementById("lab4-svg");
    clearEl(svg);
    const W = 360, H = 320, pad = 34, lim = 2.2;
    const toX = (x) => pad + ((x + lim) / (2 * lim)) * (W - 2 * pad);
    const toY = (y) => H - pad - ((y + lim) / (2 * lim)) * (H - 2 * pad);
    const cx = toX(0), cy = toY(0);

    for (const v of [-2, -1, 0, 1, 2]) {
      svg.appendChild(el("line", { x1: toX(v), y1: pad, x2: toX(v), y2: H - pad, stroke: "var(--grid-line)" }));
      svg.appendChild(el("line", { x1: pad, y1: toY(v), x2: W - pad, y2: toY(v), stroke: "var(--grid-line)" }));
    }
    svg.appendChild(el("line", { x1: pad, y1: cy, x2: W - pad, y2: cy, stroke: "var(--axis-line)", "stroke-dasharray": "3,3" }));
    svg.appendChild(el("line", { x1: cx, y1: pad, x2: cx, y2: H - pad, stroke: "var(--axis-line)", "stroke-dasharray": "3,3" }));

    svg.appendChild(el("circle", { cx: toX(v1Old[0]), cy: toY(v1Old[1]), r: 5, fill: "none", stroke: "#94a3b8", "stroke-width": 2, "stroke-dasharray": "2,2" }));
    svg.appendChild(el("text", { x: toX(v1Old[0]) + 7, y: toY(v1Old[1]) + 14, fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, "v₁ old"));

    svg.appendChild(el("line", { x1: toX(v2[0]), y1: toY(v2[1]), x2: toX(ret2[0]), y2: toY(ret2[1]), stroke: "#7c3aed", "stroke-width": 1.8, "stroke-dasharray": "3,2" }));
    svg.appendChild(el("circle", { cx: toX(v2[0]), cy: toY(v2[1]), r: 6, fill: "none", stroke: "#7c3aed", "stroke-width": 2 }));
    svg.appendChild(el("text", { x: toX(v2[0]) - 6, y: toY(v2[1]) - 10, "text-anchor": "end", fill: "#7c3aed", "font-size": 10, "font-weight": 700, class: "mono" }, "v₂ target"));
    svg.appendChild(el("circle", { cx: toX(ret2[0]), cy: toY(ret2[1]), r: 5, fill: "#7c3aed", stroke: "var(--surface)", "stroke-width": 1.5 }));
    if (err2 > 0.03) {
      svg.appendChild(el("text", { x: toX(ret2[0]) + 8, y: toY(ret2[1]) + 4, fill: "#7c3aed", "font-size": 10, class: "mono" }, "Mk₂"));
    }

    svg.appendChild(el("line", { x1: toX(v1New[0]), y1: toY(v1New[1]), x2: toX(ret1[0]), y2: toY(ret1[1]), stroke: "#dc2626", "stroke-width": 2, "stroke-dasharray": "3,2" }));
    svg.appendChild(el("line", { x1: cx, y1: cy, x2: toX(ret1[0]), y2: toY(ret1[1]), stroke: "#059669", "stroke-width": 2.4 }));
    svg.appendChild(el("circle", { cx: toX(v1New[0]), cy: toY(v1New[1]), r: 7.5, fill: "none", stroke: "#0f766e", "stroke-width": 2.2 }));
    svg.appendChild(el("text", { x: toX(v1New[0]), y: toY(v1New[1]) - 12, "text-anchor": "middle", fill: "#0f766e", "font-size": 10.5, "font-weight": 700, class: "mono" }, "v₁ new"));
    svg.appendChild(el("circle", { cx: toX(ret1[0]), cy: toY(ret1[1]), r: 5.5, fill: err1 > 0.05 ? "#dc2626" : "#059669", stroke: "var(--surface)", "stroke-width": 1.8 }));
    svg.appendChild(el("text", { x: toX(ret1[0]), y: toY(ret1[1]) + 17, "text-anchor": "middle", fill: err1 > 0.05 ? "#dc2626" : "#059669", "font-size": 10.5, "font-weight": 700, class: "mono" }, "Mk₁"));
  }

  // --- Lab 1.5: Directional Memory Erase Geometry (NEW v2) ---
  function renderLab5() {
    const { mode, theta, beta, offset } = state.lab5;
    document.getElementById("lab5-theta-val").textContent = `${theta}°`;
    document.getElementById("lab5-beta-val").textContent = beta.toFixed(2);
    document.getElementById("lab5-offset-val").textContent = mode === "coupled" ? "0° (coupled)" : `${offset >= 0 ? "+" : ""}${offset}°`;
    const offsetSlider = document.getElementById("lab5-offset");
    if (offsetSlider) offsetSlider.disabled = mode === "coupled";

    const radW = (theta * Math.PI) / 180;
    const radE = ((theta + (mode === "decoupled" ? offset : 0)) * Math.PI) / 180;
    const kw = [Math.cos(radW), Math.sin(radW)];
    const ke = [Math.cos(radE), Math.sin(radE)];
    // Memory state vector m
    const m = [0.95, 0.72];
    const dotE = m[0] * ke[0] + m[1] * ke[1];
    // m' = m - beta * (m^T k_e) k_e
    const mp = [m[0] - beta * dotE * ke[0], m[1] - beta * dotE * ke[1]];
    const resKe = mp[0] * ke[0] + mp[1] * ke[1];
    const resKw = mp[0] * kw[0] + mp[1] * kw[1];
    const normRatio = Math.hypot(mp[0], mp[1]) / Math.hypot(m[0], m[1]);

    document.getElementById("lab5-res-ke").textContent = resKe.toFixed(4);
    document.getElementById("lab5-res-kw").textContent = resKw.toFixed(4);
    document.getElementById("lab5-mprime").textContent = `(${mp[0].toFixed(2)}, ${mp[1].toFixed(2)})`;
    document.getElementById("lab5-norm-ratio").textContent = normRatio.toFixed(3);

    const badge = document.getElementById("lab5-badge");
    if (Math.abs(beta - 1.0) < 0.03) {
      badge.textContent = "Orthogonal Projection onto kₑ⊥";
      badge.className = "badge badge-pass";
    } else if (beta > 1.0) {
      badge.textContent = "Over-Erase / Reflection (β > 1)";
      badge.className = "badge badge-warn";
    } else {
      badge.textContent = "Partial Directional Decay (β < 1)";
      badge.className = "badge badge-info";
    }

    const svg = document.getElementById("lab5-svg");
    clearEl(svg);
    const W = 360, H = 320, cx = W / 2, cy = H / 2, scale = 96;
    const px = (x) => cx + x * scale;
    const py = (y) => cy - y * scale;

    const defs = el("defs");
    function addArr(id, color) {
      const mk = el("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
      mk.appendChild(el("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: color }));
      defs.appendChild(mk);
    }
    addArr("arr5-m", "#2563eb");
    addArr("arr5-mp", "#059669");
    addArr("arr5-ke", "#e11d48");
    addArr("arr5-kw", "#d97706");
    svg.appendChild(defs);

    // Subtle axes & unit circle
    svg.appendChild(el("line", { x1: 24, y1: cy, x2: W - 24, y2: cy, stroke: "var(--grid-line)" }));
    svg.appendChild(el("line", { x1: cx, y1: 20, x2: cx, y2: H - 20, stroke: "var(--grid-line)" }));
    svg.appendChild(el("circle", { cx, cy, r: scale, fill: "none", stroke: "var(--border)", "stroke-dasharray": "3,3" }));

    // Orthogonal complement hyperplane k_e^\perp
    const perp = [-ke[1], ke[0]];
    svg.appendChild(el("line", {
      x1: px(-perp[0] * 1.45), y1: py(-perp[1] * 1.45),
      x2: px(perp[0] * 1.45), y2: py(perp[1] * 1.45),
      stroke: "#059669", "stroke-width": 1.6, "stroke-dasharray": "6,4", opacity: 0.75,
    }));
    svg.appendChild(el("text", {
      x: px(perp[0] * 1.32), y: py(perp[1] * 1.32) - 5, "text-anchor": "middle",
      fill: "#059669", "font-size": 10.5, "font-weight": 700, class: "mono",
    }, "kₑ⊥"));

    // Write key k_w (if decoupled)
    if (mode === "decoupled") {
      svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(kw[0]), y2: py(kw[1]), stroke: "#d97706", "stroke-width": 2, "stroke-dasharray": "4,3", "marker-end": "url(#arr5-kw)" }));
      svg.appendChild(el("text", { x: px(kw[0] * 1.15), y: py(kw[1] * 1.15) + 4, "text-anchor": "middle", fill: "#d97706", "font-size": 10.5, "font-weight": 700, class: "mono" }, "k_w"));
    }

    // Erase key k_e
    svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(ke[0]), y2: py(ke[1]), stroke: "#e11d48", "stroke-width": 2.4, "marker-end": "url(#arr5-ke)" }));
    svg.appendChild(el("text", { x: px(ke[0] * 1.16), y: py(ke[1] * 1.16) + 4, "text-anchor": "middle", fill: "#e11d48", "font-size": 11, "font-weight": 700, class: "mono" }, mode === "coupled" ? "kₑ=k_w" : "kₑ"));

    // Erase displacement segment from m to m'
    svg.appendChild(el("line", {
      x1: px(m[0]), y1: py(m[1]), x2: px(mp[0]), y2: py(mp[1]),
      stroke: "#e11d48", "stroke-width": 2, "stroke-dasharray": "3,2", opacity: 0.85,
    }));

    // Original memory m
    svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(m[0]), y2: py(m[1]), stroke: "#2563eb", "stroke-width": 2.6, "marker-end": "url(#arr5-m)" }));
    svg.appendChild(el("text", { x: px(m[0]) + 10, y: py(m[1]) - 6, fill: "#2563eb", "font-size": 11.5, "font-weight": 700, class: "mono" }, "m"));

    // Erased memory m'
    svg.appendChild(el("line", { x1: cx, y1: cy, x2: px(mp[0]), y2: py(mp[1]), stroke: "#059669", "stroke-width": 3, "marker-end": "url(#arr5-mp)" }));
    svg.appendChild(el("text", { x: px(mp[0]) - 10, y: py(mp[1]) - 8, "text-anchor": "end", fill: "#059669", "font-size": 11.5, "font-weight": 700, class: "mono" }, "m'"));

    svg.appendChild(el("circle", { cx, cy, r: 3.5, fill: "var(--ink)" }));
  }

  // --- Lab 1.6: Dynamical SSM Half-Life (NEW v2) ---
  function renderLab6() {
    const { a, overlay } = state.lab6;
    document.getElementById("lab6-a-val").textContent = a.toFixed(2);

    const halfLife = -Math.LN2 / Math.log(a);
    const t10 = -Math.LN10 / Math.log(a);
    const a32 = Math.pow(a, 32);
    const effWin = 1 / (1 - a);

    document.getElementById("lab6-halflife").textContent = `${halfLife.toFixed(2)} steps`;
    document.getElementById("lab6-t10").textContent = `${t10.toFixed(1)} steps`;
    document.getElementById("lab6-a32").textContent = `${(a32 * 100).toFixed(1)}%`;
    document.getElementById("lab6-window").textContent = `${effWin.toFixed(1)} steps`;

    const badge = document.getElementById("lab6-badge");
    badge.textContent = `τ₁/₂ = ${halfLife.toFixed(1)} steps`;
    badge.className = halfLife > 15 ? "badge badge-pass" : (halfLife < 3 ? "badge badge-warn" : "badge badge-info");

    const svg = document.getElementById("lab6-svg");
    clearEl(svg);
    const W = 360, H = 320;
    const m = { t: 22, r: 22, b: 42, l: 46 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const maxTau = 64;

    const xOfT = (t) => m.l + (t / maxTau) * pw;
    const yOfV = (v) => m.t + ph - v * ph;

    // Grid
    for (const yv of [0, 0.25, 0.5, 0.75, 1.0]) {
      const y = yOfV(yv);
      svg.appendChild(el("line", {
        x1: m.l, y1: y, x2: W - m.r, y2: y,
        stroke: yv === 0.5 ? "#d97706" : "var(--grid-line)",
        "stroke-dasharray": yv === 0.5 ? "5,3" : null,
        "stroke-width": yv === 0.5 ? 1.4 : 1,
      }));
      svg.appendChild(el("text", { x: m.l - 7, y: y + 3.5, "text-anchor": "end", fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, yv.toFixed(2)));
    }
    for (const t of [0, 16, 32, 48, 64]) {
      const x = xOfT(t);
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x, y: H - m.b + 15, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 10, class: "mono" }, String(t)));
    }

    // Multi-timescale SSM bank overlay
    if (overlay === "on") {
      const scales = [
        { a: 0.65, color: "#dc2626", lbl: "0.65" },
        { a: 0.85, color: "#d97706", lbl: "0.85" },
        { a: 0.95, color: "#2563eb", lbl: "0.95" },
        { a: 0.995, color: "#059669", lbl: "0.995" },
      ];
      scales.forEach((sc) => {
        const pts = [];
        for (let t = 0; t <= maxTau; t += 1) pts.push(`${t === 0 ? "M" : "L"} ${xOfT(t).toFixed(1)} ${yOfV(Math.pow(sc.a, t)).toFixed(1)}`);
        svg.appendChild(el("path", { d: pts.join(" "), fill: "none", stroke: sc.color, "stroke-width": 1.5, opacity: 0.45 }));
        const endY = yOfV(Math.pow(sc.a, maxTau));
        if (sc.a >= 0.94) {
          svg.appendChild(el("text", { x: W - m.r - 3, y: Math.max(m.t + 11, endY - 4), "text-anchor": "end", fill: sc.color, "font-size": 9.5, class: "mono", opacity: 0.85 }, `a=${sc.lbl}`));
        }
      });
    }

    // Active mode curve
    const activePts = [];
    for (let t = 0; t <= maxTau; t += 1) {
      activePts.push(`${t === 0 ? "M" : "L"} ${xOfT(t).toFixed(1)} ${yOfV(Math.pow(a, t)).toFixed(1)}`);
    }
    svg.appendChild(el("path", { d: activePts.join(" "), fill: "none", stroke: "#7c3aed", "stroke-width": 2.8 }));

    // Half-life marker (clamped to chart if > maxTau)
    if (halfLife <= maxTau) {
      const hx = xOfT(halfLife), hy = yOfV(0.5);
      svg.appendChild(el("line", { x1: hx, y1: hy, x2: hx, y2: H - m.b, stroke: "#7c3aed", "stroke-dasharray": "3,2", "stroke-width": 1.4 }));
      svg.appendChild(el("circle", { cx: hx, cy: hy, r: 5.5, fill: "#7c3aed", stroke: "var(--surface)", "stroke-width": 2 }));
      svg.appendChild(el("text", {
        x: Math.min(W - m.r - 36, Math.max(m.l + 36, hx)), y: hy - 10, "text-anchor": "middle",
        fill: "#7c3aed", "font-size": 10.5, "font-weight": 700, class: "mono",
      }, `τ₁/₂=${halfLife.toFixed(1)}`));
    } else {
      svg.appendChild(el("text", {
        x: W - m.r - 6, y: yOfV(0.5) - 6, "text-anchor": "end",
        fill: "#7c3aed", "font-size": 10, "font-weight": 700, class: "mono",
      }, `τ₁/₂=${halfLife.toFixed(1)} > 64 →`));
    }

    svg.appendChild(el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.4 }));
    svg.appendChild(el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.4 }));
    svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11 }, "Retention Lag τ (steps)"));
    svg.appendChild(el("text", {
      x: 13, y: m.t + ph / 2, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11,
      transform: `rotate(-90 13 ${m.t + ph / 2})`,
    }, "Impulse Response a^τ"));
  }

  function initMathLabs() {
    wireSegmented("lab1-context", (v) => { state.lab1.context = v; renderLab1(); });
    wireSegmented("lab1-query", (v) => { state.lab1.query = v; renderLab1(); });
    document.getElementById("lab1-beta").addEventListener("input", (e) => { state.lab1.beta = parseFloat(e.target.value); renderLab1(); });

    wireSegmented("lab2-mode", (v) => { state.lab2.mode = v; renderLab2(); });
    document.getElementById("lab2-theta").addEventListener("input", (e) => { state.lab2.theta = parseInt(e.target.value, 10); renderLab2(); });

    document.getElementById("lab3-n").addEventListener("input", (e) => { state.lab3.n = parseInt(e.target.value, 10); renderLab3(); });
    wireSegmented("lab3-bits", (v) => { state.lab3.bits = parseInt(v, 10); renderLab3(); });
    document.getElementById("lab3-budget").addEventListener("input", (e) => { state.lab3.budgetBytes = parseInt(e.target.value, 10); renderLab3(); });

    wireSegmented("lab4-rule", (v) => { state.lab4.rule = v; renderLab4(); });
    document.getElementById("lab4-vx").addEventListener("input", (e) => { state.lab4.vx = parseFloat(e.target.value); renderLab4(); });
    document.getElementById("lab4-vy").addEventListener("input", (e) => { state.lab4.vy = parseFloat(e.target.value); renderLab4(); });
    document.getElementById("lab4-eta").addEventListener("input", (e) => { state.lab4.eta = parseFloat(e.target.value); renderLab4(); });
    document.getElementById("lab4-rho").addEventListener("input", (e) => { state.lab4.rho = parseFloat(e.target.value); renderLab4(); });

    wireSegmented("lab5-mode", (v) => { state.lab5.mode = v; renderLab5(); });
    document.getElementById("lab5-theta").addEventListener("input", (e) => { state.lab5.theta = parseInt(e.target.value, 10); renderLab5(); });
    document.getElementById("lab5-beta").addEventListener("input", (e) => { state.lab5.beta = parseFloat(e.target.value); renderLab5(); });
    document.getElementById("lab5-offset").addEventListener("input", (e) => { state.lab5.offset = parseInt(e.target.value, 10); renderLab5(); });

    document.getElementById("lab6-a").addEventListener("input", (e) => { state.lab6.a = parseFloat(e.target.value); renderLab6(); });
    wireSegmented("lab6-overlay", (v) => { state.lab6.overlay = v; renderLab6(); });

    renderLab1();
    renderLab2();
    renderLab3();
    renderLab4();
    renderLab5();
    renderLab6();
  }

  // =========================================================================
  // REUSABLE INTERACTIVE SVG CHART ENGINE
  // =========================================================================

  function getHiddenSet(chartId) {
    if (!state.hiddenSeries[chartId]) state.hiddenSeries[chartId] = new Set();
    return state.hiddenSeries[chartId];
  }

  function renderLegend(legendEl, chartId, operators, onToggle) {
    if (!legendEl) return;
    const hidden = getHiddenSet(chartId);
    legendEl.innerHTML = "";
    operators.forEach((op, idx) => {
      const style = getOpStyle(op, idx);
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = `legend-pill${hidden.has(op) ? " muted" : ""}`;
      pill.innerHTML = `<span class="legend-swatch" style="background:${style.color};"></span><span>${style.label}</span>`;
      pill.addEventListener("click", () => {
        if (hidden.has(op)) hidden.delete(op);
        else hidden.add(op);
        onToggle();
      });
      legendEl.appendChild(pill);
    });
  }

  function niceTicks(minVal, maxVal, count = 5) {
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
    if (Math.abs(maxVal - minVal) < 1e-12) return [minVal - 0.5, minVal, minVal + 0.5];
    const range = maxVal - minVal;
    const rawStep = range / Math.max(1, count - 1);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step = mag;
    if (norm <= 1.2) step = 1 * mag;
    else if (norm <= 2.5) step = 2 * mag;
    else if (norm <= 5.5) step = 5 * mag;
    else step = 10 * mag;

    const start = Math.floor(minVal / step) * step;
    const end = Math.ceil(maxVal / step) * step;
    const ticks = [];
    for (let v = start; v <= end + step * 0.25; v += step) {
      ticks.push(Number(v.toPrecision(8)));
      if (ticks.length > 12) break;
    }
    return ticks;
  }

  function niceLogTicks(minVal, maxVal) {
    const loPow = Math.floor(Math.log10(Math.max(1e-5, minVal)));
    const hiPow = Math.ceil(Math.log10(Math.max(1e-4, maxVal)));
    const ticks = [];
    const span = hiPow - loPow;
    const mults = span <= 2 ? [1, 2, 5] : (span <= 4 ? [1, 3] : [1]);
    for (let p = loPow; p <= hiPow; p++) {
      for (const mul of mults) {
        const v = mul * Math.pow(10, p);
        if (v >= minVal * 0.7 && v <= maxVal * 1.45) ticks.push(Number(v.toPrecision(4)));
      }
    }
    if (ticks.length < 2) {
      return [Math.pow(10, loPow), Math.pow(10, hiPow)];
    }
    return ticks;
  }

  function renderLineChart(svgId, legendId, {
    rows,
    metricKey,
    xLabel,
    yLabel,
    referenceSeries = null,
    verticalRefX = null, // {x, label}
    yMinForce = null,
    yMaxForce = null,
    formatY = (v) => fmtNum(v, 2),
  }) {
    const svg = document.getElementById(svgId);
    const legendEl = legendId ? document.getElementById(legendId) : null;
    if (!svg) return;
    clearEl(svg);

    if (!rows || !rows.length) {
      svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 13 }, "No data available"));
      return;
    }

    const operators = [...new Set(rows.map((r) => r.operator))];
    const hidden = getHiddenSet(legendId || svgId);
    if (legendEl) {
      renderLegend(legendEl, legendId || svgId, operators, () => {
        renderLineChart(svgId, legendId, { rows, metricKey, xLabel, yLabel, referenceSeries, verticalRefX, yMinForce, yMaxForce, formatY });
      });
    }

    const vb = svg.viewBox.baseVal;
    const W = vb.width || 600, H = vb.height || 300;
    const m = { t: 18, r: 22, b: 44, l: 58 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;

    const xVals = [...new Set(rows.map((r) => Number(r.x_value)))].sort((a, b) => a - b);
    const useIndexX = xVals.length > 2 && xVals[xVals.length - 1] / Math.max(1e-6, xVals[0]) >= 16 && xVals[0] > 0;

    const mapX = (xv) => {
      if (xVals.length === 1) return m.l + pw / 2;
      if (useIndexX) {
        const idx = xVals.indexOf(Number(xv));
        if (idx >= 0) return m.l + (idx / (xVals.length - 1)) * pw;
        // Log interpolate if not exact xVal
        const l0 = Math.log2(xVals[0]), l1 = Math.log2(xVals[xVals.length - 1]);
        return m.l + ((Math.log2(Number(xv)) - l0) / Math.max(1e-6, l1 - l0)) * pw;
      }
      const x0 = xVals[0], x1 = xVals[xVals.length - 1];
      return m.l + ((Number(xv) - x0) / Math.max(1e-9, x1 - x0)) * pw;
    };

    const getVal = (r) => {
      if (r.metrics_mean && r.metrics_mean[metricKey] !== undefined) return r.metrics_mean[metricKey];
      if (r[metricKey] !== undefined) return r[metricKey];
      if (metricKey === "recoverable_bits_rd" && r.metrics_mean) return r.metrics_mean.recoverable_bits;
      return undefined;
    };
    const getStd = (r) => (r.metrics_std && r.metrics_std[metricKey] !== undefined ? r.metrics_std[metricKey] : 0);

    const visibleOps = operators.filter((op) => !hidden.has(op));
    let minY = Infinity, maxY = -Infinity;
    for (const r of rows) {
      if (!visibleOps.includes(r.operator)) continue;
      const mean = getVal(r), std = getStd(r);
      if (mean !== null && mean !== undefined && Number.isFinite(Number(mean))) {
        minY = Math.min(minY, Number(mean) - Number(std));
        maxY = Math.max(maxY, Number(mean) + Number(std));
      }
    }
    if (referenceSeries) {
      for (const p of referenceSeries) {
        if (Number.isFinite(p.y)) { minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
      }
    }
    if (!Number.isFinite(minY)) { minY = 0; maxY = 1; }
    if (yMinForce !== null) minY = Math.min(minY, yMinForce);
    if (yMaxForce !== null) maxY = Math.max(maxY, yMaxForce);
    if (minY >= 0) minY = 0;

    const yTicks = niceTicks(minY, maxY * 1.06, 5);
    const yLo = yTicks[0], yHi = yTicks[yTicks.length - 1];
    const mapY = (yv) => m.t + ph - ((yv - yLo) / Math.max(1e-9, yHi - yLo)) * ph;

    for (const yt of yTicks) {
      const y = mapY(yt);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, formatY(yt)));
    }
    for (const xv of xVals) {
      const x = mapX(xv);
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x, y: H - m.b + 16, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, String(xv)));
    }

    // Vertical reference wall (e.g. Shannon B = H(X))
    if (verticalRefX && Number.isFinite(verticalRefX.x)) {
      const vx = mapX(verticalRefX.x);
      if (vx >= m.l && vx <= W - m.r) {
        svg.appendChild(el("line", { x1: vx, y1: m.t, x2: vx, y2: H - m.b, stroke: "#dc2626", "stroke-width": 1.8, "stroke-dasharray": "5,3" }));
        svg.appendChild(el("text", {
          x: vx + 5, y: m.t + 12, fill: "#dc2626", "font-size": 10, "font-weight": 700, class: "mono",
        }, verticalRefX.label || `x=${verticalRefX.x}`));
      }
    }

    svg.appendChild(el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5 }, xLabel));
    svg.appendChild(el("text", {
      x: 14, y: m.t + ph / 2, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5,
      transform: `rotate(-90 14 ${m.t + ph / 2})`,
    }, yLabel));

    if (referenceSeries && referenceSeries.length) {
      const sortedRef = [...referenceSeries].sort((a, b) => a.x - b.x);
      const dStr = sortedRef.map((p, i) => `${i === 0 ? "M" : "L"} ${mapX(p.x).toFixed(1)} ${mapY(p.y).toFixed(1)}`).join(" ");
      svg.appendChild(el("path", { d: dStr, fill: "none", stroke: "var(--ink)", "stroke-width": 1.7, "stroke-dasharray": "6,4", opacity: 0.75 }));
      const last = sortedRef[sortedRef.length - 1];
      svg.appendChild(el("text", {
        x: mapX(last.x) - 4, y: Math.max(m.t + 12, mapY(last.y) - 6), "text-anchor": "end",
        fill: "var(--ink)", "font-size": 10, "font-weight": 700, class: "mono",
      }, last.label || "Theoretical Bound"));
    }

    operators.forEach((op, opIdx) => {
      if (hidden.has(op)) return;
      const style = getOpStyle(op, opIdx);
      const pts = rows
        .filter((r) => r.operator === op)
        .map((r) => ({ x: Number(r.x_value), y: Number(getVal(r)), std: Number(getStd(r)), raw: r }))
        .filter((p) => Number.isFinite(p.y))
        .sort((a, b) => a.x - b.x);
      if (!pts.length) return;

      if (pts.some((p) => p.std > 1e-6)) {
        const upper = pts.map((p) => `${mapX(p.x).toFixed(1)},${mapY(Math.min(yHi, p.y + p.std)).toFixed(1)}`);
        const lower = [...pts].reverse().map((p) => `${mapX(p.x).toFixed(1)},${mapY(Math.max(yLo, p.y - p.std)).toFixed(1)}`);
        svg.appendChild(el("polygon", { points: [...upper, ...lower].join(" "), fill: style.color, "fill-opacity": 0.12 }));
      }

      const dStr = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${mapX(p.x).toFixed(1)} ${mapY(p.y).toFixed(1)}`).join(" ");
      svg.appendChild(el("path", { d: dStr, fill: "none", stroke: style.color, "stroke-width": 2.3, "stroke-dasharray": style.dash || null }));

      pts.forEach((p) => {
        const cx = mapX(p.x), cy = mapY(p.y);
        const dot = el("circle", { cx, cy, r: 4.5, fill: style.color, stroke: "var(--surface)", "stroke-width": 1.6, style: "cursor:pointer" });
        dot.addEventListener("mouseenter", (evt) => {
          const tRows = [
            [xLabel, String(p.x)],
            [yLabel, `${fmtNum(p.y, 4)} ± ${fmtNum(p.std, 4)}`],
          ];
          if (p.raw.state_bytes !== undefined) tRows.push(["State Bytes", fmtBytes(p.raw.state_bytes)]);
          if (p.raw.total_flops !== undefined) tRows.push(["Total FLOPs", fmtNum(p.raw.total_flops, 0)]);
          if (p.raw.metrics_mean && p.raw.metrics_mean.eta_memory !== undefined && metricKey !== "eta_memory") {
            tRows.push(["η_memory", fmtNum(p.raw.metrics_mean.eta_memory, 4)]);
          }
          showTooltip(evt, style.label, style.color, tRows);
        });
        dot.addEventListener("mousemove", moveTooltip);
        dot.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(dot);
      });
    });
  }

  function renderGroupedBarChart(svgId, legendId, {
    categories,
    series,
    yLabel,
    formatY = (v) => fmtNum(v, 2),
  }) {
    const svg = document.getElementById(svgId);
    const legendEl = legendId ? document.getElementById(legendId) : null;
    if (!svg) return;
    clearEl(svg);

    const hidden = getHiddenSet(legendId || svgId);
    if (legendEl) {
      legendEl.innerHTML = "";
      series.forEach((s) => {
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = `legend-pill${hidden.has(s.id) ? " muted" : ""}`;
        pill.innerHTML = `<span class="legend-swatch" style="background:${s.color};"></span><span>${s.label}</span>`;
        pill.addEventListener("click", () => {
          if (hidden.has(s.id)) hidden.delete(s.id);
          else hidden.add(s.id);
          renderGroupedBarChart(svgId, legendId, { categories, series, yLabel, formatY });
        });
        legendEl.appendChild(pill);
      });
    }

    const visSeries = series.filter((s) => !hidden.has(s.id));
    if (!categories.length || !visSeries.length) {
      svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 13 }, "No visible data"));
      return;
    }

    const vb = svg.viewBox.baseVal;
    const W = vb.width || 580, H = vb.height || 300;
    const m = { t: 18, r: 18, b: 50, l: 56 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;

    let maxY = 0;
    for (const c of categories) {
      for (const s of visSeries) {
        const pt = s.values[c.key];
        if (pt && Number.isFinite(pt.mean)) maxY = Math.max(maxY, pt.mean + (pt.std || 0));
      }
    }
    if (maxY <= 0) maxY = 1;
    const yTicks = niceTicks(0, maxY * 1.08, 5);
    const yHi = yTicks[yTicks.length - 1];
    const mapY = (v) => m.t + ph - (v / Math.max(1e-9, yHi)) * ph;

    for (const yt of yTicks) {
      const y = mapY(yt);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, formatY(yt)));
    }

    svg.appendChild(el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("text", {
      x: 14, y: m.t + ph / 2, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5,
      transform: `rotate(-90 14 ${m.t + ph / 2})`,
    }, yLabel));

    const groupW = pw / categories.length;
    const innerPad = Math.min(18, groupW * 0.14);
    const barW = Math.max(4, (groupW - innerPad * 2) / visSeries.length - 2);

    categories.forEach((cat, ci) => {
      const gx = m.l + ci * groupW;
      const lblTxt = cat.label.length > 16 ? `${cat.label.slice(0, 15)}…` : cat.label;
      svg.appendChild(el("text", {
        x: gx + groupW / 2, y: H - m.b + 17, "text-anchor": "middle", fill: "var(--ink)", "font-size": categories.length > 5 ? 9.8 : 10.8, "font-weight": 600,
      }, lblTxt));

      visSeries.forEach((s, si) => {
        const pt = s.values[cat.key];
        if (!pt || !Number.isFinite(pt.mean)) return;
        const bx = gx + innerPad + si * (barW + 2);
        const by = mapY(Math.max(0, pt.mean));
        const bh = Math.max(1, H - m.b - by);

        const rect = el("rect", {
          x: bx, y: by, width: barW, height: bh, rx: 2,
          fill: s.color, "fill-opacity": 0.88, style: "cursor:pointer",
        });
        rect.addEventListener("mouseenter", (evt) => {
          const rows = [
            ["Category", cat.label],
            [yLabel, `${fmtNum(pt.mean, 4)}${pt.std ? ` ± ${fmtNum(pt.std, 4)}` : ""}`],
            ...(pt.extraRows || []),
          ];
          showTooltip(evt, s.label, s.color, rows);
        });
        rect.addEventListener("mousemove", moveTooltip);
        rect.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(rect);

        if (pt.std && pt.std > 1e-6) {
          const ex = bx + barW / 2;
          const eyTop = mapY(Math.min(yHi, pt.mean + pt.std));
          const eyBot = mapY(Math.max(0, pt.mean - pt.std));
          svg.appendChild(el("line", { x1: ex, y1: eyTop, x2: ex, y2: eyBot, stroke: "var(--ink)", "stroke-width": 1.2 }));
          svg.appendChild(el("line", { x1: ex - 2.5, y1: eyTop, x2: ex + 2.5, y2: eyTop, stroke: "var(--ink)", "stroke-width": 1.2 }));
        }
      });
    });
  }

  // =========================================================================
  // TAB 2: THEORY PROOFS & VERIFICATION
  // =========================================================================
  function formatMetricValue(v) {
    if (v === null || v === undefined) return "—";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") return fmtNum(v, 5);
    if (Array.isArray(v)) {
      if (v.length === 0) return "[]";
      if (typeof v[0] === "number") return `[${v.slice(0, 6).map((x) => fmtNum(x, 3)).join(", ")}${v.length > 6 ? ", …" : ""}]`;
      if (typeof v[0] === "object" && v[0] !== null) {
        return v.map((item) => {
          const parts = Object.entries(item).slice(0, 3).map(([k, val]) => `${k}=${typeof val === "number" ? fmtNum(val, 3) : val}`);
          return `(${parts.join(", ")})`;
        }).join(" · ");
      }
      return v.join(", ");
    }
    if (typeof v === "object") {
      return Object.entries(v).map(([k, val]) => `${k}: ${typeof val === "number" ? fmtNum(val, 4) : formatMetricValue(val)}`).join(" | ");
    }
    return String(v);
  }

  function renderTheoryTab(data) {
    const pendingEl = document.getElementById("theory-pending");
    const metaEl = document.getElementById("theory-meta-bar");
    const cardsEl = document.getElementById("theory-cards");
    const summaryPill = document.getElementById("theory-summary-pill");

    if (!data || !data.phase02_theory) {
      pendingEl.classList.remove("hidden");
      metaEl.classList.add("hidden");
      cardsEl.innerHTML = "";
      summaryPill.textContent = "Awaiting benchmark_results.json";
      return;
    }

    pendingEl.classList.add("hidden");
    const checks = Array.isArray(data.phase02_theory) ? data.phase02_theory : Object.values(data.phase02_theory);
    const passedCount = checks.filter((c) => c.passed).length;
    summaryPill.textContent = `${passedCount} / ${checks.length} Theorems Verified`;

    if (data.meta) {
      metaEl.classList.remove("hidden");
      metaEl.innerHTML = "";
      const items = [
        ["Timestamp", data.meta.timestamp || "—"],
        ["Python", data.meta.python_version || "—"],
        ["PyTorch", data.meta.torch_version || "—"],
        ["Device", data.meta.device || "cpu"],
        ["Seeds", Array.isArray(data.meta.seeds) ? data.meta.seeds.join(", ") : String(data.meta.seeds || "—")],
        ["Runtime", data.meta.runtime_seconds !== undefined ? `${Number(data.meta.runtime_seconds).toFixed(2)}s` : "—"],
      ];
      items.forEach(([k, v]) => {
        const div = document.createElement("div");
        div.className = "meta-item";
        div.innerHTML = `<span>${k}</span><strong class="mono">${v}</strong>`;
        metaEl.appendChild(div);
      });
    }

    cardsEl.innerHTML = "";
    checks.forEach((chk, idx) => {
      const card = document.createElement("article");
      card.className = `card theory-card ${chk.passed ? "passed" : "failed"}`;
      const kvHtml = Object.entries(chk.metrics || {})
        .map(([k, v]) => `<div class="metric-kv"><div class="metric-kv-key">${k}</div><div class="metric-kv-val">${formatMetricValue(v)}</div></div>`)
        .join("");

      card.innerHTML = `
        <div class="card-head">
          <div>
            <span class="card-kicker">Check 2.${idx + 1}</span>
            <h3>${formatLabel(chk.name)}</h3>
          </div>
          <span class="badge ${chk.passed ? "badge-pass" : "badge-fail"}">${chk.passed ? "PASS" : "FAIL"}</span>
        </div>
        <p class="theory-summary">${chk.summary || ""}</p>
        <div class="metrics-kv-grid">${kvHtml}</div>
      `;
      cardsEl.appendChild(card);
    });
  }

  // =========================================================================
  // TAB 3: CAPACITY & FAILURE BOUNDARIES (PHASE 03)
  // =========================================================================
  function renderPhase03Tab(data) {
    const pendingEl = document.getElementById("phase03-pending");
    const contentEl = document.getElementById("phase03-content");
    if (!data || !data.phase03_track1) {
      pendingEl.classList.remove("hidden");
      contentEl.classList.add("hidden");
      return;
    }
    pendingEl.classList.add("hidden");
    contentEl.classList.remove("hidden");

    const t1 = data.phase03_track1;
    const t2 = data.phase03_track2 || {};

    const m1CapRows = t1.m1_capacity || [];
    const capMetric = state.chartOptions.m1CapMetric;
    let shannonRef = null;
    if ((capMetric === "recoverable_bits" || capMetric === "recoverable_bits_rd") && m1CapRows.length) {
      const byX = new Map();
      for (const r of m1CapRows) {
        const h = r.metrics_mean ? r.metrics_mean.source_entropy_bits : null;
        if (h !== null && h !== undefined && !byX.has(Number(r.x_value))) byX.set(Number(r.x_value), Number(h));
      }
      if (byX.size) shannonRef = [...byX.entries()].map(([x, y]) => ({ x, y, label: "Shannon H(V|K)" }));
    }
    const capLabels = {
      recall_acc: "Recall Accuracy",
      recoverable_bits: "Recoverable Bits (MI)",
      recoverable_bits_rd: "Recoverable Bits (R(D))",
      eta_memory: "η_memory (bits/state bit)",
      mse: "MSE",
    };
    renderLineChart("chart-m1-capacity", "chart-m1-capacity-legend", {
      rows: m1CapRows,
      metricKey: capMetric,
      xLabel: "Number of Stored Pairs (N)",
      yLabel: capLabels[capMetric] || capMetric,
      referenceSeries: shannonRef,
      yMaxForce: capMetric === "recall_acc" ? 1.0 : null,
      formatY: (v) => (capMetric === "recall_acc" ? fmtPct(v) : fmtNum(v, 2)),
    });

    const corrMetric = state.chartOptions.m1CorrMetric;
    renderLineChart("chart-m1-corr", "chart-m1-corr-legend", {
      rows: t1.m1_correlation || [],
      metricKey: corrMetric,
      xLabel: "Key Correlation (ρ)",
      yLabel: capLabels[corrMetric] || corrMetric,
      yMaxForce: corrMetric === "recall_acc" ? 1.0 : null,
      formatY: (v) => (corrMetric === "recall_acc" ? fmtPct(v) : fmtNum(v, 2)),
    });

    const m5Rows = t1.m5_editing || [];
    const m5Mode = state.chartOptions.m5Metric;
    const m5Ops = [...new Set(m5Rows.map((r) => r.operator))];
    renderLegend(document.getElementById("chart-m5-legend"), "chart-m5-legend", m5Ops, () => renderPhase03Tab(data));
    state.hiddenSeries["chart-m5-edited"] = getHiddenSet("chart-m5-legend");
    state.hiddenSeries["chart-m5-untouched"] = getHiddenSet("chart-m5-legend");
    renderLineChart("chart-m5-edited", null, {
      rows: m5Rows,
      metricKey: m5Mode === "acc" ? "edited_acc" : "edited_mse",
      xLabel: "Number of Overwrites",
      yLabel: m5Mode === "acc" ? "Edited Recall Acc" : "Edited MSE",
      yMaxForce: m5Mode === "acc" ? 1.0 : null,
      formatY: (v) => (m5Mode === "acc" ? fmtPct(v) : fmtNum(v, 2)),
    });
    renderLineChart("chart-m5-untouched", null, {
      rows: m5Rows,
      metricKey: m5Mode === "acc" ? "untouched_acc" : "untouched_mse",
      xLabel: "Number of Overwrites",
      yLabel: m5Mode === "acc" ? "Untouched Recall Acc" : "Untouched MSE",
      yMaxForce: m5Mode === "acc" ? 1.0 : null,
      formatY: (v) => (m5Mode === "acc" ? fmtPct(v) : fmtNum(v, 2)),
    });

    renderM3Section(t1.m3_compression || []);

    const m2Metric = state.chartOptions.m2Metric;
    const m2Labels = { cosine_sim: "Cosine Similarity", mse: "Reconstruction MSE", recall_acc: "Recall Accuracy" };
    renderLineChart("chart-m2", "chart-m2-legend", {
      rows: t1.m2_completion || [],
      metricKey: m2Metric,
      xLabel: "Cue Noise Std (σ)",
      yLabel: m2Labels[m2Metric] || m2Metric,
      yMaxForce: m2Metric === "mse" ? null : 1.0,
      formatY: (v) => (m2Metric === "recall_acc" ? fmtPct(v) : fmtNum(v, 2)),
    });

    const m7Slice = state.chartOptions.m7Slice;
    const m7Labels = { early_acc: "Early Target Acc", mid_acc: "Mid Target Acc", recent_acc: "Recent Target Acc", recall_acc: "Overall Acc" };
    renderLineChart("chart-m7", "chart-m7-legend", {
      rows: t1.m7_temporal || [],
      metricKey: m7Slice,
      xLabel: "Number of Distractors",
      yLabel: m7Labels[m7Slice] || m7Slice,
      yMaxForce: 1.0,
      formatY: fmtPct,
    });

    renderTrack2Section(t2);
  }

  function renderM3Section(m3Rows) {
    const metric = state.chartOptions.m3Metric;
    const regimeOrder = ["periodic", "hierarchical", "markov", "uniform_random"];
    const foundRegimes = [...new Set(m3Rows.map((r) => String(r.x_value)))];
    const regimes = [
      ...regimeOrder.filter((r) => foundRegimes.includes(r)),
      ...foundRegimes.filter((r) => !regimeOrder.includes(r)),
    ];
    const operators = [...new Set(m3Rows.map((r) => r.operator))];
    const hasExtrap = m3Rows.some((r) => r.metrics_mean && r.metrics_mean.future_extrap_acc !== undefined);

    const categories = regimes.map((reg) => ({ key: reg, label: formatLabel(reg) }));
    const series = operators.map((op, idx) => {
      const style = getOpStyle(op, idx);
      const values = {};
      for (const r of m3Rows) {
        if (r.operator !== op) continue;
        const m = r.metrics_mean || {}, s = r.metrics_std || {};
        const keyUse = (metric === "future_extrap_acc" && m.future_extrap_acc === undefined) ? "recall_acc" : metric;
        const extra = [
          ["Source H(X)", `${fmtNum(m.source_entropy_bits, 1)} bits`],
          ["Recoverable", `${fmtNum(m.recoverable_bits, 1)} bits`],
          ["η_memory", fmtNum(m.eta_memory, 4)],
          ["State Bytes", fmtBytes(r.state_bytes)],
        ];
        if (m.future_extrap_acc !== undefined) extra.push(["Future Extrap Acc", fmtPct(m.future_extrap_acc)]);
        values[String(r.x_value)] = { mean: Number(m[keyUse] ?? 0), std: Number(s[keyUse] ?? 0), extraRows: extra };
      }
      return { id: op, label: style.label, color: style.color, values };
    });

    const yLabels = {
      recoverable_bits: "Recoverable Bits",
      future_extrap_acc: "Future Extrap Acc",
      eta_memory: "η_memory (bits / state bit)",
      recall_acc: "Recall Accuracy",
    };
    renderGroupedBarChart("chart-m3-bars", "chart-m3-legend", {
      categories,
      series,
      yLabel: yLabels[metric] || metric,
      formatY: (v) => (metric.includes("acc") ? fmtPct(v) : fmtNum(v, 3)),
    });

    const table = document.getElementById("table-m3");
    if (!table) return;
    if (!m3Rows.length) { table.innerHTML = "<tbody><tr><td>No M3 data</td></tr></tbody>"; return; }
    let html = `
      <thead>
        <tr>
          <th>Regime</th>
          <th class="num">H(X)</th>
          <th>Operator</th>
          <th class="num">Recov. Bits</th>
          ${hasExtrap ? '<th class="num">Extrap Acc</th>' : ""}
          <th class="num">&eta;<sub>mem</sub></th>
          <th class="num">State</th>
        </tr>
      </thead>
      <tbody>
    `;
    for (const reg of regimes) {
      const sub = m3Rows.filter((r) => String(r.x_value) === reg);
      sub.forEach((r, idx) => {
        const m = r.metrics_mean || {};
        const style = getOpStyle(r.operator, idx);
        html += `
          <tr>
            <td>${idx === 0 ? `<strong>${formatLabel(reg)}</strong>` : ""}</td>
            <td class="num">${idx === 0 ? fmtNum(m.source_entropy_bits, 1) : ""}</td>
            <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
            <td class="num">${fmtNum(m.recoverable_bits, 1)}</td>
            ${hasExtrap ? `<td class="num">${fmtPct(m.future_extrap_acc)}</td>` : ""}
            <td class="num">${fmtNum(m.eta_memory, 4)}</td>
            <td class="num">${fmtBytes(r.state_bytes)}</td>
          </tr>
        `;
      });
    }
    html += "</tbody>";
    table.innerHTML = html;
  }

  function extractScalarMetric(obj, preferredKeys) {
    if (obj === null || obj === undefined) return { key: "value", val: NaN };
    if (typeof obj === "number") return { key: "value", val: obj };
    if (typeof obj === "object") {
      for (const k of preferredKeys) {
        if (obj[k] !== undefined && Number.isFinite(Number(obj[k]))) return { key: k, val: Number(obj[k]) };
      }
      for (const [k, v] of Object.entries(obj)) {
        if (Number.isFinite(Number(v))) return { key: k, val: Number(v) };
      }
    }
    return { key: "value", val: NaN };
  }

  function renderTrack2Section(t2) {
    const taskKey = state.chartOptions.t2Task;
    const rows = t2[taskKey] || [];
    const table = document.getElementById("table-track2");
    const svg = document.getElementById("chart-track2");

    if (!rows.length) {
      if (svg) {
        clearEl(svg);
        svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 13 }, "No Track 2 data for this task yet"));
      }
      if (table) table.innerHTML = "<tbody><tr><td>No Track 2 results available for this task.</td></tr></tbody>";
      return;
    }

    const preferred = taskKey.startsWith("m5")
      ? ["edited_acc", "recall_acc", "cosine_sim", "mse"]
      : ["recall_acc", "cosine_sim", "recoverable_bits", "mse"];
    const sampleT2 = extractScalarMetric(rows[0].track2_mean, preferred);
    const metricKey = sampleT2.key;
    const isAcc = metricKey.includes("acc");

    const categories = rows.map((r) => ({
      key: r.operator,
      label: getOpStyle(r.operator).label.replace(/\s*\([^)]*\)/g, ""),
    }));

    const t1Values = {}, t2Values = {};
    rows.forEach((r) => {
      const ref = extractScalarMetric(r.track1_ref, [metricKey, ...preferred]);
      const t2m = extractScalarMetric(r.track2_mean, [metricKey, ...preferred]);
      const t2s = extractScalarMetric(r.track2_std, [metricKey, ...preferred]);
      const activeParams = r.active_param_count ?? r.param_count ?? 0;
      t1Values[r.operator] = { mean: ref.val, std: 0, extraRows: [["State", fmtBytes(r.state_bytes)]] };
      t2Values[r.operator] = {
        mean: t2m.val,
        std: Number.isFinite(t2s.val) ? t2s.val : 0,
        extraRows: [
          ["Active Params", Number(activeParams).toLocaleString()],
          ["Train Steps", String(r.train_steps ?? "—")],
          ["State", fmtBytes(r.state_bytes)],
        ],
      };
    });

    renderGroupedBarChart("chart-track2", null, {
      categories,
      series: [
        { id: "track1", label: "Track 1 (Ideal KV)", color: "#0f766e", values: t1Values },
        { id: "track2", label: "Track 2 (Learned E2E)", color: "#2563eb", values: t2Values },
      ],
      yLabel: formatLabel(metricKey),
      formatY: isAcc ? fmtPct : (v) => fmtNum(v, 3),
    });

    let html = `
      <thead>
        <tr>
          <th>Operator</th>
          <th class="num">Active Params</th>
          <th class="num">Steps</th>
          <th class="num">State</th>
          <th class="num">Track 1 (${formatLabel(metricKey)})</th>
          <th class="num">Track 2 (Mean &plusmn; Std)</th>
          <th class="num">Track 2 MSE</th>
        </tr>
      </thead>
      <tbody>
    `;
    rows.forEach((r, idx) => {
      const style = getOpStyle(r.operator, idx);
      const ref = extractScalarMetric(r.track1_ref, [metricKey, ...preferred]);
      const t2m = extractScalarMetric(r.track2_mean, [metricKey, ...preferred]);
      const t2s = extractScalarMetric(r.track2_std, [metricKey, ...preferred]);
      const mseVal = r.track2_mean && r.track2_mean.mse !== undefined ? r.track2_mean.mse : null;
      const activeParams = r.active_param_count ?? r.param_count ?? 0;
      const fmt = isAcc ? fmtPct : (v) => fmtNum(v, 3);
      html += `
        <tr>
          <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
          <td class="num">${Number(activeParams).toLocaleString()}</td>
          <td class="num">${r.train_steps ?? "—"}</td>
          <td class="num">${fmtBytes(r.state_bytes)}</td>
          <td class="num">${fmt(ref.val)}</td>
          <td class="num"><strong>${fmt(t2m.val)}</strong> &plusmn; ${isAcc ? fmtPct(t2s.val) : fmtNum(t2s.val, 3)}</td>
          <td class="num">${mseVal !== null ? fmtNum(mseVal, 4) : "—"}</td>
        </tr>
      `;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // =========================================================================
  // TAB 4: PARETO FRONTIER (LOG / LINEAR Y) & STRUCTURAL+EPISODIC
  // =========================================================================
  function renderPhase04Tab(data) {
    const pendingEl = document.getElementById("phase04-pending");
    const contentEl = document.getElementById("phase04-content");
    if (!data || !data.phase04_structural_episodic) {
      pendingEl.classList.remove("hidden");
      contentEl.classList.add("hidden");
      return;
    }
    pendingEl.classList.add("hidden");
    contentEl.classList.remove("hidden");

    const p4 = data.phase04_structural_episodic;
    renderParetoSection(p4);

    const excRows = p4.exception_sweep || [];
    const excOps = [...new Set(excRows.map((r) => r.operator))];
    renderLegend(document.getElementById("chart-exc-legend"), "chart-exc-legend", excOps, () => renderPhase04Tab(data));
    const excHidden = getHiddenSet("chart-exc-legend");
    state.hiddenSeries["chart-exc-struct"] = excHidden;
    state.hiddenSeries["chart-exc-except"] = excHidden;
    state.hiddenSeries["chart-exc-ood"] = excHidden;

    renderLineChart("chart-exc-struct", null, { rows: excRows, metricKey: "seen_structural_mse", xLabel: "Exception Fraction", yLabel: "Seen Structural MSE", formatY: (v) => fmtNum(v, 3) });
    renderLineChart("chart-exc-except", null, { rows: excRows, metricKey: "seen_exception_mse", xLabel: "Exception Fraction", yLabel: "Seen Exception MSE", formatY: (v) => fmtNum(v, 3) });
    renderLineChart("chart-exc-ood", null, { rows: excRows, metricKey: "unseen_ood_mse", xLabel: "Exception Fraction", yLabel: "Unseen OOD MSE", formatY: (v) => fmtNum(v, 3) });
    renderExceptionTable(excRows);

    renderWorldSection(p4.world_comparison || []);
  }

  function renderParetoSection(p4) {
    const mode = state.chartOptions.paretoMode;
    const bundle = p4[mode] || { points: [], frontier: [] };
    const points = bundle.points || [];
    const frontier = bundle.frontier || [];

    const svg = document.getElementById("chart-pareto");
    const table = document.getElementById("table-pareto");
    const legendEl = document.getElementById("chart-pareto-legend");
    clearEl(svg);

    if (!points.length) {
      svg.appendChild(el("text", { x: 300, y: 170, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 13 }, "No Pareto points available"));
      table.innerHTML = "";
      return;
    }

    const sample = points[0];
    let yKey = mode === "pareto_m4" ? "unseen_ood_mse" : "recoverable_bits";
    if (sample[yKey] === undefined) {
      if (sample.recoverable_bits !== undefined) yKey = "recoverable_bits";
      else if (sample.unseen_ood_mse !== undefined) yKey = "unseen_ood_mse";
      else if (sample.mse !== undefined) yKey = "mse";
    }
    const minimizeY = yKey.includes("mse") || yKey.includes("err");
    const xKey = sample.state_bytes !== undefined ? "state_bytes" : "x";
    const frontierSet = new Set(frontier.map((f) => f.operator || JSON.stringify(f)));

    const xs = points.map((p) => Number(p[xKey])).filter(Number.isFinite);
    const ys = points.map((p) => Number(p[yKey])).filter(Number.isFinite);
    const posYs = ys.filter((v) => v > 0);
    const useLogY = state.chartOptions.paretoYScale === "log" && posYs.length === ys.length && posYs.length > 0;

    if (legendEl) {
      legendEl.innerHTML = `
        <span class="legend-pill" style="cursor:default;"><span class="legend-swatch" style="background:#059669;border-radius:50%;"></span>Pareto-Optimal Frontier</span>
        <span class="legend-pill" style="cursor:default;"><span class="legend-swatch" style="background:var(--ink-subtle);border-radius:50%;"></span>Dominated Operator</span>
        <span class="legend-pill" style="cursor:default;">Y-Axis: ${useLogY ? "Log₁₀ Scale" : "Linear Scale"} · ${minimizeY ? "Lower Better" : "Higher Better"}</span>
      `;
    }

    const W = 640, H = 360;
    const m = { t: 24, r: 28, b: 48, l: 66 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;

    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const useLogX = xMin > 0 && xMax / xMin >= 8;
    const mapX = (xv) => {
      if (useLogX) {
        const l0 = Math.log10(xMin * 0.78), l1 = Math.log10(xMax * 1.28);
        return m.l + ((Math.log10(xv) - l0) / Math.max(1e-6, l1 - l0)) * pw;
      }
      return m.l + (xv / Math.max(1e-6, xMax * 1.12)) * pw;
    };

    let yTicks, mapY;
    if (useLogY) {
      const yMinPos = Math.min(...posYs), yMaxPos = Math.max(...posYs);
      const lMin = Math.log10(yMinPos * 0.65);
      const lMax = Math.log10(yMaxPos * 1.45);
      yTicks = niceLogTicks(yMinPos * 0.7, yMaxPos * 1.35);
      mapY = (yv) => m.t + ph - ((Math.log10(Math.max(1e-6, yv)) - lMin) / Math.max(1e-6, lMax - lMin)) * ph;
    } else {
      yTicks = niceTicks(Math.min(0, ...ys), Math.max(...ys) * 1.12, 5);
      const yLo = yTicks[0], yHi = yTicks[yTicks.length - 1];
      mapY = (yv) => m.t + ph - ((yv - yLo) / Math.max(1e-9, yHi - yLo)) * ph;
    }

    for (const yt of yTicks) {
      const y = mapY(yt);
      if (y < m.t - 4 || y > H - m.b + 4) continue;
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, fmtNum(yt, yt < 0.1 ? 3 : 2)));
    }

    const xTicks = useLogX
      ? [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384].filter((v) => v >= xMin * 0.7 && v <= xMax * 1.35)
      : niceTicks(0, xMax * 1.12, 5);
    for (const xt of xTicks) {
      const x = mapX(xt);
      if (x < m.l - 2 || x > W - m.r + 2) continue;
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x, y: H - m.b + 16, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, fmtBytes(xt)));
    }

    svg.appendChild(el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5 }, `Memory Footprint (${useLogX ? "log scale, " : ""}State Bytes)`));
    svg.appendChild(el("text", {
      x: 15, y: m.t + ph / 2, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5,
      transform: `rotate(-90 15 ${m.t + ph / 2})`,
    }, `${formatLabel(yKey)} (${useLogY ? "log scale, " : ""}${minimizeY ? "lower better" : "higher better"})`));

    svg.appendChild(el("text", {
      x: m.l + 10, y: minimizeY ? H - m.b - 12 : m.t + 14, fill: "#059669", "font-size": 10, "font-weight": 700, class: "mono", opacity: 0.85,
    }, minimizeY ? "↙ Ideal Corner (Small + Low Error)" : "↖ Ideal Corner (Small + High Bits)"));

    const sortedFrontier = [...frontier]
      .filter((p) => Number.isFinite(Number(p[xKey])) && Number.isFinite(Number(p[yKey])))
      .sort((a, b) => Number(a[xKey]) - Number(b[xKey]));
    if (sortedFrontier.length >= 2) {
      const dStr = sortedFrontier.map((p, i) => `${i === 0 ? "M" : "L"} ${mapX(Number(p[xKey])).toFixed(1)} ${mapY(Number(p[yKey])).toFixed(1)}`).join(" ");
      svg.appendChild(el("path", { d: dStr, fill: "none", stroke: "#059669", "stroke-width": 2.4, "stroke-dasharray": "6,3" }));
    }

    // Compute plotted points & apply lightweight vertical label de-collision
    const plotted = points
      .map((p, idx) => {
        const xv = Number(p[xKey]), yv = Number(p[yKey]);
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) return null;
        const cx = mapX(xv), cy = mapY(yv);
        const isOptimal = frontierSet.has(p.operator || JSON.stringify(p));
        const style = getOpStyle(p.operator, idx);
        return { p, idx, xv, yv, cx, cy, isOptimal, style, ly: cy - 8 };
      })
      .filter(Boolean);

    // Repel overlapping labels sorted by y
    const byY = [...plotted].sort((a, b) => a.ly - b.ly);
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 1; i < byY.length; i++) {
        const prev = byY[i - 1], cur = byY[i];
        if (Math.abs(cur.cx - prev.cx) < 115 && cur.ly - prev.ly < 15) {
          const mid = (prev.ly + cur.ly) / 2;
          prev.ly = Math.max(m.t + 11, mid - 8);
          cur.ly = Math.min(H - m.b - 6, mid + 8);
        }
      }
    }

    plotted.forEach((pt) => {
      if (pt.isOptimal) {
        svg.appendChild(el("circle", { cx: pt.cx, cy: pt.cy, r: 10.5, fill: "none", stroke: "#059669", "stroke-width": 2, opacity: 0.85 }));
      }
      const dot = el("circle", {
        cx: pt.cx, cy: pt.cy, r: pt.isOptimal ? 6.5 : 5.2,
        fill: pt.style.color, stroke: "var(--surface)", "stroke-width": 1.8, style: "cursor:pointer",
      });
      dot.addEventListener("mouseenter", (evt) => {
        const tRows = [
          ["Pareto Optimal", pt.isOptimal ? "YES ★" : "No (dominated)"],
          ["State Bytes", fmtBytes(pt.xv)],
          [formatLabel(yKey), fmtNum(pt.yv, 4)],
        ];
        if (pt.p.recoverable_bits !== undefined && yKey !== "recoverable_bits") tRows.push(["Recoverable Bits", fmtNum(pt.p.recoverable_bits, 2)]);
        if (pt.p.unseen_ood_mse !== undefined && yKey !== "unseen_ood_mse") tRows.push(["Unseen OOD MSE", fmtNum(pt.p.unseen_ood_mse, 4)]);
        if (pt.p.seen_exception_mse !== undefined) tRows.push(["Seen Exception MSE", fmtNum(pt.p.seen_exception_mse, 4)]);
        if (pt.p.eta_memory !== undefined) tRows.push(["η_memory", fmtNum(pt.p.eta_memory, 4)]);
        showTooltip(evt, pt.style.label, pt.style.color, tRows);
      });
      dot.addEventListener("mousemove", moveTooltip);
      dot.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(dot);

      const shortName = pt.style.label.replace(/\s*\([^)]*\)/g, "");
      const anchor = pt.cx > W - m.r - 110 ? "end" : "start";
      const dx = anchor === "end" ? -12 : 11;
      svg.appendChild(el("text", {
        x: pt.cx + dx, y: pt.ly + 4, "text-anchor": anchor,
        fill: pt.isOptimal ? "var(--ink)" : "var(--ink-subtle)",
        "font-size": 10.5, "font-weight": pt.isOptimal ? 700 : 500,
      }, shortName));
    });

    const sortedPoints = [...points].sort((a, b) => Number(a[xKey]) - Number(b[xKey]));
    let html = `
      <thead>
        <tr>
          <th>Operator</th>
          <th class="num">State</th>
          <th class="num">${formatLabel(yKey)}</th>
          <th class="num">${yKey === "recoverable_bits" ? "&eta;<sub>mem</sub>" : "Exc. MSE"}</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody>
    `;
    sortedPoints.forEach((p, idx) => {
      const isOpt = frontierSet.has(p.operator || JSON.stringify(p));
      const style = getOpStyle(p.operator, idx);
      const col4 = yKey === "recoverable_bits" ? fmtNum(p.eta_memory, 4) : fmtNum(p.seen_exception_mse ?? p.recoverable_bits, 4);
      html += `
        <tr class="${isOpt ? "pareto-row" : ""}">
          <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
          <td class="num">${fmtBytes(p[xKey])}</td>
          <td class="num"><strong>${fmtNum(p[yKey], 4)}</strong></td>
          <td class="num">${col4}</td>
          <td><span class="badge ${isOpt ? "badge-pass" : "badge-info"}">${isOpt ? "Pareto ★" : "Dominated"}</span></td>
        </tr>
      `;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  function renderExceptionTable(excRows) {
    const table = document.getElementById("table-exc");
    if (!table || !excRows.length) return;
    const fracs = [...new Set(excRows.map((r) => Number(r.x_value)))].sort((a, b) => a - b);
    const targetFrac = fracs.includes(0.25) ? 0.25 : fracs[Math.floor(fracs.length / 2)];
    const slice = excRows.filter((r) => Number(r.x_value) === targetFrac);

    let html = `
      <thead>
        <tr>
          <th>Operator (at exception_frac = ${targetFrac})</th>
          <th class="num">State Bytes</th>
          <th class="num">Seen Struct. MSE</th>
          <th class="num">Seen Exc. MSE</th>
          <th class="num">Unseen ID MSE</th>
          <th class="num">Unseen OOD MSE</th>
          <th class="num">&eta;<sub>mem</sub></th>
        </tr>
      </thead>
      <tbody>
    `;
    slice.forEach((r, idx) => {
      const m = r.metrics_mean || {};
      const style = getOpStyle(r.operator, idx);
      html += `
        <tr>
          <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
          <td class="num">${fmtBytes(r.state_bytes)}</td>
          <td class="num">${fmtNum(m.seen_structural_mse, 4)}</td>
          <td class="num">${fmtNum(m.seen_exception_mse, 4)}</td>
          <td class="num">${fmtNum(m.unseen_id_mse, 4)}</td>
          <td class="num"><strong>${fmtNum(m.unseen_ood_mse, 4)}</strong></td>
          <td class="num">${fmtNum(m.eta_memory, 4)}</td>
        </tr>
      `;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  function renderWorldSection(worldRows) {
    const metric = state.chartOptions.worldMetric;
    const worldOrder = ["linear", "low_rank", "polynomial", "periodic"];
    const foundWorlds = [...new Set(worldRows.map((r) => String(r.x_value)))];
    const worlds = [
      ...worldOrder.filter((w) => foundWorlds.includes(w)),
      ...foundWorlds.filter((w) => !worldOrder.includes(w)),
    ];
    const operators = [...new Set(worldRows.map((r) => r.operator))];

    const categories = worlds.map((w) => ({ key: w, label: formatLabel(w) }));
    const series = operators.map((op, idx) => {
      const style = getOpStyle(op, idx);
      const values = {};
      for (const r of worldRows) {
        if (r.operator !== op) continue;
        const m = r.metrics_mean || {}, s = r.metrics_std || {};
        values[String(r.x_value)] = {
          mean: Number(m[metric] ?? m.mse ?? 0),
          std: Number(s[metric] ?? s.mse ?? 0),
          extraRows: [
            ["Unseen OOD MSE", fmtNum(m.unseen_ood_mse, 4)],
            ["Unseen ID MSE", fmtNum(m.unseen_id_mse, 4)],
            ["Seen Struct MSE", fmtNum(m.seen_structural_mse, 4)],
            ["State Bytes", fmtBytes(r.state_bytes)],
          ],
        };
      }
      return { id: op, label: style.label, color: style.color, values };
    });

    renderGroupedBarChart("chart-world", "chart-world-legend", { categories, series, yLabel: formatLabel(metric), formatY: (v) => fmtNum(v, 2) });

    const badgesEl = document.getElementById("world-honest-badges");
    if (badgesEl) {
      badgesEl.innerHTML = "";
      for (const w of worlds) {
        const sub = worldRows.filter((r) => String(r.x_value) === w);
        const ranked = [...sub]
          .filter((r) => r.metrics_mean && Number.isFinite(Number(r.metrics_mean.unseen_ood_mse)))
          .sort((a, b) => Number(a.metrics_mean.unseen_ood_mse) - Number(b.metrics_mean.unseen_ood_mse));
        if (!ranked.length) continue;
        const winner = ranked[0];
        const seRow = sub.find((r) => r.operator === "structural_episodic");
        const isSeWin = winner.operator.startsWith("structural_episodic") || winner.operator === "ttt_nonlinear_episodic";
        const chip = document.createElement("div");
        chip.className = `honest-chip ${isSeWin ? "win" : "limit"}`;
        const seOod = seRow && seRow.metrics_mean ? fmtNum(seRow.metrics_mean.unseen_ood_mse, 4) : "—";
        const winOod = fmtNum(winner.metrics_mean.unseen_ood_mse, 4);
        chip.innerHTML = isSeWin
          ? `<strong>${formatLabel(w)}:</strong> ${getOpStyle(winner.operator).label} leads OOD (${winOod} MSE)`
          : `<strong>${formatLabel(w)} (Limit):</strong> Nonlinear world challenges linear M<sub>struct</sub> (SE OOD=${seOod} vs best ${getOpStyle(winner.operator).label.split(" ")[0]}=${winOod})`;
        badgesEl.appendChild(chip);
      }
    }

    const table = document.getElementById("table-world");
    if (!table) return;
    let html = `
      <thead><tr><th>Operator</th>${worlds.map((w) => `<th class="num">${formatLabel(w)}</th>`).join("")}<th class="num">State</th></tr></thead>
      <tbody>
    `;
    operators.forEach((op, idx) => {
      const style = getOpStyle(op, idx);
      const opRows = worldRows.filter((r) => r.operator === op);
      const bytes = opRows.length ? opRows[0].state_bytes : null;
      html += `<tr><td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>`;
      worlds.forEach((w) => {
        const r = opRows.find((x) => String(x.x_value) === w);
        const val = r && r.metrics_mean ? (r.metrics_mean[metric] ?? r.metrics_mean.mse) : null;
        html += `<td class="num">${fmtNum(val, 4)}</td>`;
      });
      html += `<td class="num">${fmtBytes(bytes)}</td></tr>`;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // =========================================================================
  // TAB 5: PHASE 05 — FRONTIERS, ABLATIONS & THESIS (NEW v2)
  // =========================================================================
  function renderPhase05Tab(data) {
    const pendingEl = document.getElementById("phase05-pending");
    const contentEl = document.getElementById("phase05-content");

    const t1 = (data && data.phase03_track1) || {};
    const t2 = (data && data.phase03_track2) || {};
    const p4 = (data && data.phase04_structural_episodic) || {};
    const p5 = (data && data.phase05_frontier) || {};

    const hasAnyPhase05 = Boolean(
      (p4.ablation_m4 && p4.ablation_m4.length) ||
      (t1.m1_shannon_cliff && t1.m1_shannon_cliff.length) ||
      (t1.m6_compositional && t1.m6_compositional.length) ||
      (t2.m5_e2e_timestamped && t2.m5_e2e_timestamped.length) ||
      (p5.nonlinear_worlds && p5.nonlinear_worlds.length) ||
      (p5.m8_rule_shift && p5.m8_rule_shift.length) ||
      (p5.amortized_compute && p5.amortized_compute.length) ||
      (p5.information_bottleneck && p5.information_bottleneck.length)
    );

    if (!data || !hasAnyPhase05) {
      pendingEl.classList.remove("hidden");
      contentEl.classList.add("hidden");
      return;
    }

    pendingEl.classList.add("hidden");
    contentEl.classList.remove("hidden");

    renderAblationM4(p4.ablation_m4 || []);
    renderShannonCliff(t1.m1_shannon_cliff || []);
    renderP5NonlinearWorlds(p5.nonlinear_worlds || []);
    renderP5M8RuleShift(p5.m8_rule_shift || []);
    renderP5AmortizedCompute(p5.amortized_compute || []);
    renderP5InfoBottleneck(p5.information_bottleneck || []);
    renderP5M6Compositional(t1.m6_compositional || []);
    renderP5M5Timestamped(t2.m5_e2e || [], t2.m5_e2e_timestamped || []);
  }

  // 5.1: 6-Way Phase 04 Ablation Matrix
  function renderAblationM4(rows) {
    const svg = document.getElementById("chart-ablation");
    const table = document.getElementById("table-ablation");
    if (!rows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "Ablation data pending")); }
      if (table) table.innerHTML = "";
      return;
    }

    const categories = rows.map((r) => ({
      key: r.operator,
      label: getOpStyle(r.operator).label.replace(/\s*\([^)]*\)/g, ""),
    }));

    const mStruct = {}, mExc = {}, mOod = {};
    rows.forEach((r) => {
      const m = r.metrics_mean || r;
      const s = r.metrics_std || {};
      const ex = [["State", fmtBytes(r.state_bytes ?? m.state_bytes)]];
      mStruct[r.operator] = { mean: Number(m.seen_structural_mse ?? 0), std: Number(s.seen_structural_mse ?? 0), extraRows: ex };
      mExc[r.operator] = { mean: Number(m.seen_exception_mse ?? 0), std: Number(s.seen_exception_mse ?? 0), extraRows: ex };
      mOod[r.operator] = { mean: Number(m.unseen_ood_mse ?? 0), std: Number(s.unseen_ood_mse ?? 0), extraRows: ex };
    });

    renderGroupedBarChart("chart-ablation", "chart-ablation-legend", {
      categories,
      series: [
        { id: "seen_structural_mse", label: "Seen Structural MSE", color: "#2563eb", values: mStruct },
        { id: "seen_exception_mse", label: "Seen Exception MSE", color: "#d97706", values: mExc },
        { id: "unseen_ood_mse", label: "Unseen OOD MSE", color: "#059669", values: mOod },
      ],
      yLabel: "MSE (Lower Better)",
      formatY: (v) => fmtNum(v, 3),
    });

    let html = `
      <thead>
        <tr>
          <th>Ablation Variant</th>
          <th class="num">State</th>
          <th class="num">Seen Struct</th>
          <th class="num">Seen Exc</th>
          <th class="num">Unseen OOD</th>
        </tr>
      </thead>
      <tbody>
    `;
    rows.forEach((r, idx) => {
      const m = r.metrics_mean || r;
      const style = getOpStyle(r.operator, idx);
      html += `
        <tr class="${r.operator === "structural_episodic" ? "pareto-row" : ""}">
          <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
          <td class="num">${fmtBytes(r.state_bytes ?? m.state_bytes)}</td>
          <td class="num">${fmtNum(m.seen_structural_mse, 4)}</td>
          <td class="num">${fmtNum(m.seen_exception_mse, 4)}</td>
          <td class="num"><strong>${fmtNum(m.unseen_ood_mse, 4)}</strong></td>
        </tr>
      `;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // 5.2: True Shannon Cliff
  function renderShannonCliff(rows) {
    const svg = document.getElementById("chart-shannon-cliff");
    if (!rows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "Shannon cliff data pending")); }
      return;
    }

    const metric = state.chartOptions.shannonCliffMetric;
    const xVals = [...new Set(rows.map((r) => Number(r.x_value)))].sort((a, b) => a - b);
    let refSeries = null;
    if (metric === "info_retention_ratio") {
      refSeries = xVals.map((x) => ({ x, y: Math.min(1.0, x), label: "Shannon Ceiling min(1, B/H)" }));
    } else if (metric === "recoverable_bits") {
      const hMap = new Map();
      rows.forEach((r) => {
        const h = r.metrics_mean ? r.metrics_mean.source_entropy_bits : null;
        if (h !== null && h !== undefined) hMap.set(Number(r.x_value), Math.min(Number(h), Number(r.x_value) * Number(h)));
      });
      if (hMap.size) refSeries = [...hMap.entries()].map(([x, y]) => ({ x, y, label: "Shannon Bound min(B, H)" }));
    }

    const yLabels = {
      info_retention_ratio: "Information Retention I / H(X)",
      recoverable_bits: "Recoverable Bits",
      recall_acc: "Discrete Recall Accuracy",
    };

    renderLineChart("chart-shannon-cliff", "chart-shannon-cliff-legend", {
      rows,
      metricKey: metric,
      xLabel: "Shannon Budget Ratio B / H(X)",
      yLabel: yLabels[metric] || metric,
      referenceSeries: refSeries,
      verticalRefX: { x: 1.0, label: "Shannon Wall (B=H)" },
      yMaxForce: metric === "recoverable_bits" ? null : 1.05,
      formatY: (v) => (metric === "recoverable_bits" ? fmtNum(v, 1) : fmtPct(v)),
    });
  }

  // 5.3: Nonlinear Worlds (TTT-MLP + Episodic vs Baselines)
  function renderP5NonlinearWorlds(rows) {
    const svg = document.getElementById("chart-p5-nl");
    const table = document.getElementById("table-p5-nl");
    if (!rows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "Nonlinear world results pending")); }
      if (table) table.innerHTML = "";
      return;
    }

    const metric = state.chartOptions.p5NlMetric;
    const worldOrder = ["polynomial", "periodic", "linear_with_exceptions"];
    const found = [...new Set(rows.map((r) => String(r.x_value)))];
    const worlds = [...worldOrder.filter((w) => found.includes(w)), ...found.filter((w) => !worldOrder.includes(w))];
    const ops = [...new Set(rows.map((r) => r.operator))];

    const categories = worlds.map((w) => ({ key: w, label: formatLabel(w) }));
    const series = ops.map((op, idx) => {
      const style = getOpStyle(op, idx);
      const values = {};
      rows.filter((r) => r.operator === op).forEach((r) => {
        const m = r.metrics_mean || {}, s = r.metrics_std || {};
        const val = m[metric] ?? m.mse;
        if (val === undefined) return;
        values[String(r.x_value)] = {
          mean: Number(val),
          std: Number(s[metric] ?? 0),
          extraRows: [
            ["Unseen OOD", fmtNum(m.unseen_ood_mse, 4)],
            ["Unseen ID", fmtNum(m.unseen_id_mse, 4)],
            ["State Bytes", fmtBytes(r.state_bytes)],
          ],
        };
      });
      return { id: op, label: style.label, color: style.color, values };
    });

    renderGroupedBarChart("chart-p5-nl", "chart-p5-nl-legend", {
      categories,
      series,
      yLabel: `${formatLabel(metric)} (Lower Better)`,
      formatY: (v) => fmtNum(v, 2),
    });

    let html = `
      <thead><tr><th>Operator</th>${worlds.map((w) => `<th class="num">${formatLabel(w)}</th>`).join("")}<th class="num">State</th></tr></thead>
      <tbody>
    `;
    ops.forEach((op, idx) => {
      const style = getOpStyle(op, idx);
      const opRows = rows.filter((r) => r.operator === op);
      html += `<tr class="${op === "ttt_nonlinear_episodic" ? "pareto-row" : ""}"><td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>`;
      worlds.forEach((w) => {
        const r = opRows.find((x) => String(x.x_value) === w);
        const m = r && r.metrics_mean ? r.metrics_mean : {};
        html += `<td class="num">${fmtNum(m[metric] ?? m.mse, 4)}</td>`;
      });
      html += `<td class="num">${fmtBytes(opRows[0] && opRows[0].state_bytes)}</td></tr>`;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // 5.4: M8 Rule-Shift Plasticity
  function renderP5M8RuleShift(rows) {
    const svg = document.getElementById("chart-p5-m8");
    const table = document.getElementById("table-p5-m8");
    if (!rows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "M8 rule-shift results pending")); }
      if (table) table.innerHTML = "";
      return;
    }

    const metric = state.chartOptions.p5M8Metric;
    const worlds = [...new Set(rows.map((r) => String(r.x_value)))];
    const ops = [...new Set(rows.map((r) => r.operator))];

    const categories = worlds.map((w) => ({ key: w, label: formatLabel(w) }));
    const series = ops.map((op, idx) => {
      const style = getOpStyle(op, idx);
      const values = {};
      rows.filter((r) => r.operator === op).forEach((r) => {
        const m = r.metrics_mean || {}, s = r.metrics_std || {};
        const val = m[metric] ?? m.new_rule_ood_mse ?? m.unseen_ood_mse ?? m.mse;
        values[String(r.x_value)] = {
          mean: Number(val ?? 0),
          std: Number(s[metric] ?? 0),
          extraRows: [
            ["New Rule OOD", fmtNum(m.new_rule_ood_mse ?? m.unseen_ood_mse, 4)],
            ["New Rule ID", fmtNum(m.new_rule_id_mse ?? m.unseen_id_mse, 4)],
            ["State Bytes", fmtBytes(r.state_bytes)],
          ],
        };
      });
      return { id: op, label: style.label, color: style.color, values };
    });

    renderGroupedBarChart("chart-p5-m8", "chart-p5-m8-legend", {
      categories,
      series,
      yLabel: `${formatLabel(metric)} (Lower Better)`,
      formatY: (v) => fmtNum(v, 2),
    });

    let html = `
      <thead><tr><th>Operator</th>${worlds.map((w) => `<th class="num">${formatLabel(w)}</th>`).join("")}<th class="num">State</th></tr></thead>
      <tbody>
    `;
    ops.forEach((op, idx) => {
      const style = getOpStyle(op, idx);
      const opRows = rows.filter((r) => r.operator === op);
      html += `<tr><td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>`;
      worlds.forEach((w) => {
        const r = opRows.find((x) => String(x.x_value) === w);
        const m = r && r.metrics_mean ? r.metrics_mean : {};
        html += `<td class="num">${fmtNum(m[metric] ?? m.new_rule_ood_mse ?? m.mse, 4)}</td>`;
      });
      html += `<td class="num">${fmtBytes(opRows[0] && opRows[0].state_bytes)}</td></tr>`;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // 5.5: Amortized Compute Scaling (Query FLOPs vs History Length T)
  function renderP5AmortizedCompute(rows) {
    const svg = document.getElementById("chart-p5-amort");
    if (!rows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "Amortized compute results pending")); }
      return;
    }

    const metric = state.chartOptions.p5AmortMetric;
    // Normalize rows so read_flops_per_query works whether top-level or inside metrics_mean
    const normRows = rows.map((r) => {
      const m = Object.assign({}, r.metrics_mean || {});
      if (m.read_flops_per_query === undefined) {
        if (r.read_flops_per_query !== undefined) m.read_flops_per_query = r.read_flops_per_query;
        else if (r.query_flops !== undefined) m.read_flops_per_query = r.query_flops;
        else if (m.query_flops !== undefined) m.read_flops_per_query = m.query_flops;
        else if (m.read_flops !== undefined) m.read_flops_per_query = m.read_flops;
      }
      if (m.state_bytes === undefined && r.state_bytes !== undefined) m.state_bytes = r.state_bytes;
      return { ...r, metrics_mean: m };
    });

    const yLabels = {
      read_flops_per_query: "Query-Time FLOPs / Query",
      unseen_ood_mse: "Unseen OOD MSE",
      state_bytes: "State Footprint (Bytes)",
    };

    renderLineChart("chart-p5-amort", "chart-p5-amort-legend", {
      rows: normRows,
      metricKey: metric,
      xLabel: "History Length T (Number of Writes)",
      yLabel: yLabels[metric] || metric,
      formatY: (v) => (metric === "state_bytes" ? fmtBytes(v) : (metric === "unseen_ood_mse" ? fmtNum(v, 3) : fmtNum(v, 0))),
    });
  }

  // 5.6: Information Bottleneck Plane (I(H; M) vs I(M; Y))
  function renderP5InfoBottleneck(rows) {
    const svg = document.getElementById("chart-p5-ib");
    const table = document.getElementById("table-p5-ib");
    const filterEl = document.getElementById("p5-ib-world");
    const legendEl = document.getElementById("chart-p5-ib-legend");
    if (!svg) return;
    clearEl(svg);

    if (!rows.length) {
      svg.appendChild(el("text", { x: 280, y: 150, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "Information Bottleneck results pending"));
      if (table) table.innerHTML = "";
      return;
    }

    // Build dynamic world/task filter pills if multiple worlds exist
    const worlds = [...new Set(rows.map((r) => String(r.world || r.task || r.x_value || "default")))];
    if (filterEl && worlds.length > 1) {
      const current = state.chartOptions.p5IbWorld;
      const desiredVals = ["all", ...worlds];
      const existingVals = [...filterEl.querySelectorAll(".seg-btn")].map((b) => b.dataset.val);
      if (JSON.stringify(desiredVals) !== JSON.stringify(existingVals)) {
        filterEl.innerHTML = desiredVals
          .map((v) => `<button type="button" class="seg-btn${v === current ? " active" : ""}" data-val="${v}">${v === "all" ? "All" : formatLabel(v)}</button>`)
          .join("");
      }
    }

    const filtered = state.chartOptions.p5IbWorld === "all"
      ? rows
      : rows.filter((r) => String(r.world || r.task || r.x_value || "default") === state.chartOptions.p5IbWorld);

    const pts = filtered.map((r, idx) => {
      const m = r.metrics_mean || r;
      const ih = Number(m.ib_history_bits ?? r.ib_history_bits ?? 0);
      const ip = Number(m.ib_predictive_bits ?? r.ib_predictive_bits ?? 0);
      const sb = Number(r.state_bits ?? m.state_bits ?? (r.state_bytes ? r.state_bytes * 8 : 0));
      const ood = Number(m.unseen_ood_mse ?? r.unseen_ood_mse ?? NaN);
      const ratio = Number(m.ib_compression_ratio ?? r.ib_compression_ratio ?? (ih > 1e-6 ? ip / ih : 0));
      return {
        operator: r.operator,
        world: String(r.world || r.task || r.x_value || ""),
        ih, ip, sb, ood, ratio, idx,
        style: getOpStyle(r.operator, idx),
      };
    }).filter((p) => Number.isFinite(p.ih) && Number.isFinite(p.ip));

    if (legendEl) {
      legendEl.innerHTML = `
        <span class="legend-pill" style="cursor:default;">X: History Memorization I(H; M)</span>
        <span class="legend-pill" style="cursor:default;">Y: Predictive Generalization I(M; Y)</span>
        <span class="legend-pill" style="cursor:default;">↖ Upper-Left = Optimal Compression</span>
      `;
    }

    const W = 600, H = 310;
    const m = { t: 20, r: 26, b: 46, l: 58 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;

    const maxX = Math.max(1, ...pts.map((p) => p.ih)) * 1.12;
    const maxY = Math.max(1, ...pts.map((p) => p.ip)) * 1.12;
    const xTicks = niceTicks(0, maxX, 5);
    const yTicks = niceTicks(0, maxY, 5);
    const xHi = xTicks[xTicks.length - 1], yHi = yTicks[yTicks.length - 1];
    const mapX = (v) => m.l + (v / Math.max(1e-9, xHi)) * pw;
    const mapY = (v) => m.t + ph - (v / Math.max(1e-9, yHi)) * ph;

    for (const yt of yTicks) {
      const y = mapY(yt);
      svg.appendChild(el("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x: m.l - 8, y: y + 3.5, "text-anchor": "end", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, fmtNum(yt, 1)));
    }
    for (const xt of xTicks) {
      const x = mapX(xt);
      svg.appendChild(el("line", { x1: x, y1: m.t, x2: x, y2: H - m.b, stroke: "var(--grid-line)" }));
      svg.appendChild(el("text", { x, y: H - m.b + 16, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 10.5, class: "mono" }, fmtNum(xt, 1)));
    }

    // Diagonal reference I(M;Y) = I(H;M)
    const diagMax = Math.min(xHi, yHi);
    svg.appendChild(el("line", {
      x1: mapX(0), y1: mapY(0), x2: mapX(diagMax), y2: mapY(diagMax),
      stroke: "var(--border-strong)", "stroke-dasharray": "5,4", "stroke-width": 1.4,
    }));

    svg.appendChild(el("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b, stroke: "var(--axis-line)", "stroke-width": 1.3 }));
    svg.appendChild(el("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5 }, "History Mutual Information Proxy I(H; M) [bits]"));
    svg.appendChild(el("text", {
      x: 15, y: m.t + ph / 2, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11.5,
      transform: `rotate(-90 15 ${m.t + ph / 2})`,
    }, "Predictive Sufficiency I(M; Y) [bits]"));

    const maxBits = Math.max(1, ...pts.map((p) => p.sb));
    pts.forEach((p) => {
      const cx = mapX(p.ih), cy = mapY(p.ip);
      const r = 5 + 5 * Math.sqrt(Math.max(0, p.sb) / maxBits);
      const circle = el("circle", {
        cx, cy, r, fill: p.style.color, "fill-opacity": 0.82,
        stroke: "var(--surface)", "stroke-width": 1.6, style: "cursor:pointer",
      });
      circle.addEventListener("mouseenter", (evt) => {
        const rowsTip = [
          ["World", formatLabel(p.world || "M4")],
          ["I(H; M) Seen Bits", fmtNum(p.ih, 2)],
          ["I(M; Y) Pred Bits", fmtNum(p.ip, 2)],
          ["Ratio I(M;Y)/I(H;M)", fmtNum(p.ratio, 3)],
          ["State Bytes", fmtBytes(p.sb / 8)],
        ];
        if (Number.isFinite(p.ood)) rowsTip.push(["Unseen OOD MSE", fmtNum(p.ood, 4)]);
        showTooltip(evt, p.style.label, p.style.color, rowsTip);
      });
      circle.addEventListener("mousemove", moveTooltip);
      circle.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(circle);

      const shortName = p.style.label.replace(/\s*\([^)]*\)/g, "");
      const anchor = cx > W - m.r - 95 ? "end" : "start";
      svg.appendChild(el("text", {
        x: cx + (anchor === "end" ? -r - 4 : r + 4), y: cy + 3.5, "text-anchor": anchor,
        fill: "var(--ink)", "font-size": 9.8, "font-weight": 600,
      }, shortName));
    });

    if (table) {
      let html = `
        <thead><tr><th>Operator</th><th>World</th><th class="num">I(H;M)</th><th class="num">I(M;Y)</th><th class="num">Ratio</th><th class="num">OOD MSE</th></tr></thead>
        <tbody>
      `;
      pts.slice(0, 14).forEach((p) => {
        html += `
          <tr>
            <td><span class="op-dot" style="background:${p.style.color}"></span>${p.style.label}</td>
            <td>${formatLabel(p.world || "M4")}</td>
            <td class="num">${fmtNum(p.ih, 1)}</td>
            <td class="num"><strong>${fmtNum(p.ip, 1)}</strong></td>
            <td class="num">${fmtNum(p.ratio, 3)}</td>
            <td class="num">${fmtNum(p.ood, 4)}</td>
          </tr>
        `;
      });
      html += "</tbody>";
      table.innerHTML = html;
    }
  }

  // 5.7: M6 Compositional (1-Hop vs 2-Hop)
  function renderP5M6Compositional(rows) {
    const svg = document.getElementById("chart-p5-m6");
    const table = document.getElementById("table-p5-m6");
    if (!rows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 140, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "M6 compositional results pending")); }
      if (table) table.innerHTML = "";
      return;
    }

    const mode = state.chartOptions.p5M6Metric;
    const k1 = mode === "acc" ? "one_hop_acc" : "one_hop_mse";
    const k2 = mode === "acc" ? "two_hop_acc" : "two_hop_mse";
    const ops = [...new Set(rows.map((r) => r.operator))];
    const categories = ops.map((op) => ({ key: op, label: getOpStyle(op).label.replace(/\s*\([^)]*\)/g, "") }));

    const v1 = {}, v2 = {};
    rows.forEach((r) => {
      const m = r.metrics_mean || r, s = r.metrics_std || {};
      const ex = [["State", fmtBytes(r.state_bytes)]];
      v1[r.operator] = { mean: Number(m[k1] ?? 0), std: Number(s[k1] ?? 0), extraRows: ex };
      v2[r.operator] = { mean: Number(m[k2] ?? 0), std: Number(s[k2] ?? 0), extraRows: ex };
    });

    renderGroupedBarChart("chart-p5-m6", "chart-p5-m6-legend", {
      categories,
      series: [
        { id: "one_hop", label: "1-Hop Recall (A→B, B→C)", color: "#0f766e", values: v1 },
        { id: "two_hop", label: "2-Hop Composition (A→C)", color: "#7c3aed", values: v2 },
      ],
      yLabel: mode === "acc" ? "Recall Accuracy" : "MSE Error",
      formatY: mode === "acc" ? fmtPct : (v) => fmtNum(v, 3),
    });

    let html = `
      <thead><tr><th>Operator</th><th class="num">1-Hop Acc</th><th class="num">2-Hop Acc</th><th class="num">2-Hop MSE</th><th class="num">State</th></tr></thead>
      <tbody>
    `;
    rows.forEach((r, idx) => {
      const m = r.metrics_mean || r;
      const style = getOpStyle(r.operator, idx);
      html += `
        <tr>
          <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
          <td class="num">${fmtPct(m.one_hop_acc)}</td>
          <td class="num"><strong>${fmtPct(m.two_hop_acc)}</strong></td>
          <td class="num">${fmtNum(m.two_hop_mse, 4)}</td>
          <td class="num">${fmtBytes(r.state_bytes)}</td>
        </tr>
      `;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // 5.8: M5 Track 2 Position-Blind vs Timestamped Control
  function renderP5M5Timestamped(blindRows, tsRows) {
    const svg = document.getElementById("chart-p5-m5t");
    const table = document.getElementById("table-p5-m5t");
    if (!tsRows.length) {
      if (svg) { clearEl(svg); svg.appendChild(el("text", { x: 280, y: 140, "text-anchor": "middle", fill: "var(--ink-subtle)", "font-size": 12.5 }, "M5 timestamped control pending")); }
      if (table) table.innerHTML = "";
      return;
    }

    const metric = state.chartOptions.p5M5tMetric;
    const isAcc = metric.includes("acc");
    const ops = [...new Set([...blindRows.map((r) => r.operator), ...tsRows.map((r) => r.operator)])];
    const categories = ops.map((op) => ({ key: op, label: getOpStyle(op).label.replace(/\s*\([^)]*\)/g, "") }));

    const vBlind = {}, vTs = {};
    ops.forEach((op) => {
      const rb = blindRows.find((r) => r.operator === op);
      const rt = tsRows.find((r) => r.operator === op);
      if (rb && rb.track2_mean) {
        vBlind[op] = {
          mean: Number(rb.track2_mean[metric] ?? 0),
          std: Number((rb.track2_std && rb.track2_std[metric]) ?? 0),
          extraRows: [["Active Params", Number(rb.active_param_count ?? rb.param_count ?? 0).toLocaleString()]],
        };
      }
      if (rt && rt.track2_mean) {
        vTs[op] = {
          mean: Number(rt.track2_mean[metric] ?? 0),
          std: Number((rt.track2_std && rt.track2_std[metric]) ?? 0),
          extraRows: [["Active Params", Number(rt.active_param_count ?? rt.param_count ?? 0).toLocaleString()]],
        };
      }
    });

    renderGroupedBarChart("chart-p5-m5t", "chart-p5-m5t-legend", {
      categories,
      series: [
        { id: "blind", label: "Position-Blind (No Timestamps)", color: "#d97706", values: vBlind },
        { id: "timestamped", label: "Timestamped Control (+t/T)", color: "#059669", values: vTs },
      ],
      yLabel: formatLabel(metric),
      formatY: isAcc ? fmtPct : (v) => fmtNum(v, 3),
    });

    let html = `
      <thead><tr><th>Operator</th><th class="num">Active Params</th><th class="num">Pos-Blind</th><th class="num">Timestamped</th><th class="num">&Delta; Gain</th></tr></thead>
      <tbody>
    `;
    ops.forEach((op, idx) => {
      const style = getOpStyle(op, idx);
      const rb = blindRows.find((r) => r.operator === op);
      const rt = tsRows.find((r) => r.operator === op);
      const vb = rb && rb.track2_mean ? Number(rb.track2_mean[metric]) : NaN;
      const vt = rt && rt.track2_mean ? Number(rt.track2_mean[metric]) : NaN;
      const delta = vt - vb;
      const params = (rt && (rt.active_param_count ?? rt.param_count)) || (rb && (rb.active_param_count ?? rb.param_count)) || 0;
      const fmt = isAcc ? fmtPct : (v) => fmtNum(v, 4);
      html += `
        <tr>
          <td><span class="op-dot" style="background:${style.color}"></span>${style.label}</td>
          <td class="num">${Number(params).toLocaleString()}</td>
          <td class="num">${fmt(vb)}</td>
          <td class="num"><strong>${fmt(vt)}</strong></td>
          <td class="num">${Number.isFinite(delta) ? `${delta >= 0 ? "+" : ""}${fmt(delta)}` : "—"}</td>
        </tr>
      `;
    });
    html += "</tbody>";
    table.innerHTML = html;
  }

  // =========================================================================
  // DATA LOADING & STATUS POLLING
  // =========================================================================
  async function loadResults() {
    const pill = document.getElementById("results-status-pill");
    const statusText = document.getElementById("results-status-text");
    const footerMeta = document.getElementById("footer-meta");

    try {
      const res = await fetch("/api/results", { cache: "no-store" });
      const payload = await res.json();
      if (payload.status === "ready" && payload.data) {
        state.results = payload.data;
        pill.className = "status-pill status-ready";
        const rt = payload.data.meta && payload.data.meta.runtime_seconds !== undefined
          ? ` · ${Number(payload.data.meta.runtime_seconds).toFixed(1)}s`
          : "";
        statusText.textContent = `Results Ready${rt}`;
        if (footerMeta && payload.data.meta) {
          footerMeta.textContent = `PyTorch ${payload.data.meta.torch_version || ""} · Python ${payload.data.meta.python_version || ""}`;
        }
      } else {
        state.results = null;
        pill.className = "status-pill status-pending";
        statusText.textContent = "Awaiting Benchmark Run";
      }
    } catch (err) {
      state.results = null;
      pill.className = "status-pill status-pending";
      statusText.textContent = "API Offline";
    }

    renderTheoryTab(state.results);
    renderPhase03Tab(state.results);
    renderPhase04Tab(state.results);
    renderPhase05Tab(state.results);
  }

  // =========================================================================
  // NAVIGATION, CONTROLS & BOOTSTRAP
  // =========================================================================
  function initNavigation() {
    const tabBtns = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        state.activeTab = target;
        tabBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        panels.forEach((p) => p.classList.toggle("active", p.id === target));
      });
    });

    const themeBtn = document.getElementById("theme-toggle");
    themeBtn.addEventListener("click", () => {
      const html = document.documentElement;
      const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
      html.setAttribute("data-theme", next);
      themeBtn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    });

    document.getElementById("refresh-btn").addEventListener("click", () => { loadResults(); });

    // Phase 03 & 04 controls
    wireSegmented("m1-cap-metric", (v) => { state.chartOptions.m1CapMetric = v; renderPhase03Tab(state.results); });
    wireSegmented("m1-corr-metric", (v) => { state.chartOptions.m1CorrMetric = v; renderPhase03Tab(state.results); });
    wireSegmented("m5-edit-metric", (v) => { state.chartOptions.m5Metric = v; renderPhase03Tab(state.results); });
    wireSegmented("m3-metric", (v) => { state.chartOptions.m3Metric = v; renderPhase03Tab(state.results); });
    wireSegmented("m2-metric", (v) => { state.chartOptions.m2Metric = v; renderPhase03Tab(state.results); });
    wireSegmented("m7-slice", (v) => { state.chartOptions.m7Slice = v; renderPhase03Tab(state.results); });
    wireSegmented("t2-task", (v) => { state.chartOptions.t2Task = v; renderPhase03Tab(state.results); });

    wireSegmented("pareto-mode", (v) => {
      state.chartOptions.paretoMode = v;
      state.chartOptions.paretoYScale = v === "pareto_m4" ? "log" : "linear";
      setSegmentedActive("pareto-yscale", state.chartOptions.paretoYScale);
      renderPhase04Tab(state.results);
    });
    wireSegmented("pareto-yscale", (v) => { state.chartOptions.paretoYScale = v; renderPhase04Tab(state.results); });
    wireSegmented("world-metric", (v) => { state.chartOptions.worldMetric = v; renderPhase04Tab(state.results); });

    // Phase 05 controls
    wireSegmented("shannon-cliff-metric", (v) => { state.chartOptions.shannonCliffMetric = v; renderPhase05Tab(state.results); });
    wireSegmented("p5-nl-metric", (v) => { state.chartOptions.p5NlMetric = v; renderPhase05Tab(state.results); });
    wireSegmented("p5-m8-metric", (v) => { state.chartOptions.p5M8Metric = v; renderPhase05Tab(state.results); });
    wireSegmented("p5-amort-metric", (v) => { state.chartOptions.p5AmortMetric = v; renderPhase05Tab(state.results); });
    wireSegmented("p5-ib-world", (v) => { state.chartOptions.p5IbWorld = v; renderPhase05Tab(state.results); });
    wireSegmented("p5-m6-metric", (v) => { state.chartOptions.p5M6Metric = v; renderPhase05Tab(state.results); });
    wireSegmented("p5-m5t-metric", (v) => { state.chartOptions.p5M5tMetric = v; renderPhase05Tab(state.results); });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initMathLabs();
    loadResults();
  });
})();
