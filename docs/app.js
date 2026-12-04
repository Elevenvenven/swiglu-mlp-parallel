/* Team 01 — Interactive SwiGLU MLP Inference Explorer
 * All benchmark data in MEASURED_DATA comes verbatim from results/baseline_*.csv.
 * Analytical Roofline & pipeline models follow course lecture specs for Miyabi-G Arm Grace.
 */

// =============================================================================
// 1. REAL MEASURED MIYABI-G CSV DATA (verbatim from results/*.csv)
// =============================================================================
const TOKENS_LIST = [1, 2, 4, 8, 16, 32, 64, 128];

const MEASURED_SERIES = {
  mg0030_nvc: {
    label: "mg0030 / nvc++ 25.9",
    color: "#0f8a65",
    ms: [4.8957, 8.3678, 16.4051, 31.3678, 61.8493, 122.8716, 245.2493, 495.2538],
    gf: [14.14, 16.54, 16.87, 17.65, 17.90, 18.02, 18.06, 17.89],
    chk: ["-0.872277786", "-1.94138731", "2.98228057", "7.56724183", "23.8034274", "19.66018", "30.5747176", "29.6410379"],
  },
  mg0039_nvc: {
    label: "mg0039 / nvc++ 25.9",
    color: "#c0392b",
    ms: [4.0100, 7.9650, 15.7767, 31.2482, 62.3035, 123.6688, 247.2446, 494.2479],
    gf: [17.26, 17.38, 17.55, 17.72, 17.77, 17.91, 17.91, 17.92],
    chk: ["-0.872277786", "-1.94138731", "2.98228057", "7.56724183", "23.8034274", "19.66018", "30.5747176", "29.6410379"],
  },
  mg0044_nvc: {
    label: "mg0044 / nvc++ 25.9",
    color: "#7d3c98",
    ms: [4.7327, 8.4473, 16.3723, 31.4824, 62.4974, 124.0268, 249.6495, 495.4297],
    gf: [14.62, 16.39, 16.91, 17.59, 17.72, 17.86, 17.74, 17.88],
    chk: ["-0.872277786", "-1.94138731", "2.98228057", "7.56724183", "23.8034274", "19.66018", "30.5747176", "29.6410379"],
  },
  mg0028_gpp: {
    label: "mg0028 / g++ 11.4.1",
    color: "#d35400",
    ms: [17.7037, 35.4184, 70.8422, 141.6625, 283.3169, 566.7502, 1133.3232, 2267.1768],
    gf: [3.91, 3.91, 3.91, 3.91, 3.91, 3.91, 3.91, 3.91],
    chk: ["-0.872277278", "-1.941396", "2.98225596", "7.56723209", "23.803422", "19.6602073", "30.5747061", "29.6410625"],
  },
  mac_clang: {
    label: "MacBookAir-2 / clang++",
    color: "#1d5fd1",
    ms: [22.5241, 45.3509, 90.5975, 180.4480, 361.6402, 724.5039, 1466.5236, 2925.5630],
    gf: [3.07, 3.05, 3.06, 3.07, 3.06, 3.06, 3.02, 3.03],
    chk: ["-0.872277249", "-1.9413961", "2.98225598", "7.56723206", "23.8034219", "19.6602075", "30.5747059", "29.6410633"],
  },
};

// =============================================================================
// 2. I18N (EN / 中文)
// =============================================================================
const I18N = {
  en: {
    brandTitle: "SwiGLU MLP Inference · Miyabi-G",
    navLab: "1. Live SwiGLU",
    navRoof: "2. Decode vs Prefill",
    navMeas: "3. Miyabi-G Data",
    navPipe: "4. SIMD & ILP",
    navRoad: "5. Roadmap",
    heroKicker: "UTokyo Parallel & Distributed Programming 2026 · Team 01 (Yi Shi, Reo Itoh)",
    heroTitle: "Parallel SwiGLU MLP Inference on Miyabi-G (Arm Grace)",
    heroSub: "An interactive explorer for our TinyLlama-1.1B SwiGLU feed-forward layer project: inspect live SiLU gate activations, drag batch size T across the Decode (memory-bound) → Prefill (compute-bound) Roofline transition, compare real Miyabi-G compute-node baselines, and visualize Arm Neoverse V2 SIMD + ILP execution ports.",
    kpi1Label: "Target Layer (TinyLlama-1.1B)",
    kpi2Label: "Measured 1-Core (nvc++ 25.9)",
    kpi3Label: "Compiler Gap (g++ 11.4.1)",
    kpi4Label: "Grace 72-Core Ceiling",
    sec1Title: "Live SwiGLU Forward Pass, SiLU Sparsity & Weight-Reuse Simulator",
    sec1Desc: "Instead of opaque numbers, see what a SwiGLU layer actually computes on tokens — how SiLU(gate) suppresses negative channels, why our fused baseline avoids huge intermediate arrays, and why moving the token loop inside unlocks 16× weight reuse.",
    busTitle: "DRAM → Cache → 72-Core Traffic Animation (T = 16 tokens)",
    promptLabel: "Input Tokens (space-separated, up to 8)",
    stageLabel: "Inspect Activation Tensor",
    threshLabel: "Near-Zero Sparsity Threshold |h| < τ",
    sparsityLabel: "Suppressed Channels",
    negGateLabel: "Negative Gate Fraction",
    xcheckHead: "Exact C++ / Python Cross-Check (in Browser):",
    xcheckDesc: "Runs the exact xorshift32 FP32 fused baseline vs. FP64 unfused reference from code/swiglu_ref.cpp on T=4, H=8, I=8.",
    xcheckBtn: "Run Live FP32 vs FP64 Self-Check",
    sec2Title: "Decode (T = 1) vs. Prefill (T = 64) — Interactive Roofline Explorer",
    sec2Desc: "The same SwiGLU layer plays two completely different hardware roles during LLM inference: token-by-token Decode is pinned to the memory wall (512 GB/s), whereas batched Prefill climbs past the ridge point (T ≈ 29) into the 7.14 TFLOPS compute roof.",
    tokensLabel: "Batch Size (Tokens T)",
    loopLabel: "Loop Order / Weight Reuse",
    precLabel: "Weight Storage Precision (Bandwidth Relief for Decode)",
    hwLabel: "Compare Hardware Ceilings",
    regimeLabel: "72-Core Regime",
    aiLabel: "Arithmetic Intensity",
    ceilLabel: "Grace 72c Roof",
    minTimeLabel: "Theoretical Floor",
    sec3Title: "Measured Single-Thread Baseline Results (4 Compute Nodes)",
    sec3Desc: "Every number below is loaded directly from our verified Miyabi-G CSV runs (20 repeats, median wall-clock time, TinyLlama-1.1B dimensions H=2048, I=5632). Hover over points for exact latency, GFLOP/s, and cross-node checksums.",
    sec4Title: "Inside 1 Grace Core: Why nvc++ Beats g++ by 4.5× & How ILP Unlocks Peak",
    sec4Desc: "Arm Neoverse V2 has 4 FP/SIMD execution ports (V0–V3), 128-bit NEON/SVE vectors (4 floats), and a 4-cycle FMA latency (peak = 32 FLOP/cycle/core). Click each mode to inspect port occupancy and why independent FMA chains are essential.",
    sec5Title: "Execution Roadmap & Course AI Policy Disclosure",
    aiTitle: "AI Use Disclosure (Following Course Policy):",
    aiBody: "AI assisted with initial serial baseline scaffolding, plotting/visualization scripts, this interactive web demo, and slide outlining. All benchmark measurements shown in Section 3 are real Miyabi-G compute-node runs verified against our FP64 reference and external Python cross-check. No parallelized, vectorized, or optimized C++ code has been generated by AI — all upcoming OpenMP, SIMD, ILP, and GPU kernels will be written and measured by team members.",
  },
  zh: {
    brandTitle: "SwiGLU MLP 推理解剖 · Miyabi-G",
    navLab: "1. 实时 SwiGLU",
    navRoof: "2. 吐字 vs 读题",
    navMeas: "3. Miyabi-G 实测",
    navPipe: "4. SIMD 与 ILP",
    navRoad: "5. 路线图",
    heroKicker: "东京大学 并行与分布式编程 2026 · Team 01（石佚, 伊藤麗生）",
    heroTitle: "Miyabi-G (Arm Grace) 上的 SwiGLU MLP 推理并行化演示",
    heroSub: "把干巴巴的矩阵乘基准变成可交互的硬件实验台：实时观察每个词的 SiLU 门控激活与稀疏性、拖动词数 T 亲眼看 Decode（内存墙）如何跨过拐点进入 Prefill（算力墙）、查看 Miyabi-G 真实计算节点数据，并解剖 Grace 单核 4 端口流水线。",
    kpi1Label: "目标层规模 (TinyLlama-1.1B)",
    kpi2Label: "实测单核 (nvc++ 25.9)",
    kpi3Label: "编译器差距 (g++ 11.4.1)",
    kpi4Label: "Grace 72 核硬件天花板",
    sec1Title: "实时 SwiGLU 前向传播、SiLU 稀疏性与权重复用动画",
    sec1Desc: "输入任意英文词，实时计算 SwiGLU 四阶段激活热力图，直观看到 SiLU 门控如何压制负通道，并在下方动画对比“逐词重复搬运 2.21 GB”与“权重复用只搬 138.4 MB”。",
    busTitle: "主存 DRAM → 缓存 → 72 核数据流动画（T = 16 个词）",
    promptLabel: "输入词序列（空格分隔，最多 8 个词）",
    stageLabel: "查看各阶段激活张量",
    threshLabel: "近零稀疏阈值 |h| < τ",
    sparsityLabel: "被压制的近零通道占比",
    negGateLabel: "负门控通道比例",
    xcheckHead: "浏览器内实时复现 C++ 正确性校验：",
    xcheckDesc: "运行与 code/swiglu_ref.cpp 完全一致的 xorshift32 FP32 融合版 vs FP64 非融合参考版（T=4, H=8, I=8）。",
    xcheckBtn: "运行实时 FP32 vs FP64 自检",
    sec2Title: "吐字 Decode (T=1) vs 读题 Prefill (T=64) — 交互式 Roofline 模型",
    sec2Desc: "同一个 SwiGLU 层在大模型推理里扮演两种截然不同的角色：逐词吐字（T=1）被死死锁在 512 GB/s 内存墙，靠 INT8 权重压缩破局；批量读题（T≥32）跨过拐点进入 7.14 TFLOPS 算力墙，靠 OpenMP + SIMD + ILP 破局。",
    tokensLabel: "批大小（词数 T）",
    loopLabel: "循环顺序 / 权重复用策略",
    precLabel: "权重存储精度（打破 Decode 内存墙的钥匙）",
    hwLabel: "叠加对比不同硬件天花板",
    regimeLabel: "72 核当前瓶颈",
    aiLabel: "算术强度 AI",
    ceilLabel: "Grace 72 核上限",
    minTimeLabel: "理论最短耗时",
    sec3Title: "Miyabi-G 单线程实测数据（4 台计算节点原始 CSV）",
    sec3Desc: "下方全部数据直接来自 Miyabi-G 实测 CSV（重复 20 次取中位数，TinyLlama-1.1B 维度 2048×5632）。鼠标悬停可看精确毫秒数、GFLOP/s 和跨节点 checksum。",
    sec4Title: "深入 Grace 单核流水线：为何 nvc++ 快 4.5 倍，以及 ILP 如何吃满 4 端口",
    sec4Desc: "Arm Neoverse V2 单核有 4 个 FP/SIMD 执行端口（V0–V3）、128-bit 向量（4 float）和 4 周期 FMA 延迟（单核峰值 32 FLOP/cycle）。切换下方 3 种模式看每周期端口占用。",
    sec5Title: "开发路线图与课程 AI 使用透明声明",
    aiTitle: "AI 使用声明（严格遵守课程规范）：",
    aiBody: "AI 仅辅助完成了初期单线程串行脚手架、绘图与本交互式演示网页、以及 PPT 大纲草拟。第 3 节全部数据均为 Miyabi-G 计算节点真实测量并通过 FP64 与独立 Python 校验。所有后续 OpenMP、SIMD、ILP 与 GPU 并行优化代码均将由小组成员亲手编写并实测。",
  },
};

let currentLang = "en";
function applyLang(lang) {
  currentLang = lang;
  const dict = I18N[lang];
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (dict[k]) el.textContent = dict[k];
  });
  updateRoofline();
  renderPipeline();
}

// =============================================================================
// 3. EXACT XORSHIFT32 + FP32 / FP64 SWIGLU PORT (matches code/swiglu_ref.cpp)
// =============================================================================
function f32(v) { return Math.fround(v); }

class Xorshift32 {
  constructor(seed) {
    this.s = (seed ? seed : 0x9e3779b9) >>> 0;
  }
  next() {
    let s = this.s >>> 0;
    s = (s ^ ((s << 13) >>> 0)) >>> 0;
    s = (s ^ (s >>> 17)) >>> 0;
    s = (s ^ ((s << 5) >>> 0)) >>> 0;
    this.s = s >>> 0;
    return this.s;
  }
  uniform() {
    return f32(f32((this.next() >>> 8) / 8388608.0) - 1.0);
  }
}

function runExactSelfCheck(T = 4, H = 8, I = 8, seed = 1) {
  const rngW = new Xorshift32(seed);
  const wGate = new Float32Array(I * H);
  const wUp = new Float32Array(I * H);
  const wDown = new Float32Array(H * I);
  for (let i = 0; i < wGate.length; i++) wGate[i] = f32(rngW.uniform() * 0.04);
  for (let i = 0; i < wUp.length; i++) wUp[i] = f32(rngW.uniform() * 0.04);
  for (let i = 0; i < wDown.length; i++) wDown[i] = f32(rngW.uniform() * 0.04);

  const rngX = new Xorshift32(seed + 1);
  const x = new Float32Array(T * H);
  for (let i = 0; i < x.length; i++) x[i] = f32(rngX.uniform() * 0.5);

  // FP32 fused serial (matches code/swiglu_serial.cpp)
  const out32 = new Float32Array(T * H);
  const h32 = new Float32Array(I);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < I; i++) {
      let g = f32(0), u = f32(0);
      for (let k = 0; k < H; k++) {
        const xk = x[t * H + k];
        g = f32(g + f32(wGate[i * H + k] * xk));
        u = f32(u + f32(wUp[i * H + k] * xk));
      }
      const silu = f32(g / f32(1.0 + f32(Math.exp(-g))));
      h32[i] = f32(silu * u);
    }
    for (let r = 0; r < H; r++) {
      let acc = f32(0);
      for (let i = 0; i < I; i++) acc = f32(acc + f32(wDown[r * I + i] * h32[i]));
      out32[t * H + r] = acc;
    }
  }

  // FP64 unfused reference (matches code/swiglu_ref.cpp)
  const out64 = new Float64Array(T * H);
  const gate64 = new Float64Array(I), up64 = new Float64Array(I), h64 = new Float64Array(I);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < I; i++) {
      let g = 0, u = 0;
      for (let k = 0; k < H; k++) {
        const xk = x[t * H + k];
        g += wGate[i * H + k] * xk;
        u += wUp[i * H + k] * xk;
      }
      gate64[i] = g; up64[i] = u;
    }
    for (let i = 0; i < I; i++) {
      const g = gate64[i];
      h64[i] = (g / (1.0 + Math.exp(-g))) * up64[i];
    }
    for (let r = 0; r < H; r++) {
      let acc = 0;
      for (let i = 0; i < I; i++) acc += wDown[r * I + i] * h64[i];
      out64[t * H + r] = acc;
    }
  }

  let maxAbs = 0, maxRel = 0, sumDiff = 0, checksum = 0, absSum = 0;
  for (let i = 0; i < out32.length; i++) {
    const a = out32[i], b = out64[i];
    const d = Math.abs(a - b);
    if (d > maxAbs) maxAbs = d;
    const rel = d / Math.max(1.0, Math.abs(b));
    if (rel > maxRel) maxRel = rel;
    sumDiff += d;
    checksum += a;
    absSum += Math.abs(a);
  }
  return { maxAbs, maxRel, meanAbs: sumDiff / out32.length, checksum, absSum, pass: maxAbs <= 2e-3 && maxRel <= 1e-5 };
}

// =============================================================================
// 4. SECTION 1: LIVE SWIGLU ACTIVATION HEATMAP + MEMORY BUS ANIMATOR
// =============================================================================
let activeStage = "h";
let sparsityThresh = 0.05;

function hashToken(word) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < word.length; i++) {
    h ^= word.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 1;
}

function computeVisualSwiGLU(tokens) {
  // Visual scaled layer: H=16, I=44 (same 2.75x TinyLlama expansion ratio!)
  const H = 16, I = 44;
  const rngW = new Xorshift32(42);
  const Wg = Array.from({ length: I * H }, () => rngW.uniform() * 0.65);
  const Wu = Array.from({ length: I * H }, () => rngW.uniform() * 0.65);
  const Wd = Array.from({ length: H * I }, () => rngW.uniform() * 0.45);

  const gate = [], silu = [], hArr = [], out = [];
  for (const tok of tokens) {
    const trng = new Xorshift32(hashToken(tok.toLowerCase()));
    const x = Array.from({ length: H }, () => trng.uniform() * 0.9);
    const gRow = [], sRow = [], hRow = [], oRow = [];
    for (let i = 0; i < I; i++) {
      let g = 0, u = 0;
      for (let k = 0; k < H; k++) {
        g += Wg[i * H + k] * x[k];
        u += Wu[i * H + k] * x[k];
      }
      const s = g / (1.0 + Math.exp(-g));
      gRow.push(g);
      sRow.push(s);
      hRow.push(s * u);
    }
    for (let r = 0; r < H; r++) {
      let acc = 0;
      for (let i = 0; i < I; i++) acc += Wd[r * I + i] * hRow[i];
      oRow.push(acc);
    }
    gate.push(gRow); silu.push(sRow); hArr.push(hRow); out.push(oRow);
  }
  return { gate, silu, h: hArr, out };
}

function valueToColor(val, maxAbs, muted) {
  if (muted) return "#eef2f8";
  const t = Math.max(-1, Math.min(1, val / (maxAbs || 1)));
  if (t >= 0) {
    const r = Math.round(255 - t * (255 - 15));
    const g = Math.round(255 - t * (255 - 138));
    const b = Math.round(255 - t * (255 - 101));
    return `rgb(${r},${g},${b})`;
  } else {
    const u = -t;
    const r = Math.round(255 - u * (255 - 192));
    const g = Math.round(255 - u * (255 - 57));
    const b = Math.round(255 - u * (255 - 43));
    return `rgb(${r},${g},${b})`;
  }
}

function renderHeatmap() {
  const raw = document.getElementById("tokenInput").value.trim();
  const tokens = (raw ? raw.split(/\s+/) : ["SwiGLU"]).slice(0, 8);
  const res = computeVisualSwiGLU(tokens);
  const mat = res[activeStage];

  // Compute sparsity on h & negative gate fraction
  let totalH = 0, smallH = 0, negG = 0;
  for (let t = 0; t < res.h.length; t++) {
    for (let i = 0; i < res.h[t].length; i++) {
      totalH++;
      if (Math.abs(res.h[t][i]) < sparsityThresh) smallH++;
      if (res.gate[t][i] < 0) negG++;
    }
  }
  document.getElementById("sparsityPct").textContent = `${((smallH / totalH) * 100).toFixed(1)}%`;
  document.getElementById("negGatePct").textContent = `${((negG / totalH) * 100).toFixed(1)}%`;

  const canvas = document.getElementById("heatmapCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const rows = mat.length;
  const cols = mat[0].length;
  let maxAbs = 0.001;
  for (const row of mat) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));

  const padL = 104, padR = 20, padT = 38, padB = 40;
  const cw = (W - padL - padR) / cols;
  const ch = Math.min(30, (H - padT - padB) / Math.max(1, rows));
  const totalGridH = ch * rows;
  const y0 = padT + (H - padT - padB - totalGridH) / 2;

  ctx.fillStyle = "#0b2f6b";
  ctx.font = "bold 13px Inter, sans-serif";
  const stageLabels = {
    gate: "gate = W_gate · x  (44 intermediate channels, scaled 1:128 from 5632)",
    silu: "SiLU(gate) = gate / (1 + e^-gate)  (negative values smoothly crushed toward 0)",
    h: "h = SiLU(gate) ⊙ up  (gray cells: |h| < τ near-zero pruned candidates)",
    out: "out = W_down · h  (16 hidden dims, scaled 1:128 from 2048)",
  };
  ctx.fillText(stageLabels[activeStage], 12, 22);

  for (let r = 0; r < rows; r++) {
    ctx.fillStyle = "#17202e";
    ctx.font = "600 12px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const tokLabel = tokens[r].length > 11 ? tokens[r].slice(0, 10) + "…" : tokens[r];
    ctx.fillText(tokLabel, padL - 10, y0 + r * ch + ch / 2);

    for (let c = 0; c < cols; c++) {
      const v = mat[r][c];
      const muted = activeStage === "h" && Math.abs(v) < sparsityThresh;
      ctx.fillStyle = valueToColor(v, maxAbs, muted);
      ctx.fillRect(padL + c * cw + 0.8, y0 + r * ch + 1, cw - 1.6, ch - 2);
    }
  }

  // Colorbar legend
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = "11px Inter, sans-serif";
  const ly = H - 16;
  const grad = ctx.createLinearGradient(padL, 0, padL + 160, 0);
  grad.addColorStop(0, "#c0392b");
  grad.addColorStop(0.5, "#ffffff");
  grad.addColorStop(1, "#0f8a65");
  ctx.fillStyle = grad;
  ctx.fillRect(padL, ly - 5, 160, 10);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(padL, ly - 5, 160, 10);
  ctx.fillStyle = "#5a677a";
  ctx.fillText(`-${maxAbs.toFixed(2)}`, padL - 36, ly);
  ctx.fillText(`+${maxAbs.toFixed(2)}`, padL + 168, ly);
  if (activeStage === "h") {
    ctx.fillStyle = "#eef2f8";
    ctx.fillRect(padL + 240, ly - 5, 14, 10);
    ctx.strokeRect(padL + 240, ly - 5, 14, 10);
    ctx.fillStyle = "#5a677a";
    ctx.fillText(`|h| < ${sparsityThresh.toFixed(3)} (near-zero)`, padL + 260, ly);
  }
}

// Memory Bus Animator
let busMode = "naive";
let busTick = 0;

function drawBusFrame() {
  const canvas = document.getElementById("busCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const isNaive = busMode === "naive";
  const accent = isNaive ? "#c0392b" : "#0f8a65";
  const soft = isNaive ? "#fdeeee" : "#e6f6f0";

  // Boxes: DRAM | Bus | L2/L3 Cache | 72 Grace Cores
  function box(x, y, w, h, title, sub, fill, stroke) {
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 10);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#17202e";
    ctx.font = "bold 12.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(title, x + w / 2, y + h / 2 - 7);
    ctx.fillStyle = "#5a677a";
    ctx.font = "11px Consolas, monospace";
    ctx.fillText(sub, x + w / 2, y + h / 2 + 11);
  }

  box(14, 24, 146, 86, "LPDDR5X DRAM", "512 GB/s · 138.4 MB", "#f8fafc", "#94a3b8");
  box(340, 24, 144, 86, isNaive ? "Cache Thrashing" : "Weight Reuse Cache", isNaive ? "re-read × 16" : "H[16×5632]=360 KB", soft, accent);
  box(522, 24, 164, 86, "Grace 72 Cores", isNaive ? "Stalled ≤ 256 GF/s" : "Up to 4,067 GF/s", soft, accent);

  // Bus lane DRAM -> Cache
  ctx.fillStyle = "#eef2f8";
  ctx.fillRect(166, 56, 168, 22);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(166, 56, 168, 22);

  // Moving data packets
  const packetCount = isNaive ? 7 : 2;
  const speed = isNaive ? 2.4 : 1.1;
  for (let p = 0; p < packetCount; p++) {
    const prog = ((busTick * speed + p * (168 / packetCount)) % 168);
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.roundRect(168 + prog - 8, 59, 16, 16, 4);
    ctx.fill();
  }

  // Arrow Cache -> Cores (high activity in reuse mode)
  ctx.fillStyle = "#eef2f8";
  ctx.fillRect(488, 56, 30, 22);
  const pulse = 0.5 + 0.5 * Math.sin(busTick * (isNaive ? 0.08 : 0.28));
  ctx.fillStyle = isNaive ? `rgba(192,57,43,${0.25 + 0.3 * pulse})` : `rgba(15,138,101,${0.55 + 0.45 * pulse})`;
  ctx.fillRect(490, 58, 26, 18);

  // Bottom status bar
  ctx.textAlign = "left";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillStyle = accent;
  const msg = isNaive
    ? "Naive Token-Outer: Streaming 138.4 MB × 16 = 2.21 GB over DRAM bus → 512 GB/s wall locks 72 cores at 256 GFLOP/s (4.32 ms floor)."
    : "Channel-Outer Weight Reuse (Issue #6): Weights read ONCE (138.4 MB) and reused across all 16 tokens → 16× higher AI (7.94 FLOP/B)!";
  ctx.fillText(msg, 14, 138);

  busTick += 1;
  requestAnimationFrame(drawBusFrame);
}

// =============================================================================
// 5. SECTION 2: INTERACTIVE ROOFLINE (DECODE vs PREFILL)
// =============================================================================
const ROOF_T_VALUES = [1, 2, 4, 8, 16, 24, 29, 32, 64, 128];
let roofState = { tIdx: 4, reuse: true, weightBytesPerParam: 4 };

function updateRoofline() {
  const T = ROOF_T_VALUES[roofState.tIdx];
  const H = 2048, I = 5632;
  const bpp = roofState.weightBytesPerParam;
  const weightBytes = 3 * H * I * bpp; // 138.4 MB for FP32, 69.2 for FP16, 34.6 for INT8
  const flops = 6.0 * T * H * I;
  const actBytes = 4.0 * T * (2 * H + 2 * I);
  const totalBytes = roofState.reuse ? (weightBytes + actBytes) : (weightBytes * T + actBytes);
  const ai = flops / totalBytes;

  const bwGrace = 512.0;      // GB/s
  const peak72 = 7142.4;      // GFLOP/s (72 * 32 * 3.1 GHz)
  const peak1 = 99.2;         // GFLOP/s
  const ceilGrace = Math.min(peak72, bwGrace * ai);
  const minMs = (flops / (ceilGrace * 1e9)) * 1e3;
  const isCompute = bwGrace * ai >= peak72;

  document.getElementById("roofTokensVal").textContent = `${T} token${T > 1 ? "s" : ""}`;
  document.getElementById("roofAI").textContent = `${ai.toFixed(2)} FLOP/B`;
  document.getElementById("roofCeil").textContent = ceilGrace >= 1000 ? `${(ceilGrace / 1000).toFixed(2)} TFLOPS` : `${ceilGrace.toFixed(0)} GFLOP/s`;
  document.getElementById("roofTime").textContent = `${minMs.toFixed(3)} ms`;

  const regCard = document.getElementById("regimeCard");
  const regText = document.getElementById("roofRegime");
  if (isCompute) {
    regCard.className = "stat-box accent-teal";
    regText.textContent = currentLang === "zh" ? "算力受限 (Prefill)" : "COMPUTE-BOUND";
  } else {
    regCard.className = "stat-box accent-red";
    regText.textContent = currentLang === "zh" ? "内存带宽受限 (Decode)" : "MEMORY-BOUND";
  }

  const tk = document.getElementById("roofTakeaway");
  if (!roofState.reuse) {
    tk.className = "callout warn";
    tk.innerHTML = currentLang === "zh"
      ? `<strong>警惕！</strong> 逐词外循环把权重读了 ${T} 遍（总搬运 ${(totalBytes / 1e9).toFixed(2)} GB），算术强度被锁死在 <b>${ai.toFixed(2)} FLOP/B</b>，72 核永远卡在 <b>${ceilGrace.toFixed(0)} GFLOP/s</b>！`
      : `<strong>Memory Trap:</strong> Token-outer re-reads weights ${T}× (${(totalBytes / 1e9).toFixed(2)} GB total). AI stays stuck at <b>${ai.toFixed(2)} FLOP/B</b>, capping all 72 cores at <b>${ceilGrace.toFixed(0)} GFLOP/s</b>!`;
  } else if (isCompute) {
    tk.className = "callout good";
    tk.innerHTML = currentLang === "zh"
      ? `<strong>Prefill 算力区（T=${T}）：</strong> 权重只读 1 遍（${(weightBytes / 1e6).toFixed(1)} MB），已跨过 14.0 FLOP/B 拐点！此时优化的关键是 <b>OpenMP 72 核 + SIMD + ILP 寄存器分块</b> 冲击 7.14 TFLOPS。`
      : `<strong>Prefill Compute Regime (T=${T}):</strong> Weights read once (${(weightBytes / 1e6).toFixed(1)} MB), crossing the 14.0 FLOP/B ridge! Now <b>OpenMP 72c + SIMD + ILP register blocking</b> directly drive speed toward 7.14 TFLOPS.`;
  } else {
    const boost = bpp === 1 ? "4× (INT8)" : (bpp === 2 ? "2× (FP16)" : "1× (FP32)");
    tk.className = "callout amber";
    tk.innerHTML = currentLang === "zh"
      ? `<strong>Decode / 小批带宽区（T=${T}，${boost}）：</strong> 此时卡在 512 GB/s 内存带宽（上限 ${ceilGrace >= 1000 ? (ceilGrace/1000).toFixed(2) + " TFLOPS" : ceilGrace.toFixed(0) + " GFLOP/s"}）。试试把权重切到 <b>INT8</b>，看 Decode 天花板直接翻 4 倍！`
      : `<strong>Decode / Small-Batch Memory Regime (T=${T}, ${boost}):</strong> Limited by Grace's 512 GB/s DRAM roof (${ceilGrace >= 1000 ? (ceilGrace/1000).toFixed(2) + " TFLOPS" : ceilGrace.toFixed(0) + " GFLOP/s"}). Try switching weights to <b>INT8</b> to lift the Decode ceiling 4×!`;
  }

  drawRooflineCanvas(T, ai, ceilGrace, peak72, peak1, bwGrace);
}

function drawRooflineCanvas(T, ai, ceilGrace, peak72, peak1, bwGrace) {
  const canvas = document.getElementById("rooflineCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 68, padR = 24, padT = 34, padB = 52;
  const pw = W - padL - padR, ph = H - padT - padB;
  const minX = Math.log10(0.1), maxX = Math.log10(200);
  const minY = Math.log10(2), maxY = Math.log10(100000);

  const toX = (v) => padL + ((Math.log10(v) - minX) / (maxX - minX)) * pw;
  const toY = (v) => padT + ph - ((Math.log10(v) - minY) / (maxY - minY)) * ph;

  // Grid lines
  ctx.strokeStyle = "#e6edf5";
  ctx.lineWidth = 1;
  for (const x of [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]) {
    const px = toX(x);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();
  }
  for (const y of [10, 100, 1000, 10000, 100000]) {
    const py = toY(y);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
  }

  // Axes
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1.4;
  ctx.strokeRect(padL, padT, pw, ph);

  // Tick labels
  ctx.fillStyle = "#475569";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "center";
  for (const x of [0.1, 0.5, 1, 5, 10, 50, 100]) {
    ctx.fillText(String(x), toX(x), padT + ph + 16);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const y of [10, 100, 1000, 10000, 100000]) {
    const lbl = y >= 1000 ? `${y / 1000}T` : `${y}G`;
    ctx.fillText(lbl, padL - 8, toY(y));
  }

  ctx.textAlign = "center";
  ctx.font = "bold 12px Inter, sans-serif";
  ctx.fillStyle = "#0b2f6b";
  ctx.fillText("Arithmetic Intensity [FLOP / Byte]", padL + pw / 2, H - 12);
  ctx.save();
  ctx.translate(18, padT + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Performance [GFLOP/s, FP32]", 0, 0);
  ctx.restore();

  function plotRoof(bw, peak, color, dash = [], lw = 2.5, labelText = "") {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    const xs = [0.1, peak / bw, 200];
    xs.forEach((xv, idx) => {
      const clampedX = Math.max(0.1, Math.min(200, xv));
      const yv = Math.min(peak, bw * clampedX);
      if (idx === 0) ctx.moveTo(toX(clampedX), toY(yv));
      else ctx.lineTo(toX(clampedX), toY(yv));
    });
    ctx.stroke();
    ctx.restore();
    if (labelText) {
      ctx.fillStyle = color;
      ctx.font = "bold 11px Inter, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(labelText, padL + pw - 6, toY(peak) - 10);
    }
  }

  // Optional comparisons
  if (document.getElementById("chkH200").checked) {
    plotRoof(4800, 67000, "#7d3c98", [6, 4], 2.0, "Miyabi-G H200 GPU (4.8 TB/s, 67 TFLOPS)");
  }
  if (document.getElementById("chkMiyabiC").checked) {
    plotRoof(3200, 13600, "#0284c7", [4, 4], 2.0, "Miyabi-C Xeon Max 112c (3.2 TB/s, 13.6 TFLOPS)");
  }
  if (document.getElementById("chkGrace1").checked) {
    plotRoof(bwGrace, peak1, "#64748b", [5, 5], 1.7, "Grace 1-core (~99.2 GF/s)");
  }

  // Primary Miyabi-G Grace 72c roof
  plotRoof(bwGrace, peak72, "#0b2f6b", [], 3.0, "Miyabi-G Grace 72c (512 GB/s, 7.14 TFLOPS)");

  // Ridge vertical line
  const ridge = peak72 / bwGrace;
  ctx.save();
  ctx.strokeStyle = "#94a3b8";
  ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(toX(ridge), padT); ctx.lineTo(toX(ridge), padT + ph); ctx.stroke();
  ctx.restore();
  ctx.fillStyle = "#64748b";
  ctx.font = "10.5px Consolas, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`Ridge ${ridge.toFixed(1)} FLOP/B`, toX(ridge) + 5, padT + 14);

  // Pinned REAL MEASURED points at AI = 0.5
  const px05 = toX(0.5);
  ctx.fillStyle = "#d35400";
  ctx.beginPath(); ctx.arc(px05, toY(3.91), 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#c0392b";
  ctx.fillRect(px05 - 6, toY(17.90) - 6, 12, 12);

  ctx.font = "bold 10.5px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillStyle = "#c0392b";
  ctx.fillText("MEASURED 1c nvc++ (17.9)", px05 + 10, toY(17.90));
  ctx.fillStyle = "#d35400";
  ctx.fillText("MEASURED 1c g++ (3.91)", px05 + 10, toY(3.91));

  // Interactive active operating point
  const clampedAI = Math.max(0.11, Math.min(180, ai));
  const opX = toX(clampedAI);
  const opY = toY(ceilGrace);
  const opCol = roofState.reuse ? (bwGrace * ai >= peak72 ? "#0f8a65" : "#d97706") : "#c0392b";

  ctx.save();
  ctx.strokeStyle = opCol;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(opX, padT + ph); ctx.lineTo(opX, opY); ctx.stroke();
  ctx.restore();

  ctx.fillStyle = opCol;
  ctx.beginPath(); ctx.arc(opX, opY, 8.5, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Label for operating point
  const lbl = `T=${T} (${ai.toFixed(1)} FLOP/B → ${ceilGrace >= 1000 ? (ceilGrace/1000).toFixed(2) + " TF/s" : ceilGrace.toFixed(0) + " GF/s"})`;
  ctx.font = "bold 11.5px Consolas, monospace";
  const tw = ctx.measureText(lbl).width;
  const lx = Math.min(padL + pw - tw - 12, Math.max(padL + 8, opX - tw / 2));
  const ly = Math.max(padT + 26, opY - 22);
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.fillRect(lx - 5, ly - 11, tw + 10, 20);
  ctx.strokeStyle = opCol;
  ctx.lineWidth = 1.2;
  ctx.strokeRect(lx - 5, ly - 11, tw + 10, 20);
  ctx.fillStyle = opCol;
  ctx.textAlign = "left";
  ctx.fillText(lbl, lx, ly - 1);
}

// =============================================================================
// 6. SECTION 3: MEASURED MIYABI-G CHARTS + TABLE
// =============================================================================
function getSelectedSeries() {
  return Array.from(document.querySelectorAll(".series-chk:checked")).map((c) => c.value);
}

function drawMeasuredChart(canvasId, tipId, mode) {
  const canvas = document.getElementById(canvasId);
  const tip = document.getElementById(tipId);
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const selected = getSelectedSeries();
  const padL = 62, padR = 20, padT = 34, padB = 46;
  const pw = W - padL - padR, ph = H - padT - padB;
  const isLat = mode === "ms";

  const minX = Math.log10(1), maxX = Math.log10(128);
  const minY = isLat ? Math.log10(3) : 0;
  const maxY = isLat ? Math.log10(4000) : 20;

  const toX = (t) => padL + ((Math.log10(t) - minX) / (maxX - minX)) * pw;
  const toY = (v) => isLat
    ? padT + ph - ((Math.log10(v) - minY) / (maxY - minY)) * ph
    : padT + ph - ((v - minY) / (maxY - minY)) * ph;

  // Grid
  ctx.strokeStyle = "#e6edf5";
  ctx.lineWidth = 1;
  for (const t of TOKENS_LIST) {
    const px = toX(t);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();
  }
  const yTicks = isLat ? [10, 100, 1000] : [0, 4, 8, 12, 16, 20];
  for (const y of yTicks) {
    const py = toY(y);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
  }

  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1.3;
  ctx.strokeRect(padL, padT, pw, ph);

  // Title & axes
  ctx.fillStyle = "#0b2f6b";
  ctx.font = "bold 13px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(isLat ? "Median Wall-Clock Latency [ms] (log-log)" : "Throughput [GFLOP/s] (6·T·H·I / s)", padL, 20);

  ctx.fillStyle = "#475569";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "center";
  for (const t of TOKENS_LIST) ctx.fillText(String(t), toX(t), padT + ph + 16);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const y of yTicks) ctx.fillText(String(y), padL - 8, toY(y));

  ctx.textAlign = "center";
  ctx.font = "bold 11.5px Inter, sans-serif";
  ctx.fillText("Tokens (T)", padL + pw / 2, H - 10);

  const hitPoints = [];
  for (const key of selected) {
    const s = MEASURED_SERIES[key];
    const vals = isLat ? s.ms : s.gf;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    TOKENS_LIST.forEach((t, i) => {
      const px = toX(t), py = toY(vals[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    TOKENS_LIST.forEach((t, i) => {
      const px = toX(t), py = toY(vals[i]);
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(px, py, 4.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.stroke();
      hitPoints.push({ px, py, label: s.label, t, ms: s.ms[i], gf: s.gf[i], chk: s.chk[i] });
    });
  }

  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (W / rect.width);
    const my = (e.clientY - rect.top) * (H / rect.height);
    let best = null, bestD = 22;
    for (const pt of hitPoints) {
      const d = Math.hypot(pt.px - mx, pt.py - my);
      if (d < bestD) { bestD = d; best = pt; }
    }
    if (best) {
      tip.style.display = "block";
      tip.style.left = `${Math.min(rect.width - 210, Math.max(10, e.clientX - rect.left + 12))}px`;
      tip.style.top = `${Math.max(10, e.clientY - rect.top - 52)}px`;
      tip.innerHTML = `<b>${best.label}</b><br>T = ${best.t} · ${best.ms.toFixed(2)} ms · ${best.gf.toFixed(2)} GF/s<br>checksum: ${best.chk}`;
    } else {
      tip.style.display = "none";
    }
  };
  canvas.onmouseleave = () => { tip.style.display = "none"; };
}

function buildCsvTable() {
  const tbody = document.querySelector("#csvTable tbody");
  tbody.innerHTML = "";
  const m30 = MEASURED_SERIES.mg0030_nvc;
  const m39 = MEASURED_SERIES.mg0039_nvc;
  const m44 = MEASURED_SERIES.mg0044_nvc;
  const m28 = MEASURED_SERIES.mg0028_gpp;

  TOKENS_LIST.forEach((t, i) => {
    const tr = document.createElement("tr");
    if (t === 16) tr.className = "highlight-row";
    tr.innerHTML = `
      <td><strong>${t}</strong>${t === 1 ? " (Decode)" : t === 16 ? " (Default)" : t === 64 ? " (Prefill)" : ""}</td>
      <td class="num">${m30.ms[i].toFixed(2)}</td>
      <td class="num">${m30.gf[i].toFixed(2)}</td>
      <td class="num">${m39.gf[i].toFixed(2)}</td>
      <td class="num">${m44.gf[i].toFixed(2)}</td>
      <td class="num">${m28.ms[i].toFixed(2)}</td>
      <td class="num">${m28.gf[i].toFixed(2)}</td>
      <td class="num">${m30.chk[i]} / ${m28.chk[i]}</td>
    `;
    tbody.appendChild(tr);
  });
}

// =============================================================================
// 7. SECTION 4: ARM GRACE NEOVERSE V2 SIMD & ILP PIPELINE SIMULATOR
// =============================================================================
let pipeMode = "gcc";

const PIPE_MODES = {
  gcc: {
    titleEn: "g++ 11.4.1 (-O3): Scalar IEEE-754 Reduction (Stalled by 4-Cycle FMA Latency)",
    titleZh: "g++ 11.4.1 (-O3)：标量严格顺序累加（被 4 周期 FMA 延迟卡死）",
    pill: "MEASURED: 3.91 GF/s (~3.9% peak)",
    pillClass: "pill pill-warn",
    lanes: "1 float (scalar)",
    chains: "1–2 chains",
    flopCyc: "~1.2 FLOP/cyc",
    peakPct: "~3.9%",
    code: `// g++ -O3 (strict IEEE-754 FP order)
// Refuses to reorder FP sum -> scalar fmadd
.L_inner:
  ldr   s1, [x_wg], #4       // 1 float
  ldr   s2, [x_xt], #4       // 1 float
  fmadd s0, s1, s2, s0       // 4-cycle latency!
  // next fmadd MUST wait 4 cycles for s0!
  b.ne  .L_inner`,
    explainEn: "Because floating-point addition is non-associative, g++ -O3 keeps the dot product scalar. Each scalar fmadd waits 4 cycles for its own output — leaving V1, V2, V3 empty and V0 idle 75% of the time.",
    explainZh: "因为浮点加法不满足结合律，g++ -O3 默认不敢重排累加顺序，退化成标量 fmadd：每算 1 次必须空等 4 个周期，V1–V3 端口全空，单核算力浪费 96%。",
    ports: [
      ["g0", "·", "·", "·", "g0", "·", "·", "·", "g0", "·", "·", "·", "g0", "·", "·", "·"],
      ["u0", "·", "·", "·", "u0", "·", "·", "·", "u0", "·", "·", "·", "u0", "·", "·", "·"],
      ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
      ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
    ],
    cellClass: "pipe-scalar",
  },
  nvc: {
    titleEn: "nvc++ 25.9 (-O3): Auto-Vectorized 4-Lane NEON, Low ILP (2 Accumulators)",
    titleZh: "nvc++ 25.9 (-O3)：自动 4-lane NEON 向量化，但 ILP 不足",
    pill: "MEASURED: 17.90 GF/s (~18% peak)",
    pillClass: "pill pill-measured",
    lanes: "4 floats (NEON 128b)",
    chains: "2–4 vector chains",
    flopCyc: "~5.8 FLOP/cyc",
    peakPct: "~18%",
    code: `// nvc++ -O3 (auto-vectorized contiguous dot product)
// 4 floats per instruction -> 4.5x faster than g++
.L_inner:
  ldr  q1, [x_wg], #16       // 4 floats
  ldr  q2, [x_xt], #16       // 4 floats
  fmla v0.4s, v1.4s, v2.4s   // 4-lane FMA (4-cyc lat)
  fmla v4.4s, v3.4s, v2.4s   // up projection chain
  // still stalls waiting on v0, v4 -> ~18% of 1c peak`,
    explainEn: "nvc++ auto-vectorizes the contiguous reduction into 4-lane NEON instructions (~4.5× speedup over g++). However, only 2–4 active accumulator chains leave half the vector ports idle.",
    explainZh: "nvc++ 默认允许重排浮点归约，自动启用 4-lane NEON 向量指令（比 g++ 快 4.5 倍）。但每次只算 1 个词、累加链太少，仍然填不满 4 个向量端口，仅发挥单核约 18% 峰值。",
    ports: [
      ["gV", "·", "·", "·", "gV", "·", "·", "·", "gV", "·", "·", "·", "gV", "·", "·", "·"],
      ["uV", "·", "·", "·", "uV", "·", "·", "·", "uV", "·", "·", "·", "uV", "·", "·", "·"],
      ["", "gV2", "·", "·", "·", "gV2", "·", "·", "·", "gV2", "·", "·", "·", "gV2", "·", "·"],
      ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""],
    ],
    cellClass: "pipe-vec",
  },
  ilp: {
    titleEn: "Planned Issue #7: Multi-Token Register Blocking (16 Independent SIMD FMA Chains)",
    titleZh: "规划 Issue #7：多词寄存器分块（16 条独立 SIMD 累加链吃满 4 端口）",
    pill: "TARGET: Saturate V0–V3 (32 FLOP/cyc)",
    pillClass: "pill pill-good",
    lanes: "4 floats (NEON / SVE)",
    chains: "16 chains (4 ports × 4 lat)",
    flopCyc: "Up to 28–32 FLOP/cyc",
    peakPct: "Target 70–90%",
    code: `// Planned hand-written micro-kernel (Issue #7)
// Tile B_t=4 tokens x B_i=2 channels = 16 SIMD accumulators
// Load W_gate, W_up ONCE -> feed 4 tokens simultaneously!
for (k = 0; k < H; k += 4) {
  // 16 independent 128-bit FMA chains hide 4-cycle latency
  // Verify port saturation via:
  //   clang++ -O3 -mcpu=neoverse-v2 -S ...
  //   llvm-mca -mcpu=neoverse-v2 --timeline kernel.s
}`,
    explainEn: "Following Little's Law from the Nov. 25 ILP lecture (4 ports × 4-cycle latency = 16 in-flight FMAs), tiling B_t=4..8 tokens inside the k-loop simultaneously saturates V0–V3 and cuts weight loads by B_t×.",
    explainZh: "套用 11/25 课上的 ILP 原理（4 端口 × 4 周期延迟 = 16 条并发 FMA）：在最内层 k 循环同时推进 4~8 个词，既把权重读取指令砍掉 4~8 倍，又把 V0–V3 四个向量端口全部塞满，后续用 llvm-mca 实测验证。",
    ports: [
      ["t0g", "t2g", "t0u", "t2u", "t0g", "t2g", "t0u", "t2u", "t0g", "t2g", "t0u", "t2u", "t0g", "t2g", "t0u", "t2u"],
      ["t1g", "t3g", "t1u", "t3u", "t1g", "t3g", "t1u", "t3u", "t1g", "t3g", "t1u", "t3u", "t1g", "t3g", "t1u", "t3u"],
      ["t4g", "t6g", "t4u", "t6u", "t4g", "t6g", "t4u", "t6u", "t4g", "t6g", "t4u", "t6u", "t4g", "t6g", "t4u", "t6u"],
      ["t5g", "t7g", "t5u", "t7u", "t5g", "t7g", "t5u", "t7u", "t5g", "t7g", "t5u", "t7u", "t5g", "t7g", "t5u", "t7u"],
    ],
    cellClass: "pipe-ilp",
  },
};

function renderPipeline() {
  const cfg = PIPE_MODES[pipeMode];
  document.getElementById("pipeTitle").textContent = currentLang === "zh" ? cfg.titleZh : cfg.titleEn;
  const pill = document.getElementById("pipeUtilPill");
  pill.textContent = cfg.pill;
  pill.className = cfg.pillClass;

  document.getElementById("pipeCode").textContent = cfg.code;
  document.getElementById("pipeLanes").textContent = cfg.lanes;
  document.getElementById("pipeChains").textContent = cfg.chains;
  document.getElementById("pipeFlopCyc").textContent = cfg.flopCyc;
  document.getElementById("pipePeakPct").textContent = cfg.peakPct;

  const exp = document.getElementById("pipeExplain");
  exp.className = pipeMode === "gcc" ? "callout warn" : pipeMode === "nvc" ? "callout amber" : "callout good";
  exp.textContent = currentLang === "zh" ? cfg.explainZh : cfg.explainEn;

  const grid = document.getElementById("pipeGrid");
  grid.innerHTML = "";
  const hdrPort = document.createElement("div");
  hdrPort.className = "pipe-cell pipe-hdr";
  hdrPort.textContent = "Port";
  grid.appendChild(hdrPort);
  for (let c = 0; c < 16; c++) {
    const h = document.createElement("div");
    h.className = "pipe-cell pipe-hdr";
    h.textContent = `c${c}`;
    grid.appendChild(h);
  }

  ["V0", "V1", "V2", "V3"].forEach((pname, r) => {
    const pCell = document.createElement("div");
    pCell.className = "pipe-cell pipe-port";
    pCell.textContent = pname;
    grid.appendChild(pCell);
    for (let c = 0; c < 16; c++) {
      const v = cfg.ports[r][c];
      const cell = document.createElement("div");
      if (!v) {
        cell.className = "pipe-cell pipe-idle";
        cell.textContent = "—";
      } else if (v === "·") {
        cell.className = "pipe-cell pipe-wait";
        cell.textContent = "wait";
      } else {
        cell.className = `pipe-cell ${cfg.cellClass}`;
        cell.textContent = v;
      }
      grid.appendChild(cell);
    }
  });
}

// =============================================================================
// 8. WIRE EVENTS & INIT
// =============================================================================
function init() {
  // Language toggle
  document.getElementById("langToggle").addEventListener("click", () => {
    applyLang(currentLang === "en" ? "zh" : "en");
  });

  // Section 1 events
  document.getElementById("tokenInput").addEventListener("input", renderHeatmap);
  document.querySelectorAll("#stageBtns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#stageBtns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeStage = btn.dataset.stage;
      renderHeatmap();
    });
  });
  document.getElementById("threshSlider").addEventListener("input", (e) => {
    sparsityThresh = parseFloat(e.target.value);
    document.getElementById("threshVal").textContent = sparsityThresh.toFixed(3);
    renderHeatmap();
  });

  document.getElementById("busModeNaive").addEventListener("click", () => {
    busMode = "naive";
    document.getElementById("busModeNaive").className = "seg-btn active-red";
    document.getElementById("busModeReuse").className = "seg-btn";
  });
  document.getElementById("busModeReuse").addEventListener("click", () => {
    busMode = "reuse";
    document.getElementById("busModeNaive").className = "seg-btn";
    document.getElementById("busModeReuse").className = "seg-btn active-teal";
  });

  document.getElementById("runXcheckBtn").addEventListener("click", () => {
    const r = runExactSelfCheck(4, 8, 8, 1);
    const box = document.getElementById("xcheckOutput");
    box.style.display = "block";
    box.textContent =
      `[tokens=4 d_model=8 d_ff=8 seed=1  (exact xorshift32 port)]\n` +
      `  FP32 fused vs FP64 unfused ref:\n` +
      `    max_abs  = ${r.maxAbs.toExponential(3)}  (tol <= 2.000e-3)\n` +
      `    max_rel  = ${r.maxRel.toExponential(3)}  (tol <= 1.000e-5)\n` +
      `    checksum = ${r.checksum.toPrecision(9)}  abs_sum = ${r.absSum.toPrecision(9)}\n` +
      `  STATUS: ${r.pass ? "ALL CHECKS PASSED ✓" : "FAILED"}`;
  });

  // Section 2 Roofline events
  const slider = document.getElementById("roofTokensSlider");
  const syncPresets = () => {
    document.querySelectorAll("#tokenPresets .seg-btn").forEach((b) => {
      b.classList.toggle("active", parseInt(b.dataset.tidx, 10) === roofState.tIdx);
    });
  };
  slider.addEventListener("input", (e) => {
    roofState.tIdx = parseInt(e.target.value, 10);
    syncPresets();
    updateRoofline();
  });
  document.querySelectorAll("#tokenPresets .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      roofState.tIdx = parseInt(btn.dataset.tidx, 10);
      slider.value = String(roofState.tIdx);
      syncPresets();
      updateRoofline();
    });
  });
  document.getElementById("loopNaiveBtn").addEventListener("click", () => {
    roofState.reuse = false;
    document.getElementById("loopNaiveBtn").className = "seg-btn active-red";
    document.getElementById("loopReuseBtn").className = "seg-btn";
    updateRoofline();
  });
  document.getElementById("loopReuseBtn").addEventListener("click", () => {
    roofState.reuse = true;
    document.getElementById("loopNaiveBtn").className = "seg-btn";
    document.getElementById("loopReuseBtn").className = "seg-btn active-teal";
    updateRoofline();
  });
  document.querySelectorAll("#precBtns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#precBtns .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      roofState.weightBytesPerParam = parseInt(btn.dataset.bytes, 10);
      updateRoofline();
    });
  });
  ["chkGrace1", "chkMiyabiC", "chkH200"].forEach((id) => {
    document.getElementById(id).addEventListener("change", updateRoofline);
  });

  // Section 3 events
  document.querySelectorAll(".series-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      drawMeasuredChart("latencyCanvas", "latencyTip", "ms");
      drawMeasuredChart("gflopsCanvas", "gflopsTip", "gf");
    });
  });

  // Section 4 pipeline events
  document.querySelectorAll("#pipeModeBtns .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#pipeModeBtns .seg-btn").forEach((b) => {
        b.className = "seg-btn";
      });
      pipeMode = btn.dataset.pmode;
      btn.className = pipeMode === "gcc" ? "seg-btn active-red" : pipeMode === "ilp" ? "seg-btn active-teal" : "seg-btn active";
      renderPipeline();
    });
  });

  // Initial renders
  renderHeatmap();
  updateRoofline();
  drawMeasuredChart("latencyCanvas", "latencyTip", "ms");
  drawMeasuredChart("gflopsCanvas", "gflopsTip", "gf");
  buildCsvTable();
  renderPipeline();
  drawBusFrame();
}

document.addEventListener("DOMContentLoaded", init);
