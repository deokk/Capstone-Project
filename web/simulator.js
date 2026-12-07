/**
 * Interactive transmit-power simulator.
 *
 * Drag a router or device and every method re-decides. The point of putting
 * them side by side is that the model is not the most accurate of them: local
 * search usually matches or beats it, and full search is exact where it can run
 * at all. What the model has is cost. Watching full search drop out as routers
 * are added, while the model's time barely moves, is the argument.
 *
 * Costs differ by orders of magnitude, so they run on different schedules. The
 * model answers on every pointer move; the expensive references wait until the
 * drag ends.
 */

import { PowerControlModel, channelMatrix, decide, linkMetrics, sumCapacity } from "./power-control.js";
import {
  actionCount, allMax, fullSearch, fullSearchFeasible, localSearch, randomPower,
} from "./baselines.js";

const AREA = 100;
const VIEW = 560;
const NODE_RADIUS = 9;
const TOP_N = 10;
const ON_THRESHOLD = 1e-5;

/**
 * Coverage shading.
 *
 * Radio has no hard edge, so "range" has to be defined. A circle drawn from
 * signal strength alone would ignore interference, which is the one thing this
 * project is about. So each grid point is asked a different question: given
 * what every router is currently transmitting, would a receiver standing here
 * get a usable SINR, and from which router?
 *
 * That makes the shaded area shrink when a neighbour turns up, which is the
 * mechanism the whole report argues about, drawn directly.
 */
const COVERAGE_GRID = 72;
const COVERAGE_ALPHA = 54;
// A lone router at full power sits exactly at 0 dB in the far corner, so that
// threshold shades the whole area and shows nothing. 10 dB gives a lone router
// about a 46 m reach, which leaves room for neighbours to carve into.
const DEFAULT_COVERAGE_DB = 10;

const OFF_LINK_COLOUR = "#64748b";   // 꺼진 링크의 실선 (범례와 같은 색)
const PALETTE = [
  "#1d4ed8", "#b45309", "#0f766e", "#9333ea", "#dc2626",
  "#0891b2", "#65a30d", "#db2777", "#ca8a04", "#4f46e5",
  "#0d9488", "#7c3aed", "#ea580c", "#059669", "#e11d48",
  "#2563eb", "#a16207", "#15803d", "#be123c", "#6d28d9",
];

const state = {
  model: null,
  routers: [],
  devices: [],
  dragging: null,
  results: {},
  msPerAction: null,
  fullSearchPending: false,
  coverageThreshold: 10 ** (DEFAULT_COVERAGE_DB / 10),
  channel: null,
  searchToken: 0,        // 지난 배치의 결과가 현재 화면을 덮어쓰지 못하게 한다
  searchProgress: null,  // 0..1, 완전탐색이 도는 동안만
};

const elements = {};

function toView(value) {
  return (value / AREA) * VIEW;
}

function fromView(value) {
  return Math.min(Math.max((value / VIEW) * AREA, 0), AREA);
}

/* ---------------------------------------------------------------- layouts */

function randomLayout(count) {
  const routers = [];
  const devices = [];
  for (let k = 0; k < count; k += 1) {
    routers.push([Math.random() * AREA, Math.random() * AREA]);
    devices.push([Math.random() * AREA, Math.random() * AREA]);
  }
  return { routers, devices };
}

/**
 * Routers crowded into the middle, each device still close to its own router.
 *
 * This is the in-between regime. Pairing keeps every wanted signal strong, but
 * the neighbouring routers are close enough that their interference is strong
 * too (median link SIR about +2.5 dB at K = 6, against -12.4 dB for the random
 * layout and +14.3 dB for the paired one). The sum-capacity optimum keeps about
 * 2.8 of 6 routers on, so the method has to choose WHICH links share the
 * channel rather than switching nearly all of them off or leaving them all on.
 *
 * The earlier version scattered devices over the whole area. Every router was
 * then about equally far from every device, and the optimum was to keep exactly
 * one router on in all 400 sampled layouts, which showed nothing the random
 * layout did not already show.
 */
const DENSE_SIDE = 30;     // routers fall in a square this wide, centred in the area
const DENSE_RADIUS = 8;    // each device sits within this distance of its router

function denseLayout(count) {
  const routers = [];
  const devices = [];
  const centre = AREA / 2;
  for (let k = 0; k < count; k += 1) {
    const router = [
      centre + (Math.random() - 0.5) * DENSE_SIDE,
      centre + (Math.random() - 0.5) * DENSE_SIDE,
    ];
    const angle = Math.random() * 2 * Math.PI;
    const radius = DENSE_RADIUS * Math.sqrt(Math.random());   // uniform over the disc
    routers.push(router);
    devices.push([
      Math.min(Math.max(router[0] + radius * Math.cos(angle), 0), AREA),
      Math.min(Math.max(router[1] + radius * Math.sin(angle), 0), AREA),
    ]);
  }
  return { routers, devices };
}

/** Each device close to its own router: high SIR, most links can stay on. */
function pairedLayout(count) {
  const routers = [];
  const devices = [];
  for (let k = 0; k < count; k += 1) {
    const router = [Math.random() * AREA, Math.random() * AREA];
    const angle = Math.random() * 2 * Math.PI;
    const radius = 10 * Math.sqrt(Math.random());
    routers.push(router);
    devices.push([
      Math.min(Math.max(router[0] + radius * Math.cos(angle), 0), AREA),
      Math.min(Math.max(router[1] + radius * Math.sin(angle), 0), AREA),
    ]);
  }
  return { routers, devices };
}

const LAYOUTS = { random: randomLayout, dense: denseLayout, paired: pairedLayout };

function applyLayout(name, count) {
  const { routers, devices } = LAYOUTS[name](count);
  state.routers = routers;
  state.devices = devices;
}

/* ---------------------------------------------------------------- methods */

function currentChannel() {
  return channelMatrix(
    state.routers, state.devices,
    state.model.spec.channel.pathloss_exponent,
    state.model.spec.channel.min_distance,
  );
}

function timed(run) {
  const started = performance.now();
  const result = run();
  return { ...result, ms: performance.now() - started };
}

/** Cheap methods: safe to run on every pointer move. */
function runFastMethods(H) {
  const candidates = state.model.spec.power_candidates;
  const noise = state.model.spec.noise_power;

  state.results.model = timed(() => {
    const { power, capacity } = decide(state.model, H, TOP_N);
    return { power, capacity };
  });
  state.results.allMax = timed(() => allMax(H, candidates, noise));
  state.results.random = timed(() => randomPower(H, candidates, noise));
}

/** Expensive references: only once the drag has stopped. */
function runSlowMethods(H) {
  const candidates = state.model.spec.power_candidates;
  const noise = state.model.spec.noise_power;

  state.results.local = timed(() =>
    localSearch(H, candidates, noise, { restarts: 5, seeds: [state.results.model.power] }));

  startFullSearch(H, candidates, noise);
}

/**
 * Exhaustive search in a worker.
 *
 * It is 5^K vectors by definition, so it cannot be made cheap - but it can stop
 * freezing the page. Every launch carries a token; a result whose token is no
 * longer the current one belongs to a layout the visitor has already moved on
 * from, and is dropped.
 */
function startFullSearch(H, candidates, noise) {
  const token = (state.searchToken += 1);
  state.results.full = null;
  state.searchProgress = null;

  if (!fullSearchFeasible(H.length, candidates.length)) return;

  if (!state.worker) {
    state.worker = new Worker("./fullsearch-worker.js", { type: "module" });
    state.worker.onmessage = (event) => {
      const { token: replyToken, progress, result } = event.data;
      if (replyToken !== state.searchToken) return;   // 지난 배치의 결과
      if (result) {
        state.results.full = result;
        state.searchProgress = null;
        // Remember what one power vector costs on this machine, so the time an
        // infeasible K would take can be stated as a measurement rather than a
        // guess. Evaluating a vector gets slower as K grows, so scale by K too.
        state.msPerAction = result.ms / actionCount(H.length, candidates.length) / H.length;
      } else {
        state.searchProgress = progress;
      }
      drawResults();
    };
    state.worker.onerror = () => {
      // A browser that refuses module workers still gets an answer, just with
      // the page frozen while it computes. Better than no reference row.
      state.worker = null;
      state.results.full = timed(() => fullSearch(H, candidates, noise));
      state.searchProgress = null;
      drawResults();
    };
  }
  state.searchProgress = 0;
  state.worker.postMessage({ token, H, candidates, noisePower: noise });
}

/** Human-readable estimate of how long exhaustive search would take here. */
function estimateFullSearch(routers, candidateCount) {
  if (!state.msPerAction) return null;
  const seconds = (state.msPerAction * actionCount(routers, candidateCount) * routers) / 1000;
  if (seconds < 90) return `약 ${seconds.toFixed(0)}초`;
  if (seconds < 5400) return `약 ${(seconds / 60).toFixed(0)}분`;
  if (seconds < 172800) return `약 ${(seconds / 3600).toFixed(0)}시간`;
  if (seconds < 31536000) return `약 ${(seconds / 86400).toFixed(0)}일`;
  return `약 ${(seconds / 31536000).toPrecision(2)}년`;
}

/* ------------------------------------------------------------------ views */

function paletteRgb(index) {
  const hex = PALETTE[index % PALETTE.length];
  return [
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
  ];
}

/**
 * Shade each point by the router that serves it best, where any router can.
 *
 * The SINR at a point uses the same equation as everywhere else in the project:
 * the wanted router's received power over noise plus every other router's.
 * Points no router can serve above the threshold are left unshaded, so the gaps
 * are as meaningful as the colours.
 */
function drawCoverage() {
  const power = state.results.model?.power;
  if (!power) return;

  const routers = state.routers;
  const { pathloss_exponent: exponent, min_distance: minDistance } = state.model.spec.channel;
  const noise = state.model.spec.noise_power;
  const grid = COVERAGE_GRID;
  const image = elements.coverageContext.createImageData(grid, grid);
  const pixels = image.data;
  const received = new Float64Array(routers.length);
  const colours = routers.map((_, index) => paletteRgb(index));

  for (let row = 0; row < grid; row += 1) {
    const y = ((row + 0.5) / grid) * AREA;
    for (let column = 0; column < grid; column += 1) {
      const x = ((column + 0.5) / grid) * AREA;

      let total = 0;
      for (let m = 0; m < routers.length; m += 1) {
        if (power[m] <= ON_THRESHOLD) { received[m] = 0; continue; }
        const dx = x - routers[m][0];
        const dy = y - routers[m][1];
        const distance = Math.max(Math.hypot(dx, dy), minDistance);
        received[m] = power[m] / distance ** exponent;
        total += received[m];
      }

      let bestRouter = -1;
      let bestSinr = state.coverageThreshold;
      for (let k = 0; k < routers.length; k += 1) {
        if (received[k] === 0) continue;
        const sinr = received[k] / (noise + total - received[k]);
        if (sinr >= bestSinr) { bestSinr = sinr; bestRouter = k; }
      }

      const offset = (row * grid + column) * 4;
      if (bestRouter >= 0) {
        const [r, g, b] = colours[bestRouter];
        pixels[offset] = r;
        pixels[offset + 1] = g;
        pixels[offset + 2] = b;
        pixels[offset + 3] = COVERAGE_ALPHA;
      }
    }
  }

  elements.coverageContext.putImageData(image, 0, 0);

  const display = elements.coverageDisplay;
  display.clearRect(0, 0, VIEW, VIEW);
  display.imageSmoothingEnabled = true;
  display.drawImage(elements.coverageSource, 0, 0, VIEW, VIEW);
}

function drawNetwork() {
  const svg = elements.map;
  const power = state.results.model?.power ?? [];
  const parts = [];

  // Transparent: the coverage canvas sits behind this and must show through.
  parts.push(`<rect x="0" y="0" width="${VIEW}" height="${VIEW}" fill="none" stroke="#dde4ec"/>`);

  // Interference first so desired links sit on top of it.
  for (let k = 0; k < state.routers.length; k += 1) {
    if ((power[k] ?? 0) <= ON_THRESHOLD) continue;
    for (let m = 0; m < state.devices.length; m += 1) {
      if (m === k) continue;
      parts.push(
        `<line x1="${toView(state.routers[k][0])}" y1="${toView(state.routers[k][1])}" ` +
        `x2="${toView(state.devices[m][0])}" y2="${toView(state.devices[m][1])}" ` +
        `stroke="#dc2626" stroke-width="1" stroke-dasharray="3 4" opacity="0.18"/>`);
    }
  }

  for (let k = 0; k < state.routers.length; k += 1) {
    const on = (power[k] ?? 0) > ON_THRESHOLD;
    const colour = on ? PALETTE[k % PALETTE.length] : "#c3cfe0";
    // A switched-off link keeps a thin line so the pairing stays readable. It is
    // drawn in a darker grey than the off nodes; at the node colour and 0.35
    // opacity it vanished against the coverage shading behind it.
    parts.push(
      `<line x1="${toView(state.routers[k][0])}" y1="${toView(state.routers[k][1])}" ` +
      `x2="${toView(state.devices[k][0])}" y2="${toView(state.devices[k][1])}" ` +
      `stroke="${on ? colour : OFF_LINK_COLOUR}" stroke-width="${on ? 1 + 3 * power[k] : 1.5}" ` +
      `opacity="${on ? 0.9 : 0.8}"/>`);
  }

  for (let k = 0; k < state.routers.length; k += 1) {
    const on = (power[k] ?? 0) > ON_THRESHOLD;
    const colour = on ? PALETTE[k % PALETTE.length] : "#9aa6b4";
    const [rx, ry] = state.routers[k];
    const [dx, dy] = state.devices[k];
    parts.push(
      `<rect data-kind="router" data-index="${k}" x="${toView(rx) - NODE_RADIUS}" ` +
      `y="${toView(ry) - NODE_RADIUS}" width="${NODE_RADIUS * 2}" height="${NODE_RADIUS * 2}" ` +
      `rx="3" fill="${colour}" stroke="#ffffff" stroke-width="2" style="cursor:grab"/>`);
    parts.push(
      `<circle data-kind="device" data-index="${k}" cx="${toView(dx)}" cy="${toView(dy)}" ` +
      `r="${NODE_RADIUS - 1}" fill="#ffffff" stroke="${colour}" stroke-width="3" ` +
      `style="cursor:grab"/>`);
  }

  svg.innerHTML = parts.join("");
}

/**
 * One chip per router: assigned power, the link's SINR and what it carries.
 *
 * Without the SINR it is not obvious why a router is on when its device sits
 * outside the shaded area. The shading is a threshold the viewer picked; the
 * model maximises sum capacity, which has no threshold at all. A link a little
 * under the line still carries most of what a link just over it carries, so the
 * chip marks those instead of leaving the viewer to guess.
 */
function formatPower(power) {
  const H = state.channel;
  const noise = state.model.spec.noise_power;
  const { sinr, bits } = H
    ? linkMetrics(H, power, noise)
    : { sinr: [], bits: [] };

  return power.map((value, index) => {
    const on = value > ON_THRESHOLD;
    const colour = on ? PALETTE[index % PALETTE.length] : "#c3cfe0";
    const linkSinr = sinr[index] ?? 0;
    const below = on && linkSinr < state.coverageThreshold;
    const decibels = linkSinr > 0 ? `${(10 * Math.log10(linkSinr)).toFixed(1)} dB` : "—";
    return `<span class="chip${on ? "" : " off"}${below ? " below" : ""}" ` +
      `style="--chip:${colour}" ` +
      `title="라우터 ${index + 1}${below ? " · 현재 서비스 기준 미만이라 지도에서 음영 밖입니다" : ""}">` +
      `<span class="chip-power">${value.toFixed(2)}</span>` +
      `<span class="chip-sinr">${on ? decibels : "off"}</span>` +
      `<span class="chip-bits">${on ? `${bits[index].toFixed(2)} b` : "0"}</span>` +
      `</span>`;
  }).join("");
}

/**
 * Say in words what the table shows for the layout on screen.
 *
 * The table is five rows of numbers; the point of the project is one comparison
 * inside it. Turning every router to full power is the obvious thing to do and
 * it is usually far from the best sum capacity, because each router's signal is
 * every other device's interference. This writes that comparison out, plus how
 * close the model came to the reference and how much transmit power it saved.
 */
function describeOutcome() {
  const { model, allMax: everyone, full, local } = state.results;
  if (!model || !everyone) return "";

  const routers = state.routers.length;
  const active = model.power.filter((value) => value > ON_THRESHOLD).length;
  const used = model.power.reduce((sum, value) => sum + value, 0);
  const allOn = everyone.power.reduce((sum, value) => sum + value, 0);
  const saved = allOn > 0 ? (1 - used / allOn) * 100 : 0;

  // Capacity gain over all-max. Guard the ratio: all-max can be close to zero.
  const gain = everyone.capacity > 1e-9 ? model.capacity / everyone.capacity : null;
  let text = `<strong>이 배치에서:</strong> 라우터 ${routers}대를 전부 최대 출력으로 켜면 ` +
    `합 용량이 ${everyone.capacity.toFixed(2)}입니다. GNN이 고른 대로 ${active}대만 켜면 ` +
    `<strong>${model.capacity.toFixed(2)}</strong>입니다`;
  if (gain !== null && gain >= 1.005) text += ` (${gain.toFixed(1)}배)`;
  text += saved >= 0.5 ? `. 송신 전력은 ${saved.toFixed(0)}% 덜 씁니다. ` : ". ";

  const combos = actionCount(routers, state.model.spec.power_candidates.length).toLocaleString();
  if (full) {
    const ratio = (model.capacity / full.capacity) * 100;
    text += `${combos}가지 조합을 모두 세어 본 최적해의 <strong>${ratio.toFixed(2)}%</strong>입니다.`;
  } else if (state.searchProgress !== null) {
    text += `완전탐색이 ${combos}가지 조합을 세는 중입니다.`;
  } else if (local) {
    const ratio = (model.capacity / Math.max(local.capacity, model.capacity)) * 100;
    text += `조합이 ${combos}가지라 완전탐색은 할 수 없고, GNN은 ` +
      `${model.ms < 1 ? model.ms.toFixed(2) : model.ms.toFixed(0)} ms에 답했습니다. ` +
      `국소 탐색이 찾은 최선의 <strong>${ratio.toFixed(2)}%</strong>입니다.`;
  }
  return text;
}

function drawResults() {
  const model = state.results.model;
  if (!model) return;

  const reference = state.results.full ?? state.results.local ?? null;
  const rows = [
    { key: "full", label: "완전탐색", note: "최적 보장" },
    { key: "local", label: "국소 탐색", note: "고전 휴리스틱" },
    { key: "model", label: "GNN + 상위 10개", note: "학습 모델", highlight: true },
    { key: "allMax", label: "All-max", note: "전부 최대 출력" },
    { key: "random", label: "Random", note: "무작위" },
  ];

  const body = rows.map((row) => {
    const result = state.results[row.key];
    const name = `<td><div>${row.label}</div><div class="sub">${row.note}</div></td>`;
    if (!result) {
      let reason = "계산 중…";
      if (row.key === "full") {
        const total = actionCount(state.routers.length, state.model.spec.power_candidates.length);
        if (state.searchProgress !== null) {
          reason = `${total.toLocaleString()}가지 계산 중 — ` +
            `${Math.round(state.searchProgress * 100)}%`;
        } else {
          const estimate = estimateFullSearch(
            state.routers.length, state.model.spec.power_candidates.length);
          reason = `${total.toLocaleString()}가지` +
            (estimate ? ` — 이 기기에서 ${estimate} 소요` : " — 계산 불가");
        }
      }
      return `<tr class="${row.highlight ? "highlight" : ""}">${name}` +
        `<td colspan="4" class="unavailable">${reason}</td></tr>`;
    }
    const ratio = reference ? result.capacity / reference.capacity : null;
    const active = result.power.filter((value) => value > ON_THRESHOLD).length;
    return `<tr class="${row.highlight ? "highlight" : ""}">${name}` +
      `<td class="num">${result.capacity.toFixed(3)}</td>` +
      `<td class="num">${ratio === null ? "-" : (ratio * 100).toFixed(2) + "%"}</td>` +
      `<td class="num">${result.ms < 1 ? result.ms.toFixed(2) : result.ms.toFixed(0)}</td>` +
      `<td class="num">${active}</td></tr>`;
  }).join("");

  elements.table.innerHTML =
    `<tr><th>방법</th><th>합 용량</th><th>기준 대비</th><th>ms</th><th>ON</th></tr>${body}`;

  elements.power.innerHTML = formatPower(model.power);
  elements.headline.innerHTML = describeOutcome();

  const total = state.routers.length;
  const limit = fullSearchFeasible(total, state.model.spec.power_candidates.length);
  elements.note.textContent = limit
    ? `기준은 완전탐색 최적해입니다. 전력 벡터 ${actionCount(total, 5).toLocaleString()}가지를 모두 평가했습니다.`
    : `라우터 ${total}개에서는 완전탐색이 ${actionCount(total, 5).toLocaleString()}가지라 브라우저에서 돌릴 수 없습니다. `
      + `기준을 국소 탐색이 찾은 최선으로 대신합니다.`;
}

/* --------------------------------------------------------------- updating */

function recompute({ includeSlow }) {
  const H = currentChannel();
  state.channel = H;   // the chips report per-link SINR from this
  runFastMethods(H);
  if (includeSlow) {
    state.results.local = null;
    state.results.full = null;
    drawCoverage();
    drawNetwork();
    drawResults();
    // Yield first so the fast result paints before the slow ones block.
    window.setTimeout(() => {
      runSlowMethods(H);
      drawResults();
    }, 0);
    return;
  }
  drawCoverage();
  drawNetwork();
  drawResults();
}

/**
 * Evaluate many fresh layouts at the current settings.
 *
 * What the map shows is one draw, and one draw is an anecdote: a visitor could
 * land on a configuration that happens to flatter the model. This repeats the
 * same comparison over many random layouts and reports the spread, so the claim
 * being made is about the method rather than about the sample on screen.
 *
 * It runs in slices so the page keeps responding; at twenty routers a hundred
 * layouts is a few seconds of work.
 */
async function evaluateMany(samples = 100) {
  const candidates = state.model.spec.power_candidates;
  const noise = state.model.spec.noise_power;
  const routers = Number(elements.count.value);
  const layout = elements.layout.value;
  const exact = fullSearchFeasible(routers, candidates.length);

  const ratios = { argmax: [], topn: [], local: [], allMax: [] };
  elements.batch.innerHTML = `<p class="pending">평가 중… 0 / ${samples}</p>`;

  for (let index = 0; index < samples; index += 1) {
    const { routers: routerXy, devices } = LAYOUTS[layout](routers);
    const H = channelMatrix(
      routerXy, devices,
      state.model.spec.channel.pathloss_exponent,
      state.model.spec.channel.min_distance,
    );

    const topn = decide(state.model, H, TOP_N);
    const argmax = decide(state.model, H, 1);
    const local = localSearch(H, candidates, noise, { restarts: 5, seeds: [topn.power] });
    const reference = exact
      ? fullSearch(H, candidates, noise).capacity
      : Math.max(local.capacity, topn.capacity);

    ratios.topn.push(topn.capacity / reference);
    ratios.argmax.push(argmax.capacity / reference);
    ratios.local.push(local.capacity / reference);
    ratios.allMax.push(allMax(H, candidates, noise).capacity / reference);

    if (index % 10 === 9) {
      elements.batch.innerHTML = `<p class="pending">평가 중… ${index + 1} / ${samples}</p>`;
      // Hand the thread back so the progress text actually paints.
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  const describe = (values) => {
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0)
      / Math.max(values.length - 1, 1);
    return { mean, std: Math.sqrt(variance), min: Math.min(...values) };
  };

  const rows = [
    ["GNN + 상위 10개", describe(ratios.topn)],
    ["GNN · 독립 argmax", describe(ratios.argmax)],
    ["국소 탐색", describe(ratios.local)],
    ["All-max", describe(ratios.allMax)],
  ];

  elements.batch.innerHTML =
    `<table><tr><th>방법</th><th>평균</th><th>표준편차</th><th>최악</th></tr>` +
    rows.map(([label, stats]) =>
      `<tr><td>${label}</td><td class="num">${(stats.mean * 100).toFixed(2)}%</td>` +
      `<td class="num">${(stats.std * 100).toFixed(2)}%p</td>` +
      `<td class="num">${(stats.min * 100).toFixed(2)}%</td></tr>`).join("") +
    `</table><p class="pending">라우터 ${routers}개, ${layout === "random" ? "무작위" :
      layout === "dense" ? "밀집 페어링" : "근접 페어링"} 배치 ${samples}개. ` +
    `기준은 ${exact ? "완전탐색 최적해" : "국소 탐색이 찾은 최선"}입니다.</p>`;
}

function nodeAt(event) {
  const target = event.target.closest("[data-kind]");
  if (!target) return null;
  return { kind: target.dataset.kind, index: Number(target.dataset.index) };
}

function pointerPosition(event) {
  const rect = elements.map.getBoundingClientRect();
  return [
    fromView(((event.clientX - rect.left) / rect.width) * VIEW),
    fromView(((event.clientY - rect.top) / rect.height) * VIEW),
  ];
}

function attachEvents() {
  elements.map.addEventListener("pointerdown", (event) => {
    const node = nodeAt(event);
    if (!node) return;
    state.dragging = node;
    elements.map.setPointerCapture(event.pointerId);
  });

  elements.map.addEventListener("pointermove", (event) => {
    if (!state.dragging) return;
    const position = pointerPosition(event);
    const list = state.dragging.kind === "router" ? state.routers : state.devices;
    list[state.dragging.index] = position;
    recompute({ includeSlow: false });
  });

  const release = () => {
    if (!state.dragging) return;
    state.dragging = null;
    recompute({ includeSlow: true });
  };
  elements.map.addEventListener("pointerup", release);
  elements.map.addEventListener("pointercancel", release);

  elements.count.addEventListener("input", () => {
    elements.countLabel.textContent = elements.count.value;
    applyLayout(elements.layout.value, Number(elements.count.value));
    recompute({ includeSlow: true });
  });

  elements.layout.addEventListener("change", () => {
    applyLayout(elements.layout.value, Number(elements.count.value));
    recompute({ includeSlow: true });
  });

  elements.coverage.addEventListener("change", () => {
    state.coverageThreshold = 10 ** (Number(elements.coverage.value) / 10);
    drawCoverage();
    drawResults();   // the chips mark links under the chosen threshold
  });

  elements.shuffle.addEventListener("click", () => {
    applyLayout(elements.layout.value, Number(elements.count.value));
    recompute({ includeSlow: true });
  });

  elements.evaluate.addEventListener("click", async () => {
    elements.evaluate.disabled = true;
    try {
      await evaluateMany();
    } finally {
      elements.evaluate.disabled = false;
    }
  });
}

export async function start() {
  elements.map = document.getElementById("map");
  const display = document.getElementById("coverage");
  display.width = VIEW;
  display.height = VIEW;
  elements.coverageDisplay = display.getContext("2d");
  elements.coverageSource = document.createElement("canvas");
  elements.coverageSource.width = COVERAGE_GRID;
  elements.coverageSource.height = COVERAGE_GRID;
  elements.coverageContext = elements.coverageSource.getContext("2d");
  elements.table = document.getElementById("results");
  elements.power = document.getElementById("power");
  elements.note = document.getElementById("note");
  elements.headline = document.getElementById("headline");
  elements.count = document.getElementById("count");
  elements.countLabel = document.getElementById("countLabel");
  elements.layout = document.getElementById("layout");
  elements.shuffle = document.getElementById("shuffle");
  elements.coverage = document.getElementById("coverageDb");
  elements.batch = document.getElementById("batch");
  elements.evaluate = document.getElementById("evaluate");
  elements.status = document.getElementById("status");

  elements.map.setAttribute("viewBox", `0 0 ${VIEW} ${VIEW}`);
  state.model = await PowerControlModel.load("./model.json");
  elements.status.textContent =
    `모델 로드 완료 — 파라미터 95,941개, 학습 K = ${state.model.spec.trained_on_k.join(", ")}`;

  // Warm the JIT before anything is timed, or the first measurement reported to
  // the user is dominated by compilation rather than by the method.
  const warmup = randomLayout(6);
  const warmupChannel = channelMatrix(
    warmup.routers, warmup.devices,
    state.model.spec.channel.pathloss_exponent,
    state.model.spec.channel.min_distance,
  );
  for (let i = 0; i < 5; i += 1) decide(state.model, warmupChannel, TOP_N);
  localSearch(warmupChannel, state.model.spec.power_candidates, state.model.spec.noise_power,
              { restarts: 1 });
  fullSearch(warmupChannel, state.model.spec.power_candidates, state.model.spec.noise_power);

  // One real full search at a small K calibrates the estimate shown for the
  // router counts where it cannot run.
  const calibration = randomLayout(5);
  const calibrationChannel = channelMatrix(
    calibration.routers, calibration.devices,
    state.model.spec.channel.pathloss_exponent,
    state.model.spec.channel.min_distance,
  );
  const started = performance.now();
  fullSearch(calibrationChannel, state.model.spec.power_candidates,
             state.model.spec.noise_power);
  state.msPerAction = (performance.now() - started)
    / actionCount(5, state.model.spec.power_candidates.length) / 5;

  // Start from the placement the menu shows. This was hard-coded to "random",
  // so the first screen drew a random layout under the label "근접 페어링".
  applyLayout(elements.layout.value, Number(elements.count.value));
  attachEvents();
  recompute({ includeSlow: true });
}
