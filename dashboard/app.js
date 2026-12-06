const { methods, linkLevelMethods, decoding, scaling, gnnSeeds, ratioPreview, samplePowers, topN } =
  window.EXPERIMENT_DATA;
const learnedMethods = methods.slice(0, 4);

// BER and Shannon simulations cover fewer methods than the capacity comparison,
// so those panels draw only the methods that were actually simulated.
const linkLevel = methods.filter((method) => linkLevelMethods.includes(method.name));

function fmt(value, digits = 3) {
  return value.toFixed(digits);
}

function pct(value, digits = 2) {
  return `${(value * 100).toFixed(digits)}%`;
}

// Truncate instead of round, so a ratio of 0.999996 reads 99.999% and only a
// genuine optimum reads 100%.  Rounding would print both as "100.000%".
function pctFloor(value, digits = 3) {
  const scale = 10 ** digits;
  return `${(Math.floor(value * 100 * scale) / scale).toFixed(digits)}%`;
}

function renderCards() {
  document.querySelector("#methodCards").innerHTML = learnedMethods
    .map(
      (method) => `
        <article class="card">
          <div class="method-name">
            <span class="dot" style="background:${method.color}"></span>
            ${method.name}
          </div>
          <div class="big">${fmt(method.ratio)}</div>
          <p class="meta">
            Avg capacity ${fmt(method.capacity)}<br />
            Active links ${method.active === null ? "—" : fmt(method.active)}
          </p>
        </article>
      `,
    )
    .join("");
}

function renderBars(selector, rows, key, maxValue, formatter = (v) => fmt(v)) {
  document.querySelector(selector).innerHTML = rows
    .map(
      (method) => `
        <div class="bar-row">
          <strong>${method.name}</strong>
          <div class="track">
            <div class="fill" style="width:${Math.min((method[key] / maxValue) * 100, 100)}%; background:${method.color}"></div>
          </div>
          <span class="value">${formatter(method[key])}</span>
        </div>
      `,
    )
    .join("");
}

function renderSmallBars(selector, rows, key, maxValue, formatter = (v) => fmt(v)) {
  document.querySelector(selector).innerHTML = rows
    .map(
      (method) => `
        <div class="small-row">
          <strong>${method.name}</strong>
          <div class="track">
            <div class="fill" style="width:${Math.min((method[key] / maxValue) * 100, 100)}%; background:${method.color}"></div>
          </div>
          <span class="value">${formatter(method[key])}</span>
        </div>
      `,
    )
    .join("");
}

// The decoding panel zooms in: every bar would look identical on a 0-1 axis
// because the interesting differences live in the last few percent.
const DECODE_FLOOR = 0.5;

function decodeWidth(ratio) {
  return Math.max(0, Math.min((ratio - DECODE_FLOOR) / (1 - DECODE_FLOOR), 1)) * 100;
}

// A +/- one standard deviation whisker drawn inside the bar's track.  When the
// spread is tiny the two caps collapse into one tick, which is exactly the
// point this panel is making about top-N decoding.
function whisker(mean, std) {
  if (std === null) return "";
  const left = decodeWidth(mean - std);
  const width = Math.max(decodeWidth(mean + std) - left, 0.4);
  return `<div class="whisker" style="left:${left}%; width:${width}%"></div>`;
}

function renderDecoding() {
  document.querySelector("#decodeTopN").textContent = topN;
  document.querySelector("#decodeBars").innerHTML = decoding
    .map(
      (method) => `
        <div class="decode-row">
          <strong>${method.name}</strong>
          <div class="decode-bars">
            <div class="track" title="라우터별 argmax · 단일 실행 ${pct(method.singleArgmax)}">
              <div class="fill" style="width:${decodeWidth(method.argmax)}%; background:${method.color}; opacity:0.4"></div>
              ${whisker(method.argmax, method.argmaxStd)}
            </div>
            <div class="track" title="상위 ${topN}개 재채점 · 단일 실행 ${pct(method.singleTopn)}">
              <div class="fill" style="width:${decodeWidth(method.topn)}%; background:${method.color}"></div>
              ${whisker(method.topn, method.topnStd)}
            </div>
          </div>
          <span class="value">
            ${pct(method.argmax)} → ${pct(method.topn)}
            <span class="gain">+${method.gain.toFixed(2)}%p</span>
            ${method.argmaxStd === null ? "" : `<span class="spread">± ${pct(method.argmaxStd, 3)} → ± ${pct(method.topnStd, 3)}</span>`}
          </span>
        </div>
      `,
    )
    .join("");
}

// Seed spread of the GNN across router counts.  Two series, each with a shaded
// +/- one standard deviation band; the top-N band is so thin it reads as a line.
function renderGnnSeeds() {
  const panel = document.querySelector("#gnnSeedPanel");
  if (!gnnSeeds.length) {
    panel.remove();
    return;
  }
  document.querySelector("#gnnSeedTopN").textContent = topN;
  document.querySelector("#gnnSeedCount").textContent = gnnSeeds[0].seeds;

  const width = 940;
  const height = 320;
  const pad = { top: 20, right: 24, bottom: 44, left: 62 };
  const chartW = width - pad.left - pad.right;
  const chartH = height - pad.top - pad.bottom;
  const yMin = 0.9925;
  const yMax = 1.0005;
  const x = (i) => pad.left + (i / (gnnSeeds.length - 1)) * chartW;
  const y = (v) => pad.top + ((yMax - Math.min(v, yMax)) / (yMax - yMin)) * chartH;

  const grid = [0.993, 0.995, 0.997, 0.999, 1.0]
    .map(
      (v) => `
        <line x1="${pad.left}" y1="${y(v)}" x2="${width - pad.right}" y2="${y(v)}" stroke="#d8e0e7" />
        <text x="8" y="${y(v) + 5}" fill="#617080" font-size="13">${(v * 100).toFixed(1)}%</text>
      `,
    )
    .join("");

  const series = [
    { key: "argmax", std: "argmaxStd", name: "라우터별 argmax", color: "#d6455d" },
    { key: "topn", std: "topnStd", name: `상위 ${topN}개 재채점`, color: "#1d4ed8" },
  ];

  const plots = series
    .map((item) => {
      const upper = gnnSeeds.map((row, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(row[item.key] + row[item.std])}`);
      const lower = gnnSeeds
        .map((row, i) => `${x(i)} ${y(row[item.key] - row[item.std])}`)
        .reverse();
      const band = `<path d="${upper.join(" ")} L ${lower.join(" L ")} Z" fill="${item.color}" opacity="0.18" />`;
      const line = gnnSeeds
        .map((row, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(row[item.key])}`)
        .join(" ");
      const dots = gnnSeeds
        .map((row, i) => `<circle cx="${x(i)}" cy="${y(row[item.key])}" r="4" fill="${item.color}" />`)
        .join("");
      return `${band}<path d="${line}" fill="none" stroke="${item.color}" stroke-width="3" />${dots}`;
    })
    .join("");

  const trainedUpTo = 8; // the model was trained on K = 4..8
  const boundary = x(gnnSeeds.findIndex((row) => row.k === trainedUpTo) + 0.5);
  const divider = `
    <line x1="${boundary}" y1="${pad.top}" x2="${boundary}" y2="${height - pad.bottom}"
          stroke="#94a3b8" stroke-dasharray="5 4" />
    <text x="${boundary + 8}" y="${pad.top + 14}" fill="#617080" font-size="12">외삽 →</text>`;

  const labels = gnnSeeds
    .map((row, i) => `<text x="${x(i)}" y="${height - 16}" text-anchor="middle" fill="#617080" font-size="13">K=${row.k}</text>`)
    .join("");

  document.querySelector("#gnnSeedChart").innerHTML = `${grid}${divider}${plots}${labels}`;
  document.querySelector("#gnnSeedLegend").innerHTML = series
    .map((item) => `<span><i style="background:${item.color}"></i>${item.name}</span>`)
    .join("");

  const meanStd = (key) =>
    gnnSeeds.reduce((total, row) => total + row[key], 0) / gnnSeeds.length;
  const argmaxSpread = meanStd("argmaxStd");
  const topnSpread = meanStd("topnStd");
  document.querySelector("#gnnSeedRatio").textContent =
    `${pct(argmaxSpread, 4)} → ${pct(topnSpread, 4)} (${(argmaxSpread / topnSpread).toFixed(0)}배 감소)`;
}

// Full search at K = 20 would take 9.3 million seconds, so plain seconds are
// unreadable: show whatever unit keeps the number human-sized.
function duration(seconds) {
  if (seconds < 1) return `${(seconds * 1000).toFixed(1)} ms`;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(1)} 분`;
  if (seconds < 86400) return `${(seconds / 3600).toFixed(1)} 시간`;
  if (seconds < 86400 * 365) return `${(seconds / 86400).toFixed(1)} 일`;
  return `${(seconds / (86400 * 365)).toFixed(1)} 년`;
}

function renderScaling() {
  const panel = document.querySelector("#scalingPanel");
  if (!scaling.length) {
    panel.remove();
    return;
  }
  document.querySelector("#scalingTopN").textContent = topN;
  const header = `
    <tr>
      <th>조건</th><th>K</th><th>링크 SIR</th>
      <th>argmax</th><th>상위 ${topN}개</th><th>국소 탐색</th>
      <th>모델</th><th>국소 탐색</th><th>전수 탐색</th>
    </tr>`;
  const body = scaling
    .map((row) => {
      // K = 6 is the only router count the model was trained on; everything
      // below is extrapolation.
      const trained = row.k === 6;
      const best = Math.max(row.topn, row.localSearch);
      const mark = (value) =>
        `<td class="num${value >= best - 1e-9 ? " best" : ""}">${pctFloor(value)}</td>`;
      return `
        <tr class="${trained ? "trained" : ""}${row.realistic ? "" : " worstcase"}">
          <td>${row.condition}${row.realistic ? "" : " <span class='tag muted'>최악</span>"}</td>
          <td class="num">${row.k}${trained ? " <span class='tag'>학습</span>" : ""}</td>
          <td class="num">${row.sirDb.toFixed(1)} dB</td>
          <td class="num dim">${pctFloor(row.argmax)}</td>
          ${mark(row.topn)}
          ${mark(row.localSearch)}
          <td class="num">${row.modelMs.toFixed(2)} ms</td>
          <td class="num dim">${row.localSearchMs.toFixed(1)} ms</td>
          <td class="num dim">${duration(row.fullSearchSeconds)}</td>
        </tr>`;
    })
    .join("");
  document.querySelector("#scalingTable").innerHTML = header + body;
}

function renderTrace() {
  const svg = document.querySelector("#ratioTrace");
  const width = 940;
  const height = 360;
  const pad = { top: 22, right: 30, bottom: 46, left: 56 };
  const chartW = width - pad.left - pad.right;
  const chartH = height - pad.top - pad.bottom;
  const yMin = 0;
  const yMax = 1.02;
  const x = (i) => pad.left + (i / (ratioPreview.length - 1)) * chartW;
  const y = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * chartH;
  const series = [
    { key: "full", name: "Full-search", color: "#2563eb" },
    { key: "supervised", name: "Supervised DNN", color: "#07966f" },
    { key: "unsupervised", name: "Unsupervised DNN", color: "#b7791f" },
    { key: "dqn", name: "DQN", color: "#d6455d" },
  ];

  const grid = [0, 0.25, 0.5, 0.75, 1]
    .map(
      (v) => `
        <line x1="${pad.left}" y1="${y(v)}" x2="${width - pad.right}" y2="${y(v)}" stroke="#d8e0e7" />
        <text x="14" y="${y(v) + 5}" fill="#617080" font-size="13">${v.toFixed(2)}</text>
      `,
    )
    .join("");
  const paths = series
    .map((item) => {
      const d = ratioPreview
        .map((row, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(row[item.key])}`)
        .join(" ");
      const dots = ratioPreview
        .map((row, i) => `<circle cx="${x(i)}" cy="${y(row[item.key])}" r="4.5" fill="${item.color}" />`)
        .join("");
      return `<path d="${d}" fill="none" stroke="${item.color}" stroke-width="3.5" />${dots}`;
    })
    .join("");
  const labels = ratioPreview
    .map((row, i) => `<text x="${x(i)}" y="${height - 15}" text-anchor="middle" fill="#617080" font-size="13">S${row.sample}</text>`)
    .join("");

  svg.innerHTML = `${grid}${paths}${labels}`;
  document.querySelector("#traceLegend").innerHTML = series
    .map((item) => `<span><i style="background:${item.color}"></i>${item.name}</span>`)
    .join("");
}

function powerBg(value) {
  if (value <= 0) return "#edf2f7";
  const alpha = 0.2 + value * 0.44;
  return `rgba(37, 99, 235, ${alpha.toFixed(2)})`;
}

function renderPowers() {
  document.querySelector("#powerList").innerHTML = samplePowers
    .map(
      (method) => `
        <div class="power-method">
          <div class="power-title">
            <span>${method.name}</span>
            <span style="color:${method.color}">ratio ${fmt(method.ratio)}</span>
          </div>
          <div class="power-cells">
            ${method.powers
              .map((p, i) => `<span class="power-cell" style="background:${powerBg(p)}" title="Router ${i + 1}">${p === 0 ? "off" : p.toFixed(2)}</span>`)
              .join("")}
          </div>
        </div>
      `,
    )
    .join("");
}

renderCards();
renderDecoding();
renderBars("#ratioBars", methods, "ratio", 1);
renderSmallBars("#activeBars", linkLevel, "active", 6, (v) => fmt(v, 2));
renderGnnSeeds();
renderScaling();
renderTrace();
renderPowers();
renderSmallBars("#berBars", linkLevel, "ber", 0.4, (v) => v.toExponential(2));
renderSmallBars("#shannonBars", linkLevel, "reliableBits", 80000, (v) => Math.round(v).toLocaleString());
