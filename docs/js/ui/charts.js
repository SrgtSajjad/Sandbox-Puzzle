/**
 * Lightweight zero-dependency SVG chart renderers for Sandbox trajectories,
 * GA convergence curves, and solver benchmark comparisons.
 */

export function renderLineChart(container, { title = "", series = [], xLabel = "Step", yLabel = "Value", height = 180 } = {}) {
  if (!series || series.length === 0 || series[0].values.length === 0) {
    container.innerHTML = `<div class="muted" style="padding:14px;text-align:center;">No trajectory data yet.</div>`;
    return;
  }
  const width = 560;
  const padL = 42;
  const padR = 14;
  const padT = 18;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allVals = series.flatMap((s) => s.values);
  let minY = Math.min(...allVals);
  let maxY = Math.max(...allVals);
  if (minY === maxY) {
    minY = Math.max(0, minY - 1);
    maxY = maxY + 1;
  }
  const maxX = Math.max(1, ...series.map((s) => s.values.length - 1));

  const mapX = (i) => padL + (i / maxX) * plotW;
  const mapY = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

  let paths = "";
  for (const s of series) {
    const pts = s.values.map((v, i) => `${mapX(i).toFixed(1)},${mapY(v).toFixed(1)}`).join(" ");
    paths += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts}" />`;
  }

  const legend = series
    .map((s) => `<span style="display:inline-flex;align-items:center;gap:4px;margin-right:10px;font-size:0.74rem;"><i style="width:10px;height:3px;background:${s.color};display:inline-block;"></i>${s.label}</span>`)
    .join("");

  container.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-bottom:4px;">
      <strong style="font-size:0.78rem;">${title}</strong>
      <div>${legend}</div>
    </div>
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;height:auto;display:block;background:var(--surface-alt);border-radius:8px;border:1px solid var(--border);">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--border)" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--border)" />
      <text x="${padL - 5}" y="${padT + 9}" text-anchor="end" font-size="10" fill="var(--muted)">${Math.round(maxY)}</text>
      <text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="10" fill="var(--muted)">${Math.round(minY)}</text>
      <text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="10" fill="var(--muted)">${xLabel} (0..${maxX})</text>
      ${paths}
    </svg>
  `;
}

export function renderBarChart(container, { title = "", items = [], height = 220 } = {}) {
  if (!items || items.length === 0) {
    container.innerHTML = `<div class="muted" style="padding:14px;">Run comparison to populate chart.</div>`;
    return;
  }
  const maxVal = Math.max(1, ...items.map((x) => x.value));
  const barsHtml = items
    .map((it) => {
      const pct = Math.min(100, Math.round((it.value / maxVal) * 100));
      return `
        <div style="display:grid;grid-template-columns:135px 1fr 64px;align-items:center;gap:8px;margin:5px 0;font-size:0.77rem;">
          <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${it.label}</span>
          <div style="height:10px;background:var(--surface-alt);border-radius:999px;overflow:hidden;border:1px solid var(--border);">
            <div style="width:${pct}%;height:100%;background:${it.color || "var(--accent)"};"></div>
          </div>
          <span class="mono" style="text-align:right;">${it.display || it.value}</span>
        </div>`;
    })
    .join("");

  container.innerHTML = `<div class="card"><div class="card-title">${title}</div>${barsHtml}</div>`;
}
