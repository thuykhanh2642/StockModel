// Chart styling, drawing tools and custom indicators for KLineChart.
const kc = window.klinecharts;

// The chart paints its own colours. Everything reads COLOR when it draws, so a theme can change live.
const THEMES = {
  dark: {
    ground: '#0f1b29', grid: '#1c2e41', line: '#294158', navy: '#cfe0f0', ink: '#e6eef6', ink2: '#a3b8cd',
    rise: '#4796d8', fall: '#dd7a33', steel: '#8aa5c0', riseText: '#7dbdf2', fallText: '#f6a368', fallTag: '#dd7a33',
    violet: '#9a7bf0', green: '#1fa58d', pink: '#e0567f', tag: '#2d5c8f', onTag: '#ffffff', onColor: '#0f1b29',
  },
  light: {
    ground: '#fbfcfe', grid: '#e4ecf4', line: '#cfdcea', navy: '#12355b', ink: '#12263d', ink2: '#48607a',
    rise: '#2f7fc1', fall: '#d9631a', steel: '#587592', riseText: '#1c5f97', fallText: '#9a3f07', fallTag: '#b8500f',
    violet: '#8a4fd0', green: '#008a75', pink: '#c23a78', tag: '#12355b', onTag: '#ffffff', onColor: '#ffffff',
  },
};
export const COLOR = { ...THEMES.dark };
// Compared stocks: distinct from rise, fall and the moving averages.
export const compareColor = (n) => [COLOR.green, COLOR.violet, COLOR.pink][n];
export const COMPARE_LIMIT = 3;
// Drawings are saved with their daytime colour, which also names it. shade() gives today's version.
export const INKS = [
  ['Blue', '#2f7fc1', 'rise'], ['Orange', '#d9631a', 'fall'], ['Green', '#008a75', 'green'], ['Violet', '#8a4fd0', 'violet'], ['Ink', '#12355b', 'navy'],
];
export const shade = (saved) => COLOR[INKS.find(([, hex]) => hex === saved)?.[2]] ?? saved;
export function setChartTheme(name) { Object.assign(COLOR, THEMES[name]); }
const FONT = '"Libre Franklin", "Segoe UI", sans-serif';
const alpha = (hex, a) => hex + Math.round(a * 255).toString(16).padStart(2, '0');

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
export function longDate(t) {
  const d = new Date(t);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}
export const signed = (n, digits = 2) => `${n > 0 ? '+' : n < 0 ? '\u2212' : ''}${Math.abs(n).toFixed(digits)}`;

/* ---------- look ---------- */

const lineColors = () => [COLOR.navy, COLOR.steel, COLOR.violet, COLOR.green];
export function chartStyles() {
  const text = { family: FONT, size: 12, weight: 400, color: COLOR.ink2 };
  const legend = { ...text, marginLeft: 8, marginTop: 4, marginRight: 4, marginBottom: 2 };
  const tag = { ...text, color: COLOR.onTag, backgroundColor: COLOR.tag, borderColor: COLOR.tag, borderRadius: 3, paddingLeft: 6, paddingRight: 6, paddingTop: 4, paddingBottom: 4 };
  const { rise, fall } = COLOR;
  return {
  grid: { horizontal: { color: COLOR.grid, style: 'solid' }, vertical: { show: false } },
  candle: {
    bar: {
      upColor: rise, downColor: fall, noChangeColor: COLOR.steel, upBorderColor: rise, downBorderColor: fall,
      noChangeBorderColor: COLOR.steel, upWickColor: rise, downWickColor: fall, noChangeWickColor: COLOR.steel,
    },
    area: { lineSize: 2, lineColor: rise, smooth: false, value: 'close', backgroundColor: [{ offset: 0, color: alpha(rise, .14) }, { offset: 1, color: alpha(rise, .02) }], point: { show: false } },
    priceMark: {
      high: { color: COLOR.ink2, textFamily: FONT, textSize: 12 }, low: { color: COLOR.ink2, textFamily: FONT, textSize: 12 },
      last: { upColor: rise, downColor: COLOR.fallTag, noChangeColor: COLOR.steel, line: { style: 'dashed', dashedValue: [4, 4] }, text: { ...tag, color: COLOR.onColor, backgroundColor: undefined, borderColor: undefined } },
    },
    tooltip: {
      title: { show: false },
      legend: {
        ...legend,
        template: ({ prev, current: c }) => {
          if (!c) return [];
          const move = prev ? (c.close / prev.close - 1) * 100 : 0;
          const v = (label, value) => ({ title: `${label} `, value: { text: value, color: COLOR.ink } });
          return [
            { title: '', value: { text: longDate(c.timestamp), color: COLOR.ink } },
            v('Open', c.open.toFixed(2)), v('High', c.high.toFixed(2)), v('Low', c.low.toFixed(2)), v('Close', c.close.toFixed(2)),
            { title: '', value: { text: `${signed(move)}%`, color: move < 0 ? COLOR.fallText : COLOR.riseText } },
          ];
        },
      },
    },
  },
  indicator: {
    ohlc: { upColor: alpha(rise, .7), downColor: alpha(fall, .7), noChangeColor: COLOR.steel },
    bars: [{ upColor: alpha(rise, .55), downColor: alpha(fall, .55), noChangeColor: COLOR.steel }],
    lines: lineColors().map((color) => ({ color, size: 2, style: 'solid', smooth: false, dashedValue: [2, 2] })),
    circles: [{ upColor: rise, downColor: fall, noChangeColor: COLOR.steel }],
    lastValueMark: { show: false },
    tooltip: { title: { ...legend, color: COLOR.ink, weight: 600, showParams: true }, legend },
  },
  xAxis: { axisLine: { color: COLOR.line }, tickLine: { show: false }, tickText: text },
  yAxis: { axisLine: { show: false }, tickLine: { show: false }, tickText: text },
  separator: { size: 1, color: COLOR.line, activeBackgroundColor: alpha(rise, .15) },
  crosshair: {
    horizontal: { line: { color: COLOR.steel, style: 'dashed' }, text: tag, features: [] },
    vertical: { line: { color: COLOR.steel, style: 'dashed' }, text: tag },
  },
};
}

export function createChart(element) {
  return kc.init(element, {
    timezone: 'UTC',
    styles: chartStyles(),
    hotkey: { enabled: false },
    zoomAnchor: { main: 'cursor', xAxis: 'last_bar' },
    layout: { barSpaceLimit: { min: 0.1, max: 80 } },
    formatter: {
      formatDate: ({ timestamp, template, type }) => {
        const d = new Date(timestamp);
        if (type !== 'xAxis') return longDate(timestamp);
        if (template === 'YYYY') return String(d.getUTCFullYear());
        if (template.startsWith('YYYY') && !template.includes('DD')) return `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
        return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`;
      },
    },
  });
}

/* ---------- drawing tools ---------- */

export const TOOLS = [
  { id: 'cursor', icon: 'cursor', label: 'Select and pan', key: 'Esc' },
  null,
  { id: 'segment', icon: 'trend', label: 'Trend line', key: 'T', hint: 'Click the start, then the end' },
  { id: 'rayLine', icon: 'ray', label: 'Ray', hint: 'Click the start, then the direction' },
  { id: 'horizontalStraightLine', icon: 'hline', label: 'Horizontal line', key: 'H', hint: 'Click a price level' },
  { id: 'verticalStraightLine', icon: 'vline', label: 'Vertical line', key: 'V', hint: 'Click a date' },
  { id: 'priceChannelLine', icon: 'channel', label: 'Channel', hint: 'Click two points for the line, then set the width' },
  { id: 'fibonacciLine', icon: 'fib', label: 'Fibonacci retracement', hint: 'Click the swing start, then the swing end' },
  null,
  { id: 'smBand', icon: 'band', label: 'Highlight dates', key: 'D', hint: 'Click the first date, then the last' },
  { id: 'smBox', icon: 'box', label: 'Highlight area', key: 'A', hint: 'Click one corner, then the opposite corner' },
  { id: 'brush', icon: 'brush', label: 'Freehand', key: 'B', hint: 'Hold the mouse button and draw' },
  { id: 'smNote', icon: 'note', label: 'Note', key: 'N', hint: 'Click where the note should point' },
  null,
  { id: 'smMeasure', icon: 'measure', label: 'Measure', key: 'R', hint: 'Click the start, then the end' },
  { id: 'smRisk', icon: 'risk', label: 'Risk and reward', hint: 'Click the entry price, then the stop, then the target' },
];

const colorOf = (overlay) => shade(overlay.extendData?.color ?? INKS[0][1]);
export const overlayStyles = (saved, color = shade(saved)) => ({
  line: { color, size: 2 },
  point: { color, borderColor: alpha(color, .25), activeColor: color, activeBorderColor: alpha(color, .3) },
  text: { color: COLOR.onColor, backgroundColor: color, borderColor: color, family: FONT, size: 12 },
  rect: { color: alpha(color, .15), borderColor: color },
});
const label = (x, y, value, color, more = {}) => ({
  type: 'text', ignoreEvent: true,
  attrs: { x, y, text: value, align: 'center', baseline: 'bottom', ...more },
  styles: { color: COLOR.onColor, backgroundColor: color, borderColor: color, family: FONT, size: 12, borderRadius: 3, paddingLeft: 6, paddingRight: 6, paddingTop: 4, paddingBottom: 4 },
});
const area = (x1, y1, x2, y2, color, fill = .14, stroke = true) => ({
  type: 'rect',
  attrs: { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1) },
  styles: { style: stroke ? 'stroke_fill' : 'fill', color: alpha(color, fill), borderColor: alpha(color, .7), borderSize: 1 },
});
// A drawing made on daily bars can start between weekly ones: use the bar that covers its date.
export function barIndex(chart, point) {
  const data = chart.getDataList();
  if (data[point.dataIndex]?.timestamp === point.timestamp) return point.dataIndex;
  return Math.max(0, data.findLastIndex((b) => b.timestamp <= point.timestamp));
}
const barsBetween = (chart, [a, b]) => Math.abs(barIndex(chart, b) - barIndex(chart, a));
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

const register = (name, clicks, createPointFigures) => kc.registerOverlay({
  name, totalStep: clicks + 1, needDefaultPointFigure: true, needDefaultXAxisFigure: true, needDefaultYAxisFigure: true, createPointFigures,
});

register('smBand', 2, ({ chart, overlay, coordinates: c, bounding }) => {
  if (c.length < 2) return [];
  const color = colorOf(overlay), data = chart.getDataList();
  const [i, j] = overlay.points.slice(0, 2).map((p) => barIndex(chart, p)).sort((a, b) => a - b);
  const from = data[Math.max(i, 0)], to = data[Math.min(j, data.length - 1)];
  const figures = [area(c[0].x, 0, c[1].x, bounding.height, color, .16, false)];
  if (from && to) {
    const move = (to.close / from.close - 1) * 100;
    figures.push(label((c[0].x + c[1].x) / 2, bounding.height - 10, `${signed(move)}% over ${plural(j - i, 'bar')}`, color));
  }
  return figures;
});

register('smBox', 2, ({ overlay, coordinates: c }) =>
  c.length < 2 ? [] : [area(c[0].x, c[0].y, c[1].x, c[1].y, colorOf(overlay), .18)]);

register('smMeasure', 2, ({ chart, overlay, coordinates: c }) => {
  if (c.length < 2) return [];
  const [a, b] = overlay.points, diff = b.value - a.value, color = diff < 0 ? COLOR.fall : COLOR.rise;
  const top = Math.min(c[0].y, c[1].y);
  return [
    area(c[0].x, c[0].y, c[1].x, c[1].y, color, .12),
    label((c[0].x + c[1].x) / 2, top > 40 ? top - 6 : Math.max(c[0].y, c[1].y) + 30,
      `${signed(diff)}  (${signed(diff / a.value * 100)}%)  ${plural(barsBetween(chart, overlay.points), 'bar')}`, diff < 0 ? COLOR.fallTag : color),
  ];
});

register('smRisk', 3, ({ overlay, coordinates: c, bounding }) => {
  if (c.length < 2) return [];
  const [entry, stop, target] = overlay.points;
  const x1 = c[0].x, x2 = Math.max(x1 + 120, ...c.slice(1).map((p) => p.x)), mid = (x1 + x2) / 2;
  const below = (y, up) => Math.min(bounding.height - 4, up ? y - 4 : y + 28);
  const risk = Math.abs(entry.value - stop.value);
  const pct = (v) => `${signed((v / entry.value - 1) * 100)}%`;
  const figures = [area(x1, c[0].y, x2, c[1].y, COLOR.fall, .16), label(mid, below(c[1].y, c[1].y < c[0].y), `Stop ${stop.value.toFixed(2)}  ${pct(stop.value)}`, COLOR.fallTag)];
  if (c.length > 2) {
    const wrongSide = (target.value - entry.value) * (stop.value - entry.value) >= 0;
    const ratio = risk ? Math.abs(target.value - entry.value) / risk : 0;
    figures.push(
      area(x1, c[0].y, x2, c[2].y, COLOR.rise, .16),
      label(mid, below(c[2].y, c[2].y < c[0].y), wrongSide ? 'Target is on the same side as the stop' : `Target ${target.value.toFixed(2)}  ${pct(target.value)}`, COLOR.rise),
    );
    if (!wrongSide) figures.push(label(mid, c[0].y + 11, `Reward ${ratio.toFixed(2)} × risk`, COLOR.navy));
  }
  return figures;
});

register('smNote', 1, ({ overlay, coordinates: c }) => {
  const color = colorOf(overlay), { x, y } = c[0], up = y > 60, tip = up ? y - 28 : y + 28;
  return [
    { type: 'line', attrs: { coordinates: [{ x, y }, { x, y: tip }] }, styles: { color, size: 1 } },
    { ...label(x, tip, overlay.extendData?.text || 'Note', color, { baseline: up ? 'bottom' : 'top' }), ignoreEvent: false },
  ];
});

/* ---------- indicators ---------- */

// getVisibleRange() counts blank space on the right as bars; realFrom does not.
export function inView(chart) {
  const { to, realFrom } = chart.getVisibleRange();
  return [realFrom > 0 ? realFrom + 1 : 0, Math.max(0, to)];
}

// The library deep-copies extendData, which breaks a Map, so lookups go in as functions.

// The signature strip: one tick per holdout day, on the price chart's own dates.
kc.registerIndicator({
  name: 'CALLS', shortName: 'Model calls', calcParams: [], minValue: 0, maxValue: 2,
  figures: [{ key: 'row', type: 'none' }],
  calc: (bars, indicator) => bars.map((b) => indicator.extendData?.callOn(b.timestamp) ?? {}),
  createTooltipDataSource: ({ indicator, crosshair, chart }) => {
    const all = indicator.extendData;
    const seen = indicator.result.slice(...inView(chart)).filter((d) => d.hit !== undefined);
    const day = indicator.result[crosshair.dataIndex ?? -1];
    let value = 'None on these dates. Choose All to see them.';
    if (seen.length) value = `${seen.filter((d) => d.hit).length} of ${seen.length} right in view`;
    if (day?.hit !== undefined && crosshair.paneId) value = `Called ${day.calledUp ? 'up' : 'down'}, went ${day.wentUp ? 'up' : 'down or flat'}`;
    return { name: 'Model calls', calcParamsText: '', features: [], legends: all ? [{ title: '', value: { text: value, color: COLOR.ink2 } }] : [] };
  },
  draw: ({ ctx, chart, indicator, bounding, xAxis }) => {
    const { from, to } = chart.getVisibleRange();
    const space = chart.getBarSpace(), width = Math.max(1, Math.min(space.gapBar, 14));
    const top = 26, row = Math.max(5, (bounding.height - top - 8) / 2);
    for (let i = Math.max(0, from); i < Math.min(to, indicator.result.length); i++) {
      const { hit } = indicator.result[i];
      if (hit === undefined) continue;
      ctx.fillStyle = hit ? COLOR.rise : COLOR.fall;
      ctx.fillRect(xAxis.convertToPixel(i) - width / 2, hit ? top : top + row + 2, width, row);
    }
    return true;
  },
});
export function callTicks({ bounding }) {
  const top = 26, row = Math.max(5, (bounding.height - top - 8) / 2);
  return [{ coord: top + row / 2, value: 1, text: 'Hit' }, { coord: top + row * 1.5 + 2, value: 0, text: 'Miss' }];
}

// Where the next close should land four times in five, drawn in the empty slot after the last bar.
kc.registerIndicator({
  name: 'RANGE', series: 'price', precision: 2, calcParams: [],
  // Listed so the price axis makes room for them; draw() does the drawing.
  figures: ['low', 'high', 'nextLow', 'nextHigh'].map((key) => ({ key, type: 'none' })),
  calc: (bars, { extendData: e }) => bars.map((b, i) => {
    const [low, high] = e?.past?.(b.timestamp) ?? [];
    return { ...(low === undefined ? {} : { low, high }), ...(i === bars.length - 1 && e ? { nextLow: e.low, nextHigh: e.high } : {}) };
  }),
  createTooltipDataSource: ({ indicator, crosshair }) => {
    const at = crosshair.paneId ? indicator.result[crosshair.dataIndex] : undefined;
    const e = indicator.extendData;
    const text = (low, high) => `${low.toFixed(2)} to ${high.toFixed(2)}`;
    const [title, value] = at?.low !== undefined ? ['Expected that day ', text(at.low, at.high)] : [e?.today ? 'Expected at today\'s close ' : 'Expected next day ', e ? text(e.low, e.high) : ''];
    return { name: '', calcParamsText: '', features: [], legends: [{ title: { text: title, color: COLOR.ink2 }, value: { text: value, color: COLOR.ink } }] };
  },
  draw: ({ ctx, chart, indicator, xAxis, yAxis }) => {
    const { from, to } = chart.getVisibleRange(), result = indicator.result;
    const width = Math.max(4, chart.getBarSpace().gapBar);
    ctx.fillStyle = alpha(COLOR.navy, .1);
    ctx.beginPath();
    let edge = [];
    const close = () => {
      if (edge.length > 1) {
        edge.forEach(([x, high], i) => (i ? ctx.lineTo(x, high) : ctx.moveTo(x, high)));
        [...edge].reverse().forEach(([x, , low]) => ctx.lineTo(x, low));
        ctx.closePath();
      }
      edge = [];
    };
    for (let i = Math.max(0, from - 1); i < Math.min(to + 1, result.length); i++) {
      const { low, high } = result[i] ?? {};
      if (low === undefined) close();
      else edge.push([xAxis.convertToPixel(i), yAxis.convertToPixel(high), yAxis.convertToPixel(low)]);
    }
    close();
    ctx.fill();
    const last = result[result.length - 1];
    if (last?.nextLow !== undefined && to >= result.length) {
      const x = xAxis.convertToPixel(result.length), top = yAxis.convertToPixel(last.nextHigh), bottom = yAxis.convertToPixel(last.nextLow);
      ctx.fillStyle = alpha(COLOR.navy, .22);
      ctx.fillRect(x - width / 2, top, width, bottom - top);
      ctx.fillStyle = COLOR.navy;
      ctx.fillRect(x - width / 2 - 1, top - 1, width + 2, 2);
      ctx.fillRect(x - width / 2 - 1, bottom - 1, width + 2, 2);
    }
    return true;
  },
});

// Other stocks, rebased to the main stock at the left edge of the view.
[0, 1, 2].forEach((n) => kc.registerIndicator({
  name: `COMPARE${n}`, series: 'price', precision: 2, calcParams: [],
  figures: [{ key: 'v', title: '', type: 'line', styles: () => ({ color: compareColor(n) }) }],
  calc: (bars, { extendData }) => {
    if (!extendData) return bars.map(() => ({}));
    const { closeOn, anchor } = extendData;
    let last, base, own;
    return bars.map((b) => {
      last = closeOn(b.timestamp) ?? last;
      if (last === undefined) return {};
      if (base === undefined && b.timestamp >= anchor) { base = last; own = b.close; }
      return base === undefined ? {} : { v: own * last / base, pct: (last / base - 1) * 100 };
    });
  },
  createTooltipDataSource: ({ indicator, crosshair, chart }) => {
    const at = indicator.result[Math.min(crosshair.dataIndex ?? Infinity, chart.getVisibleRange().to - 1, indicator.result.length - 1)];
    return {
      name: '', calcParamsText: '', features: [],
      legends: [{ title: { text: `${indicator.extendData?.symbol ?? ''} `, color: compareColor(n) }, value: { text: at?.pct === undefined ? 'no prices here' : `${signed(at.pct)}%`, color: COLOR.ink } }],
    };
  },
}));

kc.registerIndicator({
  name: 'ATR', shortName: 'ATR', calcParams: [14], precision: 2,
  figures: [{ key: 'atr', title: '', type: 'line' }],
  calc: (bars, { calcParams: [n] }) => {
    let atr = 0;
    return bars.map((b, i) => {
      const prev = bars[i - 1]?.close ?? b.open;
      const tr = Math.max(b.high - b.low, Math.abs(b.high - prev), Math.abs(b.low - prev));
      atr = i < n ? (atr * i + tr) / (i + 1) : (atr * (n - 1) + tr) / n;
      return i >= n - 1 ? { atr } : {};
    });
  },
});

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });
const plain = (v) => (Math.abs(v) >= 1e5 ? compact.format(v) : v.toFixed(2));
// Reads "Name  value  Label value", with each label in its line's colour.
const readout = (name, parts) => ({ indicator, crosshair }) => {
  const at = indicator.result[crosshair.dataIndex ?? indicator.result.length - 1] ?? indicator.result.at(-1) ?? {};
  const settings = indicator.calcParams.length ? ` (${indicator.calcParams.join(', ')})` : '';
  return {
    name: `${name}${settings}`, calcParamsText: '', features: [],
    legends: parts(indicator, lineColors()).map(([key, title, color = COLOR.ink2]) => ({
      title: { text: title ? `${title} ` : '', color }, value: { text: Number.isFinite(at[key]) ? plain(at[key]) : 'n/a', color: COLOR.ink },
    })),
  };
};
const extra = (name, parts, more) => ({ precision: 2, createTooltipDataSource: readout(name, parts), ...more });

export const INDICATORS = [
  { id: 'MA', label: 'Moving averages', params: [20, 60], main: true },
  { id: 'EMA', label: 'Exponential averages', params: [12, 26], main: true },
  { id: 'BOLL', label: 'Bollinger bands', params: [20, 2], main: true, exact: true },
  { id: 'SAR', label: 'Parabolic SAR', main: true },
  { id: 'VOL', label: 'Volume', params: [20], height: 84,
    extra: extra('Volume', (ind, LINES) => [['volume', ''], ...ind.calcParams.map((n, i) => [`ma${i + 1}`, `${n}-bar average`, LINES[i]])], { precision: 0 }) },
  { id: 'RSI', label: 'RSI', params: [14], height: 92,
    extra: extra('RSI', (ind, LINES) => ind.calcParams.map((n, i) => [`rsi${i + 1}`, ind.calcParams.length > 1 ? String(n) : '', LINES[i]])) },
  { id: 'MACD', label: 'MACD', params: [12, 26, 9], height: 100, exact: true,
    extra: extra('MACD', (ind, LINES) => [['dif', 'Line', LINES[0]], ['dea', 'Signal', LINES[1]], ['macd', 'Histogram']]) },
  { id: 'KDJ', label: 'Stochastic (KDJ)', params: [9, 3, 3], height: 92, exact: true,
    extra: extra('Stochastic', (ind, LINES) => [['k', 'K', LINES[0]], ['d', 'D', LINES[1]], ['j', 'J', LINES[2]]]) },
  { id: 'ATR', label: 'Average true range', params: [14], height: 84, exact: true, extra: extra('Average true range', () => [['atr', '']]) },
  { id: 'OBV', label: 'On-balance volume', params: [30], height: 84, exact: true,
    extra: extra('On-balance volume', (ind, LINES) => [['obv', '', LINES[0]], ['maObv', 'Average', LINES[1]]], { precision: 0, shouldFormatBigNumber: true }) },
];

/* ---------- bars ---------- */

export function toBars(rows, interval) {
  const daily = rows.map(([d, open, high, low, close, volume]) => ({ timestamp: Date.parse(`${d}T00:00:00Z`), open, high, low, close, volume }));
  if (interval === 'day') return daily;
  const out = [];
  let key;
  for (const b of daily) {
    const d = new Date(b.timestamp);
    const k = interval === 'month' ? d.getUTCFullYear() * 12 + d.getUTCMonth() : Math.floor((b.timestamp / 864e5 + 3) / 7); // weeks start on Monday
    if (k !== key) { out.push({ ...b }); key = k; continue; }
    const last = out[out.length - 1];
    last.high = Math.max(last.high, b.high); last.low = Math.min(last.low, b.low); last.close = b.close; last.volume += b.volume;
  }
  return out;
}
