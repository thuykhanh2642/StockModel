import {
  createChart, callTicks, chartStyles, compareColor, inView, barIndex, longDate, overlayStyles, setChartTheme, shade, signed, toBars,
  TOOLS, INKS, INDICATORS, COLOR, COMPARE_LIMIT,
} from './chart-kit.js';
import { renderModel } from './model-panel.js';
import { latestScan, loadMovers, moverIn, renderConnections, renderScanSettings, showMover } from './movers.js';

const $ = (id) => document.getElementById(id);
const MAIN = 'candle_pane';
const DAY = 864e5;

/* ---------- small helpers ---------- */

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'class') node.className = value;
    else if (key === 'style') node.style.cssText = value;
    else node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  svg.setAttribute('class', 'icon');
  use.setAttribute('href', `#i-${name}`);
  svg.append(use);
  return svg;
}
export async function api(path, method = 'GET', body) {
  let reply;
  try {
    reply = await fetch(`/api/${path}`, {
      method, body: body && JSON.stringify(body),
      headers: { ...(method === 'POST' && { 'X-StockModel': '1' }), ...(body && { 'Content-Type': 'application/json' }) },
    });
  } catch {
    throw new Error('The StockModel server is not answering. Check that server.py is still running.');
  }
  const answer = await reply.json().catch(() => ({}));
  // The page is read from disk each time, but the server keeps the code it was started with.
  if (reply.status === 404 && answer.detail === 'Not Found') throw new Error('StockModel was updated while it was running. Stop server.py and start it again.');
  if (!reply.ok) throw new Error(typeof answer.detail === 'string' ? answer.detail : 'The server could not do that. Try again.');
  return answer;
}
const store = {
  read(key, fallback) { try { return JSON.parse(localStorage.getItem(`sm.${key}`)) ?? fallback; } catch { return fallback; } },
  write(key, value) { try { localStorage.setItem(`sm.${key}`, JSON.stringify(value)); } catch { /* private window: settings last until the tab closes */ } },
};
const tone = (n) => (n > 0 ? 'up' : n < 0 ? 'down' : '');
const press = (group, value) => group.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === value)));

/* ---------- state ---------- */

const view = {
  interval: 'day', range: '6', type: 'candle_solid', scale: 'normal', magnet: false, panel: true,
  on: ['MA', 'VOL'], params: {}, ...store.read('view', {}),
};
const saveView = () => store.write('view', view);
let tickers = [];
let current = null; // { symbol, name, close, change, last_date, bars }
let bars = [];
let model = null;
let range = null; // where the next close should land
let live = null; // the same, redrawn around this morning's price
let scores = null; // how recorded forecasts have done
let versus = null; // the 5-day call against the market, an experiment
let market = null; // whether ranges can be trusted at all today
let compared = []; // [{ symbol, rows }]
let loadId = 0;
let wanted = null; // the stock last asked for, which may still be loading

/* ---------- theme ---------- */

const theme = () => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
function labelTheme() {
  const next = `Switch to the ${theme() === 'light' ? 'dark' : 'light'} theme`;
  $('theme').title = next;
  $('theme').setAttribute('aria-label', next);
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(document.documentElement).getPropertyValue('--rail').trim();
}
setChartTheme(theme());
labelTheme();

const chart = createChart($('chart'));
let fitted = null; // the range button in force, until the reader zooms or pans
new ResizeObserver(() => {
  if (!$('chart').clientWidth) return; // hidden behind the movers page
  chart.resize();
  if (current) sizePanes();
}).observe($('chart'));
document.fonts.ready.then(() => { chart.resize(); if (current) refit(); });

/* ---------- stocks ---------- */

async function loadTickers() {
  tickers = (await api('symbols')).symbols;
  renderTickers();
}
function renderTickers() {
  $('tickers').replaceChildren(...tickers.map((t) => el('li', {},
    el('button', { 'aria-current': String(t.symbol === current?.symbol), title: t.name, onclick: () => (page === 'chart' ? open(t.symbol) : openStock(t.symbol)) },
      el('b', {}, t.symbol), el('span', {}, t.close.toFixed(2)), el('span', { class: tone(t.change) }, `${signed(t.change)}%`)))));
}

function showState(...content) {
  $('state').replaceChildren(...content);
  $('state').hidden = !content.length;
}

async function open(symbol) {
  const id = ++loadId;
  wanted = symbol;
  finishTool();
  closeResults();
  history.replaceState(null, '', page === 'movers' ? '?v=movers' : `?s=${encodeURIComponent(symbol)}`);
  const known = tickers.some((t) => t.symbol === symbol);
  if (current?.symbol !== symbol) showState(el('p', {}, known ? `Loading ${symbol}` : `Downloading daily prices for ${symbol}`));
  try {
    if (!known) {
      await api(`download/${symbol}`, 'POST');
      await loadTickers();
    }
    const data = await api(`bars/${symbol}`);
    if (id !== loadId) return;
    current = data;
    model = null;
    range = null;
    live = null;
    scores = null;
    versus = null;
    compared = compared.filter((c) => c.symbol !== symbol);
    document.title = `${symbol} ${data.close.toFixed(2)} | StockModel`;
    renderTickers();
    renderQuote();
    renderCompare();
    showState();
    const tool = pending?.tool; // picked while this stock was loading
    finishTool();
    showBars();
    if (tool) startTool(tool);
    renderModel($('panel'), current, null, modelActions, range, market, latestScan(), live, scores, versus);
    loadRange(id);
  } catch (error) {
    if (id !== loadId) return;
    showState(el('p', {}, error.message), el('button', { class: 'primary', onclick: () => open(symbol) }, 'Try again'),
      current && el('button', { class: 'link', onclick: () => open(current.symbol) }, `Back to ${current.symbol}`));
    return;
  }
  await loadModel(id);
}

async function loadMarket() {
  try { market = await api('market'); } catch { market = { date: null }; }
  drawPanel();
  if (current) await loadRange(loadId); // its width takes in the market's latest day
}
function drawPanel() {
  if (current) renderModel($('panel'), current, model, modelActions, range, market, latestScan(), live, scores, versus);
}
// Before today's close, the range is redrawn around the premarket price, then the opening price.
async function loadLive(id) {
  const { symbol } = current;
  const [morning, record, call] = await Promise.all(
    [`morning/${symbol}`, `forecasts?symbol=${symbol}`, `beat-market/${symbol}`].map((path) => api(path).catch(() => null)));
  if (id !== loadId) return;
  live = morning?.available && morning.after === range?.after ? morning : null;
  scores = record;
  versus = call;
  drawPanel();
  applyRange();
}
// Forecasts are written down before their outcome is known. The server refuses any that come too late.
async function recordForecasts() {
  try { await api('forecasts', 'POST'); } catch { /* the next look tries again */ }
  if (current && range) await loadLive(loadId);
}
setInterval(() => { if (!document.hidden && !refreshing && current) recordForecasts(); }, 5 * 60e3);
async function loadRange(id) {
  let result;
  try { result = await api(`range/${current.symbol}`); } catch { result = { exists: false }; }
  if (id !== loadId) return;
  range = result;
  drawPanel();
  applyRange();
  await loadLive(id);
}
async function loadModel(id = loadId) {
  const { symbol } = current;
  let result;
  try { result = await api(`model/${symbol}`); } catch (error) { result = { exists: true, error: error.message, calls: [], log: [] }; }
  if (id !== loadId) return;
  model = result;
  drawPanel();
  applyCalls();
}
const modelActions = {
  retrained: async (symbol) => { await loadTickers(); if (symbol === current?.symbol) await loadModel(); },
  open: (symbol) => open(symbol),
};

/* ---------- pages ---------- */

let page = 'chart';
function showPage(name) {
  page = name;
  press($('views'), name);
  $('movers').hidden = name !== 'movers';
  $('charts').hidden = name === 'movers';
  $('panel').hidden = name === 'movers';
  $('app').classList.toggle('on-movers', name === 'movers');
  history.replaceState(null, '', name === 'movers' ? '?v=movers' : current ? `?s=${encodeURIComponent(current.symbol)}` : location.pathname);
  if (name === 'movers') finishTool();
}
export function openStock(symbol) {
  showPage('chart');
  scrollTo(0, 0);
  if (symbol !== current?.symbol) open(symbol);
}
$('views').onclick = (e) => { if (e.target.dataset.v) showPage(e.target.dataset.v); };

// What this morning's scan says about the stock on screen.
function renderMorning() {
  const scan = latestScan(), mover = current && moverIn(scan, current.symbol);
  $('morning').hidden = !mover || mover.doubt !== null;
  if ($('morning').hidden) return;
  $('morning').replaceChildren(
    el('span', { class: tone(mover.gap) }, `${mover.gap > 0 ? 'Up' : 'Down'} ${Math.abs(mover.gap).toFixed(1)}%`),
    ` before the open on ${longDate(Date.parse(scan.date))}. `,
    el('button', { class: 'link', onclick: () => { showPage('movers'); showMover(current.symbol); } }, 'See why'));
}

function renderQuote() {
  renderMorning();
  const { symbol, name, close, change, last_date, bars: rows } = current;
  $('symbol').textContent = symbol;
  $('company').textContent = name;
  $('price').textContent = close.toFixed(2);
  $('change').textContent = `${signed(change)}%`;
  $('change').className = tone(change);
  const last = Date.parse(last_date);
  $('asof').textContent = `on ${longDate(last)}, the last close on file`;
  const { stale } = tickers.find((t) => t.symbol === symbol) ?? current;
  $('update').hidden = !stale || refreshing === symbol;
  if (refreshing === symbol) $('asof').textContent += '. Updating now';

  const since = (days) => {
    const row = rows.findLast((r) => Date.parse(r[0]) <= last - days * DAY);
    return row ? (close / row[4] - 1) * 100 : null;
  };
  const year = rows.filter((r) => Date.parse(r[0]) > last - 365 * DAY);
  const volume = rows.slice(-30).reduce((sum, r) => sum + r[5], 0) / Math.min(30, rows.length);
  const move = (n) => (n === null ? 'No data' : el('span', { class: tone(n) }, `${signed(n)}%`));
  const items = [
    ['1 month', move(since(30))], ['1 year', move(since(365))],
    ['52-week low to high', `${Math.min(...year.map((r) => r[3])).toFixed(2)} to ${Math.max(...year.map((r) => r[2])).toFixed(2)}`],
    ['Average volume, 30 days', new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 }).format(volume)].map((v) => (v === '0' ? 'No data' : v)),
  ];
  $('stats').replaceChildren(...items.map(([label, value]) => el('div', {}, el('dt', {}, label), el('dd', {}, value))));
}
/* ---------- keeping prices current ---------- */

let refreshing = null, checkedAt = 0;
const tried = new Set(); // updated to the newest Yahoo has, even if that is old

async function refreshPrices(only) {
  if (refreshing) return;
  checkedAt = Date.now();
  const queue = only ? [only] : tickers.filter((t) => (t.stale || t.needs_earnings) && !tried.has(t.symbol)).map((t) => t.symbol);
  const failed = [], unchanged = [];
  // The stock on screen goes first, even if it changes while others are updating.
  for (let n = 1, total = queue.length; queue.length; n++) {
    const next = queue.splice(Math.max(0, queue.indexOf(wanted)), 1)[0];
    refreshing = next;
    $('fresh').textContent = total > 1 ? `Updating prices, ${n} of ${total}` : `Updating ${next}`;
    if (next === current?.symbol) renderQuote();
    try {
      const before = tickers.find((t) => t.symbol === next)?.last_date;
      const row = await api(`download/${next}`, 'POST');
      tried.add(next);
      tickers = tickers.map((t) => (t.symbol === next ? row : t));
      renderTickers();
      if (row.last_date === before) unchanged.push(next);
      // Loading new bars would wipe a drawing or note in progress.
      while (next === wanted && (pending || noteId)) await new Promise((r) => setTimeout(r, 400));
      if (next === wanted) await open(next);
    } catch { failed.push(next); }
  }
  refreshing = null;
  if (current) renderQuote();
  renderFresh(failed, unchanged);
  recordForecasts();
}
function renderFresh(failed = [], unchanged = []) {
  const newest = tickers.reduce((d, t) => (t.last_date > d ? t.last_date : d), '');
  const old = unchanged.filter((s) => tickers.find((t) => t.symbol === s)?.last_date < newest);
  $('fresh').replaceChildren(
    newest ? `Closing prices to ${longDate(Date.parse(newest))}.` : '',
    ...(old.length ? [el('br'), `Yahoo has nothing newer for ${old.join(', ')}.`] : []),
    ...(failed.length ? [el('br'), `Could not update ${failed.join(', ')}. `, el('button', { class: 'link', onclick: () => refreshPrices() }, 'Try again')] : []),
  );
}
$('update').onclick = () => refreshPrices(current.symbol);
// A page left open overnight catches up when it is next looked at.
document.addEventListener('visibilitychange', async () => {
  if (document.hidden || refreshing || Date.now() - checkedAt < 36e5) return;
  tried.clear();
  loadMarket();
  loadMovers();
  try { await loadTickers(); await refreshPrices(); } catch { /* the server is off; the next action says so */ }
});

/* ---------- search ---------- */

const search = $('search'), results = $('results');
let options = [], active = -1, searchTimer, searchId = 0;

function closeResults() {
  results.hidden = true;
  search.setAttribute('aria-expanded', 'false');
  search.removeAttribute('aria-activedescendant');
}
function showResults(list, message) {
  options = list;
  active = list.length ? 0 : -1;
  results.replaceChildren(...list.map((r, i) => el('div', {
    class: 'option', role: 'option', id: `r${i}`, onmousemove: () => mark(i), onmousedown: (e) => e.preventDefault(), onclick: () => choose(i),
  }, el('b', {}, r.symbol), el('span', {}, r.name), el('small', {}, r.saved ? 'Saved' : r.exchange))), ...(message ? [el('p', {}, message)] : []));
  results.hidden = false;
  search.setAttribute('aria-expanded', 'true');
  mark(active);
}
function mark(i) {
  active = i;
  [...results.querySelectorAll('.option')].forEach((o, n) => o.setAttribute('aria-selected', String(n === i)));
  if (i >= 0) {
    search.setAttribute('aria-activedescendant', `r${i}`);
    results.children[i].scrollIntoView({ block: 'nearest' });
  }
}
function choose(i) {
  const { symbol } = options[i];
  search.value = '';
  search.blur();
  if (page === 'chart') open(symbol);
  else openStock(symbol);
}
async function runSearch() {
  const id = ++searchId, q = search.value.trim();
  if (!q) return showResults(tickers.map((t) => ({ symbol: t.symbol, name: t.name, saved: true })));
  try {
    const { results: found } = await api(`search?q=${encodeURIComponent(q)}`);
    if (id === searchId && document.activeElement === search) showResults(found, found.length ? '' : `No US stock matches \u201c${q}\u201d. Try a ticker or a company name.`);
  } catch (error) { if (id === searchId) showResults([], error.message); }
}
search.oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(runSearch, 120); };
search.onfocus = runSearch;
search.onblur = () => { searchId++; closeResults(); };
search.onkeydown = (e) => {
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    if (options.length) mark((active + (e.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length);
  } else if (e.key === 'Enter') {
    e.preventDefault();
    clearTimeout(searchTimer);
    // Typing fast and pressing Enter must not pick from the previous list.
    const typed = search.value.trim().toUpperCase();
    if (typed) runSearch().then(() => { if (active >= 0) choose(active); });
    else if (active >= 0) choose(active);
  } else if (e.key === 'Escape') { search.value = ''; search.blur(); }
};

/* ---------- bars, range and zoom ---------- */

chart.setDataLoader({ getBars: ({ type, callback }) => callback(type === 'init' ? bars : [], false) });

function showBars() {
  bars = toBars(current.bars, view.interval);
  restoring = true; // the library drops drawings when the data changes
  chart.setSymbol({ ticker: current.symbol, pricePrecision: 2, volumePrecision: 0 });
  chart.setPeriod({ type: view.interval, span: 1 });
  chart.resetData();
  restoring = false;
  applyIndicators();
  applyRange();
  applyCompare();
  applyCalls();
  setRange(view.range);
  refit();
  restoreDrawings();
}

const plotWidth = () => chart.getSize(MAIN, 'main')?.width ?? 600;
let fitting = false;
function showSpan(fromIndex, toIndex) {
  // Spare bars keep the first candle whole and leave room for the next day's range.
  const count = Math.max(5, toIndex - fromIndex + 1) + 3, width = plotWidth();
  const space = Math.min(80, Math.max(0.1, width / count));
  fitting = true; // so the scroll below is not taken for the reader's own
  chart.setBarSpace(space);
  if (toIndex >= bars.length - 1) {
    chart.setOffsetRightDistance(space * 2);
    chart.scrollToRealTime();
  } else chart.scrollToDataIndex(toIndex);
  fitting = false;
}
function setRange(value) {
  view.range = fitted = value;
  press($('range'), value);
  const last = bars.length - 1;
  if (value === 'all') return showSpan(0, last);
  const start = new Date(bars[last].timestamp);
  start.setUTCMonth(start.getUTCMonth() - Number(value));
  const from = bars.findIndex((b) => b.timestamp > start.getTime());
  showSpan(from, last);
}
function visible() {
  return bars.slice(...inView(chart));
}
const zoom = (factor) => {
  chart.zoomAtCoordinate(factor, { x: plotWidth() / 2, y: 0 }, matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 160);
  customRange();
};
function customRange() { fitted = null; press($('range'), null); }
// The price scale only takes its final width once bars, panes and font are in.
const refit = () => requestAnimationFrame(() => { if (fitted && bars.length) setRange(fitted); });

let anchorTimer;
chart.subscribeAction('onVisibleRangeChange', () => {
  const seen = visible();
  $('span').textContent = seen.length ? `${longDate(seen[0].timestamp)} to ${longDate(seen[seen.length - 1].timestamp)}` : '';
  if (compared.length) { clearTimeout(anchorTimer); anchorTimer = setTimeout(applyCompare, 80); }
  placeEdit();
});
$('chart').addEventListener('wheel', customRange, { passive: true });
chart.subscribeAction('onScroll', () => { if (fitted && !fitting) customRange(); });

$('range').onclick = (e) => { if (e.target.dataset.v) { setRange(e.target.dataset.v); saveView(); } };
$('interval').onclick = (e) => {
  if (!e.target.dataset.v) return;
  view.interval = e.target.dataset.v;
  press($('interval'), view.interval);
  saveView();
  if (current) { finishTool(); showBars(); }
};
$('zoom-in').onclick = () => zoom(1.35);
$('zoom-out').onclick = () => zoom(1 / 1.35);

function setType(type) { view.type = type; $('type').value = type; chart.setStyles({ candle: { type } }); }
function setScale(scale, keep = true) { if (keep) view.scale = scale; $('scale').value = scale; chart.overrideYAxis({ paneId: MAIN, name: scale }); }
$('type').onchange = (e) => { setType(e.target.value); saveView(); };
$('scale').onchange = (e) => { setScale(e.target.value); saveView(); };

/* ---------- indicators ---------- */

const paramsOf = (ind) => view.params[ind.id] ?? ind.params;
function applyIndicators() {
  for (const ind of INDICATORS) {
    chart.removeIndicator({ name: ind.id });
    if (!view.on.includes(ind.id)) continue;
    const setup = { name: ind.id, ...ind.extra, ...(ind.params ? { calcParams: paramsOf(ind) } : {}) };
    if (ind.main) chart.createIndicator({ ...setup, paneId: MAIN }, true);
    else {
      chart.createIndicator({ ...setup, paneId: `p_${ind.id}` });
    }
  }
}
// Lower panes share at most 55% of the height, so the price always stays readable.
function sizePanes() {
  const lower = INDICATORS.filter((i) => !i.main && view.on.includes(i.id)).map((i) => [`p_${i.id}`, i.height]);
  if (chart.getIndicators({ name: 'CALLS' }).length) lower.push(['p_CALLS', 72, 60]);
  const wanted = lower.reduce((sum, [, h]) => sum + h, 0), fit = Math.min(1, $('chart').clientHeight * 0.55 / wanted);
  lower.forEach(([id, h, least = 40]) => {
    const height = Math.max(least, Math.floor(h * fit));
    chart.setPaneOptions({ id, height, minHeight: 36 });
    chart.overrideYAxis({ paneId: id, gap: { top: Math.min(24, height * 0.4), bottom: 4 } });
  });
  refit();
}
function applyRange() {
  chart.removeIndicator({ name: 'RANGE' });
  if (!range?.exists || view.interval !== 'day' || view.on.includes('-RANGE')) return;
  const past = new Map(range.history.map(([d, low, high]) => [Date.parse(`${d}T00:00:00Z`), [low, high]]));
  const next = live ?? range;
  const extendData = { low: next.low, high: next.high, today: !!live, past: view.on.includes('RANGE_PAST') ? (t) => past.get(t) : undefined };
  chart.createIndicator({ name: 'RANGE', paneId: MAIN, extendData }, true);
}
function applyCalls() {
  chart.removeIndicator({ name: 'CALLS' });
  if (!model?.calls?.length || view.interval !== 'day' || view.on.includes('-CALLS')) return sizePanes();
  const calls = new Map(model.calls.map((c) => [Date.parse(`${c.date}T00:00:00Z`), { hit: c.called_up === c.went_up, calledUp: c.called_up, wentUp: c.went_up }]));
  chart.createIndicator({ name: 'CALLS', paneId: 'p_CALLS', extendData: { callOn: (t) => calls.get(t) } });
  chart.setPaneOptions({ id: 'p_CALLS', order: -1 });
  chart.setPaneOptions({ id: MAIN, order: -2 }); // the strip sits directly under the price
  chart.overrideYAxis({ paneId: 'p_CALLS', createTicks: callTicks, scrollZoomEnabled: false });
  sizePanes();
}
function toggleIndicator(id, on) {
  view.on = on ? [...view.on, id] : view.on.filter((x) => x !== id);
  saveView();
  applyIndicators();
  applyRange();
  applyCalls();
}
function renderIndicators() {
  const row = (ind) => el('div', { class: 'check' },
    el('label', {}, el('input', { type: 'checkbox', checked: view.on.includes(ind.id), onchange: (e) => toggleIndicator(ind.id, e.target.checked) }), ind.label),
    ind.params ? el('input', {
      type: 'text', inputmode: 'decimal', value: paramsOf(ind).join(', '), 'aria-label': `${ind.label} settings`,
      onchange: (e) => {
        const values = e.target.value.split(/[\s,]+/).filter(Boolean).map(Number);
        const ok = values.length > 0 && values.length <= 4 && values.every((v) => v > 0 && v <= 500) && (!ind.exact || values.length === ind.params.length);
        e.target.setAttribute('aria-invalid', String(!ok));
        e.target.title = ok ? '' : `Use ${ind.exact ? ind.params.length : '1 to 4'} number${ind.exact && ind.params.length === 1 ? '' : 's'} between 1 and 500, like ${ind.params.join(', ')}`;
        if (!ok) return flash(e.target.title);
        view.params[ind.id] = values;
        saveView();
        applyIndicators();
        applyCalls();
      },
    }) : '');
  const plain = (label, checked, change) => el('div', { class: 'check wide' }, el('label', {}, el('input', {
    type: 'checkbox', checked, onchange: (e) => change(e.target.checked),
  }), label));
  $('indicators').replaceChildren(
    el('h3', {}, 'On the price'), ...INDICATORS.filter((i) => i.main).map(row),
    plain('Expected range, next day', !view.on.includes('-RANGE'), (on) => toggleIndicator('-RANGE', !on)),
    plain('Expected range, past days', view.on.includes('RANGE_PAST'), (on) => { if (on) view.on = view.on.filter((x) => x !== '-RANGE'); toggleIndicator('RANGE_PAST', on); renderIndicators(); }),
    el('h3', {}, 'Below the price'), ...INDICATORS.filter((i) => !i.main).map(row),
    plain('Model calls, hit or miss', !view.on.includes('-CALLS'), (on) => toggleIndicator('-CALLS', !on)),
  );
}

/* ---------- compare ---------- */

function applyCompare() {
  // The percent scale is measured from this bar, so compared stocks must be too.
  const anchor = bars[chart.getVisibleRange().from]?.timestamp ?? 0;
  for (let n = 0; n < COMPARE_LIMIT; n++) {
    const name = `COMPARE${n}`, other = compared[n];
    if (!other) { chart.removeIndicator({ name }); continue; }
    const closes = new Map(toBars(other.rows, view.interval).map((b) => [b.timestamp, b.close]));
    const extendData = { symbol: other.symbol, closeOn: (t) => closes.get(t), anchor };
    if (chart.getIndicators({ name }).length) chart.overrideIndicator({ name, paneId: MAIN, extendData });
    else chart.createIndicator({ name, paneId: MAIN, extendData }, true);
  }
}
function renderCompare() {
  const full = compared.length >= COMPARE_LIMIT;
  $('compare').replaceChildren(
    el('h3', {}, `Compare ${current?.symbol ?? ''} with`),
    el('p', {}, 'Up to three saved stocks, all starting from the left edge of the view.'),
    ...tickers.filter((t) => t.symbol !== current?.symbol).map((t) => {
      const n = compared.findIndex((c) => c.symbol === t.symbol);
      return el('div', { class: 'check wide' }, el('label', {},
        el('input', {
          type: 'checkbox', checked: n >= 0, disabled: full && n < 0,
          onchange: async (e) => {
            if (!e.target.checked) compared = compared.filter((c) => c.symbol !== t.symbol);
            else {
              try { compared.push({ symbol: t.symbol, rows: (await api(`bars/${t.symbol}`)).bars }); } catch (error) { flash(error.message); }
            }
            // Comparing needs the percent scale; the chosen one comes back afterwards.
            if (compared.length && $('scale').value !== 'percentage') setScale('percentage', false);
            if (!compared.length) setScale(view.scale);
            renderCompare();
            applyCompare();
          },
        }), t.symbol, n >= 0 && el('i', { class: 'dot', style: `--c:${compareColor(n)}` })));
    }),
  );
}

/* ---------- drawings ---------- */

const drawings = store.read('drawings', {});
let restoring = false, pending = null, selected = null, hiddenDrawings = false;
let past = [], future = [];

const readDrawings = () => chart.getOverlays({ groupId: 'draw' })
  .filter((o) => o.id !== pending?.id && o.points.length && o.points.every((p) => p.value !== undefined || o.name === 'verticalStraightLine'))
  .map((o) => ({ name: o.name, lock: o.lock, extendData: { ...o.extendData }, points: o.points.map(({ timestamp, value }) => ({ timestamp, value })) }));

function record() {
  if (restoring || !current) return;
  const before = drawings[current.symbol] ?? [], now = readDrawings();
  if (JSON.stringify(before) === JSON.stringify(now)) return;
  past.push(before);
  future = [];
  drawings[current.symbol] = now;
  store.write('drawings', drawings);
  renderHistory();
}
const events = {
  onPressedMoveEnd: () => { setTimeout(record); placeEdit(); },
  onSelected: ({ overlay }) => { selected = overlay.id; renderEdit(); },
  onDeselected: ({ overlay }) => { if (selected === overlay.id) selected = null; renderEdit(); },
  onRightClick: (e) => { e.preventDefault?.(); },
  onDoubleClick: ({ overlay }) => { if (overlay.name === 'smNote') editNote(overlay.id); },
};
function add(drawing) {
  const color = drawing.extendData?.color ?? INKS[0][1];
  return chart.createOverlay({ ...drawing, groupId: 'draw', paneId: MAIN, styles: overlayStyles(color), visible: !hiddenDrawings, ...events });
}
function drawAll(list) {
  restoring = true;
  chart.removeOverlay({ groupId: 'draw' });
  list.forEach(add);
  restoring = false;
  selected = null;
  renderEdit();
}
function restoreDrawings() {
  drawAll(drawings[current.symbol] ?? []);
  past = [];
  future = [];
  renderHistory();
}
function renderHistory() {
  $('undo').disabled = !past.length;
  $('redo').disabled = !future.length;
  const none = !(drawings[current?.symbol] ?? []).length;
  $('tool-eye').disabled = none;
  $('tool-trash').disabled = none;
}
function step(from, to) {
  if (!from.length) return;
  finishTool();
  to.push(drawings[current.symbol] ?? []);
  drawings[current.symbol] = from.pop();
  store.write('drawings', drawings);
  drawAll(drawings[current.symbol]);
  renderHistory();
}
const undo = () => step(past, future), redo = () => step(future, past);
$('undo').onclick = undo;
$('redo').onclick = redo;

function startTool(tool) {
  finishTool();
  if (tool.id === 'cursor' || !current) return;
  if (hiddenDrawings) toggleHidden();
  const drawing = {
    name: tool.id, extendData: { color: store.read('ink', INKS[0][1]) }, mode: view.magnet ? 'strong_magnet' : 'normal',
    onDrawEnd: ({ overlay }) => {
      pending = null;
      renderTool('cursor');
      setTimeout(() => {
        if (overlay.name === 'smNote') return editNote(overlay.id, true);
        selected = overlay.id; // the library keeps a finished drawing selected
        record();
        renderEdit();
      });
    },
  };
  pending = { id: add(drawing), tool };
  renderTool(tool.id);
  $('hint').textContent = `${tool.hint}. Esc cancels.`;
}
function finishTool() {
  if (pending) {
    const { id } = pending;
    pending = null;
    chart.removeOverlay({ id });
  }
  closeNote();
  renderTool('cursor');
}
function renderTool(id) {
  $('tools').querySelectorAll('[data-tool]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tool === id)));
  $('hint').hidden = id === 'cursor';
  document.querySelector('.stage').classList.toggle('drawing', id !== 'cursor');
}
function toggleHidden() {
  hiddenDrawings = !hiddenDrawings;
  chart.getOverlays({ groupId: 'draw' }).forEach((o) => chart.overrideOverlay({ id: o.id, visible: !hiddenDrawings }));
  $('tool-eye').setAttribute('aria-pressed', String(hiddenDrawings));
}
function removeSelected() {
  if (!selected) return;
  const id = selected;
  selected = null;
  chart.removeOverlay({ id });
  record();
  renderEdit();
}

function renderEdit() {
  const overlay = selected && chart.getOverlays({ id: selected })[0];
  $('edit').hidden = !overlay;
  if (!overlay) return;
  const change = (update) => { chart.overrideOverlay({ id: overlay.id, ...update }); record(); renderEdit(); };
  const spans = ['smBand', 'smBox', 'smMeasure'].includes(overlay.name);
  $('edit').replaceChildren(
    ...(overlay.name === 'smMeasure' || overlay.name === 'smRisk' ? [] : INKS.map(([name, color]) => el('button', {
      class: 'swatch', style: `--c:${shade(color)}`, 'aria-label': name, title: name, 'aria-pressed': String((overlay.extendData?.color ?? INKS[0][1]) === color),
      onclick: () => { store.write('ink', color); change({ extendData: { ...overlay.extendData, color }, styles: overlayStyles(color) }); },
    }))),
    ...(overlay.name === 'smNote' ? [el('button', { class: 'tb', onclick: () => editNote(overlay.id) }, 'Edit text')] : []),
    ...(spans ? [el('button', {
      class: 'tb', onclick: () => {
        const at = overlay.points.map((p) => barIndex(chart, p)).sort((a, b) => a - b);
        showSpan(Math.max(0, at[0]), Math.min(bars.length - 1, at[1]));
        customRange();
      },
    }, 'Zoom to this')] : []),
    el('button', { class: 'ib', 'aria-label': 'Lock drawing', title: 'Lock drawing', 'aria-pressed': String(overlay.lock), onclick: () => change({ lock: !overlay.lock }) }, icon('lock')),
    el('button', { class: 'ib', 'aria-label': 'Delete drawing', title: 'Delete drawing  (Del)', onclick: removeSelected }, icon('trash')),
  );
}
function placeEdit() { if (!$('note-form').hidden) closeNote(); }

let noteId = null, noteIsNew = false;
function editNote(id, isNew = false) {
  const overlay = chart.getOverlays({ id })[0];
  if (!overlay) return;
  noteId = id;
  noteIsNew = isNew;
  const at = chart.convertToPixel(overlay.points[0], { paneId: MAIN, absolute: true });
  const form = $('note-form'), stage = form.parentElement;
  form.hidden = false;
  form.style.left = `${Math.max(4, Math.min(at.x - 130, stage.clientWidth - form.offsetWidth - 4))}px`;
  form.style.top = `${Math.max(4, Math.min(at.y - 30, stage.clientHeight - 60))}px`;
  $('note-text').value = overlay.extendData?.text ?? '';
  form.querySelector('button').textContent = isNew ? 'Add' : 'Save';
  $('note-text').focus();
}
function closeNote() {
  if (!noteId) return;
  const id = noteId, unfinished = noteIsNew;
  noteId = null;
  $('note-form').hidden = true;
  if (unfinished) chart.removeOverlay({ id });
}
$('note-form').onsubmit = (e) => {
  e.preventDefault();
  const words = $('note-text').value.trim();
  if (!words) return closeNote();
  const overlay = chart.getOverlays({ id: noteId })[0];
  chart.overrideOverlay({ id: noteId, extendData: { ...overlay.extendData, text: words } });
  noteId = null;
  $('note-form').hidden = true;
  record();
  renderEdit();
};

$('tools').append(
  ...TOOLS.map((t) => (t ? el('button', {
    class: 'ib', 'data-tool': t.id, 'aria-label': t.label, title: t.key ? `${t.label}  (${t.key})` : t.label, onclick: () => startTool(t),
  }, icon(t.icon)) : el('hr'))),
  el('hr'),
  el('button', {
    class: 'ib', id: 'tool-magnet', 'aria-label': 'Snap to prices', title: 'Snap to open, high, low and close', 'aria-pressed': String(view.magnet),
    onclick: () => { view.magnet = !view.magnet; $('tool-magnet').setAttribute('aria-pressed', String(view.magnet)); saveView(); },
  }, icon('magnet')),
  el('button', { class: 'ib', id: 'tool-eye', 'aria-label': 'Hide drawings', title: 'Hide drawings', 'aria-pressed': 'false', onclick: toggleHidden }, icon('eye')),
  el('button', {
    class: 'ib', id: 'tool-trash', 'aria-label': 'Delete all drawings', title: 'Delete all drawings (undo brings them back)',
    onclick: () => { finishTool(); restoring = true; chart.removeOverlay({ groupId: 'draw' }); restoring = false; selected = null; renderEdit(); record(); },
  }, icon('trash')),
);

/* ---------- save, full screen, messages ---------- */

let flashTimer;
function flash(message) {
  $('hint').textContent = message;
  $('hint').hidden = false;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => { if (!pending) $('hint').hidden = true; }, 5000);
}
function download(name, href) { el('a', { href, download: name }).click(); }
$('save-png').onclick = () => { $('save').hidePopover(); download(`${current.symbol}-chart.png`, chart.getConvertPictureUrl(true, 'png', COLOR.ground)); };
$('save-csv').onclick = () => {
  $('save').hidePopover();
  const lines = visible().map((b) => [new Date(b.timestamp).toISOString().slice(0, 10), ...[b.open, b.high, b.low, b.close].map((v) => +v.toFixed(4)), b.volume].join(','));
  const url = URL.createObjectURL(new Blob([['Date,Open,High,Low,Close,Volume', ...lines].join('\n')], { type: 'text/csv' }));
  download(`${current.symbol}-${view.interval}.csv`, url);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
const toggleFull = () => (document.fullscreenElement ? document.exitFullscreen() : $('workspace').requestFullscreen());
$('full').onclick = toggleFull;
document.addEventListener('fullscreenchange', () => $('full').setAttribute('aria-pressed', String(!!document.fullscreenElement)));

function setPanel(show) {
  view.panel = show;
  $('app').classList.toggle('no-panel', !show);
  $('panel-btn').setAttribute('aria-pressed', String(show));
}
$('panel-btn').onclick = () => { setPanel(!view.panel); saveView(); };

for (const pop of document.querySelectorAll('.pop')) {
  pop.addEventListener('beforetoggle', (e) => {
    if (e.newState !== 'open') return;
    if (pop.id === 'indicators') renderIndicators();
    if (pop.id === 'compare') renderCompare();
    if (pop.id === 'scan-settings') renderScanSettings(pop);
    if (pop.id === 'connections') renderConnections(pop);
  });
  pop.addEventListener('toggle', (e) => {
    if (e.newState !== 'open') return;
    const at = document.querySelector(`[popovertarget="${pop.id}"]`).getBoundingClientRect();
    pop.style.left = `${Math.max(8, Math.min(at.left, innerWidth - pop.offsetWidth - 8))}px`;
    pop.style.top = `${Math.max(8, Math.min(at.bottom + 4, innerHeight - pop.offsetHeight - 8))}px`;
  });
}

/* ---------- keyboard ---------- */

const neighbour = (d) => {
  const i = tickers.findIndex((t) => t.symbol === current?.symbol);
  if (i >= 0) open(tickers[(i + d + tickers.length) % tickers.length].symbol);
};
const KEYS = [
  ['/', 'Search stocks', () => search.focus()],
  ['ArrowDown', 'Next stock', () => neighbour(1), '\u2193'],
  ['ArrowUp', 'Previous stock', () => neighbour(-1), '\u2191'],
  ['ArrowLeft', 'Move back in time', () => { chart.scrollByDistance(120, 120); customRange(); }, '\u2190'],
  ['ArrowRight', 'Move forward in time', () => { chart.scrollByDistance(-120, 120); customRange(); }, '\u2192'],
  ['+', 'Zoom in', () => zoom(1.35)],
  ['-', 'Zoom out', () => zoom(1 / 1.35)],
  ['0', 'Show all prices', () => { setRange('all'); saveView(); }],
  ...TOOLS.filter((t) => t?.key && t.id !== 'cursor').map((t) => [t.key.toLowerCase(), t.label, () => startTool(t), t.key]),
  ['Delete', 'Delete the selected drawing', removeSelected, 'Del'],
  ['f', 'Full screen', toggleFull, 'F'],
  ['m', 'Forecast panel', () => $('panel-btn').click(), 'M'],
  ['?', 'This list', () => $('help').togglePopover()],
];
$('keys').append(...KEYS.flatMap(([key, label, , face]) => [el('dt', {}, el('kbd', {}, face ?? key)), el('dd', {}, label)]),
  el('dt', {}, el('kbd', {}, 'Ctrl Z')), el('dd', {}, 'Undo drawing'), el('dt', {}, el('kbd', {}, 'Esc')), el('dd', {}, 'Cancel the current tool'));

document.addEventListener('keydown', (e) => {
  if (e.target.closest('input, select, textarea')) {
    if (e.key === 'Escape' && e.target === $('note-text')) closeNote();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); (e.shiftKey ? redo : undo)(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'Escape') return finishTool();
  if (document.querySelector('.pop:popover-open') && e.key !== '?') return;
  if (page === 'movers' && e.key !== '/') return;
  const name = e.key === '=' ? '+' : e.key === 'Backspace' ? 'Delete' : e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const hit = KEYS.find(([key]) => key === name);
  if (hit) { e.preventDefault(); hit[2](); }
});

$('theme').onclick = () => {
  document.documentElement.dataset.theme = theme() === 'light' ? 'dark' : 'light';
  store.write('theme', theme());
  labelTheme();
  // The chart paints its own colours, so everything on it is drawn again. The data, zoom and undo history stay.
  finishTool();
  setChartTheme(theme());
  chart.setStyles(chartStyles());
  setType(view.type);
  if (!current) return;
  applyIndicators();
  applyRange();
  applyCompare();
  applyCalls();
  drawAll(drawings[current.symbol] ?? []);
  drawPanel();
};

/* ---------- start ---------- */

setPanel(view.panel);
setType(view.type);
setScale(view.scale);
press($('interval'), view.interval);
renderTool('cursor');
renderHistory();
try {
  await loadTickers();
  const query = new URLSearchParams(location.search), asked = query.get('s')?.toUpperCase();
  showPage(query.get('v') === 'movers' ? 'movers' : 'chart');
  loadMovers(() => { renderMorning(); drawPanel(); });
  const saved = (s) => tickers.some((t) => t.symbol === s);
  const first = (saved(asked) ? asked : null) ?? store.read('last', null) ?? tickers.find((t) => t.has_model && t.symbol === 'GOOG')?.symbol ?? tickers[0]?.symbol;
  const start = saved(first) ? first : tickers[0]?.symbol;
  if (asked && !saved(asked)) {
    // A link may come from anywhere, so it can suggest a download but not start one.
    showState(el('p', {}, `${asked.slice(0, 12)} is not saved yet.`), el('button', { class: 'primary', onclick: () => open(asked) }, 'Download its prices'),
      start && el('button', { class: 'link', onclick: () => open(start) }, `Open ${start} instead`));
  } else if (start) await open(start);
  else showState(el('p', {}, 'No stocks saved yet. Search for one to download its prices.'));
  loadMarket();
  refreshPrices();
} catch (error) {
  showState(el('p', {}, error.message), el('button', { class: 'primary', onclick: () => location.reload() }, 'Try again'));
}
window.addEventListener('pagehide', () => { if (current) store.write('last', current.symbol); });
