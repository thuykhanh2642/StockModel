// Premarket movers: scans, the morning market warning, the watchlist and write-ups.
import { api, el, openStock } from './app.js';
import { signed } from './chart-kit.js';
import { loadOutcomes, outcomesView, shortDay } from './outcomes.js';

const root = document.getElementById('movers');
let state = null, shown = null, picked = null, timer = null, message = '', editing = false, view = 'scans';
let changed = () => {}; // tells the chart page when the newest scan changes

const eastern = (t, options) => new Intl.DateTimeFormat('en-GB', { timeZone: 'America/New_York', ...options }).format(new Date(t));
const clock = (t) => (t ? eastern(t, { hour: '2-digit', minute: '2-digit' }) : '');
const when = (t) => `${eastern(t, { day: 'numeric', month: 'short', year: 'numeric' })}, ${clock(t)} New York`;
const gapText = (n) => (n === null || n === undefined ? 'No price' : el('span', { class: n > 0 ? 'up' : n < 0 ? 'down' : '' }, `${signed(n, 1)}%`));
const price = (n) => (n === null || n === undefined ? '' : n.toFixed(2));
const count = (n) => n.toLocaleString('en');
const running = () => !!state?.job?.running;

let newest = null;
export const latestScan = () => newest;
export function moverIn(scan, symbol) {
  const plain = symbol.replace('.', '-');
  return scan?.movers.find((m) => m.symbol === plain);
}

export async function loadMovers(onChange) {
  if (onChange) changed = onChange;
  try {
    state = await api(`movers${shown === null ? '' : `?scan=${shown}`}`);
    if (shown === null || shown === state.scans?.[0]?.id) newest = state.scan ?? null;
    message = '';
  } catch (error) { message = error.message; }
  render();
  changed();
  if (running() && !timer) timer = setTimeout(poll, 1000);
}
export function showMover(symbol) {
  shown = null;
  view = 'scans';
  picked = symbol.replace('.', '-');
  return loadMovers();
}

function showScan(id, symbol) {
  shown = id;
  picked = symbol;
  view = 'scans';
  root.scrollTo?.(0, 0);
  return loadMovers();
}
function showView(name) {
  view = name;
  render();
  if (name === 'outcomes') loadOutcomes(() => { if (view === 'outcomes') render(); });
}

async function poll() {
  timer = null;
  const before = state.job;
  try { state.job = await api('movers/job'); } catch { timer = setTimeout(poll, 3000); return; }
  const now = state.job;
  if (now?.scan_id !== before?.scan_id || now?.done !== before?.done || !now?.running) {
    // A new scan is saved before its write-ups start, so show it straight away.
    if (now?.scan_id && now.scan_id !== before?.scan_id && now.kind === 'scan') { shown = null; picked = null; }
    await loadMovers();
  } else {
    renderJob();
    timer = setTimeout(poll, 1000);
  }
}
async function act(path, body) {
  try {
    state.job = await api(path, 'POST', body);
    message = '';
    render();
    clearTimeout(timer);
    timer = setTimeout(poll, 700);
  } catch (error) { message = error.message; render(); }
}

/* ---------- page ---------- */

function render() {
  if (!state) { root.replaceChildren(el('h2', {}, 'Premarket movers'), el('p', { class: message ? 'warn' : 'quiet' }, message || 'Loading scans')); return; }
  if (!state.available) { root.replaceChildren(el('h2', {}, 'Premarket movers'), el('p', { class: 'warn' }, state.problem)); return; }
  const scan = state.scan;
  if (scan && !scan.movers.some((m) => m.symbol === picked)) picked = scan.movers[0]?.symbol ?? null;
  const focus = document.activeElement?.closest('#movers [data-key]')?.dataset.key;
  root.replaceChildren(...[
    header(), el('div', { id: 'job', role: 'status' }), message && el('p', { class: 'warn', role: 'alert' }, message),
    missedScan(),
    ...(view === 'outcomes' ? outcomesView(render, showScan) : scan ? [
      warning(scan), conditions(scan),
      el('div', { class: 'mv-grid' },
        el('div', {}, moversTable(scan), watchlist(scan)),
        el('article', { class: 'mv-story', 'aria-live': 'polite' }, ...story(scan))),
    ] : [
      el('p', {}, 'No scans yet. Run one between 04:00 and 09:30 New York time to see the biggest moves and what may explain them.'),
      watchlist(null),
    ]),
  ].filter(Boolean));
  renderJob();
  if (focus) root.querySelector(`[data-key="${CSS.escape(focus)}"]`)?.focus();
}

function header() {
  const pick = el('select', { 'aria-label': 'Scan to show', 'data-key': 'scans', onchange: (e) => { shown = Number(e.target.value); picked = null; loadMovers(); } },
    ...state.scans.map((s) => el('option', { value: s.id, selected: s.id === state.scan?.id }, `${when(s.started_at)}: ${s.movers} mover${s.movers === 1 ? '' : 's'}`)));
  const tab = (name, label) => el('button', { 'aria-pressed': String(view === name), 'data-key': `view-${name}`, onclick: () => showView(name) }, label);
  return el('header', { class: 'mv-head' },
    el('div', {}, el('div', { class: 'mv-name' }, el('h2', {}, 'Premarket movers'), el('div', { class: 'seg', role: 'group', 'aria-label': 'Show' }, tab('scans', 'Scans'), tab('outcomes', 'Outcomes'))),
      el('p', { class: 'quiet' }, view === 'outcomes' ? 'What each mover did after the scan. It describes the past and is not a forecast.' : state.open ? 'Premarket is open until 09:30 New York time.' : 'Premarket is closed. Prices are fresh from 04:00 to 09:30 New York time on weekdays.')),
    el('div', { class: 'mv-actions' },
      state.scans.length && view === 'scans' ? pick : '',
      el('button', { class: 'secondary', popovertarget: 'scan-settings', 'data-key': 'settings' }, 'Scan settings'),
      el('button', { class: 'secondary', popovertarget: 'connections', 'data-key': 'connections' }, 'Connections'),
      el('button', { class: 'primary', disabled: running(), 'data-key': 'run', onclick: () => act('movers/scan') }, running() ? 'Working' : 'Run scan')));
}

function renderJob() {
  const box = document.getElementById('job');
  if (!box) return;
  const job = state?.job;
  if (!job || (!job.running && !job.error && !job.note)) { box.replaceChildren(); return; }
  if (!job.running) { box.replaceChildren(el('p', { class: job.error ? 'warn' : 'quiet' }, job.error ?? job.note)); return; }
  const fill = el('i');
  if (job.total) fill.style.transform = `scaleX(${job.done / job.total})`;
  box.replaceChildren(
    el('p', {}, `${job.stage}${job.total ? `, ${job.done} of ${job.total}` : ''}`),
    el('div', { class: `bar${job.total ? '' : ' open'}` }, fill),
    ...job.recent.slice(0, 1).map((line) => el('p', { class: 'quiet' }, line)));
}

/** A scan only runs when this computer is on, or asleep and allowed to wake. */
function missedScan() {
  if (!state.missed) return null;
  const today = state.missed === state.today;
  return el('p', { class: 'warn' }, `No scan ran before the open ${today ? 'today' : `on ${shortDay(state.missed)}`}, so ${today ? 'today' : 'that day'} has no movers. Scheduled scans need this computer on, or asleep rather than shut down.`);
}

function warning(scan) {
  const m = scan.market;
  if (!m?.warning) return null;
  return el('section', { class: 'warn mv-alarm', role: 'alert' },
    el('h3', {}, m.line),
    el('p', {}, 'A stock that gapped may just be moving with the market. In testing, only about 4 in 10 large stocks closed within their normal range on days like this, against 8 in 10 normally. It says moves are large, not which way they go next.'),
    ...(m.headlines.length ? [el('p', {}, el('b', {}, 'Market headlines that may explain it')), sources(m.headlines)]
      : [el('p', {}, m.headlines_complete ? 'No clear market-wide headline since the last close.' : 'Market headlines could not be fetched.')]));
}

function conditions(scan) {
  const c = scan.counts, other = c.total - c.fresh - c.stale - c.missing;
  const part = (name, n, label) => ({ name, n, label });
  const parts = [part('fresh', c.fresh, 'Fresh'), part('stale', c.stale, 'Stale'), part('none', c.missing, 'No premarket price'), part('other', other, 'Not a stock or not checked')];
  const notes = [
    c.failed_batches && `${c.failed_batches} quote batch${c.failed_batches === 1 ? '' : 'es'} failed, so some stocks were not checked.`,
    c.doubtful && `${c.doubtful} stock${c.doubtful === 1 ? ' was' : 's were'} left out, because the previous close does not match Yahoo's own figure.`,
  ].filter(Boolean);
  return el('section', { class: 'mv-conditions' },
    el('p', { class: `call${scan.low ? ' down' : ''}` }, scan.verdict),
    el('div', { class: 'mv-band', role: 'img', 'aria-label': parts.map((p) => `${count(p.n)} ${p.label.toLowerCase()}`).join(', ') },
      ...parts.filter((p) => p.n > 0).map((p) => el('i', { class: p.name, style: `flex:${p.n}` }))),
    el('p', { class: 'mv-legend quiet' }, ...parts.map((p) => el('span', {}, el('i', { class: p.name }), `${p.label} ${count(p.n)}`))),
    ...notes.map((n) => el('p', { class: 'down' }, n)),
    scan.market && !scan.market.warning && el('p', { class: 'quiet' }, scan.market.line),
    scan.filters && el('p', { class: 'quiet' }, scan.filters));
}

function moversTable(scan) {
  const change = (c) => (c === 'New' ? 'New' : c.replace('\u25b2 ', 'Up ').replace('\u25bc ', 'Down '));
  const ranked = scan.movers.some((m) => m.change);
  const rows = scan.movers.map((m) => el('tr', { 'aria-selected': String(m.symbol === picked), onclick: () => {
    picked = m.symbol;
    render();
    // On a phone the write-up is below the tables.
    if (matchMedia('(max-width: 1000px)').matches) root.querySelector('.mv-story').scrollIntoView();
  } },
    el('td', { class: 'mv-left' }, String(m.rank)),
    el('th', { scope: 'row' }, el('button', { class: 'mv-pick', 'data-key': `m-${m.symbol}`, title: m.name }, m.symbol), m.watched && el('small', {}, ' watched'), m.split && el('small', {}, ' split')),
    ranked && el('td', { class: 'quiet' }, change(m.change)),
    el('td', {}, m.doubt ? el('span', { class: 'quiet' }, 'In doubt') : gapText(m.gap)), el('td', {}, price(m.price)), el('td', { class: 'mv-wide mv-time' }, clock(m.time)),
    el('td', { class: 'mv-wide mv-left' }, m.research)));
  const filtered = Object.entries(scan.filtered_out).map(([k, n]) => `${k.toLowerCase()} ${count(n)}`).join(', ');
  return el('section', {},
    el('h3', {}, `Movers (${scan.movers.length})`),
    scan.unfinished > 0 && !running() && el('p', {}, `${scan.unfinished} write-up${scan.unfinished === 1 ? ' is' : 's are'} missing or incomplete. `,
      el('button', { class: 'link', 'data-key': 'research', onclick: () => act(`movers/research/${scan.id}`) }, 'Write them up')),
    rows.length ? el('table', { class: 'mv-table' },
      el('thead', {}, el('tr', {}, ...['#', 'Stock', ranked && 'Rank', 'Gap', 'Price'].filter(Boolean).map((h, i) => el('th', { scope: 'col', class: i < 2 && 'mv-left' }, h)), el('th', { scope: 'col', class: 'mv-wide mv-time' }, 'Time'), el('th', { scope: 'col', class: 'mv-wide mv-left' }, 'Research'))),
      el('tbody', {}, ...rows))
      : el('p', { class: 'quiet' }, scan.premarket ? `No fresh movers passed the filters.${filtered ? ` Filtered out: ${filtered}.` : ''}` : 'This scan ran outside premarket hours, so no prices were fresh.'));
}

/* ---------- write-up ---------- */

const sources = (items) => el('ul', { class: 'mv-sources' }, ...items.map((s) => el('li', {},
  s.url ? el('a', { href: s.url, target: '_blank', rel: 'noopener noreferrer' }, s.title) : s.title,
  el('small', {}, [s.publisher, s.kind, ...s.flags].filter(Boolean).join(', ')))));

function story(scan) {
  const m = scan.movers.find((x) => x.symbol === picked);
  if (!m) return [el('p', { class: 'quiet' }, 'Pick a mover to see what may explain it.')];
  const w = m.write_up;
  return [
    el('h3', {}, m.symbol, ' ', m.doubt ? '' : gapText(m.gap)),
    el('p', { class: 'quiet' }, `${m.name}, ${price(m.price)} at ${clock(m.time)} New York`),
    el('button', { class: 'secondary', 'data-key': 'chart', onclick: () => openStock(m.symbol.replace('-', '.')) }, 'Open chart'),
    m.doubt && el('p', { class: 'warn' }, `This saved gap of ${signed(m.gap, 0)}% is probably wrong. Yahoo's own figure was ${signed(m.doubt, 1)}%, which usually means a stock split took effect that morning.`),
    m.split && el('p', { class: 'warn' }, `${m.split[0].toUpperCase()}${m.split.slice(1)} that day. The gap is measured from the adjusted previous close, ${price(m.close)}.`),
    ...(w.outcome ? [
      el('p', { class: 'call' }, w.outcome, w.category ? `: ${w.category}` : ''),
      w.summary && el('p', {}, w.summary), w.uncertainty && el('p', { class: 'quiet' }, w.uncertainty), w.problem && el('p', { class: 'quiet' }, w.problem),
      w.cited.length > 0 && el('h4', {}, 'Sources'), w.cited.length > 0 && sources(w.cited), w.caution && el('p', { class: 'down' }, w.caution),
    ] : [el('p', { class: 'quiet' }, w.missing)]),
    ...(m.history ? history(m.history) : []),
    w.others.length > 0 && el('h4', {}, w.outcome ? 'Also looked at' : 'News that morning'), w.others.length > 0 && sources(w.others),
    w.foot && el('p', { class: 'quiet' }, w.foot),
    w.outcome === 'Documented event' && el('p', { class: 'quiet' }, 'The event is sourced. That it caused the move is an interpretation.'),
  ].filter(Boolean);
}

/** What followed gaps like this one. The past of a group, not a forecast for this stock. */
function history(h) {
  const year = (d) => d.slice(0, 4);
  const spread = `${signed(h.low, 1)}% to ${signed(h.high, 1)}%`;
  const b = h.before, before = b ? `From ${year(b.first)} to ${year(b.last)} the middle one moved ${signed(b.middle, 1)}% and similar stocks ${signed(b.similar, 1)}% (${b.movers.toLocaleString('en-US')} times). ` : '';
  return [
    el('h4', {}, 'After gaps like this one'),
    el('p', {}, `From ${year(h.first)} to ${year(h.last)}, a stock priced ${h.price.replace('Under', 'under').replace(' and up', ' or more')} opened ${h.size.replace(' and up', ' or more')} ${h.way} ${h.movers.toLocaleString('en-US')} times. Over the 5 trading days after, ${Math.round(h.rose * 100)}% rose, and the middle one moved ${signed(h.middle, 1)}%. Similar stocks without a gap: ${signed(h.similar, 1)}%.`),
    el('p', { class: 'quiet' }, `Counted from the close of the day of the gap. The likely range of the middle is ${spread}, but single stocks went much further both ways. ${before}Stocks that have since left the exchange are missing. It describes the past and is not a forecast.`),
  ];
}

/* ---------- watchlist and settings ---------- */

async function save(changes) {
  await api('movers/settings', 'POST', changes);
  await loadMovers();
}
function watchlist(scan) {
  const list = state.settings.watchlist;
  const rows = (scan?.watchlist ?? []).map((w) => el('tr', {},
    el('th', { scope: 'row' }, el('button', { class: 'mv-pick', 'data-key': `w-${w.symbol}`, title: w.name, onclick: () => (moverIn(scan, w.symbol) ? (picked = w.symbol, render()) : openStock(w.symbol.replace('-', '.'))) }, w.symbol)),
    el('td', {}, gapText(w.gap)), el('td', {}, price(w.price)), el('td', { class: 'mv-left' }, w.status)));
  return el('section', {},
    el('div', { class: 'mv-title' }, el('h3', {}, `Watchlist (${list.length})`),
      el('button', { class: 'link', 'data-key': 'edit', onclick: () => { editing = !editing; render(); if (editing) root.querySelector('#watch-add').focus(); } }, editing ? 'Done' : list.length ? 'Edit' : 'Add stocks')),
    editing && editor(list),
    !editing && rows.length > 0 && el('table', { class: 'mv-table' },
      el('thead', {}, el('tr', {}, ...['Stock', 'Gap', 'Price'].map((h, i) => el('th', { scope: 'col', class: !i && 'mv-left' }, h)), el('th', { scope: 'col', class: 'mv-left' }, 'In this scan'))),
      el('tbody', {}, ...rows)),
    !list.length && el('p', { class: 'quiet' }, 'Stocks here are checked in every scan and count as movers whenever they gap enough, even below your price or volume limits.'));
}
function editor(list) {
  const note = el('p', { class: 'down', role: 'alert' });
  const change = async (next) => { try { await save({ watchlist: next }); root.querySelector('#watch-add')?.focus(); } catch (error) { note.textContent = error.message; } };
  const names = el('datalist', { id: 'watch-names' });
  const input = el('input', { id: 'watch-add', list: 'watch-names', autocomplete: 'off', placeholder: 'Ticker or company', 'aria-label': 'Add a stock to the watchlist', oninput: async () => {
    const { results } = await api(`movers/names?q=${encodeURIComponent(input.value)}`).catch(() => ({ results: [] }));
    names.replaceChildren(...results.map((r) => el('option', { value: r.symbol }, r.name)));
  } });
  return el('div', {},
    el('form', { class: 'mv-add', onsubmit: (e) => { e.preventDefault(); if (input.value.trim()) change([...list, input.value.trim()]); } }, input, names, el('button', { class: 'secondary' }, 'Add')),
    note,
    el('ul', { class: 'mv-chips' }, ...list.map((s) => el('li', {}, s, el('button', { 'aria-label': `Remove ${s}`, title: `Remove ${s}`, onclick: () => change(list.filter((x) => x !== s)) }, 'Remove')))),
    el('p', { class: 'quiet' }, 'Changes apply to the next scan.'));
}

const FIELDS = [
  ['minimum_gap', 'Smallest gap, up or down (%)', 0, 1000, 0.5], ['maximum_candidates', 'Movers to keep', 1, 100, 1],
  ['minimum_price', 'Lowest premarket price (USD)', 0, 10000, 0.5], ['minimum_average_volume', 'Lowest average daily volume', 0, 1e9, 10000],
  ['freshness_minutes', 'A fresh price is at most this old (minutes)', 1, 60, 1], ['news_lookback_hours', 'News from the last (hours)', 1, 168, 1],
  ['web_search_max_credits', 'Firecrawl credits per scan, at most', 0, 1000, 1],
];
export function renderScanSettings(pop) {
  if (!state?.available) { pop.replaceChildren(el('p', {}, 'Settings are not available.')); return; }
  const note = el('p', { role: 'status' });
  const form = el('form', { class: 'mv-settings', onsubmit: async (e) => {
    e.preventDefault();
    const data = new FormData(form);
    try {
      await save({ ...Object.fromEntries(FIELDS.map(([k]) => [k, Number(data.get(k))])), write_ups: data.has('write_ups') });
      pop.hidePopover();
    } catch (error) { note.className = 'down'; note.textContent = error.message; }
  } },
  ...FIELDS.map(([key, label, min, max, step]) => el('label', {}, label, el('input', { type: 'number', name: key, min, max, step: 'any', required: true, value: state.settings[key], 'data-step': step }))),
  el('label', { class: 'mv-check' }, el('input', { type: 'checkbox', name: 'write_ups', checked: state.settings.write_ups }), 'Write up the movers after each scan'),
  el('p', {}, `Write-ups use ${state.writer}. Change the model or your Firecrawl key under Connections.`), note,
  el('button', { class: 'primary' }, 'Save for the next scan'));
  pop.replaceChildren(el('h3', {}, 'Scan settings'), form);
}

/* ---------- connections ---------- */

const KEY_STATES = {
  saved: "A key is saved in your computer's credential store.",
  environment: 'A key is set by MARKET_SCREENER_FIRECRAWL_KEY on this computer.',
  session: 'A key is set until the server stops.',
  none: 'No key yet.',
  unreadable: 'The credential store could not be read.',
};
export async function renderConnections(pop) {
  pop.replaceChildren(el('h3', {}, 'Connections'), el('p', {}, 'Looking for Ollama'));
  let now;
  try { now = await api('movers/connections'); } catch (error) { pop.replaceChildren(el('h3', {}, 'Connections'), el('p', { class: 'down' }, error.message)); return; }
  pop.replaceChildren(el('h3', {}, 'Write-up model'), ollamaForm(now, pop), el('h3', {}, 'News search'), keyForm(now));
}

function ollamaForm(now, pop) {
  const note = el('p', { role: 'status' }), choice = el('div');
  const say = (text, bad) => { note.className = bad ? 'down' : ''; note.textContent = text; };
  const showModels = ({ models, problem }) => {
    // Without a list, the name can still be typed.
    const listed = models.length > 0;
    choice.replaceChildren(el('label', {}, 'Model', listed
      ? el('select', { name: 'model' }, ...models.map((m) => el('option', { value: m, selected: m === now.model }, m)))
      : el('input', { name: 'model', value: now.model, required: true, autocomplete: 'off' })));
    if (problem) say(problem, true);
    else if (!models.includes(now.model)) say(`The saved model, ${now.model}, is not installed there. Pick one and save.`, true);
    else say('');
  };
  const address = el('input', { name: 'ollama_url', value: now.ollama_url, required: true, autocomplete: 'off', spellcheck: 'false', onchange: async () => {
    say('Looking for models');
    try { showModels(await api('movers/connections/models', 'POST', { ollama_url: address.value })); } catch (error) { say(error.message, true); }
  } });
  const form = el('form', { class: 'mv-connect', onsubmit: async (e) => {
    e.preventDefault();
    try {
      await api('movers/connections', 'POST', Object.fromEntries(new FormData(form)));
      pop.hidePopover();
      await loadMovers();
    } catch (error) { say(error.message, true); }
  } },
  el('label', {}, 'Ollama address', address), choice, note,
  el('button', { class: 'primary' }, 'Save'));
  showModels(now);
  return form;
}

function keyForm(now) {
  const status = el('p', { role: 'status' });
  const box = el('div', { class: 'mv-connect' });
  const draw = (key, problem) => {
    status.className = problem ? 'down' : '';
    status.textContent = problem ?? KEY_STATES[key];
    const input = el('input', { type: 'password', autocomplete: 'off', spellcheck: 'false', required: true });
    const send = async (path, body) => {
      input.value = ''; // the key is not kept in the page, whatever happens next
      try { draw((await api(path, 'POST', body)).key); } catch (error) { draw(key, error.message); }
    };
    box.replaceChildren(
      el('p', {}, `Firecrawl searches the web for movers that Yahoo has no news on. It needs your own free account.${now.credits ? '' : ' It is off: credits per scan is 0 in Scan settings.'}`),
      status,
      ...(key === 'environment' ? [] : [
        el('form', { onsubmit: (e) => { e.preventDefault(); send('movers/key', { key: input.value }); } },
          el('label', {}, key === 'none' ? 'Firecrawl key' : 'Replace the key', input), el('button', { class: 'secondary' }, 'Save key')),
        key === 'saved' || key === 'session' ? el('button', { class: 'link', onclick: () => send('movers/key/forget') }, 'Remove the key') : '',
      ]),
      el('p', {}, now.secure ? 'Saving does not check that the key works.' : 'This computer has no credential store, so the key is only kept until the server stops.'));
  };
  draw(now.key);
  return box;
}
