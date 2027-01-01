// What movers did, compared by group and followed through the day. It describes the past and predicts nothing.
import { api, el } from './app.js';
import { signed } from './chart-kit.js';

const BY = { price: 'Price', size: 'Size of the gap', direction: 'Up or down', market: 'The market that day', news: 'News' };
const UNTIL = { open: 'the open', close: 'the close', next: '1 day later', week: '5 days later' };
const WAY = { both: 'Up and down gaps', up: 'Gaps up only', down: 'Gaps down only' };
// Minutes after the open. The last one is the close, which comes three hours earlier on half days.
const AT = { '09:30': 0, '09:45': 15, '10:00': 30, '11:00': 90, '12:00': 150, '16:00': 390 };
const NAME = { '16:00': 'Close' };
const LINES = [['Gapped up', 'rise'], ['Gapped down', 'fall']];

const asked = { by: 'price', until: 'close', direction: 'both' };
const answers = new Map(); // by address: the reply, or the error's message, or null while it is on its way

/** Forget the answers, because the saved prices have changed. */
export const forgetPatterns = () => answers.clear();

function answer(path, redraw) {
  if (!answers.has(path)) {
    answers.set(path, null);
    api(path).then((reply) => answers.set(path, reply), (error) => answers.set(path, error.message)).then(redraw);
  }
  return answers.get(path);
}

const waiting = (reply) => (reply === null ? el('p', { class: 'quiet', role: 'status' }, 'Working it out')
  : typeof reply === 'string' ? el('p', { class: 'warn', role: 'alert' }, reply) : null);
const percent = (n) => (n === null ? '\u2013' : Math.abs(n) < 0.05 ? '0.0%' : `${signed(n, 1)}%`);
const tone = (n) => (n > 0 ? 'up' : n < 0 ? 'down' : '');

function svg(tag, props = {}, ...children) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  node.append(...children.filter(Boolean));
  return node;
}

/** Round steps for an axis from low to high, with about this many of them. */
export function steps(low, high, about = 5) {
  const rough = (high - low) / about, size = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((n) => n * size).find((n) => n >= rough);
  const list = [];
  for (let n = Math.ceil(low / step - 1e-9); n <= high / step + 1e-9; n += 1) list.push(Number((n * step).toPrecision(12)) || 0);
  return list;
}

// ---------- compare by group ----------

export function compare(rebuilt, redraw) {
  const reply = answer(`patterns?${new URLSearchParams({ ...asked, rebuilt })}`, redraw);
  const choose = (key, options, label) => el('label', { class: 'mv-choice' }, el('span', {}, label),
    el('select', { 'data-key': `patterns-${key}`, onchange: (e) => { asked[key] = e.target.value; redraw(); } },
      ...Object.entries(options).map(([value, name]) => el('option', { value, selected: asked[key] === value }, name))));
  return el('section', {},
    el('h3', {}, 'Compare movers'),
    el('div', { class: 'mv-choices' }, choose('by', BY, 'By'), choose('until', UNTIL, 'From the scan until'), choose('direction', WAY, 'Of')),
    waiting(reply) || compared(reply));
}

const NO_GROUP = {
  news: 'because rebuilt mornings have no news, and not every mover was written up', market: 'because the market\u2019s prices of their day are not saved' };

function compared({ groups, all, days, enough, without }) {
  const rows = [...groups.filter((g) => g.movers), all];
  if (!all.movers) return el('p', { class: 'quiet' }, 'No finished movers for this choice yet.');
  const ends = rows.flatMap((g) => [g.move, g.low, g.high]).filter((n) => n !== null);
  const low = Math.min(0, ...ends), high = Math.max(0, ...ends), room = (high - low || 1) * 0.04;
  const place = (n) => ((n - low + room) / (high - low + 2 * room)) * 100;
  const mark = (g) => el('div', { class: 'mv-range', title: `${g.name}: ${percent(g.move)}${g.low === null ? '' : `, likely between ${percent(g.low)} and ${percent(g.high)}`}` },
    el('i', { class: 'zero', style: `left:${place(0)}%` }),
    g.low !== null && el('i', { class: 'reach', style: `left:${place(g.low)}%;width:${place(g.high) - place(g.low)}%` }),
    el('i', { class: `dot ${tone(g.move)}`, style: `left:${place(g.move)}%` }));
  return el('div', {},
    el('div', { class: 'mv-scroll' }, el('table', { class: 'mv-table mv-compare' },
      el('thead', {}, el('tr', {}, el('th', { scope: 'col', class: 'mv-left' }, 'Group'), el('th', { scope: 'col' }, 'Movers'), el('th', { scope: 'col', class: 'mv-wide' }, 'Days'),
        el('th', { scope: 'col' }, 'Rose'), el('th', { scope: 'col' }, 'Middle move'), el('th', { scope: 'col', class: 'mv-wide' }, 'Likely range'), el('th', { scope: 'col', class: 'mv-wide mv-left', 'aria-label': 'Drawn' }, el('div', { class: 'mv-range' }, el('span', { class: 'mv-zero', style: `left:${place(0)}%` }, '0%'))))),
      el('tbody', {}, ...rows.map((g) => el('tr', { class: g === all && 'mv-all' },
        el('th', { scope: 'row' }, g.name), el('td', {}, String(g.movers)), el('td', { class: 'mv-wide' }, String(g.days)),
        el('td', {}, `${Math.round(g.rose * 100)}%`), el('td', {}, el('span', { class: tone(g.move) }, percent(g.move)), g.low !== null && el('small', { class: 'mv-thin' }, `${percent(g.low)} to ${percent(g.high)}`)),
        el('td', { class: 'mv-wide' }, g.low === null ? el('span', { class: 'quiet' }, 'Too few days') : `${percent(g.low)} to ${percent(g.high)}`),
        el('td', { class: 'mv-wide mv-left' }, mark(g))))))),
    without > 0 && el('p', { class: 'quiet mv-note' }, `${without} of these ${all.movers} movers ${without === 1 ? 'is' : 'are'} in no group${NO_GROUP[asked.by] ? `, ${NO_GROUP[asked.by]}` : ''}.`),
    el('p', { class: 'quiet mv-note' }, `Half of a group did better than its middle move and half did worse. The likely range shows how far the middle could be off by chance: if two ranges overlap a lot, the groups may not differ at all. ${days < enough ? `With ${days} days it is wide. ` : ''}Look at many groups and some will stand out by luck, so treat a difference as a question to test, not an answer.`));
}

// ---------- through the day ----------

export function throughTheDay(rebuilt, redraw, width) {
  const reply = answer(`intraday?${new URLSearchParams({ rebuilt })}`, redraw), wait = waiting(reply);
  if (!wait && !reply.movers) return null;
  return el('section', {}, el('h3', {}, 'Through the day'), wait || day(reply, width));
}

function day({ groups, movers, days }, wide) {
  const lines = LINES.map(([name, colour]) => ({ ...groups.find((g) => g.name === name), colour })).filter((g) => g.path?.some((p) => p.move !== null));
  if (!lines.length) return el('p', { class: 'quiet' }, 'No prices for this choice yet.');
  const W = Math.max(300, Math.min(wide || 720, 860)), H = 250, left = 44, right = 92, top = 12, bottom = 30;
  const ends = lines.flatMap((g) => g.path.flatMap((p) => [p.move, p.low, p.high])).filter((n) => n !== null);
  const low = Math.min(0, ...ends), high = Math.max(0, ...ends);
  const x = (time) => left + (AT[time] / 390) * (W - left - right), y = (n) => top + ((high - n) / (high - low || 1)) * (H - top - bottom);
  const known = (g) => g.path.filter((p) => p.move !== null), sure = (g) => g.path.filter((p) => p.low !== null);
  const line = (points) => points.map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)} ${b.toFixed(1)}`).join('');

  const tip = el('div', { class: 'mv-tip', hidden: true });
  const cross = svg('line', { class: 'cross', y1: top, y2: H - bottom, visibility: 'hidden' });
  const show = (time) => {
    cross.setAttribute('x1', x(time)); cross.setAttribute('x2', x(time)); cross.setAttribute('visibility', 'visible');
    tip.replaceChildren(el('b', {}, NAME[time] || time), ...lines.map((g) => {
      const p = g.path.find((q) => q.time === time);
      return el('div', {}, el('i', { class: g.colour }), `${g.name} ${percent(p.move)}`, el('small', {}, ` ${p.up === null ? '' : `${Math.round(p.up * 100)}% above the scan\u2019s price, `}${p.movers} movers`));
    }));
    tip.hidden = false;
    tip.style.left = `${Math.min(x(time) + 12, W - 250)}px`;
  };
  const hide = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); };
  const times = Object.keys(AT), written = [times[0]];
  // Only the times that fit are written below the chart; the others are named when pointed at.
  const roomy = (t) => x(t) - x(written.at(-1)) >= 46 && (t === '16:00' || x('16:00') - x(t) >= 46) && written.push(t);
  const edge = times.map((t, i) => (i ? (x(times[i - 1]) + x(t)) / 2 : left - 8));

  // Names at the ends of the lines, moved apart if they would touch.
  const names = lines.map((g) => ({ g, at: y(known(g).at(-1).move) })).sort((a, b) => a.at - b.at);
  names.forEach((n, i) => { if (i && n.at - names[i - 1].at < 16) n.at = names[i - 1].at + 16; });

  const chart = svg('svg', { class: 'mv-day-chart', width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Middle move from the scan's price through the day: ${lines.map((g) => `${g.name.toLowerCase()} ${percent(known(g).at(-1).move)} by the close`).join(', ')}` },
    ...steps(low, high).map((n) => svg('g', { class: n === 0 ? 'zero' : 'grid' }, svg('line', { x1: left, x2: W - right, y1: y(n), y2: y(n) }), Object.assign(svg('text', { x: left - 8, y: y(n) + 4, 'text-anchor': 'end' }), { textContent: n === 0 ? '0%' : `${signed(n, Number.isInteger(n) ? 0 : 1)}%` }))),
    ...times.filter((t, i) => i === 0 || roomy(t)).map((t) => Object.assign(svg('text', { x: x(t), y: H - 8, 'text-anchor': 'middle' }), { textContent: NAME[t] || t })),
    ...lines.map((g) => svg('path', { class: `band ${g.colour}`, d: sure(g).length > 1 ? `${line(sure(g).map((p) => [x(p.time), y(p.high)]))}${line(sure(g).reverse().map((p) => [x(p.time), y(p.low)])).replace('M', 'L')}Z` : '' })),
    ...lines.map((g) => svg('path', { class: `line ${g.colour}`, d: line(known(g).map((p) => [x(p.time), y(p.move)])) })),
    ...lines.flatMap((g) => known(g).map((p) => svg('circle', { class: `dot ${g.colour}`, cx: x(p.time), cy: y(p.move), r: 4 }))),
    ...names.map(({ g, at }) => Object.assign(svg('text', { class: 'name', x: W - right + 10, y: at + 4 }), { textContent: g.name })),
    cross,
    ...times.map((t, i) => {
      const area = svg('rect', { class: 'hit', x: edge[i], y: 0, width: (edge[i + 1] ?? W - right + 8) - edge[i], height: H });
      area.addEventListener('pointerenter', () => show(t)); area.addEventListener('pointerdown', () => show(t));
      return area;
    }));
  chart.addEventListener('pointerleave', hide);

  const table = el('details', { class: 'mv-as-table' }, el('summary', {}, 'Show as a table'),
    el('div', { class: 'mv-scroll' }, el('table', { class: 'mv-table' },
      el('thead', {}, el('tr', {}, el('th', { scope: 'col', class: 'mv-left' }, 'Group'), ...times.map((t) => el('th', { scope: 'col' }, NAME[t] || t)), el('th', { scope: 'col' }, 'Furthest with the gap'), el('th', { scope: 'col' }, 'Furthest against it'))),
      el('tbody', {}, ...groups.map((g) => el('tr', {}, el('th', { scope: 'row' }, g.name), ...g.path.map((p) => el('td', {}, el('span', { class: tone(p.move) }, percent(p.move)))), el('td', {}, `${g.with_gap.toFixed(1)}%`), el('td', {}, `${g.against.toFixed(1)}%`)))))));
  const up = groups.find((g) => g.name === 'All movers');
  return el('div', {},
    el('div', { class: 'mv-plot' }, chart, tip),
    el('p', { class: 'quiet mv-note' }, `The middle move from the scan\u2019s price, for ${movers} movers on ${days} days. The shading shows how far it could be off by chance. During the day, half of the movers went at least ${up.with_gap.toFixed(1)}% further in the direction of their gap, and half at least ${up.against.toFixed(1)}% against it: many did both.`),
    table);
}

/** One mover's day as a small line, from the scan's price to the close. Nothing until the prices are there. */
export function spark(row, rebuilt) {
  const reply = answers.get(`intraday?${new URLSearchParams({ rebuilt })}`), path = reply?.paths?.[row.day]?.[row.symbol];
  if (!path || row.close === null) return '';
  const names = Object.keys(AT), moves = [...path, row.close], points = names.map((t, i) => [t, moves[i]]).filter(([, m]) => m !== null);
  const low = Math.min(0, ...points.map(([, m]) => m)), high = Math.max(0, ...points.map(([, m]) => m)), W = 84, H = 22;
  const x = (t) => 3 + (AT[t] / 390) * (W - 6), y = (m) => 3 + ((high - m) / (high - low || 1)) * (H - 6);
  const words = points.map(([t, m]) => `${NAME[t] || t} ${percent(m)}`).join(', ');
  return svg('svg', { class: 'mv-spark', width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': words },
    Object.assign(svg('title'), { textContent: words }),
    svg('line', { x1: 0, x2: W, y1: y(0), y2: y(0) }),
    svg('path', { d: points.map(([t, m], i) => `${i ? 'L' : 'M'}${x(t).toFixed(1)} ${y(m).toFixed(1)}`).join('') }),
    svg('circle', { class: tone(row.close), cx: x('16:00'), cy: y(row.close), r: 2.5 }));
}

// ---------- data health ----------

const FIELD = { close: 'the close', next: '1 day later', week: '5 days later' };
const date = (d) => new Date(`${d}T12:00Z`).toLocaleDateString('en-GB', { timeZone: 'UTC', weekday: 'short', day: 'numeric', month: 'short' });
let opened = false;

export function dataHealth(redraw) {
  const reply = answer('health', redraw), wait = waiting(reply);
  if (wait) return el('section', {}, el('h3', {}, 'Data health'), wait);
  const { fine, mornings, outcomes, intraday, gaps } = reply;
  const line = (good, text, items) => el('li', { class: good ? 'good' : 'gap' }, el('span', { 'aria-hidden': 'true' }, good ? '\u2713' : '!'), el('div', {}, text, items?.length > 0 && el('ul', {}, ...items.map((item) => el('li', {}, item)))));
  const lost = mornings.missing.filter((m) => !m.can), open = mornings.missing.filter((m) => m.can);
  return el('section', {},
    el('h3', {}, 'Data health'),
    el('details', { class: 'mv-health', open: opened, ontoggle: (e) => { opened = e.target.open; } },
      el('summary', { 'data-key': 'health' }, fine ? 'Complete' : 'Some data is missing', gaps.length > 0 && `, and ${gaps.length} gap${gaps.length === 1 ? '' : 's'} to look at`),
      el('ul', { class: 'mv-checks' },
        line(!mornings.missing.length, `Mornings: ${mornings.scanned} scanned and ${mornings.rebuilt} rebuilt of ${mornings.of}.`, [
          open.length > 0 && `${open.map((m) => date(m.day)).join(', ')}: can still be rebuilt. Run python rebuild.py after the close.`,
          lost.length > 0 && `${lost.map((m) => date(m.day)).join(', ')}: too long ago to rebuild.`].filter(Boolean)),
        line(!outcomes.missing.length, `Outcomes: ${outcomes.complete} of ${outcomes.movers} movers are complete, and ${outcomes.waiting} wait for days still to come.`,
          outcomes.missing.map((m) => `${m.symbol}, ${date(m.day)}: ${m.fields.map((f) => FIELD[f]).join(', ')}. ${m.why}${m.over ? '. No longer asked for.' : '. Asked for again every day.'}`)),
        line(!intraday.missing.length, `5-minute prices: ${intraday.saved} of ${intraday.movers} days saved.`,
          intraday.missing.map((m) => `${m.symbol}, ${date(m.day)}: ${m.until ? `asked for until ${date(m.until)}, then Yahoo drops it.` : 'Yahoo no longer has it.'}`)),
        gaps.length > 0 && line(false, 'Gaps to look at. They count in the tables above like any other.', gaps.map((g) => `${g.symbol}, ${date(g.day)}, ${signed(g.gap, 0)}%. ${g.why}`)))));
}
