// What each premarket mover did after the scan. It describes the past and predicts nothing.
import { api, el, openStock } from './app.js';
import { signed } from './chart-kit.js';
import { compare, dataHealth, forgetPatterns, spark, throughTheDay } from './patterns.js';

const FIRST_DAYS = 5; // shown before "Show all"
const NEWS = { event: 'Event', none: 'No event found', unknown: 'Not written up', rebuilt: 'Rebuilt, no news' };
let data = null, message = '', updating = false, all = false, withRebuilt = true;

const day = (d, options = { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' }) => new Date(`${d}T12:00Z`).toLocaleDateString('en-GB', { timeZone: 'UTC', ...options });
export const shortDay = (d) => day(d, { weekday: 'long', day: 'numeric', month: 'long' });
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const move = (n) => (n === null ? el('span', { class: 'quiet' }, '\u2013') : el('span', { class: n > 0 ? 'up' : n < 0 ? 'down' : '' }, `${signed(n, 1)}%`));
const share = (n, of) => (of ? `${Math.round((n / of) * 100)}%` : '\u2013');

/** Show what is saved straight away, then look up any prices that are missing. */
export async function loadOutcomes(draw) {
  forgetPatterns(); // also an error from the last time
  try {
    data = await api('outcomes');
    message = '';
    if (data.due && !updating) {
      updating = true;
      draw();
      try { data = await api('outcomes', 'POST'); forgetPatterns(); } finally { updating = false; }
    }
  } catch (error) { message = error.message; }
  draw();
  try {
    if ((await api('intraday')).due) {
      await api('intraday', 'POST'); // Yahoo drops these prices after 59 days
      forgetPatterns();
      draw();
    }
  } catch { /* the page shows what is saved, and the next visit tries again */ }
}

export function outcomesView(redraw, openScan) {
  const status = updating ? el('p', { class: 'quiet', role: 'status' }, 'Looking up the missing prices.') : message && el('p', { class: 'warn', role: 'alert' }, message);
  if (!data) return [status || el('p', { class: 'quiet' }, 'Loading outcomes')];
  if (!data.rows.length) return [status, headline(redraw)].filter(Boolean);
  const width = document.getElementById('movers')?.querySelector('.mv-conditions, .mv-head')?.clientWidth;
  return [status, headline(redraw), compare(withRebuilt, redraw), throughTheDay(withRebuilt, redraw, width), groups(), list(redraw, openScan), dataHealth(redraw)].filter(Boolean);
}
const part = () => (withRebuilt ? data.everything : data.scans_only);

function headline(redraw) {
  const { scanned, enough, since } = data, { days } = part(), whole = part().groups[0], filled = scanned.rebuilt.length;
  if (!data.rows.length) return el('p', {}, 'No movers yet. They appear here after the first scan before the open.');
  const missed = scanned.missed.slice(-5).map((d) => day(d, { day: 'numeric', month: 'short' }));
  return el('section', { class: 'mv-conditions' },
    whole.movers ? el('p', { class: 'call' }, `By the close, ${share(whole.further, whole.movers)} of movers had gone further, ${share(whole.partly, whole.movers)} had given some back and ${share(whole.reversed, whole.movers)} had reversed.`)
      : el('p', { class: 'call' }, 'No finished days yet. Prices are added after each close.'),
    days < enough && el('p', { class: 'down' }, `Too early to rely on: ${plural(days, 'day')} so far, and stocks move together on any one day. Wait for about ${enough} days.`),
    el('p', { class: scanned.missed.length ? 'down' : 'quiet' }, `Scans ran on ${scanned.days} of ${plural(scanned.of, 'trading day')} since ${day(since, { day: 'numeric', month: 'short', year: 'numeric' })}.`,
      filled ? ` ${filled} more ${filled === 1 ? 'was' : 'were'} rebuilt from Yahoo\u2019s saved prices, without news.` : '',
      missed.length ? ` Latest without one: ${missed.join(', ')}.` : ''),
    filled > 0 && el('label', { class: 'mv-include' }, el('input', { type: 'checkbox', checked: withRebuilt, 'data-key': 'with-rebuilt', onchange: (e) => { withRebuilt = e.target.checked; redraw(); } }), 'Include rebuilt days'));
}

function groups() {
  const heads = [['Movers'], ['Days', 1], ['Went further'], ['Gave some back'], ['Reversed'], ['At the open', 1], ['At the close'], ['1 day later', 1], ['5 days later', 1]];
  return el('section', {},
    el('h3', {}, 'How the gaps ended the day'),
    el('div', { class: 'mv-scroll' }, el('table', { class: 'mv-table mv-groups' },
      el('thead', {},
        el('tr', { class: 'mv-over' }, el('td'), el('td'), el('td', { class: 'mv-wide' }), el('th', { scope: 'colgroup', colspan: 3 }, 'By the close'), el('th', { scope: 'colgroup', colspan: 4 }, 'Middle move from the scan\u2019s price')),
        el('tr', {}, el('th', { scope: 'col', class: 'mv-left' }, 'Group'), ...heads.map(([h, wide]) => el('th', { scope: 'col', class: wide && 'mv-wide' }, h)))),
      el('tbody', {}, ...part().groups.filter((g) => g.movers).map((g) => el('tr', {},
        el('th', { scope: 'row' }, g.name), el('td', {}, String(g.movers)), el('td', { class: 'mv-wide' }, String(g.days)),
        el('td', {}, share(g.further, g.movers)), el('td', {}, share(g.partly, g.movers)), el('td', {}, share(g.reversed, g.movers)),
        el('td', { class: 'mv-wide' }, move(g.open)), el('td', {}, move(g.close)), el('td', { class: 'mv-wide' }, move(g.next)), el('td', { class: 'mv-wide' }, move(g.week))))))),
    el('p', { class: 'quiet mv-note' }, 'Went further: closed at the scan\u2019s price or beyond it. Reversed: closed on the other side of the previous close. In a middle move, half of the movers did better and half did worse. The later columns leave out movers whose days have not passed yet. Trading costs are not included, and prices before the open can be hard to trade at.'));
}

function list(redraw, openScan) {
  const rows = data.rows.filter((r) => withRebuilt || !r.rebuilt), days = [...new Set(rows.map((r) => r.day))], shown = all ? days : days.slice(0, FIRST_DAYS);
  const cells = (r) => (r.problem && [r.open, r.close, r.next, r.week].every((v) => v == null) ? [el('td', { colspan: 5, class: 'quiet' }, r.problem)]
    : [el('td', { class: 'mv-wide' }, move(r.open)), el('td', { class: 'mv-wide' }, spark(r, withRebuilt)), el('td', {}, move(r.close)), el('td', { class: 'mv-wide' }, move(r.next)), el('td', {}, move(r.week))]);
  return el('section', {},
    el('h3', {}, 'Every mover'),
    el('p', { class: 'quiet mv-note' }, 'Moves are from the stock\u2019s last scanned price before the open. Pick a stock to see its scan and news, or its chart if the day was rebuilt.'),
    el('div', { class: 'mv-scroll' }, el('table', { class: 'mv-table' },
      el('thead', {}, el('tr', {}, el('th', { scope: 'col', class: 'mv-left' }, 'Stock'), el('th', { scope: 'col', class: 'mv-left mv-wide' }, 'News'), el('th', { scope: 'col' }, 'Gap'),
        el('th', { scope: 'col', class: 'mv-wide' }, 'Open'), el('th', { scope: 'col', class: 'mv-wide' }, 'The day'), el('th', { scope: 'col' }, 'Close'), el('th', { scope: 'col', class: 'mv-wide' }, '1 day later'), el('th', { scope: 'col' }, '5 days later'))),
      ...shown.map((d) => {
        const movers = rows.filter((r) => r.day === d);
        return el('tbody', {},
          el('tr', { class: 'mv-day' }, el('th', { scope: 'rowgroup', colspan: 8 }, day(d), el('small', {}, ` ${plural(movers.length, 'mover')}${movers[0].rebuilt ? ', rebuilt' : ''}`))),
          ...movers.map((r) => el('tr', {},
            el('th', { scope: 'row' }, el('button', { class: 'mv-pick', 'data-key': `o-${d}-${r.symbol}`, title: `${r.name}, ${r.price.toFixed(2)} at ${r.time} New York`, onclick: () => (r.rebuilt ? openStock(r.symbol.replace('-', '.')) : openScan(r.scan_id, r.symbol)) }, r.symbol)),
            el('td', { class: 'mv-left mv-wide' }, r.category && r.category !== 'none' ? `${NEWS[r.news]}: ${r.category}` : NEWS[r.news]),
            el('td', {}, move(r.gap)), ...cells(r))));
      }))),
    days.length > FIRST_DAYS && el('p', {}, el('button', { class: 'link', 'data-key': 'all-days', onclick: () => { all = !all; redraw(); } }, all ? `Show the latest ${FIRST_DAYS} days` : `Show all ${days.length} days`)));
}
