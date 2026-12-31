// The model column: its latest call, its record against "always up", and training.
import { api, el } from './app.js';
import { longDate, signed, COLOR } from './chart-kit.js';

const pct = (n) => `${(n * 100).toFixed(1)}%`;
const gain = (n) => `${signed(n * 100)}%`; // search scores: improvement over one constant guess
let job = { status: 'idle' }, timer = null, target = null, rounds = '10';

export function renderModel(panel, stock, model, actions, range, market, morning, live, scores, versus) {
  target = { panel, stock, model, actions, range, market, morning, live, scores, versus };
  draw();
  if (!timer) poll();
}

async function poll() {
  clearTimeout(timer);
  const before = job;
  try { job = await api('training'); } catch { job = before; }
  const active = job.status === 'running' || job.status === 'stopping';
  timer = active ? setTimeout(poll, 1000) : null;
  if (before.status !== 'idle' && !active && before.status !== job.status && job.status === 'done') await target.actions.retrained(job.symbol);
  else if (JSON.stringify(before) !== JSON.stringify(job)) drawTraining();
}

function draw() {
  const { panel, stock, model, range, market, morning, live, scores, versus } = target;
  if (!stock) return;
  const kept = [...panel.querySelectorAll('details[open]')].map((d) => d.dataset.id);
  panel.replaceChildren(
    el('h2', {}, 'Expected range'), ...rangeSummary(stock, range, market, morning, live), trackRecord(stock, scores),
    el('h2', {}, 'Next 5 days against the market'), ...againstMarket(stock, versus),
    el('h2', {}, 'Direction'), ...summary(stock, model), el('div', { class: 'train', id: 'train' }), ...details(stock, model));
  panel.querySelectorAll('details').forEach((d) => { if (kept.includes(d.dataset.id)) d.open = true; });
  drawTraining();
}

const band = (r) => `${r.low.toFixed(2)} to ${r.high.toFixed(2)}`;
const day = (d) => longDate(Date.parse(d));

function rangeSummary(stock, r, market, scan, live) {
  if (!r) return [el('p', { class: 'quiet' }, 'Working out the range')];
  if (!r.exists) return [el('p', { class: 'quiet' }, `${stock.symbol} needs about two years of prices for this.`)];
  const t = (live ?? r).test, e = r.earnings, warnings = [];
  // The evening market reading only speaks for ranges made on the same evening; a scan, for the session after it.
  const m = market?.date === r.after ? market : null;
  const shock = scan?.date > r.after && scan.market?.warning;
  // Shares held in testing: see move_size.py and market.py.
  if (shock) warnings.push(`${scan.market.line} ${live ? 'Even updated ranges held only about 7 times in 10 on mornings like this in testing.' : "In testing only about 4 in 10 closes held on days like this, so don't count on this range."}`);
  if (m?.alarm) warnings.push(`Unusual market: ${pct(m.share)} of closes across ${m.companies} large stocks broke out of their ranges over the last ${m.days} days, when about 20% is normal. Ranges held about 7 times in 10 on days like this in testing.`);
  if (e.due) {
    warnings.push(live ? "Earnings came out since the last close, or are due before today's. Updated ranges held 76% of the time on such days in testing."
      : e.used ? 'Earnings are due before this close, so the range is wider and less certain. In testing, ranges like this held 76% of the time.'
        : 'Earnings are due before this close, and there are too few past reports to allow for them. Expect a bigger move than this.');
  }
  const chance = warnings.length ? '' : 'An 80% chance of landing inside. ';
  const out = [el('p', { class: 'call' }, live ? `${band(live)} at today's close` : `${band(r)} at the next close after ${day(r.after)}`)];
  out.push(...warnings.map((w) => el('p', { class: 'warn' }, w)));
  if (live) {
    const at = new Intl.DateTimeFormat('en-GB', { timeZone: 'America/New_York', hour: '2-digit', minute: '2-digit' }).format(new Date(live.time));
    out.push(
      el('p', {}, `${chance}Updated from the ${live.kind === 'open' ? 'opening price' : 'premarket price'} of ${live.price.toFixed(2)} at ${at} New York, ${signed(live.gap * 100, 1)}% from the last close. That is up to ±${pct(live.move)} from there.`),
      live.split && el('p', {}, `${live.split[0].toUpperCase()}${live.split.slice(1)} today, so these prices are not comparable with the chart yet.`),
      el('p', { class: 'quiet' }, `Last night's range was ${band(r)}.`),
      el('p', {}, `${pct(t.inside)} of closes landed inside over ${t.days} test days, using opening prices.${live.kind === 'premarket' ? ' Premarket prices are thinner, so it updates again at the open.' : ''}`));
  } else {
    const ratio = r.move / r.usual;
    const mood = ratio > 1.15 ? `wider than its usual ±${pct(r.usual)}` : ratio < 0.87 ? `narrower than its usual ±${pct(r.usual)}` : 'about usual for it';
    out.push(
      el('p', {}, `${chance}That is a move of up to ±${pct(r.move)}, ${mood}.`),
      r.widened > 0.05 && el('p', {}, `It is ${pct(r.widened)} wider than this stock's own history suggests, because many stocks have been breaking their ranges.`),
      el('p', {}, `${pct(t.inside)} of closes landed inside over ${t.days} test days. ${t.gain > 0.005
        ? `The error was ${pct(t.gain)} lower than going by the last 20 days.` : 'Going by the last 20 days does about as well.'}`));
  }
  out.push(
    e.next && !(live && e.due) && el('p', {}, `Next earnings: ${day(e.next)}, ${e.when}. This is Yahoo's date and can change.`),
    m && !m.alarm && !live && el('p', { class: 'quiet' }, `Market check: ${pct(m.share)} of closes across ${m.companies} large stocks broke their ranges over the last ${m.days} days. About 20% is normal, and 40% sets off a warning. It can't see a sudden shock coming.`),
    market && !market.date && el('p', { class: 'quiet' }, 'The market could not be checked for unusual days.'),
    el('p', { class: 'quiet' }, e.used ? 'Other news can still break the range.' : `It has no earnings history for ${stock.symbol}, so a report or other news can break it.`),
  );
  return out.filter(Boolean);
}

// Forecasts written down before their outcome was known: the one test nobody can tune to.
function trackRecord(stock, s) {
  const kinds = s?.kinds, total = kinds ? Object.values(kinds).reduce((n, k) => n + k.recorded, 0) : 0;
  const box = el('details', { 'data-id': 'record' }, el('summary', {}, 'Real track record'));
  if (!total) { box.append(el('p', { class: 'quiet' }, 'No forecasts recorded yet. From now on, each one is written down before its outcome is known, then scored.')); return box; }
  const share = (k) => (k.scored ? `${k.hits} of ${k.scored}` : k.recorded ? `${k.recorded} waiting` : 'None yet');
  const row = (label, k) => el('tr', {}, el('th', { scope: 'row' }, label), el('td', {}, share(k)), el('td', {}, k.scored ? pct(k.hits / k.scored) : ''));
  const most = Math.max(...Object.values(kinds).map((k) => k.scored));
  box.append(
    el('table', {},
      el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'All stocks'), el('th', { scope: 'col' }, 'Right'), el('th', { scope: 'col' }, 'Share'))),
      el('tbody', {}, row('Evening range', kinds.evening), row('Premarket update', kinds.premarket), row('Update at the open', kinds.open), row('Direction', kinds.direction))),
    kinds.evening.own?.scored ? el('p', {}, `${stock.symbol} alone: ${share(kinds.evening.own)} evening ranges held.`) : '',
    kinds.direction.scored ? el('p', {}, `Always saying "up" would have been right ${kinds.direction.rises} times out of ${kinds.direction.scored}.`) : '',
    el('p', { class: 'quiet' }, `Recorded since ${day(s.since)}. Ranges should hold about 80% of the time.${most < s.enough ? ` Too few to judge yet: wait for at least ${s.enough}, over many different days.` : ' Stocks move together, so a few unusual days can still swing this.'}`));
  return box;
}

// An experiment that did not pass its test (see beat_market.py), so its real scores stay beside every call.
function againstMarket(stock, v) {
  if (!v) return [el('p', { class: 'quiet' }, 'Loading the call')];
  if (!v.trained) return [el('p', { class: 'quiet' }, 'This experiment is not trained yet. Run python beat_market.py to train it.')];
  const c = v.latest, r = v.record, t = v.tested, out = [];
  if (!c) out.push(el('p', { class: 'call' }, `Nothing recorded for ${stock.symbol} yet`), el('p', { class: 'quiet' }, 'Calls are made after the close and before the next open, for stocks with current prices and over a year of history.'));
  else if (c.call === 'none') out.push(el('p', { class: 'call' }, `No call after ${day(c.after)}`), el('p', {}, "It isn't sure enough to make one. That is normal on about 9 days in 10."));
  else {
    const beat = c.call === 'beat';
    out.push(
      el('p', { class: 'call' }, `${beat ? 'Leans towards beating' : 'Leans towards lagging'} the market`),
      el('p', {}, `For the 5 trading days after ${day(c.after)}, compared with SPY, a fund of 500 large US companies. It puts the chance of ${beat ? 'beating' : 'lagging'} it at ${pct(beat ? c.chance : 1 - c.chance)}.`),
      el('p', {}, `Simply betting against the last 5 days says ${c.simple === c.call ? 'the same' : 'the opposite'}.`));
  }
  out.push(el('p', {}, `An experiment that did not pass its test: its calls were right ${pct(t.right)} of the time on ${t.stocks} large stocks, ${t.from} to ${t.to}, and that simple bet ${pct(t.simple)}. The difference could be luck.`));
  if (!v.tested_on) out.push(el('p', { class: 'quiet' }, `${stock.symbol} was not one of those stocks, so it may do worse here.`));
  const box = el('details', { 'data-id': 'versus' }, el('summary', {}, 'Its live record'));
  if (!r.nights) box.append(el('p', { class: 'quiet' }, 'Nothing recorded yet.'));
  else {
    const waiting = r.calls - r.scored;
    if (r.scored) {
      const row = (label, n) => el('tr', {}, el('th', { scope: 'row' }, label), el('td', {}, `${n} of ${r.scored}`), el('td', {}, pct(n / r.scored)));
      box.append(el('table', {},
        el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'All stocks'), el('th', { scope: 'col' }, 'Right'), el('th', { scope: 'col' }, 'Share'))),
        el('tbody', {}, row('Its calls', r.hits), row('Betting against 5 days', r.simple))));
    }
    box.append(
      el('p', {}, `${r.calls === 1 ? '1 call' : `${r.calls} calls`} in ${r.nights} chances since ${day(r.since)}.${waiting ? ` ${waiting} still waiting for ${waiting === 1 ? 'its' : 'their'} 5 days to pass.` : ''}`),
      el('p', { class: 'quiet' }, r.scored < r.enough ? `Too few to judge yet: wait for at least ${r.enough} scored calls, over many different weeks.` : 'Calls made close together share the same days, so this is still less certain than it looks.'));
  }
  return [...out, box];
}

function summary(stock, model) {
  if (!model) return [el('p', { class: 'quiet' }, 'Loading the model')];
  if (!model.exists) return [el('p', { class: 'call' }, `No model for ${stock.symbol} yet`), el('p', { class: 'quiet' }, 'Train one to predict whether the next close is higher, and test it on days it has not seen.')];
  if (model.outdated) return [el('p', { class: 'warn' }, `The saved ${stock.symbol} model was trained the old way, on price levels, which stops working once prices move out of their old range. Train it again to get a call.`)];
  const out = [];
  if (model.error) out.push(el('p', { class: 'call' }, model.error));
  if (model.prediction) {
    const after = Date.parse(model.prediction.after);
    out.push(el('p', { class: 'call' }, `${model.prediction.up ? 'Up' : 'Down'} for the next trading day after ${longDate(after)}`));
    const chance = model.prediction.chance_up;
    out.push(el('p', {}, `It puts the chance of a rise at ${pct(chance)}${Math.abs(chance - 0.5) < 0.05 ? ', close to a coin flip' : ''}.`));
    if (Date.now() - after > 5 * 864e5) out.push(el('p', { class: 'quiet' }, 'That day has already passed. The prices on file stop there.'));
  }
  const s = model.score;
  if (!s) return out; // the request failed or the model's file is damaged: there is a message, but nothing to score
  if (model.days_since > 63) out.push(el('p', { class: 'warn' }, `It has not learned from the last ${model.days_since} trading days. Train it again to include them.`));
  const row = (label, a, b) => el('tr', {}, el('th', { scope: 'row' }, label), el('td', {}, a), el('td', {}, b));
  out.push(
    el('table', {},
      el('thead', {}, el('tr', {}, el('th', {}, el('span', { class: 'sr' }, 'Score')), el('th', { scope: 'col' }, 'Model'), el('th', { scope: 'col' }, 'Always up'))),
      el('tbody', {}, row('Accuracy', pct(s.accuracy), pct(s.base_accuracy)), ...(s.auc === null ? [] : [row('AUC', s.auc.toFixed(3), '0.500')]), row('Days called up', pct(s.called_up), '100%'))),
    el('p', {}, verdict(s)),
    el('p', { class: 'quiet' }, `Tested on ${s.days} days, ${longDate(Date.parse(s.from))} to ${longDate(Date.parse(s.to))}, relearning every three months. AUC is how well it tells up days from down days: 0.5 is a coin flip.`),
  );
  return out;
}

function verdict(s) {
  // One-sided 95% test against the better of "always up" and "always down".
  const base = Math.max(s.base_accuracy, 1 - s.base_accuracy);
  const margin = 1.645 * Math.sqrt(base * (1 - base) / s.days);
  return s.accuracy > base + margin
    ? 'More accurate than a constant guess on these days. Check that it holds on newer ones.'
    : 'No clear edge: a constant guess does about as well.';
}

function drawTraining() {
  const box = document.getElementById('train');
  if (!box) return;
  const { stock, model } = target;
  const active = job.status === 'running' || job.status === 'stopping';
  if (active) {
    const done = job.log.length, best = done ? Math.max(...job.log.map((r) => r.score)) : null;
    const fill = el('i');
    if (job.rounds) fill.style.transform = `scaleX(${done / job.rounds})`;
    const m = Math.floor(job.elapsed / 60), clock = `${m ? `${m} min ` : ''}${Math.floor(job.elapsed % 60)} s`;
    box.replaceChildren(
      el('p', { class: 'call' }, job.status === 'stopping' ? `Stopping ${job.symbol} after this round` : `Training ${job.symbol}`),
      el('div', { class: `bar${job.rounds ? '' : ' open'}` }, fill),
      el('p', {}, `${job.rounds ? `${done} of ${job.rounds}` : done} rounds done, ${clock}`),
      el('p', { class: 'quiet' }, best === null ? 'The first score appears when round one ends.' : `Best so far: ${gain(best)} against a constant guess`),
      job.status === 'running' ? el('button', { class: 'secondary', style: 'margin-top:12px', onclick: () => act('training/stop') }, 'Stop and keep the best') : '',
    );
    return;
  }
  const pick = el('select', { 'aria-label': 'How long to search', onchange: (e) => { rounds = e.target.value; } },
    ...[['3', '3 rounds'], ['10', '10 rounds'], ['25', '25 rounds'], ['50', '50 rounds'], ['0', 'Until I stop it']].map(([v, t]) => el('option', { value: v, selected: v === rounds }, t)));
  box.replaceChildren(
    el('div', { class: 'train-row' }, pick, el('button', { class: 'primary', onclick: () => act(`training/${stock.symbol}?rounds=${rounds}`) }, `Train ${stock.symbol}`)),
    ...(model?.exists ? [el('p', { class: 'quiet' }, `Replaces the saved ${stock.symbol} model.`)] : []),
    ...(job.message && job.symbol === stock.symbol ? [el('p', { class: 'down', role: 'alert' }, job.message)] : []),
  );
}
async function act(path) {
  try {
    job = await api(path, 'POST');
    drawTraining();
    clearTimeout(timer);
    timer = setTimeout(poll, 500);
  } catch (error) {
    document.getElementById('train').append(el('p', { class: 'down', role: 'alert' }, error.message));
  }
}

function details(stock, model) {
  const out = [];
  const add = (id, title, ...body) => out.push(el('details', { 'data-id': id }, el('summary', {}, title), ...body));
  const s = model?.score;
  if (s) {
    const [[dd, du], [ud, uu]] = s.matrix;
    const cell = (n, right) => el('td', { class: right ? 'hit' : 'miss' }, String(n));
    add('matrix', 'Right and wrong calls', el('table', { class: 'matrix' },
      el('thead', {}, el('tr', {}, el('th', {}), el('th', { scope: 'col' }, 'Called down'), el('th', { scope: 'col' }, 'Called up'))),
      el('tbody', {},
        el('tr', {}, el('th', { scope: 'row' }, 'Went down'), cell(dd, true), cell(du, false)),
        el('tr', {}, el('th', { scope: 'row' }, 'Went up'), cell(ud, false), cell(uu, true)))));
  }
  const features = model?.prediction?.importances ?? [];
  if (features.length) {
    const top = features[0].share;
    add('features', 'What the model weighs', el('div', { class: 'features' }, ...features.flatMap((f) => [
      el('span', {}, NAMES[f.feature] ?? f.feature), el('i', { style: `width:${f.share / top * 100}%` }), el('span', {}, pct(f.share))])));
  }
  if (model?.log?.length > 1) add('log', 'Search history', searchChart(model.log));
  const about = el('p', { class: 'quiet' }, 'Loading');
  const box = el('details', { 'data-id': 'about' }, el('summary', {}, `About ${stock.name || stock.symbol}`), about);
  box.addEventListener('toggle', async () => {
    if (!box.open || box.dataset.loaded) return;
    box.dataset.loaded = '1';
    try { about.textContent = (await api(`about/${stock.symbol}`)).text; } catch (error) { about.textContent = error.message; delete box.dataset.loaded; }
  });
  out.push(box);
  return out;
}

const NAMES = {
  return_1: '1-day move', return_2: '2-day move', return_5: '5-day move', return_10: '10-day move', return_20: '20-day move', return_60: '60-day move',
  vs_average_20: 'Against 20-day average', vs_average_60: 'Against 60-day average', volatility: 'Volatility', volatility_change: 'Change in volatility',
  band_position: 'Place in Bollinger band', rsi: 'RSI', day_range: "Day's range", gap: 'Opening gap', volume_change: 'Volume against usual',
};

function searchChart(log) {
  const W = 250, H = 110, base = H - 20;
  const scores = log.map((r) => r.score), lo = Math.min(...scores), hi = Math.max(...scores);
  const x = (i) => 46 + (W - 52) * i / (log.length - 1), y = (v) => 8 + (base - 16) * (hi - v) / (hi - lo || 1);
  let best = -Infinity;
  const line = scores.map((v, i) => { best = Math.max(best, v); return `${i ? `H${x(i).toFixed(1)}V` : `M${x(0)} `}${y(best).toFixed(1)}`; }).join('');
  const holder = el('div', { class: 'log' });
  // Numbers only: nothing from a file or the network is placed in this markup.
  holder.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Best search score reached ${gain(hi)} over ${log.length} rounds">
    ${scores.map((v, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="${log.length > 60 ? 1.5 : 3}" fill="${COLOR.steel}" opacity=".55"><title>Round ${i + 1}: ${gain(v)}</title></circle>`).join('')}
    <path d="${line}" fill="none" stroke="${COLOR.rise}" stroke-width="2"/>
    <g font-size="12" fill="${COLOR.ink2}"><text x="0" y="${y(hi) + 4}">${gain(hi)}</text><text x="0" y="${y(lo) + 4}">${gain(lo)}</text><text x="46" y="${H - 2}">Round 1</text><text x="${W}" y="${H - 2}" text-anchor="end">${log.length}</text></g></svg>`;
  holder.append(el('p', { class: 'quiet' }, 'Each dot is one round, scored against one constant guess: above 0% is better than guessing. The line is the best so far.'));
  return holder;
}
