// The model column: its latest call, its record against "always up", and training.
import { api, el } from './app.js';
import { longDate, signed, COLOR } from './chart-kit.js';

const pct = (n) => `${(n * 100).toFixed(1)}%`;
const gain = (n) => `${signed(n * 100)}%`; // search scores: improvement over one constant guess
let job = { status: 'idle' }, timer = null, target = null, rounds = '10';

export function renderModel(panel, stock, model, actions, range, market, morning) {
  target = { panel, stock, model, actions, range, market, morning };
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
  const { panel, stock, model, range, market, morning } = target;
  if (!stock) return;
  const kept = [...panel.querySelectorAll('details[open]')].map((d) => d.dataset.id);
  panel.replaceChildren(
    el('h2', {}, 'Expected range'), ...rangeSummary(stock, range, market, morning),
    el('h2', {}, 'Direction'), ...summary(stock, model), el('div', { class: 'train', id: 'train' }), ...details(stock, model));
  panel.querySelectorAll('details').forEach((d) => { if (kept.includes(d.dataset.id)) d.open = true; });
  drawTraining();
}

function rangeSummary(stock, r, market, morning) {
  if (!r) return [el('p', { class: 'quiet' }, 'Working out the range')];
  if (!r.exists) return [el('p', { class: 'quiet' }, `${stock.symbol} needs about two years of prices for this.`)];
  const ratio = r.move / r.usual, t = r.test, e = r.earnings;
  const mood = ratio > 1.15 ? `wider than its usual ±${pct(r.usual)}` : ratio < 0.87 ? `narrower than its usual ±${pct(r.usual)}` : 'about usual for it';
  const out = [el('p', { class: 'call' }, `${r.low.toFixed(2)} to ${r.high.toFixed(2)} at the next close after ${longDate(Date.parse(r.after))}`)];
  // The market reading only speaks for ranges made on the same evening.
  const m = market?.date === r.after ? market : null;
  // A scan made after this range, before the close it describes.
  const shock = morning?.date > r.after && morning.market?.warning;
  if (shock) out.push(el('p', { class: 'warn' }, `${morning.market.line} In testing only about 4 in 10 closes held on days like this, so don't count on this range.`));
  if (m?.alarm) {
    // 36 alarm days in testing: 62% inside, against 80%. See market.py.
    out.push(el('p', { class: 'warn' }, `Unusual market: ${pct(m.share)} of closes across ${m.companies} large stocks broke out of their ranges over the last ${m.days} days, when about 20% is normal. On days like this only about 6 in 10 held in testing, so don't count on this range.`));
  }
  if (e.due) {
    // 469 of 615 report days across 50 stocks in testing: see move_size.py.
    out.push(
      el('p', { class: 'warn' }, e.used
        ? 'Earnings are due before this close, so the range is wider and less certain. In testing, ranges like this held 76% of the time.'
        : 'Earnings are due before this close, and there are too few past reports to allow for them. Expect a bigger move than this.'),
      el('p', {}, `That is a move of up to ±${pct(r.move)}, ${mood}.`),
    );
  } else out.push(el('p', {}, `${m?.alarm || shock ? '' : 'An 80% chance of landing inside. '}That is a move of up to ±${pct(r.move)}, ${mood}.`));
  out.push(
    el('p', {}, `${pct(t.inside)} of closes landed inside over ${t.days} test days. ${t.gain > 0.005
      ? `The error was ${pct(t.gain)} lower than going by the last 20 days.` : 'Going by the last 20 days does about as well.'}`),
    e.next && el('p', {}, `Next earnings: ${longDate(Date.parse(e.next))}, ${e.when}. This is Yahoo's date and can change.`),
    m && !m.alarm && el('p', { class: 'quiet' }, `Market check: ${pct(m.share)} of closes across ${m.companies} large stocks broke their ranges over the last ${m.days} days. About 20% is normal, and 40% sets off a warning. It can't see a sudden shock coming.`),
    market && !market.date && el('p', { class: 'quiet' }, 'The market could not be checked for unusual days.'),
    el('p', { class: 'quiet' }, e.used ? 'Other news can still break the range.' : `It has no earnings history for ${stock.symbol}, so a report or other news can break it.`),
  );
  return out.filter(Boolean);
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
