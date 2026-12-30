// The model column: its latest call, its record against "always up", and training.
import { api, el } from './app.js';
import { longDate, COLOR } from './chart-kit.js';

const pct = (n) => `${(n * 100).toFixed(1)}%`;
let job = { status: 'idle' }, timer = null, target = null, rounds = '10';

export function renderModel(panel, stock, model, actions) {
  target = { panel, stock, model, actions };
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
  const { panel, stock, model } = target;
  if (!stock) return;
  const kept = [...panel.querySelectorAll('details[open]')].map((d) => d.dataset.id);
  panel.replaceChildren(el('h2', {}, 'Model'), ...summary(stock, model), el('div', { class: 'train', id: 'train' }), ...details(stock, model));
  panel.querySelectorAll('details').forEach((d) => { if (kept.includes(d.dataset.id)) d.open = true; });
  drawTraining();
}

function summary(stock, model) {
  if (!model) return [el('p', { class: 'quiet' }, 'Loading the model')];
  if (!model.exists) return [el('p', { class: 'call' }, `No model for ${stock.symbol} yet`), el('p', { class: 'quiet' }, 'Train one to predict whether the next close is higher, and test it on days it has not seen.')];
  const out = [];
  if (model.error) out.push(el('p', { class: 'call' }, model.error));
  if (model.prediction) {
    const after = Date.parse(model.prediction.after);
    out.push(el('p', { class: 'call' }, `${model.prediction.up ? 'Up' : 'Down'} for the next trading day after ${longDate(after)}`));
    if (Date.now() - after > 5 * 864e5) out.push(el('p', { class: 'quiet' }, 'That day has already passed. The prices on file stop there.'));
  }
  const s = model.score;
  if (!s) return [...out, el('p', { class: 'quiet' }, 'This model has no saved test record. Train it again to see how it does.')];
  const row = (label, a, b) => el('tr', {}, el('th', { scope: 'row' }, label), el('td', {}, a), el('td', {}, b));
  out.push(
    el('table', {},
      el('thead', {}, el('tr', {}, el('th', {}, el('span', { class: 'sr' }, 'Score')), el('th', { scope: 'col' }, 'Model'), el('th', { scope: 'col' }, 'Always up'))),
      el('tbody', {}, row('Accuracy', pct(s.accuracy), pct(s.base_accuracy)), row('F1', s.f1.toFixed(3), s.base_f1.toFixed(3)), row('Days called up', pct(s.called_up), '100%'))),
    el('p', {}, verdict(s)),
    el('p', { class: 'quiet' }, `Tested on ${s.days} days, ${longDate(Date.parse(s.from))} to ${longDate(Date.parse(s.to))}.`),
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
      el('p', { class: 'quiet' }, best === null ? 'The first score appears when round one ends.' : `Best search F1 so far: ${best.toFixed(3)}`),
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
  ma_20: '20-day average', ma_50: '60-day average', rsi_14: 'RSI', bollinger_upper: 'Upper band', bollinger_lower: 'Lower band',
  lag_1: 'Close 1 day ago', lag_5: 'Close 5 days ago', lag_10: 'Close 10 days ago', lag_15: 'Close 15 days ago',
};

function searchChart(log) {
  const W = 250, H = 110, base = H - 20;
  const scores = log.map((r) => r.score), lo = Math.min(...scores), hi = Math.max(...scores);
  const x = (i) => 34 + (W - 40) * i / (log.length - 1), y = (v) => 8 + (base - 16) * (hi - v) / (hi - lo || 1);
  let best = -Infinity;
  const line = scores.map((v, i) => { best = Math.max(best, v); return `${i ? `H${x(i).toFixed(1)}V` : `M${x(0)} `}${y(best).toFixed(1)}`; }).join('');
  const holder = el('div', { class: 'log' });
  // Numbers only: nothing from a file or the network is placed in this markup.
  holder.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Best search F1 rose to ${hi.toFixed(3)} over ${log.length} rounds">
    ${scores.map((v, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="${log.length > 60 ? 1.5 : 3}" fill="${COLOR.steel}" opacity=".55"><title>Round ${i + 1}: ${v.toFixed(3)}</title></circle>`).join('')}
    <path d="${line}" fill="none" stroke="${COLOR.rise}" stroke-width="2"/>
    <g font-size="12" fill="${COLOR.ink2}"><text x="0" y="${y(hi) + 4}">${hi.toFixed(2)}</text><text x="0" y="${y(lo) + 4}">${lo.toFixed(2)}</text><text x="34" y="${H - 2}">Round 1</text><text x="${W}" y="${H - 2}" text-anchor="end">${log.length}</text></g></svg>`;
  holder.append(el('p', { class: 'quiet' }, 'Each dot is one round. The line is the best F1 so far, measured during the search.'));
  return holder;
}
