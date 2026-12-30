# StockModel design

The look is called Forecast Office: a pale daylight workspace where the price leads, the model sits beside it, and the model's past calls run under the price on the same dates. Source of truth: `web/style.css` for the page, `web/chart-kit.js` for the chart canvas.

## Colour

| Role | Value | Use |
|---|---|---|
| Ground | `#fbfcfe` | Page and chart |
| Rail | `#dbe7f2` | Stock list; hover on light controls |
| Wash | `#eef4fa` | Toolbar, quiet hover |
| Line | `#cfdcea` | Dividers. Never the only edge of an input; use `#7f96ae` there |
| Navy | `#12355b` | Selection, main button, headings, 20-bar average |
| Ink / quiet ink | `#12263d` / `#48607a` | Text |
| Rise or hit | `#2f7fc1`, text `#1c5f97` | Also the default drawing colour |
| Fall or miss | `#d9631a`, text `#a5460a` | |
| Compared stocks | `#008a75`, `#8a4fd0`, `#c23a78` | In that order, always with the ticker named |

Rise and fall are blue and orange, not green and red, so they stay distinct for colour-blind readers. Every change also carries a sign, and hits and misses sit on separate rows.

## Type

Libre Franklin, served from `web/fonts`. Body 14px, headings 19px bold, price 44px bold. Numbers use tabular figures everywhere except the large price.

## Rules

- Every price and prediction shows its date. The dates in view are named above the chart.
- Every model score sits beside "Always up", with one plain sentence on whether there is an edge.
- The expected range is translucent navy, never blue or orange: it says how far, not which way.
- Compare stocks on one percent scale from the left edge of the view. Never use two price axes.
- Lower panes share at most 55% of the chart height.
- One filled navy item per control group: the current choice. One main button per screen: Train.
- Icons are drawn on a 20px grid with one 1.5px stroke, and each has a name and a tooltip.
- Touch targets are 44px on phones. The toolbar and drawing tools scroll sideways there.
- Motion only shows progress or a zoom, and turns off with the reduced-motion setting.
