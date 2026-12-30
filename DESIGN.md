# StockModel design

The look is called Forecast Office: the price leads, the model sits beside it, and the model's past calls run under the price on the same dates. It has two themes. **Night** is the default: the office after dark, in the brand's own deep navy, not a black trading terminal. **Day** is the original pale daylight workspace, one click away beside the name. Source of truth: `web/style.css` for the page, `web/chart-kit.js` for the chart canvas.

## Colour

Rules use the tokens, never a colour value. The chart canvas has the same roles in `THEMES`.

| Token | Night | Day | Use |
|---|---|---|---|
| `--ground` | `#0f1b29` | `#fbfcfe` | Page and chart |
| `--wash` | `#132233` | `#eef4fa` | Toolbar, quiet hover |
| `--rail` | `#16273a` | `#dbe7f2` | Stock list |
| `--hover`, `--hover-soft` | `#20364f`, `#21374f` | `#dbe7f2`, `#eef4fa` | Under the pointer: controls, then rows |
| `--chosen` | `#294867` | `#dbe7f2` | The chosen row in a table |
| `--raised` | `#1a2d43` | `#ffffff` | Menus and pop-up bars |
| `--field` | `#0b1520` | `#ffffff` | Anything you type or choose in |
| `--line` | `#294158` | `#cfdcea` | Dividers. Never the only edge of an input: use `--control` there |
| `--heading` | `#c4dcf3` | `#12355b` | Headings |
| `--ink`, `--ink-2` | `#e6eef6`, `#a3b8cd` | `#12263d`, `#48607a` | Text, quiet text |
| `--fill` | `#2d5c8f` | `#12355b` | The current choice, with `--on-fill` text |
| `--action` | `#cfe3f6` | `#12355b` | The one main button, with `--on-action` text |
| `--rise`, `--rise-text` | `#4796d8`, `#7dbdf2` | `#2f7fc1`, `#1c5f97` | Rises and hits; the default drawing colour |
| `--fall`, `--fall-text` | `#dd7a33`, `#f6a368` | `#d9631a`, `#9a3f07` | Falls and misses |
| `--warn-bg`, `--warn` | `#3b2616`, `#ffc99c` | `#fdeee3`, `#7a3406` | Warnings |
| Compared stocks | `#1fa58d`, `#9a7bf0`, `#e0567f` | `#008a75`, `#8a4fd0`, `#c23a78` | In that order, always with the ticker named |

At night, layers get lighter as they come forward and fields sink back. In both themes text is at least 4.5:1 on every surface it sits on, and input edges at least 3:1. The chart colours are checked for colour-blind separation on each ground.

Rise and fall are blue and orange, not green and red, so they stay distinct for colour-blind readers. Every change also carries a sign, and hits and misses sit on separate rows.

## Type

Libre Franklin, served from `web/fonts`. Body 14px, headings 19px bold, price 44px bold. Numbers use tabular figures everywhere except the large price.

## Rules

- Every price and prediction shows its date. The dates in view are named above the chart.
- Every model score sits beside "Always up", with one plain sentence on whether there is an edge.
- Drawings are saved with their daytime colour and shown in the matching night shade.
- The expected range is translucent ink, never blue or orange: it says how far, not which way.
- Compare stocks on one percent scale from the left edge of the view. Never use two price axes.
- Lower panes share at most 55% of the chart height.
- One filled item per control group: the current choice. One main button per screen: Train on Charts, Run scan on Movers.
- Icons are drawn on a 20px grid with one 1.5px stroke, and each has a name and a tooltip.
- Touch targets are 44px on phones. The toolbar and drawing tools scroll sideways there.
- Motion only shows progress or a zoom, and turns off with the reduced-motion setting.
