"""Self-contained HTML report: frosted-glass panels over a painted warm stockroom, inline
SVG charts, no external scripts. The only external request is the Google Fonts stylesheet;
system fonts take over when offline."""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from .pipeline import Config, SimSummary, SkuResult

MAX_CHARTS = 36


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def svg_chart(hist, fc, lo, hi, w: int = 400, h: int = 150, keep: int = 52) -> str:
    """History line, forecast line and a shaded 90% interval band, as inline SVG."""
    hist = np.asarray(hist, float)[-keep:]
    fc, lo, hi = (np.asarray(a, float) for a in (fc, lo, hi))
    nh, nf = len(hist), len(fc)
    total = nh + nf
    pl, pr, pt, pb = 36, 6, 10, 20
    ymax = max(float(np.nanmax(hist)) if nh else 0, float(np.nanmax(hi)) if nf else 0, 1.0) * 1.08

    def x(i):
        return pl + i * (w - pl - pr) / max(total - 1, 1)

    def y(v):
        return pt + (1 - v / ymax) * (h - pt - pb)

    def pts(idx, vals):
        return " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in zip(idx, vals, strict=False))

    fi = list(range(nh, total))
    anchor_i, anchor_v = nh - 1, hist[-1] if nh else 0.0
    band = pts([anchor_i] + fi, [anchor_v, *hi]) + " " + pts(fi[::-1] + [anchor_i], [*lo[::-1], anchor_v])
    grid = "".join(
        f'<line x1="{pl}" x2="{w - pr}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="var(--ink-3)" stroke-opacity=".35" stroke-width="1"/>'
        f'<text x="{pl - 6}" y="{y(t) + 4:.1f}" text-anchor="end" font-size="11" fill="var(--ink-2)">{_fmt(t)}</text>'
        for t in (0, ymax / 2, ymax / 1.08)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="history and forecast" '
        f'style="font-family:var(--f-num)">{grid}'
        f'<polygon points="{band}" fill="var(--me)" fill-opacity=".18"/>'
        f'<line x1="{x(anchor_i):.1f}" x2="{x(anchor_i):.1f}" y1="{pt}" y2="{h - pb}" stroke="var(--ink-3)" stroke-dasharray="3 3"/>'
        f'<polyline points="{pts(range(nh), hist)}" fill="none" stroke="var(--ink-2)" stroke-width="1.6"/>'
        f'<polyline points="{pts([anchor_i] + fi, [anchor_v, *fc])}" fill="none" stroke="var(--me)" stroke-width="2.2"/>'
        f'<text x="{pl}" y="{h - 4}" font-size="11" fill="var(--ink-2)">last {nh} periods</text>'
        f'<text x="{w - pr}" y="{h - 4}" font-size="11" text-anchor="end" fill="var(--me)">next {nf}</text></svg>'
    )


def _abc_xyz(results: list[SkuResult]) -> dict:
    total = sum(r.annual_value for r in results) or 1.0
    cells = {}
    for a in "ABC":
        for x in "XYZ":
            grp = [r for r in results if r.abc == a and r.xyz == x]
            cells[a + x] = {"n": len(grp), "share": sum(r.annual_value for r in grp) / total}
    return cells


def build_data(results: list[SkuResult], rows: list[dict], sims: list[SimSummary] | None,
               sim_summary: dict | None, bt_table: dict, cfg: Config, meta: dict) -> dict:
    ranked = sorted(results, key=lambda r: -r.annual_value)
    charts = []
    for r in ranked[:MAX_CHARTS]:
        lo, hi = r.quantiles[0.05], r.quantiles[0.95]
        charts.append({
            "sku": r.sku, "name": r.name, "cls": r.sbc, "abcxyz": r.abc + r.xyz, "method": r.method,
            "seasonal": r.seasonal, "short": r.short_history, "censored": r.censored,
            "mase": None if r.backtest is None else round(r.backtest.scores[r.method].mase, 3),
            "svg": svg_chart(r.history, r.forecast, lo, hi),
        })
    counts = {}
    for r in results:
        counts[r.sbc] = counts.get(r.sbc, 0) + 1
    sim_rows = []
    for s in sims or []:
        sim_rows.append({"sku": s.sku, "cls": s.sbc, "abc": s.abc, "fill": round(s.result.fill_rate, 4),
                         "demand": s.result.demand, "lost": s.result.lost, "so_days": s.result.stockout_days,
                         "avg_inv": round(s.result.avg_on_hand, 1), "orders": s.result.orders})
    return {
        "meta": meta, "cfg": {k: v for k, v in cfg.__dict__.items()}, "counts": counts,
        "charts": charts, "matrix": _abc_xyz(results), "rows": rows,
        "sims": sim_rows, "sim": sim_summary, "bt": bt_table,
    }


def render(data: dict) -> str:
    payload = json.dumps(data, default=float).replace("</", "<\\/")
    return TEMPLATE.replace("__TITLE__", html.escape(data["meta"].get("title", "Reorder Plan"))) \
        .replace("__DATA__", payload)


def write_report(path: str | Path, data: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(data), encoding="utf-8")
    return p


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700&family=Geist+Mono:wght@400;500&display=swap">
<style>
:root {
  --wall: #cdb9a3; --wall-2: #e9ddcf; --wood: #6b4a33; --wood-2: #8a6447; --floor: #b89a80; --glow: #fff6e6; --leaf: #6f7f52; --box: #c49a6c; --box-2: #a87d52;
  --ink: #2a2019; --ink-2: rgba(42, 32, 25, .62); --ink-3: rgba(42, 32, 25, .38);
  --glass: rgba(255, 250, 244, .20); --glass-edge: rgba(255, 255, 255, .55); --card: rgba(255, 252, 248, .52); --card-hi: rgba(255, 255, 255, .78); --solidcard: rgba(255, 252, 248, .84);
  --shadow: rgba(70, 40, 20, .22);
  --me: #e2583a; --good: #1f9a72; --good-bg: rgba(31, 154, 114, .14); --bad: #c8452c; --bad-bg: rgba(226, 88, 58, .14); --warn: #a8670f; --warn-bg: rgba(200, 130, 20, .15);
  --solid: #2a2019; --solid-fg: #fbf5ee; --orb-hi: #fff; --orb-lo: #3f6532;
  --f-ui: "Onest", "Segoe UI", system-ui, sans-serif; --f-num: "Geist Mono", ui-monospace, "Cascadia Mono", monospace;
  --r-lg: 28px; --r-md: 18px; --r-pill: 999px;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --wall: #2a1f19; --wall-2: #3b2c22; --wood: #1d140e; --wood-2: #33241a; --floor: #241a14; --glow: #ffb867; --leaf: #2f3a24; --box: #5a4330; --box-2: #45321f;
  --ink: #f6ece2; --ink-2: rgba(246, 236, 226, .66); --ink-3: rgba(246, 236, 226, .38);
  --glass: rgba(34, 24, 18, .32); --glass-edge: rgba(255, 255, 255, .14); --card: rgba(48, 36, 28, .55); --card-hi: rgba(70, 54, 42, .75); --solidcard: rgba(40, 30, 23, .9);
  --shadow: rgba(0, 0, 0, .45); --me: #ff7a55; --good: #4fd1a1; --good-bg: rgba(79, 209, 161, .14); --bad: #ff8a6a; --bad-bg: rgba(255, 122, 85, .16); --warn: #f0b45a; --warn-bg: rgba(240, 180, 90, .15);
  --solid: #f6ece2; --solid-fg: #2a2019; color-scheme: dark } }
:root[data-theme="dark"] {
  --wall: #2a1f19; --wall-2: #3b2c22; --wood: #1d140e; --wood-2: #33241a; --floor: #241a14; --glow: #ffb867; --leaf: #2f3a24; --box: #5a4330; --box-2: #45321f;
  --ink: #f6ece2; --ink-2: rgba(246, 236, 226, .66); --ink-3: rgba(246, 236, 226, .38);
  --glass: rgba(34, 24, 18, .32); --glass-edge: rgba(255, 255, 255, .14); --card: rgba(48, 36, 28, .55); --card-hi: rgba(70, 54, 42, .75); --solidcard: rgba(40, 30, 23, .9);
  --shadow: rgba(0, 0, 0, .45); --me: #ff7a55; --good: #4fd1a1; --good-bg: rgba(79, 209, 161, .14); --bad: #ff8a6a; --bad-bg: rgba(255, 122, 85, .16); --warn: #f0b45a; --warn-bg: rgba(240, 180, 90, .15);
  --solid: #f6ece2; --solid-fg: #2a2019; color-scheme: dark }
* { box-sizing: border-box }
html, body { min-height: 100%; margin: 0 }
body { background: var(--wall); color: var(--ink); font-family: var(--f-ui); font-size: 14px; line-height: 1.5; -webkit-font-smoothing: antialiased }
.num { font-family: var(--f-num); font-variant-numeric: tabular-nums; letter-spacing: -.02em }
.room { position: fixed; inset: 0; z-index: 0; overflow: hidden;
  background: radial-gradient(60% 50% at 78% 18%, var(--glow), transparent 70%), linear-gradient(180deg, var(--wall-2) 0%, var(--wall) 62%, var(--floor) 62.2%, var(--floor) 100%) }
.room i { position: absolute; display: block }
.room .panel { left: 0; top: 0; width: 13%; height: 70%; background: repeating-linear-gradient(90deg, var(--wood) 0 18px, var(--wood-2) 18px 22px) }
.room .rack { right: 5%; top: 10%; width: 34%; height: 52%; border-radius: 6px;
  background: repeating-linear-gradient(180deg, transparent 0 calc(33.3% - 10px), var(--wood) calc(33.3% - 10px) 33.3%), linear-gradient(90deg, var(--wood) 0 10px, transparent 10px calc(100% - 10px), var(--wood) calc(100% - 10px)) }
.room .crate { width: 7%; height: 12%; border-radius: 3px; background: linear-gradient(180deg, var(--box), var(--box-2)); box-shadow: inset 0 -6px 0 rgba(0,0,0,.12), inset 0 2px 0 rgba(255,255,255,.18) }
.room .c1 { right: 30%; top: 15% } .room .c2 { right: 22%; top: 15%; height: 9%; top: 18% } .room .c3 { right: 9%; top: 32% }
.room .c4 { right: 17%; top: 32% } .room .c5 { right: 27%; top: 49%; width: 9% } .room .c6 { right: 8%; top: 47%; height: 9%; top: 50% }
.room .lamp { left: 26%; top: 18%; width: 160px; height: 160px; border-radius: 50%; background: radial-gradient(circle, var(--glow) 0%, transparent 65%) }
.room .plant { left: 2%; bottom: 14%; width: 120px; height: 240px; border-radius: 60px 60px 20px 20px; background: radial-gradient(ellipse at 50% 30%, var(--leaf), transparent 70%) }
.room .counter { left: 18%; bottom: 6%; width: 44%; height: 16%; border-radius: 14px 14px 4px 4px; background: linear-gradient(180deg, var(--wood-2), var(--wood)) }
.glass { background: var(--glass); -webkit-backdrop-filter: blur(26px) saturate(150%); backdrop-filter: blur(26px) saturate(150%);
  border: 1px solid var(--glass-edge); box-shadow: inset 0 1px 0 var(--glass-edge), 0 24px 60px -20px var(--shadow) }
.card { background: var(--card); border: 1px solid var(--glass-edge); border-radius: var(--r-md); box-shadow: inset 0 1px 0 var(--glass-edge); transition: transform .25s cubic-bezier(.2,.8,.2,1), background .25s }
.card.lift:hover { transform: translateY(-4px); background: var(--card-hi) }
.card.solid-read { background: var(--solidcard) }
.app { position: relative; z-index: 1; max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; padding: 18px 16px 110px }
.bar { display: flex; align-items: center; gap: 12px; padding: 7px 8px; border-radius: var(--r-pill) }
.who { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 13px; white-space: nowrap }
.who b { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; background: var(--solid); color: var(--solid-fg); font-size: 11px; letter-spacing: .04em }
.mid { flex: 1; min-width: 0; display: flex; align-items: center; gap: 8px; max-width: 460px; margin: 0 auto; padding: 7px 14px; border-radius: var(--r-pill); background: var(--card); font-size: 13px; color: var(--ink-2); overflow: hidden; white-space: nowrap; text-overflow: ellipsis }
.mid .orb { flex: none; width: 14px; height: 14px; border-radius: 50%; background: radial-gradient(circle at 35% 35%, var(--orb-hi), var(--me) 55%, var(--orb-lo)) }
.chip { font-size: 12px; padding: 6px 12px; border-radius: var(--r-pill); background: var(--card); white-space: nowrap; color: var(--ink-2); border: 0; font-family: inherit; cursor: pointer }
.chip[aria-pressed="true"] { background: var(--solid); color: var(--solid-fg) }
.stage { border-radius: var(--r-lg); padding: clamp(18px, 3vw, 30px); min-height: 60vh }
.head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 12px; margin-bottom: 20px }
h1 { margin: 0; font-size: clamp(24px, 3.4vw, 32px); font-weight: 600; letter-spacing: -.025em; text-wrap: balance }
.sub { margin: 4px 0 0; color: var(--ink-2); max-width: 70ch }
.tag { font-family: var(--f-num); font-size: 11px; padding: 7px 12px; border-radius: var(--r-pill); background: var(--solid); color: var(--solid-fg); white-space: nowrap }
.view { animation: unfrost .45s cubic-bezier(.2,.8,.2,1) both; display: flex; flex-direction: column; gap: 14px }
@keyframes unfrost { from { filter: blur(14px); opacity: .25; transform: scale(.985) } to { filter: none; opacity: 1; transform: none } }
.tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px }
.tile { padding: 16px 18px; display: flex; flex-direction: column; gap: 6px; min-width: 0 }
.tile .lbl { font-size: 12px; color: var(--ink-2); display: flex; align-items: center; gap: 6px }
.tile .big { font-size: 30px; font-weight: 500 }
.tile .big small { font-size: 16px; opacity: .5 }
.tile.solid { background: var(--solid); color: var(--solid-fg); border-color: transparent }
.tile.solid .lbl, .tile.solid .note { color: inherit; opacity: .75 }
.note { font-size: 12px; color: var(--ink-2) }
.pill { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: var(--r-pill); width: fit-content; white-space: nowrap }
.pill.good { background: var(--good-bg); color: var(--good) } .pill.bad { background: var(--bad-bg); color: var(--bad) }
.pill.warn { background: var(--warn-bg); color: var(--warn) } .pill.flat { background: var(--card); color: var(--ink-2) }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: 14px }
.panel-card { padding: 18px 20px; min-width: 0 }
.panel-card h2 { margin: 0 0 8px; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 6px; flex-wrap: wrap }
.panel-card h2 small { font-weight: 400; color: var(--ink-2) }
.panel-card p { margin: 0 0 10px; max-width: 72ch }
.row-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 14px }
.row-head h2 { margin: 0 }
.filters { display: flex; flex-wrap: wrap; gap: 6px }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--ink-2); flex-wrap: wrap }
.legend span { display: inline-flex; align-items: center; gap: 6px }
.legend .sw { width: 14px; height: 8px; border-radius: 3px; background: var(--c) }
.legend .tk { width: 2px; height: 12px; border-radius: 1px; background: var(--ink) }
.fc { display: grid; grid-template-columns: minmax(120px, 200px) minmax(0, 1fr) auto; column-gap: 14px; row-gap: 4px; align-items: center }
.fc .row { display: contents }
.fc .name { font-size: 13px; padding: 4px 0; min-width: 0 }
.fc .name small { display: block; font-size: 11px; color: var(--ink-3) }
.fc .row:hover .name { color: var(--me) }
.ftrack { position: relative; height: 22px; border-radius: 6px }
.ftrack::before { content: ""; position: absolute; inset: 9px 0 auto; height: 4px; background: var(--ink-3); opacity: .25; border-radius: 4px }
.ftrack .fill { position: absolute; left: 0; top: 5px; height: 12px; border-radius: 0 4px 4px 0; background: var(--c) }
.ftrack .base { position: absolute; top: 0; width: 3px; height: 22px; margin-left: -1.5px; border-radius: 2px; background: var(--ink); box-shadow: 0 0 0 2px var(--card-hi) }
.fc .val { font-size: 12px; white-space: nowrap; text-align: right }
.axis { position: relative; height: 16px; font-size: 10.5px; color: var(--ink-3); margin-top: 4px }
.axis span { position: absolute; transform: translateX(-50%) }
table { width: 100%; border-collapse: collapse; font-size: 13px }
th { text-align: left; font-weight: 500; color: var(--ink-2); font-size: 12px; padding: 0 10px 10px; white-space: nowrap }
td { padding: 9px 10px; border-top: 1px solid var(--glass-edge); vertical-align: top }
tbody tr:hover td { background: var(--card) }
td.n, th.n { text-align: right; white-space: nowrap }
td.best { color: var(--good); font-weight: 600 }
.scroll { overflow-x: auto }
.scroll table { min-width: 560px }
.charts { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr)); gap: 12px }
.chart { padding: 14px 16px }
.chart h3 { margin: 0; font-size: 13.5px; font-weight: 600 }
.chart .meta { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 8px }
.matrix { display: grid; grid-template-columns: 40px repeat(3, minmax(0, 1fr)); gap: 8px; max-width: 620px }
.matrix .ax { display: grid; place-items: center; font-family: var(--f-num); font-size: 12px; color: var(--ink-2) }
.matrix .cell { padding: 14px; border-radius: 14px; border: 1px solid var(--glass-edge); background: color-mix(in srgb, var(--me) calc(var(--a) * 100%), var(--card)); min-height: 86px }
.matrix .cell b { font-family: var(--f-num); font-size: 22px; font-weight: 500; display: block }
.matrix .cell span { font-size: 12px; color: var(--ink-2) }
.formula { font-family: var(--f-num); font-size: 12.5px; background: var(--card); padding: 10px 12px; border-radius: 12px; overflow-x: auto; white-space: pre; margin: 6px 0 12px }
.steps { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 6px; max-width: 74ch }
.hint { font-size: 11.5px; color: var(--ink-3); margin-top: 10px }
[data-tip] { cursor: help }
.i { flex: none; display: inline-grid; place-items: center; width: 15px; height: 15px; border-radius: 50%; font-size: 10px; font-weight: 700; line-height: 1; border: 1px solid currentColor; opacity: .7 }
.tip { position: fixed; z-index: 30; left: 0; top: 0; max-width: min(300px, calc(100vw - 24px)); padding: 11px 13px; border-radius: 14px; background: var(--solid); color: var(--solid-fg);
  font-size: 12.5px; line-height: 1.5; box-shadow: 0 14px 34px -10px var(--shadow); pointer-events: none; opacity: 0; transform: translateY(4px); transition: opacity .15s, transform .15s }
.tip.on { opacity: 1; transform: none }
.tip .t { display: block; font-weight: 600; margin-bottom: 3px }
.dock { position: fixed; z-index: 5; left: 50%; transform: translateX(-50%); bottom: 16px; display: flex; gap: 4px; padding: 6px; border-radius: var(--r-pill); max-width: calc(100vw - 24px); overflow-x: auto }
.dock button { font: inherit; font-size: 13px; font-weight: 500; color: var(--ink-2); background: transparent; border: 0; padding: 9px 15px; border-radius: var(--r-pill); cursor: pointer; transition: background .2s, color .2s; white-space: nowrap }
.dock button:hover { color: var(--ink) }
.dock button[aria-current="page"] { background: var(--card-hi); color: var(--ink); box-shadow: 0 4px 14px -6px var(--shadow) }
button:focus-visible, [tabindex]:focus-visible { outline: 2px solid var(--me); outline-offset: 2px }
@media (prefers-reduced-motion: reduce) { .view { animation: none } .card, .tip { transition: none } }
@media (max-width: 860px) { .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)) } .bar .chip { display: none } }
@media (max-width: 520px) { .who span { display: none } .fc { grid-template-columns: minmax(0, 1fr) auto } .fc .name { grid-column: 1 / -1 } .tile .big { font-size: 24px } .dock button { padding: 9px 11px; font-size: 12.5px } }
</style></head><body>
<div class="room" aria-hidden="true"><i class="panel"></i><i class="rack"></i><i class="crate c1"></i><i class="crate c2"></i><i class="crate c3"></i><i class="crate c4"></i><i class="crate c5"></i><i class="crate c6"></i><i class="lamp"></i><i class="counter"></i><i class="plant"></i></div>
<div class="app">
  <header class="bar glass">
    <div class="who" data-tip="who" tabindex="0"><b>SF</b><span>stock-forecast</span></div>
    <div class="mid"><span class="orb" aria-hidden="true"></span><span id="mid"></span></div>
    <span class="chip" data-tip="data" tabindex="0" id="chip"></span>
  </header>
  <main class="stage glass" id="stage"></main>
</div>
<nav class="dock glass" aria-label="Views">
  <button type="button" data-view="overview">Overview</button>
  <button type="button" data-view="forecasts">Forecasts</button>
  <button type="button" data-view="matrix">ABC-XYZ</button>
  <button type="button" data-view="reorder">Reorder</button>
  <button type="button" data-view="sim">Simulation</button>
  <button type="button" data-view="accuracy">Accuracy</button>
  <button type="button" data-view="method">Method</button>
</nav>
<div class="tip" id="tip" role="tooltip"></div>
<script>
const D = __DATA__;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const pct = v => v == null ? "n/a" : (100 * v).toFixed(1) + "%";
const f2 = v => v == null || !isFinite(v) ? "n/a" : (+v).toFixed(2);
const money = v => "$" + Math.round(v).toLocaleString("en-US");
const info = key => `<span class="i" data-tip="${key}" tabindex="0" aria-label="What does this mean?">?</span>`;
const svc = D.cfg.service_type === "csl" ? "cycle service level" : "fill rate";
const TIPS = {
  who: `<span class="t">stock-forecast</span>Demand forecasting and reorder planning for a small shop's inventory. Not equities.`,
  data: `<span class="t">Data</span>${esc(D.meta.source || "")}`,
  mase: `<span class="t">MASE</span>Mean absolute error divided by the in-sample error of a naive "same as last period" forecast. Below 1 beats naive.`,
  sbc: `<span class="t">Demand class</span>Syntetos-Boylan: ADI (periods per demand) and CV&sup2; of demand sizes, cutoffs 1.32 and 0.49.`,
  abc: `<span class="t">ABC-XYZ</span>ABC: share of annual cost value (A first 80%, B next 15%, C rest). XYZ: variability of period demand (CV up to 0.5, up to 1.0, above).`,
  fill: `<span class="t">Fill rate</span>Share of demand served from stock in the daily simulation. The tick marks the target.`,
  band: `<span class="t">Interval</span>Shaded band is the 5% to 95% range: from backtest errors, or a bootstrap for intermittent items.`,
};
const stage = document.getElementById("stage"), tip = document.getElementById("tip");
document.getElementById("mid").textContent = D.meta.title || "Reorder plan";
document.getElementById("chip").textContent = D.meta.chip || "";
const CLS = ["smooth", "erratic", "intermittent", "lumpy"];
let clsFilter = "all";

function overview() {
  const n = D.rows.length, toOrder = D.rows.filter(r => r.order_qty > 0);
  const value = toOrder.reduce((a, r) => a + r.order_value, 0);
  const s = D.sim && D.sim.overall;
  const sel = Object.values(D.bt).flatMap(c => c.selected ? [c.selected] : []);
  const selN = sel.reduce((a, c) => a + c.n, 0), selM = selN ? sel.reduce((a, c) => a + c.mase * c.n, 0) / selN : null;
  const counts = CLS.map(c => `<span class="pill flat">${c} ${D.counts[c] || 0}</span>`).join(" ");
  return `<div class="head"><div><h1>${esc(D.meta.title || "Reorder plan")}</h1>
    <p class="sub">${esc(D.meta.subtitle || "")}</p></div><span class="tag">${esc(D.meta.date || "")}</span></div>
  <div class="tiles">
    <div class="card lift tile solid"><span class="lbl">Order this week</span><span class="big num">${toOrder.length}<small>/${n}</small></span><span class="note">${money(value)} at cost</span></div>
    <div class="card lift tile"><span class="lbl">Backtest MASE, selected ${info("mase")}</span><span class="big num">${f2(selM)}</span><span class="pill ${selM < 1 ? "good" : "warn"}">${selM < 1 ? "beats naive" : "near naive"}</span></div>
    <div class="card lift tile"><span class="lbl">Sim ${svc} ${info("fill")}</span><span class="big num">${s ? pct(s.fill_volume) : "n/a"}</span><span class="pill ${s && s.fill_volume >= D.sim.target - 0.005 ? "good" : "warn"}">target ${D.sim ? pct(D.sim.target) : "n/a"}</span></div>
    <div class="card lift tile"><span class="lbl">SKUs</span><span class="big num">${n}</span><span class="note">${counts}</span></div>
  </div>
  <section class="card panel-card solid-read"><h2>Top orders</h2><div class="scroll">${reorderTable(toOrder.slice(0, 8))}</div>
  <p class="hint">Full table under Reorder. Order value is quantity times unit cost.</p></section>`;
}

function chips() {
  return `<div class="filters">${["all", ...CLS].map(c => `<button type="button" class="chip" data-cls="${c}" aria-pressed="${c === clsFilter}">${c}</button>`).join("")}</div>`;
}
function forecasts() {
  const list = D.charts.filter(c => clsFilter === "all" || c.cls === clsFilter);
  return `<div class="head"><div><h1>Forecasts</h1><p class="sub">History (grey), the selected method's forecast (coral) and a 90% interval ${info("band")}. The ${D.charts.length} highest-value SKUs are shown.</p></div>${chips()}</div>
  <div class="charts">${list.map(c => `<article class="card chart"><h3>${esc(c.sku)} <span class="note">${esc(c.name)}</span></h3>
    <div class="meta"><span class="pill flat">${c.cls}</span><span class="pill flat">${c.abcxyz}</span><span class="pill good">${c.method}</span>
    ${c.mase != null ? `<span class="pill ${c.mase < 1 ? "good" : "warn"}">MASE ${f2(c.mase)}</span>` : `<span class="pill warn">short history</span>`}
    ${c.seasonal ? `<span class="pill flat">seasonal</span>` : ""}${c.censored ? `<span class="pill bad">${c.censored} stockout periods</span>` : ""}</div>${c.svg}</article>`).join("") || `<p>No SKUs in this class.</p>`}</div>`;
}
function matrix() {
  const cell = k => { const c = D.matrix[k]; return `<div class="cell" style="--a:${Math.min(0.55, c.share * 1.2).toFixed(3)}"><b>${c.n}</b><span>${pct(c.share)} of value</span></div>` };
  return `<div class="head"><div><h1>ABC-XYZ matrix ${info("abc")}</h1><p class="sub">Rows rank items by annual cost value, columns by how steady demand is. AX items deserve the tightest forecasts; CZ items are candidates for make-to-order or a simple min/max.</p></div></div>
  <section class="card panel-card"><div class="matrix"><div></div><div class="ax">X steady</div><div class="ax">Y variable</div><div class="ax">Z erratic</div>
    ${["A", "B", "C"].map(a => `<div class="ax">${a}</div>${["X", "Y", "Z"].map(x => cell(a + x)).join("")}`).join("")}</div></section>`;
}
function reorderTable(rows) {
  const lvl = D.cfg.policy === "sQ" ? "reorder_point" : "order_up_to";
  return `<table><thead><tr><th>SKU</th><th>Item</th><th>Class</th><th>Method</th><th class="n">Fcst/period</th><th class="n">Safety</th><th class="n">${D.cfg.policy === "sQ" ? "Reorder pt" : "Order-up-to"}</th><th class="n">Lot</th><th class="n">On hand</th><th class="n">Order</th><th class="n">Value</th></tr></thead>
  <tbody>${rows.map(r => `<tr><td class="num">${esc(r.sku)}</td><td>${esc(r.name)}</td><td>${r.class} <span class="note">${r.abc_xyz}</span></td><td>${r.method}</td>
  <td class="n num">${f2(r.forecast_next)}</td><td class="n num">${(+r.safety_stock).toFixed(0)}</td><td class="n num">${r[lvl]}</td><td class="n num">${r.lot_size}</td>
  <td class="n num">${r.on_hand ?? "n/a"}</td><td class="n num ${r.order_qty ? "best" : ""}">${r.order_qty}</td><td class="n num">${money(r.order_value)}</td></tr>`).join("")}</tbody></table>`;
}
function reorder() {
  return `<div class="head"><div><h1>What to order this week</h1><p class="sub">Policy ${D.cfg.policy === "sQ" ? "(s, Q): order a lot when the position drops to the reorder point" : "(R, S): every review, order up to S"}. Target ${svc} ${pct(D.cfg.service)}. Lots are EOQ rounded up to MOQ and case pack.</p></div></div>
  <section class="card panel-card solid-read"><div class="scroll">${reorderTable(D.rows)}</div></section>`;
}
function sim() {
  if (!D.sim) return `<div class="head"><h1>Simulation</h1></div><p>Run the report with a holdout to include the simulation.</p>`;
  const t = D.sim.target, rows = [...D.sims].sort((a, b) => a.fill - b.fill).slice(0, 25);
  const bar = r => `<div class="row"><div class="name">${esc(r.sku)}<small>${r.cls}, ${r.abc}, lost ${r.lost} of ${r.demand}</small></div>
    <div class="ftrack"><i class="fill" style="width:${(100 * r.fill).toFixed(1)}%;--c:${r.fill >= t ? "var(--good)" : r.fill >= t - 0.05 ? "var(--warn)" : "var(--me)"}"></i><i class="base" style="left:${100 * t}%"></i></div>
    <div class="val num">${pct(r.fill)}</div></div>`;
  const cls = Object.entries(D.sim.by_class).map(([k, v]) => `<tr><td>${k}</td><td class="n num">${v.skus}</td><td class="n num">${pct(v.fill_volume)}</td><td class="n num">${pct(v.fill_mean)}</td><td class="n num">${v.met_target}/${v.skus}</td><td class="n num">${money(v.avg_inv_value)}</td><td class="n num">${v.stockout_days}</td></tr>`).join("");
  const o = D.sim.overall;
  return `<div class="head"><div><h1>Holdout simulation</h1><p class="sub">${esc(D.meta.sim_note || "")}</p></div><span class="tag">target ${pct(t)}</span></div>
  <div class="tiles">
    <div class="card lift tile solid"><span class="lbl">Achieved, by volume</span><span class="big num">${pct(o.fill_volume)}</span><span class="note">target ${pct(t)}</span></div>
    <div class="card lift tile"><span class="lbl">Mean per SKU</span><span class="big num">${pct(o.fill_mean)}</span><span class="pill flat">${o.met_target}/${o.skus} met target</span></div>
    <div class="card lift tile"><span class="lbl">Average stock at cost</span><span class="big num">${money(o.avg_inv_value)}</span><span class="pill flat">all SKUs</span></div>
    <div class="card lift tile"><span class="lbl">Stockout days</span><span class="big num">${o.stockout_days}</span><span class="pill flat">days with lost sales</span></div>
  </div>
  <div class="grid2"><section class="card panel-card solid-read"><h2>By demand class</h2><div class="scroll"><table><thead><tr><th>Class</th><th class="n">SKUs</th><th class="n">Fill (vol)</th><th class="n">Fill (mean)</th><th class="n">Met</th><th class="n">Avg stock</th><th class="n">SO days</th></tr></thead><tbody>${cls}</tbody></table></div></section>
  <section class="card panel-card"><div class="row-head"><h2>Lowest 25 SKUs ${info("fill")}</h2><div class="legend"><span><i class="tk"></i>Target</span></div></div><div class="fc">${rows.map(bar).join("")}</div></section></div>`;
}
function accuracy() {
  const methods = ["naive", "snaive", "ma", "ses", "holt", "holt_damped", "hw_add", "hw_mul", "croston", "sba", "tsb", "selected"];
  const body = Object.entries(D.bt).map(([cls, m]) => {
    const best = Math.min(...methods.filter(k => k !== "selected" && m[k]).map(k => m[k].mase));
    return `<tr><td>${cls}</td>${methods.map(k => m[k] ? `<td class="n num ${m[k].mase === best ? "best" : ""}">${f2(m[k].mase)}</td>` : `<td class="n note">-</td>`).join("")}</tr>`;
  }).join("");
  return `<div class="head"><div><h1>Backtest accuracy ${info("mase")}</h1><p class="sub">Mean MASE per demand class and method over rolling origins. "selected" is each SKU's chosen method, scored on the same windows it was chosen on, so it is optimistic; the holdout numbers in the README are the fair test.</p></div></div>
  <section class="card panel-card solid-read"><div class="scroll"><table><thead><tr><th>Class</th>${methods.map(k => `<th class="n">${k}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div></section>`;
}
function method() {
  return `<div class="head"><div><h1>How it works</h1><p class="sub">Every method is written on numpy. Formulas match the README.</p></div></div>
  <div class="grid2">
  <section class="card panel-card"><h2>Classify ${info("sbc")}</h2><div class="formula">ADI = periods / periods with demand
CV2 = (sd / mean of non-zero sizes)^2
smooth: ADI&lt;1.32, CV2&lt;0.49   erratic: ADI&lt;1.32, CV2&gt;=0.49
intermittent: ADI&gt;=1.32, CV2&lt;0.49   lumpy: both high</div>
  <p>Smooth and erratic items try naive, seasonal naive, moving average, SES, Holt and damped Holt, plus Holt-Winters when the lag-m autocorrelation shows seasonality. Intermittent and lumpy items try Croston, SBA and TSB alongside the simple ones. The lowest rolling-origin MASE wins.</p></section>
  <section class="card panel-card"><h2>Safety stock</h2><div class="formula">sd_LTD = sqrt(L * sigma^2 + mu^2 * sL^2)
cycle service:  SS = z * sd_LTD
fill rate:      G(k) = (1 - beta) * Q / sd_LTD,  SS = k * sd_LTD
G(k) = phi(k) - k * (1 - Phi(k))
EOQ = sqrt(2 * D * S / (h * c))</div>
  <p>sigma is the per-period forecast error from the backtest, not the demand standard deviation, so a good forecast earns a smaller buffer.</p></section>
  <section class="card panel-card"><h2>Limits</h2><ol class="steps"><li>No causal drivers: price, weather and promotions are not inputs.</li><li>Lead times are assumed stationary (normal, fixed mean and sd).</li><li>Single echelon: one stock point, no transfers.</li><li>Not a substitute for an ERP or a buyer's judgement.</li></ol></section>
  </div>`;
}

function showTip(el) {
  const h = TIPS[el.dataset.tip]; if (!h) return hideTip();
  tip.innerHTML = h; tip.classList.add("on");
  const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect(), pad = 12;
  let left = Math.max(pad, Math.min(r.left + r.width / 2 - t.width / 2, innerWidth - t.width - pad));
  let top = r.top - t.height - 10; if (top < pad) top = r.bottom + 10;
  tip.style.left = left + "px"; tip.style.top = top + "px";
}
function hideTip() { tip.classList.remove("on") }
document.addEventListener("pointerover", e => { const el = e.target.closest("[data-tip]"); el ? showTip(el) : hideTip() });
document.addEventListener("focusin", e => { const el = e.target.closest("[data-tip]"); if (el) showTip(el) });
document.addEventListener("focusout", hideTip);
document.addEventListener("keydown", e => { if (e.key === "Escape") hideTip() });
addEventListener("scroll", hideTip, {passive: true});
document.addEventListener("click", e => {
  const b = e.target.closest("[data-cls]"); if (b) { clsFilter = b.dataset.cls; show("forecasts", true); return }
  const el = e.target.closest("[data-tip]"); el ? showTip(el) : hideTip();
});
const VIEWS = {overview, forecasts, matrix, reorder, sim, accuracy, method};
let current = "overview";
function show(name, keep) {
  hideTip(); current = VIEWS[name] ? name : "overview";
  stage.innerHTML = `<div class="view">${VIEWS[current]()}</div>`;
  document.querySelectorAll(".dock button").forEach(b => b.dataset.view === current ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (!keep) { try { history.replaceState(null, "", "#" + current) } catch (_) {} scrollTo({top: 0}) }
}
document.querySelectorAll(".dock button").forEach(b => b.addEventListener("click", () => show(b.dataset.view)));
addEventListener("hashchange", () => show(location.hash.slice(1), true));
show(location.hash.slice(1), true);
</script></body></html>
"""
