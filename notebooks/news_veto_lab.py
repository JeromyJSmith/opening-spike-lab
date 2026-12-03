# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.25.2",
#     "duckdb>=2.0.1",
#     "polars>=2.1.0",
#     "pyarrow",
#     "numpy",
#     "altair>=6.3.0",
#     "anywidget",
#     "httpx",
# ]
# ///
"""News Veto Lab: Mark's version of the 5% short, his frozen news-and-premarket veto, and a
same-skip-rate comparison against the lab version. Built from Mark's Nov 30 2026 email.

Paper research only. Nothing here places orders.
Run:   uv run marimo edit notebooks/news_veto_lab.py
Data:  PYTHONPATH=src uv run python -m spike_lab.alpaca_ticks --set recon        (official opens, premarket, 30s bars: 12 stock-days)
       PYTHONPATH=src uv run python -m spike_lab.alpaca_ticks --set candidates   (every candidate; resumable, ~90 min)
       (PYTHONPATH=src because pyproject sets [tool.uv] package = false.)
Logic: src/spike_lab/mark_rules.py (Mark's rules), src/spike_lab/news_veto.py (frozen veto + scoring),
       src/spike_lab/rules.py + engine.py (lab version, unchanged).
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="News Veto Lab")

with app.setup:
    import sys
    from datetime import date, datetime, timedelta
    from pathlib import Path

    import altair as alt
    alt.theme.enable("dark")
    import marimo as mo
    import numpy as np
    import polars as pl

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))

    from spike_lab import alpaca_ticks as ticks
    from spike_lab import engine
    from spike_lab import mark_rules as mr
    from spike_lab import news_veto as nv
    from spike_lab.rules import Params
    from spike_lab.universe import build_universe
    from spike_lab.viz.dark_replay import DarkReplayChart
    from spike_lab.viz.lasso import LassoScatter
    from spike_lab.viz.heatmap import Heatmap

    DATA = ROOT / "data" / "alpaca"
    VETO_DIR = ROOT / "data" / "news_veto"
    KEY = ["symbol", "trade_date"]
    GREEN, RED, BLUE, GREY, AMBER, TEAL, PURPLE = "#2f9e6e", "#d64545", "#3b6fd6", "#8a8f98", "#e3a948", "#5cc2a2", "#9b7be0"
    STATUS_COLORS = {"both filled": TEAL, "Mark only": AMBER, "lab only": BLUE, "armed, no fill": GREY}
    RANKERS = ["Frozen news veto", "Lab rule: distance from high", "Gap size (ATR)", "Premarket strength", "Random skips (expected)"]
    RANKER_COLORS = [RED, BLUE, AMBER, PURPLE, GREY]
    EARNINGS_WORDS = r"(?i)\b(results|earnings|quarter|fiscal|guidance|outlook|revenue|eps)\b"

    def epoch(ts) -> int:
        """ET wall-clock as if UTC, so the chart axis reads in ET."""
        return int((ts - datetime(1970, 1, 1)).total_seconds())

    def sel_stats(net: pl.Series) -> dict:
        """net per armed setup (null = unfilled = 0), PF, win% of fills, losses <= -3%."""
        n = net.len()
        f = net.drop_nulls()
        w, l = f.filter(f > 0).sum(), -f.filter(f < 0).sum()
        return {"n": n, "net": (f.sum() / n) if n else None, "pf": (w / l) if l > 0 else None,
                "win": (f > 0).mean() * 100 if f.len() else None, "tails": int((f <= -300).sum())}

    def readout(groups: list, n_sel: int, n_all: int, what: str = "setups", note: str = "", verb: str = "selected"):
        """Big live readout: 'N selected of M' plus per-group net bps/armed, PF, win%, tails."""
        head = (f"<span style='color:#8fa39b'>showing</span> <b>all {n_all:,}</b> {what}" if n_sel in (0, n_all) and verb == "selected"
                else f"<b style='color:#ffd166'>{n_sel:,}</b> <span style='color:#8fa39b'>{verb} of</span> <b>{n_all:,}</b> {what}")
        rows = ""
        for name, color, net in groups:
            st = sel_stats(net)
            fmt = lambda v, f: "–" if v is None else f.format(v)
            rows += (f"<div style='display:grid;grid-template-columns:88px repeat(4,1fr);gap:6px;align-items:baseline;padding:4px 0;border-top:1px solid #22302b'>"
                     f"<span style='color:{color};font-weight:600'>{name}</span>"
                     f"<span><b style='font-size:22px;color:{color}'>{fmt(st['net'], '{:+.1f}')}</b><br><small style='color:#8fa39b'>bps/armed · n {st['n']}</small></span>"
                     f"<span><b style='font-size:18px'>{fmt(st['pf'], '{:.2f}')}</b><br><small style='color:#8fa39b'>PF</small></span>"
                     f"<span><b style='font-size:18px'>{fmt(st['win'], '{:.0f}%')}</b><br><small style='color:#8fa39b'>win (fills)</small></span>"
                     f"<span><b style='font-size:18px;color:{RED}'>{st['tails']}</b><br><small style='color:#8fa39b'>losses ≥3%</small></span></div>")
        return mo.Html(f"<div style='background:#111a17;border:1px solid #2c3b35;border-radius:10px;padding:10px 14px;font:13px system-ui;color:#e5ece8'>"
                       f"<div style='font-size:17px;margin-bottom:4px'>{head}</div>{rows}"
                       + (f"<div style='color:#8fa39b;font-size:12px;margin-top:4px'>{note}</div>" if note else "") + "</div>")

    def net_hist(df: pl.DataFrame, col_net: str, col_group: str, colors: dict, height: int = 150):
        d = df.select(pl.col(col_net).clip(-800, 800).alias("net"), pl.col(col_group).alias("grp")).drop_nulls()
        return alt.Chart(d).mark_bar(opacity=0.75, binSpacing=0).encode(
            x=alt.X("net:Q", bin=alt.Bin(step=50), title="net bps per fill (clipped ±800)"),
            y=alt.Y("count():Q", title=None, stack=None), color=alt.Color("grp:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=alt.Legend(orient="top", title=None)),
        ).properties(width="container", height=height)

    def card(label: str, value, sub: str = "", color: str = "#e5ece8"):
        return mo.Html(
            f'<div style="background:#111a17;border:1px solid #22302b;border-radius:10px;padding:10px 14px;min-width:150px">'
            f'<div style="color:#8fa39b;font:12px system-ui">{label}</div>'
            f'<div style="color:{color};font:600 22px system-ui;font-variant-numeric:tabular-nums">{value}</div>'
            f'<div style="color:#8fa39b;font:11.5px system-ui">{sub}</div></div>')

    def with_veto(led: pl.DataFrame, sessions, inputs: pl.DataFrame) -> pl.DataFrame:
        """Attach the frozen veto decision (and its four conditions) to every armed setup."""
        if led.height == 0:
            return led
        pm = None
        if sessions is not None:
            pm = sessions.join(led.select(KEY + ["prev_close"]), on=KEY, how="inner").with_columns(
                ((pl.col("pm_last_px") / pl.col("prev_close") - 1) * 100).alias("pm_last_vs_prev_close_pct"))
        v = nv.apply_veto(led.select(KEY), inputs, pm)
        return led.join(v, on=KEY, how="left")

    def ranker_scores(led: pl.DataFrame) -> dict[str, pl.Series]:
        """Higher score = skip first. Every score is known before the short is placed."""
        hod = "entry_vs_hod_bps" if "entry_vs_hod_bps" in led.columns else "limit_vs_hod_bps"
        gap = "gap_atr" if "gap_atr" in led.columns else "gap_atr_ref"
        return {
            "Lab rule: distance from high": led[hod],
            "Gap size (ATR)": led[gap],
            "Premarket strength": led["pm_last_vs_prev_close_pct"],
        }

    def skip_curve(led: pl.DataFrame, engine_name: str, rates) -> pl.DataFrame:
        rows = []
        n = led.height
        base = nv.score_skips(led, pl.Series([False] * n))
        scores = ranker_scores(led)
        for r in rates:
            k = int(round(r / 100 * n))
            for name, sc in scores.items():
                if sc.null_count() == n:
                    continue
                rows.append({"engine": engine_name, "ranker": name, "skip_rate_pct": r,
                             **nv.score_skips(led, nv.top_k_mask(sc, k))})
            rows.append({"engine": engine_name, "ranker": "Random skips (expected)", "skip_rate_pct": r,
                         "net_bps_per_armed": round(base["net_bps_per_armed"] * (1 - k / n), 2) if n else None,
                         "tail_losses_avoided": round(base["tail_losses_kept"] * k / n, 1) if n else None})
        return pl.DataFrame(rows, infer_schema_length=None)


@app.cell(hide_code=True)
def hub_nav():
    import os as _os

    _static = _os.environ.get("SPIKE_HUB_MODE", "live") == "static"
    _hub = "https://jeromyjsmith.github.io/opening-spike-lab/" if _static else "http://127.0.0.1:2750/"
    _next = "https://jeromyjsmith.github.io/opening-spike-lab/notebooks/trade_replay.html" if _static else "http://localhost:2770/"
    _btn = ("display:inline-block;padding:.45rem .9rem;border:1px solid #2a3631;border-radius:999px;"
            "color:#e5ece8;text-decoration:none;font:500 14px system-ui;background:#161f1c")
    mo.Html(f'<div style="display:flex;gap:.6rem;justify-content:space-between;align-items:center;flex-wrap:wrap">'
            f'<a href="{_hub}" target="_top" style="{_btn}">← Back to hub</a>'
            f'<span style="color:#9aaba4;font:13px system-ui">News Veto Lab · from Mark\'s Nov 30 email</span>'
            f'<a href="{_next}" target="_top" style="{_btn};border-color:#5cc2a2;color:#5cc2a2">Trade replay →</a></div>')
    return


@app.cell(hide_code=True)
def summary():
    def oos_table():
        import json as _j
        _f = ROOT / "docs" / "trading" / "reports" / "2026-12-03-e2-oos-2016.json"
        if not _f.exists():
            return mo.md("_Not run yet: `PYTHONPATH=src uv run python scripts/e2_oos_2016.py`_")
        _r = _j.loads(_f.read_text())
        _rates = pl.DataFrame([{"skip rate": f"{float(k):.0%}", "frozen threshold (bps/armed)": v["frozen_threshold"]["net_bps_per_armed"],
                                "realized skip %": v["frozen_threshold"]["skip_rate"], "same rate by rank": v["same_rate_rank"]["net_bps_per_armed"],
                                "random skip (expected)": v["random_expected"]} for k, v in _r["e2"].items()])
        return mo.vstack([
            mo.md(f"<small>{_r['armed']:,} armed setups ({_r['fills']:,} fills) on Mark's rules with 1-minute bars and the Alpaca open as reference; "
                  f"baseline {_r['baseline']['net_bps_per_armed']:+.2f} bps/armed. Premarket stats come from 1-minute extended-hours bars, not ticks, so the "
                  "inputs are measured slightly differently from the 2025–26 tune period. The rule was not refit.</small>"),
            mo.ui.table(_rates, selection=None, show_column_summaries=False),
            mo.ui.table(pl.DataFrame(_r["by_year"]), selection=None, show_column_summaries=False),
        ])

    mo.vstack([
        mo.md(r"""
    # The short version (Dec 3, 2026)

    This page compares **Mark's version** of the 5% opening-spike short with **the lab's version**.

    * **Mark's version:** official opens, 30-second bars, a protected limit entry, and a cover on the first green bar.
    * **The lab's version:** 1-minute bars and a fixed 20-minute cover.

    We then tested ways to skip, size or switch trades. Every rule was set on **Jul 2025 – Jun 2026** and scored once, unchanged, on **Jul – Nov 2026** (the "holdout").
    Results are in **bps per armed setup**: skipped or unfilled setups count as zero, after 5 bps of costs.
    """),
        mo.hstack([
            card("Mark's version, holdout", "+1.1 bps", "per armed setup, 238 setups", AMBER),
            card("Mark + premarket filter, holdout", "+6.4 bps", "skips the riskiest 20%", GREEN),
            card("Random 20% skip, holdout", "+0.85 bps", "what luck alone gives", GREY),
            card("Lab version, holdout", "−18.6 bps", "per armed setup, 207 setups", BLUE),
            card("Lab entry + Mark's exit, holdout", "−6.3 bps", "the exit does most of the work", TEAL),
        ], justify="start", gap=0.6, wrap=True),
        mo.md(r"""
    **What we found**

    1. **A premarket filter helps Mark's version.**
       * It skips setups with thin premarket dollar volume, a strong premarket run and a big gap. Those three are combined into one score fixed on the earlier period.
       * Skipping the riskiest 20% raised the holdout from +1.1 to **+6.4 bps per armed setup**. A random 20% skip gives +0.85.
       * It also helped at 10% and 30% skip rates, so the result doesn't hinge on one setting.
       * **But it failed the out-of-sample check on Mar 2016 – Apr 2025:** 1,181 setups, using 1-minute bars and premarket from 1-minute bars, because those years have no ticks yet.
         The same frozen rule scored **−3.9 bps per armed setup** at a 20% skip, against **+0.8 for a random skip**; the baseline was +1.0.
         So treat the filter as unproven.
    2. **Mark's exit is most of his edge.**
       * Put the lab's entries on Mark's exit (cover on the first green bar after a small move in our favour, 4% stop) and the lab improves from **−18.6 to −6.3** on the holdout, with fewer big losses (12 → 7).
       * Put Mark's entries on a fixed 20-minute hold and the result swings from +20.7 (earlier period) to −14.7 (holdout).

    """),
    ])
    return (oos_table,)


@app.cell(hide_code=True)
def caveats(oos_table):
    mo.vstack([
        mo.md(r"""
    **Caveats**

    * **The holdout is short:** only Jul–Nov 2026, with 161 trades kept, and the longer 2016–2025 check above went the other way. A trade's result varies by about ±236 bps, so a 10 bps edge needs about 2,200 trades to confirm. The backtest-expert review says **VALIDATION_REQUIRED**.
    * **Costs:** at double costs (10 bps) Mark's plain version turns negative (−2.2 bps). The premarket filter version stays positive (+3.1 on the holdout). Its worst quarter was Q4 2025, at −24 bps per trade.
    * **The frozen news veto fired 0 times.** The free headlines don't include consensus EPS, so it can't tell whether a company beat by 10%.
    * **What didn't hold up on the holdout:**
      * **Jev** answered "fade" on every setup.
      * **Switching versions by market regime** made +3,030 bps on the earlier period and −19 on the holdout.
      * **The LightGBM skip model** and **flipping long after an early warning** both failed too.
    * Paper research only. Not trading advice.
    """),
        mo.accordion({"Out-of-sample check on 2016–2025, by year (premarket filter, 20% frozen threshold)": oos_table()}),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # News Veto Lab

    Mark's Nov 30 email (Codex's analysis of his 5% short ledger) asks one question:
    **did skipping these shorts improve the strategy after accounting for the good trades we passed up?**
    This notebook rebuilds **Mark's version** of the strategy next to **the lab version**, applies his
    **frozen** news-and-premarket veto, and scores every skip rule at the **same skip rate** on
    net bps per armed setup, losses of 3% or more avoided, and profit given up on skipped winners.

    | | Lab version (`rules.py`) | Mark's version (`mark_rules.py`) |
    |---|---|---|
    | Reference open | first Alpaca 1-minute open | official auction open |
    | Gap band | 0.25 – 1.00 ATR on that open | 0.25 – 1.00 ATR on the official open |
    | Bars | 1 minute | 30 seconds (built from tick trades; 1-minute fallback) |
    | Confirmation | first red bar after +5% | first red bar after +5% |
    | Entry | market, next bar open | protected short limit (default: the +5% trigger level); no fill at or after 10:00 |
    | Exit | 20 minutes after entry | first green bar after a 0.05 ATR favourable move; 20-minute cap; 4% disaster stop |

    <small>Numbers quoted from Mark's email are data, not re-runs. The limit price is inferred from AEHR
    (open 99.00 × 1.05 = his quoted \$103.95 limit). Paper research only.</small>
    """)
    return


@app.cell(hide_code=True)
def findings():
    mo.accordion({"Detailed findings and earlier results (Dec 2–3)": mo.md(r"""
    ### Findings, 2026-12-03 (as-traded price screen, frozen defaults, 2025-07-01 to 2026-11-23)

    | | Lab, 1-minute | Mark, 30-second, official opens |
    |---|---|---|
    | Armed setups / fills | 578 / 578 | 742 / 667 |
    | Symbols / days traded | 220 / 221 | 252 / 236 |
    | **Net bps per armed setup** (tune · holdout) | **−13.18** (−10.18 · −18.56) | **+1.56** (+1.80 · +1.06) |
    | Profit factor · losses of 3% or more | 0.85 · 49 | 1.04 · 30 |

    * **Price screen fixed.** The \$25/\$50 minimum now uses the as-traded price, so reverse-split penny stocks drop out and pre-split SNDK comes in.
      Before the fix the numbers were lab −11.92 and Mark +2.26.
    * **One skip rule survives the holdout: E2 premarket tape on Mark's version.** It flags low premarket \$ volume, a strong premarket and a big gap.
      * Skipping the riskiest 20%: **+6.44 bps holdout** (frozen threshold) and +6.85 at the same rate, against a +1.06 baseline and +0.85 random.
      * It stays positive at 2× cost (+3.12 holdout).
      * backtest-expert: **VALIDATION_REQUIRED**, because 1.4 years is too short.
      * **Out-of-sample check, 2016–2025** (1-minute approximation): −3.9 bps at 20% against +0.8 random. **It did not hold**, so it stays unproven.
    * **Mark's exit is the robust part (E7).** Lab entries with Mark's exit: holdout −18.56 → −6.33, with tails cut from 12 to 7.
      Mark's entries with a fixed 20-minute hold are unstable: +20.7 on tune, −14.7 on holdout.
    * **Dropped:**
      * the regime switch: tune +3,030 bps, holdout −19 against always-Mark +253;
      * flip long after warning A: its sign flips between tune and holdout;
      * skip near the high;
      * LightGBM as a gate: overfit, about random on the holdout;
      * Jev at confirmation: "fade" on all 1,320 setups, no better than random.
    * **Jev pre-open (D1):** 118 news days, 33 releases, 8 with raised guidance. It made 0 shadow vetoes, because the headlines don't carry consensus EPS. Those numbers are still needed.
    * Earlier (2026-12-02):
      * Reconciliation with Mark's email: lab 12 of 12, Mark 10 of 12.
      * CAR and BE official gaps match.
      * The frozen veto's premarket conditions are true on 267 lab and 399 Mark setups.

    <small>Reports: `docs/trading/reports/2026-12-03-edge-experiments.md` (section 6 below) and `docs/trading/reports/2026-12-02-news-veto-diligence.md`.
    Decision schema: `docs/trading/research/2026-12-03-jev-and-models-decision-schema.md`.
    The live cards below recompute everything from the settings.</small>
    """)})
    return


@app.cell(hide_code=True)
def _():
    with mo.status.spinner(title="Loading cached Alpaca bars and the tick cache"):
        daily = pl.read_parquet(DATA / "daily.parquet")
        intraday = pl.read_parquet(DATA / "intraday.parquet")
        bars30, sessions = ticks.load_cache()
    _n30 = 0 if bars30 is None else bars30.select(KEY).unique().height
    _nses = 0 if sessions is None else sessions.height
    mo.callout(mo.md(
        f"**Data.** Alpaca SIP daily bars {daily['trade_date'].min()} → {daily['trade_date'].max()}, "
        f"{intraday.height:,} one-minute morning bars. Tick cache: **{_n30:,} symbol-days of 30-second bars** and "
        f"**{_nses:,} with official open and premarket stats**. "
        + ("" if _n30 else
           "Until the tick cache exists, Mark's engine runs on **1-minute bars** with the **Alpaca daily open** as its reference, "
           "and the veto's two premarket conditions are **missing**, so it cannot fire. Run "
           "`PYTHONPATH=src uv run python -m spike_lab.alpaca_ticks --set recon` (minutes), then `--set candidates` (resumable, about 90 minutes).")
    ), kind="success" if _n30 else "warn")
    return bars30, daily, intraday, sessions


@app.cell(hide_code=True)
def _(bars30):
    _bar_opts = ({"30-second (tick cache)": 30} if bars30 is not None else {}) | {"1-minute (approximation)": 60}
    bar_src = mo.ui.dropdown(options=_bar_opts, value=next(iter(_bar_opts)), label="Mark's bars")
    limit_mode = mo.ui.dropdown(options={"+5% trigger level": "trigger", "confirmation bar close": "arm_close",
                                         "confirmation bar high": "arm_high"}, value="+5% trigger level", label="Short limit at")
    limit_off = mo.ui.number(0, 0.5, value=0.0, step=0.01, label="+ offset (ATR)")
    fav = mo.ui.slider(0.01, 0.30, value=0.05, step=0.01, label="Favourable move (ATR)", show_value=True)
    same_bar = mo.ui.checkbox(value=False, label="green bar may be the same bar")
    hold = mo.ui.slider(5, 40, value=20, step=1, label="Cap (min)", show_value=True)
    stop = mo.ui.slider(0.01, 0.10, value=0.04, step=0.005, label="Disaster stop", show_value=True)
    denom = mo.ui.dropdown(options={"entry price (lab)": "entry", "cover price (Mark)": "cover"},
                           value="entry price (lab)", label="Return denominator")
    slip = mo.ui.number(0, 30, value=5, step=0.5, label="Cost bps (round trip)")
    lab_price = mo.ui.number(10, 200, value=50, step=5, label="Lab min price (USD)")
    mark_price = mo.ui.number(10, 200, value=25, step=5, label="Mark min price (USD)")
    start = mo.ui.date(value=date(2025, 7, 1), label="From")
    end = mo.ui.date(value=date(2026, 11, 30), label="To")
    mo.vstack([
        mo.md("### Strategy settings <small style='color:#8fa39b'>Mark's rules are the defaults. Change one to see how sensitive the result is.</small>"),
        mo.hstack([bar_src, limit_mode, limit_off, fav, same_bar, hold, stop], justify="start", wrap=True),
        mo.hstack([denom, slip, lab_price, mark_price, start, end], justify="start", wrap=True),
        mo.md("<small>Lab min price \\$50 matches the lab's public trade export. Mark's ledger includes SNDK at about \\$30, so his default is \\$25.</small>"),
    ])
    return bar_src, denom, end, fav, hold, lab_price, limit_mode, limit_off, mark_price, same_bar, slip, start, stop


@app.cell(hide_code=True)
def _(bar_src, bars30, daily, denom, end, fav, hold, intraday, lab_price, limit_mode, limit_off, mark_price, same_bar, sessions, slip, start, stop):
    mparams = mr.MarkParams(limit_mode=limit_mode.value, limit_offset_atr=float(limit_off.value), fav_move_atr=float(fav.value),
                            green_same_bar=same_bar.value, hold_minutes=int(hold.value), stop_pct=float(stop.value),
                            slippage_bps=float(slip.value), return_denom=denom.value)
    with mo.status.spinner(title="Running the lab version and Mark's version on every candidate"):
        lab_uni = build_universe(daily, min_price=float(lab_price.value))
        lab_run = engine.run(lab_uni, intraday, Params(slippage_bps=float(slip.value)), start.value, end.value)
        mark_uni = build_universe(daily, min_price=float(mark_price.value))
        mark_all = mr.run_mark(mark_uni, bars30 if bar_src.value == 30 else intraday, mparams, start.value, end.value,
                               sessions=sessions, bar_seconds=bar_src.value)
    lab_base = (
        lab_run.outcomes.filter(pl.col("armed"))
        .join(lab_run.trades.select(KEY + ["entry_ts", "entry_px", "exit_ts", "exit_px", "exit_reason", "net_bps", "entry_vs_hod_bps"]), on=KEY, how="left")
        .join(lab_uni.select(KEY + ["prev_close", "atr14", "day_open"]), on=KEY, how="left")
        .with_columns((pl.col("entry_ts") - timedelta(minutes=1)).alias("arm_ts"))
    )
    mark_base = mark_all.filter(pl.col("armed")) if mark_all.height else pl.DataFrame()
    return lab_base, lab_run, lab_uni, mark_all, mark_base, mark_uni, mparams


@app.cell(hide_code=True)
def _():
    _path = VETO_DIR / "veto_inputs.csv"
    veto_inputs = pl.read_csv(_path, schema=nv.INPUT_COLS) if _path.exists() else pl.DataFrame(schema=nv.INPUT_COLS)
    news = pl.read_parquet(DATA / "trade_news.parquet") if (DATA / "trade_news.parquet").exists() else None
    return news, veto_inputs


@app.cell(hide_code=True)
def _(lab_base, mark_base, sessions, veto_inputs):
    lab_ledger = with_veto(lab_base, sessions, veto_inputs)
    mark_ledger = with_veto(mark_base, sessions, veto_inputs)
    return lab_ledger, mark_ledger


@app.cell(hide_code=True)
def _(lab_ledger, mark_ledger, mparams):
    def _cards(name, led, color):
        if led.height == 0:
            return card(name, "no armed setups")
        s = nv.score_skips(led, pl.Series([False] * led.height))
        return mo.hstack([
            card(f"{name}: armed setups", f"{s['armed_setups']:,}", f"{s['fills_kept']:,} filled", color),
            card("Net bps per armed setup", f"{s['net_bps_per_armed']:+.2f}", "unfilled = 0 bps", color),
            card("Profit factor", s["profit_factor"] if s["profit_factor"] is not None else "–", "filled trades", color),
            card("Losses of 3% or more", s["tail_losses_kept"], "count", RED),
            card("Mean minus median", f"{s['mean_vs_median_gap_bps']:+.1f} bps" if s["mean_vs_median_gap_bps"] is not None else "–",
                 "closer to 0 = thinner tails", color),
        ], justify="start", gap=0.6, wrap=True)

    mo.vstack([
        mo.md(f"### Baselines <small style='color:#8fa39b'>Mark: {mparams.label()}</small>"),
        _cards("Lab", lab_ledger, BLUE),
        _cards("Mark", mark_ledger, AMBER),
        mo.md("<small>Mark's email reports **+7.99 bps per armed setup, 659 armed setups, 546 fills, 17 losses of 3% or more** "
              "on his 2022–2026 Massive ledger. This cache starts mid-2025 and uses Alpaca, so counts differ by design.</small>"),
    ])
    return


@app.cell(hide_code=True)
def _():
    _ok, _h = nv.check_frozen()
    _s = nv.FROZEN_SPEC
    # display only: first names on the public page (the frozen spec and its hash are unchanged)
    _rows = "".join(f"<tr><td style='color:#8fa39b;padding:2px 14px 2px 0'>{k}</td><td>{str(v).replace('Mark Gaffney', 'Mark')}</td></tr>" for k, v in _s.items())
    mo.vstack([
        mo.md("## 1 · The frozen veto"),
        mo.hstack([
            mo.Html("<div style='background:#111a17;border:1px solid #22302b;border-radius:10px;padding:12px 16px;font:13px system-ui;color:#e5ece8'>"
                    f"<b>{_s['name']}</b> · decided at <b>{_s['decision_ts_et']} ET</b><br>"
                    "Veto the short only if <b>all four</b> hold: EPS beat <b>more than 10%</b> over consensus · full-year EPS guidance midpoint <b>raised</b> · "
                    "last eligible trade 09:25–09:29:59 <b>at least 3%</b> above the prior close · premarket dollar volume 04:00–09:29:59 <b>at least $1M</b>. "
                    "Missing inputs never veto.<table style='margin-top:8px;font-size:12px'>" + _rows + "</table></div>"),
            mo.callout(mo.md(f"**These thresholds are not sliders.** SHA-256 `{_h[:16]}…` "
                             + ("matches the hash recorded at freeze time." if _ok else
                                "**does not match** the frozen v1 hash, so the spec was edited. Score it as a renamed v2.")),
                       kind="success" if _ok else "danger"),
        ], widths=[3, 1], align="start"),
    ])
    return


@app.cell(hide_code=True)
def _():
    _ex = nv.SPEC_EXAMPLES
    _dec = pl.DataFrame([nv.decide(r) for r in _ex.iter_rows(named=True)])
    _t = pl.concat([_ex.select(["symbol", "case", "expect"]),
                    _dec.select(["c_eps_beat", "c_fy_guide_raise", "c_pm_strength", "c_pm_dollar_vol", "veto_status"])], how="horizontal")
    mo.vstack([
        mo.md("**Self-test on the three cases in Mark's email.** CRWD is vetoed. NRG reaffirmed and TER gave only a quarterly outlook, "
              "so both stay in. The NRG and TER EPS and premarket values are placeholders that only exercise the guidance condition."),
        mo.ui.table(_t, selection=None, show_column_summaries=False, show_download=False),
    ])
    return


@app.cell(hide_code=True)
def _(lab_ledger, mark_ledger):
    def _status(led, name):
        if led.height == 0:
            return pl.DataFrame()
        return led.group_by(["veto_status", "coverage"]).agg(pl.len().alias("armed_setups"),
                                                             pl.col("missing").drop_nulls().mode().first().alias("most_common_missing")
                                                             ).with_columns(pl.lit(name).alias("ledger")).sort("armed_setups", descending=True)

    veto_status_tbl = pl.concat([_status(lab_ledger, "lab"), _status(mark_ledger, "Mark")], how="diagonal_relaxed")
    write_sheet = mo.ui.run_button(label="Write research worksheet (CSV)", kind="neutral")
    mo.vstack([
        mo.md("**Where the veto stands on each ledger.** `missing_inputs` setups stay in the strategy and are logged here. "
              "`not researched` means no one has looked for an earnings release yet, which is different from *no release found*."),
        mo.hstack([mo.ui.table(veto_status_tbl, selection=None, show_column_summaries=False, show_download=False, page_size=8),
                   mo.vstack([write_sheet,
                              mo.md(f"<small>Writes every armed setup to `data/news_veto/veto_worksheet.csv` with any earnings-style "
                                    "headline from the lab's news pull. Fill in EPS, consensus and guidance from the release, set "
                                    "`coverage` to complete, and copy the rows into `veto_inputs.csv`. The veto rescans on reload.</small>")])],
                  widths=[3, 1], align="start"),
    ])
    return (write_sheet,)


@app.cell(hide_code=True)
def _(lab_ledger, mark_ledger, news, write_sheet):
    mo.stop(not write_sheet.value)
    _u = pl.concat([lab_ledger.select(KEY), mark_ledger.select(KEY)]).unique().sort(KEY)
    if news is not None:
        _h = (news.filter(pl.col("headline").str.contains(EARNINGS_WORDS))
              .group_by(KEY).agg(pl.col("headline").first().alias("earnings_headline_hint"), pl.col("url").first().alias("hint_url")))
        _u = _u.join(_h, on=KEY, how="left")
    _cols = {k: v for k, v in nv.INPUT_COLS.items() if k not in KEY}
    _sheet = _u.with_columns([pl.lit(None, t).alias(c) for c, t in _cols.items()])
    VETO_DIR.mkdir(parents=True, exist_ok=True)
    _sheet.write_csv(VETO_DIR / "veto_worksheet.csv")
    mo.callout(mo.md(f"Wrote {_sheet.height:,} rows to `data/news_veto/veto_worksheet.csv`."), kind="success")
    return


@app.cell(hide_code=True)
def _(lab_ledger, mark_ledger):
    _vr = {n: (int(l["veto"].fill_null(False).sum()), l.height) for n, l in (("lab", lab_ledger), ("Mark", mark_ledger)) if l.height}
    _default = max([round(v / n * 100, 1) for v, n in _vr.values()] + [5.0])
    skip_rate = mo.ui.slider(0.0, 30.0, value=min(_default, 30.0), step=0.5, label="Skip rate %", show_value=True)
    curve_engine = mo.ui.radio(options=["Mark", "lab"], value="Mark", label="Ledger", inline=True)
    curve_rule = mo.ui.dropdown(options=RANKERS[:-1], value="Lab rule: distance from high", label="Rule to list")
    veto_fires = _vr
    return curve_engine, curve_rule, skip_rate, veto_fires


@app.cell(hide_code=True)
def _(curve_engine, lab_ledger, mark_ledger, skip_rate, veto_fires):
    _leds = {"lab": lab_ledger, "Mark": mark_ledger}
    _rows = []
    for _name, _led in _leds.items():
        if _led.height == 0:
            continue
        _n = _led.height
        _kv = veto_fires[_name][0]
        _veto_mask = _led["veto"].fill_null(False)
        _rows.append({"ledger": _name, "rule": "Baseline (no skips)", **nv.score_skips(_led, pl.Series([False] * _n))})
        _rows.append({"ledger": _name, "rule": "Frozen news veto", **nv.score_skips(_led, _veto_mask)})
        for _rk, _sc in (ranker_scores(_led).items() if _kv else []):
            if _sc.null_count() < _n:
                _rows.append({"ledger": _name, "rule": f"{_rk} (same count as veto: {_kv})",
                              **nv.score_skips(_led, nv.top_k_mask(_sc, _kv))})
        _k = int(round(skip_rate.value / 100 * _n))
        for _rk, _sc in ranker_scores(_led).items():
            if _sc.null_count() < _n:
                _rows.append({"ledger": _name, "rule": f"{_rk} @ {skip_rate.value:g}%", **nv.score_skips(_led, nv.top_k_mask(_sc, _k))})
    matched = pl.DataFrame(_rows, infer_schema_length=None).with_columns(pl.col("loss_bps_avoided") + 0.0)
    _no_fire = [n for n, (k, _) in veto_fires.items() if k == 0]
    _cols = ["ledger", "rule", "skipped", "skip_rate_pct", "net_bps_per_armed", "tail_losses_kept", "tail_losses_avoided",
             "loss_bps_avoided", "winners_skipped", "profit_given_up_bps", "profit_factor", "mean_vs_median_gap_bps"]

    _led = _leds[curve_engine.value]
    curve = skip_curve(_led, curve_engine.value, [x / 2 for x in range(0, 61)]) if _led.height else pl.DataFrame()
    _sel = alt.selection_point(fields=["ranker", "skip_rate_pct"], on="click", nearest=True, name="pick")
    _legend = alt.selection_point(fields=["ranker"], bind="legend")
    _base = alt.Chart(curve).encode(
        x=alt.X("skip_rate_pct:Q", title="Skip rate (% of armed setups)"),
        color=alt.Color("ranker:N", scale=alt.Scale(domain=RANKERS, range=RANKER_COLORS), legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition(_legend, alt.value(1), alt.value(0.15)),
        tooltip=["ranker", "skip_rate_pct", "net_bps_per_armed", "tail_losses_avoided", "winners_skipped", "profit_given_up_bps"],
    )
    _net = _base.mark_line(point=alt.OverlayMarkDef(size=22)).encode(y=alt.Y("net_bps_per_armed:Q", title="Net bps per armed setup")).add_params(_sel, _legend)
    _tail = _base.mark_line().encode(y=alt.Y("tail_losses_avoided:Q", title="Losses ≥3% avoided"))
    _rule = alt.Chart(pl.DataFrame({"x": [skip_rate.value]})).mark_rule(color="#e5ece8", strokeDash=[4, 4]).encode(x="x:Q")
    _veto_pts = pl.DataFrame([{"x": veto_fires[curve_engine.value][0] / max(1, _led.height) * 100,
                               "y": float(matched.filter((pl.col("ledger") == curve_engine.value) & (pl.col("rule") == "Frozen news veto"))["net_bps_per_armed"][0])}]) if _led.height else pl.DataFrame({"x": [], "y": []})
    _vp = alt.Chart(_veto_pts).mark_point(shape="diamond", size=180, color=RED, filled=True).encode(x="x:Q", y="y:Q")
    curve_chart = mo.ui.altair_chart((_net + _rule + _vp).properties(width="container", height=300), chart_selection=False)
    tail_chart = (_tail + _rule).properties(width="container", height=160)
    mo.vstack([
        mo.md("## 2 · Same skip rate: the veto against the lab's rules"),
        mo.md("**Pick a rule and a skip rate** (or click a point on the curve) to see exactly which setups it skips: readout on the right, list below."),
        mo.accordion({"How this is scored": mo.md("Each rule skips the setups it ranks riskiest, at the same count the veto skipped, then across every skip rate. "
              "Skipped and unfilled setups count as 0 bps, so a rule only helps if the losses it avoids outweigh the winners it gives up. Click legend entries to isolate a rule.")}),
        mo.callout(mo.md(f"The frozen veto fired on **0 setups** on the {' and '.join(_no_fire)} ledger, so there is no matched-count row yet. "
                         "It needs the earnings inputs and the premarket tick cache (section 5). Until then the table compares the lab's rules at the slider's skip rate."),
                   kind="warn") if _no_fire else mo.md(""),
        mo.accordion({"Every rule at the matched count and at the slider's rate (table)": mo.ui.table(
            matched.select([c for c in _cols if c in matched.columns]), selection=None, show_column_summaries=False, show_download=True, page_size=12)}),
        mo.hstack([curve_engine, curve_rule, skip_rate], justify="start", gap=2),
    ])
    return curve, curve_chart, matched, tail_chart


@app.cell(hide_code=True)
def _(curve, curve_chart, curve_engine, curve_rule, lab_ledger, mark_ledger, skip_rate, tail_chart):
    _led = {"lab": lab_ledger, "Mark": mark_ledger}[curve_engine.value]
    try:
        _pick = curve_chart.apply_selection(curve)
    except Exception:
        _pick = None
    if _pick is not None and 0 < len(_pick) < curve.height and "ranker" in _pick.columns:
        _r = _pick.row(0, named=True)
        _ranker, _rate = _r["ranker"], float(_r["skip_rate_pct"])
    else:
        _ranker, _rate = curve_rule.value, float(skip_rate.value)
    if _ranker == "Frozen news veto":
        _mask = _led["veto"].fill_null(False)
    elif _ranker in ranker_scores(_led):
        _mask = nv.top_k_mask(ranker_scores(_led)[_ranker], int(round(_rate / 100 * _led.height)))
    else:
        _mask = pl.Series([False] * _led.height)
    skipped_set = _led.filter(_mask)
    _show = skipped_set.select([c for c in ["symbol", "trade_date", "net_bps", "exit_reason", "veto_status", "coverage",
                                            "gap_atr", "gap_atr_ref", "entry_vs_hod_bps", "limit_vs_hod_bps"] if c in skipped_set.columns]
                               ).with_columns(pl.col(pl.Float64).round(2)).sort("net_bps", nulls_last=True)
    _sc = nv.score_skips(_led, _mask)
    _kept = _led.filter(~_mask)["net_bps"]
    _ro = readout([(f"kept", TEAL, pl.concat([_kept, pl.Series([None] * skipped_set.height, dtype=pl.Float64)])),
                   ("baseline", GREY, _led["net_bps"])], skipped_set.height, _led.height, f"{curve_engine.value} setups", verb="skipped",
                  note=f"<b>{_ranker}</b> at {_rate:g}% · losses ≥3% avoided <b>{_sc['tail_losses_avoided']}</b> · "
                  f"loss avoided {_sc['loss_bps_avoided']:,.0f} bps · profit given up {_sc['profit_given_up_bps']:,.0f} bps")
    skipped_show = _show
    mo.hstack([curve_chart, mo.vstack([_ro, mo.ui.altair_chart(tail_chart, chart_selection=False)])], widths=[3, 2], align="start")
    return skipped_set, skipped_show


@app.cell(hide_code=True)
def _(skipped_show):
    mo.ui.table(skipped_show, selection=None, page_size=50, max_height=300, show_column_summaries=False, show_download=True)
    return


@app.cell(hide_code=True)
def _(lab_ledger, mark_ledger):
    _l = lab_ledger.select(KEY + [pl.col("net_bps").alias("lab_net"), pl.col("arm_ts").alias("lab_arm_ts"),
                                  pl.col("gap_atr").alias("lab_gap"), pl.col("veto_status").alias("lab_veto"), "coverage"])
    _m = mark_ledger.select(KEY + [pl.col("net_bps").alias("mark_net"), pl.col("arm_ts").alias("mark_arm_ts"),
                                   pl.col("gap_atr_ref").alias("mark_gap"), pl.col("veto_status").alias("mark_veto"),
                                   pl.col("coverage").alias("coverage_m"), "exit_reason", "open_source"])
    combo = (
        _l.join(_m, on=KEY, how="full", coalesce=True)
        .with_columns(
            pl.when(pl.col("lab_net").is_not_null() & pl.col("mark_net").is_not_null()).then(pl.lit("both filled"))
            .when(pl.col("mark_net").is_not_null()).then(pl.lit("Mark only"))
            .when(pl.col("lab_net").is_not_null()).then(pl.lit("lab only"))
            .otherwise(pl.lit("armed, no fill")).alias("status"),
            pl.coalesce("mark_gap", "lab_gap").alias("gap_atr_any"),
            pl.coalesce("mark_arm_ts", "lab_arm_ts").alias("arm_ts_any"),
            pl.coalesce("mark_veto", "lab_veto").alias("veto_status"),
            pl.coalesce("coverage_m", "coverage").alias("coverage_any"),
        )
        .with_columns(
            ((pl.col("arm_ts_any") - pl.col("arm_ts_any").dt.truncate("1d")).dt.total_seconds() / 60 - 570).round(1).alias("arm_minute"),
            pl.concat_str([pl.col("symbol"), pl.lit(" "), pl.col("trade_date").cast(pl.Utf8)]).alias("id"),
        )
        .sort(KEY)
    )
    return (combo,)


@app.cell(hide_code=True)
def _(combo):
    _pts = [{"id": r["id"], "x": round(r["mark_net"] or 0.0, 1), "y": round(r["lab_net"] or 0.0, 1), "c": r["status"],
             "label": f"<b>{r['id']}</b><br>Mark {('%+.0f bps' % r['mark_net']) if r['mark_net'] is not None else 'no fill'} · "
                      f"lab {('%+.0f bps' % r['lab_net']) if r['lab_net'] is not None else 'no fill'}<br>"
                      f"gap {r['gap_atr_any']:.2f} ATR · veto: {r['veto_status']}"}
            for r in combo.iter_rows(named=True)]
    lasso = mo.ui.anywidget(LassoScatter(points=_pts, colors=STATUS_COLORS, height=440, diagonal=True,
                                         title="Every armed setup: Mark's result vs the lab's result",
                                         x_title="Mark's version, net bps (no fill = 0)", y_title="Lab version, net bps (no fill = 0)"))
    _src = combo.select(KEY + ["id", "gap_atr_any", "arm_minute", "status",
                               pl.coalesce("mark_net", "lab_net").round(1).alias("net_bps")]).with_columns(pl.col("trade_date").cast(pl.Datetime("ms")))
    _col = alt.Color("status:N", scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())), legend=None)
    _tip = ["id", "status", "net_bps", "gap_atr_any", "arm_minute"]
    gap_brush = mo.ui.altair_chart(alt.Chart(_src).mark_circle(size=26, opacity=0.7).encode(
        x=alt.X("gap_atr_any:Q", title="Gap on the reference open (ATR)", scale=alt.Scale(zero=False)),
        y=alt.Y("net_bps:Q", title="net bps (Mark, else lab)"), color=_col, tooltip=_tip
    ).properties(width="container", height=120), chart_selection="interval", legend_selection=False)
    time_brush = mo.ui.altair_chart(alt.Chart(_src).mark_circle(size=26, opacity=0.7).encode(
        x=alt.X("arm_minute:Q", title="Confirmation time (minutes after 9:30)"),
        y=alt.Y("net_bps:Q", title="net bps"), color=_col, tooltip=_tip
    ).properties(width="container", height=120), chart_selection="interval", legend_selection=False)
    date_brush = mo.ui.altair_chart(alt.Chart(_src).mark_tick(thickness=2, size=18).encode(
        x=alt.X("trade_date:T", title="Date"), color=_col, tooltip=_tip
    ).properties(width="container", height=50), chart_selection="interval", legend_selection=False)
    return date_brush, gap_brush, lasso, time_brush


@app.cell(hide_code=True)
def _(combo, date_brush, gap_brush, lasso, time_brush):
    explore = combo
    _ids = list((lasso.value or {}).get("selected") or [])
    _notes = []
    if _ids:
        explore = explore.filter(pl.col("id").is_in(_ids))
        _notes.append(f"lasso {len(_ids)}")
    for _name, _ch in (("gap", gap_brush), ("time", time_brush), ("date", date_brush)):
        _v = _ch.value
        if _v is not None and 0 < len(_v) < combo.height:
            explore = explore.filter(pl.col("id").is_in(_v["id"].to_list()))
            _notes.append(_name)
    _s_m = explore["mark_net"].drop_nulls()
    _s_l = explore["lab_net"].drop_nulls()
    explore_table = mo.ui.table(
        explore.select(["symbol", "trade_date", "status", pl.col("mark_net").round(0).alias("Mark bps"), pl.col("lab_net").round(0).alias("lab bps"),
                        pl.col("gap_atr_any").round(2).alias("gap")]),
        selection="single", page_size=200, max_height=470, show_column_summaries=False, show_download=True)
    _diff = explore.filter(pl.col("status") == "both filled").select((pl.col("mark_net") - pl.col("lab_net")).mean()).item()
    explore_readout = readout([("Mark", AMBER, explore.filter(pl.col("mark_arm_ts").is_not_null())["mark_net"]),
                               ("Lab", BLUE, explore.filter(pl.col("lab_arm_ts").is_not_null())["lab_net"])],
                              explore.height, combo.height, "armed setups",
                              ("filters: " + " + ".join(_notes) + " · " if _notes else "") + (f"Mark minus lab on shared fills {_diff:+.1f} bps" if _diff is not None else ""))
    explore_hist = net_hist(pl.concat([explore.select(pl.col("mark_net").alias("net"), pl.lit("Mark").alias("v")),
                                       explore.select(pl.col("lab_net").alias("net"), pl.lit("Lab").alias("v"))]), "net", "v", {"Mark": AMBER, "Lab": BLUE}, 150)
    return explore, explore_hist, explore_readout, explore_table


@app.cell(hide_code=True)
def _(bars30, intraday, lab_run, mark_all, mparams):
    def make_replay(_sym, _d, h=500):
        """Replay widget for one stock-day with both versions marked (30 s bars when cached)."""
        _b30 = bars30.filter((pl.col("symbol") == _sym) & (pl.col("trade_date") == _d)) if bars30 is not None else pl.DataFrame()
        _b = _b30 if _b30.height else intraday.filter((pl.col("symbol") == _sym) & (pl.col("trade_date") == _d))
        _sec = 30 if _b30.height else 60
        _b = _b.sort("ts").with_columns(((pl.col("high") + pl.col("low") + pl.col("close")) / 3 * pl.col("volume")).cum_sum().alias("_pv"),
                                         pl.col("volume").cum_sum().alias("_v"))
        _bars = [{"time": epoch(r["ts"]), "open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"], "volume": r["volume"]} for r in _b.iter_rows(named=True)]
        _vwap = [{"time": epoch(r["ts"]), "value": r["_pv"] / r["_v"]} for r in _b.iter_rows(named=True) if r["_v"]]
        _snap = lambda ts: epoch(ts - timedelta(seconds=(ts.second % _sec)))
        _mk, _lines = [], []
        _lt = lab_run.trades.filter((pl.col("symbol") == _sym) & (pl.col("trade_date") == _d))
        if _lt.height:
            _r = _lt.row(0, named=True)
            _mk += [{"time": _snap(_r["entry_ts"]), "position": "aboveBar", "color": BLUE, "shape": "arrowDown", "text": f"lab short {_r['entry_px']:.2f}"},
                    {"time": _snap(_r["exit_ts"]), "position": "belowBar", "color": BLUE, "shape": "arrowUp", "text": f"lab cover {_r['net_bps']:+.0f}bps"}]
        _mt = mark_all.filter((pl.col("symbol") == _sym) & (pl.col("trade_date") == _d)) if mark_all.height else pl.DataFrame()
        _sub = "Mark: not run (outside the gap band or screen)"
        if _mt.height:
            _r = _mt.row(0, named=True)
            _thr = _r["ref_open"] * (1 + mparams.spike_pct)
            _lines.append({"price": _r["ref_open"], "title": f"open ({_r['open_source']})", "color": "#8fa39b", "style": 2})
            _lines.append({"price": _thr, "title": "+5% trigger", "color": AMBER, "style": 1})
            if _r["arm_ts"] is not None:
                _mk.append({"time": _snap(_r["arm_ts"]), "position": "aboveBar", "color": AMBER, "shape": "circle", "text": "confirm"})
            if _r["limit_px"] is not None and abs(_r["limit_px"] - _thr) > 1e-9:
                _lines.append({"price": _r["limit_px"], "title": "short limit", "color": AMBER, "style": 0})
            if _r["entry_ts"] is not None:
                _mk.append({"time": _snap(_r["entry_ts"]), "position": "aboveBar", "color": AMBER, "shape": "arrowDown", "text": f"Mark short {_r['entry_px']:.2f}"})
                _lines.append({"price": _r["entry_px"] * (1 + mparams.stop_pct), "title": f"{mparams.stop_pct:.0%} stop", "color": RED, "style": 2,
                               "from_time": _snap(_r["entry_ts"])})
            if _r["exit_ts"] is not None:
                _mk.append({"time": _snap(_r["exit_ts"]), "position": "belowBar", "color": AMBER, "shape": "arrowUp", "text": f"Mark cover {_r['net_bps']:+.0f}bps ({_r['exit_reason']})"})
            _sub = f"Mark: {_r['outcome']}, gap {_r['gap_atr_ref']:.3f} ATR on the {_r['open_source']}"
        _mk.sort(key=lambda m: m["time"])
        replay = mo.ui.anywidget(DarkReplayChart(bars=_bars, vwap=_vwap, markers=_mk, price_lines=_lines, upto=len(_bars), start_at=1,
                                                 title=f"{_sym} {_d} · {_sec}-second bars", height=h,
                                                 legend=f"<span style='color:{BLUE}'>■</span> lab version &nbsp; <span style='color:{AMBER}'>■</span> Mark's version · {_sub}"))
        return replay


    return (make_replay,)


@app.cell(hide_code=True)
def _(date_brush, explore_hist, explore_readout, gap_brush, lasso, time_brush):
    mo.vstack([
        mo.md("## 3 · Explore every armed setup <small style='color:#8fa39b'>lasso the scatter (left) or brush the strips (middle) · the readout and histogram react · "
              "the list and replay are just below</small>"),
        mo.hstack([lasso, mo.vstack([gap_brush, time_brush, date_brush], gap=0.3),
                   mo.vstack([explore_readout, mo.ui.altair_chart(explore_hist, chart_selection=False)], gap=0.4)],
                  widths=[5, 3.2, 3.6], align="start", gap=0.8),
    ])
    return


@app.cell(hide_code=True)
def _(explore_table, make_replay):
    _v = explore_table.value
    _sym, _d = (_v.row(0, named=True)["symbol"], _v.row(0, named=True)["trade_date"]) if _v is not None and len(_v) else ("POWL", date(2026, 2, 4))
    mo.hstack([explore_table, mo.vstack([mo.md(f"**Replay · {_sym} {_d}** <small style='color:#8fa39b'>(pick a row on the left)</small>"), make_replay(_sym, _d, 470)])],
              widths=[1, 1.25], align="start", gap=0.8)
    return


@app.cell(hide_code=True)
def _():
    recon_email = pl.read_csv(VETO_DIR / "mark_email_reconciliation.csv", try_parse_dates=True)
    return (recon_email,)


@app.cell(hide_code=True)
def _(intraday, lab_run, lab_uni, mark_all, mark_uni, mparams, recon_email, sessions):
    _lab_o = lab_run.outcomes.select(KEY + [pl.col("outcome").alias("lab_outcome")])
    _lab_t = lab_run.trades.select(KEY + [pl.col("entry_ts").alias("lab_entry"), pl.col("exit_ts").alias("lab_exit"), pl.col("net_bps").alias("lab_bps")])
    _lu = lab_uni.select(KEY + [pl.col("screen").alias("lab_screen"), pl.col("gap_atr").alias("alpaca_gap"), "day_open", "prev_close", "atr14"])
    _mu = mark_uni.select(KEY + [pl.col("screen").alias("mark_screen")])
    _m = (mark_all.select(KEY + [pl.col("outcome").alias("mark_outcome"), pl.col("gap_atr_ref").alias("mark_gap"), "open_source",
                                  pl.col("limit_px").alias("mark_limit"), pl.col("entry_ts").alias("mark_entry"), pl.col("exit_ts").alias("mark_exit"),
                                  pl.col("exit_reason").alias("mark_exit_reason"), pl.col("net_bps").alias("mark_bps")])
          if mark_all.height else pl.DataFrame(schema={"symbol": pl.Utf8, "trade_date": pl.Date}))
    _bars = intraday.join(recon_email.select(KEY), on=KEY, how="semi").group_by(KEY).agg(pl.len().alias("n_1m_bars"))
    _ses = sessions.select(KEY + ["official_open", "official_open_how"]) if sessions is not None else None
    r = (recon_email.join(_lu, on=KEY, how="left").join(_mu, on=KEY, how="left").join(_lab_o, on=KEY, how="left")
         .join(_lab_t, on=KEY, how="left").join(_m, on=KEY, how="left").join(_bars, on=KEY, how="left"))
    if _ses is not None:
        r = r.join(_ses, on=KEY, how="left")
    else:
        r = r.with_columns(pl.lit(None, pl.Float64).alias("official_open"), pl.lit(None, pl.Utf8).alias("official_open_how"))
    r = r.with_columns(((pl.col("official_open") - pl.col("prev_close")) / pl.col("atr14")).alias("official_gap"))

    def _explain(x):
        out = []
        if x["lab_bps"] is None:
            if x["lab_screen"] not in (None, "ok"):
                out.append(f"lab excluded by its {x['lab_screen']} screen")
            elif x["n_1m_bars"] is None:
                out.append("no 1-minute bars cached")
            elif x["lab_outcome"]:
                out.append(f"lab: {x['lab_outcome']}")
        if x["mark_bps"] is not None and x["email_mark_bps"] is None and x["open_source"] != "official" and x["email_official_gap"] is not None:
            out.append(f"Mark: the Alpaca open puts the gap at {x['mark_gap']:+.3f} ATR; Mark's official gap is {x['email_official_gap']:+.3f}, "
                       "outside the band. Pull the tick cache to use official opens")
        if x["mark_bps"] is None:
            g = x["official_gap"] if x["official_gap"] is not None else x["mark_gap"] if x["mark_gap"] is not None else x["alpaca_gap"]
            if g is not None and not (mparams.gap_min <= g <= mparams.gap_max):
                out.append(f"Mark: gap {g:+.3f} ATR outside {mparams.gap_min}–{mparams.gap_max}")
            elif x["mark_screen"] not in (None, "ok"):
                out.append(f"Mark: excluded by {x['mark_screen']} screen")
            elif x["mark_outcome"] == "no_fill":
                out.append(f"Mark: limit {x['mark_limit']:.2f} not reached before 10:00")
            elif x["mark_outcome"]:
                out.append(f"Mark: {x['mark_outcome']}")
            elif x["n_1m_bars"] is None:
                out.append("Mark: no bars cached")
        return "; ".join(out) or "both reproduced"

    def _agree(ours, theirs):
        if theirs is None and ours is None:
            return "✓ both no fill"
        if theirs is None or ours is None:
            return "✗ fill differs"
        d = ours - theirs
        return f"✓ within {abs(d):.0f} bps" if abs(d) <= 60 else f"≈ {d:+.0f} bps off" if np.sign(ours) == np.sign(theirs) else f"✗ {d:+.0f} bps off"

    recon = r.with_columns(
        pl.Series("why", [_explain(x) for x in r.iter_rows(named=True)]),
        pl.Series("lab_vs_email", [_agree(x["lab_bps"], x["email_lab_bps"]) for x in r.iter_rows(named=True)]),
        pl.Series("mark_vs_email", [_agree(x["mark_bps"], x["email_mark_bps"]) for x in r.iter_rows(named=True)]),
    )
    return (recon,)


@app.cell(hide_code=True)
def _(bar_src, recon):
    _t = recon.select([
        "symbol", "trade_date", "email_status",
        pl.col("email_lab_bps").alias("email: lab"), pl.col("lab_bps").round(0).alias("ours: lab"), "lab_vs_email",
        pl.col("email_mark_bps").alias("email: Mark"), pl.col("mark_bps").round(0).alias("ours: Mark"), "mark_vs_email",
        pl.col("official_gap").round(3),
    ])
    recon_table = mo.ui.table(_t, selection="single", page_size=12, max_height=470, show_column_summaries=False, show_download=True)
    _n_lab = recon.filter(pl.col("lab_vs_email").str.starts_with("✓")).height
    _n_m = recon.filter(pl.col("mark_vs_email").str.starts_with("✓")).height
    mo.vstack([
        mo.md("## 4 · Reconciliation: the 12 stock-days in Mark's email"),
        mo.hstack([
            card("Lab version reproduced", f"{_n_lab} / 12", "vs the lab figures Codex quoted", BLUE),
            card("Mark's version reproduced", f"{_n_m} / 12", f"on {'30-second' if bar_src.value == 30 else '1-minute'} bars", AMBER),
            card("Official opens available", f"{recon['official_open'].drop_nulls().len()} / 12", "from the tick cache", TEAL),
        ], justify="start", gap=0.6),
        mo.accordion({"Why each row matches or not (notes from the email)": mo.ui.table(
            recon.select("symbol", "trade_date", "why", "mark_exit_reason", pl.col("alpaca_gap").round(3), pl.col("official_gap").round(3), "email_finding"),
            selection=None, show_column_summaries=False, page_size=12)}),
    ])
    return (recon_table,)


@app.cell(hide_code=True)
def _(make_replay, recon_table):
    _v = recon_table.value
    _sym, _d = (_v.row(0, named=True)["symbol"], _v.row(0, named=True)["trade_date"]) if _v is not None and len(_v) else ("POWL", date(2026, 2, 4))
    mo.hstack([mo.vstack([mo.md("<small style='color:#8fa39b'>Pick a row to replay it on the right. Codex's notes per row are in "
                                "`mark_email_reconciliation.csv`.</small>"), recon_table]),
               mo.vstack([mo.md(f"**Replay · {_sym} {_d}**"), make_replay(_sym, _d, 470)])], widths=[1.1, 1.2], align="start", gap=0.8)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5 · What is still needed, and the assumptions in this build

    * **Official opens, premarket and 30-second bars.** Alpaca has no 30-second bars, so `spike_lab.alpaca_ticks` pulls SIP
      trades 04:00–10:31 ET per symbol-day and aggregates them. `--set recon` covers the 12 stock-days above in a few minutes.
      `--set candidates` covers about 3,500 candidate symbol-days. It resumes where it stopped, so it can run overnight.
    * **Earnings inputs.** The veto's EPS-beat and guidance conditions need the release, the pre-release consensus and the
      prior and new full-year guidance. Nothing free in the workbench has consensus, so these come from research
      (Mark's earnings ledger, or the worksheet button in section 1). Until a setup is researched its status is `not researched`
      and it is never vetoed.
    * **Assumptions** (all are controls above or params in `mark_rules.py`): limit = +5% trigger level (fits AEHR's \$103.95);
      the green bar must come after the favourable-move bar; cover at the next bar's open; the stop is checked before the exit
      inside a bar; a fill by touching the limit doesn't count that bar's low toward the favourable move. Codex's table uses the
      entry price as the return denominator for its fixed-20-minute comparisons; Mark's own replay uses the cover price.
    * **Not here yet** (from the email, for a follow-up): the early-warning A / A-or-B half-cover test and the \$500K portfolio replay.
      Codex measured both on Mark's ledger: half-cover on A cut tail losses 17 → 2 but cost 2.97 bps per armed setup.
    """)
    return


@app.cell(hide_code=True)
def _():
    import json as _json
    from spike_lab import edge_lab as E

    _EDGE = ROOT / "data" / "edge"
    _REP = ROOT / "docs" / "trading" / "reports"
    edge_ready = (_EDGE / "ledgers.parquet").exists() and (_REP / "2026-12-03-edge-experiments.json").exists()
    edge_led = pl.read_parquet(_EDGE / "ledgers.parquet") if edge_ready else pl.DataFrame()
    edge_res = _json.loads((_REP / "2026-12-03-edge-experiments.json").read_text()) if edge_ready else {}
    _js = _REP / "2026-12-03-jev-shadow.json"
    jev_res = _json.loads(_js.read_text()) if _js.exists() else {}
    edge_e5e7 = pl.read_parquet(_EDGE / "e5_e7.parquet") if (_EDGE / "e5_e7.parquet").exists() else pl.DataFrame()
    jev_d2 = pl.read_parquet(_EDGE / "jev_d2.parquet") if (_EDGE / "jev_d2.parquet").exists() else pl.DataFrame()
    mo.vstack([
        mo.md(r"""
        ## 6 · Edge experiments: where each version wins, and what a skip rule is worth

        **Tune** 2025-07-01 → 2026-06-30 · **Holdout** 2026-07-01 → 2026-11-23 (scored once, frozen rules).
        The ledgers here are the frozen defaults: lab on 1-minute bars, Mark on 30-second bars with official opens, and the as-traded \$50/\$25 price screen.
        Every number is labelled *tune* or *holdout*. Skipped and unfilled setups count as 0 bps.
        Rankers are compared at the **same skip rate**. The schema and leakage checklist are in `docs/trading/research/2026-12-03-jev-and-models-decision-schema.md`.
        To refresh after a data change: `PYTHONPATH=src uv run python scripts/edge_experiments.py`, then `scripts/jev_shadow.py`.
        """),
        mo.callout(mo.md("Edge results are missing. Run `PYTHONPATH=src uv run python scripts/edge_experiments.py`."), kind="warn") if not edge_ready else mo.md(""),
    ])
    return E, edge_e5e7, edge_led, edge_ready, edge_res, jev_d2, jev_res


@app.cell(hide_code=True)
def _(edge_ready):
    edge_version = mo.ui.radio(options={"Mark (30 s)": "mark", "Lab (1 min)": "lab"}, value="Mark (30 s)", label="Version", inline=True)
    edge_rate = mo.ui.radio(options={"10%": 0.1, "20%": 0.2, "30%": 0.3}, value="20%", label="Skip rate", inline=True)
    edge_dim = mo.ui.dropdown(options={"SPY trend (20-day)": "r_spy_trend", "SPY yesterday": "r_spy_prev", "SPY volatility (ATR tercile)": "r_vol",
                                       "Gap size (tercile)": "r_gap", "Premarket strength": "r_pm", "Liquidity tier": "r_tier", "Month": "r_month"},
                              value="SPY volatility (ATR tercile)", label="Regime")
    mo.hstack([edge_version, edge_rate, edge_dim], justify="start", gap=2) if edge_ready else mo.md("")
    return edge_dim, edge_rate, edge_version


@app.cell(hide_code=True)
def _(edge_rate, edge_ready, edge_res, edge_version, jev_res):
    mo.stop(not edge_ready)
    _v, _r = edge_version.value, edge_rate.value
    _rows = [x for x in edge_res[f"{_v}_compare"] if abs(x["rate"] - _r) < 1e-9]
    _rows += [x for x in (jev_res.get("d2_compare", {}).get(_v, [])) if abs(x["rate"] - _r) < 1e-9 and x["ranker"].startswith("Jev")]
    _cmp = pl.DataFrame(_rows, infer_schema_length=None).filter(pl.col("view") != "frozen threshold" if False else pl.lit(True))
    _base = {p: edge_res[f"{_v}_baseline"][p]["net_bps_per_armed"] for p in ("tune", "holdout")}
    _plot = _cmp.filter(pl.col("view").is_in(["frozen threshold", "expected"]) & ((pl.col("period") == "tune") | (pl.col("view") == "expected")) |
                        ((pl.col("period") == "holdout") & (pl.col("view") == "same rate (rank)"))).with_columns(
        pl.concat_str([pl.col("period"), pl.when(pl.col("view") == "same rate (rank)").then(pl.lit(" (same rate)")).otherwise(pl.lit(""))]).alias("bar"))
    _ch = alt.Chart(_plot).mark_bar().encode(
        y=alt.Y("ranker:N", title=None, sort="-x"), x=alt.X("net_bps_per_armed:Q", title="net bps per armed setup (skip = 0)"),
        yOffset="bar:N", color=alt.Color("bar:N", scale=alt.Scale(range=[TEAL, AMBER]), title=None),
        tooltip=["ranker", "bar", "net_bps_per_armed", "skip_rate", "tails_avoided", "profit_given_up_bps", "pf"],
    ).properties(width="container", height=300)
    _rule = alt.Chart(pl.DataFrame({"x": [_base["tune"], _base["holdout"]], "p": ["tune baseline", "holdout baseline"]})).mark_rule(strokeDash=[4, 3]).encode(
        x="x:Q", color=alt.Color("p:N", scale=alt.Scale(range=[TEAL, AMBER]), legend=None), tooltip=["p", "x"])
    _tbl = _cmp.select("ranker", "period", "view", "skip_rate", "net_bps_per_armed", "tails_avoided", "profit_given_up_bps", "loss_avoided_bps", "pf", "win_rate").sort("ranker", "period")
    mo.vstack([
        mo.md(f"### Skip rules at the same rate ({_r:.0%}) · {'Mark' if _v == 'mark' else 'lab'} version "
              f"<small style='color:#8fa39b'>baseline {_base['tune']:+.2f} bps (tune) · {_base['holdout']:+.2f} bps (holdout)</small>"),
        mo.ui.altair_chart(_ch + _rule, chart_selection=False, legend_selection=False),
        mo.accordion({"Every row (tune, holdout with the frozen threshold, holdout at the same rate by rank, random expectation)": mo.ui.table(_tbl, page_size=30, selection=None)}),
        mo.md("<small>Rankers: **E1** distance from the high (close to the high = skip). **E2** premarket tape: premarket \\$ volume, premarket % vs prior close and gap, standardized and signed on tune. "
              "**E8** speed × pace (fast = +5% in under 10 min; heavy = volume pace above the tune median). **E4** kNN on the open-to-confirmation path shape. "
              "**LightGBM** on 12 numbers known at confirmation, with out-of-fold scores on tune. **Jev D2** is the shadow risk score from Jev's continuation and squeeze answers.</small>"),
    ])
    return


@app.cell(hide_code=True)
def _(E, edge_dim, edge_led, edge_ready):
    mo.stop(not edge_ready)
    _d = edge_dim.value
    _g = edge_led.group_by(["version", "period", _d]).agg(pl.col("net_bps").fill_null(0).mean().round(1).alias("bps"), pl.len().alias("n"),
                                                          (pl.col("net_bps") <= E.TAIL_BPS).sum().alias("tails"))
    _flip = (edge_led.filter(pl.col("filled")).group_by(["version", "period", _d])
             .agg((-pl.col("gross_bps") - 2 * E.COST_BPS).mean().round(1).alias("bps"), pl.len().alias("n"),
                  ((-pl.col("gross_bps") - 2 * E.COST_BPS) <= E.TAIL_BPS).sum().alias("tails"))
             .with_columns(pl.concat_str([pl.lit("flip long ("), pl.col("version"), pl.lit(")")]).alias("version")))
    edge_heat_src = pl.concat([_g, _flip], how="vertical_relaxed").with_columns(
        pl.concat_str([pl.col("version"), pl.lit(" · "), pl.col("period")]).alias("col"), pl.col(_d).cast(pl.Utf8).alias("cell"))
    _order = ["mark · tune", "mark · holdout", "lab · tune", "lab · holdout", "flip long (mark) · tune", "flip long (mark) · holdout",
              "flip long (lab) · tune", "flip long (lab) · holdout"]
    _xs = [x for x in _order if x in set(edge_heat_src["col"].to_list())]
    _ys = sorted(edge_heat_src["cell"].unique().to_list())
    edge_heat = mo.ui.anywidget(Heatmap(
        xs=_xs, ys=_ys, title="Net bps per armed setup, by pre-open regime",
        x_title="columns: version · period (flip long = the same fills taken long, 2× cost)", y_title=edge_dim.selected_key,
        cells=[{"x": r["col"], "y": r["cell"], "v": r["bps"], "n": r["n"], "tails": r["tails"]} for r in edge_heat_src.iter_rows(named=True)],
        units="bps/armed", limit=60.0))
    edge_cell_pick = mo.ui.multiselect(options=_ys, label="or pick rows")
    return edge_cell_pick, edge_heat, edge_heat_src


@app.cell(hide_code=True)
def _(E, edge_cell_pick, edge_dim, edge_heat, edge_led, edge_ready, edge_version):
    mo.stop(not edge_ready)
    _d = edge_dim.value
    _keys = list((edge_heat.value or {}).get("selected") or [])
    _conds = []
    _flip_sel = False
    for _k in _keys:
        _col, _cell = _k.split("|", 1)
        _vp, _per = _col.rsplit(" · ", 1)
        _flip_sel |= _vp.startswith("flip long")
        _ver = _vp.replace("flip long (", "").rstrip(")")
        _conds.append((pl.col("version") == _ver) & (pl.col("period") == _per) & (pl.col(_d).cast(pl.Utf8) == _cell))
    for _cell in edge_cell_pick.value:
        _conds.append((pl.col("version") == edge_version.value) & (pl.col(_d).cast(pl.Utf8) == _cell))
    _all = edge_led.filter(pl.col("version") == edge_version.value) if not _conds else edge_led
    edge_sel = edge_led.filter(pl.any_horizontal(_conds)) if _conds else _all
    _groups = []
    for _v, _c in (("mark", AMBER), ("lab", BLUE)):
        _x = edge_sel.filter(pl.col("version") == _v)
        if _x.height:
            _groups.append((f"{'Mark' if _v == 'mark' else 'Lab'}", _c, _x["net_bps"]))
            if _flip_sel:
                _groups.append((f"flip long ({_v})", PURPLE, _x.select(pl.when(pl.col("filled")).then(-pl.col("gross_bps") - 2 * E.COST_BPS))["gross_bps"] if False
                                else _x.select(pl.when(pl.col("filled")).then(-pl.col("gross_bps") - 2 * E.COST_BPS).alias("f"))["f"]))
    _what = "setups" + (f" in {len(_keys) + len(edge_cell_pick.value)} selected cell(s)" if _conds else f" ({edge_version.value}, all regimes)")
    edge_readout = readout(_groups, edge_sel.height if _conds else 0, edge_led.filter(pl.col("version") == edge_version.value).height if not _conds else edge_led.height, _what,
                           ", ".join(sorted(set(f"{x.split('|')[1]} · {x.split('|')[0]}" for x in _keys)) + list(edge_cell_pick.value)) if _conds else
                           "click a heatmap cell to filter; tune and holdout are separate columns")
    edge_hist = net_hist(edge_sel.with_columns(pl.concat_str([pl.col("version"), pl.lit(" · "), pl.col("period")]).alias("vp")), "net_bps", "vp",
                         {"mark · tune": "#b9863a", "mark · holdout": AMBER, "lab · tune": "#2f548f", "lab · holdout": BLUE}, 150)
    edge_list = mo.ui.table(
        edge_sel.select("version", "symbol", "trade_date", "period", pl.col(_d).cast(pl.Utf8).alias("regime"), pl.col("net_bps").round(0).alias("net bps"),
                        pl.col("E2_score").round(2).alias("E2 risk"))
        .sort("trade_date", descending=True),
        selection="single", page_size=200, max_height=470, show_column_summaries=False)
    return edge_hist, edge_list, edge_readout


@app.cell(hide_code=True)
def _(edge_cell_pick, edge_heat, edge_heat_src, edge_hist, edge_readout, edge_ready, edge_res):
    mo.stop(not edge_ready)
    _sw = edge_res["e3_switch"]
    _pv = edge_heat_src.pivot(on="col", index="cell", values="bps").sort("cell")
    mo.vstack([
        mo.md("### E3 · Regime map <small style='color:#8fa39b'>click cells (shift adds, double-click clears) · the readout, histogram and list react</small>"),
        mo.hstack([mo.vstack([edge_heat, edge_cell_pick], gap=0.3),
                   mo.vstack([edge_readout, mo.ui.altair_chart(edge_hist, chart_selection=False),
                              mo.md(f"<small>**Switching rule frozen on tune** ({_sw['dim']}: "
                                    f"{', '.join(f'{k} → {v}' for k, v in sorted(_sw['plan'].items()))}): tune {_sw['tune_total']:+,.0f} bps vs always-Mark {_sw['always_mark_tune']:+,.0f}; "
                                    f"**holdout {_sw['holdout_total']:+,.0f} vs always-Mark {_sw['always_mark_holdout']:+,.0f}**. Didn't hold.</small>")], gap=0.4)],
                  widths=[1.5, 1], align="start", gap=0.8),
        mo.accordion({"Cell values as a table": mo.ui.table(_pv, selection=None, show_column_summaries=False),
                      "How the regimes are defined": mo.md("All labels are known before the open. SPY trend = prior close vs its 20-day mean; SPY yesterday = prior-day return sign; "
                                                          "volatility, gap and pace terciles use cut points from the tune period only; premarket strength = last eligible print 09:25–09:29:59 ≥ +3% vs the prior close.")}),
    ])
    return


@app.cell(hide_code=True)
def _(E, bars30, edge_e5e7, edge_led, edge_list, edge_ready, edge_version, intraday):
    mo.stop(not edge_ready)
    _sel = edge_list.value
    _row = _sel.row(0, named=True) if _sel is not None and len(_sel) else {**edge_led.filter(pl.col("version") == edge_version.value).sort("trade_date").row(-1, named=True)}
    _sym, _d, _ver = _row["symbol"], _row["trade_date"], _row.get("version", edge_version.value)
    _r = edge_led.filter((pl.col("version") == _ver) & (pl.col("symbol") == _sym) & (pl.col("trade_date") == _d)).row(0, named=True)

    def _chart(sym, d, r, h, title_extra="", ver=_ver):
        b = bars30.filter((pl.col("symbol") == sym) & (pl.col("trade_date") == d))
        sec = 30
        if not b.height:
            b, sec = intraday.filter((pl.col("symbol") == sym) & (pl.col("trade_date") == d)), 60
        b = b.sort("ts")
        bars = [{"time": epoch(x["ts"]), "open": x["open"], "high": x["high"], "low": x["low"], "close": x["close"], "volume": x["volume"]} for x in b.iter_rows(named=True)]
        snap = lambda ts: epoch(ts - timedelta(seconds=ts.second % sec))
        mk = []
        if r.get("arm_ts") is not None:
            mk.append({"time": snap(r["arm_ts"]), "position": "aboveBar", "color": AMBER, "shape": "circle", "text": "confirm"})
        if r.get("entry_ts") is not None:
            mk.append({"time": snap(r["entry_ts"]), "position": "aboveBar", "color": RED, "shape": "arrowDown", "text": f"short {r['entry_px']:.2f}"})
        if r.get("exit_ts") is not None:
            mk.append({"time": snap(r["exit_ts"]), "position": "belowBar", "color": TEAL, "shape": "arrowUp", "text": f"cover {r['net_bps']:+.0f}bps"})
        e = edge_e5e7.filter((pl.col("version") == ver) & (pl.col("symbol") == sym) & (pl.col("trade_date") == d))
        if e.height and e.row(0, named=True).get("long_entry_ts") is not None:
            x = e.row(0, named=True)
            mk.append({"time": snap(x["signal_ts"]), "position": "aboveBar", "color": PURPLE, "shape": "square", "text": "warning A"})
            mk.append({"time": snap(x["long_entry_ts"]), "position": "belowBar", "color": PURPLE, "shape": "arrowUp",
                       "text": f"flip long ({x['long_20m'] if x['long_20m'] is None else round(x['long_20m'])}bps/20m)"})
        mk.sort(key=lambda m: m["time"])
        return DarkReplayChart(bars=bars, markers=mk, upto=len(bars), start_at=1, height=h,
                               title=f"{sym} {d} · {sec}s{title_extra}", legend="")

    edge_vers = edge_led.filter(pl.col("version") == _ver)
    _V = E.path_vectors(edge_vers, bars30)
    edge_i = edge_vers.with_row_index("_i").filter((pl.col("symbol") == _sym) & (pl.col("trade_date") == _d))["_i"][0]
    _pred, edge_nn_idx = E.knn_predict(_V, edge_vers["net_bps"].fill_null(0.0).to_numpy(), (edge_vers["period"] == "tune").to_numpy(), k=15)
    edge_chart = _chart
    mo.hstack([
        edge_list,
        mo.vstack([mo.md(f"**Replay · {_sym} {_d}** ({_ver}, {_r['period']}) <small style='color:#8fa39b'>net {(_r['net_bps'] or 0):+.0f} bps · "
                         f"kNN forecast from tune neighbours {(_pred[edge_i] if _pred[edge_i] == _pred[edge_i] else float('nan')):+.0f} bps · pick a row on the left</small>"),
                   mo.ui.anywidget(_chart(_sym, _d, _r, 470))]),
    ], widths=[1, 1.25], align="start", gap=0.8)
    return edge_chart, edge_i, edge_nn_idx, edge_vers


@app.cell(hide_code=True)
def _(edge_chart, edge_i, edge_nn_idx, edge_vers):
    _nn = [j for j in edge_nn_idx[edge_i].tolist() if j >= 0][:6]
    _small = [mo.ui.anywidget(edge_chart(edge_vers["symbol"][j], edge_vers["trade_date"][j], edge_vers.row(j, named=True), 260,
                                         f" · {(edge_vers['net_bps'][j] or 0):+.0f}bps")) for j in _nn]
    mo.vstack([
        mo.md("**E4 · Nearest tune-period paths** (open to confirmation, ATR units, 20 points). Each title gives that setup's own result."),
        mo.hstack(_small[:3], widths="equal", gap=0.5) if _small else mo.md("_No path for this setup._"),
        mo.hstack(_small[3:6], widths="equal", gap=0.5) if len(_small) > 3 else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(edge_ready, edge_res, jev_res):
    mo.stop(not edge_ready)

    def _t(rows):
        return mo.ui.table(pl.DataFrame(rows, infer_schema_length=None), selection=None, page_size=12, show_column_summaries=False)

    _e9 = []
    for _v in ("lab", "mark"):
        for x in edge_res[f"{_v}_e9_sizing"]:
            for k in ("base", "sized_0.5_1_1.25", "skip_top_tercile"):
                _e9.append({"version": _v, "period": x["period"], "plan": k, **{kk: x[k][kk] for kk in ("net_bps_per_armed", "per_unit_capital_bps", "tails_kept", "pf")}})
    _d1 = jev_res.get("d1", {})
    mo.vstack([
        mo.md("### E5 · Flip long after warning A\n<small>Warning A: a 30-second bar within 2 min of the fill closes above the pre-entry high. "
              "Go long at the next bar's open, net of 5 bps.</small>"),
        _t([{"version": v, **x} for v in ("lab", "mark") for x in edge_res[f"{v}_e5_flip_long"]]),
        mo.md("### E7 · Entry vs exit: swap the exits\n<small>Lab entries with Mark's exit (green bar after a 0.05 ATR move, 4% stop, 20-min cap), "
              "and Mark's entries with the lab's fixed 20-minute hold. All on 30-second bars.</small>"),
        _t([{"version": f"{v} entries + {'Mark exit' if v == 'lab' else '20-min hold'}", **x} for v in ("lab", "mark") for x in edge_res[f"{v}_e7_swapped_exit"]]),
        mo.md("### E8 · Speed × pace cells (lab trades)"),
        _t(edge_res["e8_cells"]),
        mo.md("### E9 · Size by risk tercile (0.5× / 1× / 1.25×) vs skipping the riskiest tercile\n<small>The risk score is the frozen E8 speed × pace score. Tercile cut points come from tune.</small>"),
        _t(_e9),
        mo.md("### E6 · Jev in shadow mode"),
        mo.md(
            f"* **D1 pre-open news:** {jev_res.get('preopen_symbol_days_with_news', 0)} armed symbol-days have news published after the prior close and before 09:30 "
            f"(news coverage {jev_res.get('news_window', ['?', '?'])[0]} → {jev_res.get('news_window', ['?', '?'])[1]}). "
            f"Jev found an earnings release on {_d1.get('release_true', 0)}. Guidance: {_d1.get('guidance', {})}. "
            f"Both text conditions held on **{_d1.get('jev_text_conditions_true', 0)}** days, so it made **{_d1.get('shadow_vetoes', 0)} shadow vetoes**. "
            "The headlines and summaries rarely state the consensus, so Jev cannot see a +10% EPS beat. The veto still needs the researched consensus numbers.\n"
            f"* **D2 confirmation:** {jev_res.get('d2', {}).get('calls', 0)} calls, {jev_res.get('d2', {}).get('errors', 0)} errors, median {jev_res.get('d2', {}).get('median_elapsed_ms', '?')} ms. "
            f"Jev chose `{list(jev_res.get('d2', {}).get('path', {}).keys())}` for every setup. Its risk score ranks no better than random at the same skip rate (bars above).\n"
            "* Jev's documented role is post-trade cause tagging (SPEC C10). At confirmation it stays in shadow mode, and LightGBM is the numeric baseline."),
    ])
    return


if __name__ == "__main__":
    app.run()
