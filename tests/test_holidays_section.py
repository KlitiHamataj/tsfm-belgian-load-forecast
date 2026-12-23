"""README Holidays section: holiday list (names, weekend flag) and per-day WAPE from points."""

import pandas as pd

from tsbench.config import load_protocol
from tsbench.summarize import daily_wape, holiday_list


def test_holiday_list_2025():
    h = holiday_list(load_protocol())
    assert len(h) == 12
    assert int((~h.is_weekend).sum()) == 9
    names = dict(zip(h.date.astype(str), h.name))
    assert names["2025-05-01"] == "Labour Day"
    assert names["2025-06-08"] == "Whit Sunday" and names["2025-06-09"] == "Whit Monday"
    assert set(h[h.is_weekend].date.astype(str)) == {"2025-04-20", "2025-06-08", "2025-11-01"}


def test_daily_wape_uses_local_scored_day_only():
    ts = pd.date_range("2025-03-29 23:00", periods=8, freq="h", tz="UTC")
    p = pd.DataFrame({"timestamp": ts, "is_scored": [False] + [True] * 7,
                      "actual": [1000.0] * 8, "P50": [0.0] + [990.0] * 6 + [1100.0]})
    d = daily_wape(p, "Europe/Brussels")
    assert list(d.index.astype(str)) == ["2025-03-30"]  # 23:00 UTC = 00:00 CET on the 30th, but unscored
    assert abs(d.iloc[0] - (6 * 10 + 100) / 7000 * 100) < 1e-12


def test_cutoff_section_splits_at_stated_cutoff():
    from types import SimpleNamespace as NS

    from tsbench.cards import load_all_cards
    from tsbench.summarize import _cutoff_section

    cards = load_all_cards()
    days = pd.date_range("2025-01-01", "2025-12-31").strftime("%Y-%m-%d")

    def run(mid, err):
        w = pd.DataFrame({"origin_date": days, "scored_date": days, "sum_actual": 100.0,
                          "sum_abs_error": [err(d) for d in days]})
        w["window_wape"] = w.sum_abs_error / w.sum_actual * 100
        cell = NS(model_id=mid, covariate_set="full", context_days=90)
        return {"cell": cell, "card": cards[mid], "windows": w, "metrics": {"wape_pct": M_pooled(w)}}

    def M_pooled(w):
        return float(w.sum_abs_error.sum() / w.sum_actual.sum() * 100)

    # chronos-3-small (‡, cutoff 2025-01-15) is better only on the days up to its cutoff.
    t = run("chronos-3-small", lambda d: 1.0 if d <= "2025-01-15" else 3.0)
    o = run("chronos-2", lambda d: 3.0)
    md = "\n".join(_cutoff_section([t, o], load_protocol(), cards, 200, 0))
    assert "stated cutoff 2025-01-15" in md
    assert "until 2025-01-15 (15 days)" in md and "after (350 days)" in md
    row = next(line for line in md.splitlines() if line.startswith("| chronos-2"))
    assert "+0.00 [+0.00, +0.00]" in row and "0/350" in row  # equal after the cutoff


def test_cutoff_section_pairs_with_counterpart_per_cell():
    from types import SimpleNamespace as NS

    from tsbench.cards import load_all_cards
    from tsbench.summarize import _cutoff_section

    cards = load_all_cards()
    days = pd.date_range("2025-01-01", "2025-12-31").strftime("%Y-%m-%d")

    def run(mid, ctx, err):
        w = pd.DataFrame({"origin_date": days, "scored_date": days, "sum_actual": 100.0,
                          "sum_abs_error": [err(d) for d in days]})
        w["window_wape"] = w.sum_abs_error / w.sum_actual * 100
        cell = NS(model_id=mid, covariate_set="full", context_days=ctx)
        return {"cell": cell, "card": cards[mid], "windows": w,
                "metrics": {"wape_pct": float(w.sum_abs_error.sum() / w.sum_actual.sum() * 100)}}

    runs = [run("chronos-3-small", c, lambda d: 1.0 if d <= "2025-01-15" else 3.0) for c in (15, 90)]
    runs += [run("chronos-3-synth-small", c, lambda d: 3.0) for c in (15, 90)]
    md = "\n".join(_cutoff_section(runs, load_protocol(), cards, 200, 0))
    assert "### chronos-3-small vs chronos-3-synth-small, every context" in md
    rows = [line for line in md.splitlines() if line.startswith("| full ")]
    assert len(rows) == 2
    for row in rows:  # better on the 15 days up to the cutoff only; equal after it
        assert "15/365" in row and "+0.00 [+0.00, +0.00]" in row and "0/350" in row
