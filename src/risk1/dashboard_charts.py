"""Interactive Altair charts for the dashboard (zoom/pan with the mouse wheel and drag, hover for values).

Altair ships with Streamlit, so it is not a separate requirement. Charts use one y-axis each, the validated
two-colour palette (blue #257de0, orange #f47230) and neutral greys, matching the static report figures.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

# Two-series charts of ten years of daily data are ~5,000 rows, Altair's default cap; lift it explicitly.
alt.data_transformers.disable_max_rows()

BLUE, ORANGE, INK, GREY, LIGHT = "#257de0", "#f47230", "#191919", "#8a8a8a", "#9cc3ef"
ZONE_COLORS = {"Green 0-4": "#cfead3", "Yellow 5-9": "#fbe7b5", "Red 10+": "#f6c9c9"}
H = 300


def _long(df: pd.DataFrame, cols: dict[str, str], value_name: str = "value") -> pd.DataFrame:
    """Wide date-indexed frame -> long format with a 'series' column (renamed via `cols`)."""
    out = df[list(cols)].rename(columns=cols).reset_index()
    out = out.rename(columns={out.columns[0]: "date"})
    return out.melt("date", var_name="series", value_name=value_name).dropna()


def lines(df: pd.DataFrame, cols: dict[str, str], y_title: str, colors: list[str] | None = None,
          fmt: str = ".2f", height: int = H, log_y: bool = False) -> alt.Chart:
    """Multi-series time line chart, x-zoomable, with a hover tooltip."""
    data = _long(df, cols)
    names = list(cols.values())
    rng = (colors or [BLUE, ORANGE, GREY, INK])[: len(names)]
    y = alt.Y("value:Q", title=y_title, scale=alt.Scale(type="log") if log_y else alt.Scale(zero=False))
    return (alt.Chart(data).mark_line(strokeWidth=1.6)
            .encode(x=alt.X("date:T", title=None), y=y,
                    color=alt.Color("series:N", scale=alt.Scale(domain=names, range=rng),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("series:N", title="Series"),
                             alt.Tooltip("value:Q", title=y_title, format=fmt)])
            .properties(height=height).interactive(bind_y=False))


def backtest_chart(ex: pd.DataFrame, var_label: str) -> alt.LayerChart:
    """Realised loss (light), VaR forecast (dark line) and exceptions (orange dots)."""
    d = ex.reset_index().rename(columns={ex.index.name or "index": "date"})
    base = alt.Chart(d).encode(x=alt.X("date:T", title=None))
    loss = base.mark_line(color=LIGHT, strokeWidth=0.8).encode(
        y=alt.Y("loss_pct:Q", title="One-day loss (%)"),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("loss_pct:Q", title="Loss %", format=".2f"),
                 alt.Tooltip("var_pct:Q", title=f"{var_label} %", format=".2f")])
    var = base.mark_line(color=INK, strokeWidth=1.3).encode(y="var_pct:Q")
    exc = (alt.Chart(d[d["exception"]]).mark_circle(color=ORANGE, size=45, opacity=1)
           .encode(x="date:T", y="loss_pct:Q",
                   tooltip=[alt.Tooltip("date:T", title="Exception on"),
                            alt.Tooltip("loss_pct:Q", title="Loss %", format=".2f"),
                            alt.Tooltip("var_pct:Q", title="VaR forecast %", format=".2f"),
                            alt.Tooltip("es_pct:Q", title="ES forecast %", format=".2f")]))
    return alt.layer(loss, var, exc).properties(height=340).interactive(bind_y=False)


def traffic_light_chart(roll: pd.DataFrame, bounds: tuple[int, int]) -> alt.LayerChart:
    """Trailing-250-day exception count over coloured Basel zones."""
    g, y = bounds
    top = max(16, int(roll["exceptions"].max()) + 2)
    bands = pd.DataFrame({"y0": [-0.5, g + 0.5, y + 0.5], "y1": [g + 0.5, y + 0.5, top],
                          "zone": list(ZONE_COLORS)})
    band = alt.Chart(bands).mark_rect(opacity=0.7).encode(
        y=alt.Y("y0:Q", title="99% exceptions in last 250 days", scale=alt.Scale(domain=[-0.5, top])), y2="y1:Q",
        color=alt.Color("zone:N", scale=alt.Scale(domain=list(ZONE_COLORS), range=list(ZONE_COLORS.values())),
                        legend=alt.Legend(orient="top", title="Basel zone")))
    d = roll.reset_index().rename(columns={roll.index.name or "index": "date"})
    step = alt.Chart(d).mark_line(interpolate="step-after", color=INK, strokeWidth=1.4).encode(
        x=alt.X("date:T", title=None), y="exceptions:Q",
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("exceptions:Q", title="Exceptions"),
                 alt.Tooltip("zone:N", title="Zone")])
    return alt.layer(band, step).properties(height=280)


def dot_compare(df: pd.DataFrame, height: int = 230) -> alt.LayerChart:
    """VaR and ES per method: two dots joined by a grey bar. df: method, VaR, ES (percent)."""
    long = df.melt("method", value_vars=["VaR", "ES"], var_name="measure", value_name="pct")
    bar = alt.Chart(df).mark_rule(color="#e0e0e0", strokeWidth=6).encode(
        y=alt.Y("method:N", title=None, sort=list(df["method"])), x=alt.X("VaR:Q", title="Loss (% of value)"), x2="ES:Q")
    dots = alt.Chart(long).mark_circle(size=120, opacity=1).encode(
        y=alt.Y("method:N", sort=list(df["method"])), x="pct:Q",
        color=alt.Color("measure:N", scale=alt.Scale(domain=["VaR", "ES"], range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("measure:N", title="Measure"),
                 alt.Tooltip("pct:Q", title="% of value", format=".2f")])
    return alt.layer(bar, dots).properties(height=height)


def histogram_chart(hist: pd.DataFrame, curves: pd.DataFrame) -> alt.LayerChart:
    bars = alt.Chart(hist).mark_bar(color=LIGHT).encode(
        x=alt.X("return_pct:Q", title="Daily log return (%)", bin=False), y=alt.Y("density:Q", title="Density"),
        tooltip=[alt.Tooltip("return_pct:Q", title="Return %", format=".2f"),
                 alt.Tooltip("density:Q", title="Density", format=".2f")])
    names = list(curves["curve"].unique())
    fit = alt.Chart(curves).mark_line(strokeWidth=2).encode(
        x="return_pct:Q", y="density:Q",
        color=alt.Color("curve:N", scale=alt.Scale(domain=names, range=[ORANGE, INK]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("curve:N", scale=alt.Scale(domain=names, range=[[6, 3], [1, 0]]), legend=None))
    return alt.layer(bars, fit).properties(height=H).interactive()


def qq_chart(qq: pd.DataFrame) -> alt.LayerChart:
    lim = float(max(qq.abs().max()))
    pts = alt.Chart(qq).mark_circle(size=12, color=BLUE, opacity=0.7).encode(
        x=alt.X("normal_quantile:Q", title="Normal quantile", scale=alt.Scale(domain=[-lim, lim])),
        y=alt.Y("standardised_return:Q", title="Standardised return", scale=alt.Scale(domain=[-lim, lim])),
        tooltip=[alt.Tooltip("normal_quantile:Q", format=".2f"), alt.Tooltip("standardised_return:Q", format=".2f")])
    line = alt.Chart(pd.DataFrame({"x": [-lim, lim], "y": [-lim, lim]})).mark_line(
        color=INK, strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
    return alt.layer(line, pts).properties(height=H)


def acf_chart(tab: pd.DataFrame, col: str) -> alt.LayerChart:
    band = tab["band"].iloc[0]
    rect = alt.Chart(pd.DataFrame({"y0": [-band], "y1": [band]})).mark_rect(color="#e7e7e7").encode(
        y=alt.Y("y0:Q", title="Autocorrelation"), y2="y1:Q")
    bars = alt.Chart(tab).mark_bar(color=BLUE, size=10).encode(
        x=alt.X("lag:O", title="Lag (trading days)"), y=f"{col}:Q",
        tooltip=[alt.Tooltip("lag:O", title="Lag"), alt.Tooltip(f"{col}:Q", title="Autocorrelation", format=".3f")])
    return alt.layer(rect, bars).properties(height=240)


def decay_chart(path: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(path).encode(x=alt.X("days_ahead:Q", title="Trading days ahead"))
    v = base.mark_line(color=BLUE, strokeWidth=2).encode(
        y=alt.Y("expected_vol_ann_pct:Q", title="Expected annualised vol (%)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("days_ahead:Q", title="Day"), alt.Tooltip("expected_vol_ann_pct:Q", title="Vol %", format=".2f")])
    lr = base.mark_line(color=GREY, strokeDash=[5, 4]).encode(y="long_run_vol_ann_pct:Q")
    return alt.layer(lr, v).properties(height=260)


def limit_chart(series: pd.DataFrame, limit_pct: float, warn_pct: float) -> alt.LayerChart:
    d = series.reset_index().rename(columns={series.index.name or "index": "date"})
    line = alt.Chart(d).mark_line(color=BLUE, strokeWidth=1.2).encode(
        x=alt.X("date:T", title=None), y=alt.Y("calibrated_var_pct:Q", title="Calibrated 99% VaR (% of value)"),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("calibrated_var_pct:Q", title="VaR %", format=".2f")])
    rules = pd.DataFrame({"y": [limit_pct, warn_pct], "label": ["Limit", "Early warning"]})
    r = alt.Chart(rules).mark_rule(strokeWidth=1.5).encode(
        y="y:Q", color=alt.Color("label:N", scale=alt.Scale(domain=["Limit", "Early warning"], range=[ORANGE, GREY]),
                                 legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("label:N", scale=alt.Scale(domain=["Limit", "Early warning"], range=[[1, 0], [5, 4]]),
                                  legend=None),
        tooltip=[alt.Tooltip("label:N"), alt.Tooltip("y:Q", title="% of value", format=".2f")])
    return alt.layer(line, r).properties(height=300).interactive(bind_y=False)


def step_chart(df: pd.DataFrame, col: str, title: str) -> alt.Chart:
    d = df.reset_index().rename(columns={df.index.name or "index": "date"})
    return (alt.Chart(d).mark_line(interpolate="step-after", color=INK).encode(
        x=alt.X("date:T", title=None), y=alt.Y(f"{col}:Q", title=title, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip(f"{col}:Q", title=title, format=".2f")])
        .properties(height=200).interactive(bind_y=False))


def prob_chart(df: pd.DataFrame, cols: dict[str, str]) -> alt.Chart:
    data = _long(df, cols)
    names = list(cols.values())
    return (alt.Chart(data).mark_line(strokeWidth=1.1).encode(
        x=alt.X("date:T", title=None), y=alt.Y("value:Q", title="P(stressed state)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("series:N", scale=alt.Scale(domain=names, range=[INK, ORANGE][: len(names)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("series:N"), alt.Tooltip("value:Q", format=".3f")])
        .properties(height=220).interactive(bind_y=False))
