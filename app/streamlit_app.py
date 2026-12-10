"""Project 1 risk dashboard (Streamlit).

Run:  make dashboard      (= streamlit run app/streamlit_app.py)

Reads the outputs written by `make run` (the `reports/` folder); it never touches raw data or the database,
so it also runs on Streamlit Community Cloud. Every interactive "what-if" recomputes with the project's own
tested functions. All figures are risk-management inputs, not investment advice.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    sys.exit("streamlit is not installed: pip install -r requirements.txt")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from risk1 import dashboard_charts as ch  # noqa: E402
from risk1.dashboard_data import (GLOSSARY, METHOD_INFO, METHODS, DashboardDataError, acf_table,  # noqa: E402
                                  drawdown_series, exceptions_by_year, exceptions_frame, full_var_table,
                                  garch_decay_path, histogram_with_fits, index_level, inr_table, kupiec_explain,
                                  limit_what_if, load_dashboard_data, qq_data, regime_what_if, rolling_exceptions,
                                  tail_frequency, zone_bounds)

st.set_page_config(page_title="NIFTY Bank market risk", layout="wide")


# ======================================================================= helpers
@st.cache_data(show_spinner="Loading results...")
def _load(path: str) -> dict:
    return load_dashboard_data(Path(path))


@st.cache_data(show_spinner=False)
def _hist(r: pd.Series):
    return histogram_with_fits(r)


@st.cache_data(show_spinner=False)
def _qq(r: pd.Series) -> pd.DataFrame:
    return qq_data(r)


@st.cache_data(show_spinner=False)
def _acf(r: pd.Series) -> pd.DataFrame:
    return acf_table(r)


@st.cache_data(show_spinner=False)
def _tails(r: pd.Series) -> pd.DataFrame:
    return tail_frequency(r)


def _stretch(fn, *args, **kwargs):
    """Call a Streamlit element full-width, on both newer (width='stretch') and older (use_container_width) APIs."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:  # noqa: BLE001 - older Streamlit rejects width='stretch'
        return fn(*args, use_container_width=True, **kwargs)


def show_chart(build, fallback: pd.DataFrame | None = None) -> None:
    """Render an Altair chart; if anything goes wrong show a plain fallback chart instead of crashing."""
    try:
        _stretch(st.altair_chart, build())
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Interactive chart unavailable ({type(exc).__name__}: {exc}). Showing a simple version.")
        if fallback is not None:
            st.line_chart(fallback)


def show_table(df: pd.DataFrame, download_name: str | None = None, **kwargs) -> None:
    _stretch(st.dataframe, df, hide_index=kwargs.pop("hide_index", True), **kwargs)
    if download_name:
        st.download_button("Download this table (CSV)", df.to_csv(index=False).encode(), file_name=download_name,
                           mime="text/csv", key=f"dl_{download_name}")


def explain(title: str, body: str, formulas: list[str] | None = None, expanded: bool = False) -> None:
    """A collapsible 'what is this / how it works' note, shown only when explanations are switched on."""
    if not SHOW_HELP:
        return
    with st.expander(f"ℹ️ {title}", expanded=expanded):
        st.markdown(body)
        for f in formulas or []:
            st.latex(f)


def inr(x: float) -> str:
    return f"₹{x:,.0f}"


def pct(x: float, nd: int = 2) -> str:
    return f"{x * 100:.{nd}f}%"


def in_period(df: pd.DataFrame | pd.Series):
    return df.loc[(df.index >= pd.Timestamp(PERIOD[0])) & (df.index <= pd.Timestamp(PERIOD[1]))]


# ======================================================================= data
try:
    D = _load(str(ROOT / "reports"))
except DashboardDataError as exc:
    st.error(f"{exc} Run `make run` first, then reload this page.")
    st.stop()

L = D["labels"]
EV = D["evaluation"]
BT = D["backtest"]
M = D["models"]
LIM = D["limits"]
REC = D["recommended"]
BANK = D["returns"]["NSEBANK"]

# ======================================================================= sidebar
with st.sidebar:
    st.header("Controls")
    VALUE = st.number_input("Portfolio value (INR)", min_value=0.0, value=10_000_000.0, step=1_000_000.0,
                            format="%.0f", help="Market value of the bank-stock portfolio. Every rupee figure scales with it.")
    CONF = st.radio("Confidence level", [0.99, 0.95], format_func=lambda a: f"{a:.0%}", horizontal=True,
                    help="99% describes a 1-in-100 bad day, 95% a 1-in-20 bad day.")
    METHOD = st.selectbox("Model to inspect", METHODS, index=METHODS.index(REC),
                          format_func=lambda m: L[m] + ("  (recommended)" if m == REC else ""),
                          help="Used in the Backtest tab and highlighted elsewhere.")
    st.caption(METHOD_INFO[METHOD][1])
    dmin, dmax = BANK.index.min().date(), BANK.index.max().date()
    PERIOD = st.slider("Chart period", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="YYYY-MM",
                       help="Zoom every time-series chart to this period. You can also drag or scroll inside a chart.")
    SHOW_HELP = st.toggle("Show explanations", value=True, help="Switch off to see only numbers and charts.")
    st.divider()
    st.caption(f"Data through **{D['last_date']}** · {D['data_status']}.")
    st.caption("**Risk-management input, not investment advice.**")

# ======================================================================= header
st.title("NIFTY Bank portfolio — one-day market risk")
st.caption("How much could a bank-stock portfolio lose in one day, which model measures that best, and what "
           "daily limit follows? Charts are interactive: hover for values, scroll to zoom, drag to pan, double-click to reset.")

tabs = st.tabs(["Overview", "Returns & tails", "VaR & ES", "Volatility (GARCH)", "Regimes", "Backtest",
                "Risk limit", "Data & methods", "Glossary"])

# ======================================================================= 1. overview
with tabs[0]:
    zone_now = EV[(EV.method == REC) & (EV.conf == 0.99)].iloc[0]
    status = LIM["status"]
    c = st.columns(5)
    c[0].metric("Calibrated 99% VaR today", inr(LIM["current_calibrated_var_simple"] * VALUE),
                pct(LIM["current_calibrated_var_simple"]) + " of value", delta_color="off",
                help="Recommended model's next-day 99% VaR, multiplied by the calibration factor k.")
    c[1].metric("Daily VaR limit", inr(LIM["limit_simple"] * VALUE), pct(LIM["limit_simple"]) + " of value",
                delta_color="off")
    c[2].metric("Limit utilisation", pct(LIM["utilisation"], 0), status, delta_color="off",
                help="Below 80%: OK. 80-100%: WARNING. 100% or more: BREACH.")
    c[3].metric("Recommended model", L[REC], f"k = {LIM['calibration']['k']:.2f}", delta_color="off")
    c[4].metric("Basel zone (last 250 days)", str(zone_now.zone_now).title(),
                f"{int(zone_now.exceptions_last250)} exceptions", delta_color="off")
    st.progress(min(float(LIM["utilisation"]), 1.0), text=f"Limit used: {pct(LIM['utilisation'], 0)} — status {status}")

    v99 = LIM["current_calibrated_var_simple"] * VALUE
    st.markdown(
        f"**In plain words:** for a portfolio worth **{inr(VALUE)}**, the recommended model says a one-day loss "
        f"larger than **{inr(v99)}** should happen on only about **1 trading day in 100**. The risk limit is "
        f"**{inr(LIM['limit_simple'] * VALUE)}**, so today **{pct(LIM['utilisation'], 0)}** of it is used "
        f"(status **{status}**). If a day worse than the limit did happen, the average loss on such days is "
        f"estimated at **{inr(LIM['es_at_limit_simple'] * VALUE)}**.")
    if D["backtest_summary"]["recommendation"]["fallback"]:
        st.info("No model passed every backtest check. The recommended model is the most robust of the five, "
                "and the multiplier k is a safety add-on for its measured under-coverage.")

    st.subheader(f"Next-day risk for your portfolio by model ({CONF:.0%})")
    show_table(inr_table(D["var_es"], VALUE, CONF, L), f"var_es_inr_{int(CONF * 100)}.csv",
               column_config={"VaR (INR)": st.column_config.NumberColumn(format="₹%d"),
                              "ES (INR)": st.column_config.NumberColumn(format="₹%d")})
    explain("What do VaR and ES mean here?",
            f"- **VaR {CONF:.0%}** is a threshold: a one-day loss bigger than this is expected on about "
            f"{'1 day in 100' if CONF == 0.99 else '1 day in 20'}.\n"
            "- **ES** (Expected Shortfall) is the *average* loss on those bad days, so it is always at least VaR.\n"
            "- **Unconditional** models treat every day alike; **conditional** ones (GARCH, regimes) adapt to how "
            "turbulent the market is right now.\n- Percentages are of portfolio value; rupees = percentage × value.")

    st.subheader("Key findings")
    bank = D["eda"]["assets"]["NSEBANK"]
    gv = M["gaussian_vs_historical_99"]
    st.markdown(
        f"1. **Extreme days are far more common than a bell curve predicts.** Excess kurtosis is "
        f"{bank['moments']['excess_kurtosis']:.1f} (a normal curve has 0).\n"
        f"2. **Risk comes in waves.** Big moves follow big moves; a GARCH volatility shock loses half its effect in "
        f"about {M['garch']['half_life_days']:.0f} trading days.\n"
        f"3. **The normal model understates the tail.** At 99% its ES is only {gv['es_ratio']:.2f}× the historical ES.\n"
        f"4. **No model is perfect.** Over {D['backtest_summary']['n_test_days']:,} test days every model had more "
        f"99% exceptions than the {0.01 * D['backtest_summary']['n_test_days']:.1f} expected; "
        f"{L[REC]} was the most robust.\n"
        f"5. **Limit:** {L[REC]} VaR × {LIM['calibration']['k']:.2f}, limit {pct(LIM['limit_simple'])} of value, "
        f"warning at {LIM['limit_rule']['warn_level']:.0%}.")
    explain("How to use this dashboard",
            "1. Enter your **portfolio value** in the sidebar; every rupee figure updates.\n"
            "2. Pick the **confidence level** (99% is the regulatory standard; 95% is less extreme).\n"
            "3. Walk through the tabs left to right. They follow the analysis: what returns look like → how risk "
            "is measured → how volatility and regimes behave → whether the models worked in the past → the limit.\n"
            "4. Each tab has **what-if** controls; changing them never alters the official results.\n"
            "5. Switch off **Show explanations** in the sidebar once you know your way around.", expanded=True)

# ======================================================================= 2. returns
with tabs[1]:
    st.subheader("How the indices moved")
    names = {"NSEBANK": "NIFTY Bank", "NSEI": "NIFTY 50"}
    avail = [k for k in names if k in D["returns"]]
    pick = st.multiselect("Series", avail, default=avail, format_func=lambda k: names[k])
    if pick:
        lvl = pd.DataFrame({names[k]: index_level(D["returns"][k]["log_ret"]) for k in pick})
        dd = pd.DataFrame({names[k]: drawdown_series(lvl[names[k]]) * 100 for k in pick})
        cl, cr = st.columns(2)
        with cl:
            st.markdown("**Index level (start = 100)**")
            show_chart(lambda: ch.lines(in_period(lvl), {c_: c_ for c_ in lvl.columns}, "Index (start = 100)"),
                       in_period(lvl))
        with cr:
            st.markdown("**Drawdown: fall from the previous peak (%)**")
            show_chart(lambda: ch.lines(in_period(dd), {c_: c_ for c_ in dd.columns}, "Drawdown (%)"), in_period(dd))
        explain("Index level and drawdown",
                "The level is rebuilt from daily log returns, starting at 100, so the two indices can be compared. "
                "The **drawdown** is how far the index sits below its highest point so far; it shows how deep and "
                "how long the bad periods were.", [r"D_t=\frac{P_t}{\max_{s\le t}P_s}-1"])

        st.markdown("**Daily log returns (%)**")
        rets = pd.DataFrame({names[k]: D["returns"][k]["log_ret"] * 100 for k in pick})
        show_chart(lambda: ch.lines(in_period(rets), {c_: c_ for c_ in rets.columns}, "Log return (%)", height=260),
                   in_period(rets))

        st.markdown("**Rolling volatility (annualised %)**")
        win = st.radio("Window", ["21 days (about 1 month)", "63 days (about 3 months)"], horizontal=True)
        col = "vol_21d" if win.startswith("21") else "vol_63d"
        vol = pd.DataFrame({names[k]: D["returns"][k][col] * 100 for k in pick})
        show_chart(lambda: ch.lines(in_period(vol), {c_: c_ for c_ in vol.columns}, "Annualised vol (%)"),
                   in_period(vol))
        explain("Volatility",
                "Volatility is the standard deviation of daily returns, scaled to a year with √252. The rolling version "
                "uses only the last 21 or 63 days, so it shows how risk changes over time: spikes in 2020 and "
                "in stress episodes, calm stretches in between.",
                [r"r_t=\ln\frac{P_t}{P_{t-1}}", r"\sigma_{\text{annual}}=s_{\text{daily}}\sqrt{252}"])

    st.subheader("Shape of the return distribution (NIFTY Bank)")
    rows = []
    for k, a in D["eda"]["assets"].items():
        for lab, m in (("All days", a["moments"]), ("Without the 10σ day", a["moments_ex_10sigma_outliers"])):
            rows.append({"Series": a["name"], "Sample": lab, "Days": m["n"], "Annual vol %": m["ann_vol"] * 100,
                         "Skew": m["skew"], "Excess kurtosis": m["excess_kurtosis"], "Worst day %": m["min"] * 100,
                         "Best day %": m["max"] * 100, "Jarque-Bera p": m["jb_pvalue"]})
    show_table(pd.DataFrame(rows).round(4), "moments.csv")
    hist, curves, info = _hist(BANK["log_ret"])
    cl, cr = st.columns(2)
    with cl:
        st.markdown("**Histogram with fitted curves**")
        show_chart(lambda: ch.histogram_chart(hist, curves))
        st.caption(f"Axis shows ±8%; {info['share_outside_clip'] * 100:.2f}% of days lie outside it.")
    with cr:
        st.markdown("**QQ plot against a normal distribution**")
        show_chart(lambda: ch.qq_chart(_qq(BANK["log_ret"])))
    st.markdown("**How often do big moves happen?**")
    show_table(_tails(BANK["log_ret"]))
    explain("Fat tails — why the normal curve fails",
            "- **Skew < 0** means large falls are more common than large rises.\n"
            "- **Excess kurtosis** measures tail weight; a normal curve has 0.\n"
            "- **Jarque-Bera** tests normality; a p-value near 0 rejects it.\n"
            "- In the **QQ plot**, points would lie on the dashed line if returns were normal. They curve away at "
            "both ends: extreme days are much more frequent.\n"
            "- The **table above** counts days beyond 2-5 standard deviations and compares with what a normal "
            "curve predicts. The gap grows dramatically in the tails, which is why tail-aware models matter.",
            [r"\text{skew}=\frac{E[(r-\bar r)^3]}{s^3},\quad \text{excess kurtosis}=\frac{E[(r-\bar r)^4]}{s^4}-3",
             r"JB=\frac{n}{6}\Big(S^2+\frac{K^2}{4}\Big)\sim\chi^2_2"])

    st.subheader("Does the past predict the future? (autocorrelation)")
    at = _acf(BANK["log_ret"])
    cl, cr = st.columns(2)
    with cl:
        st.markdown("**Returns**")
        show_chart(lambda: ch.acf_chart(at, "returns"))
    with cr:
        st.markdown("**Squared returns (size of moves)**")
        show_chart(lambda: ch.acf_chart(at, "squared returns"))
    lb = []
    for a in D["eda"]["assets"].values():
        for lab, key in (("returns", "ljung_box_returns"), ("squared returns", "ljung_box_squared")):
            for x in a[key]:
                lb.append({"Series": a["name"], "Tested": lab, "Lags": x["lag"], "Q": x["Q"], "p-value": x["pvalue"]})
    show_table(pd.DataFrame(lb).round(6), "ljung_box.csv")
    explain("Autocorrelation and Ljung-Box",
            "Each bar is the correlation between today and *k* days ago; the grey band is the range expected by "
            "chance. Returns themselves barely stay outside the band (direction is hard to predict), but **squared "
            "returns** are clearly correlated: a big move today makes a big move tomorrow more likely. This "
            "**volatility clustering** is exactly what GARCH models. Ljung-Box combines the first *h* lags into "
            "one test.", [r"Q(h)=n(n+2)\sum_{k=1}^{h}\frac{\hat\rho_k^2}{n-k}\sim\chi^2_h"])

    if D["drawdowns"] is not None:
        st.subheader("Worst drawdown episodes")
        dd_t = D["drawdowns"].copy()
        dd_t["symbol"] = dd_t["symbol"].map(names)
        dd_t["depth"] = (dd_t["depth"] * 100).round(1)
        show_table(dd_t.rename(columns={"symbol": "Series", "peak_date": "Peak", "trough_date": "Trough",
                                        "recovery_date": "Recovered", "depth": "Depth %",
                                        "days_peak_to_trough": "Days falling",
                                        "days_trough_to_recovery": "Days recovering"}), "drawdown_episodes.csv")
    if D["repo"] is not None:
        st.subheader("RBI repo rate")
        show_chart(lambda: ch.step_chart(in_period(D["repo"]), "repo_rate_pct", "Repo rate (%)"), in_period(D["repo"]))
        explain("Repo rate", "The RBI's policy rate in force on each trading day. It is shown for context only; "
                "no causal link to bank-stock risk is claimed.")

# ======================================================================= 3. VaR & ES
with tabs[2]:
    st.subheader(f"Next-day VaR and ES by model ({CONF:.0%})")
    t = D["var_es"][D["var_es"].conf == CONF].set_index("method").loc[METHODS]
    comp = pd.DataFrame({"method": [L[m] for m in METHODS], "VaR": t["var_simple"].values * 100,
                         "ES": t["es_simple"].values * 100})
    show_chart(lambda: ch.dot_compare(comp))
    cols = st.columns(len(METHODS))
    for col_, m in zip(cols, METHODS):
        col_.metric(L[m], inr(t.loc[m, "var_simple"] * VALUE), f"ES {inr(t.loc[m, 'es_simple'] * VALUE)}",
                    delta_color="off", help=METHOD_INFO[m][1])
    explain("VaR and ES — definitions",
            "VaR is the loss level exceeded with probability 1 − α; ES averages the losses beyond it. Both are "
            "reported as **positive** numbers. Log losses are converted to fractions of value with 1 − e^(−v), "
            "which is what gives the rupee amounts.",
            [r"\mathrm{VaR}_\alpha=\inf\{x:P(L\le x)\ge\alpha\},\qquad \mathrm{ES}_\alpha=E[L\mid L\ge \mathrm{VaR}_\alpha]",
             r"\ell_{\text{simple}}=1-e^{-v_{\log}}"], expanded=False)
    st.subheader("How each model works")
    for m in METHODS:
        with st.expander(f"{L[m]} — {METHOD_INFO[m][0]}" + ("  ★ recommended" if m == REC else "")):
            st.markdown(METHOD_INFO[m][1])
            if m == "historical":
                st.latex(r"\mathrm{VaR}=L_{(\lceil n\alpha\rceil)}\ \text{(sorted past losses)},\quad \mathrm{ES}=\text{mean of losses}\ge\mathrm{VaR}")
            elif m == "gaussian_mc":
                st.latex(r"\mathrm{VaR}=-\mu+\sigma z_\alpha,\qquad \mathrm{ES}=-\mu+\sigma\frac{\varphi(z_\alpha)}{1-\alpha}")
            elif m == "student_t_mc":
                st.latex(r"\mathrm{VaR}=-m+s\,q,\qquad \mathrm{ES}=-m+s\frac{f_\nu(q)}{1-\alpha}\cdot\frac{\nu+q^2}{\nu-1}")
            elif m == "garch_t":
                st.latex(r"\sigma_t^2=\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2,\qquad \mathrm{VaR}_{T+1}=-\mu+\sigma_{T+1}\sqrt{\tfrac{\nu-2}{\nu}}\,t_\nu^{-1}(\alpha)")
            else:
                st.latex(r"r_{T+1}\sim w_0N(\mu_0,\sigma_0^2)+w_1N(\mu_1,\sigma_1^2),\quad w=\xi_{T|T}^\top P")
            r_ = t.loc[m]
            st.markdown(f"At {CONF:.0%}: VaR **{pct(r_['var_simple'])}**, ES **{pct(r_['es_simple'])}** of value "
                        f"→ **{inr(r_['var_simple'] * VALUE)}** / **{inr(r_['es_simple'] * VALUE)}**.")
    st.subheader("All numbers (both confidence levels, with cross-checks)")
    show_table(full_var_table(D["var_es"], L), "var_es_full.csv")
    gv = M["gaussian_vs_historical_99"]
    noise = M.get("mc_noise_student_t_es99")
    explain("Reading the cross-checks",
            f"- Monte Carlo models (10,000 simulated days, seed 42) are printed next to their exact **closed-form** "
            f"values; small gaps are simulation noise."
            + (f" For the Student-t 99% ES the noise is about {noise['sd_over_100_seeds'] * 100:.2f} percentage "
               f"points, so the closed form is the more precise number." if noise else "") +
            f"\n- At 99% the Gaussian VaR is {gv['var_ratio']:.2f}× and its ES {gv['es_ratio']:.2f}× the historical "
            "values: the bell curve misses the fat tail.")

# ======================================================================= 4. GARCH
with tabs[3]:
    g = M["garch"]
    st.subheader("GARCH(1,1) with Student-t shocks")
    c = st.columns(4)
    c[0].metric("Persistence α+β", f"{g['persistence']:.4f}", help="Close to 1 = volatility has a long memory.")
    c[1].metric("Half-life of a shock", f"{g['half_life_days']:.1f} days")
    c[2].metric("Long-run volatility", pct(g["uncond_vol_ann"], 1))
    c[3].metric("Tomorrow's volatility", pct(g["sigma_next_ann"], 1))
    show_table(pd.DataFrame({"Parameter": ["μ (mean, % per day)", "ω (base variance)", "α (reaction to shocks)",
                                           "β (memory)", "ν (tail thickness, df)"],
                             "Estimate": [g["mu"], g["omega"], g["alpha"], g["beta"], g["nu"]],
                             "Std. error": [g["se"][k] for k in ("mu", "omega", "alpha", "beta", "nu")]}).round(4))
    st.markdown("**Model volatility vs what actually happened**")
    cond = D["conditional"][["garch_vol_ann_pct", "realised_vol_21d_pct"]]
    show_chart(lambda: ch.lines(in_period(cond), {"garch_vol_ann_pct": "GARCH forecast (uses data to t−1)",
                                                  "realised_vol_21d_pct": "Realised 21-day vol"},
                                "Annualised vol (%)", colors=[ch.BLUE, ch.GREY]), in_period(cond))
    explain("How GARCH works",
            "Each day's variance is a base level (ω), plus a reaction to yesterday's surprise (α·ε²), plus a "
            "carry-over of yesterday's variance (β·σ²). After a shock, volatility jumps and then decays back to its "
            "long-run level at rate α+β per day. Shocks are Student-t (ν degrees of freedom) to allow fat tails. "
            "Parameters are fitted by maximum likelihood; standard errors come from the curvature of the likelihood.",
            [r"\sigma_t^2=\omega+\alpha\,\varepsilon_{t-1}^2+\beta\,\sigma_{t-1}^2",
             r"\bar\sigma^2=\frac{\omega}{1-\alpha-\beta},\qquad h_{1/2}=\frac{\ln 0.5}{\ln(\alpha+\beta)}"])
    st.subheader("What-if: how fast does a volatility shock fade?")
    cc = st.columns(2)
    mult = cc[0].slider("Scale tomorrow's volatility by", 0.5, 4.0, 1.0, 0.1,
                        help="2.0 = imagine tomorrow is twice as volatile as forecast (a market shock).")
    hor = cc[1].slider("Days ahead", 20, 250, 120, 10)
    path = garch_decay_path(g, g["sigma_next_ann"], hor, mult)
    show_chart(lambda: ch.decay_chart(path), path.set_index("days_ahead"))
    half = int(np.ceil(g["half_life_days"]))
    st.caption(f"Starting at {path['expected_vol_ann_pct'].iloc[0]:.1f}% annualised, expected volatility is "
               f"{path['expected_vol_ann_pct'].iloc[min(half, hor) - 1]:.1f}% after {min(half, hor)} days and "
               f"{path['expected_vol_ann_pct'].iloc[-1]:.1f}% after {hor} days (long run {g['uncond_vol_ann'] * 100:.1f}%).")
    explain("The decay formula", "The gap between expected and long-run variance shrinks by the factor α+β every day.",
            [r"E_T[\sigma^2_{T+h}]=\bar\sigma^2+(\alpha+\beta)^{h-1}\big(\sigma^2_{T+1}-\bar\sigma^2\big)"])

# ======================================================================= 5. regimes
with tabs[4]:
    rg = M["regimes"]
    st.subheader("Calm and stressed market states")
    c = st.columns(4)
    c[0].metric("Calm-state volatility", pct(rg["vol_ann"][0], 1))
    c[1].metric("Stressed-state volatility", pct(rg["vol_ann"][1], 1))
    c[2].metric("Share of time stressed (long run)", pct(rg["stationary_share"][1], 1))
    c[3].metric("P(stressed tomorrow)", pct(rg["next_day_prob_high"], 1))
    show_table(pd.DataFrame({
        "": ["Mean return (% per day)", "Volatility (annual %)", "Probability of staying next day",
             "Average stay (days)", "Long-run share of time"],
        "Calm state": [rg["mu_daily"][0] * 100, rg["vol_ann"][0] * 100, rg["P"][0][0],
                       rg["expected_duration_days"][0], rg["stationary_share"][0]],
        "Stressed state": [rg["mu_daily"][1] * 100, rg["vol_ann"][1] * 100, rg["P"][1][1],
                           rg["expected_duration_days"][1], rg["stationary_share"][1]]}).round(4))
    st.markdown("**Probability of the stressed state over time**")
    which = st.radio("Probability type", ["Smoothed (hindsight)", "Filtered (real time)", "Both"], horizontal=True)
    cols = {"p_high_smoothed": "Smoothed", "p_high_filtered": "Filtered"}
    if which.startswith("Smoothed"):
        cols = {"p_high_smoothed": "Smoothed"}
    elif which.startswith("Filtered"):
        cols = {"p_high_filtered": "Filtered"}
    probs = D["conditional"][list(cols)]
    show_chart(lambda: ch.prob_chart(in_period(probs), cols), in_period(probs))
    explain("How the regime model works",
            "The model assumes a hidden switch between two states, each with its own normal distribution. Every day "
            "it updates the probability of each state with Bayes' rule (**Hamilton filter**, real-time). The "
            "**smoothed** line uses the whole sample, including the future, so it is sharper but **not available "
            "in real time**. Parameters are fitted with the EM algorithm.",
            [r"\xi_{t|t}=\frac{\xi_{t|t-1}\odot\eta_t}{\mathbf 1^\top(\xi_{t|t-1}\odot\eta_t)},\quad \xi_{t+1|t}=P^\top\xi_{t|t}",
             r"\text{average stay in state }k=\frac{1}{1-P_{kk}}"])
    st.subheader("What-if: risk if tomorrow's stress probability changes")
    p_hi = st.slider("Probability that tomorrow is a stressed day", 0.0, 1.0, float(round(rg["next_day_prob_high"], 2)), 0.01)
    w = regime_what_if(rg, p_hi, CONF)
    c = st.columns(2)
    c[0].metric(f"VaR {CONF:.0%}", inr(w["var_simple"] * VALUE), pct(w["var_simple"]) + " of value", delta_color="off")
    c[1].metric(f"ES {CONF:.0%}", inr(w["es_simple"] * VALUE), pct(w["es_simple"]) + " of value", delta_color="off")
    st.caption(f"The model's own estimate today is {pct(rg['next_day_prob_high'], 1)}. Move the slider to 1.0 to see "
               "a fully stressed day, or 0.0 for a fully calm day.")
    rv = rg["regime_var_es"]
    show_table(pd.DataFrame([{"State": s.title(), "Confidence": f"{float(a):.0%}", "VaR %": rv[f'{s}_{a}']["var_log"] * 100,
                              "ES %": rv[f'{s}_{a}']["es_log"] * 100}
                             for s in ("low", "high") for a in ("0.95", "0.99") if f"{s}_{a}" in rv]).round(3))
    st.caption("Regime VaR/ES above are log losses inside each state; 'low' = calm, 'high' = stressed.")

# ======================================================================= 6. backtest
with tabs[5]:
    bs = D["backtest_summary"]
    st.subheader(f"Did {L[METHOD]} work out of sample? ({CONF:.0%})")
    ex = exceptions_frame(BT, METHOD, CONF)
    row = EV[(EV.method == METHOD) & (EV.conf == CONF)].iloc[0]
    c = st.columns(4)
    c[0].metric("Exceptions", int(row.exceptions), f"expected {row.expected:.1f}", delta_color="off")
    c[1].metric("Kupiec p-value", f"{row.kupiec_p:.3f}", "rejected" if row.kupiec_p < 0.05 else "not rejected",
                delta_color="off", help="Below 0.05: the exception count is inconsistent with the confidence level.")
    c[2].metric("ES ratio", f"{row.es_ratio:.2f}", help="1 = ES right on average on exception days; above 1 = ES too low.")
    if CONF == 0.99:
        c[3].metric("Basel zone now", str(row.zone_now).title(), f"{int(row.exceptions_last250)} in last 250 days",
                    delta_color="off")
    show_chart(lambda: ch.backtest_chart(in_period(ex), f"VaR {CONF:.0%}"), in_period(ex[["loss_pct", "var_pct"]]))
    explain("How the backtest works",
            f"Every day from {bs['first_test_day']} to {bs['last_test_day']}, each model was re-estimated using only "
            f"the previous {bs['window']} trading days and asked for tomorrow's VaR. An **exception** (orange dot) is "
            "a day whose real loss beat that forecast. A good 99% model has exceptions on about 1% of days, spread out "
            "in time. Clusters of dots show a model reacting too slowly.")

    st.subheader("All models side by side")
    evt = EV.copy()
    evt["method"] = evt["method"].map(L)
    keep = ["method", "conf", "exceptions", "expected", "exception_rate", "kupiec_LR", "kupiec_p", "es_ratio",
            "mean_var", "exceptions_last250", "zone_now", "share_green", "share_yellow", "share_red"]
    show_table(evt[[k for k in keep if k in evt]].round(4), "backtest_evaluation.csv")
    st.markdown(f"**Exceptions per calendar year ({CONF:.0%})** — expected about "
                f"{(1 - CONF) * 250:.1f} per full year")
    show_table(exceptions_by_year(BT, CONF).reset_index(), f"exceptions_by_year_{int(CONF * 100)}.csv")

    st.subheader("Basel traffic light (99% VaR)")
    roll = rolling_exceptions(BT, METHOD)
    show_chart(lambda: ch.traffic_light_chart(in_period(roll), zone_bounds()), in_period(roll[["exceptions"]]))
    explain("The traffic light", "Regulators count 99% VaR exceptions over the last 250 trading days: **Green 0-4** "
            "(model fine), **Yellow 5-9** (questionable), **Red 10+** (model problem). The chart slides that 250-day "
            "window through time for the selected model.")

    st.subheader("Kupiec test calculator")
    cc = st.columns(3)
    kx = cc[0].number_input("Exceptions (x)", min_value=0, max_value=1000, value=5, step=1)
    kn = cc[1].number_input("Days tested (N)", min_value=1, max_value=10000, value=250, step=10)
    kc = cc[2].radio("VaR level", [0.99, 0.95], format_func=lambda a: f"{a:.0%}", horizontal=True, key="kup_conf")
    if kx > kn:
        st.error("Exceptions cannot exceed the number of days.")
    else:
        k = kupiec_explain(int(kx), int(kn), kc)
        st.markdown(f"Expected exceptions **{k['expected']:.1f}**, observed rate **{k['rate']:.2%}** → "
                    f"LR = **{k['LR']:.3f}**, p-value = **{k['pvalue']:.4f}** → **{k['verdict']}** at 5%."
                    + (f" Basel zone: **{k['zone_if_250'].title()}**." if k["zone_if_250"] else ""))
    explain("The Kupiec formula", "If the model is right, exceptions follow a binomial distribution with "
            "probability p = 1 − confidence. The test compares that with the observed rate x/N. Try x = 0: having "
            "*no* exceptions in 250 days is also (weak) evidence against a 99% model.",
            [r"LR=-2\ln\big[(1-p)^{N-x}p^x\big]+2\ln\big[(1-\tfrac{x}{N})^{N-x}(\tfrac{x}{N})^x\big]\sim\chi^2_1"])

    st.subheader("How the recommendation was made")
    rec = bs["recommendation"]
    for step in rec["rules"]:
        if "dropped" in step:
            st.markdown(f"- **{step['rule']}** — dropped: {', '.join(L[m] for m in step['dropped']) or 'none'}")
        else:
            st.markdown(f"- **{step['rule']}** — candidates: {', '.join(L[m] for m in step.get('candidates', []))}; "
                        f"chosen: **{L[step['chosen']]}**")
    if rec.get("note"):
        st.info(rec["note"])
    explain("Limits of backtesting",
            "At 99% only about 2.5 exceptions are expected per year, so tests have **low power**: a wrong model can "
            "pass and a good one can fail by chance. Kupiec counts exceptions but ignores whether they cluster. "
            "The test period contains one extreme crisis (March 2020), which dominates the results.")

# ======================================================================= 7. limit
with tabs[6]:
    st.subheader("Official limit (from the pipeline)")
    cal = LIM["calibration"]
    c = st.columns(4)
    c[0].metric("Multiplier k", f"{cal['k']:.2f}", f"exceptions {cal['exceptions_at_1']} → {cal['exceptions_at_k']}",
                delta_color="off")
    c[1].metric("Limit", inr(LIM["limit_simple"] * VALUE), pct(LIM["limit_simple"]) + " of value", delta_color="off")
    c[2].metric("Calibrated VaR today", inr(LIM["current_calibrated_var_simple"] * VALUE),
                pct(LIM["current_calibrated_var_simple"]) + " of value", delta_color="off")
    c[3].metric("Utilisation", pct(LIM["utilisation"], 0), LIM["status"], delta_color="off")
    explain("How the limit is built",
            f"1. Take the recommended model's 99% VaR ({L[LIM['method']]}).\n"
            f"2. Find the smallest multiplier **k** that cuts past exceptions to the expected number "
            f"({cal['exceptions_at_1']} → {cal['target']}). This corrects the model's measured under-coverage.\n"
            f"3. Set the limit at the **{LIM['limit_rule']['percentile']}th percentile** of k × VaR over the backtest, "
            "rounded up to 0.25%, so it only binds in stressed markets.\n"
            f"4. **Utilisation** = today's k × VaR ÷ limit. Warning at {LIM['limit_rule']['warn_level']:.0%}, "
            "breach at 100%.\n\n**Escalation:** WARNING → inform the risk committee; BREACH → reduce exposure or get "
            "approval; Basel zone turns yellow or red → re-calibrate k.",
            [r"k^*=\min\{k\ge1:\ \#\{t: L_t>k\,\mathrm{VaR}_t\}\le\lfloor 0.01N\rfloor\}",
             r"\text{utilisation}=\frac{1-e^{-k\,\mathrm{VaR}_{T+1}}}{\text{limit}}"])

    st.subheader("What-if: change the limit settings")
    cc = st.columns(3)
    auto = cc[0].toggle("Automatic k", value=True)
    k_user = None if auto else cc[0].slider("k", 1.0, 2.0, float(cal["k"]), 0.01)
    pctl = cc[1].slider("Limit percentile", 75, 99, int(LIM["limit_rule"]["percentile"]), 1,
                        help="Higher = looser limit that binds on fewer days.")
    warn = cc[2].slider("Early-warning level", 0.50, 0.95, float(LIM["limit_rule"]["warn_level"]), 0.05)
    wi = limit_what_if(BT, LIM["method"], LIM["current_var_log"], k_user, pctl, warn)
    c = st.columns(4)
    c[0].metric("Exceptions at this k", wi["exceptions_at_k"], f"expected {wi['expected']:.1f}", delta_color="off")
    c[1].metric("Limit", inr(wi["limit"] * VALUE), pct(wi["limit"]) + " of value", delta_color="off")
    c[2].metric("Utilisation", pct(wi["utilisation"], 0), wi["status"], delta_color="off")
    c[3].metric("Past days above limit", pct(wi["days_above_limit"], 1),
                f"{pct(wi['days_above_warning'], 1)} above warning", delta_color="off")
    show_chart(lambda: ch.limit_chart(in_period(wi["series"]), wi["limit"] * 100, warn * wi["limit"] * 100),
               in_period(wi["series"]))
    st.caption("This is an exploration tool: the official limit above does not change. The what-if uses the "
               "recommended model only, because today's forecast is stored for that model.")

# ======================================================================= 8. data & methods
with tabs[7]:
    st.subheader("How the project works")
    dot = """digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", fontname="Helvetica"];
      raw [label="NSE & RBI files", fillcolor="#f0f0f0"]; data [label="Clean, calendar,\\nquality flags, returns"];
      eda [label="EDA: shape,\\nACF, drawdowns"]; models [label="VaR/ES x5,\\nGARCH, regimes"];
      bt [label="Rolling backtest,\\nKupiec, traffic light"]; lim [label="Limit k,\\nutilisation"];
      out [label="Exhibit, memo,\\nhandbook, dashboard", fillcolor="#f0f0f0"];
      raw -> data -> eda; data -> models; data -> bt; models -> lim; bt -> lim; lim -> out; eda -> out; }"""
    try:
        st.graphviz_chart(dot)
    except Exception:  # noqa: BLE001
        st.code("raw files -> clean/flags/returns -> EDA | models | backtest -> limit -> exhibit, memo, handbook, dashboard")
    bs = D["backtest_summary"]
    st.markdown(f"""
- **Data:** NIFTY Bank (portfolio proxy) and NIFTY 50 (benchmark) daily closes from NSE; RBI repo-rate table.
  {D['data_status']}. Returns run from {BANK.index.min().date()} to {BANK.index.max().date()} ({len(BANK):,} days).
- **Conventions:** log returns; VaR and ES are positive losses; seed {bs['seed']}; {bs['mc_paths']:,} Monte Carlo paths;
  95% and 99%; 2 regimes; annualise with √252; {bs['window']}-day rolling estimation; no look-ahead.
- **Quality rules:** never fill exchange holidays; gaps flagged, not silently filled; outliers flagged, never deleted.
- **Reproduce:** `make run` rebuilds everything; `make test` runs the tests.""")
    if D["quality_md"]:
        with st.expander("Data-quality report (full)"):
            st.markdown(D["quality_md"])
    st.subheader("Limitations")
    st.markdown("""
- Backtests have low power (about 2.5 expected 99% exceptions per year).
- The Gaussian model, and the regime model within each state, assume normal returns, which the data reject.
- Smoothed regime labels use hindsight; only filtered probabilities are real-time.
- The multiplier k is fitted on the same backtest it corrects.
- Ten years contain one extreme crisis (March 2020).
- An index is a proxy; a real portfolio adds stock-specific and liquidity risk.""")
    st.subheader("Sources and terms")
    st.markdown("""
- **NSE / NSE Indices** — index data; NSE Indices states that using or distributing its index data, or building
  financial products on it, requires a licence. Terms of the specific download used here were not confirmed.
- **RBI** — policy-rate table; acknowledged as "Source: Reserve Bank of India". Reuse terms for this table not confirmed.
- Details and links: `reports/project_handbook.pdf`, section 9.""")

# ======================================================================= 9. glossary
with tabs[8]:
    st.subheader("Glossary")
    q = st.text_input("Search a term", "", placeholder="e.g. kupiec, ES, half-life")
    g_df = pd.DataFrame({"Term": list(GLOSSARY), "Meaning": list(GLOSSARY.values())})
    if q:
        g_df = g_df[g_df["Term"].str.contains(q, case=False) | g_df["Meaning"].str.contains(q, case=False)]
    show_table(g_df)
    st.subheader("The five models in one sentence each")
    for m in METHODS:
        st.markdown(f"- **{L[m]}** — {METHOD_INFO[m][1]}")
