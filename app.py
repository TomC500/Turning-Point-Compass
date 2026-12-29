"""TPC-Local: Full Turning-Point Compass Streamlit Chrome Dashboard."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from indicator_core import compute_tpc_core
from tpc_heat import compute_tpc_heat, parse_ticker_list, save_manual_baskets

st.set_page_config(page_title="Turning-Point Compass (TPC)", page_icon="🧭", layout="wide")
st.title("Turning-Point Compass (TPC)")
st.caption("TPC-Bottom (0–100, OOS 0.886 AUC) · TPC-Top (0–100, OOS +0.347 IC) · TPC-Matrix · TPC-Heat (custom or auto baskets)")

c1, c2 = st.columns([1, 4])
with c1:
    refresh = st.button("Refresh Latest Data")

@st.cache_data(ttl=3600, show_spinner="Loading TPC-Core & TPC-Heat from Yahoo Finance...")
def load_all(n: int):
    return compute_tpc_core(force_refresh=(n > 0)), compute_tpc_heat(force_refresh=(n > 0))

if "rc" not in st.session_state:
    st.session_state.rc = 0
if "settings_msg" not in st.session_state:
    st.session_state.settings_msg = None
if refresh:
    st.session_state.rc += 1
    st.cache_data.clear()

core, heat = load_all(st.session_state.rc)
df = core["df"]

mode_label = heat.get("mode", "auto").upper()
with c2:
    st.info(
        f"Close: **{core['latest_date']}** | TPC-Matrix: **{core['matrix_name']}** — {core['matrix_desc']} | "
        f"TPC-Heat: **{heat['signal_name']}** ({heat['hh_count']} vs {heat['def_count']}, `{mode_label}`)"
    )

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("S&P 500", f"{core['latest_spx']:,.2f}", f"{core['latest_spx_chg']:+.2f}%")
k2.metric("TPC-Bottom", f"{core['latest_bottom']:.1f}", f"{core['latest_bottom']-core['latest_bottom_prev']:+.1f} ({core['latest_bottom_status']})")
k3.metric("TPC-Top", f"{core['latest_top']:.1f}", f"{core['latest_top']-core['latest_top_prev']:+.1f} ({core['latest_top_status']})")
k4.metric("TPC-Matrix", core["matrix_name"])
k5.metric("TPC-Heat", heat["signal_name"], f"ROC21 {heat['roc21']:+.1f}%")
k6.metric("Active Pillars", f"{core['latest_active']} / 6")

t_main, t_heat, t_pillars, t_settings, t_legend = st.tabs(
    ["TPC Dashboard", "TPC-Heat Baskets", "6-Pillar Breakdown", "Settings / Edit Baskets", "Legend & Limits"]
)

with t_main:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.46, 0.30, 0.24],
        subplot_titles=(
            "S&P 500 (^GSPC, log) — Amber: TPC-Top ≥70 | Green: TPC-Bottom ≥75",
            "TPC-Bottom (Green) & TPC-Top (Amber) Scores (0–100)",
            "Historical TPC-Heat Proxy: XLK / (0.5·XLP + 0.5·XLU) (Zero Hindsight)",
        ),
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["SPX"], name="S&P 500", line=dict(color="#111827", width=1.6)), row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["TPC_Bottom"], name="TPC-Bottom", line=dict(color="#008052", width=1.3)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["TPC_Top"], name="TPC-Top", line=dict(color="#d97706", width=1.3)), row=2, col=1)
    fig.add_hline(y=75, line_dash="dash", line_color="#008052", row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#d97706", row=2, col=1)
    fig.update_yaxes(range=[0, 102], row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["Heat_Proxy"], name="Heat Proxy (XLK/Def)", line=dict(color="#6a64fd", width=1.2)), row=3, col=1)
    fig.update_layout(
        height=820, hovermode="x unified", margin=dict(l=40, r=20, t=46, b=40),
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5),
        xaxis3=dict(rangeselector=dict(buttons=[
            dict(count=1, label="1Y", step="year", stepmode="backward"),
            dict(count=2, label="2Y", step="year", stepmode="backward"),
            dict(count=5, label="5Y", step="year", stepmode="backward"),
            dict(step="all", label="ALL"),
        ])),
    )
    st.plotly_chart(fig, use_container_width=True)

with t_heat:
    hf = go.Figure()
    hf.add_trace(go.Scatter(x=heat["hh_curve"].index, y=heat["hh_curve"], name=f"High-Heat ({heat['hh_count']})", line=dict(color="#dc2626", width=1.8)))
    hf.add_trace(go.Scatter(x=heat["def_curve"].index, y=heat["def_curve"], name=f"Defensive ({heat['def_count']})", line=dict(color="#0284c7", width=1.8)))
    hf.update_layout(height=420, hovermode="x unified", title=f"Live Basket Indexed Curves (Start = 100 · mode: {heat.get('mode', 'auto')})")
    st.plotly_chart(hf, use_container_width=True)
    if heat.get("missing_hh") or heat.get("missing_def"):
        st.warning(f"Skipped tickers with no Yahoo Finance data: {', '.join(heat.get('missing_hh', []) + heat.get('missing_def', []))}")
    c_a, c_b = st.columns(2)
    with c_a:
        st.subheader(f"High-Heat Basket ({heat['hh_count']})")
        st.dataframe(pd.DataFrame(heat["baskets"]["high_heat"]), use_container_width=True, hide_index=True)
    with c_b:
        st.subheader(f"Defensive Basket ({heat['def_count']})")
        st.dataframe(pd.DataFrame(heat["baskets"]["defensive"]), use_container_width=True, hide_index=True)

with t_pillars:
    st.dataframe(pd.DataFrame(core["pillar_rows"]), use_container_width=True, hide_index=True)

with t_settings:
    st.subheader("Edit TPC-Heat Ticker Baskets")
    st.markdown(
        f"Current mode: **`{heat.get('mode', 'auto')}`** · Last updated: **`{heat.get('updated_at', heat['as_of'])}`** · "
        f"Paste comma-, space-, semicolon-, or newline-separated tickers below. No API key required."
    )
    if st.session_state.settings_msg:
        level, msg = st.session_state.settings_msg
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    cur_hh = ", ".join(x["ticker"] if isinstance(x, dict) else str(x) for x in heat["baskets"].get("high_heat", []))
    cur_def = ", ".join(x["ticker"] if isinstance(x, dict) else str(x) for x in heat["baskets"].get("defensive", []))

    col_hh, col_def = st.columns(2)
    with col_hh:
        hh_text = st.text_area(
            "High-Heat / Volatile Basket",
            value=cur_hh,
            height=220,
            key="hh_paste_box",
            help="Accepts commas, spaces, semicolons, or newlines. Auto-uppercased & deduplicated.",
        )
        hh_parsed = parse_ticker_list(hh_text)
        st.caption(f"Live count: **{len(hh_parsed)}** unique tickers")

    with col_def:
        def_text = st.text_area(
            "Defensive Basket",
            value=cur_def,
            height=220,
            key="def_paste_box",
            help="Accepts commas, spaces, semicolons, or newlines. Auto-uppercased & deduplicated.",
        )
        def_parsed = parse_ticker_list(def_text)
        st.caption(f"Live count: **{len(def_parsed)}** unique tickers")

    notes_text = st.text_input(
        "Notes (optional)",
        value=heat.get("notes", ""),
        placeholder="e.g., Custom AI/semis vs. staples/utilities watchlist",
    )

    b1, b2, _ = st.columns([1.4, 1.4, 3.2])
    with b1:
        save_clicked = st.button("Save & Recalculate", type="primary", use_container_width=True)
    with b2:
        reset_clicked = st.button("Reset to Auto Screener", use_container_width=True)

    if save_clicked:
        try:
            with st.spinner("Saving custom baskets and fetching Yahoo Finance closes..."):
                payload, missing = save_manual_baskets(hh_text, def_text, notes=notes_text, force_refresh=True)
            st.cache_data.clear()
            st.session_state.rc += 1
            if missing:
                st.session_state.settings_msg = (
                    "warning",
                    f"Saved {len(payload['high_heat'])} High-Heat + {len(payload['defensive'])} Defensive tickers (mode='manual'). "
                    f"Skipped missing/invalid tickers: {', '.join(missing)}.",
                )
            else:
                st.session_state.settings_msg = (
                    "success",
                    f"Saved {len(payload['high_heat'])} High-Heat + {len(payload['defensive'])} Defensive tickers (mode='manual') and recalculated all charts.",
                )
            st.rerun()
        except Exception as exc:
            st.session_state.settings_msg = ("error", f"Could not save baskets: {exc}")
            st.rerun()

    if reset_clicked:
        try:
            with st.spinner("Running automatic 40+40 volatility + beta screener..."):
                compute_tpc_heat(force_refresh=True, force_rebalance=True, force_override_manual=True)
            st.cache_data.clear()
            st.session_state.rc += 1
            st.session_state.settings_msg = (
                "success",
                "Restored auto-screened 40+40 High-Heat and Defensive baskets (mode='auto').",
            )
            st.rerun()
        except Exception as exc:
            st.session_state.settings_msg = ("error", f"Auto screener failed: {exc}")
            st.rerun()

with t_legend:
    st.markdown("""
- **TPC-Bottom (OOS 0.886 AUC):** 20-indicator V-bottom exhaustion score. `90–100` averaged +6.94% over 63d (81.8% win rate). Fired early in Sep–Nov 2008 before March 2009.
- **TPC-Top (OOS +0.347 IC, 0.586 ≥-7% drop AUC):** 12-indicator fragility score. Extreme `85–100` averaged -7.41% over 63d. Noisier than bottoms; exogenous shocks (COVID-19) cannot be foreseen.
- **TPC-Heat:** `True Rotation` (High-Heat falling, Defensive rising) = pre-drop caution. `Broad Liquidation` (both falling) = systemic V-bottom stress. In `manual` mode, monthly auto-rebalancing skips overwriting your custom tickers unless you click **Reset to Auto Screener** or run `python tpc_heat.py --force`.
""")
