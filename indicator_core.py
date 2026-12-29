"""TPC-Core: Unified Turning-Point Compass Engine (TPC-Bottom, TPC-Top, TPC-Matrix, Historical Heat Proxy)."""
import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")

SECTORS_9 = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
TICKERS = [
    "^GSPC", "SPY", "QQQ",
    *SECTORS_9,
    "HYG", "LQD", "IEF", "TLT",
    "^VIX", "^VIX3M",
    "^TNX",
    "IWM", "UUP", "DBC", "EEM", "GLD",
]

VBOT_WEIGHTS = {
    "P3_Corr": 0.28, "P2_Vol": 0.24, "P1_Credit": 0.19,
    "P5_Breadth": 0.17, "P4_Rates": 0.08, "P6_Cross": 0.04,
}
FRAG_WEIGHTS = {
    "P4_Rates": 0.217, "P6_Cross": 0.217, "P5_Breadth": 0.162,
    "P3_Corr": 0.150, "P2_Vol": 0.128, "P1_Credit": 0.127,
}

PILLAR_TAGS = {
    "P1_Credit": "P1 Credit",
    "P2_Vol": "P2 Vol",
    "P3_Corr": "P3 Corr",
    "P4_Rates": "P4 Rates",
    "P5_Breadth": "P5 Breadth",
    "P6_Cross": "P6 Cross",
}


def _safe_name(t: str) -> str:
    return t.replace("^", "IDX_").replace("-", "_")


def bottom_status(sc: float) -> str:
    if not np.isfinite(sc): return "No Data"
    if sc >= 90: return "Extreme"
    if sc >= 80: return "Strong"
    if sc >= 70: return "Watch"
    if sc >= 50: return "Elevated"
    return "Calm"


def top_status(sc: float) -> str:
    if not np.isfinite(sc): return "No Data"
    if sc >= 85: return "Extreme"
    if sc >= 75: return "High"
    if sc >= 65: return "Caution"
    if sc >= 50: return "Moderate"
    return "Low"


def tpc_matrix(bot: float, top: float) -> tuple[str, str]:
    hi_b = bot >= 75
    hi_t = top >= 70
    if hi_b and not hi_t:
        return "Rebound Zone", "TPC-Bottom active; historically +3.47% avg 63d S&P 500."
    if hi_t and not hi_b:
        return "Fragile / Caution", "TPC-Top active; historically -0.37% avg 21d S&P 500."
    if hi_b and hi_t:
        return "Conflicted", "Rare clash between capitulation and fragility; reduce sizing."
    return "Neutral / Trend", "Neither extreme active (~79.5% of history); +1.67% avg 63d."


def fetch_prices(start="2000-01-01", force_refresh=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    meta_path = os.path.join(CACHE_DIR, "meta.json")
    today_str = datetime.now().strftime("%Y-%m-%d")
    cached_meta = {}
    if os.path.exists(meta_path):
        try:
            cached_meta = json.load(open(meta_path, encoding="utf-8"))
        except Exception:
            pass
    need_dl = force_refresh or (cached_meta.get("fetched_date") != today_str)
    smap = {}
    for t in TICKERS:
        cp = os.path.join(CACHE_DIR, f"{_safe_name(t)}.csv")
        if os.path.exists(cp) and not need_dl:
            smap[t] = pd.read_csv(cp, index_col=0, parse_dates=True)["Close"]
            continue
        try:
            raw = yf.download(t, start=start, auto_adjust=True, progress=False, threads=False)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                s = raw["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                s.to_frame("Close").to_csv(cp)
                smap[t] = s
                continue
        except Exception:
            pass
        if os.path.exists(cp):
            smap[t] = pd.read_csv(cp, index_col=0, parse_dates=True)["Close"]

    if "^GSPC" not in smap:
        raise RuntimeError("Could not load ^GSPC from Yahoo Finance or local cache.")
    idx = smap["^GSPC"].index
    C = pd.DataFrame({t: s.reindex(idx) for t, s in smap.items()}, index=idx)
    meta = {"fetched_date": today_str, "last_market_date": str(idx.max().date()), "rows": len(C)}
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=2)
    return C, meta


def _z(s, w=63):
    mu = s.rolling(w, min_periods=max(10, w // 3)).mean()
    sd = s.rolling(w, min_periods=max(10, w // 3)).std().replace(0, np.nan)
    return (s - mu) / sd


def _dd(s, w=63):
    return s / s.rolling(w, min_periods=max(5, w // 4)).max().replace(0, np.nan) - 1.0


def _rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0.0).ewm(alpha=1.0 / p, min_periods=p, adjust=False).mean()
    l = (-d.clip(upper=0.0)).ewm(alpha=1.0 / p, min_periods=p, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + g / l.replace(0, np.nan))


def _rv(s, w=21):
    return s.pct_change().rolling(w, min_periods=max(5, w // 2)).std() * np.sqrt(252.0)


def _ratio(a, b):
    return a / b.replace(0, np.nan)


def _pct(s, direction=1.0, w=504):
    return (s * direction).replace([np.inf, -np.inf], np.nan).rolling(w, min_periods=126).rank(pct=True) * 100.0


def _avg_pw_corr(df_r, w):
    ew = df_r.mean(axis=1)
    var_ew = ew.rolling(w, min_periods=max(5, w // 2)).var()
    avg_v = df_r.rolling(w, min_periods=max(5, w // 2)).var().mean(axis=1)
    n_c = df_r.notna().sum(axis=1).replace(0, np.nan)
    return ((n_c * (var_ew / avg_v.replace(0, np.nan)) - 1.0) / (n_c - 1.0)).clip(-1.0, 1.0)


def compute_tpc_core(force_refresh=False) -> dict:
    C, meta = fetch_prices(force_refresh=force_refresh)
    spx, spy = C["^GSPC"], C["SPY"]
    sec_c = C[SECTORS_9]
    sec_r = sec_c.pct_change()
    c21 = _avg_pw_corr(sec_r, 21)
    c42 = _avg_pw_corr(sec_r, 42)
    c63 = _avg_pw_corr(sec_r, 63)
    b50 = (sec_c > sec_c.rolling(50).mean()).where(sec_c.rolling(50).mean().notna()).mean(axis=1)
    spx_near_hi = (spx / spx.rolling(63).max()).clip(0.8, 1.0)

    # Point-in-time historical TPC-Heat proxy (2000–present, zero hindsight!)
    heat_proxy = _ratio(C["XLK"], 0.5 * C["XLP"] + 0.5 * C["XLU"])
    heat_proxy_norm = heat_proxy / heat_proxy.iloc[0] * 100.0

    # --- TPC-Bottom (20 indicators across 6 pillars) ---
    vb_p = pd.DataFrame({
        "P1_Credit": pd.DataFrame({
            "a": _pct(_z(_ratio(C["HYG"], spy), 63), +1),
            "b": _pct(_dd(_ratio(C["HYG"], C["IEF"]), 63), -1),
            "c": _pct(C["HYG"].pct_change().rolling(21).corr(spy.pct_change()), +1),
            "d": _pct(_dd(_ratio(C["LQD"], C["IEF"]), 63), -1),
        }).mean(axis=1),
        "P2_Vol": pd.DataFrame({
            "a": _pct(_rv(spy, 63), +1),
            "b": _pct(C["^VIX"], +1),
            "c": _pct(_ratio(C["^VIX"], C["^VIX3M"]), +1),
            "d": _pct(_rv(spy, 21), +1),
        }).mean(axis=1),
        "P3_Corr": pd.DataFrame({
            "a": _pct(c21, +1),
            "b": _pct(c42, +1),
            "c": _pct(c21.clip(0) * _rv(spy, 21), +1),
        }).mean(axis=1),
        "P4_Rates": pd.DataFrame({
            "a": _pct(_rv(C["TLT"], 21), +1),
            "b": _pct(_z(C["^TNX"], 252), -1),
            "c": _pct(spy.pct_change(21) - C["TLT"].pct_change(21), -1),
        }).mean(axis=1),
        "P5_Breadth": pd.DataFrame({
            "a": _pct(_dd(spx, 63), -1),
            "b": _pct(b50, -1),
            "c": _pct(_rsi(spx, 14), -1),
        }).mean(axis=1),
        "P6_Cross": pd.DataFrame({
            "a": _pct(_z(C["DBC"], 63), -1),
            "b": _pct(_rsi(C["EEM"], 14), -1),
            "c": _pct(_z(_ratio(C["GLD"], spy), 63), +1),
        }).mean(axis=1),
    }, index=C.index)

    # --- TPC-Top (12 orthogonal indicators across 6 pillars) ---
    fr_p = pd.DataFrame({
        "P1_Credit": pd.DataFrame({
            "a": _pct(spx_near_hi - _ratio(C["HYG"], C["HYG"].rolling(63).max()), +1),
            "b": _pct(spx.pct_change(42) - _ratio(C["LQD"], C["IEF"]).pct_change(42), +1),
        }).mean(axis=1),
        "P2_Vol": pd.DataFrame({
            "a": _pct(_ratio(C["^VIX3M"], C["^VIX"]), +1),
            "b": _pct(-_z(C["^VIX"], 126), +1),
        }).mean(axis=1),
        "P3_Corr": pd.DataFrame({
            "a": _pct(-c21, +1),
            "b": _pct(-_z(c63, 126), +1),
        }).mean(axis=1),
        "P4_Rates": pd.DataFrame({
            "a": _pct(C["^TNX"].diff(63), +1),
            "b": _pct(-_dd(C["TLT"], 126), +1),
        }).mean(axis=1),
        "P5_Breadth": pd.DataFrame({
            "a": _pct(-_ratio(C["IWM"], spy).pct_change(42), +1),
            "b": _pct(_z(_ratio(C["XLU"], C["XLK"]), 63), +1),
        }).mean(axis=1),
        "P6_Cross": pd.DataFrame({
            "a": _pct(-_ratio(C["EEM"], spy).pct_change(42), +1),
            "b": _pct(_z(C["UUP"], 63), +1),
        }).mean(axis=1),
    }, index=C.index)

    def _agg(P, wdict):
        ws = pd.Series(wdict)
        den = P.notna().mul(ws, axis=1).sum(axis=1).replace(0, np.nan)
        return P.mul(ws, axis=1).sum(axis=1, min_count=1) / den

    tpc_bot = _agg(vb_p, VBOT_WEIGHTS)
    tpc_top = _agg(fr_p, FRAG_WEIGHTS)
    active = vb_p.notna().sum(axis=1)
    vstart = active[active >= 4].index[0]

    df = pd.DataFrame({
        "SPX": spx,
        "TPC_Bottom": tpc_bot,
        "TPC_Top": tpc_top,
        "Heat_Proxy": heat_proxy_norm,
        "Active_Pillars": active,
    }).loc[vstart:].dropna(subset=["TPC_Bottom", "TPC_Top"])

    dt = df.index[-1]
    mat_name, mat_desc = tpc_matrix(df["TPC_Bottom"].iloc[-1], df["TPC_Top"].iloc[-1])

    pillar_rows = []
    for k in ["P1_Credit", "P2_Vol", "P3_Corr", "P4_Rates", "P5_Breadth", "P6_Cross"]:
        bv = vb_p.loc[dt, k]
        tv = fr_p.loc[dt, k]
        pillar_rows.append({
            "key": k,
            "pillar": PILLAR_TAGS[k],
            "bot_wt": f"{int(round(VBOT_WEIGHTS[k]*100))}%",
            "bot_score": round(float(bv), 1) if pd.notna(bv) else None,
            "bot_status": bottom_status(bv),
            "top_wt": f"{int(round(FRAG_WEIGHTS[k]*100))}%",
            "top_score": round(float(tv), 1) if pd.notna(tv) else None,
            "top_status": top_status(tv),
        })

    return {
        "df": df,
        "latest_date": str(dt.date()),
        "latest_spx": float(df["SPX"].iloc[-1]),
        "latest_spx_chg": float((df["SPX"].iloc[-1] / df["SPX"].iloc[-2] - 1.0) * 100),
        "latest_bottom": float(df["TPC_Bottom"].iloc[-1]),
        "latest_bottom_prev": float(df["TPC_Bottom"].iloc[-2]),
        "latest_bottom_status": bottom_status(df["TPC_Bottom"].iloc[-1]),
        "latest_top": float(df["TPC_Top"].iloc[-1]),
        "latest_top_prev": float(df["TPC_Top"].iloc[-2]),
        "latest_top_status": top_status(df["TPC_Top"].iloc[-1]),
        "latest_active": int(df["Active_Pillars"].iloc[-1]),
        "matrix_name": mat_name,
        "matrix_desc": mat_desc,
        "pillar_rows": pillar_rows,
    }


if __name__ == "__main__":
    r = compute_tpc_core()
    print(f"TPC-Core OK | {r['latest_date']} | SPX {r['latest_spx']:,.2f} ({r['latest_spx_chg']:+.2f}%) | TPC-Bottom {r['latest_bottom']:.1f} ({r['latest_bottom_status']}) | TPC-Top {r['latest_top']:.1f} ({r['latest_top_status']}) | TPC-Matrix: {r['matrix_name']}")
