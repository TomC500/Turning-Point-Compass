"""TPC-Heat: 40-vs-40 High-Heat vs. Defensive Rotation Engine (Zero Hindsight).

Supports both automatic quant volatility/beta screening ("mode": "auto") and
manual user-edited ticker lists ("mode": "manual") stored in baskets.json.
No Gemini API key or external LLM service is required.
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
BASKETS_PATH = os.path.join(BASE_DIR, "baskets.json")
HISTORY_PATH = os.path.join(BASE_DIR, "baskets_history.json")

# Curated liquid US large/mega-cap pool (~108 names across AI/semis/cloud/high-beta & staples/utilities/healthcare/defense/low-vol)
STOCK_POOL = [
    # AI / Semis / Cloud / High-Beta Growth (~54)
    "NVDA", "AMD", "AVGO", "MRVL", "MU", "SMCI", "ARM", "INTC", "QCOM", "KLAC",
    "LRCX", "AMAT", "TSM", "MSFT", "AAPL", "META", "AMZN", "GOOGL", "TSLA", "NFLX",
    "PLTR", "CRWD", "PANW", "SNOW", "DDOG", "NET", "MDB", "ZS", "NOW", "CRM",
    "ORCL", "ADBE", "INTU", "UBER", "DASH", "ABNB", "COIN", "HOOD", "SQ", "PYPL",
    "SHOP", "RBLX", "U", "SNAP", "PINS", "ROKU", "APP", "DELL", "VRT", "VST",
    "CEG", "ANET", "ON", "MSTR",
    # Defensive / Staples / Utilities / Healthcare / Low-Vol / Defense (~54)
    "PG", "KO", "PEP", "WMT", "COST", "CL", "KMB", "GIS", "CPB", "SJM",
    "MDLZ", "HSY", "KR", "SYY", "TGT", "DG", "DLTR", "PM", "MO",
    "NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "ED", "WEC",
    "JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "BMY", "TMO", "ABT", "MDT",
    "CVS", "CI", "HUM", "GILD", "AMGN", "REGN", "VRTX",
    "LMT", "NOC", "RTX", "GD", "VZ", "T", "WM", "RSG", "BRK-B",
]
STOCK_POOL = list(dict.fromkeys(STOCK_POOL))


def parse_ticker_list(raw: str) -> list[str]:
    """Parse comma-, space-, semicolon-, or newline-separated tickers cleanly."""
    if not raw:
        return []
    tokens = re.split(r"[\s,;]+", raw.strip())
    out = []
    seen = set()
    for tok in tokens:
        t = tok.strip().lstrip("$").upper()
        if not t:
            continue
        if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", t):
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def load_baskets() -> dict | None:
    """Load baskets.json if present, normalizing schema fields safely."""
    if not os.path.exists(BASKETS_PATH):
        return None
    with open(BASKETS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("mode", "auto")
    data.setdefault("updated_at", data.get("as_of", datetime.now(timezone.utc).strftime("%Y-%m-%d")))
    data.setdefault("notes", "")
    data.setdefault("high_heat", [])
    data.setdefault("defensive", [])
    return data


def _custom_tickers_from_baskets() -> list[str]:
    b = load_baskets()
    if not b:
        return []
    hh = [x["ticker"] if isinstance(x, dict) else str(x) for x in b.get("high_heat", [])]
    df = [x["ticker"] if isinstance(x, dict) else str(x) for x in b.get("defensive", [])]
    return list(dict.fromkeys(hh + df))


def _download_pool_prices(tickers: list[str], period: str = "2y", force: bool = False) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    pq_path = os.path.join(CACHE_DIR, "heat_pool_close.parquet")
    today_str = datetime.now().strftime("%Y-%m-%d")
    meta_path = os.path.join(CACHE_DIR, "heat_meta.json")
    all_t = list(dict.fromkeys(list(tickers) + ["SPY"]))

    if os.path.exists(pq_path) and os.path.exists(meta_path) and not force:
        try:
            m = json.load(open(meta_path, encoding="utf-8"))
            cached = pd.read_parquet(pq_path)
            if m.get("fetched_date") == today_str:
                missing_from_cache = [t for t in all_t if t not in cached.columns]
                if not missing_from_cache:
                    return cached
                # Check if previously attempted and unavailable today
                checked = set(m.get("attempted_tickers", cached.columns.tolist()))
                to_fetch = [t for t in missing_from_cache if t not in checked]
                if not to_fetch:
                    return cached
                # Fetch only the newly added custom tickers
                raw_extra = yf.download(to_fetch, period=period, auto_adjust=True, progress=False, group_by="ticker", threads=True)
                cols_extra = _extract_closes(raw_extra, to_fetch, min_len=63)
                if cols_extra:
                    for k, s in cols_extra.items():
                        cached[k] = s
                    cached = cached.sort_index()
                    cached.to_parquet(pq_path)
                m["attempted_tickers"] = sorted(checked.union(to_fetch))
                m["tickers"] = len(cached.columns)
                json.dump(m, open(meta_path, "w", encoding="utf-8"), indent=2)
                return cached
        except Exception:
            pass

    raw = yf.download(all_t, period=period, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    cols = _extract_closes(raw, all_t, min_len=63)
    df = pd.DataFrame(cols).sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_parquet(pq_path)
    json.dump(
        {
            "fetched_date": today_str,
            "tickers": len(cols),
            "attempted_tickers": all_t,
            "end": str(df.index.max().date()) if len(df) else today_str,
        },
        open(meta_path, "w", encoding="utf-8"),
        indent=2,
    )
    return df


def _extract_closes(raw: pd.DataFrame, tickers: list[str], min_len: int = 63) -> dict[str, pd.Series]:
    cols = {}
    if raw is None or len(raw) == 0:
        return cols
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t in lvl0 and "Close" in raw[t].columns:
                s = raw[t]["Close"].dropna()
                if len(s) >= min_len:
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    cols[t] = s
    elif len(tickers) == 1 and "Close" in raw.columns:
        s = raw["Close"].dropna()
        if len(s) >= min_len:
            s.index = pd.to_datetime(s.index).tz_localize(None)
            cols[tickers[0]] = s
    return cols


def _compute_ticker_stats(prices: pd.DataFrame, tickers: list[str]) -> tuple[list[dict], list[str]]:
    """Compute trailing 63d vol, beta vs SPY, 21d/42d returns for each ticker."""
    if "SPY" not in prices.columns:
        return [], list(tickers)
    spy_r = prices["SPY"].pct_change()
    spy_var63 = spy_r.rolling(63).var().iloc[-1]

    rows = []
    missing = []
    for t in tickers:
        if t == "SPY":
            continue
        if t not in prices.columns:
            missing.append(t)
            continue
        s = prices[t].dropna()
        if len(s) < 63:
            missing.append(t)
            continue
        r = s.pct_change()
        vol63 = float(r.tail(63).std() * np.sqrt(252) * 100)
        cov63 = float(r.tail(63).cov(spy_r.reindex(r.index).tail(63)))
        beta63 = float(cov63 / spy_var63) if spy_var63 > 0 else 1.0
        ret21 = float((s.iloc[-1] / s.iloc[-22] - 1.0) * 100) if len(s) >= 22 else 0.0
        ret42 = float((s.iloc[-1] / s.iloc[-43] - 1.0) * 100) if len(s) >= 43 else 0.0
        rows.append({
            "ticker": t,
            "vol63": round(vol63, 1),
            "beta63": round(beta63, 2),
            "ret21": round(ret21, 2),
            "ret42": round(ret42, 2),
        })

    if rows:
        rdf = pd.DataFrame(rows)
        vs = rdf["vol63"].std()
        bs = rdf["beta63"].std()
        vz = (rdf["vol63"] - rdf["vol63"].mean()) / vs if vs and vs > 0 else 0.0
        bz = (rdf["beta63"] - rdf["beta63"].mean()) / bs if bs and bs > 0 else 0.0
        rdf["heat_score"] = (0.5 * vz + 0.5 * bz).round(3)
        rows = rdf.to_dict(orient="records")
    return rows, missing


def _append_history(payload: dict) -> None:
    hist = []
    if os.path.exists(HISTORY_PATH):
        try:
            hist = json.load(open(HISTORY_PATH, encoding="utf-8"))
        except Exception:
            hist = []
    as_of = payload["as_of"]
    mode = payload.get("mode", "auto")
    hist = [h for h in hist if not (h.get("as_of") == as_of and h.get("mode", "auto") == mode)]
    hist.append({
        "as_of": as_of,
        "updated_at": payload.get("updated_at"),
        "mode": mode,
        "notes": payload.get("notes", ""),
        "high_heat_tickers": [x["ticker"] if isinstance(x, dict) else str(x) for x in payload["high_heat"]],
        "defensive_tickers": [x["ticker"] if isinstance(x, dict) else str(x) for x in payload["defensive"]],
    })
    json.dump(hist, open(HISTORY_PATH, "w", encoding="utf-8"), indent=2)


def save_manual_baskets(hh_raw: str | list[str], def_raw: str | list[str], notes: str = "", force_refresh: bool = True) -> tuple[dict, list[str]]:
    """Save user-supplied High-Heat and Defensive lists to baskets.json with mode='manual'.

    Returns (payload, missing_tickers). Invalid/missing tickers are skipped cleanly without crashing.
    """
    hh_list = parse_ticker_list(hh_raw) if isinstance(hh_raw, str) else parse_ticker_list(" ".join(hh_raw))
    def_list = parse_ticker_list(def_raw) if isinstance(def_raw, str) else parse_ticker_list(" ".join(def_raw))

    if not hh_list or not def_list:
        raise ValueError("Both High-Heat and Defensive baskets must contain at least 1 valid ticker.")

    combined = list(dict.fromkeys(STOCK_POOL + hh_list + def_list))
    prices = _download_pool_prices(combined, period="2y", force=force_refresh)

    # Stats computed across all valid user tickers
    hh_rows, hh_missing = _compute_ticker_stats(prices, hh_list)
    def_rows, def_missing = _compute_ticker_stats(prices, def_list)
    missing = list(dict.fromkeys(hh_missing + def_missing))

    # Preserve user ordering in the saved rows
    hh_rows_map = {r["ticker"]: r for r in hh_rows}
    def_rows_map = {r["ticker"]: r for r in def_rows}
    hh_final = [hh_rows_map[t] for t in hh_list if t in hh_rows_map]
    def_final = [def_rows_map[t] for t in def_list if t in def_rows_map]

    if not hh_final or not def_final:
        raise ValueError(f"Could not load price data for one of the baskets. Missing: {', '.join(missing)}")

    as_of = str(prices.index.max().date())
    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "mode": "manual",
        "as_of": as_of,
        "updated_at": updated_at,
        "notes": notes.strip(),
        "pool_screened": int(len(hh_final) + len(def_final)),
        "high_heat": hh_final,
        "defensive": def_final,
    }
    json.dump(payload, open(BASKETS_PATH, "w", encoding="utf-8"), indent=2)
    _append_history(payload)
    return payload, missing


def screen_and_save_baskets(prices: pd.DataFrame, force_rebalance: bool = False, force_override_manual: bool = False) -> dict:
    """Screen trailing 63d realized vol + beta vs SPY to select 40 High-Heat and 40 Defensive names.

    Respects mode='manual' unless force_override_manual=True.
    """
    existing = load_baskets()
    if existing is not None:
        if existing.get("mode") == "manual" and not force_override_manual:
            return existing
        if not force_rebalance and not force_override_manual:
            return existing

    spy_r = prices["SPY"].pct_change()
    spy_var63 = spy_r.rolling(63).var().iloc[-1]

    rows = []
    for t in prices.columns:
        if t == "SPY" or t not in STOCK_POOL:
            continue
        s = prices[t].dropna()
        if len(s) < 252:
            continue
        r = s.pct_change()
        vol63 = float(r.tail(63).std() * np.sqrt(252) * 100)
        cov63 = float(r.tail(63).cov(spy_r.reindex(r.index).tail(63)))
        beta63 = float(cov63 / spy_var63) if spy_var63 > 0 else 1.0
        ret21 = float((s.iloc[-1] / s.iloc[-22] - 1.0) * 100) if len(s) >= 22 else 0.0
        ret42 = float((s.iloc[-1] / s.iloc[-43] - 1.0) * 100) if len(s) >= 43 else 0.0
        rows.append({"ticker": t, "vol63": round(vol63, 1), "beta63": round(beta63, 2), "ret21": round(ret21, 2), "ret42": round(ret42, 2)})

    rdf = pd.DataFrame(rows)
    vz = (rdf["vol63"] - rdf["vol63"].mean()) / rdf["vol63"].std()
    bz = (rdf["beta63"] - rdf["beta63"].mean()) / rdf["beta63"].std()
    rdf["heat_score"] = (0.5 * vz + 0.5 * bz).round(3)
    rdf = rdf.sort_values("heat_score", ascending=False).reset_index(drop=True)

    high_heat = rdf.head(40).to_dict(orient="records")
    defensive = rdf.tail(40).sort_values("heat_score", ascending=True).to_dict(orient="records")

    as_of = str(prices.index.max().date())
    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "mode": "auto",
        "as_of": as_of,
        "updated_at": updated_at,
        "notes": "Auto-screened via 63d realized volatility + beta vs SPY.",
        "pool_screened": int(len(rdf)),
        "high_heat": high_heat,
        "defensive": defensive,
    }
    json.dump(payload, open(BASKETS_PATH, "w", encoding="utf-8"), indent=2)
    _append_history(payload)
    return payload


def classify_regime(hh_21d: float, def_21d: float) -> tuple[str, str]:
    if hh_21d < 0 and def_21d >= 0:
        return "True Rotation", "Defensive rising while High-Heat falls (pre-drop caution)."
    if hh_21d < 0 and def_21d < 0:
        return "Broad Liquidation", "Both baskets falling together (systemic V-bottom stress)."
    if hh_21d >= 0 and def_21d > hh_21d:
        return "Defensive Lead", "Both rising, but Defensive outperforming High-Heat."
    return "Risk-On Rally", "High-Heat leading Defensive higher (healthy risk appetite)."


def compute_tpc_heat(force_refresh: bool = False, force_rebalance: bool = False, force_override_manual: bool = False) -> dict:
    extra_ticks = _custom_tickers_from_baskets()
    all_ticks = list(dict.fromkeys(STOCK_POOL + extra_ticks))
    prices = _download_pool_prices(all_ticks, period="2y", force=force_refresh)
    baskets = screen_and_save_baskets(prices, force_rebalance=force_rebalance, force_override_manual=force_override_manual)

    raw_hh = [x["ticker"] if isinstance(x, dict) else str(x) for x in baskets.get("high_heat", [])]
    raw_df = [x["ticker"] if isinstance(x, dict) else str(x) for x in baskets.get("defensive", [])]

    hh_ticks = [t for t in raw_hh if t in prices.columns]
    df_ticks = [t for t in raw_df if t in prices.columns]
    missing_hh = [t for t in raw_hh if t not in prices.columns]
    missing_def = [t for t in raw_df if t not in prices.columns]

    hh_ret = prices[hh_ticks].pct_change().mean(axis=1).fillna(0.0)
    def_ret = prices[df_ticks].pct_change().mean(axis=1).fillna(0.0)

    hh_idx = (1.0 + hh_ret).cumprod()
    def_idx = (1.0 + def_ret).cumprod()
    hh_idx = hh_idx / hh_idx.iloc[0] * 100.0
    def_idx = def_idx / def_idx.iloc[0] * 100.0

    rot_ratio = hh_idx / def_idx.replace(0, np.nan)
    roc21 = float((rot_ratio.iloc[-1] / rot_ratio.iloc[-22] - 1.0) * 100) if len(rot_ratio) >= 22 else 0.0
    roc42 = float((rot_ratio.iloc[-1] / rot_ratio.iloc[-43] - 1.0) * 100) if len(rot_ratio) >= 43 else 0.0
    roc63 = float((rot_ratio.iloc[-1] / rot_ratio.iloc[-64] - 1.0) * 100) if len(rot_ratio) >= 64 else 0.0

    z63 = float((rot_ratio.iloc[-1] - rot_ratio.tail(63).mean()) / rot_ratio.tail(63).std())
    risk_off_pct = float(((-rot_ratio).rolling(min(504, len(rot_ratio)), min_periods=63).rank(pct=True) * 100.0).iloc[-1])

    hh_21_all = (prices[hh_ticks].iloc[-1] / prices[hh_ticks].iloc[-22] - 1.0) * 100
    def_21_all = (prices[df_ticks].iloc[-1] / prices[df_ticks].iloc[-22] - 1.0) * 100
    hh_42_all = (prices[hh_ticks].iloc[-1] / prices[hh_ticks].iloc[-43] - 1.0) * 100
    def_42_all = (prices[df_ticks].iloc[-1] / prices[df_ticks].iloc[-43] - 1.0) * 100

    breadth_def_21 = float((def_21_all > hh_21_all.median()).mean() * 100)
    breadth_def_42 = float((def_42_all > hh_42_all.median()).mean() * 100)

    hh_21_avg = float((hh_idx.iloc[-1] / hh_idx.iloc[-22] - 1.0) * 100)
    def_21_avg = float((def_idx.iloc[-1] / def_idx.iloc[-22] - 1.0) * 100)
    signal_name, signal_desc = classify_regime(hh_21_avg, def_21_avg)

    top_hh = hh_21_all.dropna().nlargest(5).round(2).to_dict()
    bot_hh = hh_21_all.dropna().nsmallest(5).round(2).to_dict()
    top_def = def_21_all.dropna().nlargest(5).round(2).to_dict()

    return {
        "as_of": baskets.get("as_of", str(prices.index.max().date())),
        "updated_at": baskets.get("updated_at", ""),
        "mode": baskets.get("mode", "auto"),
        "notes": baskets.get("notes", ""),
        "hh_count": len(hh_ticks),
        "def_count": len(df_ticks),
        "missing_hh": missing_hh,
        "missing_def": missing_def,
        "hh_curve": hh_idx,
        "def_curve": def_idx,
        "rot_ratio": rot_ratio,
        "roc21": round(roc21, 2),
        "roc42": round(roc42, 2),
        "roc63": round(roc63, 2),
        "z63": round(z63, 2),
        "risk_off_pct": round(risk_off_pct, 1),
        "hh_21d_avg": round(hh_21_avg, 2),
        "def_21d_avg": round(def_21_avg, 2),
        "breadth_def_21": round(breadth_def_21, 1),
        "breadth_def_42": round(breadth_def_42, 1),
        "signal_name": signal_name,
        "signal_desc": signal_desc,
        "top_hh_21d": top_hh,
        "bot_hh_21d": bot_hh,
        "top_def_21d": top_def,
        "baskets": baskets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TPC-Heat basket check or auto rebalance.")
    parser.add_argument("--force", action="store_true", help="Override mode='manual' and re-run the auto 40+40 screener.")
    parser.add_argument("--refresh", action="store_true", help="Force fresh Yahoo Finance download.")
    args = parser.parse_args()

    existing = load_baskets()
    if existing and existing.get("mode") == "manual" and not args.force:
        print(f"TPC-Heat SKIPPED rebalance | baskets.json is in mode='manual' (updated {existing.get('updated_at')}). Pass --force to overwrite.")
        res = compute_tpc_heat(force_refresh=args.refresh, force_rebalance=False, force_override_manual=False)
    else:
        res = compute_tpc_heat(force_refresh=args.refresh or args.force, force_rebalance=True, force_override_manual=args.force)

    print(f"TPC-Heat OK | mode={res['mode']} | As of {res['as_of']} | {res['hh_count']} vs {res['def_count']}")
    print(f"  HH 21d: {res['hh_21d_avg']:+.2f}% | Def 21d: {res['def_21d_avg']:+.2f}% | Signal: {res['signal_name']}")
    print(f"  Ratio ROC 21/42/63d: {res['roc21']:+.2f}% / {res['roc42']:+.2f}% / {res['roc63']:+.2f}% | Z63: {res['z63']:+.2f} | Risk-Off Pct: {res['risk_off_pct']:.1f}")
    print(f"  Def > HH median breadth: 21d={res['breadth_def_21']:.1f}% | 42d={res['breadth_def_42']:.1f}%")
