"""TPC-Web: Generates standalone interactive index.html combining all 4 TPC modules
plus a browser-based Settings panel to edit & export baskets.json for GitHub Pages.
"""
import html as htmllib
import json
import os
from datetime import datetime, timezone

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from indicator_core import compute_tpc_core
from tpc_heat import compute_tpc_heat

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def build_index_html(out_path=None, force_refresh=False):
    if out_path is None:
        out_path = os.path.join(BASE_DIR, "index.html")
    core = compute_tpc_core(force_refresh=force_refresh)
    heat = compute_tpc_heat(force_refresh=force_refresh)
    df = core["df"]

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.055,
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
        height=760, hovermode="x unified", margin=dict(l=42, r=18, t=44, b=36),
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5),
        paper_bgcolor="#fff", plot_bgcolor="#fff",
        xaxis3=dict(rangeselector=dict(buttons=[
            dict(count=1, label="1Y", step="year", stepmode="backward"),
            dict(count=2, label="2Y", step="year", stepmode="backward"),
            dict(count=5, label="5Y", step="year", stepmode="backward"),
            dict(step="all", label="ALL"),
        ])),
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    p_rows = "".join(
        f"<tr><td><b>{htmllib.escape(p['pillar'])}</b></td>"
        f"<td class='num'>{p['bot_wt']}</td><td class='num'><b>{p['bot_score']:.1f}</b> ({p['bot_status']})</td>"
        f"<td class='num'>{p['top_wt']}</td><td class='num'><b>{p['top_score']:.1f}</b> ({p['top_status']})</td></tr>"
        for p in core["pillar_rows"]
    )
    built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    baskets = heat["baskets"]
    hh_tickers = [x["ticker"] if isinstance(x, dict) else str(x) for x in baskets.get("high_heat", [])]
    def_tickers = [x["ticker"] if isinstance(x, dict) else str(x) for x in baskets.get("defensive", [])]
    cur_hh_str = ", ".join(hh_tickers)
    cur_def_str = ", ".join(def_tickers)
    cur_mode = baskets.get("mode", "auto")
    cur_notes = baskets.get("notes", "")
    as_of = heat["as_of"]

    # Pass safe JSON metadata for JS export
    meta_json = json.dumps({"as_of": as_of, "today": today_iso})

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Turning-Point Compass (TPC)</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f8f9fa;color:#111827;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:26px 18px 50px}}h1{{margin:0 0 6px;font-size:26px}}.sub{{margin:0 0 18px;color:#4b5563;font-size:14px}}
.kpis{{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin-bottom:18px}}@media(max-width:900px){{.kpis{{grid-template-columns:repeat(2,1fr)}}}}
.kpi{{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:12px 14px}}.lbl{{font-size:11px;color:#6b7280;text-transform:uppercase}}.val{{font-size:20px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}}.subv{{font-size:12px;color:#4b5563}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:16px;padding:18px;margin-bottom:16px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}th,td{{text-align:left;padding:9px 10px;border-bottom:1px solid #eef0f2}}th{{font-size:12px;color:#6b7280;text-transform:uppercase}}.num{{white-space:nowrap;font-variant-numeric:tabular-nums}}
.settings-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:10px}}@media(max-width:800px){{.settings-grid{{grid-template-columns:1fr}}}}
textarea,input[type=text]{{width:100%;border:1px solid #d1d5db;border-radius:10px;padding:10px;font:13.5px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#fbfcfd;color:#111827}}
textarea{{min-height:150px;resize:vertical}}
.btn-row{{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;align-items:center}}
button{{border:1px solid #d1d5db;background:#fff;color:#111827;border-radius:10px;padding:9px 14px;font:600 13.5px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;cursor:pointer}}
button.primary{{background:#111827;color:#fff;border-color:#111827}}
button:hover{{opacity:0.9}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;background:#eef2ff;color:#3730a3}}
.steps{{margin:14px 0 0;padding:12px 14px;background:#f3f4f6;border-radius:12px;font-size:13px;color:#374151;line-height:1.55}}
.cnt{{font-size:12px;color:#4b5563;margin-top:4px}}
.status{{font-size:13px;color:#065f46;font-weight:600}}
</style></head><body><div class="wrap">
<h1>Turning-Point Compass (TPC)</h1>
<p class="sub">Latest close: <b>{core['latest_date']}</b> · Built: {built_utc} · TPC-Bottom, TPC-Top, TPC-Matrix &amp; TPC-Heat ({heat['hh_count']} vs {heat['def_count']}, mode: <span class="badge">{htmllib.escape(cur_mode)}</span>).</p>
<div class="kpis">
  <div class="kpi"><div class="lbl">S&amp;P 500</div><div class="val">{core['latest_spx']:,.2f}</div><div class="subv">{core['latest_spx_chg']:+.2f}% daily</div></div>
  <div class="kpi"><div class="lbl">TPC-Bottom</div><div class="val" style="color:#008052">{core['latest_bottom']:.1f}</div><div class="subv">{core['latest_bottom_status']}</div></div>
  <div class="kpi"><div class="lbl">TPC-Top</div><div class="val" style="color:#b45309">{core['latest_top']:.1f}</div><div class="subv">{core['latest_top_status']}</div></div>
  <div class="kpi"><div class="lbl">TPC-Matrix</div><div class="val" style="font-size:16px">{core['matrix_name']}</div><div class="subv">B≥75 / T≥70</div></div>
  <div class="kpi"><div class="lbl">TPC-Heat</div><div class="val" style="font-size:16px">{heat['signal_name']}</div><div class="subv">ROC21 {heat['roc21']:+.1f}%</div></div>
  <div class="kpi"><div class="lbl">Active Pillars</div><div class="val">{core['latest_active']} / 6</div><div class="subv">Zero backfill</div></div>
</div>
<div class="card">{chart_html}</div>
<div class="card"><h2 style="margin:0 0 10px;font-size:18px">6-Pillar Breakdown (P1–P6)</h2>
<table><thead><tr><th>Pillar</th><th>Bot Wt</th><th>TPC-Bottom</th><th>Top Wt</th><th>TPC-Top</th></tr></thead><tbody>{p_rows}</tbody></table></div>
<div class="card"><h2 style="margin:0 0 8px;font-size:18px">TPC-Heat Live Snapshot ({heat['as_of']} · {heat['hh_count']} vs {heat['def_count']})</h2>
<p style="margin:0"><b>High-Heat 21d avg:</b> {heat['hh_21d_avg']:+.2f}% · <b>Defensive 21d avg:</b> {heat['def_21d_avg']:+.2f}% · <b>Def &gt; HH Median Breadth (21d/42d):</b> {heat['breadth_def_21']:.1f}% / {heat['breadth_def_42']:.1f}% · <b>Risk-Off Pct:</b> {heat['risk_off_pct']:.1f}/100</p></div>

<div class="card" id="settings">
  <h2 style="margin:0 0 6px;font-size:18px">Settings / Update 40-vs-40 Lists</h2>
  <p style="margin:0 0 8px;color:#4b5563;font-size:13.5px">Paste comma-, space-, semicolon-, or newline-separated tickers below. No API key required. Exporting sets <code>"mode": "manual"</code> so monthly auto-rebalancing will not overwrite your custom lists.</p>
  <div class="settings-grid">
    <div>
      <label for="hhBox"><b>High-Heat / Volatile Basket</b></label>
      <textarea id="hhBox">{htmllib.escape(cur_hh_str)}</textarea>
      <div class="cnt" id="hhCount"></div>
    </div>
    <div>
      <label for="defBox"><b>Defensive Basket</b></label>
      <textarea id="defBox">{htmllib.escape(cur_def_str)}</textarea>
      <div class="cnt" id="defCount"></div>
    </div>
  </div>
  <div style="margin-top:10px">
    <label for="notesBox"><b>Notes (optional)</b></label>
    <input type="text" id="notesBox" value="{htmllib.escape(cur_notes)}" placeholder="e.g., Custom AI/semis vs. staples/utilities list">
  </div>
  <div class="btn-row">
    <button type="button" class="primary" id="dlBtn">Download baskets.json</button>
    <button type="button" id="copyBtn">Copy baskets.json</button>
    <span class="status" id="exportStatus"></span>
  </div>
  <div class="steps">
    <b>How to update your live GitHub Pages site (3 steps):</b><br>
    1. Click <b>Download baskets.json</b> above (it exports clean, uppercase, deduplicated tickers with <code>"mode": "manual"</code>).<br>
    2. Open your GitHub repo in the browser, click <b>Add file → Upload files</b>, and drag &amp; drop the downloaded <code>baskets.json</code> to replace the existing file.<br>
    3. Click <b>Commit changes</b> — <code>update_dashboard.yml</code> will automatically rebuild this page with your custom tickers on the next run (or trigger it manually under the <b>Actions</b> tab).
  </div>
</div>
</div>
<script>
(function() {{
  const META = {meta_json};
  const hhBox = document.getElementById("hhBox");
  const defBox = document.getElementById("defBox");
  const notesBox = document.getElementById("notesBox");
  const hhCount = document.getElementById("hhCount");
  const defCount = document.getElementById("defCount");
  const statusEl = document.getElementById("exportStatus");

  function parseTickers(raw) {{
    const parts = (raw || "").trim().split(/[\\s,;]+/);
    const seen = new Set();
    const out = [];
    for (const p of parts) {{
      const t = p.trim().replace(/^\\$+/, "").toUpperCase();
      if (!t || !/^[A-Z0-9.\\-]{{1,10}}$/.test(t)) continue;
      if (!seen.has(t)) {{ seen.add(t); out.push(t); }}
    }}
    return out;
  }}

  function updateCounts() {{
    const hh = parseTickers(hhBox.value);
    const df = parseTickers(defBox.value);
    hhCount.textContent = "Live count: " + hh.length + " unique tickers";
    defCount.textContent = "Live count: " + df.length + " unique tickers";
  }}

  function buildJson() {{
    const hh = parseTickers(hhBox.value);
    const df = parseTickers(defBox.value);
    const payload = {{
      mode: "manual",
      as_of: META.today,
      updated_at: new Date().toISOString().replace(/\\.\\d{{3}}Z$/, "Z"),
      notes: (notesBox.value || "").trim(),
      pool_screened: hh.length + df.length,
      high_heat: hh.map(t => ({{ ticker: t }})),
      defensive: df.map(t => ({{ ticker: t }}))
    }};
    return JSON.stringify(payload, null, 2);
  }}

  hhBox.addEventListener("input", updateCounts);
  defBox.addEventListener("input", updateCounts);
  updateCounts();

  document.getElementById("dlBtn").addEventListener("click", function() {{
    const jsonStr = buildJson();
    const blob = new Blob([jsonStr], {{ type: "application/json" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "baskets.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    statusEl.textContent = "Downloaded baskets.json (mode: manual)";
  }});

  document.getElementById("copyBtn").addEventListener("click", function() {{
    const jsonStr = buildJson();
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(jsonStr).then(function() {{
        statusEl.textContent = "Copied baskets.json to clipboard!";
      }}).catch(function() {{
        statusEl.textContent = "Copy blocked — please use Download baskets.json.";
      }});
    }} else {{
      statusEl.textContent = "Copy not supported — please use Download baskets.json.";
    }}
  }});
}})();
</script>
</body></html>"""
    open(out_path, "w", encoding="utf-8").write(page)
    return out_path


if __name__ == "__main__":
    p = build_index_html()
    print(f"Built {p} ({os.path.getsize(p)/1024:.1f} KB)")
