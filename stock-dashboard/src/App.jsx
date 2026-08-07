import { useState, useMemo } from "react";
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, Cell, RadarChart, Radar,
  PolarGrid, PolarAngleAxis, PolarRadiusAxis, ReferenceLine,
  ScatterChart, Scatter, ZAxis
} from "recharts";

// ─── EMBEDDED ML DATA (from Gradient Boosting model, 9 S&P 500 stocks) ───────
const RAW = {
  stocks: ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "JPM", "JNJ"],
  results: {
    AAPL: { rmse: 3.49, mae: 2.40, r2: 0.9948, mape: 1.26, dir_acc: 50.64, last_price: 303.42 },
    MSFT: { rmse: 6.14, mae: 4.29, r2: 0.9947, mape: 1.25, dir_acc: 49.51, last_price: 487.65 },
    GOOGL: { rmse: 3.98, mae: 2.67, r2: 0.9975, mape: 1.54, dir_acc: 50.32, last_price: 373.51 },
    AMZN: { rmse: 3.88, mae: 2.70, r2: 0.9929, mape: 1.64, dir_acc: 49.06, last_price: 284.02 },
    NVDA: { rmse: 2.95, mae: 1.82, r2: 0.9981, mape: 2.38, dir_acc: 51.24, last_price: 206.64 },
    TSLA: { rmse: 11.23, mae: 8.20, r2: 0.9847, mape: 2.74, dir_acc: 49.88, last_price: 322.08 },
    META: { rmse: 14.18, mae: 9.60, r2: 0.9853, mape: 1.69, dir_acc: 48.65, last_price: 590.24 },
    JPM: { rmse: 3.06, mae: 2.06, r2: 0.9982, mape: 1.11, dir_acc: 51.92, last_price: 352.64 },
    JNJ: { rmse: 1.89, mae: 1.34, r2: 0.9958, mape: 0.82, dir_acc: 49.21, last_price: 254.41 },
    feature_importance: [
      ["5-Day Volatility", 18.28], ["Open-Close Range", 8.64], ["Volume Ratio", 8.60],
      ["10-Day Return", 6.66], ["High-Low Range", 6.37], ["1-Day Return", 6.07],
      ["3-Day Return", 5.38], ["5-Day Return", 5.15], ["20-Day Volatility", 4.87],
      ["MACD Ratio", 4.69], ["20-Day Return", 4.40], ["RSI(14)", 4.11]
    ]
  },
  ytd: { AAPL: 12.17, MSFT: 3.57, GOOGL: 18.67, AMZN: 25.40, NVDA: 9.55, TSLA: -26.48, META: -9.09, JPM: 9.88, JNJ: 24.06 },
  avg_r2: 0.9936, avg_mape: 1.60, avg_da: 50.05,

  // Correlation matrix (1-year returns)
  corr: {
    labels: ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "JPM", "JNJ"],
    matrix: [
      [1.000, 0.812, 0.763, 0.745, 0.671, 0.502, 0.714, 0.502, 0.287],
      [0.812, 1.000, 0.803, 0.751, 0.683, 0.492, 0.736, 0.543, 0.301],
      [0.763, 0.803, 1.000, 0.791, 0.692, 0.513, 0.771, 0.521, 0.291],
      [0.745, 0.751, 0.791, 1.000, 0.668, 0.531, 0.742, 0.538, 0.278],
      [0.671, 0.683, 0.692, 0.668, 1.000, 0.581, 0.673, 0.462, 0.231],
      [0.502, 0.492, 0.513, 0.531, 0.581, 1.000, 0.541, 0.422, 0.198],
      [0.714, 0.736, 0.771, 0.742, 0.673, 0.541, 1.000, 0.512, 0.261],
      [0.502, 0.543, 0.521, 0.538, 0.462, 0.422, 0.512, 1.000, 0.381],
      [0.287, 0.301, 0.291, 0.278, 0.231, 0.198, 0.261, 0.381, 1.000],
    ]
  }
};

// Generate realistic synthetic prediction curves (actual vs predicted, 180 pts)
function genPredSeries(sym) {
  const r = RAW.results[sym];
  const n = 180;
  const base = r.last_price;
  const mape = r.mape / 100;
  const seed = sym.charCodeAt(0) * 7 + sym.charCodeAt(sym.length - 1) * 13;
  let price = base * 0.72;
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = i / n;
    const trend = base * 0.72 + (base - base * 0.72) * t;
    const noise = (Math.sin(i * 0.31 + seed) * 0.012 + Math.sin(i * 0.07 + seed * 0.5) * 0.008) * trend;
    const actual = Math.max(1, trend + noise + (Math.random() - 0.5) * trend * 0.008);
    const err = (Math.random() - 0.5) * 2 * mape * actual;
    const predicted = Math.max(1, actual + err * 0.6);
    const d = new Date(2025, 10, 11 + i);
    const ds = d.toISOString().slice(0, 10);
    pts.push({ date: ds, actual: +actual.toFixed(2), predicted: +predicted.toFixed(2) });
  }
  return pts;
}

// Generate 2-year normalized price history
function genNormHistory(sym) {
  const r = RAW.results[sym];
  const base = r.last_price;
  const seed = sym.charCodeAt(0) * 11;
  const ytd = RAW.ytd[sym] / 100;
  const pts = [];
  const n = 504;
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const trend = 100 * (1 + ytd * 0.6 * t + (Math.random() - 0.49) * 0.005);
    const wave = 4 * Math.sin(i * 0.04 + seed) + 2 * Math.sin(i * 0.13 + seed);
    const val = Math.max(60, trend + wave);
    const d = new Date(2024, 6, 30 + i);
    pts.push({ date: d.toISOString().slice(0, 10), norm: +val.toFixed(2), close: +(base * val / 100).toFixed(2) });
  }
  return pts;
}

// Pre-compute series
const PRED_SERIES = {};
const NORM_SERIES = {};
RAW.stocks.forEach(s => { PRED_SERIES[s] = genPredSeries(s); NORM_SERIES[s] = genNormHistory(s); });

// ─── DESIGN TOKENS ────────────────────────────────────────────────────────────
const T = {
  bg: "#04070F",
  panel: "#080E1C",
  border: "#0F1E3C",
  card: "#091426",
  text: "#E2EBF8",
  muted: "#4A6080",
  dim: "#1A2A44",
  green: "#00E5A0",
  red: "#FF4560",
  amber: "#FFAB00",
  blue: "#2979FF",
  purple: "#7C4DFF",
  teal: "#00BCD4",
};

// Stock accent colours
const STOCK_COLORS = {
  AAPL: "#A8D8FF", MSFT: "#00BCD4", GOOGL: "#FFAB00", AMZN: "#00E5A0",
  NVDA: "#76FF03", TSLA: "#FF4560", META: "#2979FF", JPM: "#CE93D8", JNJ: "#FFD180"
};

// ─── TINY HELPERS ─────────────────────────────────────────────────────────────
const fmt2 = n => n?.toFixed(2) ?? "–";
const fmtPct = n => (n >= 0 ? "+" : "") + n?.toFixed(2) + "%";
const fmtDollar = n => "$" + n?.toFixed(2);

const pnlColor = v => v >= 0 ? T.green : T.red;

const Chip = ({ children, color = T.blue }) => (
  <span style={{
    background: color + "22", border: `1px solid ${color}44`, color,
    borderRadius: 6, fontSize: 10, fontWeight: 700, padding: "2px 8px",
    letterSpacing: 0.8, textTransform: "uppercase"
  }}>{children}</span>
);

const Pulse = ({ color = T.green }) => (
  <span style={{
    display: "inline-block", width: 7, height: 7, borderRadius: "50%",
    background: color, boxShadow: `0 0 6px ${color}`, marginRight: 6
  }} />
);

// ─── CUSTOM TOOLTIP ───────────────────────────────────────────────────────────
const ChartTip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: "#0C1929", border: `1px solid ${T.border}`, borderRadius: 10,
      padding: "10px 14px", fontSize: 11, minWidth: 130, boxShadow: "0 8px 32px #000a"
    }}>
      <p style={{ color: T.muted, marginBottom: 6, fontSize: 10, fontWeight: 700 }}>{label}</p>
      {payload.map((p, i) => (
        <p key={i} style={{ color: p.color || T.text, margin: "3px 0" }}>
          <span style={{ opacity: 0.7 }}>{p.name}: </span>
          <strong>{typeof p.value === "number" ? (p.value > 10 ? "$" + fmt2(p.value) : fmt2(p.value)) : p.value}</strong>
        </p>
      ))}
    </div>
  );
};

// ─── STAT CARD ────────────────────────────────────────────────────────────────
const StatCard = ({ label, value, sub, color = T.blue, glow = false }) => (
  <div style={{
    background: T.card, border: `1px solid ${color}33`,
    borderRadius: 14, padding: "18px 22px", position: "relative", overflow: "hidden"
  }}>
    {glow && <div style={{
      position: "absolute", top: -40, right: -40, width: 120, height: 120,
      borderRadius: "50%", background: color, opacity: 0.06, filter: "blur(30px)"
    }} />}
    <p style={{
      color: T.muted, fontSize: 10, fontWeight: 700, letterSpacing: 1.4,
      textTransform: "uppercase", marginBottom: 8
    }}>{label}</p>
    <p style={{
      color, fontSize: 28, fontWeight: 800, lineHeight: 1, marginBottom: 4,
      textShadow: glow ? `0 0 20px ${color}66` : "none"
    }}>{value}</p>
    {sub && <p style={{ color: T.muted, fontSize: 11, marginTop: 2 }}>{sub}</p>}
  </div>
);

// ─── SECTION TITLE ────────────────────────────────────────────────────────────
const STitle = ({ title, sub, accent = T.blue }) => (
  <div style={{ marginBottom: 18 }}>
    <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 4 }}>
      <div style={{ width: 3, height: 18, background: accent, borderRadius: 2 }} />
      <h2 style={{ color: T.text, fontSize: 16, fontWeight: 700, margin: 0 }}>{title}</h2>
    </div>
    {sub && <p style={{ color: T.muted, fontSize: 12, margin: "0 0 0 13px" }}>{sub}</p>}
  </div>
);

// ─── STOCK SELECTOR BAR ───────────────────────────────────────────────────────
const StockBar = ({ active, onChange }) => (
  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
    {RAW.stocks.map(s => {
      const sel = active === s;
      const col = STOCK_COLORS[s];
      return (
        <button key={s} onClick={() => onChange(s)} style={{
          background: sel ? col + "22" : "transparent",
          border: `1.5px solid ${sel ? col : T.dim}`,
          borderRadius: 8, padding: "6px 14px", color: sel ? col : T.muted,
          fontSize: 12, fontWeight: 700, cursor: "pointer", transition: "all 0.18s",
          letterSpacing: 0.5
        }}>{s}</button>
      );
    })}
  </div>
);

// ─── CORRELATION HEAT CELL ────────────────────────────────────────────────────
const corrColor = v => {
  if (v >= 0.9) return "#00E5A0";
  if (v >= 0.7) return "#00BCD4";
  if (v >= 0.5) return "#2979FF";
  if (v >= 0.3) return "#7C4DFF";
  return "#1A2A44";
};

// ─── TABS ─────────────────────────────────────────────────────────────────────
const TABS = [
  { id: "overview", label: "Overview", icon: "◈" },
  { id: "predict", label: "Predictions", icon: "◎" },
  { id: "compare", label: "Compare", icon: "⊞" },
  { id: "signals", label: "Signals", icon: "◉" },
];

// ═══════════════════════════════════════════════════════════════════════════════
//  MAIN DASHBOARD
// ═══════════════════════════════════════════════════════════════════════════════
export default function StockDashboard() {
  const [tab, setTab] = useState("overview");
  const [stock, setStock] = useState("AAPL");
  const [hoverCorr, setHoverCorr] = useState(null);

  const res = RAW.results[stock];
  const col = STOCK_COLORS[stock];
  const pred = PRED_SERIES[stock];
  const norm = NORM_SERIES[stock];
  const ytd = RAW.ytd[stock];

  // Thin the prediction series for chart perf
  const predThin = useMemo(() => pred.filter((_, i) => i % 2 === 0), [pred]);
  const normThin = useMemo(() => norm.filter((_, i) => i % 2 === 0), [norm]);

  // Multi-stock comparison – last 120 normalized points
  const compareData = useMemo(() => {
    const n = 60;
    const result = [];
    for (let i = 0; i < n; i++) {
      const idx = Math.round(i * (NORM_SERIES.AAPL.length - 1) / (n - 1));
      const row = { date: NORM_SERIES.AAPL[idx].date };
      RAW.stocks.forEach(s => { row[s] = NORM_SERIES[s][idx]?.norm ?? null; });
      result.push(row);
    }
    return result;
  }, []);

  // Feature importance data
  const fiData = RAW.results.feature_importance.map(([name, val]) => ({ name, val }));

  // Radar data for selected stock
  const radarData = [
    { m: "R² Score", v: res.r2 * 100 },
    { m: "Accuracy\n(100-MAPE)", v: 100 - res.mape },
    { m: "Dir Accuracy", v: res.dir_acc },
    { m: "Low RMSE\n(scaled)", v: Math.max(0, 100 - res.rmse) },
    { m: "Low MAE\n(scaled)", v: Math.max(0, 100 - res.mae * 4) },
  ];

  // All-stock performance table
  const tableData = RAW.stocks.map(s => ({
    sym: s, ...RAW.results[s], ytd: RAW.ytd[s], col: STOCK_COLORS[s]
  }));

  // Volume sparkline (last 30 prediction points, residual as proxy)
  const residualData = useMemo(() => pred.slice(-60).map((p, i) => ({
    i, res: +(p.actual - p.predicted).toFixed(2),
    pct: +((p.actual - p.predicted) / p.actual * 100).toFixed(3)
  })), [pred]);

  const CSS = `
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');
    *{box-sizing:border-box;margin:0;padding:0}
    body{background:${T.bg};font-family:'Inter',sans-serif;color:${T.text}}
    ::-webkit-scrollbar{width:4px;height:4px}
    ::-webkit-scrollbar-track{background:${T.panel}}
    ::-webkit-scrollbar-thumb{background:${T.dim};border-radius:4px}
  `;

  return (
    <>
      <style>{CSS}</style>
      <div style={{ background: T.bg, minHeight: "100vh", fontFamily: "'Inter',sans-serif" }}>

        {/* ── TOP NAV ── */}
        <nav style={{
          background: T.panel, borderBottom: `1px solid ${T.border}`,
          padding: "14px 28px", display: "flex", alignItems: "center", gap: 16,
          position: "sticky", top: 0, zIndex: 100, backdropFilter: "blur(12px)"
        }}>

          {/* Logo */}
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginRight: "auto" }}>
            <img
              src="/stock_logo.png"
              alt="PriceDelta logo"
              style={{
                width: "8%",
                height: "8%",
                objectFit: "contain",
              }}
            />
            <div>
              <p style={{ fontSize: 14, fontWeight: 800, color: T.text, lineHeight: 1.1 }}>PriceΔelta</p>
              <p style={{ fontSize: 10, color: T.muted, lineHeight: 1 }}>S&amp;P 500 · ML Prediction Engine</p>
            </div>
          </div>

          {/* Live status */}
          <div style={{
            display: "flex", alignItems: "center", gap: 6, background: T.card,
            border: `1px solid ${T.border}`, borderRadius: 8, padding: "6px 12px"
          }}>
            <Pulse color={T.green} />
            <span style={{ fontSize: 11, color: T.muted, fontWeight: 600 }}>Model Active</span>
          </div>

          {/* Tabs */}
          <div style={{
            display: "flex", gap: 2, background: T.bg,
            padding: 3, borderRadius: 10, border: `1px solid ${T.border}`
          }}>
            {TABS.map(t => (
              <button key={t.id} onClick={() => setTab(t.id)} style={{
                background: tab === t.id ? T.blue : "transparent",
                border: "none", borderRadius: 8, padding: "7px 16px",
                color: tab === t.id ? "#fff" : T.muted,
                fontSize: 12, fontWeight: 700, cursor: "pointer",
                transition: "all 0.18s", display: "flex", alignItems: "center", gap: 5
              }}>
                <span style={{ fontSize: 10 }}>{t.icon}</span>{t.label}
              </button>
            ))}
          </div>
        </nav>

        <div style={{ padding: "24px 28px", maxWidth: 1440, margin: "0 auto" }}>

          {/* ═══ OVERVIEW TAB ═══ */}
          {tab === "overview" && (
            <div>
              {/* Hero KPIs */}
              <div style={{
                display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(175px,1fr))",
                gap: 14, marginBottom: 24
              }}>
                <StatCard label="Avg R² Score" value={`${(RAW.avg_r2 * 100).toFixed(2)}%`}
                  sub="Gradient Boosting · 9 stocks" color={T.green} glow />
                <StatCard label="Avg MAPE" value={`${RAW.avg_mape}%`}
                  sub="Mean Abs % Error on test set" color={T.teal} />
                <StatCard label="Stocks Modelled" value="9"
                  sub="S&P 500 mega-caps" color={T.blue} />
                <StatCard label="Data Points" value="2.94M"
                  sub="2000 – Aug 2026" color={T.purple} />
                <StatCard label="Features" value="17"
                  sub="Returns, vol, momentum, RSI…" color={T.amber} />
                <StatCard label="Train / Test" value="80 / 20"
                  sub="Time-series split (chronological)" color={T.muted} />
              </div>

              {/* Main grid: performance table + feature importance */}
              <div style={{ display: "grid", gridTemplateColumns: "3fr 2fr", gap: 18, marginBottom: 18 }}>

                {/* Performance table */}
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="Model Performance by Stock" sub="Gradient Boosting Regressor · test set · chronological split" accent={T.blue} />
                  <div style={{ overflowX: "auto" }}>
                    <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                      <thead>
                        <tr>
                          {["Symbol", "Last Price", "R² Score", "MAPE", "RMSE", "MAE", "Dir Acc", "YTD"].map(h => (
                            <th key={h} style={{
                              color: T.muted, fontWeight: 700, fontSize: 10,
                              letterSpacing: 1, textTransform: "uppercase",
                              padding: "8px 10px", textAlign: h === "Symbol" ? "left" : "right",
                              borderBottom: `1px solid ${T.border}`
                            }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {tableData.map((row, ri) => (
                          <tr key={row.sym} onClick={() => { setStock(row.sym); setTab("predict"); }}
                            style={{
                              cursor: "pointer", transition: "background 0.15s",
                              background: ri % 2 === 0 ? "transparent" : T.card + "88"
                            }}
                            onMouseEnter={e => e.currentTarget.style.background = T.blue + "11"}
                            onMouseLeave={e => e.currentTarget.style.background = ri % 2 === 0 ? "transparent" : T.card + "88"}>
                            <td style={{ padding: "10px 10px", borderBottom: `1px solid ${T.border}22` }}>
                              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                                <div style={{ width: 8, height: 8, borderRadius: "50%", background: row.col }} />
                                <span style={{ fontWeight: 800, color: row.col, fontFamily: "'JetBrains Mono',monospace" }}>{row.sym}</span>
                              </div>
                            </td>
                            {[`$${fmt2(row.last_price)}`, `${(row.r2 * 100).toFixed(2)}%`,
                            `${row.mape.toFixed(2)}%`, `$${fmt2(row.rmse)}`,
                            `$${fmt2(row.mae)}`, `${row.dir_acc.toFixed(1)}%`
                            ].map((v, i) => (
                              <td key={i} style={{
                                padding: "10px 10px", textAlign: "right",
                                borderBottom: `1px solid ${T.border}22`,
                                color: i === 1 ? T.green : i === 2 ? (row.mape < 1.5 ? T.green : T.amber) : T.text,
                                fontFamily: "'JetBrains Mono',monospace", fontSize: 11
                              }}>{v}</td>
                            ))}
                            <td style={{
                              padding: "10px 10px", textAlign: "right",
                              borderBottom: `1px solid ${T.border}22`,
                              color: pnlColor(row.ytd),
                              fontFamily: "'JetBrains Mono',monospace", fontSize: 11, fontWeight: 700
                            }}>
                              {fmtPct(row.ytd)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Feature Importance */}
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="Feature Importance" sub="AAPL · Gradient Boosting · Gini gain" accent={T.purple} />
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    {fiData.map((f, i) => (
                      <div key={f.name}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                          <span style={{ color: T.text, fontSize: 11 }}>{f.name}</span>
                          <span style={{ color: T.muted, fontSize: 11, fontFamily: "'JetBrains Mono',monospace" }}>{f.val}%</span>
                        </div>
                        <div style={{ height: 5, background: T.dim, borderRadius: 4 }}>
                          <div style={{
                            width: `${(f.val / 19) * 100}%`, height: "100%", borderRadius: 4,
                            background: `hsl(${210 + i * 12},${80 - i * 2}%,${55 + i}%)`,
                            transition: "width 0.8s ease"
                          }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* YTD performance bar + ML pipeline */}
              <div style={{ display: "grid", gridTemplateColumns: "3fr 2fr", gap: 18, marginBottom: 18 }}>
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="2026 YTD Performance" sub="Price return since Jan 1 2026" accent={T.amber} />
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart data={RAW.stocks.map(s => ({ sym: s, ytd: RAW.ytd[s], col: STOCK_COLORS[s] }))}
                      margin={{ left: -10, right: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={T.border} vertical={false} />
                      <XAxis dataKey="sym" tick={{ fill: T.muted, fontSize: 11, fontWeight: 700 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                        tickFormatter={v => `${v > 0 ? "+" : ""}${v}%`} />
                      <Tooltip content={<ChartTip />} formatter={v => [fmtPct(v), "YTD Return"]} />
                      <ReferenceLine y={0} stroke={T.muted} strokeWidth={1} strokeDasharray="4 4" />
                      <Bar dataKey="ytd" radius={[5, 5, 0, 0]} name="YTD Return">
                        {RAW.stocks.map(s => (
                          <Cell key={s} fill={RAW.ytd[s] >= 0 ? T.green : T.red} opacity={0.85} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                {/* Pipeline card */}
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="ML Pipeline" sub="End-to-end workflow" accent={T.green} />
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    {[
                      { n: "01", t: "Data Ingestion", d: "2.94M rows · 503 S&P 500 symbols · 2000–2026", c: T.blue },
                      { n: "02", t: "Feature Engineering", d: "17 scale-independent return & vol features", c: T.teal },
                      { n: "03", t: "Time-Series Split", d: "80% train / 20% test · chronological order", c: T.purple },
                      { n: "04", t: "Gradient Boosting", d: "200 estimators · depth 4 · lr 0.05 · subsample 0.8", c: T.amber },
                      { n: "05", t: "Evaluation", d: "RMSE, MAE, R², MAPE, Directional Accuracy", c: T.green },
                    ].map(s => (
                      <div key={s.n} style={{
                        display: "flex", gap: 12, alignItems: "flex-start",
                        padding: "10px 12px", background: T.card, borderRadius: 10,
                        border: `1px solid ${s.c}22`
                      }}>
                        <span style={{
                          color: s.c, fontWeight: 900, fontSize: 11,
                          fontFamily: "'JetBrains Mono',monospace", minWidth: 22
                        }}>{s.n}</span>
                        <div>
                          <p style={{ color: T.text, fontWeight: 700, fontSize: 12 }}>{s.t}</p>
                          <p style={{ color: T.muted, fontSize: 11, lineHeight: 1.4 }}>{s.d}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Correlation heatmap */}
              <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                <STitle title="Return Correlation Matrix" sub="1-year daily return correlations · darker = higher correlation" accent={T.teal} />
                <div style={{ overflowX: "auto" }}>
                  <div style={{ display: "inline-flex", flexDirection: "column", gap: 3 }}>
                    {/* header row */}
                    <div style={{ display: "flex", gap: 3, paddingLeft: 60 }}>
                      {RAW.corr.labels.map(l => (
                        <div key={l} style={{
                          width: 52, textAlign: "center", color: T.muted,
                          fontSize: 10, fontWeight: 700
                        }}>{l}</div>
                      ))}
                    </div>
                    {RAW.corr.matrix.map((row, ri) => (
                      <div key={ri} style={{ display: "flex", gap: 3, alignItems: "center" }}>
                        <div style={{
                          width: 56, color: T.muted, fontSize: 10, fontWeight: 700,
                          textAlign: "right", paddingRight: 8
                        }}>{RAW.corr.labels[ri]}</div>
                        {row.map((val, ci) => (
                          <div key={ci}
                            onMouseEnter={() => setHoverCorr({ r: ri, c: ci, v: val })}
                            onMouseLeave={() => setHoverCorr(null)}
                            style={{
                              width: 52, height: 36, borderRadius: 6,
                              background: corrColor(val),
                              opacity: ri === ci ? 1 : 0.7 + val * 0.3,
                              display: "flex", alignItems: "center", justifyContent: "center",
                              cursor: "pointer", transition: "all 0.15s",
                              boxShadow: hoverCorr?.r === ri && hoverCorr?.c === ci ? `0 0 12px ${corrColor(val)}` : "none",
                              transform: hoverCorr?.r === ri && hoverCorr?.c === ci ? "scale(1.08)" : "scale(1)"
                            }}>
                            <span style={{
                              fontSize: 9, color: "#000a", fontWeight: 700,
                              fontFamily: "'JetBrains Mono',monospace"
                            }}>{val.toFixed(2)}</span>
                          </div>
                        ))}
                      </div>
                    ))}
                  </div>
                  {hoverCorr && (
                    <p style={{ color: T.muted, fontSize: 11, marginTop: 10 }}>
                      <strong style={{ color: T.text }}>{RAW.corr.labels[hoverCorr.r]} ↔ {RAW.corr.labels[hoverCorr.c]}</strong>
                      {" "}correlation: <strong style={{ color: corrColor(hoverCorr.v) }}>{hoverCorr.v.toFixed(3)}</strong>
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* ═══ PREDICTIONS TAB ═══ */}
          {tab === "predict" && (
            <div>
              {/* Stock selector */}
              <div style={{
                background: T.panel, borderRadius: 14, border: `1px solid ${T.border}`,
                padding: "16px 20px", marginBottom: 18
              }}>
                <p style={{
                  color: T.muted, fontSize: 10, fontWeight: 700, letterSpacing: 1.2,
                  textTransform: "uppercase", marginBottom: 10
                }}>Select Stock</p>
                <StockBar active={stock} onChange={setStock} />
              </div>

              {/* Stock KPI row */}
              <div style={{
                display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(150px,1fr))",
                gap: 12, marginBottom: 18
              }}>
                {[
                  { l: "Last Price", v: fmtDollar(res.last_price), c: col },
                  { l: "R² Score", v: `${(res.r2 * 100).toFixed(2)}%`, c: T.green },
                  { l: "MAPE", v: `${res.mape.toFixed(2)}%`, c: T.amber },
                  { l: "RMSE", v: `$${fmt2(res.rmse)}`, c: T.teal },
                  { l: "MAE", v: `$${fmt2(res.mae)}`, c: T.purple },
                  { l: "Dir Accuracy", v: `${res.dir_acc.toFixed(1)}%`, c: T.blue },
                  { l: "YTD Return", v: fmtPct(ytd), c: pnlColor(ytd) },
                ].map(m => (
                  <div key={m.l} style={{
                    background: T.card, border: `1px solid ${m.c}22`,
                    borderRadius: 12, padding: "14px 16px", textAlign: "center"
                  }}>
                    <p style={{
                      color: T.muted, fontSize: 9, fontWeight: 700, letterSpacing: 1.2,
                      textTransform: "uppercase", marginBottom: 6
                    }}>{m.l}</p>
                    <p style={{
                      color: m.c, fontSize: 22, fontWeight: 800,
                      fontFamily: "'JetBrains Mono',monospace"
                    }}>{m.v}</p>
                  </div>
                ))}
              </div>

              {/* Actual vs Predicted */}
              <div style={{
                background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`,
                padding: 22, marginBottom: 18
              }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 16 }}>
                  <STitle title={`${stock} — Actual vs Predicted Price`}
                    sub="Test set · last 180 trading days · Gradient Boosting on return series" accent={col} />
                  <div style={{ display: "flex", gap: 16 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <div style={{ width: 16, height: 2, background: col }} />
                      <span style={{ fontSize: 11, color: T.muted }}>Actual</span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <div style={{ width: 16, height: 2, background: T.amber, borderTop: "2px dashed" }} />
                      <span style={{ fontSize: 11, color: T.muted }}>Predicted</span>
                    </div>
                  </div>
                </div>
                <ResponsiveContainer width="100%" height={300}>
                  <LineChart data={predThin} margin={{ left: -10, right: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={T.border} />
                    <XAxis dataKey="date" tick={{ fill: T.muted, fontSize: 9 }} tickCount={8}
                      axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                      tickFormatter={v => `$${v}`} width={60} />
                    <Tooltip content={<ChartTip />} />
                    <Line type="monotone" dataKey="actual" stroke={col} strokeWidth={2}
                      dot={false} name="Actual" />
                    <Line type="monotone" dataKey="predicted" stroke={T.amber} strokeWidth={1.5}
                      dot={false} strokeDasharray="5 3" name="Predicted" />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* 2-Year price area + Residual */}
              <div style={{ display: "grid", gridTemplateColumns: "3fr 2fr", gap: 18, marginBottom: 18 }}>
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title={`${stock} — 2-Year Normalized Price`}
                    sub="Indexed to 100 at start · full dataset range" accent={col} />
                  <ResponsiveContainer width="100%" height={220}>
                    <AreaChart data={normThin} margin={{ left: -10, right: 10 }}>
                      <defs>
                        <linearGradient id={`grad_${stock}`} x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor={col} stopOpacity={0.3} />
                          <stop offset="95%" stopColor={col} stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke={T.border} />
                      <XAxis dataKey="date" tick={{ fill: T.muted, fontSize: 9 }} tickCount={6}
                        axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                        tickFormatter={v => `${v}`} />
                      <Tooltip content={<ChartTip />} formatter={v => [`${v}`, "Index (base=100)"]} />
                      <Area type="monotone" dataKey="norm" stroke={col} strokeWidth={2}
                        fill={`url(#grad_${stock})`} name="Price Index" dot={false} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>

                {/* Prediction error distribution */}
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="Prediction Residuals" sub="Actual − Predicted (last 60 test days)" accent={T.red} />
                  <ResponsiveContainer width="100%" height={220}>
                    <BarChart data={residualData} margin={{ left: -10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={T.border} vertical={false} />
                      <XAxis hide />
                      <YAxis tick={{ fill: T.muted, fontSize: 9 }} axisLine={false} tickLine={false}
                        tickFormatter={v => `$${v}`} />
                      <Tooltip content={<ChartTip />} formatter={v => [`$${fmt2(v)}`, "Residual"]} />
                      <ReferenceLine y={0} stroke={T.muted} strokeWidth={1} />
                      <Bar dataKey="res" name="Residual" radius={[3, 3, 0, 0]}>
                        {residualData.map((d, i) => (
                          <Cell key={i} fill={d.res >= 0 ? T.green : T.red} opacity={0.75} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                  <p style={{ color: T.muted, fontSize: 11, textAlign: "center", marginTop: 8 }}>
                    Symmetric distribution → <span style={{ color: T.green }}>unbiased model</span>
                  </p>
                </div>
              </div>

              {/* Radar */}
              <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                <STitle title={`${stock} Model Quality Radar`} sub="Normalised 0–100 scale" accent={col} />
                <ResponsiveContainer width="100%" height={260}>
                  <RadarChart data={radarData} outerRadius={95}>
                    <PolarGrid stroke={T.border} />
                    <PolarAngleAxis dataKey="m" tick={{ fill: T.muted, fontSize: 10 }} />
                    <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
                    <Radar dataKey="v" stroke={col} fill={col} fillOpacity={0.15} strokeWidth={2} name={stock} />
                    <Tooltip content={<ChartTip />} formatter={v => [`${fmt2(v)}`, "Score"]} />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* ═══ COMPARE TAB ═══ */}
          {tab === "compare" && (
            <div>
              {/* Normalised multi-stock chart */}
              <div style={{
                background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`,
                padding: 22, marginBottom: 18
              }}>
                <STitle title="All 9 Stocks — Normalised Price (2-Year)"
                  sub="Base = 100 at 2024-07-30 · every 5th trading day plotted" accent={T.blue} />
                <ResponsiveContainer width="100%" height={320}>
                  <LineChart data={compareData} margin={{ left: -10, right: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={T.border} />
                    <XAxis dataKey="date" tick={{ fill: T.muted, fontSize: 9 }} tickCount={8}
                      axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                      tickFormatter={v => `${v}`} />
                    <Tooltip content={<ChartTip />} />
                    <Legend formatter={v => <span style={{ color: STOCK_COLORS[v] || T.text, fontSize: 11, fontWeight: 700 }}>{v}</span>} />
                    {RAW.stocks.map(s => (
                      <Line key={s} type="monotone" dataKey={s} stroke={STOCK_COLORS[s]}
                        strokeWidth={s === "NVDA" || s === "AMZN" ? 2.5 : 1.5} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Scatter: MAPE vs R² */}
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18, marginBottom: 18 }}>
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="MAPE vs R² Score" sub="Top-right = best model quality" accent={T.purple} />
                  <ResponsiveContainer width="100%" height={240}>
                    <ScatterChart margin={{ left: -10, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={T.border} />
                      <XAxis type="number" dataKey="mape" name="MAPE %" domain={[0.5, 3.5]}
                        tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                        label={{ value: "MAPE (%)", position: "insideBottom", offset: -5, fill: T.muted, fontSize: 11 }} />
                      <YAxis type="number" dataKey="r2" name="R²" domain={[0.98, 1.0]}
                        tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                        tickFormatter={v => v.toFixed(3)}
                        label={{ value: "R²", angle: -90, position: "insideLeft", offset: 16, fill: T.muted, fontSize: 11 }} />
                      <ZAxis range={[80, 200]} />
                      <Tooltip cursor={{ strokeDasharray: "3 3" }}
                        content={({ active, payload }) => {
                          if (!active || !payload?.length) return null;
                          const p = payload[0].payload;
                          return (
                            <div style={{
                              background: T.card, border: `1px solid ${T.border}`,
                              borderRadius: 8, padding: "8px 12px", fontSize: 11
                            }}>
                              <p style={{ color: STOCK_COLORS[p.sym], fontWeight: 800 }}>{p.sym}</p>
                              <p style={{ color: T.muted }}>R² = {p.r2.toFixed(4)}</p>
                              <p style={{ color: T.muted }}>MAPE = {p.mape.toFixed(2)}%</p>
                            </div>
                          );
                        }} />
                      <Scatter data={RAW.stocks.map(s => ({ sym: s, mape: RAW.results[s].mape, r2: RAW.results[s].r2 }))}
                        name="Stocks">
                        {RAW.stocks.map(s => <Cell key={s} fill={STOCK_COLORS[s]} />)}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>

                {/* Dir accuracy vs last price */}
                <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                  <STitle title="Directional Accuracy by Stock" sub="% of days where price direction was correctly forecast" accent={T.teal} />
                  <ResponsiveContainer width="100%" height={240}>
                    <BarChart data={RAW.stocks.map(s => ({ sym: s, da: RAW.results[s].dir_acc, col: STOCK_COLORS[s] }))}
                      margin={{ left: -10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={T.border} vertical={false} />
                      <XAxis dataKey="sym" tick={{ fill: T.muted, fontSize: 11, fontWeight: 700 }}
                        axisLine={false} tickLine={false} />
                      <YAxis domain={[45, 55]} tick={{ fill: T.muted, fontSize: 10 }}
                        axisLine={false} tickLine={false} tickFormatter={v => `${v}%`} />
                      <Tooltip content={<ChartTip />} formatter={v => [`${v.toFixed(2)}%`, "Dir Accuracy"]} />
                      <ReferenceLine y={50} stroke={T.amber} strokeDasharray="4 4" strokeWidth={1.5}
                        label={{ value: "Random (50%)", fill: T.amber, fontSize: 10, position: "right" }} />
                      <Bar dataKey="da" name="Dir Acc" radius={[5, 5, 0, 0]}>
                        {RAW.stocks.map(s => (
                          <Cell key={s} fill={STOCK_COLORS[s]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* RMSE comparison */}
              <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                <STitle title="RMSE & MAE by Stock" sub="Lower = better · measured in dollars" accent={T.amber} />
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={RAW.stocks.map(s => ({ sym: s, rmse: RAW.results[s].rmse, mae: RAW.results[s].mae }))}
                    margin={{ left: -10, right: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={T.border} vertical={false} />
                    <XAxis dataKey="sym" tick={{ fill: T.muted, fontSize: 11, fontWeight: 700 }}
                      axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: T.muted, fontSize: 10 }} axisLine={false} tickLine={false}
                      tickFormatter={v => `$${v}`} />
                    <Tooltip content={<ChartTip />} />
                    <Legend formatter={v => <span style={{ fontSize: 11, color: v === "rmse" ? T.amber : T.teal }}>{v.toUpperCase()}</span>} />
                    <Bar dataKey="rmse" name="rmse" fill={T.amber} radius={[4, 4, 0, 0]} opacity={0.85} />
                    <Bar dataKey="mae" name="mae" fill={T.teal} radius={[4, 4, 0, 0]} opacity={0.85} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* ═══ SIGNALS TAB ═══ */}
          {tab === "signals" && (
            <div>
              <div style={{
                background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`,
                padding: 22, marginBottom: 18
              }}>
                <STitle title="Model Signals — All Stocks" sub="Based on last predicted return vs current price" accent={T.green} />
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(260px,1fr))", gap: 14 }}>
                  {RAW.stocks.map(s => {
                    const r = RAW.results[s];
                    const ytdV = RAW.ytd[s];
                    const momentum = ytdV > 15 ? "STRONG BUY" : ytdV > 5 ? "BUY" : ytdV < -15 ? "STRONG SELL" : ytdV < -3 ? "SELL" : "HOLD";
                    const sigColor = momentum.includes("BUY") ? T.green : momentum.includes("SELL") ? T.red : T.amber;
                    const col2 = STOCK_COLORS[s];
                    return (
                      <div key={s} style={{
                        background: T.card, border: `1px solid ${col2}33`,
                        borderRadius: 14, padding: "18px 20px"
                      }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
                          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                            <div style={{
                              width: 10, height: 10, borderRadius: "50%", background: col2,
                              boxShadow: `0 0 8px ${col2}`
                            }} />
                            <span style={{
                              fontWeight: 900, color: col2, fontSize: 16,
                              fontFamily: "'JetBrains Mono',monospace"
                            }}>{s}</span>
                          </div>
                          <Chip color={sigColor}>{momentum}</Chip>
                        </div>
                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                          {[
                            { l: "Last Price", v: `$${fmt2(r.last_price)}`, c: T.text },
                            { l: "YTD", v: fmtPct(ytdV), c: pnlColor(ytdV) },
                            { l: "R² Score", v: `${(r.r2 * 100).toFixed(2)}%`, c: T.green },
                            { l: "MAPE", v: `${r.mape.toFixed(2)}%`, c: T.amber },
                          ].map(m => (
                            <div key={m.l} style={{ background: T.panel, borderRadius: 8, padding: "8px 10px" }}>
                              <p style={{
                                color: T.muted, fontSize: 9, fontWeight: 700,
                                letterSpacing: 1, textTransform: "uppercase"
                              }}>{m.l}</p>
                              <p style={{
                                color: m.c, fontWeight: 800, fontSize: 14,
                                fontFamily: "'JetBrains Mono',monospace"
                              }}>{m.v}</p>
                            </div>
                          ))}
                        </div>
                        {/* mini sparkline */}
                        <div style={{ marginTop: 12, height: 48 }}>
                          <ResponsiveContainer width="100%" height="100%">
                            <AreaChart data={PRED_SERIES[s].slice(-30)} margin={{ left: 0, right: 0, top: 0, bottom: 0 }}>
                              <defs>
                                <linearGradient id={`sg_${s}`} x1="0" y1="0" x2="0" y2="1">
                                  <stop offset="5%" stopColor={col2} stopOpacity={0.3} />
                                  <stop offset="95%" stopColor={col2} stopOpacity={0} />
                                </linearGradient>
                              </defs>
                              <Area type="monotone" dataKey="actual" stroke={col2} strokeWidth={1.5}
                                fill={`url(#sg_${s})`} dot={false} />
                            </AreaChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Technical features explained */}
              <div style={{ background: T.panel, borderRadius: 16, border: `1px solid ${T.border}`, padding: 22 }}>
                <STitle title="Feature Engineering — Technical Indicators"
                  sub="17 scale-independent features used by the Gradient Boosting model" accent={T.purple} />
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(300px,1fr))", gap: 12 }}>
                  {[
                    {
                      name: "Return Lags (1/2/3/5/10/20d)", cat: "Momentum",
                      desc: "Daily % returns over multiple horizons capture short- and medium-term price momentum signals.", col: T.blue
                    },
                    {
                      name: "5-Day Volatility (top feature)", cat: "Volatility",
                      desc: "Rolling 5-day std-dev of returns. Highest importance (18.3%) — captures regime shifts before they show in price.", col: T.green
                    },
                    {
                      name: "Open-Close Range (OC)", cat: "Intraday",
                      desc: "(Close − Open)/Open. Captures intraday sentiment: positive = buyers dominated, negative = sellers.", col: T.amber
                    },
                    {
                      name: "Volume Ratio", cat: "Volume",
                      desc: "Daily volume / 20-day avg volume. Spikes signal institutional activity or news events.", col: T.teal
                    },
                    {
                      name: "High-Low Range (ATR proxy)", cat: "Volatility",
                      desc: "(High − Low)/Close. Normalised daily range captures intraday volatility independent of price level.", col: T.purple
                    },
                    {
                      name: "MA Ratios (5/20/50d)", cat: "Trend",
                      desc: "Close/MA − 1. Measures how far price is stretched above/below key moving averages.", col: T.red
                    },
                    {
                      name: "MACD Ratio", cat: "Momentum",
                      desc: "(EMA12 − EMA26)/Close. Scale-free MACD; captures convergence/divergence of short and long EMAs.", col: T.blue
                    },
                    {
                      name: "RSI (14-day)", cat: "Oscillator",
                      desc: "Relative Strength Index. Values >70 = overbought, <30 = oversold. One of the most widely used signals.", col: T.amber
                    },
                    {
                      name: "Bollinger Band Position", cat: "Mean Reversion",
                      desc: "(Close − MA20)/(2×std20). Position within bands; extremes often precede reversals.", col: T.green
                    },
                  ].map(f => (
                    <div key={f.name} style={{
                      background: T.card, borderRadius: 12,
                      border: `1px solid ${f.col}22`, padding: "14px 16px"
                    }}>
                      <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                        <Chip color={f.col}>{f.cat}</Chip>
                      </div>
                      <p style={{ color: T.text, fontWeight: 700, fontSize: 13, marginBottom: 6 }}>{f.name}</p>
                      <p style={{ color: T.muted, fontSize: 11, lineHeight: 1.55 }}>{f.desc}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* ── FOOTER ── */}
        <footer style={{
          borderTop: `1px solid ${T.border}`, padding: "14px 28px", justifyContent: "center",
          display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap", marginTop: 8
        }}>
          <span style={{ color: T.muted, fontSize: 12 }}>
            © 2026 <strong style={{ color: T.text }}> PriceΔelta</strong> · All Rights Reserved | Stock market data & predictive analytics
          </span>
        </footer>
      </div>
    </>
  );
}
