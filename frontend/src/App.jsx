import { useEffect, useState } from "react";
import {
  ResponsiveContainer, AreaChart, Area, XAxis, YAxis,
  CartesianGrid, Tooltip, BarChart, Bar
} from "recharts";
import {
  Activity, TrendingUp, Store, Package, AlertCircle,
  RefreshCw, BrainCircuit
} from "lucide-react";
import "./App.css";

const API = "http://localhost:8000";

function App() {
  const [page, setPage] = useState("overview");
  const [summary, setSummary] = useState(null);
  const [daily, setDaily] = useState([]);
  const [filters, setFilters] = useState({
    stores: [], families: [], thresholds: [0.5, 0.6, 0.7]
  });
  const [forecasts, setForecasts] = useState([]);
  const [products, setProducts] = useState([]);
  const [stores, setStores] = useState([]);
  const [comparison, setComparison] = useState([]);
  const [threshold, setThreshold] = useState("0.6");
  const [store, setStore] = useState("");
  const [family, setFamily] = useState("");
  const [loading, setLoading] = useState(true);
  const [pageLoading, setPageLoading] = useState(false);
  const [error, setError] = useState("");

  const money = value =>
    Number(value || 0).toLocaleString("en-IN", {
      maximumFractionDigits: 0
    });

  async function getJSON(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`API request failed: ${url}`);
    return response.json();
  }

  async function loadDashboard() {
    setLoading(true);
    setError("");

    try {
      const params = new URLSearchParams({ threshold });
      if (store) params.set("store_nbr", store);
      if (family) params.set("family", family);

      const [s, d, f, p] = await Promise.all([
        getJSON(`${API}/api/summary?${params}`),
        getJSON(`${API}/api/daily?${params}`),
        getJSON(`${API}/api/filters`),
        getJSON(`${API}/api/forecast?${params}&limit=100`)
      ]);

      setSummary(s);
      setDaily(Array.isArray(d) ? d : d.data || d.records || []);
      setFilters(f);
      setForecasts(Array.isArray(p) ? p : p.data || p.records || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function loadPageData() {
    if (page === "overview") return;

    setPageLoading(true);
    setError("");

    try {
      if (page === "products") {
        const result = await getJSON(
          `${API}/api/products?threshold=${threshold}`
        );
        setProducts(result.data || []);
      }

      if (page === "stores") {
        const result = await getJSON(
          `${API}/api/stores?threshold=${threshold}`
        );
        setStores(result.data || []);
      }

      if (page === "forecast") {
        const result = await getJSON(
          `${API}/api/metrics/comparison`
        );
        setComparison(result.data || []);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setPageLoading(false);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, [threshold, store, family]);

  useEffect(() => {
    loadPageData();
  }, [page, threshold]);

  const navigation = [
    { id: "overview", label: "Overview", icon: Activity },
    { id: "forecast", label: "Sales Forecast", icon: TrendingUp },
    { id: "products", label: "Product Insights", icon: Package },
    { id: "stores", label: "Store Performance", icon: Store }
  ];

  const pageTitles = {
    overview: "Sales Forecast Dashboard",
    forecast: "Sales Forecast Analysis",
    products: "Product Insights",
    stores: "Store Performance"
  };

  const kpis = [
    {
      label: "Predicted Sales",
      value: summary ? money(summary.total_predicted_sales) : "—",
      detail: "Total forecast unit sales",
      icon: TrendingUp
    },
    {
      label: "Average Daily Sales",
      value: summary ? money(summary.average_predicted_sales) : "—",
      detail: "Average per store-family record",
      icon: Activity
    },
    {
      label: "Zero-Sales Predictions",
      value: summary ? `${summary.zero_prediction_percentage}%` : "—",
      detail: `${money(summary?.zero_predictions)} zero predictions`,
      icon: AlertCircle
    },
    {
      label: "Stores & Families",
      value: summary ? `${summary.stores} / ${summary.families}` : "—",
      detail: "Retail network coverage",
      icon: Store
    }
  ];

  function renderForecastTable() {
    return (
      <section className="panel table-panel">
        <div className="panel-heading">
          <div>
            <h3>Forecast Records</h3>
            <p>Detailed predictions for the selected filters</p>
          </div>
          <span className="chart-tag">{forecasts.length} RECORDS</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Date</th><th>Store</th><th>Product Family</th>
                <th>Promotions</th><th>Raw Prediction</th>
                <th>Zero Probability</th><th>Predicted Sales</th>
              </tr>
            </thead>
            <tbody>
              {forecasts.map((r, i) => (
                <tr key={r.id ?? i}>
                  <td>{r.date}</td>
                  <td>{r.store_nbr}</td>
                  <td>{r.family}</td>
                  <td>{r.total_promotions}</td>
                  <td>{Number(r.raw_regression_prediction || 0).toFixed(2)}</td>
                  <td>{(Number(r.zero_probability || 0) * 100).toFixed(1)}%</td>
                  <td><strong>{Number(r.predicted_unit_sales || 0).toFixed(2)}</strong></td>
                </tr>
              ))}
              {forecasts.length === 0 && (
                <tr><td colSpan="7" className="empty-cell">No forecast records found.</td></tr>
              )}
            </tbody>
          </table>
        </div>
        <p className="page-note">Showing up to 100 records. Use the filters above to narrow the results.</p>
      </section>
    );
  }

  function renderOverview() {
    return (
      <>
        <section className="kpi-grid">
          {kpis.map(({ label, value, detail, icon: Icon }) => (
            <div className="kpi-card" key={label}>
              <div className="kpi-top">
                <span>{label}</span>
                <div className="kpi-icon"><Icon size={19} /></div>
              </div>
              <h2>{value}</h2>
              <p>{detail}</p>
            </div>
          ))}
        </section>

        <section className="chart-grid">
          <div className="panel large-panel">
            <div className="panel-heading">
              <div>
                <h3>Daily Sales Forecast</h3>
                <p>Predicted unit sales across the selected period</p>
              </div>
              <span className="chart-tag">16-DAY FORECAST</span>
            </div>
            <div className="chart-area">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={daily}>
                  <defs>
                    <linearGradient id="salesFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#5b7cfa" stopOpacity={0.3} />
                      <stop offset="95%" stopColor="#5b7cfa" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9edf5" />
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} tickFormatter={v => String(v).slice(5)} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Area type="monotone" dataKey="predicted_sales"
                    name="Predicted sales" stroke="#5b7cfa"
                    strokeWidth={2.5} fill="url(#salesFill)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel">
            <div className="panel-heading">
              <div>
                <h3>Forecast Overview</h3>
                <p>Prediction distribution</p>
              </div>
            </div>
            <div className="overview-number">{money(summary.records)}</div>
            <div className="overview-caption">Total forecast records</div>
            <div className="progress-label">
              <span>Positive-sales predictions</span>
              <strong>{(100 - summary.zero_prediction_percentage).toFixed(2)}%</strong>
            </div>
            <div className="progress-track">
              <div style={{ width: `${100 - summary.zero_prediction_percentage}%` }} />
            </div>
            <div className="overview-stat">
              <span>Maximum predicted sales</span>
              <strong>{money(summary.maximum_prediction)}</strong>
            </div>
            <div className="overview-stat">
              <span>Zero-sales records</span>
              <strong>{money(summary.zero_predictions)}</strong>
            </div>
            <div className="overview-stat">
              <span>Selected threshold</span>
              <strong>{Number(threshold).toFixed(2)}</strong>
            </div>
          </div>
        </section>

        <section className="panel comparison-panel">
          <div className="panel-heading">
            <div>
              <h3>Daily Forecast Breakdown</h3>
              <p>Predicted sales by date</p>
            </div>
          </div>
          <div className="chart-area short-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={daily}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9edf5" />
                <XAxis dataKey="date" tick={{ fontSize: 11 }} tickFormatter={v => String(v).slice(5)} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="predicted_sales" name="Predicted sales"
                  fill="#7188f8" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        {renderForecastTable()}
      </>
    );
  }

  function renderForecastPage() {
    return (
      <>
        <section className="kpi-grid">
          {kpis.map(({ label, value, detail, icon: Icon }) => (
            <div className="kpi-card" key={label}>
              <div className="kpi-top">
                <span>{label}</span>
                <div className="kpi-icon"><Icon size={19} /></div>
              </div>
              <h2>{value}</h2>
              <p>{detail}</p>
            </div>
          ))}
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h3>Daily Forecast Trend</h3>
              <p>Recursive sales predictions for the selected period</p>
            </div>
            <span className="chart-tag">THRESHOLD {threshold}</span>
          </div>
          <div className="chart-area">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={daily}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="date" tick={{ fontSize: 11 }} tickFormatter={v => String(v).slice(5)} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Area type="monotone" dataKey="predicted_sales"
                  name="Predicted sales" stroke="#5b7cfa"
                  fill="#aab9ff" fillOpacity={0.35} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel table-panel">
          <div className="panel-heading">
            <div>
              <h3>Model Threshold Comparison</h3>
              <p>Historical five-window pooled backtesting metrics</p>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  {comparison.length > 0
                    ? Object.keys(comparison[0]).map(key => (
                      <th key={key}>{key.replaceAll("_", " ")}</th>
                    ))
                    : <th>Backtesting metrics</th>}
                </tr>
              </thead>
              <tbody>
                {comparison.map((row, i) => (
                  <tr key={i}>
                    {Object.values(row).map((value, j) => (
                      <td key={j}>
                        {typeof value === "number" ? value.toFixed(4) : String(value ?? "—")}
                      </td>
                    ))}
                  </tr>
                ))}
                {comparison.length === 0 && (
                  <tr><td>No comparison data returned.</td></tr>
                )}
              </tbody>
            </table>
          </div>
          <p className="page-note">
            These are historical backtesting results, not actual sales from the August 2017 test period.
          </p>
        </section>

        {renderForecastTable()}
      </>
    );
  }

  function renderProducts() {
    const topProducts = products.slice(0, 10);

    return (
      <>
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-top"><span>Product Families</span><Package size={19} /></div>
            <h2>{products.length}</h2>
            <p>Categories included in the forecast</p>
          </div>
          <div className="kpi-card">
            <div className="kpi-top"><span>Top Product Family</span><TrendingUp size={19} /></div>
            <h2>{products[0]?.family || "—"}</h2>
            <p>{money(products[0]?.predicted_sales)} predicted units</p>
          </div>
          <div className="kpi-card">
            <div className="kpi-top"><span>Total Promotions</span><Activity size={19} /></div>
            <h2>{money(products.reduce((sum, p) => sum + (p.total_promotions || 0), 0))}</h2>
            <p>Across all product families</p>
          </div>
          <div className="kpi-card">
            <div className="kpi-top"><span>Zero Predictions</span><AlertCircle size={19} /></div>
            <h2>{money(products.reduce((sum, p) => sum + (p.zero_predictions || 0), 0))}</h2>
            <p>Records predicted as zero sales</p>
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h3>Top 10 Product Families</h3>
              <p>Ranked by total predicted sales · Threshold {threshold}</p>
            </div>
          </div>
          <div className="chart-area">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topProducts} layout="vertical" margin={{ left: 35 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="family" width={155} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="predicted_sales" name="Predicted sales"
                  fill="#7188f8" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel table-panel">
          <div className="panel-heading">
            <div>
              <h3>All Product Families</h3>
              <p>Complete category-level forecast breakdown</p>
            </div>
            <span className="chart-tag">{products.length} FAMILIES</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Rank</th><th>Product Family</th><th>Predicted Sales</th>
                  <th>Average Sales</th><th>Zero Predictions</th>
                  <th>Records</th><th>Stores</th><th>Promotions</th>
                </tr>
              </thead>
              <tbody>
                {products.map((p, i) => (
                  <tr key={p.family}>
                    <td>{i + 1}</td>
                    <td><strong>{p.family}</strong></td>
                    <td>{money(p.predicted_sales)}</td>
                    <td>{Number(p.average_sales || 0).toFixed(2)}</td>
                    <td>{money(p.zero_predictions)}</td>
                    <td>{money(p.records)}</td>
                    <td>{p.stores}</td>
                    <td>{money(p.total_promotions)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </>
    );
  }

  function renderStores() {
    const topStores = stores.slice(0, 10);

    return (
      <>
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-top"><span>Total Stores</span><Store size={19} /></div>
            <h2>{stores.length}</h2>
            <p>Stores included in the forecast</p>
          </div>
          <div className="kpi-card">
            <div className="kpi-top"><span>Top Store</span><TrendingUp size={19} /></div>
            <h2>{stores[0] ? `Store ${stores[0].store_nbr}` : "—"}</h2>
            <p>{money(stores[0]?.predicted_sales)} predicted units</p>
          </div>
          <div className="kpi-card">
            <div className="kpi-top"><span>Forecast Records</span><Activity size={19} /></div>
            <h2>{money(stores.reduce((sum, s) => sum + (s.records || 0), 0))}</h2>
            <p>Store-family-date records</p>
          </div>
          <div className="kpi-card">
            <div className="kpi-top"><span>Zero Predictions</span><AlertCircle size={19} /></div>
            <h2>{money(stores.reduce((sum, s) => sum + (s.zero_predictions || 0), 0))}</h2>
            <p>Across all stores</p>
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h3>Top 10 Stores</h3>
              <p>Ranked by total predicted sales · Threshold {threshold}</p>
            </div>
          </div>
          <div className="chart-area">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topStores}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="store_nbr" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="predicted_sales" name="Predicted sales"
                  fill="#7188f8" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel table-panel">
          <div className="panel-heading">
            <div>
              <h3>All Store Performance</h3>
              <p>Complete store-level forecast ranking</p>
            </div>
            <span className="chart-tag">{stores.length} STORES</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Rank</th><th>Store</th><th>City</th><th>Predicted Sales</th>
                  <th>Average Sales</th><th>Zero Predictions</th>
                  <th>Records</th><th>Families</th><th>Promotions</th>
                </tr>
              </thead>
              <tbody>
                {stores.map((s, i) => (
                  <tr key={s.store_nbr}>
                    <td>{s.rank || i + 1}</td>
                    <td><strong>Store {s.store_nbr}</strong></td>
                    <td>{s.city || "—"}</td>
                    <td>{money(s.predicted_sales)}</td>
                    <td>{Number(s.average_sales || 0).toFixed(2)}</td>
                    <td>{money(s.zero_predictions)}</td>
                    <td>{money(s.records)}</td>
                    <td>{s.families}</td>
                    <td>{money(s.total_promotions)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </>
    );
  }

  const isMainLoading = loading && !summary;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><BrainCircuit size={25} /></div>
          <div>
            <h2>DemandIQ</h2>
            <span>INTELLIGENT FORECASTING</span>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>
        {navigation.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            className={`nav-item ${page === id ? "active" : ""}`}
            onClick={() => setPage(id)}
            style={{
              width: "100%", border: 0, cursor: "pointer",
              textAlign: "left", font: "inherit"
            }}
          >
            <Icon size={18} /> {label}
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="status-dot" />
          <span>Forecast API connected</span>
          <small>DemandIQ · v1.0</small>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="breadcrumb">
              Workspace / <strong>{navigation.find(n => n.id === page)?.label}</strong>
            </div>
            <h1>{pageTitles[page]}</h1>
            <p>AI-powered retail demand prediction and business insights</p>
          </div>
          <button className="refresh-btn" onClick={() => {
            loadDashboard();
            if (page !== "overview") loadPageData();
          }}>
            <RefreshCw size={16} /> Refresh
          </button>
        </header>

        <section className="filter-panel">
          <div>
            <label>MODEL THRESHOLD</label>
            <select value={threshold} onChange={e => setThreshold(e.target.value)}>
              {(filters.thresholds || [0.5, 0.6, 0.7]).map(t => (
                <option key={t} value={t}>{Number(t).toFixed(2)}</option>
              ))}
            </select>
          </div>

          {(page === "overview" || page === "forecast") && (
            <>
              <div>
                <label>STORE</label>
                <select value={store} onChange={e => setStore(e.target.value)}>
                  <option value="">All stores</option>
                  {(filters.stores || []).map(s => (
                    <option key={s} value={s}>Store {s}</option>
                  ))}
                </select>
              </div>
              <div>
                <label>PRODUCT FAMILY</label>
                <select value={family} onChange={e => setFamily(e.target.value)}>
                  <option value="">All families</option>
                  {(filters.families || []).map(f => (
                    <option key={f} value={f}>{f}</option>
                  ))}
                </select>
              </div>
            </>
          )}

          <div className="forecast-period">
            <span>FORECAST PERIOD</span>
            <strong>
              {summary?.forecast_start || "—"} to {summary?.forecast_end || "—"}
            </strong>
          </div>
        </section>

        {error && (
          <div className="error-banner">
            <AlertCircle size={18} /> {error}
          </div>
        )}

        {isMainLoading ? (
          <div className="loading">Loading DemandIQ analytics...</div>
        ) : !summary ? (
          <div className="error-banner">Dashboard data is not available. Check the backend API.</div>
        ) : (
          <>
            {pageLoading && <div className="loading">Loading {pageTitles[page]}...</div>}
            {!pageLoading && page === "overview" && renderOverview()}
            {!pageLoading && page === "forecast" && renderForecastPage()}
            {!pageLoading && page === "products" && renderProducts()}
            {!pageLoading && page === "stores" && renderStores()}
          </>
        )}

        <footer>
          DemandIQ · AI-Powered Sales Forecasting · Built with FastAPI, XGBoost & React
        </footer>
      </main>
    </div>
  );
}

export default App;
