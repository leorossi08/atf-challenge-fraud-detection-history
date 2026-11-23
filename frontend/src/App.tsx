import { useEffect, useState, type FormEvent } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Clock3,
  Database,
  Fingerprint,
  Fuel,
  Gauge,
  Globe,
  MapPin,
  Monitor,
  Pill,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  ShoppingBag,
  ShoppingCart,
  Smartphone,
  Store,
  Tablet,
  Utensils,
  X,
} from "lucide-react";

type Status = "QUEUED" | "PROCESSING" | "COMPLETED" | "FAILED";
type Filter = "ALL" | Status | "FRAUD";

interface Transaction {
  transactionId: string;
  cardId: string;
  amount: number;
  timestamp: string;
  nome_estabelecimento?: string;
  tipo_estabelecimento?: string;
  cidade?: string;
  cidade_regiao?: string;
  device_type?: string;
  is_new_device?: boolean;
  turno?: string;
  status: Status;
  isFraud: boolean | null;
  fraudProbability: number | null;
  message: string | null;
  createdAt: string;
  updatedAt: string;
}

interface MetricSummary {
  mean: number;
  std: number;
}

interface ModelMetrics {
  active_model: string;
  champion_model?: string;
  cross_validation: {
    fold_count: number;
    metrics: Record<string, Record<string, MetricSummary>>;
  };
  test_metrics_at_threshold_0_5: Record<string, Record<string, number>>;
  test_metrics_at_optimal_f1_threshold?: Record<string, Record<string, number>>;
  chronological_validation_nov_dec?: Record<string, Record<string, number>>;
  operational_tradeoffs?: Record<string, { train_time_sec: number; artifact_size_kb: number; p50_ms: number; p95_ms: number }>;
  january_2026_forecast?: {
    total_transactions: number;
    flagged_at_0_50: number;
    flagged_rate_at_0_50: number;
    flagged_at_optimal_f1: number;
    optimal_f1_threshold: number;
  };
}

const FILTERS: { label: string; value: Filter }[] = [
  { label: "All activity", value: "ALL" },
  { label: "Queued", value: "QUEUED" },
  { label: "Processing", value: "PROCESSING" },
  { label: "Completed", value: "COMPLETED" },
  { label: "Fraud alerts", value: "FRAUD" },
  { label: "Failed", value: "FAILED" },
];

const ESTABLISHMENTS: { name: string; type: string }[] = [
  { name: "Gas Station", type: "Fuel" },
  { name: "Restaurant X", type: "Food & Beverage" },
  { name: "Restaurant Y", type: "Food & Beverage" },
  { name: "Online Shop 1", type: "E-commerce" },
  { name: "Online Shop 2", type: "E-commerce" },
  { name: "Electronics Store", type: "Retail" },
  { name: "Clothing Store", type: "Retail" },
  { name: "Supermarket A", type: "Supermarket" },
  { name: "Supermarket B", type: "Supermarket" },
  { name: "Pharmacy Z", type: "Pharmacy" },
];

const CITIES: { city: string; region: string; temp: number }[] = [
  { city: "São Paulo", region: "Sudeste", temp: 22.0 },
  { city: "Rio de Janeiro", region: "Sudeste", temp: 28.0 },
  { city: "Belo Horizonte", region: "Sudeste", temp: 24.0 },
  { city: "Curitiba", region: "Sul", temp: 18.0 },
  { city: "Porto Alegre", region: "Sul", temp: 17.0 },
  { city: "Recife", region: "Nordeste", temp: 30.0 },
  { city: "Salvador", region: "Nordeste", temp: 29.0 },
];

function formatDate(value: string) {
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(parsed);
}

function formatMoney(value: number) {
  return new Intl.NumberFormat("pt-BR", {
    style: "currency",
    currency: "BRL",
  }).format(value);
}

function formatPercent(value: number | null) {
  return value === null ? "--" : `${(value * 100).toFixed(1)}%`;
}

function maskCardReference(cardId: string) {
  if (cardId.startsWith("Cliente_")) return cardId;
  return cardId.length > 4 ? `••••${cardId.slice(-4)}` : "••••";
}

function inferShiftAndCategory(hour: number, amount: number) {
  const turno =
    hour < 6 ? "madrugada" : hour < 12 ? "manha" : hour < 18 ? "tarde" : "noite";
  const valor_categoria =
    amount < 25.0 ? "baixo" : amount <= 80.0 ? "medio" : "alto";
  return { turno, valor_categoria };
}

function DeviceIcon({ deviceType }: { deviceType?: string }) {
  const norm = (deviceType ?? "mobile").toLowerCase();
  if (norm === "desktop") return <Monitor size={13} aria-label="Desktop" />;
  if (norm === "tablet") return <Tablet size={13} aria-label="Tablet" />;
  return <Smartphone size={13} aria-label="Mobile" />;
}

function CategoryIcon({ category }: { category?: string }) {
  switch (category) {
    case "Fuel":
      return <Fuel size={13} />;
    case "Food & Beverage":
      return <Utensils size={13} />;
    case "E-commerce":
      return <Globe size={13} />;
    case "Pharmacy":
      return <Pill size={13} />;
    case "Supermarket":
      return <ShoppingCart size={13} />;
    case "Retail":
      return <ShoppingBag size={13} />;
    default:
      return <Store size={13} />;
  }
}

function App() {
  const [transactions, setTransactions] = useState<Transaction[]>([]);
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [filter, setFilter] = useState<Filter>("ALL");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [transactionId, setTransactionId] = useState("");
  const [cardId, setCardId] = useState("");
  const [amount, setAmount] = useState("28.50");
  const [merchantName, setMerchantName] = useState("Gas Station");
  const [cityName, setCityName] = useState("São Paulo");
  const [deviceType, setDeviceType] = useState("mobile");
  const [isNewDevice, setIsNewDevice] = useState(true);
  const [txHour, setTxHour] = useState("23");

  async function refreshTransactions() {
    setIsRefreshing(true);
    try {
      const response = await fetch("/api/transactions?limit=10000");
      if (!response.ok) throw new Error(`Gateway returned ${response.status}`);
      const data = (await response.json()) as Transaction[];
      setTransactions(data);
      setError(null);
    } catch {
      setError("Could not reach the gateway. Start the services and refresh.");
    } finally {
      setIsRefreshing(false);
    }
  }

  async function refreshMetrics() {
    try {
      const response = await fetch("/api/model/metrics");
      if (!response.ok) throw new Error(`Inference service returned ${response.status}`);
      setMetrics((await response.json()) as ModelMetrics);
    } catch {
      setMetrics(null);
    }
  }

  useEffect(() => {
    void refreshTransactions();
    void refreshMetrics();
    const intervalId = window.setInterval(() => {
      void refreshTransactions();
    }, 5000);
    return () => window.clearInterval(intervalId);
  }, []);

  const visibleTransactions = transactions.filter((transaction) => {
    const matchesFilter =
      filter === "ALL" ||
      (filter === "FRAUD"
        ? transaction.isFraud === true
        : transaction.status === filter);
    const normalizedQuery = query.trim().toLowerCase();
    const matchesQuery =
      !normalizedQuery ||
      transaction.transactionId.toLowerCase().includes(normalizedQuery) ||
      transaction.cardId.toLowerCase().includes(normalizedQuery) ||
      (transaction.nome_estabelecimento ?? "").toLowerCase().includes(normalizedQuery) ||
      (transaction.cidade ?? "").toLowerCase().includes(normalizedQuery) ||
      (transaction.device_type ?? "").toLowerCase().includes(normalizedQuery);
    return matchesFilter && matchesQuery;
  });

  const totalPages = Math.max(1, Math.ceil(visibleTransactions.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageStart = (safePage - 1) * pageSize;
  const paginatedTransactions = visibleTransactions.slice(pageStart, pageStart + pageSize);

  useEffect(() => {
    setPage(1);
  }, [filter, query, pageSize]);

  const selectedTransaction = transactions.find(
    (transaction) => transaction.transactionId === selectedId,
  );
  const fraudCount = transactions.filter((transaction) => transaction.isFraud === true).length;
  const activeCount = transactions.filter(
    (transaction) => transaction.status === "QUEUED" || transaction.status === "PROCESSING",
  ).length;
  const completedTransactions = transactions.filter((transaction) => transaction.status === "COMPLETED");
  const averageRisk = completedTransactions.length
    ? completedTransactions.reduce((total, transaction) => total + (transaction.fraudProbability ?? 0), 0) /
      completedTransactions.length
    : null;

  async function submitTransaction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const numericAmount = Number(amount);
    if (!Number.isFinite(numericAmount) || numericAmount < 0) {
      setError("Enter a valid non-negative amount.");
      return;
    }

    setIsSubmitting(true);
    setError(null);

    const est = ESTABLISHMENTS.find((e) => e.name === merchantName) ?? ESTABLISHMENTS[0];
    const cityObj = CITIES.find((c) => c.city === cityName) ?? CITIES[0];
    const hourNum = Math.max(0, Math.min(23, Number(txHour) || 22));
    const { turno, valor_categoria } = inferShiftAndCategory(hourNum, numericAmount);
    const timestampStr = `2026-01-15 ${String(hourNum).padStart(2, "0")}:30:00`;

    const payload = {
      transactionId: transactionId.trim() || `jan26-${crypto.randomUUID().slice(0, 8)}`,
      cardId: cardId.trim() || "Cliente_16241",
      amount: numericAmount,
      timestamp: timestampStr,
      nome_estabelecimento: est.name,
      tipo_estabelecimento: est.type,
      cidade: cityObj.city,
      cidade_regiao: cityObj.region,
      device_type: deviceType,
      is_new_device: isNewDevice,
      temperatura_celsius: cityObj.temp,
      codigo_postal: "01310-100",
      score_interno: 520,
      turno,
      valor_categoria,
    };

    try {
      const response = await fetch("/api/transactions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const body = (await response.json().catch(() => null)) as { detail?: string; error?: string } | null;
        throw new Error(body?.detail ?? body?.error ?? `Request failed (${response.status})`);
      }
      const result = (await response.json()) as { transactionId: string };
      setSelectedId(result.transactionId);
      setIsDialogOpen(false);
      setTransactionId("");
      setCardId("");
      await refreshTransactions();
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "Could not submit transaction.");
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="side-rail" aria-label="Primary navigation">
        <div className="brand-mark"><ShieldCheck size={21} strokeWidth={2.2} /></div>
        <nav className="rail-nav">
          <a className="rail-link active" href="#overview" aria-label="Overview" title="Overview"><Activity size={19} /></a>
          <a className="rail-link" href="#data-status" aria-label="Live Queue" title="Live Queue"><Database size={19} /></a>
          <a className="rail-link" href="#model-quality" aria-label="Model quality" title="Model quality"><Gauge size={19} /></a>
        </nav>
        <div className="rail-bottom">
          <div className="avatar" aria-label="Artefact Data & AI Case">ATF</div>
        </div>
      </aside>

      <main className="workspace" id="overview">
        <header className="topbar">
          <div className="breadcrumb"><span>ARTEFACT · Risk Systems</span><ChevronRight size={14} /><strong>Fraud Operations · Case Jan-2026</strong></div>
          <div className="topbar-right">
            <span className="environment"><span className="environment-dot" /> KAFKA + ML STREAMING</span>
            <span className="topbar-divider" />
            <span className="updated-label"><Clock3 size={14} /> Refreshes every 5s</span>
          </div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-rule" /> ARTEFACT DATA & AI · REAL-TIME MONITORING</div>
              <h1>Fraud operations</h1>
              <p className="page-subtitle">Event-driven Kafka classification and ML benchmark across Brazilian merchant transactions (2025–Jan/2026).</p>
            </div>
            <button className="primary-button" onClick={() => setIsDialogOpen(true)} type="button"><Plus size={17} /> New demo transaction</button>
          </section>

          {error && (
            <div className="notice error-notice" role="alert">
              <AlertTriangle size={17} /> <span>{error}</span>
              <button className="icon-button notice-close" onClick={() => setError(null)} aria-label="Dismiss error" type="button"><X size={16} /></button>
            </div>
          )}

          <section className="metrics-grid" aria-label="Transaction summary">
            <article className="metric-block">
              <div className="metric-top"><span>Transactions in view</span><Activity size={17} /></div>
              <strong>{transactions.length.toLocaleString()}</strong>
              <small><span className="metric-neutral"><Database size={12} /> Up to 10,000 Kafka events</span></small>
            </article>
            <article className="metric-block">
              <div className="metric-top"><span>Awaiting analysis</span><Clock3 size={17} /></div>
              <strong>{activeCount}</strong>
              <small><span className="metric-neutral">Queued or processing</span></small>
            </article>
            <article className="metric-block risk-metric">
              <div className="metric-top"><span>Fraud flagged</span><ShieldAlert size={17} /></div>
              <strong>{fraudCount}</strong>
              <small><span className="metric-risk"><ArrowUpRight size={13} /> Confirmed model flags</span></small>
            </article>
            <article className="metric-block">
              <div className="metric-top"><span>Average fraud score</span><Gauge size={17} /></div>
              <strong>{formatPercent(averageRisk)}</strong>
              <small><span className="metric-neutral"><ArrowDownRight size={13} /> Completed records in view</span></small>
            </article>
          </section>

          <section className="activity-section" id="data-status">
            <div className="section-heading">
              <div><div className="section-kicker">LIVE WORK QUEUE</div><h2>Recent transactions</h2></div>
              <button className={`quiet-button${isRefreshing ? " refreshing" : ""}`} onClick={() => void refreshTransactions()} type="button" disabled={isRefreshing}><RefreshCw size={15} /> Refresh</button>
            </div>

            <div className="table-toolbar">
              <div className="filter-tabs" role="tablist" aria-label="Filter transactions">
                {FILTERS.map((item) => (
                  <button key={item.value} className={`filter-tab${filter === item.value ? " selected" : ""}`} onClick={() => setFilter(item.value)} role="tab" aria-selected={filter === item.value} type="button">
                    {item.label}
                    {item.value === "FRAUD" && fraudCount > 0 && <span className="tab-count">{fraudCount}</span>}
                  </button>
                ))}
              </div>
              <label className="search-field"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search ID, client, city, device..." aria-label="Search by transaction or card ID" /></label>
            </div>

            <div className="table-layout">
              <div className="table-scroll">
                <table>
                  <thead><tr><th>Transaction</th><th>Client / Card</th><th>Merchant & City</th><th>Device</th><th>Amount</th><th>Decision</th><th>Fraud score</th><th>Received</th></tr></thead>
                  <tbody>
                    {paginatedTransactions.map((transaction) => (
                      <tr key={transaction.transactionId} className={selectedId === transaction.transactionId ? "row-selected" : ""} onClick={() => setSelectedId(transaction.transactionId)} tabIndex={0} onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") setSelectedId(transaction.transactionId);
                      }}>
                        <td><span className="transaction-id">{transaction.transactionId}</span></td>
                        <td><span className="card-id"><Fingerprint size={13} /> {maskCardReference(transaction.cardId)}</span></td>
                        <td><span className="card-id"><CategoryIcon category={transaction.tipo_estabelecimento} /> {transaction.nome_estabelecimento ?? "Merchant"} · {transaction.cidade ?? "BR"}</span></td>
                        <td>
                          <span className={`device-pill${transaction.is_new_device ? " new-dev" : ""}`}>
                            <DeviceIcon deviceType={transaction.device_type} />
                            {(transaction.device_type ?? "mobile")}
                            {transaction.is_new_device ? " · NEW" : ""}
                          </span>
                        </td>
                        <td className="amount-cell">{formatMoney(transaction.amount)}</td>
                        <td><StatusBadge status={transaction.status} isFraud={transaction.isFraud} /></td>
                        <td>{transaction.fraudProbability === null ? <span className="muted-value">--</span> : (
                          <span className={`score-value${transaction.isFraud ? " score-high" : ""}`}>
                            {formatPercent(transaction.fraudProbability)}
                            <span className="score-track"><span style={{ width: `${Math.min(100, transaction.fraudProbability * 100)}%` }} /></span>
                          </span>
                        )}</td>
                        <td className="time-cell">{formatDate(transaction.createdAt)}</td>
                      </tr>
                    ))}
                    {!visibleTransactions.length && <tr><td className="empty-cell" colSpan={8}>{transactions.length ? "No transactions match these filters." : "No transactions yet. Submit a demo transaction to start the flow."}</td></tr>}
                  </tbody>
                </table>
              </div>
              <aside className="detail-panel" aria-label="Selected transaction details">
                {selectedTransaction ? <TransactionDetail transaction={selectedTransaction} /> : (
                  <div className="detail-empty">
                    <div className="detail-icon"><Fingerprint size={18} /></div>
                    <span className="section-kicker">RECORD INSPECTOR</span>
                    <h3>Select a transaction</h3>
                    <p>Its lifecycle, device channel, merchant category, score, and timestamps will appear here.</p>
                  </div>
                )}
              </aside>
            </div>
            <div className="table-footer">
              <span>
                Showing {visibleTransactions.length ? `${pageStart + 1}–${Math.min(pageStart + pageSize, visibleTransactions.length)}` : "0"} of {visibleTransactions.length.toLocaleString()} matching ({transactions.length.toLocaleString()} total in view)
              </span>
              <div className="pagination-controls">
                <label className="page-size-select">
                  <span>Rows</span>
                  <select value={pageSize} onChange={(e) => setPageSize(Number(e.target.value))} aria-label="Rows per page">
                    <option value={15}>15</option>
                    <option value={25}>25</option>
                    <option value={50}>50</option>
                    <option value={100}>100</option>
                  </select>
                </label>
                <button className="page-btn" type="button" onClick={() => setPage(1)} disabled={safePage <= 1} aria-label="First page">«</button>
                <button className="page-btn" type="button" onClick={() => setPage((p) => Math.max(1, p - 1))} disabled={safePage <= 1} aria-label="Previous page"><ChevronLeft size={13} /></button>
                <span className="page-indicator">Page {safePage} of {totalPages}</span>
                <button className="page-btn" type="button" onClick={() => setPage((p) => Math.min(totalPages, p + 1))} disabled={safePage >= totalPages} aria-label="Next page"><ChevronRight size={13} /></button>
                <button className="page-btn" type="button" onClick={() => setPage(totalPages)} disabled={safePage >= totalPages} aria-label="Last page">»</button>
              </div>
              <span className="polling-badge"><span className="live-dot" /> Polling Kafka gateway</span>
            </div>
          </section>

          <section className="model-section" id="model-quality">
            <div className="section-heading model-heading">
              <div><div className="section-kicker">MODEL CARD · 8-MODEL BENCHMARK & JAN-2026 FORECAST</div><h2>Model quality</h2></div>
              <div className="model-chip"><span className="model-chip-dot" /> {(metrics?.active_model ?? "Model").replaceAll("_", " ")} · active</div>
            </div>
            {metrics ? (
              <>
                <div className="model-summary">
                  <div><span>Validation strategy</span><strong>{metrics.cross_validation.fold_count}-fold stratified CV</strong></div>
                  <div><span>Decision threshold</span><strong>0.50 (Optimal F1: {metrics.january_2026_forecast ? metrics.january_2026_forecast.optimal_f1_threshold.toFixed(2) : "0.31"})</strong></div>
                  <div><span>Evaluation split</span><strong>20% holdout + Nov–Dec chrono</strong></div>
                  <div><span>Jan-2026 batch scored</span><strong>{metrics.january_2026_forecast ? `${metrics.january_2026_forecast.flagged_at_0_50.toLocaleString()} / ${metrics.january_2026_forecast.total_transactions.toLocaleString()} flagged` : "44,451 transactions"}</strong></div>
                </div>
                <div className="quality-table-wrap">
                  <table className="quality-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>CV PR-AUC</th>
                        <th>Holdout PR-AUC</th>
                        <th>Chrono PR-AUC</th>
                        <th>ROC-AUC</th>
                        <th>Brier</th>
                        <th>F1 @0.50</th>
                        <th>F1 @Opt</th>
                        <th>Latency p50</th>
                        <th>Size</th>
                      </tr>
                    </thead>
                    <tbody>{Object.entries(metrics.cross_validation.metrics)
                      .sort(([nameA], [nameB]) => {
                        const champ = metrics.champion_model ?? metrics.active_model;
                        if (nameA === champ) return -1;
                        if (nameB === champ) return 1;
                        const chronoA = metrics.chronological_validation_nov_dec?.[nameA]?.average_precision ?? metrics.test_metrics_at_threshold_0_5[nameA]?.average_precision ?? 0;
                        const chronoB = metrics.chronological_validation_nov_dec?.[nameB]?.average_precision ?? metrics.test_metrics_at_threshold_0_5[nameB]?.average_precision ?? 0;
                        return chronoB - chronoA;
                      })
                      .map(([name, values]) => {
                        const test = metrics.test_metrics_at_threshold_0_5[name];
                        const opt = metrics.test_metrics_at_optimal_f1_threshold?.[name];
                        const chrono = metrics.chronological_validation_nov_dec?.[name];
                        const ops = metrics.operational_tradeoffs?.[name];
                        const isChampion = name === (metrics.champion_model ?? metrics.active_model);
                        return <tr key={name} className={isChampion ? "champion-row" : ""}>
                          <td className="model-name">{name.replaceAll("_", " ")}{isChampion ? " ★" : ""}</td>
                          <td>{values.average_precision.mean.toFixed(4)} <span className="std-value">± {values.average_precision.std.toFixed(4)}</span></td>
                          <td>{test.average_precision.toFixed(4)}</td>
                          <td>{chrono ? chrono.average_precision.toFixed(4) : "--"}</td>
                          <td>{test.roc_auc !== undefined ? test.roc_auc.toFixed(4) : "--"}</td>
                          <td>{test.brier_score !== undefined ? test.brier_score.toFixed(5) : "--"}</td>
                          <td>{test.f1.toFixed(4)}</td>
                          <td>{opt ? `${opt.f1.toFixed(4)}` : "--"}</td>
                          <td>{ops ? `${ops.p50_ms.toFixed(1)} ms` : "--"}</td>
                          <td>{ops ? (ops.artifact_size_kb >= 1024 ? `${(ops.artifact_size_kb / 1024).toFixed(1)} MB` : `${ops.artifact_size_kb.toFixed(0)} KB`) : "--"}</td>
                        </tr>;
                      })}</tbody>
                  </table>
                </div>
                <div className="model-footnote"><ShieldCheck size={15} /> Trained on Google Colab High-RAM VM over 523,525 historical 2025 transactions and exported via joblib.</div>
              </>
            ) : <div className="metrics-unavailable"><AlertTriangle size={17} /><span>Model metrics are unavailable. Check the inference service and its training report.</span></div>}
          </section>

          <footer className="page-footer"><span>ARTEFACT · Fraud Detection Case · Event-Driven Architecture</span><span>Local portfolio environment · Kafka remains private</span></footer>
        </div>
      </main>

      {isDialogOpen && (
        <div className="dialog-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setIsDialogOpen(false);
        }}>
          <section className="transaction-dialog" role="dialog" aria-modal="true" aria-labelledby="dialog-title">
            <div className="dialog-heading">
              <div><div className="section-kicker">NEW ANALYSIS</div><h2 id="dialog-title">Submit a demo transaction</h2></div>
              <button className="icon-button" onClick={() => setIsDialogOpen(false)} aria-label="Close dialog" type="button"><X size={18} /></button>
            </div>
            <p className="dialog-copy">Simulate a January-2026 transaction across merchant categories, cities, device types, and hours.</p>
            <form onSubmit={(event) => void submitTransaction(event)}>
              <label className="form-label">Transaction ID <span>Optional</span><input value={transactionId} onChange={(event) => setTransactionId(event.target.value)} placeholder="Generated if blank" maxLength={100} /></label>
              <label className="form-label">Client / Card reference<input value={cardId} onChange={(event) => setCardId(event.target.value)} placeholder="e.g. card-demo-01" required maxLength={100} /></label>
              <label className="form-label">Amount (BRL)<div className="currency-input"><span>R$</span><input type="number" value={amount} onChange={(event) => setAmount(event.target.value)} min="0" step="0.01" required /></div></label>
              <label className="form-label">Merchant
                <select value={merchantName} onChange={(e) => setMerchantName(e.target.value)}>
                  {ESTABLISHMENTS.map((e) => <option key={e.name} value={e.name}>{e.name} ({e.type})</option>)}
                </select>
              </label>
              <label className="form-label">City & Region
                <select value={cityName} onChange={(e) => setCityName(e.target.value)}>
                  {CITIES.map((c) => <option key={c.city} value={c.city}>{c.city} ({c.region})</option>)}
                </select>
              </label>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
                <label className="form-label">Device Type
                  <select value={deviceType} onChange={(e) => setDeviceType(e.target.value)}>
                    <option value="mobile">mobile</option>
                    <option value="desktop">desktop</option>
                    <option value="tablet">tablet</option>
                  </select>
                </label>
                <label className="form-label">Hour of Day (0-23)
                  <input type="number" min="0" max="23" value={txHour} onChange={(e) => setTxHour(e.target.value)} />
                </label>
              </div>
              <label style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "11px", color: "#0d1634", fontWeight: 600, cursor: "pointer" }}>
                <input type="checkbox" checked={isNewDevice} onChange={(e) => setIsNewDevice(e.target.checked)} />
                Unrecognized / New Device (<code>is_new_device = true</code>)
              </label>
              <div className="synthetic-note"><CircleHelp size={15} /><span>High-risk windows: 22h–23h (all merchants), 12h–14h (Food & Beverage in Sul/Sudeste), and 00h–08h (Fuel in SP/RJ), amplified by new mobile devices.</span></div>
              <div className="dialog-actions">
                <button className="quiet-button" onClick={() => setIsDialogOpen(false)} type="button">Cancel</button>
                <button className="primary-button" disabled={isSubmitting} type="submit">{isSubmitting ? <RefreshCw className="spin" size={16} /> : <Activity size={16} />}{isSubmitting ? "Submitting" : "Submit for analysis"}</button>
              </div>
            </form>
          </section>
        </div>
      )}
    </div>
  );
}

function StatusBadge({ status, isFraud }: { status: Status; isFraud: boolean | null }) {
  if (status === "COMPLETED" && isFraud) return <span className="status-badge fraud"><AlertTriangle size={13} /> Fraud flagged</span>;
  const icon = status === "COMPLETED" ? <Check size={13} /> : status === "FAILED" ? <X size={13} /> : <Clock3 size={13} />;
  return <span className={`status-badge ${status.toLowerCase()}`}>{icon}{status.toLowerCase()}</span>;
}

function TransactionDetail({ transaction }: { transaction: Transaction }) {
  return (
    <div className="detail-content">
      <div className="detail-topline"><span className="section-kicker">RECORD INSPECTOR</span><StatusBadge status={transaction.status} isFraud={transaction.isFraud} /></div>
      <h3 className="detail-id">{transaction.transactionId}</h3>
      <div className="detail-score-block">
        <span>Fraud probability</span>
        <strong className={transaction.isFraud ? "text-risk" : ""}>{formatPercent(transaction.fraudProbability)}</strong>
        {transaction.fraudProbability !== null && <div className="large-score-track"><span style={{ width: `${Math.min(100, transaction.fraudProbability * 100)}%` }} /></div>}
      </div>
      <dl className="detail-list">
        <div><dt>Client / Card</dt><dd>{maskCardReference(transaction.cardId)}</dd></div>
        <div><dt>Amount</dt><dd>{formatMoney(transaction.amount)}</dd></div>
        <div><dt>Merchant</dt><dd><CategoryIcon category={transaction.tipo_estabelecimento} /> {transaction.nome_estabelecimento ?? "N/A"}</dd></div>
        <div><dt>Location</dt><dd><MapPin size={11} /> {transaction.cidade ?? "N/A"} · {transaction.cidade_regiao ?? ""}</dd></div>
        <div><dt>Device</dt><dd><DeviceIcon deviceType={transaction.device_type} /> {transaction.device_type ?? "mobile"} {transaction.is_new_device ? "· NEW" : "· Known"}</dd></div>
        <div><dt>Transaction time</dt><dd>{formatDate(transaction.timestamp)}</dd></div>
        <div><dt>Received</dt><dd>{formatDate(transaction.createdAt)}</dd></div>
        <div><dt>Last status update</dt><dd>{formatDate(transaction.updatedAt)}</dd></div>
      </dl>
      {transaction.message && <div className="failure-message"><AlertTriangle size={14} />{transaction.message}</div>}
      <div className="lifecycle">
        <span className="section-kicker">LIFECYCLE</span>
        <div className={`lifecycle-step${transaction.status !== "FAILED" ? " reached" : ""}`}><span className="step-mark"><Check size={11} /></span><span>Queued</span></div>
        <div className={`lifecycle-step${transaction.status === "PROCESSING" || transaction.status === "COMPLETED" ? " reached" : ""}`}><span className="step-mark"><Activity size={11} /></span><span>{transaction.status === "PROCESSING" ? "Processing" : "Analysis"}</span></div>
        <div className={`lifecycle-step${transaction.status === "COMPLETED" || transaction.status === "FAILED" ? " reached" : ""}`}><span className="step-mark"><Check size={11} /></span><span>{transaction.status === "FAILED" ? "Failed" : "Result stored"}</span></div>
      </div>
    </div>
  );
}

export default App;
