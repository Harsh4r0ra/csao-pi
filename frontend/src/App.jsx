import { useEffect, useMemo, useState } from "react";
import "./styles.css";

const API = "http://127.0.0.1:8000";

const CONTEXTS = [
  { key: "dinner_feast", label: "🌙 Dinner Feast" },
  { key: "lunch_rush", label: "⚡ Lunch Rush" },
  { key: "budget_mode", label: "💰 Budget Mode" },
];

const STEP_LABELS = {
  schema: { num: 1, label: "Schema ID", icon: "🎯" },
  gaps: { num: 2, label: "Gap Detection", icon: "🔍" },
  candidates: { num: 3, label: "Candidate Rank", icon: "📊" },
  optimize: { num: 4, label: "Pareto Optimize", icon: "⚖️" },
};

function ObjectiveBars({ objectives }) {
  if (!objectives) return null;
  return (
    <div className="obj-bars">
      {[
        { key: "acceptance", label: "Acceptance", cls: "fill-acc" },
        { key: "aov_lift", label: "AOV Lift", cls: "fill-aov" },
        { key: "diversity", label: "Diversity", cls: "fill-div" },
        { key: "latency", label: "Latency", cls: "fill-lat" },
      ].map(({ key, label, cls }) => (
        <div className="obj-row" key={key}>
          <span className="obj-label">{label}</span>
          <div className="obj-track">
            <div
              className={`obj-fill ${cls}`}
              style={{ width: `${Math.round(objectives[key] * 100)}%` }}
            />
          </div>
          <span className="obj-pct">{Math.round(objectives[key] * 100)}%</span>
        </div>
      ))}
    </div>
  );
}

function TracePanel({ trace, loading }) {
  const stepKeys = Object.keys(STEP_LABELS);
  const doneKeys = useMemo(() => trace.map((t) => t.step), [trace]);
  const lastDone = doneKeys[doneKeys.length - 1];
  const activeIdx = lastDone ? stepKeys.indexOf(lastDone) : -1;

  return (
    <div className="card">
      <div className="card-title">NAR Execution Trace</div>
      <div className="trace-steps">
        {stepKeys.map((key) => {
          const cfg = STEP_LABELS[key];
          const isDone = doneKeys.includes(key);
          const isActive = loading && stepKeys.indexOf(key) === activeIdx + 1;
          const traceEntry = trace.find((t) => t.step === key);

          let detailText = "—";
          if (traceEntry) {
            if (key === "schema")
              detailText = `schema_${traceEntry.details.top_schema} · conf ${(traceEntry.details.confidence * 100).toFixed(0)}%`;
            if (key === "gaps")
              detailText = `${traceEntry.details.gap_count} gap(s) detected`;
            if (key === "candidates")
              detailText = `top ${traceEntry.details.top_indices.length} candidates ranked`;
            if (key === "optimize")
              detailText = traceEntry.details.labels
                .map((l, i) => `${l} ${(traceEntry.details.objective_weights[i] * 100).toFixed(0)}%`)
                .join(" · ");
          }

          return (
            <div
              key={key}
              className={`trace-step${isDone ? " done" : ""}${isActive ? " active" : ""}`}
            >
              <div className="step-icon">{isDone ? "✓" : cfg.num}</div>
              <div className="step-body">
                <div className="step-name">{cfg.icon} {cfg.label}</div>
                <div className="step-detail">{detailText}</div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [dishes, setDishes] = useState([]);
  const [cart, setCart] = useState([]);
  const [context, setContext] = useState("dinner_feast");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Load dish catalogue on mount
  useEffect(() => {
    fetch(`${API}/dishes`)
      .then((r) => r.json())
      .then((data) => setDishes(data.dishes))
      .catch(() => { });
  }, []);

  const toggleCart = (dish) => {
    setCart((prev) =>
      prev.find((d) => d.id === dish.id)
        ? prev.filter((d) => d.id !== dish.id)
        : [...prev, dish]
    );
  };

  const compose = async () => {
    if (!cart.length) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch(`${API}/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cart_items: cart.map((d) => d.name),
          context,
          top_k: 5,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "API error");
      }
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const traceItems = result?.trace ?? [];
  const selectedName = result?.selected?.name;

  return (
    <div className="app">
      {/* ── Header ── */}
      <header>
        <div>
          <div className="logo">CSAO-π · Meal Composer Pro</div>
          <div className="subtitle">Neural Algorithmic Reasoning for Meal Completion</div>
        </div>
      </header>

      {/* ── Sidebar ── */}
      <aside className="sidebar">
        {/* Dish catalogue */}
        <div className="card">
          <div className="card-title">Dish Catalogue</div>
          <div className="dish-grid">
            {dishes.map((d) => (
              <button
                key={d.id}
                className={`dish-chip${cart.find((c) => c.id === d.id) ? " in-cart" : ""}`}
                onClick={() => toggleCart(d)}
                title={d.role}
              >
                {d.name}
              </button>
            ))}
          </div>
        </div>

        {/* Cart */}
        <div className="card">
          <div className="card-title">Your Cart ({cart.length})</div>
          {cart.length === 0 ? (
            <div className="empty-state" style={{ padding: "16px 0" }}>
              <span className="empty-icon">🛒</span>
              <span>Click dishes above to add to cart</span>
            </div>
          ) : (
            <div className="cart-list">
              {cart.map((d) => (
                <div className="cart-item" key={d.id}>
                  <span>
                    {d.name}
                    <span className="role-badge" style={{ marginLeft: 8 }}>{d.role}</span>
                  </span>
                  <button onClick={() => toggleCart(d)} title="Remove">✕</button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Context */}
        <div className="card">
          <div className="card-title">Meal Context</div>
          <div className="context-tabs">
            {CONTEXTS.map((c) => (
              <button
                key={c.key}
                className={`context-tab${context === c.key ? " active" : ""}`}
                onClick={() => setContext(c.key)}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>

        <button className="compose-btn" onClick={compose} disabled={loading || !cart.length}>
          {loading ? "⟳  Running NAR…" : "▶  Compose Meal"}
        </button>

        {error && (
          <div style={{ color: "var(--danger)", fontSize: "0.8rem", padding: "0 4px" }}>
            ⚠ {error}
          </div>
        )}
      </aside>

      {/* ── Main area ── */}
      <main className="main-area">
        {/* NAR Trace */}
        <TracePanel trace={traceItems} loading={loading} />

        {/* Results */}
        {result ? (
          <>
            {/* Explanation */}
            <div className="card">
              <div className="card-title">Explanation</div>
              <div className="explanation">
                <span className="highlight">Schema:</span> {result.schema} ·{" "}
                <span className="highlight">Gaps:</span> {result.gap_count} detected
                <br />
                {result.explanation}
              </div>
            </div>

            {/* Pareto info */}
            <div className="pareto-info">
              <div className="pareto-dot" />
              {result.pareto_frontier_size} candidates on the Pareto frontier ·{" "}
              <strong>{selectedName}</strong> selected as optimal for{" "}
              <em>{context.replace("_", " ")}</em> context
            </div>

            {/* Recommendations */}
            <div className="card">
              <div className="card-title">Recommendations</div>
              <div className="rec-grid">
                {result.recommendations?.map((r) => (
                  <div
                    key={r.dish_id}
                    className={`rec-card${r.on_pareto_frontier ? " pareto" : ""}${r.name === selectedName ? " selected-rec" : ""}`}
                  >
                    <div>
                      <div className="rec-name">{r.name}</div>
                      <div className="rec-meta">Role: {r.role}</div>
                      <div className="rec-badges">
                        {r.name === selectedName && <span className="badge badge-selected">✓ Selected</span>}
                        {r.on_pareto_frontier && <span className="badge badge-pareto">⚖ Pareto</span>}
                      </div>
                      <ObjectiveBars objectives={r.objectives} />
                    </div>
                    <div className="score-col">
                      <div className="score-val">{r.candidate_score.toFixed(3)}</div>
                      <div className="score-label">NAR score</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        ) : (
          !loading && (
            <div className="empty-state" style={{ height: "100%" }}>
              <span className="empty-icon">🧠</span>
              <span>Add dishes to your cart and click <strong>Compose Meal</strong> to run the Neural Algorithmic Reasoner</span>
            </div>
          )
        )}
      </main>
    </div>
  );
}
