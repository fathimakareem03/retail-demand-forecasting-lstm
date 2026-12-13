import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Manifest — Demand Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# DESIGN SYSTEM — CSS INJECTION
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --navy-950: #0A1628;
    --navy-900: #0F1F3D;
    --navy-800: #16294D;
    --navy-700: #1E3560;
    --steel-500: #4A7BA6;
    --steel-300: #8FB3D9;
    --amber-500: #F0A22E;
    --amber-400: #F5B94F;
    --paper: #F6F4EF;
    --paper-dim: #EBE7DD;
    --ink: #16213A;
    --ink-soft: #57627A;
    --line: #D9D4C7;
    --green-ok: #3E8E5C;
}

html, body, [class*="css"]  {
    font-family: 'Inter', -apple-system, sans-serif;
}

/* Overall app background */
.stApp {
    background: var(--paper);
}

/* Kill default streamlit padding at top */
.block-container {
    padding-top: 1.5rem;
    max-width: 1200px;
}

/* Headlines */
h1, h2, h3 {
    font-family: 'Sora', sans-serif !important;
    color: var(--navy-950) !important;
    letter-spacing: -0.01em;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--navy-950);
    border-right: 1px solid var(--navy-700);
}
section[data-testid="stSidebar"] * {
    color: #E8E9EC !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stRadio label {
    color: #9FB0C9 !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.04em;
}
section[data-testid="stSidebar"] hr {
    border-color: var(--navy-700);
}

/* Hero band */
.hero-band {
    background: linear-gradient(135deg, var(--navy-950) 0%, var(--navy-800) 100%);
    border-radius: 14px;
    padding: 2.6rem 2.8rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero-band::after {
    content: "";
    position: absolute;
    right: -60px; top: -60px;
    width: 240px; height: 240px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(240,162,46,0.16) 0%, transparent 70%);
}
.hero-eyebrow {
    color: var(--amber-400);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    margin-bottom: 0.6rem;
    letter-spacing: 0.02em;
}
.hero-title {
    font-family: 'Sora', sans-serif;
    font-size: 2.3rem;
    font-weight: 700;
    color: #F6F4EF;
    line-height: 1.15;
    margin-bottom: 0.7rem;
    max-width: 640px;
}
.hero-sub {
    color: #A8B3C7;
    font-size: 1.02rem;
    max-width: 560px;
    line-height: 1.55;
}

/* KPI strip */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--ink-soft);
    letter-spacing: 0.02em;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-family: 'Sora', sans-serif;
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--navy-950);
    line-height: 1;
}
.kpi-delta-good { color: var(--green-ok); font-size: 0.82rem; margin-top: 0.3rem; font-weight: 600; }
.kpi-delta-bad { color: #B54834; font-size: 0.82rem; margin-top: 0.3rem; font-weight: 600; }

/* Section heading with rule */
.section-head {
    display: flex;
    align-items: baseline;
    gap: 0.7rem;
    margin: 2.1rem 0 1rem 0;
    border-bottom: 1px solid var(--line);
    padding-bottom: 0.6rem;
}
.section-head h3 { margin: 0 !important; font-size: 1.25rem !important; }
.section-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--steel-500);
    background: rgba(74,123,166,0.1);
    padding: 0.15rem 0.55rem;
    border-radius: 20px;
}

/* Prediction result card */
.predict-result {
    background: linear-gradient(135deg, var(--navy-950), var(--navy-800));
    border-radius: 12px;
    padding: 1.8rem 2rem;
    text-align: left;
}
.predict-result .plabel {
    color: var(--amber-400);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    margin-bottom: 0.4rem;
}
.predict-result .pvalue {
    color: #FFFFFF;
    font-family: 'Sora', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    line-height: 1;
}
.predict-result .punit {
    color: #A8B3C7;
    font-size: 1rem;
    margin-top: 0.3rem;
}

/* Category pill */
.pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 500;
}
.pill-foods { background: #E4EFE7; color: #2E6E44; }
.pill-hobbies { background: #F3E7EF; color: #8A3B72; }
.pill-household { background: #E6EDF5; color: #2C5588; }

/* Data table / dataframe tweaks */
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; }

/* Buttons */
.stButton > button {
    background: var(--amber-500);
    color: var(--navy-950);
    border: none;
    border-radius: 8px;
    font-weight: 700;
    font-family: 'Sora', sans-serif;
    padding: 0.6rem 1.4rem;
    transition: background 0.15s ease;
}
.stButton > button:hover {
    background: var(--amber-400);
    color: var(--navy-950);
}

/* Slider accent */
.stSlider [data-baseweb="slider"] > div > div { background: var(--amber-500) !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] {
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    color: var(--ink-soft);
}
.stTabs [aria-selected="true"] {
    color: var(--navy-950) !important;
    border-bottom-color: var(--amber-500) !important;
}

.footnote {
    color: var(--ink-soft);
    font-size: 0.82rem;
    line-height: 1.6;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# DATA / MODEL LOADING (cached)
# ----------------------------------------------------------------------------
SEQ_LEN = 14
FEATURE_COLS = ["sales", "is_event", "snap"]

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

class NumpyLSTM:
    """Runs the trained LSTM(64, relu) -> Dense(1) model with plain NumPy.
    No TensorFlow needed, so it also works on locked-down laptops."""
    def __init__(self, path):
        w = np.load(path)
        self.k, self.r, self.b = w["kernel"], w["recurrent"], w["bias"]
        self.dk, self.db = w["dense_k"], w["dense_b"]
        self.units = self.r.shape[0]

    def predict(self, X, verbose=0):
        X = np.asarray(X, dtype="float64")
        n, steps, _ = X.shape
        u = self.units
        h = np.zeros((n, u))
        c = np.zeros((n, u))
        for t in range(steps):
            z = X[:, t, :] @ self.k + h @ self.r + self.b
            i = _sigmoid(z[:, :u])
            f = _sigmoid(z[:, u:2 * u])
            g = np.maximum(z[:, 2 * u:3 * u], 0.0)
            o = _sigmoid(z[:, 3 * u:])
            c = f * c + i * g
            h = o * np.maximum(c, 0.0)
        return h @ self.dk + self.db

@st.cache_resource
def load_model():
    return NumpyLSTM("model_weights.npz")

class NumpyScaler:
    """Same 0-1 scaling as the MinMaxScaler used in training, without scikit-learn."""
    def __init__(self, path):
        w = np.load(path)
        self.scale_, self.min_ = w["sc_scale"], w["sc_min"]

    def transform(self, X):
        return np.asarray(X, dtype="float64") * self.scale_ + self.min_

    def inverse_transform(self, X):
        return (np.asarray(X, dtype="float64") - self.min_) / self.scale_

@st.cache_resource
def load_scaler():
    return NumpyScaler("model_weights.npz")

@st.cache_data
def load_data():
    df = pd.read_csv("product_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    with open("product_list.pkl", "rb") as f:
        products = pickle.load(f)
    return df, products

def inverse_sales(scaled_values, scaler):
    """Inverse-transform a 1D array of scaled sales values back to real units."""
    dummy = np.zeros((len(scaled_values), 3))
    dummy[:, 0] = scaled_values
    return scaler.inverse_transform(dummy)[:, 0]

def rmse(a, p):
    return float(np.sqrt(np.mean((a - p) ** 2)))

def smape(a, p):
    return float(np.mean(2 * np.abs(p - a) / (np.abs(a) + np.abs(p) + 1e-8)) * 100)

model = load_model()
scaler = load_scaler()
df, product_list = load_data()

def category_of(pid):
    if pid.startswith("FOODS"):
        return "FOODS"
    if pid.startswith("HOBBIES"):
        return "HOBBIES"
    return "HOUSEHOLD"

def pill_html(cat):
    cls = {"FOODS": "pill-foods", "HOBBIES": "pill-hobbies", "HOUSEHOLD": "pill-household"}[cat]
    return f'<span class="pill {cls}">{cat}</span>'

# ----------------------------------------------------------------------------
# EVALUATE MODEL ON HOLDOUT (cached, computed once)
# ----------------------------------------------------------------------------
@st.cache_data
def evaluate_all_products(_df, _products):
    test_days = 28
    rows = []
    per_product = []
    for pid in _products:
        g = _df[_df["id"] == pid].sort_values("date").reset_index(drop=True)
        feats = g[FEATURE_COLS].values
        actual_raw = inverse_sales(g["sales"].values, scaler)

        seqs, targets, target_raw = [], [], []
        for i in range(len(feats) - SEQ_LEN):
            seqs.append(feats[i:i+SEQ_LEN])
            targets.append(feats[i+SEQ_LEN, 0])
            target_raw.append(actual_raw[i+SEQ_LEN])
        seqs = np.array(seqs)
        if len(seqs) < test_days:
            continue
        X_test = seqs[-test_days:]
        y_test_raw = np.array(target_raw[-test_days:])

        preds_scaled = model.predict(X_test, verbose=0).flatten()
        preds_raw = inverse_sales(preds_scaled, scaler)

        r = rmse(y_test_raw, preds_raw)
        s = smape(y_test_raw, preds_raw)
        per_product.append({
            "product_id": pid,
            "category": category_of(pid),
            "RMSE": r,
            "SMAPE": s,
            "avg_daily_sales": float(y_test_raw.mean())
        })
        rows.append((y_test_raw, preds_raw))

    all_actual = np.concatenate([r[0] for r in rows])
    all_pred = np.concatenate([r[1] for r in rows])
    overall = {"RMSE": rmse(all_actual, all_pred), "SMAPE": smape(all_actual, all_pred)}
    return pd.DataFrame(per_product), overall

perf_df, overall_perf = evaluate_all_products(df, product_list)

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📦 MANIFEST")
    st.markdown(
        '<div style="color:#7D8AA3; font-size:0.85rem; margin-top:-0.6rem; margin-bottom:1.4rem;">'
        'LSTM demand forecasting for retail supply chains</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    page = st.radio("NAVIGATE", ["Live Forecast", "Product History", "Model Performance", "About the Model"], label_visibility="visible")

    st.markdown("---")
    st.markdown(
        '<div style="color:#7D8AA3; font-size:0.78rem; line-height:1.6;">'
        'Trained on 20 SKUs from the M5 (Walmart) dataset spanning Foods, Hobbies '
        'and Household categories across CA, TX &amp; WI stores.</div>',
        unsafe_allow_html=True
    )

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="hero-band">
    <div class="hero-eyebrow">RETAIL DEMAND FORECASTING · LSTM</div>
    <div class="hero-title">Know what sells tomorrow, before it happens.</div>
    <div class="hero-sub">A deep learning model trained on 5+ years of daily sales, holiday
    calendars and SNAP benefit patterns — forecasting next-day demand across 20 products
    to help cut stockouts and overstock.</div>
</div>
""", unsafe_allow_html=True)

# KPI strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">MODEL SMAPE</div>
        <div class="kpi-value">{overall_perf['SMAPE']:.1f}%</div>
        <div class="footnote" style="margin-top:0.3rem;">28-day holdout, all 20 products</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">MODEL RMSE</div>
        <div class="kpi-value">{overall_perf['RMSE']:.1f}</div>
        <div class="footnote" style="margin-top:0.3rem;">units / day, avg error</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">PRODUCTS TRACKED</div>
        <div class="kpi-value">{len(product_list)}</div>
        <div class="footnote" style="margin-top:0.3rem;">Foods · Hobbies · Household</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">HISTORY WINDOW</div>
        <div class="kpi-value">14d</div>
        <div class="footnote" style="margin-top:0.3rem;">days of lookback per forecast</div></div>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# PAGE: LIVE FORECAST
# ----------------------------------------------------------------------------
if page == "Live Forecast":
    st.markdown('<div class="section-head"><h3>Live Forecast</h3><span class="section-tag">interactive</span></div>', unsafe_allow_html=True)

    col_select, col_gap = st.columns([2, 3])
    with col_select:
        selected_pid = st.selectbox("SELECT A PRODUCT", product_list, format_func=lambda x: x.replace("_validation", ""))

    cat = category_of(selected_pid)
    st.markdown(pill_html(cat), unsafe_allow_html=True)

    prod_hist = df[df["id"] == selected_pid].sort_values("date").reset_index(drop=True)
    prod_hist_sales_raw = inverse_sales(prod_hist["sales"].values, scaler)
    last14 = prod_hist.tail(SEQ_LEN).copy()
    last14_sales_raw = inverse_sales(last14["sales"].values, scaler)

    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("**Adjust the last 14 days of sales**")
        st.caption("Pre-filled with real recent history — tweak any value to simulate a scenario.")
        input_vals = []
        cols = st.columns(2)
        for i in range(SEQ_LEN):
            day_label = f"Day −{SEQ_LEN - i}"
            with cols[i % 2]:
                val = st.number_input(day_label, value=float(round(last14_sales_raw[i], 1)), min_value=0.0, step=1.0, key=f"day_{i}")
                input_vals.append(val)

        is_event_input = st.checkbox("Tomorrow is a holiday / event day", value=False)
        snap_input = st.checkbox("Tomorrow is a SNAP benefit day", value=bool(last14["snap"].iloc[-1]))

        predict_clicked = st.button("Run Forecast →", use_container_width=True)

    with right:
        if predict_clicked:
            seq_raw = np.array(input_vals)
            is_event_seq = last14["is_event"].values.copy().astype(float)
            snap_seq = last14["snap"].values.copy().astype(float)
            is_event_seq[-1] = float(is_event_input)
            snap_seq[-1] = float(snap_input)

            dummy = np.zeros((SEQ_LEN, 3))
            dummy[:, 0] = seq_raw
            scaled_sales = scaler.transform(dummy)[:, 0]

            seq_input = np.stack([scaled_sales, is_event_seq, snap_seq], axis=1).reshape(1, SEQ_LEN, 3)
            pred_scaled = model.predict(seq_input, verbose=0).flatten()
            pred_raw = inverse_sales(pred_scaled, scaler)[0]

            st.markdown(f"""
            <div class="predict-result">
                <div class="plabel">PREDICTED DEMAND — NEXT DAY</div>
                <div class="pvalue">{pred_raw:,.0f}</div>
                <div class="punit">units</div>
            </div>
            """, unsafe_allow_html=True)

            avg_recent = float(np.mean(seq_raw[-7:]))
            diff_pct = ((pred_raw - avg_recent) / avg_recent * 100) if avg_recent > 0 else 0
            direction = "above" if diff_pct >= 0 else "below"
            st.markdown(
                f'<div class="footnote">This is <b>{abs(diff_pct):.0f}% {direction}</b> the average of '
                f'the last 7 days you entered ({avg_recent:.0f} units/day).</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown("""
            <div style="border: 1px dashed var(--line); border-radius: 12px; padding: 2.4rem;
                        text-align:center; color: var(--ink-soft); height: 100%;
                        display:flex; align-items:center; justify-content:center; flex-direction:column;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">📈</div>
                <div>Adjust the inputs on the left, then run the forecast<br/>to see tomorrow's predicted demand.</div>
            </div>
            """, unsafe_allow_html=True)

    # Recent history mini chart
    st.markdown('<div class="section-head"><h3>Recent sales trend</h3><span class="section-tag">last 60 days</span></div>', unsafe_allow_html=True)
    recent = prod_hist.tail(60).copy()
    recent_sales_raw = inverse_sales(recent["sales"].values, scaler)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent["date"], y=recent_sales_raw, mode="lines",
        line=dict(color="#4A7BA6", width=2), fill="tozeroy",
        fillcolor="rgba(74,123,166,0.08)", name="Sales"
    ))
    events = recent[recent["is_event"] == 1]
    if len(events) > 0:
        ev_sales = inverse_sales(events["sales"].values, scaler)
        fig.add_trace(go.Scatter(
            x=events["date"], y=ev_sales, mode="markers",
            marker=dict(color="#F0A22E", size=9, symbol="diamond"), name="Event day"
        ))
    fig.update_layout(
        height=280, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#16213A"),
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#EDEAE0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE: PRODUCT HISTORY
# ----------------------------------------------------------------------------
elif page == "Product History":
    st.markdown('<div class="section-head"><h3>Product History</h3><span class="section-tag">full timeline</span></div>', unsafe_allow_html=True)

    selected_pid = st.selectbox("SELECT A PRODUCT", product_list, format_func=lambda x: x.replace("_validation", ""))
    cat = category_of(selected_pid)
    st.markdown(pill_html(cat), unsafe_allow_html=True)

    prod_hist = df[df["id"] == selected_pid].sort_values("date").reset_index(drop=True)
    prod_sales_raw = inverse_sales(prod_hist["sales"].values, scaler)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">TOTAL UNITS SOLD</div>
            <div class="kpi-value">{prod_sales_raw.sum():,.0f}</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">AVG DAILY SALES</div>
            <div class="kpi-value">{prod_sales_raw.mean():,.1f}</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">PEAK DAY</div>
            <div class="kpi-value">{prod_sales_raw.max():,.0f}</div></div>""", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=prod_hist["date"], y=prod_sales_raw, mode="lines",
        line=dict(color="#1E3560", width=1.3), name="Daily sales"
    ))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#16213A"),
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#EDEAE0", title="Units sold"),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        '<div class="footnote">Flat stretches at the start of the timeline reflect days '
        'before the product had meaningful distribution at this store.</div>',
        unsafe_allow_html=True
    )

# ----------------------------------------------------------------------------
# PAGE: MODEL PERFORMANCE
# ----------------------------------------------------------------------------
elif page == "Model Performance":
    st.markdown('<div class="section-head"><h3>Model Performance</h3><span class="section-tag">28-day holdout</span></div>', unsafe_allow_html=True)

    st.markdown("**How the LSTM compares to simple baselines**")
    baseline_df = pd.DataFrame({
        "Model": ["Naive (yesterday repeats)", "Moving average (7-day)", "LSTM (sales only)", "LSTM + holiday/SNAP", "LSTM · 20-product shared model"],
        "RMSE": [46.36, 36.50, 34.17, 29.92, round(overall_perf["RMSE"], 2)],
        "MAPE / SMAPE (%)": [32.88, 30.38, 26.57, 19.92, round(overall_perf["SMAPE"], 2)],
    })
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=baseline_df["Model"], y=baseline_df["MAPE / SMAPE (%)"],
        marker_color=["#C9C2AE", "#C9C2AE", "#8FB3D9", "#4A7BA6", "#F0A22E"],
        text=baseline_df["MAPE / SMAPE (%)"].round(1), textposition="outside"
    ))
    fig_bar.update_layout(
        height=340, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#16213A"),
        yaxis=dict(title="Error % (lower is better)", showgrid=True, gridcolor="#EDEAE0"),
        xaxis=dict(showgrid=False)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown(
        '<div class="footnote">The final bar (amber) uses SMAPE, not MAPE, since several low-volume '
        'products have zero-sale days where MAPE is undefined.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-head"><h3>Accuracy by product</h3><span class="section-tag">volume vs. error</span></div>', unsafe_allow_html=True)

    fig_scatter = go.Figure()
    color_map = {"FOODS": "#3E8E5C", "HOBBIES": "#8A3B72", "HOUSEHOLD": "#2C5588"}
    for cat in ["FOODS", "HOBBIES", "HOUSEHOLD"]:
        sub = perf_df[perf_df["category"] == cat]
        fig_scatter.add_trace(go.Scatter(
            x=sub["avg_daily_sales"], y=sub["SMAPE"], mode="markers",
            marker=dict(size=11, color=color_map[cat]), name=cat,
            text=sub["product_id"].str.replace("_validation", ""),
            hovertemplate="%{text}<br>Avg sales: %{x:.1f}<br>SMAPE: %{y:.1f}%<extra></extra>"
        ))
    fig_scatter.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#16213A"),
        xaxis=dict(title="Average daily sales (units)", showgrid=True, gridcolor="#EDEAE0"),
        yaxis=dict(title="SMAPE (%)", showgrid=True, gridcolor="#EDEAE0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown(
        '<div class="footnote">Higher-volume products (Foods) forecast far more accurately than '
        'low-volume, intermittent-demand items (many Hobbies SKUs) — a well-known pattern in retail '
        'forecasting. Low-volume items may benefit more from specialised methods (e.g. Croston\'s method) '
        'than from a general-purpose LSTM.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-head"><h3>Full breakdown</h3><span class="section-tag">per SKU</span></div>', unsafe_allow_html=True)
    display_df = perf_df.copy()
    display_df["product_id"] = display_df["product_id"].str.replace("_validation", "")
    display_df = display_df.sort_values("SMAPE")[["product_id", "category", "avg_daily_sales", "RMSE", "SMAPE"]]
    display_df.columns = ["Product", "Category", "Avg Daily Sales", "RMSE", "SMAPE (%)"]
    st.dataframe(display_df.round(2), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# PAGE: ABOUT
# ----------------------------------------------------------------------------
else:
    st.markdown('<div class="section-head"><h3>About this model</h3><span class="section-tag">architecture &amp; data</span></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Architecture**
- Single-layer LSTM, 64 memory units
- Dense output layer → next-day sales prediction
- 17,473 trainable parameters
- Input: 14-day rolling window × 3 features
- Trained with Adam optimizer, MSE loss, 30 epochs

**Input features per day**
- Historical unit sales
- Holiday / calendar event flag
- SNAP benefit day flag (state-corrected)
        """)
    with c2:
        st.markdown("""
**Training data**
- Source: M5 Forecasting (Walmart), via Kaggle
- 20 products across Foods, Hobbies, Household
- Stores across California, Texas &amp; Wisconsin
- ~1,913 days of history per product (2011–2016)
- One shared model trained across all 20 SKUs

**Evaluation**
- Last 28 days per product held out as test set
- Compared against naive and moving-average baselines
- SMAPE used to handle zero-sale days safely
        """)

    st.markdown('<div class="section-head"><h3>Why this matters</h3><span class="section-tag">business case</span></div>', unsafe_allow_html=True)
    st.markdown("""
Accurate short-term demand forecasts let retailers hold the right amount of stock — enough
to avoid running out during a busy week, without over-ordering and tying up cash in inventory
that sits on a shelf. This model demonstrates that a relatively small LSTM, trained on readily
available historical sales and calendar data, can meaningfully outperform naive forecasting
methods — while also surfacing where deep learning has limits (very low-volume, intermittent
products), which is just as important a finding for a real deployment.
    """)

st.markdown(
    '<div style="margin-top:3rem; padding-top:1.2rem; border-top:1px solid var(--line); '
    'color:#9199AC; font-size:0.78rem;">Manifest — a demand forecasting demo built on the M5 '
    '(Walmart) dataset. Not affiliated with Walmart Inc.</div>',
    unsafe_allow_html=True
)
