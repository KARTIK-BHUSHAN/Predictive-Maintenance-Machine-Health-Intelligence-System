import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Machine Health Intelligence",
    page_icon="⚙️",
    layout="wide",
)

FEATURES = [
    "Temperature",
    "Pressure",
    "Vibration",
    "RotationSpeed",
    "Torque",
    "OperatingHours",
]
TARGET = "Failure"


def generate_demo_data(n=1500, seed=42):
    """Generate a realistic-looking sensor dataset when no CSV is supplied."""
    rng = np.random.default_rng(seed)

    temperature = rng.normal(70, 10, n).clip(35, 120)
    pressure = rng.normal(5.0, 0.9, n).clip(2, 9)
    vibration = rng.normal(2.5, 0.8, n).clip(0.3, 6)
    rotation = rng.normal(1500, 180, n).clip(800, 2200)
    torque = rng.normal(50, 10, n).clip(20, 85)
    hours = rng.uniform(100, 10000, n)

    # Failure probability increases with abnormal operating conditions.
    risk = (
        0.035
        + 0.045 * np.maximum(temperature - 80, 0)
        + 0.16 * np.maximum(pressure - 6, 0)
        + 0.28 * np.maximum(vibration - 3.2, 0)
        + 0.00008 * np.maximum(rotation - 1750, 0)
        + 0.025 * np.maximum(torque - 65, 0)
        + 0.000025 * np.maximum(hours - 7000, 0)
    )
    probability = 1 / (1 + np.exp(-(risk - 0.9)))
    failure = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "Temperature": temperature,
            "Pressure": pressure,
            "Vibration": vibration,
            "RotationSpeed": rotation,
            "Torque": torque,
            "OperatingHours": hours,
            "Failure": failure,
        }
    )


def clean_data(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.replace("_", "", regex=False)
        .str.lower()
    )

    aliases = {
        "temperature": "Temperature",
        "pressure": "Pressure",
        "vibration": "Vibration",
        "rotationspeed": "RotationSpeed",
        "rpm": "RotationSpeed",
        "torque": "Torque",
        "operatinghours": "OperatingHours",
        "hours": "OperatingHours",
        "failure": "Failure",
        "failed": "Failure",
        "target": "Failure",
    }

    rename = {c: aliases[c] for c in df.columns if c in aliases}
    df = df.rename(columns=rename)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=FEATURES + [TARGET]).drop_duplicates()
    df[TARGET] = (df[TARGET] > 0).astype(int)
    df = df.reset_index(drop=True)

    return df, before - len(df)


def anomaly_flags(df):
    """Simple IQR-based abnormal sensor detection."""
    flags = pd.DataFrame(index=df.index)
    for col in FEATURES:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        flags[col] = (df[col] < low) | (df[col] > high)
    flags["AnomalyCount"] = flags.sum(axis=1)
    return flags


def health_score(values):
    """Rule-based 0-100 health score. Higher is healthier."""
    # Practical demo ranges. These are not engineering safety limits.
    ranges = {
        "Temperature": (45, 95),
        "Pressure": (3, 7),
        "Vibration": (0.5, 4),
        "RotationSpeed": (900, 2000),
        "Torque": (25, 75),
        "OperatingHours": (0, 10000),
    }

    penalties = []
    for feature, (low, high) in ranges.items():
        value = float(values[feature])
        if low <= value <= high:
            penalties.append(0)
        else:
            distance = min(abs(value - low), abs(value - high))
            span = high - low
            penalties.append(min(distance / span * 100, 100))

    score = max(0, 100 - np.mean(penalties))
    return round(float(score), 1)


@st.cache_data
def build_model(df):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    random_state=42,
                    class_weight="balanced",
                    max_depth=10,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
    }

    cm = confusion_matrix(y_test, predictions)
    importances = pd.Series(
        model.named_steps["classifier"].feature_importances_,
        index=FEATURES,
    ).sort_values(ascending=False)

    return model, metrics, cm, importances, y_test, predictions


st.markdown(
    """
    <style>
    .main-title {font-size: 2.2rem; font-weight: 700; margin-bottom: 0;}
    .subtitle {color: #6b7280; margin-top: 0.2rem;}
    .risk-box {padding: 18px; border-radius: 12px; border: 1px solid #e5e7eb;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">⚙️ Machine Health Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predictive maintenance dashboard — simple, local, and explainable.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    st.caption(
        "Expected columns: Temperature, Pressure, Vibration, "
        "RotationSpeed, Torque, OperatingHours, Failure"
    )

try:
    if uploaded:
        raw = pd.read_csv(uploaded)
        df, removed = clean_data(raw)
        data_source = "Uploaded CSV"
    else:
        df = generate_demo_data()
        removed = 0
        data_source = "Built-in demo dataset"
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if df[TARGET].nunique() < 2:
    st.error("The Failure column must contain both 0 (normal) and 1 (failure).")
    st.stop()

model, metrics, cm, importances, y_test, predictions = build_model(df)
flags = anomaly_flags(df)

# ─────────────────────────────────────────────────────────────────────────────
# FUTURISTIC UI
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background:
      radial-gradient(circle at 8% 8%, rgba(66,232,255,.10), transparent 28%),
      radial-gradient(circle at 92% 15%, rgba(155,124,255,.12), transparent 30%),
      radial-gradient(circle at 50% 100%, rgba(73,246,165,.06), transparent 32%),
      #050816;
    color: #eef4ff;
    font-family: 'Inter', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1480px; padding: 2rem 3rem 4rem; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080d21 0%, #060a18 100%);
    border-right: 1px solid rgba(125,155,255,.18);
}
section[data-testid="stSidebar"] * { color: #dce6ff !important; }

.hero {
    position: relative;
    overflow: hidden;
    padding: 32px 36px;
    border: 1px solid rgba(66,232,255,.22);
    border-radius: 28px;
    background: linear-gradient(120deg, rgba(13,22,48,.94), rgba(11,17,39,.70));
    box-shadow: 0 25px 80px rgba(0,0,0,.34);
    animation: rise .7s ease both;
}
.eyebrow {
    color: #42e8ff;
    font-size: .72rem;
    letter-spacing: .22em;
    font-weight: 800;
    text-transform: uppercase;
}
.hero h1 {
    margin: 8px 0 5px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.2rem, 4vw, 4.2rem);
    line-height: .98;
    letter-spacing: -.045em;
    background: linear-gradient(90deg,#fff,#9ceeff 45%,#a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: #8e9abb; max-width: 760px; margin: 12px 0 0; }

.section {
    margin: 34px 0 16px;
    display:flex;
    align-items:end;
    justify-content:space-between;
}
.section h2 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.45rem;
    margin: 0;
}
.section small { color: #8e9abb; }

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(18,28,59,.86), rgba(9,15,34,.82));
    border: 1px solid rgba(125,155,255,.18);
    border-radius: 18px;
    padding: 17px 19px;
    min-height: 108px;
    box-shadow: 0 14px 40px rgba(0,0,0,.18);
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    border-color: rgba(66,232,255,.48);
    box-shadow: 0 18px 55px rgba(66,232,255,.09);
}
div[data-testid="stMetricLabel"] { color: #8190b7 !important; }
div[data-testid="stMetricValue"] {
    color: #f2f7ff !important;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem !important;
}

.panel {
    background: rgba(13,20,42,.72);
    border: 1px solid rgba(125,155,255,.18);
    border-radius: 22px;
    padding: 20px;
    box-shadow: 0 18px 60px rgba(0,0,0,.20);
}

div[data-testid="stExpander"] {
    background: rgba(10,16,36,.62);
    border: 1px solid rgba(125,155,255,.18);
    border-radius: 16px;
}

.stButton > button, div[data-testid="stFormSubmitButton"] button {
    border: 1px solid rgba(66,232,255,.38) !important;
    border-radius: 12px !important;
    background: linear-gradient(100deg, rgba(66,232,255,.14), rgba(155,124,255,.18)) !important;
    color: #effaff !important;
    font-weight: 700 !important;
    transition: all .25s ease !important;
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2px);
    border-color: #42e8ff !important;
    box-shadow: 0 0 28px rgba(66,232,255,.18);
}

input, [data-baseweb="select"] > div {
    background: rgba(7,13,30,.78) !important;
    border-color: rgba(125,155,255,.22) !important;
}

.status-pill {
    display:inline-flex;
    align-items:center;
    gap:8px;
    padding:7px 12px;
    border-radius:999px;
    background:rgba(73,246,165,.08);
    border:1px solid rgba(73,246,165,.22);
    color:#8fffc7;
    font-size:.75rem;
    font-weight:700;
}
.dot {
    width:7px;
    height:7px;
    border-radius:50%;
    background:#49f6a5;
    box-shadow:0 0 14px #49f6a5;
}
@keyframes rise {
    from { opacity:0; transform:translateY(18px); }
    to { opacity:1; transform:translateY(0); }
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(125,155,255,.18);
    border-radius: 16px;
    overflow: hidden;
}
hr { border-color: rgba(125,155,255,.13) !important; }

@media (max-width: 900px) {
    .block-container { padding: 1rem; }
    .hero { padding: 24px; }
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div style="padding:8px 4px 22px">
      <div class="eyebrow">CONTROL DECK</div>
      <h2 style="font-family:'Space Grotesk';margin:5px 0 4px;">MACHINE / 01</h2>
      <div style="color:#8190b7;font-size:.8rem;">Predictive maintenance console</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("DATA STREAM · CSV", type=["csv"])
    st.markdown("""
    <div style="margin-top:18px;padding:15px;border-radius:16px;
                background:rgba(66,232,255,.045);
                border:1px solid rgba(66,232,255,.12);
                font-size:.76rem;color:#8190b7;line-height:1.7">
      <b style="color:#b9f5ff">INPUT SCHEMA</b><br>
      Temperature · Pressure · Vibration<br>
      RotationSpeed · Torque · OperatingHours<br>
      <span style="color:#49f6a5">Failure → 0 / 1</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">MACHINE HEALTH INTELLIGENCE · LIVE</div>
  <h1>Predict. Detect.<br>Prevent.</h1>
  <p>Futuristic condition-monitoring workspace for sensor intelligence,
     anomaly discovery and machine failure prediction.</p>
  <div style="margin-top:18px" class="status-pill">
    <span class="dot"></span> ANALYTICS ENGINE ONLINE
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section"><h2>Command Overview</h2>'
    '<small>REAL-TIME DATASET TELEMETRY</small></div>',
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4, gap="medium")
c1.metric("DATA RECORDS", f"{len(df):,}", "loaded")
c2.metric("FAILURE RATE", f"{df[TARGET].mean() * 100:.1f}%", "target signal")
c3.metric("ANOMALOUS ROWS", f"{int((flags['AnomalyCount'] > 0).sum()):,}", "IQR detection")
c4.metric("CLEANED", f"{removed:,}", "rows removed")

st.caption(f"DATA SOURCE  /  {data_source.upper()}")

with st.expander("▸ INSPECT CLEANED TELEMETRY"):
    preview = df.copy()
    preview["AnomalyCount"] = flags["AnomalyCount"]
    st.dataframe(preview.head(20), use_container_width=True)

st.markdown(
    '<div class="section"><h2>Sensor Telemetry</h2>'
    '<small>ABNORMAL BEHAVIOR SCAN · IQR ENGINE</small></div>',
    unsafe_allow_html=True,
)

fig, axes = plt.subplots(2, 3, figsize=(14, 6.5))
fig.patch.set_facecolor("#071022")

for ax, feature in zip(axes.flat, FEATURES):
    ax.set_facecolor("#0b142b")
    ax.hist(df[feature], bins=30, edgecolor="#071022", linewidth=.5)
    ax.set_title(feature, color="#dce6ff", fontsize=11, fontweight="bold")
    ax.set_xlabel("Value", color="#7f8eb2")
    ax.set_ylabel("Count", color="#7f8eb2")
    ax.tick_params(colors="#6f7e9f")
    for spine in ax.spines.values():
        spine.set_color("#1d2b4d")

fig.tight_layout(pad=2)
st.pyplot(fig, clear_figure=True)

anomaly_rows = df[flags["AnomalyCount"] > 0].copy()
anomaly_rows["AnomalyCount"] = flags.loc[anomaly_rows.index, "AnomalyCount"]

a1, a2 = st.columns([1, 2])

with a1:
    st.markdown(f"""
    <div class="panel" style="text-align:center;padding:30px">
      <div class="eyebrow">ANOMALY SIGNAL</div>
      <div style="font-family:'Space Grotesk';font-size:3.5rem;
                  font-weight:700;color:#ffb454;margin:8px 0">
        {len(anomaly_rows):,}
      </div>
      <div style="color:#8190b7">rows outside normal IQR envelope</div>
    </div>
    """, unsafe_allow_html=True)

with a2:
    if not anomaly_rows.empty:
        st.dataframe(
            anomaly_rows.sort_values("AnomalyCount", ascending=False).head(20),
            use_container_width=True,
        )
    else:
        st.success("No abnormal sensor rows detected.")

st.markdown(
    '<div class="section"><h2>Failure Intelligence</h2>'
    '<small>RANDOM FOREST MODEL PERFORMANCE</small></div>',
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("ACCURACY", f"{metrics['Accuracy']:.1%}")
m2.metric("PRECISION", f"{metrics['Precision']:.1%}")
m3.metric("RECALL", f"{metrics['Recall']:.1%}")
m4.metric("F1 SCORE", f"{metrics['F1-score']:.1%}")

left, right = st.columns(2, gap="large")

with left:
    st.markdown(
        '<div class="panel"><div class="eyebrow">CLASSIFICATION MATRIX</div></div>',
        unsafe_allow_html=True,
    )
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    fig_cm.patch.set_facecolor("#071022")
    ax_cm.set_facecolor("#0b142b")
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Failure"],
    ).plot(ax=ax_cm, colorbar=False)
    ax_cm.set_title("Confusion Matrix", color="#dce6ff")
    ax_cm.tick_params(colors="#7f8eb2")
    st.pyplot(fig_cm, clear_figure=True)

with right:
    st.markdown(
        '<div class="panel"><div class="eyebrow">FAILURE DRIVERS</div></div>',
        unsafe_allow_html=True,
    )
    fig_imp, ax_imp = plt.subplots(figsize=(7, 4.5))
    fig_imp.patch.set_facecolor("#071022")
    ax_imp.set_facecolor("#0b142b")
    importances.sort_values().plot(kind="barh", ax=ax_imp)
    ax_imp.set_title("Feature Importance", color="#dce6ff")
    ax_imp.set_xlabel("Importance", color="#7f8eb2")
    ax_imp.tick_params(colors="#7f8eb2")
    for spine in ax_imp.spines.values():
        spine.set_color("#1d2b4d")
    st.pyplot(fig_imp, clear_figure=True)

st.markdown(
    '<div class="section"><h2>Live Machine Scanner</h2>'
    '<small>INTERACTIVE PREDICTION CONSOLE</small></div>',
    unsafe_allow_html=True,
)

with st.form("prediction_form"):
    cols = st.columns(3, gap="large")
    inputs = {}
    defaults = {
        "Temperature": 72.0,
        "Pressure": 5.0,
        "Vibration": 2.4,
        "RotationSpeed": 1500.0,
        "Torque": 50.0,
        "OperatingHours": 4500.0,
    }

    for i, feature in enumerate(FEATURES):
        with cols[i % 3]:
            inputs[feature] = st.number_input(
                feature,
                value=defaults[feature],
                format="%.2f",
            )

    submitted = st.form_submit_button(
        "⚡ RUN MACHINE DIAGNOSTIC",
        type="primary",
        use_container_width=True,
    )

if submitted:
    sample = pd.DataFrame([inputs])
    failure_probability = float(model.predict_proba(sample)[0, 1])
    prediction = int(failure_probability >= 0.5)
    score = health_score(inputs)

    st.markdown("---")

    r1, r2, r3 = st.columns(3, gap="large")
    r1.metric("HEALTH SCORE", f"{score}/100")
    r2.metric("FAILURE PROBABILITY", f"{failure_probability:.1%}")
    r3.metric(
        "MACHINE STATE",
        "⚠️ FAILURE RISK" if prediction else "✓ NORMAL",
    )

    if prediction:
        st.warning(
            "ELEVATED FAILURE RISK — inspect the machine and review "
            "sensor values before continued operation."
        )
    else:
        st.success("SYSTEM NOMINAL — the model currently predicts normal operation.")

    if score < 60:
        st.error(
            "HEALTH STATUS: CRITICAL — several sensor values are outside "
            "the configured demo ranges."
        )
    elif score < 80:
        st.warning("HEALTH STATUS: WATCH — monitor the machine closely.")
    else:
        st.success(
            "HEALTH STATUS: OPTIMAL — values remain inside the configured demo ranges."
        )

st.divider()

st.markdown("""
<div style="display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap;
            color:#657393;font-size:.72rem;letter-spacing:.06em">
  <span>⚙ MACHINE HEALTH INTELLIGENCE · LOCAL ANALYTICS</span>
  <span>SYNTHETIC DEMO THRESHOLDS · NOT INDUSTRIAL SAFETY LIMITS</span>
</div>
""", unsafe_allow_html=True)

# RUN:
# python -m streamlit run app.py
