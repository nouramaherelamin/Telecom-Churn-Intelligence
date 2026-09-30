# ============================================================
# TELECOM CHURN INTELLIGENCE
# Premium Purple Telecom Dashboard
# FINAL COMPATIBLE APP
# ============================================================

from pathlib import Path
import base64
import textwrap
import __main__

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.base import BaseEstimator, TransformerMixin


# ============================================================
# MODEL COMPATIBILITY
# ============================================================
# The saved Phase 7 pipeline contains:
#
# Pipeline(
#     features   -> ChurnFeatureEngineer,
#     preprocess -> ColumnTransformer,
#     model      -> HistGradientBoostingClassifier
# )
#
# The original serialized object was saved with the class located
# in __main__. Therefore the class MUST exist before joblib.load().
#
# IMPORTANT:
# This is not a dummy/pass compatibility class.
# It reproduces the feature transformations expected by the
# serialized Phase 7 pipeline.


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        x = X.copy()

        required = [
            "Number vmail messages",
            "Customer service calls",
            "Total day minutes",
            "Total day calls",
            "Total night minutes",
            "Total intl minutes",
            "Total intl calls",
            "International plan",
        ]

        missing = [
            c for c in required
            if c not in x.columns
        ]

        if missing:
            raise ValueError(
                "Missing columns required by "
                f"ChurnFeatureEngineer: {missing}"
            )

        # Phase 5 / Phase 7 engineered features
        x["has_vmail"] = (
            x["Number vmail messages"] > 0
        ).astype(int)

        x["cs_calls_4plus"] = (
            x["Customer service calls"] >= 4
        ).astype(int)

        x["cs_calls_log"] = np.log1p(
            x["Customer service calls"]
        )

        x["total_minutes"] = (
            x["Total day minutes"]
            + x["Total eve minutes"]
            + x["Total night minutes"]
        )

        x["avg_day_min_per_call"] = (
            x["Total day minutes"]
            /
            x["Total day calls"].replace(0, np.nan)
        )

        x["intl_min_per_call"] = (
            x["Total intl minutes"]
            /
            x["Total intl calls"].replace(0, np.nan)
        )

        x["intl_plan_x_day_minutes"] = (
            x["International plan"]
            *
            x["Total day minutes"]
        )

        x["intl_plan_x_cs_calls"] = (
            x["International plan"]
            *
            x["Customer service calls"]
        )

        return (
            x
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )


# Make the class available under __main__ before loading joblib.
__main__.ChurnFeatureEngineer = ChurnFeatureEngineer


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Telecom Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
ASSETS_DIR = APP_DIR / "assets"

DATA_PATHS = [
    ROOT_DIR / "data" / "raw" / "churn_dataset.csv",
    ROOT_DIR / "data" / "processed" / "churn_clean.csv",
    ROOT_DIR / "data" / "churn_dataset.csv",
    ROOT_DIR / "churn_dataset.csv",
]

MODEL_PATHS = [
    ROOT_DIR / "models" / "development_model.joblib",
    ROOT_DIR / "outputs" / "models" / "development_model.joblib",
    ROOT_DIR / "models" / "final_model.joblib",
    ROOT_DIR / "outputs" / "models" / "final_model.joblib",
]

RISK_PATHS = [
    ROOT_DIR / "app" / "data" / "customer_risk_register.csv",
    ROOT_DIR / "data" / "customer_risk_register.csv",
]


# ============================================================
# HELPERS
# ============================================================

def find_existing(paths):

    for path in paths:
        if path.exists():
            return path

    return None


def image_to_base64(path):

    if not path.exists():
        return None

    return base64.b64encode(
        path.read_bytes()
    ).decode("utf-8")


def image_data_uri(path):

    encoded = image_to_base64(path)

    if not encoded:
        return ""

    suffix = path.suffix.lower()

    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".svg": "image/svg+xml",
    }.get(
        suffix,
        "image/png"
    )

    return f"data:{mime};base64,{encoded}"


def render_html(content):

    st.html(
        textwrap.dedent(content).strip()
    )


# ============================================================
# ICONS
# ============================================================

ICON_NAMES = [
    "analytics",
    "chart_donut",
    "churn_drivers",
    "customers",
    "prediction",
    "segmentation",
]

ICON_PATHS = {
    name: ASSETS_DIR / f"{name}.png"
    for name in ICON_NAMES
}


def icon_uri(name):

    path = ICON_PATHS.get(name)

    if path is None:
        return ""

    return image_data_uri(path)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

:root {
    --bg: #05030a;
    --panel: #10091d;
    --panel2: #160d28;
    --purple: #7c3aed;
    --purple2: #9333ea;
    --violet: #a855f7;
    --pink: #ec4899;
    --cyan: #22d3ee;
    --text: #f8f7ff;
    --muted: #938ba3;
    --border: rgba(168,85,247,.18);
}

html, body, [class*="css"] {
    font-family: "Inter", sans-serif;
}

.stApp {
    color: var(--text);
    background:
        radial-gradient(
            circle at 80% 5%,
            rgba(124,58,237,.17),
            transparent 28%
        ),
        radial-gradient(
            circle at 10% 90%,
            rgba(236,72,153,.09),
            transparent 25%
        ),
        linear-gradient(
            135deg,
            #05030a,
            #090512 45%,
            #11071a
        );
}

.block-container {
    max-width: 1500px;
    padding-top: 1.3rem !important;
    padding-bottom: 3rem !important;
}

::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #06040b;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg,#7c3aed,#ec4899);
    border-radius: 20px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background:
        radial-gradient(
            circle at 50% 0%,
            rgba(124,58,237,.16),
            transparent 30%
        ),
        linear-gradient(180deg,#07050e,#090611) !important;
    border-right: 1px solid rgba(168,85,247,.16);
}

section[data-testid="stSidebar"] > div {
    padding: 1rem .8rem;
}

.sidebar-title {
    text-align: center;
    color: #d8b4fe;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: .5px;
}

.sidebar-subtitle {
    text-align: center;
    color: #70677e;
    font-size: 8px;
    letter-spacing: 1.8px;
    margin: 5px 0 25px;
}

/* Sidebar brand + ownership */
.sidebar-logo {
    width: 100%;
    display: flex;
    justify-content: center;
    align-items: center;
    margin: 2px auto 8px;
}

.sidebar-logo img {
    display: block;
    width: 175px;
    max-width: 88%;
    height: auto;
    object-fit: contain;
}

.sidebar-social {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 28px;
    margin: 22px 0 12px;
}

.sidebar-social a {
    color: #bda8d7;
    text-decoration: none !important;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: .2px;
    transition: all .25s ease;
}

.sidebar-social a:hover {
    color: #ffffff;
    text-shadow: 0 0 12px rgba(168,85,247,.75);
    transform: translateY(-2px);
}

.sidebar-copyright {
    text-align: center;
    color: #5f566d;
    font-size: 11px;
    line-height: 1.7;
    margin: 0 0 8px;
}

div[data-testid="stRadio"] > label {
    display: none;
}

div[data-testid="stRadio"] > div {
    gap: 4px;
}

div[data-testid="stRadio"] label {
    padding: 11px 12px !important;
    border-radius: 11px;
    color: #aaa1b9 !important;
    font-size: 12px;
    transition: all .25s ease;
}

div[data-testid="stRadio"] label:hover {
    color: white !important;
    background: rgba(124,58,237,.10);
    transform: translateX(4px);
}

div[data-testid="stRadio"] label:has(input:checked) {
    color: white !important;
    background: linear-gradient(
        90deg,
        #6d28d9,
        #9333ea
    ) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,.25);
}

/* Header */
.page-header {
    animation: pageEnter .7s ease both;
}

.eyebrow {
    color: #a78bfa;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 2.4px;
}

.page-title {
    margin-top: 5px;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(
        90deg,
        #ffffff,
        #d8b4fe,
        #f9a8d4
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.page-description {
    margin-top: 6px;
    color: #898095;
    font-size: 12px;
}

@keyframes pageEnter {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes heroFloat {
    0%, 100% { transform: translate3d(0, -50%, 0) scale(1); }
    50% { transform: translate3d(0, calc(-50% - 10px), 0) scale(1.025); }
}

@keyframes heroGlow {
    0%, 100% { opacity: .78; filter: drop-shadow(0 0 24px rgba(168,85,247,.40)); }
    50% { opacity: 1; filter: drop-shadow(0 0 44px rgba(236,72,153,.60)); }
}

@keyframes heroSweep {
    0% { transform: translateX(-115%) rotate(8deg); opacity: 0; }
    18% { opacity: .16; }
    42% { opacity: 0; }
    100% { transform: translateX(115%) rotate(8deg); opacity: 0; }
}

@keyframes heroPulse {
    0%, 100% { transform: scale(.96); opacity: .25; }
    50% { transform: scale(1.08); opacity: .52; }
}

@keyframes heroFloatMobile {
    0%, 100% { transform: translateY(0) scale(1); }
    50% { transform: translateY(-8px) scale(1.025); }
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    min-height: 390px;
    margin: 24px 0;
    padding: 48px 46px;
    border-radius: 26px;
    border: 1px solid rgba(168,85,247,.30);
    background:
        radial-gradient(
            circle at 82% 45%,
            rgba(168,85,247,.25),
            transparent 27%
        ),
        radial-gradient(
            circle at 70% 100%,
            rgba(236,72,153,.12),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            #140a27,
            #090510
        );
    box-shadow: 0 25px 70px rgba(0,0,0,.38);
    animation: pageEnter .7s ease both;
}

.hero::before {
    content: "";
    position: absolute;
    top: -35%; left: -12%;
    width: 42%; height: 170%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.10), transparent);
    transform: translateX(-115%) rotate(8deg);
    pointer-events: none;
    animation: heroSweep 6s ease-in-out infinite;
}

.hero::after {
    content: "";
    position: absolute;
    right: 13%; top: 50%;
    width: 270px; height: 270px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(168,85,247,.22), rgba(168,85,247,0) 68%);
    transform: translate(50%, -50%);
    animation: heroPulse 4s ease-in-out infinite;
    pointer-events: none;
}

.hero-content {
    position: relative;
    z-index: 4;
    max-width: 58%;
}

.hero-logo {
    position: absolute;
    z-index: 3;
    right: 4.5%;
    top: 50%;
    width: min(40%, 390px);
    max-height: 82%;
    object-fit: contain;
    transform-origin: center;
    animation: heroFloat 4.5s ease-in-out infinite, heroGlow 3.2s ease-in-out infinite;
}

.hero-label {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 999px;
    color: #e9d5ff;
    background: rgba(124,58,237,.12);
    border: 1px solid rgba(168,85,247,.28);
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.hero-title {
    margin-top: 18px;
    font-size: 47px;
    line-height: 1.04;
    font-weight: 800;
    letter-spacing: -2px;
}

.hero-title span {
    background: linear-gradient(
        90deg,
        #a855f7,
        #ec4899,
        #f9a8d4
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    max-width: 590px;
    margin-top: 17px;
    color: #a69eb5;
    font-size: 13px;
    line-height: 1.8;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin-top: 23px;
}

.hero-pill {
    padding: 8px 13px;
    border-radius: 10px;
    color: #dcd6e8;
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.07);
    font-size: 10px;
}

/* KPI */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4,1fr);
    gap: 14px;
    margin: 20px 0 28px;
}

.kpi-card {
    position: relative;
    overflow: hidden;
    min-height: 135px;
    padding: 19px;
    border-radius: 18px;
    background: linear-gradient(
        145deg,
        rgba(25,15,46,.96),
        rgba(12,8,23,.96)
    );
    border: 1px solid rgba(168,85,247,.16);
    box-shadow: 0 15px 40px rgba(0,0,0,.22);
    transition: all .35s ease;
}

.kpi-card:hover {
    transform: translateY(-6px);
    border-color: rgba(236,72,153,.38);
    box-shadow: 0 20px 50px rgba(124,58,237,.17);
}

.kpi-label {
    color: #8d849d;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.4px;
}

.kpi-value {
    margin-top: 13px;
    font-size: 29px;
    font-weight: 800;
    background: linear-gradient(
        90deg,
        white,
        #d8b4fe
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.kpi-note {
    margin-top: 5px;
    color: #70687c;
    font-size: 9px;
}

.section-title {
    margin-top: 25px;
    margin-bottom: 5px;
    font-size: 16px;
    font-weight: 700;
}

.section-subtitle {
    margin-bottom: 15px;
    color: #80778f;
    font-size: 10px;
}

.insights-grid {
    display: grid;
    grid-template-columns: repeat(4,1fr);
    gap: 12px;
    margin-top: 15px;
}

.insight-card {
    padding: 18px;
    border-radius: 16px;
    background: linear-gradient(
        135deg,
        rgba(124,58,237,.10),
        rgba(236,72,153,.035)
    );
    border: 1px solid rgba(168,85,247,.13);
    transition: all .3s ease;
}

.insight-card:hover {
    transform: translateY(-5px);
    border-color: rgba(168,85,247,.32);
}

.insight-number {
    width: 30px;
    height: 30px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 10px;
    border-radius: 9px;
    color: white;
    font-size: 12px;
    font-weight: 800;
    background: linear-gradient(
        135deg,
        #7c3aed,
        #ec4899
    );
}

.insight-title {
    font-size: 11px;
    font-weight: 700;
}

.insight-text {
    margin-top: 6px;
    color: #8d8599;
    font-size: 10px;
    line-height: 1.6;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
.stTextInput input,
.stNumberInput input {
    background: #110b20 !important;
    border: 1px solid rgba(168,85,247,.20) !important;
    color: white !important;
    border-radius: 10px !important;
}

label {
    color: #b9b1c8 !important;
    font-size: 10px !important;
}

.stButton > button {
    border-radius: 11px !important;
    background: linear-gradient(
        135deg,
        #7c3aed,
        #a855f7
    ) !important;
    color: white !important;
    border: 1px solid rgba(216,180,254,.25) !important;
    font-weight: 600 !important;
}

.footer {
    margin-top: 45px;
    padding: 22px;
    text-align: center;
    color: #625a70;
    font-size: 9px;
    border-top: 1px solid rgba(168,85,247,.11);
}

@media(max-width:1000px) {
    .kpi-grid,
    .insights-grid {
        grid-template-columns: repeat(2,1fr);
    }
}

@media(max-width:650px) {
    .kpi-grid,
    .insights-grid {
        grid-template-columns: 1fr;
    }
    .hero {
        min-height: 520px;
        padding: 28px;
    }
    .hero-content {
        max-width: 100%;
    }
    .hero-logo {
        width: 58%;
        max-height: 43%;
        right: 21%;
        top: auto;
        bottom: 22px;
        transform: none;
        animation: heroFloatMobile 4.5s ease-in-out infinite, heroGlow 3.2s ease-in-out infinite;
    }
    .hero-title {
        font-size: 34px;
    }
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    path = find_existing(DATA_PATHS)

    if path is None:
        st.error(
            "Dataset not found. Expected churn_dataset.csv "
            "inside data/raw/."
        )
        st.stop()

    data = pd.read_csv(path)

    # Normalize target if present.
    if "Churn" in data.columns:

        if data["Churn"].dtype == object:

            data["Churn"] = (
                data["Churn"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({
                    "yes": 1,
                    "no": 0,
                    "true": 1,
                    "false": 0,
                    "1": 1,
                    "0": 0,
                })
            )

        data["Churn"] = pd.to_numeric(
            data["Churn"],
            errors="coerce"
        ).astype(int)

    # Normalize model input plan columns.
    for col in [
        "International plan",
        "Voice mail plan",
    ]:

        if col in data.columns and data[col].dtype == object:

            data[col] = (
                data[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({
                    "yes": 1,
                    "no": 0,
                })
            )

    if "Area code" in data.columns:
        data["Area code"] = (
            data["Area code"]
            .astype(str)
        )

    if "Customer service calls" in data.columns:

        data["service_call_group"] = np.where(
            data["Customer service calls"] >= 4,
            "4+ Calls",
            "< 4 Calls",
        )

    data["Churn Label"] = np.where(
        data["Churn"] == 1,
        "Churned",
        "Retained",
    )

    return data


df = load_data()


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    path = find_existing(MODEL_PATHS)

    if path is None:
        return None, "Model file not found."

    try:
        loaded = joblib.load(path)
        return loaded, None

    except Exception as exc:

        return (
            None,
            f"{type(exc).__name__}: {exc}"
        )


model, model_error = load_model()


# ============================================================
# RISK REGISTER
# ============================================================

@st.cache_data
def load_risk_register():

    path = find_existing(RISK_PATHS)

    if path is None:
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


risk_register = load_risk_register()


# ============================================================
# GLOBAL METRICS
# ============================================================

TOTAL_CUSTOMERS = len(df)

CHURNED = int(
    df["Churn"].sum()
)

RETAINED = (
    TOTAL_CUSTOMERS - CHURNED
)

CHURN_RATE = (
    CHURNED /
    TOTAL_CUSTOMERS *
    100
)


# ============================================================
# PLOT STYLE
# ============================================================

PLOT_LAYOUT = dict(

    paper_bgcolor="rgba(0,0,0,0)",

    plot_bgcolor="rgba(0,0,0,0)",

    font=dict(
        family="Inter",
        color="#bdb5cc",
        size=10,
    ),

    margin=dict(
        l=45,
        r=20,
        t=55,
        b=45,
    ),

    xaxis=dict(
        gridcolor="rgba(168,85,247,.08)",
        zerolinecolor="rgba(168,85,247,.08)",
    ),

    yaxis=dict(
        gridcolor="rgba(168,85,247,.08)",
        zerolinecolor="rgba(168,85,247,.08)",
    ),
)


def style_plot(fig, height=320):

    fig.update_layout(
        **PLOT_LAYOUT,
        height=height,
        hoverlabel=dict(
            bgcolor="#17102b",
            font_color="white",
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#aaa1bd",
                size=10,
            ),
        ),
    )

    return fig


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    logo = ASSETS_DIR / "logo_telecom.png"

    if logo.exists():

        sidebar_logo_uri = image_data_uri(logo)
        st.markdown(
            f"""<div class="sidebar-logo">
                <img src="{sidebar_logo_uri}" alt="Telecom Analytics">
            </div>""",
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            '<div class="sidebar-title">'
            'TELECOM CHURN'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="sidebar-subtitle">'
        'CUSTOMER ANALYTICS'
        '</div>',
        unsafe_allow_html=True
    )

    pages = {
        " Overview": "Overview",
        " Customer Analytics": "Customer Analytics",
        " Churn Drivers": "Churn Drivers",
        " Risk Tiers": "Risk Tiers",
        " Risk Predictor": "Risk Predictor",
        " Model Performance": "Model Performance",
    }

    selected_label = st.radio(
        "Navigation",
        list(pages.keys()),
        label_visibility="collapsed",
    )

    selected_page = pages[
        selected_label
    ]

    st.markdown("---")

    st.caption(
        f"Customers: {TOTAL_CUSTOMERS:,}"
    )

    st.caption(
        f"Churn: {CHURN_RATE:.2f}%"
    )

    st.caption(
        "Model: HistGradientBoosting"
    )

    st.caption(
        "Threshold: 0.53"
    )

    st.caption(
        "Model status: "
        + (
            "Loaded"
            if model is not None
            else "Unavailable"
        )
    )

    # Ownership / creator links — centered in the sidebar.
    st.markdown(
        """
        <div class="sidebar-social">
            <a href="https://www.linkedin.com/in/nouramaherelamin/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
            <a href="https://github.com/nouramaherelamin" target="_blank" rel="noopener noreferrer">GitHub</a>
        </div>
        <div class="sidebar-copyright">
             Noura Maher<br>
            Telecom Churn Intelligence
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE HEADER
# ============================================================

render_html(
    f"""
    <div class="page-header">

        <div class="eyebrow">
            TELECOM CUSTOMER ANALYTICS
        </div>

        <div class="page-title">
            {selected_page}
        </div>

        <div class="page-description">
            Customer behavior · churn risk · predictive intelligence
        </div>

    </div>
    """
)


# ============================================================
# OVERVIEW
# ============================================================

if selected_page == "Overview":

    logo = ASSETS_DIR / "logo_telecom.png"

    logo_uri = (
        image_data_uri(logo)
        if logo.exists()
        else ""
    )

    render_html(
        f"""
        <div class="hero">

            <div class="hero-content">

                <div class="hero-label">
                    DATA · MODELING · INSIGHTS · ACTION
                </div>

                <div class="hero-title">
                    Telecom <span>Churn</span><br>
                    Intelligence
                </div>

                <div class="hero-description">
                    Turn customer behavior into actionable churn intelligence.
                    Explore churn drivers, customer risk tiers,
                    predictive performance, and retention priorities.
                </div>

                <div class="hero-pills">

                    <div class="hero-pill">
                        📊 Predict Churn Risk
                    </div>

                    <div class="hero-pill">
                        💡 Understand Drivers
                    </div>

                    <div class="hero-pill">
                        🎯 Prioritize Retention
                    </div>

                </div>

            </div>

            {
                f'<img class="hero-logo" src="{logo_uri}" alt="Telecom Analytics">'
                if logo_uri else ""
            }

        </div>
        """
    )

    render_html(
        f"""
        <div class="kpi-grid">

            <div class="kpi-card">
                <div class="kpi-label">
                    TOTAL CUSTOMERS
                </div>
                <div class="kpi-value">
                    {TOTAL_CUSTOMERS:,}
                </div>
                <div class="kpi-note">
                    customers analyzed
                </div>
            </div>

            <div class="kpi-card">
                <div class="kpi-label">
                    CHURN RATE
                </div>
                <div class="kpi-value">
                    {CHURN_RATE:.2f}%
                </div>
                <div class="kpi-note">
                    {CHURNED:,} customers churned
                </div>
            </div>

            <div class="kpi-card">
                <div class="kpi-label">
                    CHURNED CUSTOMERS
                </div>
                <div class="kpi-value">
                    {CHURNED:,}
                </div>
                <div class="kpi-note">
                    {RETAINED:,} retained
                </div>
            </div>

            <div class="kpi-card">
                <div class="kpi-label">
                    PRIORITY POOL
                </div>
                <div class="kpi-value">
                    62
                </div>
                <div class="kpi-note">
                    High + Very High risk
                </div>
            </div>

        </div>
        """
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        temp = (
            df.groupby(
                "International plan"
            )["Churn"]
            .mean()
            .reset_index()
        )

        temp["Plan"] = temp[
            "International plan"
        ].map({
            0: "No",
            1: "Yes",
        })

        temp["Churn Rate"] = (
            temp["Churn"] * 100
        )

        fig = px.bar(
            temp,
            x="Plan",
            y="Churn Rate",
            text=temp["Churn Rate"].map(
                lambda x: f"{x:.1f}%"
            ),
        )

        fig.update_traces(
            marker_color=[
                "#7c3aed",
                "#ec4899",
            ],
            textposition="outside",
        )

        fig.update_layout(
            title="Churn Rate · International Plan",
            xaxis_title="",
            yaxis_title="Churn Rate %",
        )

        st.plotly_chart(
            style_plot(fig, 320),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with c2:

        temp = (
            df.groupby(
                "service_call_group"
            )["Churn"]
            .mean()
            .reset_index()
        )

        temp["Churn Rate"] = (
            temp["Churn"] * 100
        )

        fig = px.bar(
            temp,
            x="service_call_group",
            y="Churn Rate",
            text=temp["Churn Rate"].map(
                lambda x: f"{x:.1f}%"
            ),
        )

        fig.update_traces(
            marker_color=[
                "#7c3aed",
                "#ec4899",
            ],
            textposition="outside",
        )

        fig.update_layout(
            title="Churn Rate · Service Calls",
            xaxis_title="",
            yaxis_title="Churn Rate %",
        )

        st.plotly_chart(
            style_plot(fig, 320),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with c3:

        if risk_register is not None and "risk_tier" in risk_register:

            counts = (
                risk_register["risk_tier"]
                .value_counts()
                .reindex(
                    [
                        "Low",
                        "Moderate",
                        "High",
                        "Very High",
                    ],
                    fill_value=0,
                )
                .reset_index()
            )

            counts.columns = [
                "Risk Tier",
                "Customers",
            ]

        else:

            counts = pd.DataFrame({
                "Risk Tier": [
                    "Low",
                    "Moderate",
                    "High",
                    "Very High",
                ],
                "Customers": [
                    446,
                    26,
                    3,
                    59,
                ],
            })

        fig = px.bar(
            counts,
            x="Risk Tier",
            y="Customers",
            text="Customers",
        )

        fig.update_traces(
            marker_color=[
                "#7c3aed",
                "#38bdf8",
                "#fbbf24",
                "#ec4899",
            ],
            textposition="outside",
        )

        fig.update_layout(
            title="Customer Risk Tier Distribution",
            xaxis_title="",
            yaxis_title="Customers",
        )

        st.plotly_chart(
            style_plot(fig, 320),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    render_html(
        """
        <div class="section-title">
            Key Insights
        </div>

        <div class="insights-grid">

            <div class="insight-card">
                <div class="insight-number">1</div>
                <div class="insight-title">
                    International Plan
                </div>
                <div class="insight-text">
                    Customers with an international plan show
                    substantially higher observed churn.
                </div>
            </div>

            <div class="insight-card">
                <div class="insight-number">2</div>
                <div class="insight-title">
                    Service Calls
                </div>
                <div class="insight-text">
                    Customers with 4 or more service calls show
                    a much higher observed churn rate.
                </div>
            </div>

            <div class="insight-card">
                <div class="insight-number">3</div>
                <div class="insight-title">
                    Priority Population
                </div>
                <div class="insight-text">
                    62 customers are classified as High or
                    Very High risk in the frozen evaluation.
                </div>
            </div>

            <div class="insight-card">
                <div class="insight-number">4</div>
                <div class="insight-title">
                    Retention Focus
                </div>
                <div class="insight-text">
                    Risk tiers provide an operational way
                    to prioritize retention workflows.
                </div>
            </div>

        </div>
        """
    )


# ============================================================
# CUSTOMER ANALYTICS
# ============================================================

elif selected_page == "Customer Analytics":

    render_html(
        """
        <div class="section-title">
            Explore Customer Behavior
        </div>

        <div class="section-subtitle">
            Filter the customer population and inspect behavioral patterns.
        </div>
        """
    )

    f1, f2, f3, f4 = st.columns(4)

    with f1:
        churn_filter = st.selectbox(
            "Customer Status",
            ["All", "Churned", "Retained"],
        )

    with f2:
        intl_filter = st.selectbox(
            "International Plan",
            ["All", "Yes", "No"],
        )

    with f3:
        vm_filter = st.selectbox(
            "Voice Mail Plan",
            ["All", "Yes", "No"],
        )

    with f4:
        state_filter = st.selectbox(
            "State",
            ["All"] +
            sorted(
                df["State"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),
        )

    filtered = df.copy()

    if churn_filter == "Churned":
        filtered = filtered[filtered["Churn"] == 1]
    elif churn_filter == "Retained":
        filtered = filtered[filtered["Churn"] == 0]

    if intl_filter != "All":

        value = 1 if intl_filter == "Yes" else 0

        filtered = filtered[
            filtered["International plan"] == value
        ]

    if vm_filter != "All":

        value = 1 if vm_filter == "Yes" else 0

        filtered = filtered[
            filtered["Voice mail plan"] == value
        ]

    if state_filter != "All":

        filtered = filtered[
            filtered["State"].astype(str)
            == state_filter
        ]

    st.metric(
        "Filtered Customers",
        f"{len(filtered):,}"
    )

    metric = st.selectbox(
        "Behavior Metric",
        [
            "Total day minutes",
            "Total eve minutes",
            "Total night minutes",
            "Total intl minutes",
            "Customer service calls",
        ],
    )

    fig = px.histogram(
        filtered,
        x=metric,
        color="Churn Label",
        nbins=30,
        barmode="overlay",
        opacity=.72,
        color_discrete_map={
            "Churned": "#ec4899",
            "Retained": "#7c3aed",
        },
    )

    fig.update_layout(
        title=f"{metric} Distribution",
        legend_title="",
    )

    st.plotly_chart(
        style_plot(fig, 380),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    columns = [
        "State",
        "Account length",
        "International plan",
        "Voice mail plan",
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Customer service calls",
        "Churn Label",
    ]

    columns = [
        c for c in columns
        if c in filtered.columns
    ]

    display = filtered[columns].copy()

    for col in [
        "International plan",
        "Voice mail plan",
    ]:

        if col in display.columns:

            display[col] = display[col].map({
                0: "No",
                1: "Yes",
            })

    st.dataframe(
        display,
        use_container_width=True,
        height=430,
        hide_index=True,
    )


# ============================================================
# CHURN DRIVERS
# ============================================================

elif selected_page == "Churn Drivers":

    render_html(
        """
        <div class="section-title">
            Churn Drivers
        </div>

        <div class="section-subtitle">
            Observed churn differences across key customer attributes.
        </div>
        """
    )

    no_intl = (
        df.loc[
            df["International plan"] == 0,
            "Churn"
        ].mean() * 100
    )

    yes_intl = (
        df.loc[
            df["International plan"] == 1,
            "Churn"
        ].mean() * 100
    )

    no_service = (
        df.loc[
            df["Customer service calls"] < 4,
            "Churn"
        ].mean() * 100
    )

    yes_service = (
        df.loc[
            df["Customer service calls"] >= 4,
            "Churn"
        ].mean() * 100
    )

    no_vm = (
        df.loc[
            df["Voice mail plan"] == 0,
            "Churn"
        ].mean() * 100
    )

    yes_vm = (
        df.loc[
            df["Voice mail plan"] == 1,
            "Churn"
        ].mean() * 100
    )

    drivers = pd.DataFrame({
        "Driver": [
            "International Plan",
            "4+ Service Calls",
            "Voice Mail Plan",
        ],
        "Lift": [
            yes_intl - no_intl,
            yes_service - no_service,
            yes_vm - no_vm,
        ],
    })

    fig = px.bar(
        drivers,
        x="Driver",
        y="Lift",
        text=drivers["Lift"].map(
            lambda x: f"{x:+.1f} pp"
        ),
    )

    fig.update_traces(
        marker_color=[
            "#ec4899",
            "#f472b6",
            "#8b5cf6",
        ],
        textposition="outside",
    )

    fig.add_hline(
        y=0,
        line_color="rgba(255,255,255,.25)"
    )

    fig.update_layout(
        title="Observed Churn Lift",
        xaxis_title="",
        yaxis_title="Difference in Churn Rate (pp)",
    )

    st.plotly_chart(
        style_plot(fig, 370),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    features = [
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Customer service calls",
    ]

    rows = []

    for feature in features:

        rows.append({
            "Feature": feature,
            "Retained": df.loc[
                df["Churn"] == 0,
                feature
            ].mean(),
            "Churned": df.loc[
                df["Churn"] == 1,
                feature
            ].mean(),
        })

    comparison = pd.DataFrame(rows)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Retained",
            x=comparison["Feature"],
            y=comparison["Retained"],
            marker_color="#7c3aed",
        )
    )

    fig.add_trace(
        go.Bar(
            name="Churned",
            x=comparison["Feature"],
            y=comparison["Churned"],
            marker_color="#ec4899",
        )
    )

    fig.update_layout(
        title="Average Feature Values by Churn Status",
        barmode="group",
        xaxis_tickangle=-25,
    )

    st.plotly_chart(
        style_plot(fig, 390),
        use_container_width=True,
        config={"displayModeBar": False},
    )


# ============================================================
# RISK TIERS
# ============================================================

elif selected_page == "Risk Tiers":

    render_html(
        """
        <div class="section-title">
            Customer Risk Tiers
        </div>

        <div class="section-subtitle">
            Frozen Phase 8 probabilities grouped into operational risk bands.
        </div>
        """
    )

    if risk_register is not None and "risk_tier" in risk_register:

        risk = (
            risk_register
            .groupby("risk_tier")
            .agg(
                Customers=("customer_row", "size"),
                Share=("customer_row", lambda x: len(x) / len(risk_register) * 100),
                Observed_Churn=("Churn", lambda x: x.mean() * 100),
                Avg_Probability=("churn_probability", lambda x: x.mean() * 100),
            )
            .reindex(
                ["Low", "Moderate", "High", "Very High"]
            )
            .reset_index()
        )

        total_churn = risk_register["Churn"].sum()

        capture = (
            risk_register
            .groupby("risk_tier")["Churn"]
            .sum()
            / total_churn
            * 100
        )

        risk["Churn_Capture"] = (
            risk["risk_tier"]
            .map(capture)
            .fillna(0)
        )

    else:

        risk = pd.DataFrame({
            "risk_tier": [
                "Low",
                "Moderate",
                "High",
                "Very High",
            ],
            "Customers": [
                446,
                26,
                3,
                59,
            ],
            "Share": [
                83.52,
                4.87,
                .56,
                11.05,
            ],
            "Observed_Churn": [
                3.81,
                11.54,
                33.33,
                96.61,
            ],
            "Churn_Capture": [
                21.79,
                3.85,
                1.28,
                73.08,
            ],
        })

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(
            risk,
            x="risk_tier",
            y="Customers",
            text="Customers",
        )

        fig.update_traces(
            marker_color=[
                "#7c3aed",
                "#38bdf8",
                "#fbbf24",
                "#ec4899",
            ],
            textposition="outside",
        )

        fig.update_layout(
            title="Customers by Risk Tier",
            xaxis_title="",
        )

        st.plotly_chart(
            style_plot(fig, 370),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with c2:

        fig = px.bar(
            risk,
            x="risk_tier",
            y="Observed_Churn",
            text=risk["Observed_Churn"].map(
                lambda x: f"{x:.1f}%"
            ),
        )

        fig.update_traces(
            marker_color=[
                "#7c3aed",
                "#38bdf8",
                "#fbbf24",
                "#ec4899",
            ],
            textposition="outside",
        )

        fig.update_layout(
            title="Observed Churn by Risk Tier",
            yaxis_title="Churn Rate %",
            xaxis_title="",
        )

        st.plotly_chart(
            style_plot(fig, 370),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.dataframe(
        risk,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    st.metric(
        "Priority Pool",
        "62 customers"
    )

    st.metric(
        "Priority Churn Capture",
        "74.36%"
    )


# ============================================================
# RISK PREDICTOR
# ============================================================

elif selected_page == "Risk Predictor":

    render_html(
        """
        <div class="section-title">
            Predict Individual Churn Risk
        </div>

        <div class="section-subtitle">
            Enter customer characteristics and estimate churn probability
            using the saved Phase 7 model.
        </div>
        """
    )

    if model is None:

        st.error(
            "The model could not be loaded."
        )

        if model_error:
            st.code(
                model_error,
                language="text"
            )

    else:

        left, right = st.columns(
            [1.15, .85]
        )

        with left:

            c1, c2 = st.columns(2)

            with c1:

                state = st.selectbox(
                    "State",
                    sorted(
                        df["State"]
                        .dropna()
                        .astype(str)
                        .unique()
                    ),
                )

                account_length = st.number_input(
                    "Account Length",
                    1,
                    300,
                    100,
                )

                area_code = st.selectbox(
                    "Area Code",
                    sorted(
                        df["Area code"]
                        .astype(str)
                        .unique()
                    ),
                )

                intl_plan = st.selectbox(
                    "International Plan",
                    ["No", "Yes"],
                )

                voice_plan = st.selectbox(
                    "Voice Mail Plan",
                    ["No", "Yes"],
                )

                vmail_messages = st.number_input(
                    "Number Vmail Messages",
                    0,
                    60,
                    20,
                )

                service_calls = st.number_input(
                    "Customer Service Calls",
                    0,
                    10,
                    1,
                )

            with c2:

                day_minutes = st.number_input(
                    "Total Day Minutes",
                    0.0,
                    500.0,
                    180.0,
                )

                day_calls = st.number_input(
                    "Total Day Calls",
                    0,
                    200,
                    100,
                )

                eve_minutes = st.number_input(
                    "Total Eve Minutes",
                    0.0,
                    500.0,
                    200.0,
                )

                eve_calls = st.number_input(
                    "Total Eve Calls",
                    0,
                    200,
                    100,
                )

                night_minutes = st.number_input(
                    "Total Night Minutes",
                    0.0,
                    500.0,
                    200.0,
                )

                night_calls = st.number_input(
                    "Total Night Calls",
                    0,
                    200,
                    100,
                )

                intl_minutes = st.number_input(
                    "Total Intl Minutes",
                    0.0,
                    100.0,
                    10.0,
                )

                intl_calls = st.number_input(
                    "Total Intl Calls",
                    0,
                    50,
                    4,
                )

            predict = st.button(
                "⚡ Calculate Churn Risk",
                use_container_width=True,
            )

        with right:

            if predict:

                # IMPORTANT:
                # These are the raw columns expected by the
                # serialized ChurnFeatureEngineer.
                input_df = pd.DataFrame({
                    "State": [state],
                    "Account length": [account_length],
                    "Area code": [str(area_code)],
                    "International plan": [
                        1 if intl_plan == "Yes" else 0
                    ],
                    "Voice mail plan": [
                        1 if voice_plan == "Yes" else 0
                    ],
                    "Number vmail messages": [
                        vmail_messages
                    ],
                    "Total day minutes": [
                        day_minutes
                    ],
                    "Total day calls": [
                        day_calls
                    ],
                    "Total eve minutes": [
                        eve_minutes
                    ],
                    "Total eve calls": [
                        eve_calls
                    ],
                    "Total night minutes": [
                        night_minutes
                    ],
                    "Total night calls": [
                        night_calls
                    ],
                    "Total intl minutes": [
                        intl_minutes
                    ],
                    "Total intl calls": [
                        intl_calls
                    ],
                    "Customer service calls": [
                        service_calls
                    ],
                })

                try:

                    probabilities = (
                        model.predict_proba(
                            input_df
                        )[0]
                    )

                    classes = list(
                        getattr(
                            model,
                            "classes_",
                            [0, 1]
                        )
                    )

                    if 1 in classes:
                        churn_index = classes.index(1)

                    else:
                        raise ValueError(
                            "Class 1 was not found in "
                            f"model classes: {classes}"
                        )

                    probability = float(
                        probabilities[churn_index]
                    )

                    if probability < .20:
                        tier = "Low"
                        color = "#8b5cf6"

                    elif probability < .50:
                        tier = "Moderate"
                        color = "#38bdf8"

                    elif probability < .75:
                        tier = "High"
                        color = "#fbbf24"

                    else:
                        tier = "Very High"
                        color = "#ec4899"

                    decision = (
                        "Priority retention + root-cause review"
                        if tier == "Very High"
                        else
                        "Proactive retention + service review"
                        if tier == "High"
                        else
                        "Light-touch engagement"
                        if tier == "Moderate"
                        else
                        "Routine monitoring"
                    )

                    render_html(
                        f"""
                        <div
                            class="kpi-card"
                            style="
                                text-align:center;
                                padding:35px 20px;
                            "
                        >

                            <div class="kpi-label">
                                CHURN PROBABILITY
                            </div>

                            <div
                                style="
                                    margin-top:14px;
                                    font-size:52px;
                                    font-weight:800;
                                    color:{color};
                                "
                            >
                                {probability * 100:.1f}%
                            </div>

                            <div
                                style="
                                    margin-top:8px;
                                    font-size:17px;
                                    font-weight:700;
                                "
                            >
                                {tier} Risk
                            </div>

                            <div
                                style="
                                    margin-top:12px;
                                    color:#8f879f;
                                    font-size:10px;
                                "
                            >
                                Operating threshold · 53%
                            </div>

                        </div>

                        <div
                            class="insight-card"
                            style="margin-top:15px;"
                        >

                            <div class="insight-title">
                                Recommended Workflow
                            </div>

                            <div
                                class="insight-text"
                                style="
                                    font-size:13px;
                                    color:#d8d0e3;
                                "
                            >
                                {decision}
                            </div>

                        </div>
                        """
                    )

                except Exception as exc:

                    st.error(
                        "Prediction failed."
                    )

                    st.code(
                        f"{type(exc).__name__}: {exc}",
                        language="text",
                    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif selected_page == "Model Performance":

    render_html(
        """
        <div class="section-title">
            Model Performance
        </div>

        <div class="section-subtitle">
            Final holdout evaluation from the locked Phase 8 test set.
        </div>
        """
    )

    render_html(
        """
        <div class="kpi-grid">

            <div class="kpi-card">
                <div class="kpi-label">ROC-AUC</div>
                <div class="kpi-value">0.8732</div>
                <div class="kpi-note">frozen test evaluation</div>
            </div>

            <div class="kpi-card">
                <div class="kpi-label">PR-AUC</div>
                <div class="kpi-value">0.8243</div>
                <div class="kpi-note">frozen test evaluation</div>
            </div>

            <div class="kpi-card">
                <div class="kpi-label">RECALL</div>
                <div class="kpi-value">0.7436</div>
                <div class="kpi-note">threshold · 0.53</div>
            </div>

            <div class="kpi-card">
                <div class="kpi-label">PRECISION</div>
                <div class="kpi-value">0.9355</div>
                <div class="kpi-note">frozen test evaluation</div>
            </div>

        </div>
        """
    )

    cm = np.array([
        [452, 4],
        [20, 58],
    ])

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=cm,
                x=[
                    "Predicted Retained",
                    "Predicted Churn",
                ],
                y=[
                    "Actual Retained",
                    "Actual Churn",
                ],
                text=cm,
                texttemplate="%{text}",
                colorscale=[
                    [0.0, "#12091f"],
                    [0.5, "#7c3aed"],
                    [1.0, "#ec4899"],
                ],
                showscale=False,
            )
        ]
    )

    fig.update_layout(
        title="Final Test Confusion Matrix"
    )

    st.plotly_chart(
        style_plot(fig, 360),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.info(
        "Model: HistGradientBoosting + Class Weight | "
        "Frozen operating threshold: 0.53"
    )


# ============================================================
# FOOTER
# ============================================================

render_html(
    """
    <div class="footer">
        <strong>TELECOM CHURN INTELLIGENCE</strong>
        <br><br>
        Customer Analytics · Predictive Modeling · Risk Segmentation
        <br>
        Built with Streamlit & Plotly
    </div>
    """
)
