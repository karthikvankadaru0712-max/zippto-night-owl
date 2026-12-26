import streamlit as st
import plotly.graph_objects as go

THEMES = {
    "dark": {
        "bg": "#0E0B16",
        "surface": "#181326",
        "surface_alt": "#221B36",
        "border": "#32284D",
        "text": "#F5F3FA",
        "muted": "#A9A0C2",
        "brand_purple": "#7C3AED",
        "brand_deep": "#3C006B",
        "accent_orange": "#FF6B2B",
        "accent_coral": "#FF3269",
        "positive": "#10B981",
        "negative": "#EF4444",
        "warning": "#F59E0B",
        "plotly_template": "plotly_dark",
        "grid": "rgba(255,255,255,0.08)",
        "tag_bg": "#4C1D95",
        "tag_text": "#FFFFFF",
    },
    "light": {
        "bg": "#F7F6FB",
        "surface": "#FFFFFF",
        "surface_alt": "#F1EDF9",
        "border": "#E2DAF0",
        "text": "#1A122B",
        "muted": "#5C5275",
        "brand_purple": "#6D28D9",
        "brand_deep": "#3C006B",
        "accent_orange": "#EA580C",
        "accent_coral": "#E11D48",
        "positive": "#059669",
        "negative": "#DC2626",
        "warning": "#D97706",
        "plotly_template": "plotly_white",
        "grid": "rgba(26,18,43,0.08)",
        "tag_bg": "#EDE9FE",
        "tag_text": "#4C1D95",
    },
}


def inject_theme(mode: str) -> dict:
    t = THEMES[mode]
    st.markdown(
        f"""
        <style>
        /* App Canvas & Top Bar */
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        [data-testid="stHeader"] {{
            background-color: {t["bg"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}

        /* Clean, Compact Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {t["surface"]};
            border-right: 1px solid {t["border"]};
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1.2rem;
        }}
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {{
            color: {t["text"]};
        }}

        /* Restyle Multiselect Chips (Replace Default Red with Brand Purple) */
        span[data-baseweb="tag"] {{
            background-color: {t["tag_bg"]} !important;
            color: {t["tag_text"]} !important;
            border-radius: 8px !important;
            border: 1px solid {t["brand_purple"]} !important;
            font-size: 0.78rem !important;
        }}
        span[data-baseweb="tag"] span {{
            color: {t["tag_text"]} !important;
        }}

        /* Inputs, Selectboxes & Expander */
        div[data-baseweb="select"] > div,
        div[data-testid="stExpander"] {{
            background-color: {t["surface_alt"]} !important;
            border-color: {t["border"]} !important;
            border-radius: 10px !important;
            color: {t["text"]} !important;
        }}

        /* Sleek Buttons (Including Moon / Sun Toggle) */
        .stButton > button {{
            background-color: {t["surface_alt"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 999px;
            font-weight: 600;
            padding: 0.35rem 0.9rem;
            transition: all 0.15s ease;
        }}
        .stButton > button:hover {{
            border-color: {t["accent_orange"]};
            color: {t["accent_orange"]};
        }}

        /* Typography */
        h1, h2, h3, h4 {{
            color: {t["text"]} !important;
            letter-spacing: -0.02em;
        }}
        p, li, label {{
            color: {t["text"]};
        }}

        /* Hero Banner */
        .hero-banner {{
            background: linear-gradient(135deg, {t["brand_deep"]} 0%, {t["brand_purple"]} 62%, {t["accent_orange"]} 100%);
            padding: 1.35rem 1.7rem;
            border-radius: 16px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
        }}
        .hero-banner h1 {{
            color: #FFFFFF !important;
            margin: 0;
            font-size: 1.75rem;
            font-weight: 800;
        }}
        .hero-banner p {{
            color: rgba(255, 255, 255, 0.92) !important;
            margin: 0.3rem 0 0 0;
            font-size: 0.95rem;
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #FFFFFF !important;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-bottom: 0.45rem;
        }}

        /* Executive Verdict Box */
        .verdict-box {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-left: 5px solid {t["accent_orange"]};
            border-radius: 12px;
            padding: 0.95rem 1.25rem;
            margin-bottom: 1.1rem;
        }}
        .verdict-title {{
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["accent_orange"]} !important;
            margin-bottom: 0.25rem;
        }}
        .verdict-text {{
            font-size: 0.98rem;
            color: {t["text"]} !important;
            margin: 0;
            line-height: 1.5;
        }}

        /* KPI Cards */
        .kpi-card {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .kpi-card:hover {{
            border-color: {t["accent_orange"]};
            transform: translateY(-2px);
        }}
        .kpi-label {{
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {t["muted"]} !important;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.5rem;
            font-weight: 800;
            color: {t["text"]} !important;
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.77rem;
            color: {t["muted"]} !important;
            margin-top: 0.25rem;
        }}

        /* City Cards & Status Pills */
        .city-card {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.5rem;
        }}
        .pill {{
            display: inline-block;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
        }}
        .pill-green {{ background: rgba(16, 185, 129, 0.15); color: {t["positive"]} !important; }}
        .pill-amber {{ background: rgba(245, 158, 11, 0.16); color: {t["warning"]} !important; }}
        .pill-red   {{ background: rgba(239, 68, 68, 0.16);  color: {t["negative"]} !important; }}

        /* Plain-English Insight Box */
        .insight-card {{
            background-color: {t["surface_alt"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            margin: 0.5rem 0 1rem 0;
            font-size: 0.92rem;
            line-height: 1.5;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid {t["border"]};
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 10px 10px 0 0;
            padding: 0.5rem 1rem;
            font-weight: 600;
            color: {t["muted"]} !important;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {t["brand_purple"]} !important;
            border-color: {t["brand_purple"]} !important;
            color: #FFFFFF !important;
        }}
        .stTabs [aria-selected="true"] * {{
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return t


def render_kpi(col, label: str, value: str, subtitle: str, accent: str = None):
    color_style = f"color: {accent} !important;" if accent else ""
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="{color_style}">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(title: str, body: str):
    st.markdown(
        f"""
        <div class="insight-card">
            <strong>{title}</strong><br/>{body}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, t: dict, title: str = None, height: int = 380) -> go.Figure:
    fig.update_layout(
        template=t["plotly_template"],
        title=dict(text=title, font=dict(size=15, color=t["text"])) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["text"], family="sans-serif"),
        height=height,
        margin=dict(l=20, r=20, t=50 if title else 25, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor=t["grid"], zerolinecolor=t["grid"]),
        yaxis=dict(gridcolor=t["grid"], zerolinecolor=t["grid"]),
    )
    return fig
