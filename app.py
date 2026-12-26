import gc
import json
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow as pa
import streamlit as st

from bonus import render_bonus_tab
from ui import inject_theme, render_insight, render_kpi, style_fig

st.set_page_config(
    page_title="Zippto Night Owl | Executive & Analytics Dashboard",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _welch_p(a: np.ndarray, b: np.ndarray) -> float:
    se = math.sqrt(float(a.var(ddof=1)) / len(a) + float(b.var(ddof=1)) / len(b))
    if se == 0:
        return 1.0
    t_stat = abs(float(a.mean() - b.mean())) / se
    return math.erfc(t_stat / math.sqrt(2.0))


# ------------------------------------------------------------------
# 1. Ultra-Lean Loader: Pre-Aggregates Once & Frees 317K Raw Rows
# ------------------------------------------------------------------
@st.cache_resource
def load_compact_data():
    needed_cols = [
        "customer_id", "store_id", "city_clean", "week", "hour", "band",
        "is_night", "gmv", "refund_amt", "net_gmv", "net_rev",
        "rider_cost", "pack_cost", "margin_pre", "on_time", "experiment_group",
    ]
    df = pd.read_parquet("orders_clean.parquet", columns=needed_cols)
    df["since_launch"] = df["week"] >= 9
    df["on_time_int"] = df["on_time"].astype("int32")

    stores = pd.read_csv("stores.csv")
    with open("cost_sheet.json", "r") as f:
        cost_sheet = json.load(f)
    assignments = pd.read_csv("assignments.csv", usecols=["customer_id", "experiment_group"])
    user_group_shares = assignments["experiment_group"].value_counts(normalize=True).to_dict()
    total_assigned = len(assignments)

    # A) Compact Aggregated Cube (~18K rows, <2 MB RAM)
    agg = (
        df.groupby(
            ["week", "city_clean", "store_id", "hour", "band", "is_night", "since_launch", "experiment_group"],
            observed=True,
        )
        .agg(
            orders=("gmv", "size"),
            gmv=("gmv", "sum"),
            refund_amt=("refund_amt", "sum"),
            net_gmv=("net_gmv", "sum"),
            net_rev=("net_rev", "sum"),
            rider_cost=("rider_cost", "sum"),
            pack_cost=("pack_cost", "sum"),
            margin_pre=("margin_pre", "sum"),
            on_time_sum=("on_time_int", "sum"),
        )
        .reset_index()
    )

    # B) Pre-Compute Exact User-Level Experiment Metrics (All 42,000 Users)
    sl_n = df[df["since_launch"] & df["is_night"]]
    sl_d = df[df["since_launch"] & (~df["is_night"])]
    pre_d = df[(~df["since_launch"]) & (~df["is_night"])]

    u_ord = sl_n.groupby("customer_id").size()
    u_mar = sl_n.groupby("customer_id")["margin_pre"].sum()

    eu = assignments.copy()
    eu["night_orders"] = eu["customer_id"].map(u_ord).fillna(0.0)
    eu["converted"] = (eu["night_orders"] > 0).astype(float)
    eu["night_margin"] = eu["customer_id"].map(u_mar).fillna(0.0)

    ctrl = eu[eu["experiment_group"] == "control"]
    trt = eu[eu["experiment_group"] == "free_delivery"]

    ord_c, ord_t = float(ctrl["night_orders"].mean()), float(trt["night_orders"].mean())
    conv_c, conv_t = float(ctrl["converted"].mean()) * 100, float(trt["converted"].mean()) * 100
    m_c, m_t = float(ctrl["night_margin"].mean()), float(trt["night_margin"].mean())

    wk_rows = []
    n_c, n_t = len(ctrl), len(trt)
    for w in range(1, 9):
        w_cnt = sl_n[sl_n["week"] == w + 8].groupby("customer_id").size()
        vc = ctrl["customer_id"].map(w_cnt).fillna(0.0).values
        vt = trt["customer_id"].map(w_cnt).fillna(0.0).values
        mc, mt = float(vc.mean()), float(vt.mean())
        lift = mt / mc - 1.0
        se_lift = (mt / mc) * math.sqrt(float(vt.var(ddof=1)) / (n_t * mt**2) + float(vc.var(ddof=1)) / (n_c * mc**2))
        wk_rows.append(
            {
                "Week": f"Week {w}",
                "Control": mc,
                "Free Delivery": mt,
                "Lift (%)": lift * 100,
                "CI Low (%)": (lift - 1.96 * se_lift) * 100,
                "CI High (%)": (lift + 1.96 * se_lift) * 100,
            }
        )

    exp_data = {
        "total_users": total_assigned,
        "ord_c": ord_c,
        "ord_t": ord_t,
        "lift_pct": (ord_t / ord_c - 1.0) * 100,
        "conv_c": conv_c,
        "conv_t": conv_t,
        "p_conv": _welch_p(trt["converted"].values, ctrl["converted"].values),
        "m_c": m_c,
        "m_t": m_t,
        "m_diff": m_t - m_c,
        "wk_df": pd.DataFrame(wk_rows),
    }

    # C) Pre-Compute Daytime Halo Effect (Bonus 1)
    day_post = sl_d.groupby("customer_id").size()
    day_pre = pre_d.groupby("customer_id").size()
    eu["day_post"] = eu["customer_id"].map(day_post).fillna(0.0)
    eu["day_pre"] = eu["customer_id"].map(day_pre).fillna(0.0)

    c_day_vals = eu.loc[eu["experiment_group"] == "control", "day_post"].values
    t_day_vals = eu.loc[eu["experiment_group"] == "free_delivery", "day_post"].values

    nb = eu[eu["night_orders"] > 0]
    db = eu[eu["night_orders"] == 0]
    nb_pre, nb_post = float(nb["day_pre"].mean()), float(nb["day_post"].mean())
    db_pre, db_post = float(db["day_pre"].mean()), float(db["day_post"].mean())

    halo_data = {
        "c_day": float(c_day_vals.mean()),
        "t_day": float(t_day_vals.mean()),
        "p_day": _welch_p(t_day_vals, c_day_vals),
        "nb_pre": nb_pre,
        "nb_post": nb_post,
        "did": (nb_post - nb_pre) - (db_post - db_pre),
        "plot_df": pd.DataFrame(
            {
                "User Segment": ["Night Buyers", "Night Buyers", "Day-Only Users", "Day-Only Users"],
                "Period": ["Pre-Launch (Wks 1–8)", "Post-Launch (Wks 9–16)", "Pre-Launch (Wks 1–8)", "Post-Launch (Wks 9–16)"],
                "Avg Daytime Orders / User": [nb_pre, nb_post, db_pre, db_post],
            }
        ),
    }

    # Free all raw 317K-row objects immediately
    del df, sl_n, sl_d, pre_d, eu, ctrl, trt, assignments
    gc.collect()
    pa.default_memory_pool().release_unused()

    return agg, stores, cost_sheet, user_group_shares, exp_data, halo_data


agg, stores, cost_sheet, USER_GROUP_SHARES, exp_data, halo_data = load_compact_data()

STORE_COST_PER_NIGHT = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
GROSS_MARGIN_RATE = float(cost_sheet["gross_margin_on_goods"])
N_LAUNCH_NIGHTS = 56
ALL_CITIES = sorted(agg["city_clean"].unique().tolist())
ALL_BANDS = sorted(agg["band"].unique().tolist())
ALL_GROUPS = ["free_delivery", "control"]
MIN_WK, MAX_WK = int(agg["week"].min()), int(agg["week"].max())

PRESETS = [
    "All Orders (Since Launch)",
    "🌙 Night Orders Only (12–4 AM)",
    "🚨 Loss-Making Cities (Hyd + Gur)",
    "🏆 Top Cities (Blr + Mum)",
]

# ------------------------------------------------------------------
# 2. Session State & Callbacks
# ------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "dark"
if "preset" not in st.session_state:
    st.session_state.preset = PRESETS[0]
if "period" not in st.session_state:
    st.session_state.period = "Since launch (Weeks 9–16)"
if "sel_cities" not in st.session_state:
    st.session_state.sel_cities = ALL_CITIES.copy()
if "sel_bands" not in st.session_state:
    st.session_state.sel_bands = ALL_BANDS.copy()
if "sel_weeks" not in st.session_state:
    st.session_state.sel_weeks = (9, MAX_WK)
if "sel_groups" not in st.session_state:
    st.session_state.sel_groups = ALL_GROUPS.copy()
if "alloc_method" not in st.session_state:
    st.session_state.alloc_method = "Share of Night Orders (Default)"


def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"


def apply_preset():
    p = st.session_state.preset
    st.session_state.period = "Since launch (Weeks 9–16)"
    st.session_state.sel_weeks = (9, MAX_WK)
    st.session_state.sel_groups = ALL_GROUPS.copy()

    if p == "🌙 Night Orders Only (12–4 AM)":
        st.session_state.sel_cities = ALL_CITIES.copy()
        st.session_state.sel_bands = ["1. Night (0-4)"]
    elif p == "🚨 Loss-Making Cities (Hyd + Gur)":
        st.session_state.sel_cities = ["Hyderabad", "Gurugram"]
        st.session_state.sel_bands = ["1. Night (0-4)"]
    elif p == "🏆 Top Cities (Blr + Mum)":
        st.session_state.sel_cities = ["Bengaluru", "Mumbai"]
        st.session_state.sel_bands = ["1. Night (0-4)"]
    else:
        st.session_state.sel_cities = ALL_CITIES.copy()
        st.session_state.sel_bands = ALL_BANDS.copy()


def reset_filters():
    st.session_state.preset = PRESETS[0]
    apply_preset()


t = inject_theme(st.session_state.theme)

# ------------------------------------------------------------------
# 3. Clean, Uncluttered Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🦉 Zippto Controls")
    st.caption("Pick a quick view or customize filters below.")

    st.selectbox("Quick View", PRESETS, key="preset", on_change=apply_preset)
    st.radio("Time Window", ["Since launch (Weeks 9–16)", "All 16 weeks (Pre + Post)"], key="period")
    st.multiselect("Cities", ALL_CITIES, key="sel_cities")

    with st.expander("⚙️ Advanced Filters", expanded=False):
        st.multiselect("Hour Band", ALL_BANDS, key="sel_bands")

        wk_min_bound = 9 if st.session_state.period.startswith("Since") else MIN_WK
        cur_w0, cur_w1 = st.session_state.sel_weeks
        st.session_state.sel_weeks = (max(wk_min_bound, cur_w0), max(wk_min_bound, cur_w1))
        st.slider("Week Range", wk_min_bound, MAX_WK, key="sel_weeks")

        st.multiselect(
            "A/B Test Group",
            ALL_GROUPS,
            key="sel_groups",
            format_func=lambda g: "Free Delivery (₹0)" if g == "free_delivery" else "Control (₹25)",
        )

        st.selectbox(
            "Shared Night Store Cost Split",
            ["Share of Night Orders (Default)", "Share of Assigned Users"],
            key="alloc_method",
            help="Used only when filtering to a single A/B group, since night stores serve both groups.",
        )

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    st.button("↺ Reset All Filters", on_click=reset_filters, use_container_width=True)

period = st.session_state.period
sel_cities = st.session_state.sel_cities
sel_bands = st.session_state.sel_bands
sel_weeks = st.session_state.sel_weeks
sel_groups = st.session_state.sel_groups
alloc_method = st.session_state.alloc_method

# ------------------------------------------------------------------
# 4. Top Bar with Moon / Sun Theme Toggle
# ------------------------------------------------------------------
top_left, top_right = st.columns([9, 1.4])
with top_left:
    st.caption(
        f"Active View: **{st.session_state.preset}** · {len(sel_cities)}/4 Cities · Weeks {sel_weeks[0]}–{sel_weeks[1]}"
    )
with top_right:
    toggle_icon = "☀️" if st.session_state.theme == "dark" else "🌙"
    toggle_tip = "Switch to Light Mode" if st.session_state.theme == "dark" else "Switch to Dark Mode"
    st.button(toggle_icon, on_click=toggle_theme, help=toggle_tip, use_container_width=True)

st.markdown(
    """
    <div class="hero-banner">
        <span class="hero-badge">DATA ANALYTICS & EXPERIMENTATION · 16 WEEKS · 316,981 CLEAN ORDERS</span>
        <h1>🦉 Zippto Night Owl — Should We Scale Midnight Delivery?</h1>
        <p>Clear, interactive decision dashboard for business leaders and technical reviewers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="verdict-box">
        <div class="verdict-title">Executive Verdict — CFO vs. Growth</div>
        <p class="verdict-text">
            <strong>Do not scale night delivery as-is.</strong> Pause night operations in <strong>Hyderabad (-₹52.14/order)</strong> and <strong>Gurugram (-₹50.65/order)</strong>, end the <strong>free-delivery waiver</strong> (loses ₹12.48/user and fades to ~0% lift by Week 8), and keep <strong>Bengaluru (-₹1.77)</strong> & <strong>Mumbai (-₹9.41)</strong> on a 4-week review toward the <strong>47 orders/store-night</strong> break-even target.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 5. Core Filtering & Prorated Fixed Cost Engine
# ------------------------------------------------------------------
def compute_fixed_store_cost(cities, wk_range, bands, groups, method):
    night_selected = "1. Night (0-4)" in bands
    launch_weeks = [w for w in range(wk_range[0], wk_range[1] + 1) if w >= 9]
    n_nights = len(launch_weeks) * 7
    n_stores = int(stores[(stores["night_enabled"]) & (stores["city"].isin(cities))].shape[0])

    if not night_selected or n_nights == 0 or n_stores == 0:
        return 0.0, 0, n_stores, n_nights, 1.0

    full_pool = n_stores * n_nights * STORE_COST_PER_NIGHT

    if len(groups) == 1:
        grp = groups[0]
        if method.startswith("Share of Night Orders"):
            bn = agg[
                agg["since_launch"]
                & agg["is_night"]
                & agg["city_clean"].isin(cities)
                & agg["week"].between(wk_range[0], wk_range[1])
            ]
            total_bn = int(bn["orders"].sum())
            grp_bn = int(bn.loc[bn["experiment_group"] == grp, "orders"].sum())
            share = grp_bn / total_bn if total_bn > 0 else 0.0
        else:
            share = float(USER_GROUP_SHARES.get(grp, 0.5))
        return full_pool * share, n_stores * n_nights, n_stores, n_nights, share

    return full_pool, n_stores * n_nights, n_stores, n_nights, 1.0


mask = (
    agg["city_clean"].isin(sel_cities)
    & agg["band"].isin(sel_bands)
    & agg["week"].between(sel_weeks[0], sel_weeks[1])
    & agg["experiment_group"].isin(sel_groups)
)
if period.startswith("Since"):
    mask &= agg["since_launch"]

f = agg[mask]
total_orders = int(f["orders"].sum())

if total_orders == 0:
    st.warning("No orders match your current filter selection. Click **↺ Reset All Filters** in the sidebar.")
    st.stop()

fixed_cost, store_nights, n_stores, n_nights, grp_share = compute_fixed_store_cost(
    sel_cities, sel_weeks, sel_bands, sel_groups, alloc_method
)
total_gmv = float(f["gmv"].sum())
var_margin_total = float(f["margin_pre"].sum())
var_margin_per_order = var_margin_total / total_orders
cm_total = var_margin_total - fixed_cost
cm_per_order = cm_total / total_orders
on_time_pct = float(f["on_time_sum"].sum()) / total_orders * 100

if len(sel_groups) == 1:
    st.info(
        f"**Single-Group Filter Active ({sel_groups[0]}):** Night stores serve both groups. "
        f"Allocated fixed store cost uses **{alloc_method}** ({grp_share*100:.1f}% share = ₹{fixed_cost:,.0f}). "
        f"Variable margin (₹{var_margin_per_order:,.2f}/order) is exact."
    )

k1, k2, k3, k4, k5, k6 = st.columns(6)
render_kpi(k1, "Delivered Orders", f"{total_orders:,}", "Cleaned, real orders")
render_kpi(k2, "Avg Order Value", f"₹{total_gmv / total_orders:,.2f}", f"GMV: ₹{total_gmv/1e7:.2f} Cr")
render_kpi(
    k3,
    "Variable Margin / Order",
    f"₹{var_margin_per_order:,.2f}",
    "Profit before store rent",
    accent=t["positive"] if var_margin_per_order >= 0 else t["negative"],
)
render_kpi(k4, "Fixed Night Store Cost", f"₹{fixed_cost:,.0f}", f"{n_stores} stores × {n_nights} nights")
render_kpi(
    k5,
    "Final Margin / Order",
    f"₹{cm_per_order:,.2f}",
    f"Total CM: ₹{cm_total/1e5:,.2f} L",
    accent=t["positive"] if cm_per_order >= 0 else t["negative"],
)
render_kpi(k6, "On-Time Delivery", f"{on_time_pct:.1f}%", "Delivered within promise")

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 6. Six-Tab Layout
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📊 Executive Overview",
        "💰 Unit Economics & Break-Even",
        "🧪 Free Delivery Experiment",
        "🏙️ City & Store Drill-Down",
        "✅ Data Quality & Validation",
        "🚀 Bonus Lab (Halo, Forecast & Chat)",
    ]
)

sl = agg[agg["since_launch"]]
sl_night = sl[sl["is_night"]]
sl_day = sl[~sl["is_night"]]

sl_ord = int(sl["orders"].sum())
sl_n_ord = int(sl_night["orders"].sum())
sl_d_ord = int(sl_day["orders"].sum())

# ==================== TAB 1: EXECUTIVE OVERVIEW ====================
with tab1:
    st.subheader("Night vs. Day at a Glance (Since Launch)")
    full_night_store_cost = 16 * N_LAUNCH_NIGHTS * STORE_COST_PER_NIGHT

    night_cm_bench = (float(sl_night["margin_pre"].sum()) - full_night_store_cost) / sl_n_ord
    day_cm_bench = float(sl_day["margin_pre"].sum()) / sl_d_ord
    night_ref_rate = -float(sl_night["refund_amt"].sum()) / float(sl_night["gmv"].sum()) * 100
    day_ref_rate = -float(sl_day["refund_amt"].sum()) / float(sl_day["gmv"].sum()) * 100

    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        comp_df = pd.DataFrame(
            {
                "Metric": [
                    "Delivered Orders",
                    "Share of Orders",
                    "Average Order Value (AOV)",
                    "On-Time Delivery %",
                    "Refund Rate (% of GMV)",
                    "Variable Margin / Order",
                    "Final Contribution Margin / Order",
                ],
                "🌙 Night (12–4 AM)": [
                    f"{sl_n_ord:,}",
                    f"{sl_n_ord / sl_ord * 100:.2f}%",
                    f"₹{float(sl_night['gmv'].sum()) / sl_n_ord:,.2f}",
                    f"{float(sl_night['on_time_sum'].sum()) / sl_n_ord * 100:.2f}%",
                    f"{night_ref_rate:.2f}%",
                    f"+₹{float(sl_night['margin_pre'].sum()) / sl_n_ord:,.2f}",
                    f"₹{night_cm_bench:,.2f}",
                ],
                "☀️ Day (6 AM–12 AM)": [
                    f"{sl_d_ord:,}",
                    f"{sl_d_ord / sl_ord * 100:.2f}%",
                    f"₹{float(sl_day['gmv'].sum()) / sl_d_ord:,.2f}",
                    f"{float(sl_day['on_time_sum'].sum()) / sl_d_ord * 100:.2f}%",
                    f"{day_ref_rate:.2f}%",
                    f"+₹{day_cm_bench:,.2f}",
                    f"+₹{day_cm_bench:,.2f}",
                ],
                "Key Takeaway": [
                    "Day has 5× higher volume",
                    "Night is 16.9% of total",
                    "Day baskets are ₹100 larger",
                    "Night is +13.7 pts faster",
                    "Night has more refunds",
                    "Night riders cost ₹58 vs ₹34",
                    "₹118.69 margin gap per order",
                ],
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_right:
        wk_trend = f.groupby(["week", "is_night"])["orders"].sum().reset_index()
        wk_trend["Window"] = wk_trend["is_night"].map({True: "🌙 Night (12–4 AM)", False: "☀️ Day"})
        fig_wk = px.line(
            wk_trend,
            x="week",
            y="orders",
            color="Window",
            markers=True,
            color_discrete_map={
                "🌙 Night (12–4 AM)": t["accent_orange"],
                "☀️ Day": t["brand_purple"],
            },
            labels={"week": "Week Number", "orders": "Delivered Orders"},
        )
        st.plotly_chart(style_fig(fig_wk, t, "Weekly Order Trend (Filtered View)", height=315), use_container_width=True)

    st.markdown("### City Health Scorecard (Night Delivery Since Launch)")
    render_insight(
        "Why is Night Delivery losing money?",
        "Every night order actually makes <strong>+₹48.71</strong> before store rent. The loss comes from paying <strong>₹2,300/night per store</strong> when order volume is too low. A store needs <strong>47.2 orders/night</strong> to break even — Bengaluru is close (45), while Hyderabad & Gurugram sit at ~23.",
    )

    city_cols = st.columns(4)
    for idx, cname in enumerate(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]):
        cn = sl_night[sl_night["city_clean"] == cname]
        cn_ord = int(cn["orders"].sum())
        c_stores = int(stores[(stores["city"] == cname) & (stores["night_enabled"])].shape[0])
        c_fixed = c_stores * N_LAUNCH_NIGHTS * STORE_COST_PER_NIGHT
        c_cm = (float(cn["margin_pre"].sum()) - c_fixed) / cn_ord
        c_opsn = cn_ord / (c_stores * N_LAUNCH_NIGHTS)

        if c_cm >= -5:
            badge_cls, action, val_color = "pill-green", "Keep & Optimize", t["warning"]
        elif c_cm >= -15:
            badge_cls, action, val_color = "pill-amber", "4-Week Review", t["warning"]
        else:
            badge_cls, action, val_color = "pill-red", "Pause Night Ops", t["negative"]

        city_cols[idx].markdown(
            f"""
            <div class="city-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                    <strong style="font-size:1.05rem;">{cname}</strong>
                    <span class="pill {badge_cls}">{action}</span>
                </div>
                <div style="font-size:1.45rem; font-weight:800; color:{val_color};">₹{c_cm:,.2f} / order</div>
                <div style="font-size:0.82rem; color:{t['muted']}; margin-top:0.35rem;">
                    <strong>{c_opsn:.1f}</strong> orders / store-night (target: 47.2)<br/>
                    Total night orders: <strong>{cn_ord:,}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==================== TAB 2: UNIT ECONOMICS & BREAK-EVEN ====================
with tab2:
    st.subheader("Where Does Every Rupee Go? (Unit Economics Waterfall)")

    sl_ue = sl[sl["city_clean"].isin(sel_cities) & sl["week"].between(max(9, sel_weeks[0]), sel_weeks[1])]
    ue_night = sl_ue[sl_ue["is_night"]]
    ue_day = sl_ue[~sl_ue["is_night"]]
    ue_n_ord = int(ue_night["orders"].sum())
    ue_d_ord = int(ue_day["orders"].sum())

    ue_n_weeks = len([w for w in range(sel_weeks[0], sel_weeks[1] + 1) if w >= 9])
    ue_n_nights = ue_n_weeks * 7
    ue_n_stores = int(stores[(stores["night_enabled"]) & (stores["city"].isin(sel_cities))].shape[0])
    ue_fixed_total = ue_n_stores * ue_n_nights * STORE_COST_PER_NIGHT

    wf_mode = st.radio("Select Waterfall View:", ["🌙 Night Order Breakdown", "☀️ Day Order Breakdown"], horizontal=True)

    if wf_mode.startswith("🌙") and ue_n_ord > 0:
        net_rev = float(ue_night["net_rev"].sum()) / ue_n_ord
        rider_c = float(ue_night["rider_cost"].sum()) / ue_n_ord
        pack_c = float(ue_night["pack_cost"].sum()) / ue_n_ord
        var_m = float(ue_night["margin_pre"].sum()) / ue_n_ord
        store_c_ord = ue_fixed_total / ue_n_ord
        final_cm = var_m - store_c_ord

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "total", "relative", "total"],
                x=[
                    "Net Revenue<br>(22% GMV + Fee)",
                    "Rider Cost<br>(Night Rate)",
                    "Packaging",
                    "Variable Margin<br>(Before Store)",
                    "Fixed Night<br>Store Cost",
                    "Final Margin<br>per Order",
                ],
                y=[net_rev, -rider_c, -pack_c, 0, -store_c_ord, 0],
                text=[
                    f"+₹{net_rev:.2f}",
                    f"-₹{rider_c:.2f}",
                    f"-₹{pack_c:.2f}",
                    f"+₹{var_m:.2f}",
                    f"-₹{store_c_ord:.2f}",
                    f"₹{final_cm:.2f}",
                ],
                textposition="outside",
                increasing={"marker": {"color": t["positive"]}},
                decreasing={"marker": {"color": t["negative"]}},
                totals={"marker": {"color": t["brand_purple"]}},
            )
        )
        st.plotly_chart(style_fig(fig_wf, t, "Night Order Profit & Loss Waterfall (₹ per Order)", height=410), use_container_width=True)
    elif ue_d_ord > 0:
        net_rev = float(ue_day["net_rev"].sum()) / ue_d_ord
        rider_c = float(ue_day["rider_cost"].sum()) / ue_d_ord
        pack_c = float(ue_day["pack_cost"].sum()) / ue_d_ord
        final_cm = float(ue_day["margin_pre"].sum()) / ue_d_ord

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "total"],
                x=["Net Revenue<br>(22% GMV + Fee)", "Rider Cost<br>(Day Rate)", "Packaging", "Final Margin<br>per Order"],
                y=[net_rev, -rider_c, -pack_c, 0],
                text=[f"+₹{net_rev:.2f}", f"-₹{rider_c:.2f}", f"-₹{pack_c:.2f}", f"+₹{final_cm:.2f}"],
                textposition="outside",
                increasing={"marker": {"color": t["positive"]}},
                decreasing={"marker": {"color": t["negative"]}},
                totals={"marker": {"color": t["positive"]}},
            )
        )
        st.plotly_chart(style_fig(fig_wf, t, "Day Order Profit & Loss Waterfall (₹ per Order)", height=410), use_container_width=True)

    st.markdown("---")
    st.subheader("🎛️ Interactive Break-Even & What-If Simulator")
    st.caption("Slide order volume or store cost to see what it takes for Night Delivery to break even.")

    sim_c1, sim_c2 = st.columns([1, 1.4])
    base_var_margin = (float(ue_night["margin_pre"].sum()) / ue_n_ord) if ue_n_ord > 0 else 48.71
    actual_opsn = ue_n_ord / (ue_n_stores * ue_n_nights) if (ue_n_stores * ue_n_nights) > 0 else 32.7

    with sim_c1:
        sim_orders_sn = st.slider("Orders per Store-Night", 15.0, 80.0, float(round(actual_opsn, 1)), 0.5)
        sim_store_cost = st.slider("Night Store Cost per Night (₹)", 1000, 3500, int(STORE_COST_PER_NIGHT), 100)
        sim_be = sim_store_cost / base_var_margin
        sim_cm = base_var_margin - (sim_store_cost / sim_orders_sn)

        render_insight(
            "Simulated Result",
            f"At <strong>{sim_orders_sn:.1f} orders/store-night</strong> and <strong>₹{sim_store_cost:,}/night</strong> store cost:<br/>"
            f"• Break-even target: <strong>{sim_be:.1f} orders/store-night</strong><br/>"
            f"• Projected Night Margin: <strong style='color:{t['positive'] if sim_cm >= 0 else t['negative']};'>₹{sim_cm:,.2f} / order</strong>",
        )

    with sim_c2:
        scenarios = pd.DataFrame(
            {
                "Scenario": [
                    f"Current ({actual_opsn:.1f}/night)",
                    f"Break-Even ({STORE_COST_PER_NIGHT/base_var_margin:.1f}/night)",
                    "Top-Decile P90 (49.0/night)",
                    f"Simulation ({sim_orders_sn:.1f}/night)",
                ],
                "Night CM / Order (₹)": [
                    round(base_var_margin - (STORE_COST_PER_NIGHT / actual_opsn), 2),
                    0.0,
                    round(base_var_margin - (STORE_COST_PER_NIGHT / 49.0), 2),
                    round(sim_cm, 2),
                ],
            }
        )
        scenarios["Color"] = scenarios["Night CM / Order (₹)"].apply(lambda v: "Profit" if v >= 0 else "Loss")
        fig_sc = px.bar(
            scenarios,
            x="Scenario",
            y="Night CM / Order (₹)",
            color="Color",
            text="Night CM / Order (₹)",
            color_discrete_map={"Profit": t["positive"], "Loss": t["negative"]},
        )
        fig_sc.update_traces(texttemplate="₹%{text:.2f}", textposition="outside")
        fig_sc.add_hline(y=0, line_dash="dash", line_color=t["muted"])
        st.plotly_chart(style_fig(fig_sc, t, "Scenario Comparison: Night Contribution Margin (₹/Order)", height=340), use_container_width=True)

    if ue_n_ord > 0:
        ref_val_per_ord = -float(ue_night["refund_amt"].sum()) / ue_n_ord
        official_cm = base_var_margin - (ue_fixed_total / ue_n_ord)
        cm_rev_gm = official_cm - (GROSS_MARGIN_RATE * ref_val_per_ord)
        cm_full_ref = official_cm - ref_val_per_ord
        render_insight(
            "Refund-Adjusted Sensitivity (Separate from Official Base Formula)",
            f"Per <code>cost_sheet.json</code>, refunds are not deducted from official contribution margin (<strong>₹{official_cm:,.2f}</strong>). "
            f"Reversing the 22% gross margin on refunded value moves night CM to <strong>₹{cm_rev_gm:,.2f}/order</strong>; deducting full refunded value moves it to <strong>₹{cm_full_ref:,.2f}/order</strong>.",
        )

# ==================== TAB 3: FREE DELIVERY EXPERIMENT ====================
with tab3:
    st.subheader("A/B Test Readout: Free Night Delivery (₹0) vs. Control (₹25)")
    render_insight(
        "Plain-English Takeaway for Business Teams",
        "Waiving the ₹25 delivery fee increased night orders by <strong>+14.85%</strong> overall, <strong>but failed two critical tests</strong>: "
        "(1) It did <strong>not</strong> attract new night customers (conversion stayed flat at ~21.2% vs 21.5%), and "
        "(2) the boost was a <strong>short-lived novelty effect</strong> — starting at +36.6% in Week 1 and fading to ~0% by Week 8, while losing <strong>₹12.48 per user</strong>.",
    )

    e1, e2, e3, e4 = st.columns(4)
    render_kpi(e1, "Night Orders / User Lift", f"+{exp_data['lift_pct']:.2f}%", f"{exp_data['ord_c']:.3f} → {exp_data['ord_t']:.3f} (p < 0.0001)", accent=t["positive"])
    render_kpi(e2, "New Night Buyers (Conv.)", f"+{exp_data['conv_t'] - exp_data['conv_c']:.2f} pts", f"{exp_data['conv_c']:.2f}% vs {exp_data['conv_t']:.2f}% (p={exp_data['p_conv']:.2f})", accent=t["warning"])
    render_kpi(e3, "Margin Impact / User", f"₹{exp_data['m_diff']:,.2f}", f"₹{exp_data['m_c']:.2f} → ₹{exp_data['m_t']:.2f} (Real loss)", accent=t["negative"])
    render_kpi(e4, "Total Assigned Users", f"{exp_data['total_users']:,}", "Includes 33,032 zero-order users")

    wk_df = exp_data["wk_df"]
    ec1, ec2 = st.columns(2)
    with ec1:
        fig_nov = go.Figure()
        fig_nov.add_trace(go.Scatter(x=wk_df["Week"], y=wk_df["CI High (%)"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_nov.add_trace(
            go.Scatter(
                x=wk_df["Week"],
                y=wk_df["CI Low (%)"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(255, 107, 43, 0.20)",
                name="95% Confidence Band",
            )
        )
        fig_nov.add_trace(
            go.Scatter(
                x=wk_df["Week"],
                y=wk_df["Lift (%)"],
                mode="lines+markers+text",
                name="Weekly Lift (%)",
                line=dict(color=t["accent_orange"], width=3),
                marker=dict(size=8),
                text=[f"{v:+.1f}%" for v in wk_df["Lift (%)"]],
                textposition="top center",
            )
        )
        fig_nov.add_hline(y=0, line_dash="dash", line_color=t["muted"], annotation_text="Zero Lift")
        st.plotly_chart(style_fig(fig_nov, t, "Novelty Decay: Weekly Order Lift with 95% CI", height=380), use_container_width=True)

    with ec2:
        wk_long = wk_df.melt(id_vars=["Week"], value_vars=["Control", "Free Delivery"], var_name="Group", value_name="Orders per User")
        fig_grp = px.line(
            wk_long,
            x="Week",
            y="Orders per User",
            color="Group",
            markers=True,
            color_discrete_map={"Free Delivery": t["accent_coral"], "Control": t["brand_purple"]},
        )
        st.plotly_chart(style_fig(fig_grp, t, "Night Orders per Assigned User: Free vs. Control", height=380), use_container_width=True)

# ==================== TAB 4: CITY & STORE DRILL-DOWN ====================
with tab4:
    st.subheader("Interactive City & Store Drill-Down")
    avail_cities = sorted(f["city_clean"].unique().tolist())
    pick_city = st.selectbox("Select a City to Inspect Stores & Hourly Demand:", avail_cities)
    sub_c = f[f["city_clean"] == pick_city]

    dc1, dc2 = st.columns([1.2, 1])
    with dc1:
        st_grp = (
            sub_c.groupby("store_id")
            .agg(
                Orders=("orders", "sum"),
                GMV=("gmv", "sum"),
                MarginSum=("margin_pre", "sum"),
                OnTimeSum=("on_time_sum", "sum"),
            )
            .reset_index()
        )
        st_grp["AOV"] = st_grp["GMV"] / st_grp["Orders"]
        st_grp["Var_Margin"] = st_grp["MarginSum"] / st_grp["Orders"]
        st_grp["On_Time_Pct"] = st_grp["OnTimeSum"] / st_grp["Orders"] * 100
        store_tbl = (
            st_grp[["store_id", "Orders", "GMV", "AOV", "Var_Margin", "On_Time_Pct"]]
            .merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
            .sort_values("Orders", ascending=False)
        )
        store_tbl.columns = ["Store ID", "Orders", "Total GMV (₹)", "AOV (₹)", "Var. Margin (₹)", "On-Time %", "Night Store?"]
        st.dataframe(
            store_tbl.style.format(
                {"Orders": "{:,}", "Total GMV (₹)": "₹{:,.0f}", "AOV (₹)": "₹{:,.2f}", "Var. Margin (₹)": "₹{:,.2f}", "On-Time %": "{:.1f}%"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    with dc2:
        hr_df = sub_c.groupby(["hour", "is_night"])["orders"].sum().reset_index(name="Orders")
        hr_df["Window"] = hr_df["is_night"].map({True: "Night (12–4 AM)", False: "Day"})
        fig_hr = px.bar(
            hr_df,
            x="hour",
            y="Orders",
            color="Window",
            color_discrete_map={"Night (12–4 AM)": t["accent_orange"], "Day": t["brand_purple"]},
            labels={"hour": "Hour of Day (IST)"},
        )
        st.plotly_chart(style_fig(fig_hr, t, f"Hourly Order Profile — {pick_city}", height=360), use_container_width=True)

# ==================== TAB 5: DATA QUALITY & VALIDATION ====================
with tab5:
    st.subheader("Automated Audit & Notebook Reconciliation")
    st.caption("Live checks computed directly from the underlying files to confirm 100% alignment with the analysis report.")

    total_clean = int(agg["orders"].sum())
    n_en_stores = int(stores["night_enabled"].sum())
    recomp_night_cm = round((float(sl_night["margin_pre"].sum()) - n_en_stores * N_LAUNCH_NIGHTS * STORE_COST_PER_NIGHT) / sl_n_ord, 2)
    recomp_day_cm = round(float(sl_day["margin_pre"].sum()) / sl_d_ord, 2)

    checks = pd.DataFrame(
        [
            ("Total Clean Delivered Orders (16 Weeks)", f"{total_clean:,}", "316,981", "PASS" if total_clean == 316981 else "CHECK"),
            ("Delivered Orders Since Launch", f"{sl_ord:,}", "173,726", "PASS" if sl_ord == 173726 else "CHECK"),
            ("Night Orders Since Launch", f"{sl_n_ord:,}", "29,343", "PASS" if sl_n_ord == 29343 else "CHECK"),
            ("Night-Enabled Stores × Launch Nights", f"{n_en_stores} × {N_LAUNCH_NIGHTS} = {n_en_stores*N_LAUNCH_NIGHTS}", "16 × 56 = 896", "PASS" if (n_en_stores == 16 and N_LAUNCH_NIGHTS == 56) else "CHECK"),
            ("Overall Night Contribution Margin / Order", f"₹{recomp_night_cm:.2f}", "₹-21.52", "PASS" if abs(recomp_night_cm - (-21.52)) < 0.02 else "CHECK"),
            ("Overall Day Contribution Margin / Order", f"₹{recomp_day_cm:.2f}", "₹97.17", "PASS" if abs(recomp_day_cm - 97.17) < 0.02 else "CHECK"),
            ("Experiment Assigned Users (Zero-Order Included)", f"{exp_data['total_users']:,}", "42,000", "PASS" if exp_data["total_users"] == 42000 else "CHECK"),
        ],
        columns=["Audit Check", "Live Calculated Value", "Report Benchmark", "Status"],
    )
    st.dataframe(checks, use_container_width=True, hide_index=True)

# ==================== TAB 6: BONUS LAB ====================
with tab6:
    render_bonus_tab(agg, stores, exp_data, halo_data, t, STORE_COST_PER_NIGHT)
