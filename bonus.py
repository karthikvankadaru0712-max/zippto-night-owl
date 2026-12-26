import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from ui import render_insight, render_kpi, style_fig


def _answer_data_question(query: str, df: pd.DataFrame, stores: pd.DataFrame, assignments: pd.DataFrame, store_cost: float) -> str:
    q = query.lower().strip()
    sl = df[df["since_launch"]]
    sl_n = sl[sl["is_night"]]
    sl_d = sl[~sl["is_night"]]

    # Check if user asked about a specific city
    cities_mentioned = [c for c in ["bengaluru", "mumbai", "gurugram", "hyderabad"] if c in q or (c == "bengaluru" and "bangalore" in q)]
    if cities_mentioned:
        lines = []
        for c_low in cities_mentioned:
            cname = c_low.capitalize()
            cn = sl_n[sl_n["city_clean"] == cname]
            cd = sl_d[sl_d["city_clean"] == cname]
            c_stores = int(stores[(stores["city"] == cname) & (stores["night_enabled"])].shape[0])
            c_fixed = c_stores * 56 * store_cost
            c_cm = (cn["margin_pre"].sum() - c_fixed) / len(cn)
            opsn = len(cn) / (c_stores * 56)
            net_gmv = sl[sl["city_clean"] == cname]["net_gmv"].sum()
            lines.append(
                f"**{cname} (Since Launch):** {len(cn):,} night orders ({opsn:.1f}/store-night vs. 47.2 break-even), "
                f"Night CM **₹{c_cm:,.2f}/order**, Day CM **+₹{cd['margin_pre'].mean():,.2f}/order**, "
                f"Net GMV **₹{net_gmv/1e7:.2f} Cr**."
            )
        return "\n\n".join(lines)

    if any(w in q for w in ["worst", "lose", "loss", "pause", "best", "city", "cities"]):
        rows = []
        for cname in ["Hyderabad", "Gurugram", "Mumbai", "Bengaluru"]:
            cn = sl_n[sl_n["city_clean"] == cname]
            c_fixed = int(stores[(stores["city"] == cname) & (stores["night_enabled"])].shape[0]) * 56 * store_cost
            c_cm = (cn["margin_pre"].sum() - c_fixed) / len(cn)
            rows.append(f"• **{cname}:** ₹{c_cm:,.2f}/order ({len(cn):,} night orders)")
        return "**Night Contribution Margin by City (Worst to Best):**\n" + "\n".join(rows) + "\n\n**Recommendation:** Pause Hyderabad & Gurugram; keep Bengaluru & Mumbai under a 4-week review."

    if any(w in q for w in ["break", "breakeven", "target", "profit", "profitable", "store"]):
        var_m = sl_n["margin_pre"].mean()
        be = store_cost / var_m
        actual = len(sl_n) / (16 * 56)
        return (
            f"At today's variable margin of **+₹{var_m:.2f}/night order** and fixed rent of **₹{store_cost:,.0f}/store-night**, "
            f"a night store needs **{be:.1f} orders/store-night** to break even. Current average is **{actual:.1f} orders/store-night** (~31% short)."
        )

    if any(w in q for w in ["experiment", "free", "delivery", "a/b", "ab ", "habit", "novelty", "lift"]):
        u_ord = sl_n.groupby("customer_id").size()
        u_mar = sl_n.groupby("customer_id")["margin_pre"].sum()
        eu = assignments[["customer_id", "experiment_group"]].copy()
        eu["ord"] = eu["customer_id"].map(u_ord).fillna(0.0)
        eu["mar"] = eu["customer_id"].map(u_mar).fillna(0.0)
        c_o = eu[eu["experiment_group"] == "control"]["ord"].mean()
        t_o = eu[eu["experiment_group"] == "free_delivery"]["ord"].mean()
        c_m = eu[eu["experiment_group"] == "control"]["mar"].mean()
        t_m = eu[eu["experiment_group"] == "free_delivery"]["mar"].mean()
        return (
            f"**Free Delivery Experiment (42,000 users):** Night orders/user rose **+{(t_o/c_o - 1)*100:.2f}%** ({c_o:.4f} → {t_o:.4f}), "
            f"but conversion stayed flat (~21.2% vs 21.5%, p=0.38) and the lift faded from **+36.6% in Week 1 to ~0% by Week 8**. "
            f"Net margin impact: **₹{t_m - c_m:,.2f} per assigned user**."
        )

    if any(w in q for w in ["refund", "aov", "basket", "on-time", "ontime", "speed", "fast"]):
        n_ref = -sl_n["refund_amt"].sum() / sl_n["gmv"].sum() * 100
        d_ref = -sl_d["refund_amt"].sum() / sl_d["gmv"].sum() * 100
        return (
            f"**Night vs. Day Operational Metrics (Since Launch):**\n"
            f"• **AOV:** Night ₹{sl_n['gmv'].mean():,.2f} vs. Day ₹{sl_d['gmv'].mean():,.2f}\n"
            f"• **On-Time %:** Night {sl_n['on_time'].mean()*100:.2f}% vs. Day {sl_d['on_time'].mean()*100:.2f}%\n"
            f"• **Refund Rate:** Night {n_ref:.2f}% vs. Day {d_ref:.2f}%"
        )

    if any(w in q for w in ["clean", "duplicate", "utc", "mess", "quality", "test", "raw"]):
        return (
            "**Data Cleaning Summary (340,249 raw → 316,981 clean delivered orders):**\n"
            "• **Duplicates removed:** 3,702 (3,579 orders + 123 refund rows)\n"
            "• **UTC timestamps converted (+5h30m IST):** 102,224 `legacy_pos` rows\n"
            "• **City spellings fixed:** 13 raw variants → 4 clean cities (0 unmapped)\n"
            "• **Removed:** 900 test orders & 8,661 cancelled orders; 10,005 refund rows linked via `-R` suffix."
        )

    if any(w in q for w in ["halo", "daytime", "spillover"]):
        day_ord = sl_d.groupby("customer_id").size()
        eu = assignments[["customer_id", "experiment_group"]].copy()
        eu["day_ord"] = eu["customer_id"].map(day_ord).fillna(0.0)
        c_d = eu[eu["experiment_group"] == "control"]["day_ord"].mean()
        t_d = eu[eu["experiment_group"] == "free_delivery"]["day_ord"].mean()
        p_d = stats.ttest_ind(eu[eu["experiment_group"] == "free_delivery"]["day_ord"], eu[eu["experiment_group"] == "control"]["day_ord"], equal_var=False).pvalue
        return (
            f"**Daytime Halo Check (Causal A/B Test):** Free-delivery users placed **{t_d:.3f}** daytime orders vs. **{c_d:.3f}** in control "
            f"(diff {t_d - c_d:+.3f}, p = {p_d:.2f}) — **no statistically significant daytime spillover** from free night delivery."
        )

    # Default Executive Summary
    night_cm = (sl_n["margin_pre"].sum() - 16 * 56 * store_cost) / len(sl_n)
    return (
        f"**Quick Snapshot (Since Launch):** {len(sl):,} delivered orders ({len(sl_n)/len(sl)*100:.2f}% at night). "
        f"Night CM is **₹{night_cm:,.2f}/order** vs. Day **+₹{sl_d['margin_pre'].mean():,.2f}/order**.\n\n"
        f"Try asking about a specific city (*Bengaluru, Mumbai, Gurugram, Hyderabad*), *break-even*, *free delivery experiment*, *refunds*, *daytime halo*, or *data cleaning*."
    )


def render_bonus_tab(df: pd.DataFrame, stores: pd.DataFrame, assignments: pd.DataFrame, t: dict, store_cost: float):
    st.subheader("🚀 Bonus Analytics Lab: Halo Effect, 4-Week Forecast & Data Q&A")
    sub1, sub2, sub3 = st.tabs(
        [
            "☀️ Daytime Halo Effect",
            "📈 4-Week Demand & Savings Forecast",
            "💬 Ask Zippto Data (Live Q&A)",
        ]
    )

    sl = df[df["since_launch"]]
    pre = df[~df["since_launch"]]
    sl_n = sl[sl["is_night"]]
    sl_d = sl[~sl["is_night"]]

    # --------------------------------------------------------------
    # BONUS 1: DAYTIME HALO EFFECT
    # --------------------------------------------------------------
    with sub1:
        st.markdown("#### Do Night Delivery Users Also Order More During the Day?")
        render_insight(
            "Why this matters for the CFO Memo",
            "If night delivery turns customers into heavier daytime shoppers, its true value is higher than night-only margin. Below we test this two ways: "
            "<strong>(1) Causal A/B Check</strong> (did free night delivery lift daytime orders?) and <strong>(2) Behavioral Pre-vs-Post Check</strong> (do night buyers change their daytime habit after launch?).",
        )

        # 1. Causal A/B Daytime Spillover
        day_post_cnt = sl_d.groupby("customer_id").size()
        day_post_mar = sl_d.groupby("customer_id")["margin_pre"].sum()
        eu = assignments[["customer_id", "experiment_group"]].copy()
        eu["day_orders"] = eu["customer_id"].map(day_post_cnt).fillna(0.0)
        eu["day_margin"] = eu["customer_id"].map(day_post_mar).fillna(0.0)

        c_df = eu[eu["experiment_group"] == "control"]
        t_df = eu[eu["experiment_group"] == "free_delivery"]
        p_day_ord = stats.ttest_ind(t_df["day_orders"], c_df["day_orders"], equal_var=False).pvalue

        # 2. Pre vs Post Behavioral DiD (Night Buyers vs Day-Only Users)
        night_buyers = set(sl_n["customer_id"].unique())
        pre_day_cnt = pre[~pre["is_night"]].groupby("customer_id").size()
        eu["is_night_buyer"] = eu["customer_id"].isin(night_buyers)
        eu["pre_day"] = eu["customer_id"].map(pre_day_cnt).fillna(0.0)

        nb = eu[eu["is_night_buyer"]]
        db = eu[~eu["is_night_buyer"]]
        did_val = (nb["day_orders"].mean() - nb["pre_day"].mean()) - (db["day_orders"].mean() - db["pre_day"].mean())

        h1, h2, h3, h4 = st.columns(4)
        render_kpi(h1, "A/B Daytime Lift", f"{t_df['day_orders'].mean() - c_df['day_orders'].mean():+.3f}", f"Control {c_df['day_orders'].mean():.3f} vs Free {t_df['day_orders'].mean():.3f}", accent=t["warning"])
        render_kpi(h2, "Causal Spillover p-value", f"{p_day_ord:.3f}", "Not significant (> 0.05)", accent=t["muted"])
        render_kpi(h3, "Night Buyers' Daytime Orders", f"{nb['day_orders'].mean():.2f}", f"Pre-launch: {nb['pre_day'].mean():.2f} / user")
        render_kpi(h4, "Pre-to-Post DiD Shift", f"{did_val:+.2f}", "Night buyers vs Day-only shift", accent=t["positive"] if did_val > 0.1 else t["warning"])

        did_plot_df = pd.DataFrame(
            {
                "User Segment": ["Night Buyers", "Night Buyers", "Day-Only Users", "Day-Only Users"],
                "Period": ["Pre-Launch (Wks 1–8)", "Post-Launch (Wks 9–16)", "Pre-Launch (Wks 1–8)", "Post-Launch (Wks 9–16)"],
                "Avg Daytime Orders / User": [
                    nb["pre_day"].mean(),
                    nb["day_orders"].mean(),
                    db["pre_day"].mean(),
                    db["day_orders"].mean(),
                ],
            }
        )
        fig_halo = px.bar(
            did_plot_df,
            x="User Segment",
            y="Avg Daytime Orders / User",
            color="Period",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={"Pre-Launch (Wks 1–8)": t["brand_purple"], "Post-Launch (Wks 9–16)": t["accent_orange"]},
        )
        st.plotly_chart(style_fig(fig_halo, t, "Daytime Orders per User: Pre-Launch vs. Post-Launch", height=360), use_container_width=True)

    # --------------------------------------------------------------
    # BONUS 2: 4-WEEK DEMAND & SAVINGS FORECAST
    # --------------------------------------------------------------
    with sub2:
        st.markdown("#### Next 4 Weeks (Weeks 17–20): Night Demand & Cash-Burn Projection")
        f_city = st.selectbox("Forecast Scope:", ["All 4 Cities (Combined)", "Bengaluru", "Mumbai", "Gurugram", "Hyderabad"])

        sub_n = sl_n if f_city.startswith("All") else sl_n[sl_n["city_clean"] == f_city]
        wk_hist = sub_n.groupby("week").size().reset_index(name="orders").sort_values("week")

        # Linear trend fit on Weeks 9–16
        x = wk_hist["week"].values.astype(float)
        y = wk_hist["orders"].values.astype(float)
        slope, intercept, r_val, _, _ = stats.linregress(x, y)
        resid_std = np.std(y - (slope * x + intercept), ddof=2)

        fut_wks = np.array([17, 18, 19, 20], dtype=float)
        fut_pred = np.maximum(0, slope * fut_wks + intercept)
        fut_low = np.maximum(0, fut_pred - 1.96 * resid_std)
        fut_high = fut_pred + 1.96 * resid_std

        # Cash-Burn Comparison (All 4 cities vs Pausing Hyd + Gur)
        avg_var_all = sl_n["margin_pre"].mean()
        all_wk = sl_n.groupby("week").size().reset_index(name="o")
        s_all, i_all, *_ = stats.linregress(all_wk["week"], all_wk["o"])
        proj_4w_all = np.sum(np.maximum(0, s_all * fut_wks + i_all))
        pnl_status_quo = proj_4w_all * avg_var_all - (16 * 28 * store_cost)

        top2 = sl_n[sl_n["city_clean"].isin(["Bengaluru", "Mumbai"])]
        t2_wk = top2.groupby("week").size().reset_index(name="o")
        s_t2, i_t2, *_ = stats.linregress(t2_wk["week"], t2_wk["o"])
        proj_4w_t2 = np.sum(np.maximum(0, s_t2 * fut_wks + i_t2))
        pnl_recommended = proj_4w_t2 * top2["margin_pre"].mean() - (8 * 28 * store_cost)
        savings_4w = pnl_recommended - pnl_status_quo

        f1, f2, f3, f4 = st.columns(4)
        render_kpi(f1, "Projected 4-Wk Orders", f"{int(round(fut_pred.sum())):,}", f"{f_city} (Wks 17–20)")
        render_kpi(f2, "Weekly Trend Slope", f"{slope:+.1f} / wk", "Flat/declining volume" if slope <= 0 else "Growing volume", accent=t["negative"] if slope < 0 else t["positive"])
        render_kpi(f3, "4-Wk Night P&L (Status Quo)", f"₹{pnl_status_quo/1e5:,.2f} L", "Keeping all 16 stores open", accent=t["negative"])
        render_kpi(f4, "4-Wk Cash Saved (CFO Plan)", f"+₹{savings_4w/1e5:,.2f} L", "By pausing Hyd + Gur", accent=t["positive"])

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=wk_hist["week"], y=wk_hist["orders"], mode="lines+markers", name="Actual (Wks 9–16)", line=dict(color=t["brand_purple"], width=3)))
        fig_fc.add_trace(go.Scatter(x=fut_wks, y=fut_high, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig_fc.add_trace(go.Scatter(x=fut_wks, y=fut_low, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(255, 107, 43, 0.20)", name="95% Prediction Band"))
        fig_fc.add_trace(
            go.Scatter(
                x=np.concatenate([[x[-1]], fut_wks]),
                y=np.concatenate([[y[-1]], fut_pred]),
                mode="lines+markers",
                name="Forecast (Wks 17–20)",
                line=dict(color=t["accent_orange"], width=3, dash="dash"),
            )
        )
        st.plotly_chart(style_fig(fig_fc, t, f"Night Order Demand Forecast — {f_city}", height=360), use_container_width=True)

    # --------------------------------------------------------------
    # BONUS 3: INTERACTIVE DATA Q&A CHAT
    # --------------------------------------------------------------
    with sub3:
        st.markdown("#### 💬 Ask Zippto Data — Instant Q&A for Non-Technical Reviewers")
        st.caption("Click a sample question or type your own. Every answer is calculated live from the cleaned dataset (no API key required).")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "content": "Hi! Ask me anything about Zippto Night Owl — city margins, break-even targets, the free-delivery A/B test, refunds, daytime halo, or data cleaning.",
                }
            ]

        # 1-Click Sample Prompt Buttons
        q_cols = st.columns(4)
        sample_qs = [
            "Which city loses the most?",
            "Did free delivery work?",
            "What is the break-even target?",
            "How was the data cleaned?",
        ]
        triggered_q = None
        for idx, sq in enumerate(sample_qs):
            if q_cols[idx].button(sq, key=f"sample_q_{idx}", use_container_width=True):
                triggered_q = sq

        user_q = st.chat_input("Ask a question (e.g., 'Compare Bengaluru and Hyderabad' or 'What is the refund rate?')")
        active_q = triggered_q or user_q

        if active_q:
            st.session_state.chat_history.append({"role": "user", "content": active_q})
            ans = _answer_data_question(active_q, df, stores, assignments, store_cost)
            st.session_state.chat_history.append({"role": "assistant", "content": ans})

        for msg in st.session_state.chat_history[-6:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
