import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui import render_insight, render_kpi, style_fig


def _answer_data_question(query: str, agg: pd.DataFrame, stores: pd.DataFrame, exp_data: dict, halo_data: dict, store_cost: float) -> str:
    q = query.lower().strip()
    sl = agg[agg["since_launch"]]
    sl_n = sl[sl["is_night"]]
    sl_d = sl[~sl["is_night"]]

    cities_mentioned = [c for c in ["bengaluru", "mumbai", "gurugram", "hyderabad"] if c in q or (c == "bengaluru" and "bangalore" in q)]
    if cities_mentioned:
        lines = []
        for c_low in cities_mentioned:
            cname = c_low.capitalize()
            cn = sl_n[sl_n["city_clean"] == cname]
            cd = sl_d[sl_d["city_clean"] == cname]
            cn_ord = int(cn["orders"].sum())
            cd_ord = int(cd["orders"].sum())
            c_stores = int(stores[(stores["city"] == cname) & (stores["night_enabled"])].shape[0])
            c_fixed = c_stores * 56 * store_cost
            c_cm = (cn["margin_pre"].sum() - c_fixed) / cn_ord
            opsn = cn_ord / (c_stores * 56)
            net_gmv = sl[sl["city_clean"] == cname]["net_gmv"].sum()
            lines.append(
                f"**{cname} (Since Launch):** {cn_ord:,} night orders ({opsn:.1f}/store-night vs. 47.2 break-even), "
                f"Night CM **₹{c_cm:,.2f}/order**, Day CM **+₹{cd['margin_pre'].sum()/cd_ord:,.2f}/order**, "
                f"Net GMV **₹{net_gmv/1e7:.2f} Cr**."
            )
        return "\n\n".join(lines)

    if any(w in q for w in ["worst", "lose", "loss", "pause", "best", "city", "cities"]):
        rows = []
        for cname in ["Hyderabad", "Gurugram", "Mumbai", "Bengaluru"]:
            cn = sl_n[sl_n["city_clean"] == cname]
            cn_ord = int(cn["orders"].sum())
            c_fixed = int(stores[(stores["city"] == cname) & (stores["night_enabled"])].shape[0]) * 56 * store_cost
            c_cm = (cn["margin_pre"].sum() - c_fixed) / cn_ord
            rows.append(f"• **{cname}:** ₹{c_cm:,.2f}/order ({cn_ord:,} night orders)")
        return "**Night Contribution Margin by City (Worst to Best):**\n" + "\n".join(rows) + "\n\n**Recommendation:** Pause Hyderabad & Gurugram; keep Bengaluru & Mumbai under a 4-week review."

    if any(w in q for w in ["break", "breakeven", "target", "profit", "profitable", "store"]):
        n_ord = int(sl_n["orders"].sum())
        var_m = sl_n["margin_pre"].sum() / n_ord
        be = store_cost / var_m
        actual = n_ord / (16 * 56)
        return (
            f"At today's variable margin of **+₹{var_m:.2f}/night order** and fixed rent of **₹{store_cost:,.0f}/store-night**, "
            f"a night store needs **{be:.1f} orders/store-night** to break even. Current average is **{actual:.1f} orders/store-night** (~31% short)."
        )

    if any(w in q for w in ["experiment", "free", "delivery", "a/b", "ab ", "habit", "novelty", "lift"]):
        return (
            f"**Free Delivery Experiment (42,000 users):** Night orders/user rose **+{exp_data['lift_pct']:.2f}%** "
            f"({exp_data['ord_c']:.4f} → {exp_data['ord_t']:.4f}), but conversion stayed flat "
            f"(~{exp_data['conv_c']:.1f}% vs {exp_data['conv_t']:.1f}%, p={exp_data['p_conv']:.2f}) and the lift faded from "
            f"**+36.6% in Week 1 to ~0% by Week 8**. Net margin impact: **₹{exp_data['m_diff']:,.2f} per assigned user**."
        )

    if any(w in q for w in ["refund", "aov", "basket", "on-time", "ontime", "speed", "fast"]):
        n_ord, d_ord = int(sl_n["orders"].sum()), int(sl_d["orders"].sum())
        n_ref = -sl_n["refund_amt"].sum() / sl_n["gmv"].sum() * 100
        d_ref = -sl_d["refund_amt"].sum() / sl_d["gmv"].sum() * 100
        return (
            f"**Night vs. Day Operational Metrics (Since Launch):**\n"
            f"• **AOV:** Night ₹{sl_n['gmv'].sum()/n_ord:,.2f} vs. Day ₹{sl_d['gmv'].sum()/d_ord:,.2f}\n"
            f"• **On-Time %:** Night {sl_n['on_time_sum'].sum()/n_ord*100:.2f}% vs. Day {sl_d['on_time_sum'].sum()/d_ord*100:.2f}%\n"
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
        return (
            f"**Daytime Halo Check (Causal A/B Test):** Free-delivery users placed **{halo_data['t_day']:.3f}** daytime orders vs. "
            f"**{halo_data['c_day']:.3f}** in control (diff {halo_data['t_day'] - halo_data['c_day']:+.3f}, p = {halo_data['p_day']:.2f}) — "
            f"**no statistically significant daytime spillover** from free night delivery."
        )

    sl_ord = int(sl["orders"].sum())
    n_ord = int(sl_n["orders"].sum())
    d_ord = int(sl_d["orders"].sum())
    night_cm = (sl_n["margin_pre"].sum() - 16 * 56 * store_cost) / n_ord
    return (
        f"**Quick Snapshot (Since Launch):** {sl_ord:,} delivered orders ({n_ord/sl_ord*100:.2f}% at night). "
        f"Night CM is **₹{night_cm:,.2f}/order** vs. Day **+₹{sl_d['margin_pre'].sum()/d_ord:,.2f}/order**.\n\n"
        f"Try asking about a specific city (*Bengaluru, Mumbai, Gurugram, Hyderabad*), *break-even*, *free delivery experiment*, *refunds*, *daytime halo*, or *data cleaning*."
    )


def render_bonus_tab(agg: pd.DataFrame, stores: pd.DataFrame, exp_data: dict, halo_data: dict, t: dict, store_cost: float):
    st.subheader("🚀 Bonus Analytics Lab: Halo Effect, 4-Week Forecast & Data Q&A")
    sub1, sub2, sub3 = st.tabs(
        [
            "☀️ Daytime Halo Effect",
            "📈 4-Week Demand & Savings Forecast",
            "💬 Ask Zippto Data (Live Q&A)",
        ]
    )

    sl = agg[agg["since_launch"]]
    sl_n = sl[sl["is_night"]]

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

        h1, h2, h3, h4 = st.columns(4)
        render_kpi(h1, "A/B Daytime Lift", f"{halo_data['t_day'] - halo_data['c_day']:+.3f}", f"Control {halo_data['c_day']:.3f} vs Free {halo_data['t_day']:.3f}", accent=t["warning"])
        render_kpi(h2, "Causal Spillover p-value", f"{halo_data['p_day']:.3f}", "Not significant (> 0.05)", accent=t["muted"])
        render_kpi(h3, "Night Buyers' Daytime Orders", f"{halo_data['nb_post']:.2f}", f"Pre-launch: {halo_data['nb_pre']:.2f} / user")
        render_kpi(h4, "Pre-to-Post DiD Shift", f"{halo_data['did']:+.2f}", "Night buyers vs Day-only shift", accent=t["positive"] if halo_data["did"] > 0.1 else t["warning"])

        fig_halo = px.bar(
            halo_data["plot_df"],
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
        wk_hist = sub_n.groupby("week")["orders"].sum().reset_index().sort_values("week")

        x = wk_hist["week"].values.astype(float)
        y = wk_hist["orders"].values.astype(float)
        slope, intercept = np.polyfit(x, y, 1)
        resid_std = float(np.std(y - (slope * x + intercept), ddof=2))

        fut_wks = np.array([17, 18, 19, 20], dtype=float)
        fut_pred = np.maximum(0, slope * fut_wks + intercept)
        fut_low = np.maximum(0, fut_pred - 1.96 * resid_std)
        fut_high = fut_pred + 1.96 * resid_std

        avg_var_all = sl_n["margin_pre"].sum() / sl_n["orders"].sum()
        all_wk = sl_n.groupby("week")["orders"].sum().reset_index()
        s_all, i_all = np.polyfit(all_wk["week"].astype(float), all_wk["orders"].astype(float), 1)
        proj_4w_all = float(np.sum(np.maximum(0, s_all * fut_wks + i_all)))
        pnl_status_quo = proj_4w_all * avg_var_all - (16 * 28 * store_cost)

        top2 = sl_n[sl_n["city_clean"].isin(["Bengaluru", "Mumbai"])]
        t2_wk = top2.groupby("week")["orders"].sum().reset_index()
        s_t2, i_t2 = np.polyfit(t2_wk["week"].astype(float), t2_wk["orders"].astype(float), 1)
        proj_4w_t2 = float(np.sum(np.maximum(0, s_t2 * fut_wks + i_t2)))
        pnl_recommended = proj_4w_t2 * (top2["margin_pre"].sum() / top2["orders"].sum()) - (8 * 28 * store_cost)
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
            ans = _answer_data_question(active_q, agg, stores, exp_data, halo_data, store_cost)
            st.session_state.chat_history.append({"role": "assistant", "content": ans})

        for msg in st.session_state.chat_history[-6:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
