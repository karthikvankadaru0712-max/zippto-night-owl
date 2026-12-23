import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Zippto Night Owl", layout="wide")

@st.cache_data
def load():
    df = pd.read_parquet("orders_clean.parquet")
    df["created_ist"] = pd.to_datetime(df["created_ist"])
    return df

df = load()
STORE_COST_PER_NIGHT = 2300
N_NIGHTS = 56
LAUNCH = pd.Timestamp("2026-09-28")

st.title("Zippto Night Owl: Night vs Day Delivery")

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
period = st.sidebar.radio("Period", ["Since launch", "All 16 weeks"])
cities = st.sidebar.multiselect("City", sorted(df.city_clean.unique()), default=sorted(df.city_clean.unique()))
bands = st.sidebar.multiselect("Hour band", sorted(df.band.unique()), default=sorted(df.band.unique()))
weeks = st.sidebar.slider("Week", int(df.week.min()), int(df.week.max()),
                          (int(df.week.min()), int(df.week.max())))
groups = st.sidebar.multiselect("Experiment group", ["free_delivery", "control"],
                                default=["free_delivery", "control"])

f = df[df.city_clean.isin(cities) & df.band.isin(bands)
       & df.week.between(*weeks) & df.experiment_group.isin(groups)]
if period == "Since launch":
    f = f[f.since_launch]

if f.empty:
    st.warning("No data for these filters.")
    st.stop()

# ---------- Margin incl. store cost ----------
# Store cost applies only to night orders, for all store-nights in the selected cities.
def store_cost_for(sub_cities):
    return 4 * len(sub_cities) * N_NIGHTS * STORE_COST_PER_NIGHT

night_f = f[f.is_night & f.since_launch]
store_cost = store_cost_for(cities) if (period == "Since launch" and len(night_f) > 0) else 0
total_margin = f.margin_pre.sum() - store_cost
cm_per_order = total_margin / len(f)

# ---------- KPIs ----------
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Orders", f"{len(f):,}")
c2.metric("GMV (₹)", f"{f.gmv.sum():,.0f}")
c3.metric("AOV (₹)", f"{f.gmv.mean():,.2f}")
c4.metric("Margin / order (₹)", f"{cm_per_order:,.2f}")
c5.metric("On-time %", f"{f.on_time.mean()*100:.1f}")
cust = f.groupby("customer_id").size()
c6.metric("Repeat rate %", f"{(cust >= 2).mean()*100:.1f}")

st.caption("Margin/order includes night store cost (Rs 2,300 per night-enabled store per night, 4 stores per city) "
           "when period = Since launch and night orders are in the filter. Note: if you filter by week or group, "
           "store cost is not pro-rated, so use it mainly with all weeks and both groups.")

# ---------- Charts ----------
tab1, tab2, tab3 = st.tabs(["Trends", "City & Hour band", "Drill-down"])

with tab1:
    w = f.groupby(["week", "is_night"]).agg(orders=("order_id", "size"),
                                            margin=("margin_pre", "mean")).reset_index()
    w["type"] = w.is_night.map({True: "Night", False: "Day"})
    st.plotly_chart(px.line(w, x="week", y="orders", color="type", markers=True,
                            title="Orders per week"), use_container_width=True)
    st.plotly_chart(px.line(w, x="week", y="margin", color="type", markers=True,
                            title="Margin per order before store cost (Rs)"), use_container_width=True)

with tab2:
    a, b = st.columns(2)
    city = f.groupby("city_clean").agg(orders=("order_id", "size"), gmv=("gmv", "sum"),
                                       margin_pre=("margin_pre", "mean")).reset_index()
    a.plotly_chart(px.bar(city, x="city_clean", y="gmv", title="GMV by city"), use_container_width=True)
    band = f.groupby("band").agg(orders=("order_id", "size"),
                                 margin_pre=("margin_pre", "mean")).reset_index()
    b.plotly_chart(px.bar(band, x="band", y="margin_pre",
                          title="Margin per order before store cost by hour band"), use_container_width=True)

with tab3:
    st.write("Pick a city to drill into its stores and hours.")
    pick = st.selectbox("City", sorted(f.city_clean.unique()))
    sub = f[f.city_clean == pick]
    s = sub.groupby("store_id").agg(orders=("order_id", "size"), gmv=("gmv", "sum"),
                                    aov=("gmv", "mean"), margin_pre=("margin_pre", "mean"),
                                    on_time=("on_time", "mean")).reset_index()
    st.dataframe(s.round(2), use_container_width=True)
    h = sub.groupby("hour").size().reset_index(name="orders")
    st.plotly_chart(px.bar(h, x="hour", y="orders", title=f"Orders by hour: {pick}"),
                    use_container_width=True)
