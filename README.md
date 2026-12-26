# zippto-night-owl
# 🦉 Zippto Night Owl — Midnight Delivery Analysis & Decision Dashboard

**Live Interactive Dashboard:** https://zippto-night-owl-kvz6eqnjjtwqbsgfqdxu53.streamlit.app/

## Executive Summary
Zippto launched midnight-to-4 AM grocery delivery across 4 cities (Bengaluru, Mumbai, Gurugram, Hyderabad) and ran an 8-week A/B test waiving the ₹25 delivery fee for half of 42,000 users.

* **Verdict:** Do **not** scale night delivery as-is. **Pause** night operations in **Hyderabad (-₹52.14/order)** and **Gurugram (-₹50.65/order)**, **end the free-delivery waiver**, and keep **Bengaluru (-₹1.77)** and **Mumbai (-₹9.41)** on a 4-week review toward the **47.2 orders/store-night** break-even target.
* **Unit Economics:** Night orders earn **+₹48.71** variable margin before fixed store rent, but ₹20.61L in fixed night store costs (16 stores × 56 nights × ₹2,300) pulls final contribution margin to **-₹21.52/order** vs. **+₹97.17/order** during the day.
* **A/B Experiment (42,000 users):** Free delivery lifted night orders/user by **+14.85%** (0.6501 → 0.7467, p < 0.0001), but did **not** lift conversion (21.18% vs. 21.53%, p = 0.38), faded from **+36.6% (Week 1)** to **~0% (Week 8)**, and reduced margin by **-₹12.48/user**.

## Dashboard Features
* **Dark & Light Theme Toggle (`🌙` / `☀️`)** with 1-click executive presets and collapsible filters.
* **Prorated Fixed Cost Engine:** Dynamically allocates night store costs across city, week, and experiment-group filters.
* **6 Interactive Tabs:** Executive Overview, Unit Economics Waterfall & Break-Even Simulator, Free Delivery Experiment (with 95% CI novelty decay), City & Store Drill-Down, Automated Data Validation, and **Bonus Lab** (Daytime Halo Effect, 4-Week Demand/Savings Forecast, and live Data Q&A Chat).

## Repository Structure
* `app.py`, `ui.py`, `bonus.py`, `.streamlit/config.toml` — Interactive Streamlit dashboard
* `clean_data.py`, `margin_logic.py`, `experiment_analysis.py` — Reproducible data cleaning, unit economics, and A/B test pipelines
* `orders_clean.parquet`, `stores.csv`, `cost_sheet.json`, `cost_rider_by_hour.csv`, `assignments.csv` — Cleaned dataset & cost inputs
* `experiment/` — Experiment summary CSVs, statistical test outputs, and change log

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
