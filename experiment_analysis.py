"""Zippto Night Owl: free-delivery vs control experiment analysis (reproducible).

Run:  python experiment_analysis.py --orders orders_clean.parquet --customers data/customers.csv \
                                    --assignment data/experiment_assignment.csv --out experiment

Unit of randomisation and analysis = the assigned user (all 42,000, including users with zero orders).
Outcome window = since launch (28 Sep 2026 00:00 IST), i.e. 8 weeks. Night = order hour 0 to 3 IST.
Margin = variable margin before the fixed night store cost (the store cost is shared and does not differ by group).
Every table is written as a CSV in --out; the dashboard only displays these files.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

LAUNCH = pd.Timestamp("2026-09-28")
CITY_MAP = {"bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru", "mumbai": "Mumbai",
            "bombay": "Mumbai", "gurugram": "Gurugram", "gurgaon": "Gurugram", "hyderabad": "Hyderabad",
            "hyd": "Hyderabad"}
B = 2000          # bootstrap replications
ALPHA = 0.05


# ------------------------------------------------------------------ data
def build_user_table(orders_path, customers_path, assignment_path):
    o = pd.read_parquet(orders_path)
    o["created_ist"] = pd.to_datetime(o["created_ist"])
    cust = pd.read_csv(customers_path)
    exp = pd.read_csv(assignment_path)
    u = exp.merge(cust, on="customer_id", how="left")
    u["city_clean"] = u["city"].str.strip().str.lower().map(CITY_MAP)
    u["treat"] = (u["experiment_group"] == "free_delivery").astype(int)
    u["signup_days"] = (LAUNCH - pd.to_datetime(u["signup_date"])).dt.days

    pre = o[~o["since_launch"]].groupby("customer_id").size()
    u["pre_orders"] = u["customer_id"].map(pre).fillna(0)

    post = o[o["since_launch"]].copy()
    post["wk"] = ((post["created_ist"] - LAUNCH).dt.days // 7) + 1
    night, day = post[post["is_night"]], post[~post["is_night"]]
    g = night.groupby("customer_id")
    u["night_orders"] = u["customer_id"].map(g.size()).fillna(0)
    u["night_gmv"] = u["customer_id"].map(g["gmv"].sum()).fillna(0.0)
    u["night_fee"] = u["customer_id"].map(g["delivery_fee"].sum()).fillna(0.0)
    u["night_margin"] = u["customer_id"].map(g["margin_pre"].sum()).fillna(0.0)
    gd = day.groupby("customer_id")
    u["day_orders"] = u["customer_id"].map(gd.size()).fillna(0)
    u["day_margin"] = u["customer_id"].map(gd["margin_pre"].sum()).fillna(0.0)
    u["converted"] = (u["night_orders"] > 0).astype(int)
    u["total_margin"] = u["night_margin"] + u["day_margin"]
    for w in range(1, 9):
        nw = night[night["wk"] == w].groupby("customer_id")
        u[f"n_w{w}"] = u["customer_id"].map(nw.size()).fillna(0)
        u[f"m_w{w}"] = u["customer_id"].map(nw["margin_pre"].sum()).fillna(0.0)
        u[f"a_w{w}"] = (u[f"n_w{w}"] > 0).astype(int)
    return o, u


# ------------------------------------------------------------------ statistics helpers
def smd(t, c):
    sp = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2)
    return (t.mean() - c.mean()) / sp if sp > 0 else np.nan


def boot_means(X_t, X_c, rng, reps=B):
    """User-level bootstrap. X_* are (n_users x k) arrays; returns reps x k arrays of group means."""
    nt, nc = len(X_t), len(X_c)
    mt = np.empty((reps, X_t.shape[1]))
    mc = np.empty((reps, X_c.shape[1]))
    for r in range(reps):
        mt[r] = X_t[rng.integers(0, nt, nt)].mean(0)
        mc[r] = X_c[rng.integers(0, nc, nc)].mean(0)
    return mt, mc


def pct(a, lo=2.5, hi=97.5):
    return np.percentile(a, [lo, hi])


def boot_pvalue(d):
    """Two-sided percentile-bootstrap p-value for 'difference = 0'."""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def welch_row(name, scope, t, c, rng, note="", is_prop=False):
    mt, mc = t.mean(), c.mean()
    diff = mt - mc
    if is_prop:
        z, p = proportions_ztest([t.sum(), c.sum()], [len(t), len(c)])
        lo, hi = confint_proportions_2indep(t.sum(), len(t), c.sum(), len(c), method="newcomb")
        test, ci_method = "two-proportion z-test (pooled)", "Newcombe"
    else:
        res = stats.ttest_ind(t, c, equal_var=False)
        p = res.pvalue
        se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
        lo, hi = diff - 1.96 * se, diff + 1.96 * se
        test, ci_method = "Welch t-test", "Welch (normal)"
    bt, bc = boot_means(t.reshape(-1, 1), c.reshape(-1, 1), rng)
    lift = bt[:, 0] / bc[:, 0] - 1
    llo, lhi = pct(lift)
    return dict(metric=name, scope=scope, n_control=len(c), n_treatment=len(t), control_mean=mc, treatment_mean=mt,
                abs_diff=diff, diff_ci_low=lo, diff_ci_high=hi, rel_lift_pct=(mt / mc - 1) * 100,
                lift_ci_low_pct=llo * 100, lift_ci_high_pct=lhi * 100, test=test, diff_ci_method=ci_method,
                p_value=p, note=note)


def ratio_row(name, scope, num_t, den_t, num_c, den_c, rng, note=""):
    """Ratio-of-sums metric (e.g. AOV = sum GMV / sum orders) with a user-clustered bootstrap."""
    rt, rc = num_t.sum() / den_t.sum(), num_c.sum() / den_c.sum()
    Xt, Xc = np.column_stack([num_t, den_t]), np.column_stack([num_c, den_c])
    nt, nc = len(Xt), len(Xc)
    diffs, lifts = np.empty(B), np.empty(B)
    for r in range(B):
        a, b = Xt[rng.integers(0, nt, nt)].sum(0), Xc[rng.integers(0, nc, nc)].sum(0)
        diffs[r], lifts[r] = a[0] / a[1] - b[0] / b[1], (a[0] / a[1]) / (b[0] / b[1]) - 1
    lo, hi = pct(diffs)
    llo, lhi = pct(lifts)
    return dict(metric=name, scope=scope, n_control=int((den_c > 0).sum()), n_treatment=int((den_t > 0).sum()),
                control_mean=rc, treatment_mean=rt, abs_diff=rt - rc, diff_ci_low=lo, diff_ci_high=hi,
                rel_lift_pct=(rt / rc - 1) * 100, lift_ci_low_pct=llo * 100, lift_ci_high_pct=lhi * 100,
                test="User-clustered bootstrap (ratio of sums)", diff_ci_method="Bootstrap percentile",
                p_value=boot_pvalue(diffs), note=note)


# ------------------------------------------------------------------ analysis blocks
def randomisation_checks(u, rng):
    Tr, Co = u[u.treat == 1], u[u.treat == 0]
    rows = []
    p_srm = stats.binomtest(int(len(Tr)), len(u), 0.5).pvalue
    rows.append(dict(check="Group split (sample-ratio check vs 50/50)", control=len(Co), treatment=len(Tr),
                     statistic="binomial test", p_value=p_srm, smd=np.nan,
                     verdict="Balanced" if p_srm > ALPHA else "Imbalanced",
                     note="Planned split is a random half; observed share of treatment = %.2f%%" % (len(Tr) / len(u) * 100)))
    ct = pd.crosstab(u["city_clean"], u["experiment_group"])
    chi2, p_city, dof, _ = stats.chi2_contingency(ct)
    cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append(dict(check="City mix", control="", treatment="", statistic=f"chi-square (df={dof}); Cramér's V={cramers_v:.4f}",
                     p_value=p_city, smd=np.nan, verdict="Balanced" if p_city > ALPHA else "Imbalanced",
                     note="; ".join(f"{c}: {ct.loc[c,'control']}/{ct.loc[c,'free_delivery']}" for c in ct.index) + " (control/free)"))
    for col, label in (("signup_days", "Signup tenure (days before launch)"), ("pre_orders", "Pre-launch delivered orders per user")):
        t, c = Tr[col].values, Co[col].values
        p = stats.ttest_ind(t, c, equal_var=False).pvalue
        ks = stats.ks_2samp(t, c).pvalue
        s = smd(t, c)
        verdict = ("Balanced" if p > ALPHA else "Statistically different, negligible size" if abs(s) < 0.1 else "Imbalanced")
        rows.append(dict(check=label, control=round(c.mean(), 3), treatment=round(t.mean(), 3),
                         statistic=f"Welch t-test; KS p={ks:.3f}", p_value=p, smd=s, verdict=verdict,
                         note="SMD below 0.1 is conventionally negligible"))
    lg = smf.logit("treat ~ signup_days + pre_orders + C(city_clean)", data=u).fit(disp=0)
    rows.append(dict(check="Omnibus: do covariates jointly predict assignment?", control="", treatment="",
                     statistic="likelihood-ratio test of logit(treat ~ covariates)", p_value=lg.llr_pvalue, smd=np.nan,
                     verdict="Balanced" if lg.llr_pvalue > ALPHA else "Imbalanced", note="Joint test across all covariates"))
    cov_p = [r["p_value"] for r in rows[1:4]]
    adj = multipletests(cov_p, method="holm")[1]
    for r, a in zip(rows[1:4], adj):
        r["p_holm_covariates"] = a
    return pd.DataFrame(rows)


def inclusion_checks(o, u, exp_n, cust_n):
    n = len(u)
    night_buyers = int((u["night_orders"] > 0).sum())
    rows = [
        ("Users in assignment file", exp_n, True),
        ("Users in customers file", cust_n, True),
        ("Users in analysis table (denominator for every per-user metric)", n, n == exp_n == 42000),
        ("Duplicate customer_id in analysis table", int(u["customer_id"].duplicated().sum()), u["customer_id"].duplicated().sum() == 0),
        ("Users with a missing group", int(u["experiment_group"].isna().sum()), u["experiment_group"].isna().sum() == 0),
        ("Users with unmapped city", int(u["city_clean"].isna().sum()), u["city_clean"].isna().sum() == 0),
        ("Order rows whose customer is not in the assignment file", int((~o["customer_id"].isin(u["customer_id"])).sum()),
         (~o["customer_id"].isin(u["customer_id"])).sum() == 0),
        ("Control users / free-delivery users", f"{int((u.treat==0).sum()):,} / {int((u.treat==1).sum()):,}", True),
        ("Users with at least one night order (buyers)", night_buyers, True),
        ("Users with zero night orders (kept in the denominator)", n - night_buyers, n - night_buyers > 0),
        ("Night orders since launch: sum over users = sum over orders", f"{int(u.night_orders.sum()):,}",
         int(u.night_orders.sum()) == int(o[o.since_launch & o.is_night].shape[0])),
    ]
    out = pd.DataFrame(rows, columns=["check", "value", "pass"])
    out["pass"] = out["pass"].map({True: "PASS", False: "FAIL"})
    # size of the 'buyers only' mistake
    bt = u[(u.night_orders > 0)]
    buyers_only = bt.groupby("experiment_group")["night_orders"].mean()
    return out, buyers_only


def main_results(u, rng):
    T, C = u[u.treat == 1], u[u.treat == 0]
    rows = []
    rows.append(welch_row("Night orders per assigned user [primary]", "all assigned users", T.night_orders.values, C.night_orders.values, rng))
    rows.append(welch_row("Night conversion (share with 1+ night order)", "all assigned users", T.converted.values.astype(float), C.converted.values.astype(float), rng, is_prop=True))
    Tb, Cb = T[T.converted == 1], C[C.converted == 1]
    rows.append(welch_row("Night orders per night buyer", "buyers only (conditioned on an outcome: descriptive)", Tb.night_orders.values, Cb.night_orders.values, rng,
                          note="Conditioning on buying is post-randomisation; compare with care."))
    rows.append(ratio_row("Night AOV (GMV per night order, ₹)", "night orders", T.night_gmv.values, T.night_orders.values, C.night_gmv.values, C.night_orders.values, rng))
    rows.append(welch_row("Night variable margin per assigned user (₹)", "all assigned users", T.night_margin.values, C.night_margin.values, rng,
                          note="Before fixed store cost; the store cost is shared and identical across groups."))
    rows.append(ratio_row("Night variable margin per night order (₹)", "night orders", T.night_margin.values, T.night_orders.values, C.night_margin.values, C.night_orders.values, rng,
                          note="Includes the ₹25 delivery fee that the control group pays."))
    rows.append(welch_row("Guardrail: day orders per assigned user", "all assigned users", T.day_orders.values, C.day_orders.values, rng,
                          note="Checks that night orders are not just moved from the day."))
    rows.append(welch_row("Guardrail: total variable margin per assigned user, day + night (₹)", "all assigned users", T.total_margin.values, C.total_margin.values, rng))
    res = pd.DataFrame(rows)
    # primary metric: exact randomisation (permutation) test
    y, tr = u["night_orders"].values, u["treat"].values
    obs = y[tr == 1].mean() - y[tr == 0].mean()
    perm = np.empty(5000)
    for r in range(5000):
        pr = rng.permutation(tr)
        perm[r] = y[pr == 1].mean() - y[pr == 0].mean()
    p_perm = float((np.abs(perm) >= abs(obs)).mean())
    res.loc[0, "note"] = f"Permutation (randomisation) test, 5,000 shuffles: p < {max(1/5000, p_perm):.4f}" if p_perm == 0 else f"Permutation test p = {p_perm:.4f}"
    res["p_holm"] = multipletests(res["p_value"], method="holm")[1]
    res["significant_raw"] = np.where(res["p_value"] < ALPHA, "Yes", "No")
    res["significant_holm"] = np.where(res["p_holm"] < ALPHA, "Yes", "No")
    return res, p_perm


def weekly_effects(u, rng):
    T, C = u[u.treat == 1], u[u.treat == 0]
    cols = [f"n_w{w}" for w in range(1, 9)] + [f"m_w{w}" for w in range(1, 9)] + [f"a_w{w}" for w in range(1, 9)]
    mt, mc = boot_means(T[cols].values, C[cols].values, rng)
    rows = []
    for w in range(1, 9):
        i, j, k = w - 1, 8 + w - 1, 16 + w - 1
        d, l = mt[:, i] - mc[:, i], mt[:, i] / mc[:, i] - 1
        md = mt[:, j] - mc[:, j]
        ad = mt[:, k] - mc[:, k]
        rows.append(dict(week=w, control_orders_per_user=C[cols[i]].mean(), treatment_orders_per_user=T[cols[i]].mean(),
                         diff=T[cols[i]].mean() - C[cols[i]].mean(), diff_ci_low=pct(d)[0], diff_ci_high=pct(d)[1],
                         lift_pct=(T[cols[i]].mean() / C[cols[i]].mean() - 1) * 100,
                         lift_ci_low_pct=pct(l)[0] * 100, lift_ci_high_pct=pct(l)[1] * 100,
                         p_value=boot_pvalue(d),
                         control_margin_per_user=C[cols[j]].mean(), treatment_margin_per_user=T[cols[j]].mean(),
                         margin_diff=T[cols[j]].mean() - C[cols[j]].mean(), margin_diff_ci_low=pct(md)[0], margin_diff_ci_high=pct(md)[1],
                         control_active_rate=C[cols[k]].mean(), treatment_active_rate=T[cols[k]].mean(),
                         active_diff=T[cols[k]].mean() - C[cols[k]].mean(), active_diff_ci_low=pct(ad)[0], active_diff_ci_high=pct(ad)[1]))
    wk = pd.DataFrame(rows)

    # pooled periods
    periods = {"Weeks 1-2": [1, 2], "Weeks 1-4": [1, 2, 3, 4], "Weeks 5-8": [5, 6, 7, 8], "Weeks 7-8": [7, 8]}
    prow = []
    for name, ws in periods.items():
        yt = T[[f"n_w{w}" for w in ws]].sum(axis=1).values / len(ws)
        yc = C[[f"n_w{w}" for w in ws]].sum(axis=1).values / len(ws)
        bt, bc = boot_means(yt.reshape(-1, 1), yc.reshape(-1, 1), rng)
        d, l = bt[:, 0] - bc[:, 0], bt[:, 0] / bc[:, 0] - 1
        prow.append(dict(period=name, control=yc.mean(), treatment=yt.mean(), diff=yt.mean() - yc.mean(),
                         diff_ci_low=pct(d)[0], diff_ci_high=pct(d)[1], lift_pct=(yt.mean() / yc.mean() - 1) * 100,
                         lift_ci_low_pct=pct(l)[0] * 100, lift_ci_high_pct=pct(l)[1] * 100, p_value=boot_pvalue(d)))
    per = pd.DataFrame(prow)

    # does the treatment effect trend over time? user-week panel, cluster-robust by user
    long = u.melt(id_vars=["customer_id", "treat"], value_vars=[f"n_w{w}" for w in range(1, 9)], var_name="wk", value_name="orders")
    long["week"] = long["wk"].str.extract(r"(\d+)").astype(int)
    long["week_c"] = long["week"] - 4.5
    m = smf.ols("orders ~ treat * week_c", data=long).fit(cov_type="cluster", cov_kwds={"groups": long["customer_id"]})
    ci = m.conf_int().loc["treat:week_c"]
    trend = dict(slope_per_week=m.params["treat:week_c"], ci_low=ci[0], ci_high=ci[1], p_value=m.pvalues["treat:week_c"],
                 effect_at_mid=m.params["treat"], control_trend_per_week=m.params["week_c"], control_trend_p=m.pvalues["week_c"])
    return wk, per, trend


def regression_adjustment(u):
    u = u.copy()
    u["signup_c"] = u["signup_days"] - u["signup_days"].mean()
    u["pre_c"] = u["pre_orders"] - u["pre_orders"].mean()
    f = "treat + signup_c + pre_c + C(city_clean)"
    rows = []
    cm = {"night": u.loc[u.treat == 0, "night_orders"].mean(), "conv": u.loc[u.treat == 0, "converted"].mean(),
          "margin": u.loc[u.treat == 0, "night_margin"].mean()}

    def add(name, model_type, fit, term="treat", base=None, scale="difference"):
        ci = fit.conf_int().loc[term]
        r = dict(outcome=name, model=model_type, estimate=fit.params[term], ci_low=ci[0], ci_high=ci[1],
                 p_value=fit.pvalues[term], scale=scale)
        if base is not None:
            r.update(rel_lift_pct=fit.params[term] / base * 100, lift_ci_low_pct=ci[0] / base * 100, lift_ci_high_pct=ci[1] / base * 100)
        rows.append(r)

    un = smf.ols("night_orders ~ treat", data=u).fit(cov_type="HC3")
    ad = smf.ols(f"night_orders ~ {f}", data=u).fit(cov_type="HC3")
    add("Night orders per user", "OLS, unadjusted (HC3)", un, base=cm["night"])
    add("Night orders per user", "OLS, adjusted for signup tenure, pre-launch orders, city (HC3)", ad, base=cm["night"])
    po = smf.glm(f"night_orders ~ {f}", data=u, family=sm.families.Poisson()).fit(cov_type="HC0")
    ci = po.conf_int().loc["treat"]
    rows.append(dict(outcome="Night orders per user", model="Poisson, adjusted (robust SE): rate ratio", estimate=np.exp(po.params["treat"]),
                     ci_low=np.exp(ci[0]), ci_high=np.exp(ci[1]), p_value=po.pvalues["treat"], scale="rate ratio",
                     rel_lift_pct=(np.exp(po.params["treat"]) - 1) * 100, lift_ci_low_pct=(np.exp(ci[0]) - 1) * 100, lift_ci_high_pct=(np.exp(ci[1]) - 1) * 100))
    un = smf.ols("converted ~ treat", data=u).fit(cov_type="HC3")
    ad = smf.ols(f"converted ~ {f}", data=u).fit(cov_type="HC3")
    add("Night conversion", "Linear probability, unadjusted (HC3)", un, base=cm["conv"])
    add("Night conversion", "Linear probability, adjusted (HC3)", ad, base=cm["conv"])
    lo = smf.logit(f"converted ~ {f}", data=u).fit(disp=0, cov_type="HC0")
    ci = lo.conf_int().loc["treat"]
    rows.append(dict(outcome="Night conversion", model="Logit, adjusted (robust SE): odds ratio", estimate=np.exp(lo.params["treat"]),
                     ci_low=np.exp(ci[0]), ci_high=np.exp(ci[1]), p_value=lo.pvalues["treat"], scale="odds ratio"))
    un = smf.ols("night_margin ~ treat", data=u).fit(cov_type="HC3")
    ad = smf.ols(f"night_margin ~ {f}", data=u).fit(cov_type="HC3")
    add("Night variable margin per user (₹)", "OLS, unadjusted (HC3)", un, base=cm["margin"])
    add("Night variable margin per user (₹)", "OLS, adjusted (HC3)", ad, base=cm["margin"])
    reg = pd.DataFrame(rows)
    full = smf.ols(f"night_orders ~ {f}", data=u).fit(cov_type="HC3")
    cov = pd.DataFrame({"term": ["signup tenure (per day)", "pre-launch orders (per order)"],
                        "coef_on_night_orders": [full.params["signup_c"], full.params["pre_c"]],
                        "p_value": [full.pvalues["signup_c"], full.pvalues["pre_c"]]})
    corr = u[["signup_days", "pre_orders", "night_orders"]].corr()
    return reg, cov, corr


def city_effects(u):
    rows = []
    for c in sorted(u["city_clean"].unique()):
        s = u[u.city_clean == c]
        t, k = s[s.treat == 1], s[s.treat == 0]
        d = t.night_orders.mean() - k.night_orders.mean()
        se = np.sqrt(t.night_orders.var(ddof=1) / len(t) + k.night_orders.var(ddof=1) / len(k))
        dm = t.night_margin.mean() - k.night_margin.mean()
        sem = np.sqrt(t.night_margin.var(ddof=1) / len(t) + k.night_margin.var(ddof=1) / len(k))
        rows.append(dict(city=c, users_control=len(k), users_treatment=len(t),
                         control_orders_per_user=k.night_orders.mean(), treatment_orders_per_user=t.night_orders.mean(),
                         diff=d, diff_ci_low=d - 1.96 * se, diff_ci_high=d + 1.96 * se,
                         lift_pct=(t.night_orders.mean() / k.night_orders.mean() - 1) * 100,
                         p_value=stats.ttest_ind(t.night_orders, k.night_orders, equal_var=False).pvalue,
                         margin_diff_per_user=dm, margin_diff_ci_low=dm - 1.96 * sem, margin_diff_ci_high=dm + 1.96 * sem))
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df["p_value"], method="holm")[1]
    return df


def margin_decomposition(u, rng):
    T, C = u[u.treat == 1], u[u.treat == 0]
    nT, nC = T.night_orders.mean(), C.night_orders.mean()
    mT, mC = T.night_margin.sum() / T.night_orders.sum(), C.night_margin.sum() / C.night_orders.sum()
    fT, fC = T.night_fee.sum() / T.night_orders.sum(), C.night_fee.sum() / C.night_orders.sum()
    volume = (nT - nC) * mC
    per_order = nT * (mT - mC)
    fee = nT * (fT - fC)
    other = per_order - fee
    total = T.night_margin.mean() - C.night_margin.mean()
    be_lift = (mC / mT - 1) * 100
    return pd.DataFrame([
        ("Extra night orders per user (free minus control)", nT - nC, "orders"),
        ("Variable margin per night order, control (₹)", mC, "₹"),
        ("Variable margin per night order, free delivery (₹)", mT, "₹"),
        ("Delivery fee per night order: control / free (₹)", f"{fC:.2f} / {fT:.2f}", "₹"),
        ("Volume effect: extra orders × control margin per order (₹ per user)", volume, "₹ per user"),
        ("Fee-waiver effect: free-group orders × fee difference (₹ per user)", fee, "₹ per user"),
        ("Other per-order mix effect (₹ per user)", other, "₹ per user"),
        ("Total margin effect per assigned user (₹)", total, "₹ per user"),
        ("Check: volume + fee + other − total (should be 0)", volume + fee + other - total, "₹"),
        ("Lift in night orders needed for margin break-even (%)", be_lift, "%"),
        ("Observed lift in night orders (%)", (nT / nC - 1) * 100, "%"),
    ], columns=["item", "value", "unit"]), dict(volume=volume, fee=fee, other=other, total=total, be_lift=be_lift)


def extras(u):
    """Heterogeneity across cities (F-test of treat x city) and minimum detectable effects at 80% power."""
    m0 = smf.ols("night_orders ~ treat + C(city_clean)", data=u).fit()
    m1 = smf.ols("night_orders ~ treat * C(city_clean)", data=u).fit()
    f_stat, p_het, _ = m1.compare_f_test(m0)
    tr, co = u[u.treat == 1], u[u.treat == 0]
    z = 1.96 + 0.8416
    se_o = np.sqrt(tr.night_orders.var(ddof=1) / len(tr) + co.night_orders.var(ddof=1) / len(co))
    p_c = u.converted.mean()
    se_c = np.sqrt(p_c * (1 - p_c) * (1 / len(tr) + 1 / len(co)))
    return dict(city_heterogeneity_p=float(p_het), mde_orders_abs=float(z * se_o),
                mde_orders_rel_pct=float(z * se_o / co.night_orders.mean() * 100),
                mde_conversion_pp=float(z * se_c * 100),
                mde_conversion_rel_pct=float(z * se_c / co.converted.mean() * 100))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="orders_clean.parquet")
    ap.add_argument("--customers", default="data/customers.csv")
    ap.add_argument("--assignment", default="data/experiment_assignment.csv")
    ap.add_argument("--out", default="experiment")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(20261225)

    o, u = build_user_table(a.orders, a.customers, a.assignment)
    exp_n = len(pd.read_csv(a.assignment))
    cust_n = len(pd.read_csv(a.customers))

    bal = randomisation_checks(u, rng)
    chk, buyers_only = inclusion_checks(o, u, exp_n, cust_n)
    res, p_perm = main_results(u, rng)
    wk, per, trend = weekly_effects(u, rng)
    reg, cov, corr = regression_adjustment(u)
    city = city_effects(u)
    dec, dsum = margin_decomposition(u, rng)
    ext = extras(u)

    bal.to_csv(f"{a.out}/exp_balance.csv", index=False)
    chk.to_csv(f"{a.out}/exp_inclusion.csv", index=False)
    res.to_csv(f"{a.out}/exp_results.csv", index=False)
    wk.to_csv(f"{a.out}/exp_weekly.csv", index=False)
    per.to_csv(f"{a.out}/exp_periods.csv", index=False)
    reg.to_csv(f"{a.out}/exp_regression.csv", index=False)
    cov.to_csv(f"{a.out}/exp_covariates.csv", index=False)
    city.to_csv(f"{a.out}/exp_city.csv", index=False)
    dec.to_csv(f"{a.out}/exp_margin_decomposition.csv", index=False)
    summary = dict(trend=trend, permutation_p=p_perm, decomposition=dsum,
                   buyers_only_orders_per_user=buyers_only.to_dict(),
                   corr_signup_night=float(corr.loc["signup_days", "night_orders"]),
                   corr_pre_night=float(corr.loc["pre_orders", "night_orders"]),
                   users=len(u), bootstrap_reps=B, **ext)
    with open(f"{a.out}/exp_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    u[["customer_id", "experiment_group", "city_clean", "signup_days", "pre_orders", "night_orders", "converted",
       "night_gmv", "night_margin", "day_orders", "total_margin"]].to_csv(f"{a.out}/exp_users.csv", index=False)
    print("written to", a.out)


if __name__ == "__main__":
    main()
