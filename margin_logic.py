"""Contribution-margin and fixed-cost allocation logic for the Zippto Night Owl dashboard.

Definitions (all read from the source files, nothing hard-coded except the launch date):
  variable margin  = 22% x (GMV - discount) + delivery fee - rider cost (by hour) - packaging
                     (already stored per order as `margin_pre`)
  fixed store cost = night-enabled stores x eligible nights x Rs per store-night
                     (every store-night counts, including store-nights with zero orders)
  CM (fully allocated) = variable margin - allocated fixed store cost
"""
import json
import numpy as np
import pandas as pd

NIGHT_BAND = "1. Night (0-4)"
LAUNCH = pd.Timestamp("2026-09-28")        # night delivery launch, 00:00 IST
DATA_START = pd.Timestamp("2026-08-03")    # week 1 starts here
METHODS = {
    "orders": "Share of night orders (activity-based)",
    "users": "Share of assigned users",
}


class CostModel:
    def __init__(self, stores, cost_sheet, assignments, last_order_ts):
        self.cost_per_store_night = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
        self.gross_margin = float(cost_sheet["gross_margin_on_goods"])
        self.packaging = float(cost_sheet["packaging_cost_per_order"])
        self.stores = stores.copy()
        self.enabled = self.stores[self.stores["night_enabled"].astype(bool)].copy()
        self.assign = assignments.copy()
        last = pd.Timestamp(last_order_ts).normalize()
        # One row per night of service: date, week number. Night = 00:00-04:00 of that calendar date.
        dates = pd.date_range(LAUNCH, last, freq="D")
        self.nights = pd.DataFrame({"date": dates})
        self.nights["week"] = ((self.nights["date"] - DATA_START).dt.days // 7) + 1

    # ---------- fixed cost pool ----------
    def n_enabled(self, cities):
        return int(self.enabled["city"].isin(list(cities)).sum())

    def n_nights(self, weeks):
        return int(self.nights["week"].isin(list(weeks)).sum())

    def store_nights(self, cities, weeks):
        """Eligible store-nights (stores x nights), zero-order store-nights included."""
        return self.n_enabled(cities) * self.n_nights(weeks)

    def pool(self, cities, weeks):
        return self.store_nights(cities, weeks) * self.cost_per_store_night

    # ---------- allocation to experiment group ----------
    def users_share(self, groups, cities):
        a = self.assign[self.assign["city_clean"].isin(list(cities))]
        return float(a["experiment_group"].isin(list(groups)).sum() / len(a)) if len(a) else 0.0

    def share(self, groups, all_groups, night_scope, cities, method):
        """Fraction of the shared night store cost carried by the selected experiment group(s).
        night_scope = night orders of ALL groups in the same city/week scope."""
        if set(groups) >= set(all_groups):
            return 1.0
        if not groups:
            return 0.0
        if method == "orders" and len(night_scope) > 0:
            return float(night_scope["experiment_group"].isin(list(groups)).sum() / len(night_scope))
        return self.users_share(groups, cities)   # users method, or fallback when no night orders

    def fixed_cost(self, cities, weeks, groups, all_groups, night_scope, method):
        pool = self.pool(cities, weeks)
        sh = self.share(groups, all_groups, night_scope, cities, method)
        return pool, sh, pool * sh


def summarize(model, sel, night_scope, cities, weeks, groups, all_groups, method, night_included=True):
    """KPIs for the orders in `sel` (already filtered, selected groups only).
    night_scope: night orders of all groups for the same cities/weeks (denominator for the share).
    night_included: False when the Night hour band is not part of the selection (no store cost)."""
    n = len(sel)
    gmv = float(sel["gmv"].sum())
    var_total = float(sel["margin_pre"].sum())
    if night_included:
        pool, sh, fixed = model.fixed_cost(cities, weeks, groups, all_groups, night_scope, method)
    else:
        pool, sh, fixed = 0.0, 0.0, 0.0
    cm_total = var_total - fixed
    night_n = int(sel["is_night"].sum())
    return {
        "orders": n,
        "night_orders": night_n,
        "gmv": gmv,
        "aov": gmv / n if n else float("nan"),
        "on_time": float(sel["on_time"].mean() * 100) if n else float("nan"),
        "net_rev_po": float(sel["net_rev"].mean()) if n else float("nan"),
        "rider_po": float(sel["rider_cost"].mean()) if n else float("nan"),
        "pack_po": float(sel["pack_cost"].mean()) if n else float("nan"),
        "var_total": var_total,
        "var_po": var_total / n if n else float("nan"),
        "pool": pool,
        "share": sh,
        "fixed": fixed,
        "fixed_po": fixed / n if n else float("nan"),
        "cm_total": cm_total,
        "cm_po": cm_total / n if n else float("nan"),
    }


def load_model(stores_path="stores.csv", cost_path="cost_sheet.json",
               assign_path="assignments.csv", last_order_ts=None):
    stores = pd.read_csv(stores_path)
    with open(cost_path) as fh:
        cost = json.load(fh)
    assign = pd.read_csv(assign_path)
    return CostModel(stores, cost, assign, last_order_ts)


# ====================================================================== unit economics helpers
def waterfall_parts(model, sel, fixed):
    """Per-order contribution-margin build-up, averaged over the orders in `sel`.
    goods cost is the 78% implied by the cost sheet's 22% gross margin on (GMV - discount)."""
    n = len(sel)
    if n == 0:
        return None
    gmv, disc, fee = sel["gmv"].mean(), sel["discount"].mean(), sel["delivery_fee"].mean()
    goods = (1 - model.gross_margin) * (sel["gmv"] - sel["discount"]).mean()
    net_rev = sel["net_rev"].mean()
    rider, pack = sel["rider_cost"].mean(), sel["pack_cost"].mean()
    var = sel["margin_pre"].mean()
    store = fixed / n
    return {"GMV": gmv, "Discount": disc, "Goods cost": goods, "Delivery fee": fee, "Net revenue": net_rev,
            "Rider cost": rider, "Packaging": pack, "Variable margin": var,
            "Fixed store cost": store, "Contribution margin": var - store}


def breakeven_orders(model, var_po):
    """Orders per store-night needed so variable margin covers the fixed store cost."""
    return model.cost_per_store_night / var_po if var_po and var_po > 0 else float("nan")


def store_night_table(model, night_orders, cities, weeks):
    """One row per eligible (night-enabled store, night): orders and variable margin,
    with store-nights that had no orders kept as zero rows."""
    grid = model.enabled[["store_id", "city"]].merge(model.nights[["date", "week"]], how="cross")
    grid = grid[grid["city"].isin(list(cities)) & grid["week"].isin(list(weeks))]
    o = night_orders.assign(date=night_orders["created_ist"].dt.normalize())
    agg = (o.groupby(["store_id", "date"]).agg(orders=("order_id", "size"), var_margin=("margin_pre", "sum"))
           .reset_index())
    g = grid.merge(agg, on=["store_id", "date"], how="left").fillna({"orders": 0, "var_margin": 0.0})
    g["store_cost"] = model.cost_per_store_night
    g["cm"] = g["var_margin"] - g["store_cost"]
    return g


def hour_table(model, scope, cities, weeks):
    """Margin by hour of day. Night hours carry the store cost, spread equally over night orders."""
    night = scope[scope["is_night"]]
    pool = model.pool(cities, weeks)
    store_po = pool / len(night) if len(night) else 0.0
    h = scope.groupby("hour").agg(orders=("order_id", "size"), aov=("gmv", "mean"), net_rev=("net_rev", "mean"),
                                  rider=("rider_cost", "mean"), packaging=("pack_cost", "mean"),
                                  variable_margin=("margin_pre", "mean")).reset_index()
    h["store_cost"] = np.where(h["hour"] < 4, store_po, 0.0)
    h["contribution_margin"] = h["variable_margin"] - h["store_cost"]
    return h


def scenario_row(model, label, orders_per_store_night, store_nights, var_po):
    orders = orders_per_store_night * store_nights
    pool = store_nights * model.cost_per_store_night
    cm_total = orders * var_po - pool
    return {"Scenario": label, "Orders / store-night": orders_per_store_night, "Night orders": orders,
            "Variable margin total": orders * var_po, "Fixed store cost": pool,
            "CM total": cm_total, "CM / order": cm_total / orders if orders else float("nan"),
            "CM / store-night": cm_total / store_nights if store_nights else float("nan")}


def refund_sensitivity(model, sel, fixed):
    """Separately labelled sensitivity. The official contribution margin ignores refunds
    (neither cost_sheet.json nor questions.md deducts them). Refund rows are attached to the original order.
      A: reverse the 22% gross margin on the refunded value (uses the cost sheet's own rate)
      B: deduct the full refunded value (worst case, cash view)"""
    n = len(sel)
    if n == 0:
        return None
    ref = -float(sel["refund_amt"].sum())                 # positive rupees refunded
    base = (sel["margin_pre"].sum() - fixed) / n
    a = (sel["margin_pre"].sum() - model.gross_margin * ref - fixed) / n
    b = (sel["margin_pre"].sum() - ref - fixed) / n
    return {"refunded value": ref, "refund rate % of GMV": ref / sel["gmv"].sum() * 100,
            "Official CM / order": base, "Sensitivity A CM / order": a, "Sensitivity B CM / order": b}
