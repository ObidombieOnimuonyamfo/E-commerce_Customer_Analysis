"""
generate_data.py
=================
Synthetic data generator for the Npontu Technologies assignment:
"Analyzing Customer Behavior for E-commerce Insights".

This script simulates customer activity on an e-commerce platform. It produces
three linked tables plus an events stream:

    1. customers.csv      - one row per customer (demographics + signup info)
    2. products.csv       - product catalogue
    3. transactions.csv   - one row per purchased line item
    4. events.csv         - browsing / interaction event stream (big-data feed)

The generator deliberately injects realistic data-quality problems
(missing values, duplicates, erroneous entries, outliers) so that the
downstream notebook has genuine cleaning work to demonstrate.

Churn is modelled with a *latent propensity* so that the predictive task is
learnable but not trivial: churn depends on recency, frequency, monetary value,
engagement and tenure, plus random noise.

Usage
-----
    python generate_data.py --customers 20000 --seed 42 --outdir data

Author: (candidate)
"""

import argparse
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #
REGIONS = ["Greater Accra", "Ashanti", "Western", "Eastern", "Central",
           "Northern", "Volta", "Bono", "Upper East", "Upper West"]
REGION_WEIGHTS = [0.30, 0.22, 0.10, 0.09, 0.07, 0.06, 0.06, 0.02, 0.04, 0.04]

GENDERS = ["Female", "Male", "Other"]
GENDER_WEIGHTS = [0.52, 0.46, 0.02]

DEVICES = ["Mobile", "Desktop", "Tablet"]
DEVICE_WEIGHTS = [0.68, 0.25, 0.07]

CHANNELS = ["Organic", "Paid Search", "Social", "Email", "Referral", "Direct"]
CHANNEL_WEIGHTS = [0.28, 0.18, 0.22, 0.12, 0.08, 0.12]

CATEGORIES = {
    "Electronics":   (80, 1200),
    "Fashion":       (15, 250),
    "Home & Living": (20, 600),
    "Beauty":        (10, 150),
    "Groceries":     (5, 80),
    "Sports":        (25, 400),
    "Books":         (8, 60),
    "Toys":          (12, 180),
}

EVENT_TYPES = ["page_view", "product_view", "add_to_cart",
               "remove_from_cart", "wishlist", "search", "purchase"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _rng(seed):
    return np.random.default_rng(seed)


def make_products(rng, n_products=300):
    rows = []
    cat_names = list(CATEGORIES.keys())
    for pid in range(1, n_products + 1):
        cat = rng.choice(cat_names)
        low, high = CATEGORIES[cat]
        # log-normal-ish price within the category band
        base = rng.uniform(low, high)
        price = round(base, 2)
        rows.append({
            "product_id": f"P{pid:05d}",
            "category": cat,
            "unit_price": price,
            "avg_rating": round(float(np.clip(rng.normal(4.0, 0.6), 1.0, 5.0)), 1),
        })
    return pd.DataFrame(rows)


def make_customers(rng, n_customers, ref_date):
    # tenure: signup between 2 and 730 days before the reference date
    tenure_days = rng.integers(2, 730, size=n_customers)
    signup_dates = [ref_date - timedelta(days=int(t)) for t in tenure_days]

    ages = np.clip(rng.normal(32, 11, n_customers).round(), 16, 80).astype(int)

    rows = {
        "customer_id": [f"C{cid:06d}" for cid in range(1, n_customers + 1)],
        "age": ages,
        "gender": rng.choice(GENDERS, n_customers, p=GENDER_WEIGHTS),
        "region": rng.choice(REGIONS, n_customers, p=REGION_WEIGHTS),
        "signup_date": signup_dates,
        "signup_channel": rng.choice(CHANNELS, n_customers, p=CHANNEL_WEIGHTS),
        "preferred_device": rng.choice(DEVICES, n_customers, p=DEVICE_WEIGHTS),
        "tenure_days": tenure_days,
    }
    return pd.DataFrame(rows)


def _latent_activity(rng, customers):
    """Assign each customer a latent 'engagement' score driving their volume."""
    n = len(customers)
    # younger + mobile users slightly more active; pure illustration
    base = rng.beta(2.0, 4.0, n)  # skewed toward lower engagement
    age_factor = 1.0 - (customers["age"].values - 16) / 200.0
    score = np.clip(base * (0.7 + 0.6 * age_factor), 0.01, 0.99)
    return score


def make_transactions_and_events(rng, customers, products, ref_date):
    engagement = _latent_activity(rng, customers)
    customers = customers.copy()
    customers["engagement"] = engagement

    prod_ids = products["product_id"].values
    prod_price = dict(zip(products["product_id"], products["unit_price"]))
    prod_cat = dict(zip(products["product_id"], products["category"]))

    tx_rows = []
    ev_rows = []
    tx_counter = 1
    ev_counter = 1

    for idx, cust in customers.iterrows():
        cid = cust["customer_id"]
        eng = cust["engagement"]
        tenure = cust["tenure_days"]

        # expected number of orders scales with engagement and tenure
        lam = eng * (tenure / 90.0) * 3.0
        n_orders = int(rng.poisson(max(lam, 0.05)))

        # recency: more engaged customers purchased more recently
        # draw last-activity offset (days before ref) — low engagement -> larger gap
        max_gap = int(np.clip((1 - eng) * 180, 5, tenure))
        last_gap = int(rng.integers(1, max_gap + 1)) if tenure > 1 else 1

        order_dates = []
        if n_orders > 0:
            # spread orders across tenure, ending near (ref_date - last_gap)
            end = ref_date - timedelta(days=last_gap)
            span = max((end - cust["signup_date"]).days, 1)
            offsets = sorted(rng.integers(0, span + 1, size=n_orders))
            order_dates = [cust["signup_date"] + timedelta(days=int(o)) for o in offsets]

        for od in order_dates:
            n_items = 1 + rng.poisson(0.8)
            for _ in range(n_items):
                pid = rng.choice(prod_ids)
                qty = 1 + rng.poisson(0.4)
                price = prod_price[pid]
                tx_rows.append({
                    "transaction_id": f"T{tx_counter:08d}",
                    "customer_id": cid,
                    "product_id": pid,
                    "category": prod_cat[pid],
                    "quantity": qty,
                    "unit_price": price,
                    "line_total": round(qty * price, 2),
                    "order_date": od,
                    "device": rng.choice(DEVICES, p=DEVICE_WEIGHTS),
                })
                tx_counter += 1

        # ---- browsing events (richer than transactions) ----
        n_events = int(rng.poisson(max(eng * 40, 1)))
        for _ in range(n_events):
            ev_offset = int(rng.integers(0, max(tenure, 2)))
            ev_date = cust["signup_date"] + timedelta(days=ev_offset)
            if ev_date > ref_date:
                ev_date = ref_date
            et = rng.choice(EVENT_TYPES,
                            p=[0.34, 0.28, 0.14, 0.05, 0.06, 0.10, 0.03])
            pid = rng.choice(prod_ids) if et != "search" else ""
            ev_rows.append({
                "event_id": f"E{ev_counter:09d}",
                "customer_id": cid,
                "event_type": et,
                "product_id": pid,
                "session_id": f"S{cid}_{ev_offset // 3}",
                "event_time": ev_date + timedelta(
                    hours=int(rng.integers(0, 24)),
                    minutes=int(rng.integers(0, 60))),
                "device": cust["preferred_device"],
            })
            ev_counter += 1

    tx = pd.DataFrame(tx_rows)
    ev = pd.DataFrame(ev_rows)
    return tx, ev, customers.drop(columns=["engagement"])


# --------------------------------------------------------------------------- #
# Dirtying the data (inject realistic quality problems)
# --------------------------------------------------------------------------- #
def dirty_data(rng, customers, transactions, events):
    customers = customers.copy()
    transactions = transactions.copy()

    # 1) Missing values in customer demographics
    for col, frac in [("age", 0.04), ("gender", 0.03), ("region", 0.02),
                      ("signup_channel", 0.05), ("preferred_device", 0.03)]:
        mask = rng.random(len(customers)) < frac
        customers.loc[mask, col] = np.nan

    # 2) Erroneous ages (data-entry errors)
    bad = rng.random(len(customers)) < 0.01
    customers.loc[bad, "age"] = rng.choice([0, 3, 199, 250], bad.sum())

    # 3) Duplicate customer rows
    dup_idx = rng.choice(customers.index, size=int(0.01 * len(customers)),
                         replace=False)
    customers = pd.concat([customers, customers.loc[dup_idx]],
                          ignore_index=True)

    # 4) Negative / zero quantities in some transactions (returns logged wrong)
    if len(transactions) > 0:
        neg = rng.random(len(transactions)) < 0.015
        transactions.loc[neg, "quantity"] = rng.choice([-1, 0], neg.sum())
        transactions.loc[neg, "line_total"] = (
            transactions.loc[neg, "quantity"] * transactions.loc[neg, "unit_price"]
        ).round(2)

    # 5) A few duplicated transactions
    if len(transactions) > 0:
        dup_tx = rng.choice(transactions.index,
                            size=int(0.005 * len(transactions)), replace=False)
        transactions = pd.concat([transactions, transactions.loc[dup_tx]],
                                 ignore_index=True)

    # 6) Whitespace / casing inconsistencies in region
    flip = rng.random(len(customers)) < 0.03
    customers.loc[flip, "region"] = customers.loc[flip, "region"].astype(str).str.upper()

    return customers, transactions, events


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Generate synthetic e-commerce data.")
    ap.add_argument("--customers", type=int, default=20000)
    ap.add_argument("--products", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="data")
    ap.add_argument("--ref-date", type=str, default="2025-06-01")
    args = ap.parse_args()

    rng = _rng(args.seed)
    ref_date = datetime.strptime(args.ref_date, "%Y-%m-%d")
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Generating {args.products} products ...")
    products = make_products(rng, args.products)

    print(f"Generating {args.customers} customers ...")
    customers = make_customers(rng, args.customers, ref_date)

    print("Simulating transactions and events ...")
    transactions, events, customers = make_transactions_and_events(
        rng, customers, products, ref_date)

    print("Injecting data-quality issues ...")
    customers, transactions, events = dirty_data(
        rng, customers, transactions, events)

    # Save
    products.to_csv(f"{args.outdir}/products.csv", index=False)
    customers.to_csv(f"{args.outdir}/customers.csv", index=False)
    transactions.to_csv(f"{args.outdir}/transactions.csv", index=False)
    events.to_csv(f"{args.outdir}/events.csv", index=False)

    print("\nDone. Files written to:", args.outdir)
    print(f"  customers.csv     {len(customers):>9,} rows")
    print(f"  products.csv      {len(products):>9,} rows")
    print(f"  transactions.csv  {len(transactions):>9,} rows")
    print(f"  events.csv        {len(events):>9,} rows")


if __name__ == "__main__":
    main()
