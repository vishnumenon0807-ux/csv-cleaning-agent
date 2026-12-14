"""Make a clean order table and a messy copy of it.

Keeping the clean version means we always know the right answer, which is
what the benchmark and tests measure against.

Usage: python data/make_messy.py --rows 500 --seed 7
"""
import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

FIRST = ["Aarav", "Diya", "Karthik", "Meera", "Rohan", "Ananya", "Vikram", "Priya",
         "Arjun", "Lakshmi", "Rahul", "Sneha", "Aditya", "Kavya", "Nikhil", "Divya"]
LAST = ["Iyer", "Sharma", "Nair", "Reddy", "Gupta", "Menon", "Patel", "Rao",
        "Das", "Pillai", "Singh", "Kumar", "Joshi", "Bose", "Shetty", "Varma"]

# Each clean city has spellings people actually type. Some need world knowledge
# (Madras -> Chennai), some only need fuzzy matching (Calcuta -> Kolkata), and
# "New Delhi" vs "Delhi" is a judgement call a human should make.
CITY_VARIANTS = {
    "Bengaluru": ["Bangalore", "bengaluru", "BLR", "Bengaluru Urban", " Bengaluru"],
    "Chennai": ["Madras", "chennai", "CHENNAI", "Chenai"],
    "Mumbai": ["Bombay", "mumbai", "Mumbai ", "Mumabi"],
    "Delhi": ["New Delhi", "delhi", "NCT of Delhi"],
    "Hyderabad": ["hyderabad", "Hyd", "Hyderbad"],
    "Kolkata": ["Calcutta", "kolkata", "Calcuta"],
    "Pune": ["Poona", "pune", "PUNE"],
    "Coimbatore": ["Kovai", "coimbatore", "CBE"],
}
STATUS_VARIANTS = {
    "delivered": ["Delivered", "delivered ", "DELIVERED", "Dlvd"],
    "cancelled": ["Cancelled", "canceled", "CANCELLED", "cancld"],
    "returned": ["Returned", "returned", "RTO"],
    "pending": ["Pending", "pending ", "In progress"],
}
NULL_TOKENS = ["", "NA", "N/A", "null", "-", "?", "None"]
DATE_FORMATS = ["%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y", "%B %d, %Y", "%d.%m.%y", "%Y-%m-%d %H:%M"]

MESSY_HEADERS = {
    "order_id": " Order ID",
    "customer_name": "customer name",
    "city": "City ",
    "order_date": "Order_Date",
    "amount_inr": "AMOUNT (INR)",
    "phone": "Phone No.",
    "status": "status",
}


def make_clean(n: int, rng: random.Random) -> pd.DataFrame:
    start = date(2025, 1, 1)
    rows = []
    for i in range(n):
        rows.append({
            "order_id": 10001 + i,
            "customer_name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "city": rng.choice(list(CITY_VARIANTS)),
            "order_date": start + timedelta(days=rng.randint(0, 600)),
            "amount_inr": round(rng.uniform(150, 25000), 2),
            "phone": str(rng.randint(6, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9)),
            "status": rng.choices(list(STATUS_VARIANTS), weights=[70, 12, 8, 10])[0],
        })
    return pd.DataFrame(rows)


def messy_amount(x: float, rng: random.Random) -> str:
    style = rng.random()
    if style < 0.35:
        return f"₹{x:,.2f}"
    if style < 0.5:
        return f"Rs. {x:.0f}" if x == int(x) else f"Rs. {x}"
    if style < 0.6:
        return f"{x:,.2f}"
    if style < 0.62:
        return f"{x * 100:.0f}"  # entered in paise by mistake: an outlier to catch
    return f"{x}"


def messy_phone(p: str, rng: random.Random) -> str:
    return rng.choice([
        p,
        f"+91 {p[:5]} {p[5:]}",
        f"0{p[:5]}-{p[5:]}",
        f"{p[:5]} {p[5:]}",
        f"+91-{p}",
    ])


def messy_name(name: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.1:
        return name.upper()
    if r < 0.2:
        return name.lower()
    if r < 0.3:
        return f"  {name}"
    if r < 0.35:
        return name.replace(" ", "  ")
    return name


def make_messy(clean: pd.DataFrame, rng: random.Random, null_rate: float = 0.04,
               dup_rate: float = 0.03) -> pd.DataFrame:
    rows = []
    for rec in clean.to_dict("records"):
        city_opts = [rec["city"]] * 3 + CITY_VARIANTS[rec["city"]]
        status_opts = [rec["status"]] * 3 + STATUS_VARIANTS[rec["status"]]
        row = {
            "order_id": str(rec["order_id"]),
            "customer_name": messy_name(rec["customer_name"], rng),
            "city": rng.choice(city_opts),
            "order_date": rec["order_date"].strftime(rng.choice(DATE_FORMATS)),
            "amount_inr": messy_amount(rec["amount_inr"], rng),
            "phone": messy_phone(rec["phone"], rng),
            "status": rng.choice(status_opts),
        }
        # Blank out some cells with assorted "missing" tokens (never the ID).
        for col in list(row)[1:]:
            if rng.random() < null_rate:
                row[col] = rng.choice(NULL_TOKENS)
        rows.append(row)

    # Duplicates: some exact, some with a tiny difference in the name.
    for row in rng.sample(rows, k=max(1, int(len(rows) * dup_rate))):
        dup = dict(row)
        if rng.random() < 0.5:
            dup["customer_name"] = dup["customer_name"].strip().title() + " "
        rows.append(dup)

    rng.shuffle(rows)
    return pd.DataFrame(rows).rename(columns=MESSY_HEADERS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clean = make_clean(args.rows, rng)
    messy = make_messy(clean, rng)

    args.out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.out / "orders_clean.csv", index=False)
    messy.to_csv(args.out / "orders_messy.csv", index=False)
    print(f"clean: {len(clean)} rows, messy: {len(messy)} rows -> {args.out}")


if __name__ == "__main__":
    main()
