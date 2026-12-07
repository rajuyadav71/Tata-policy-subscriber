"""Part A: audit, clean, store and query. Run: python part_a.py"""
import re, sqlite3
import numpy as np, pandas as pd

RAW, CLEAN = "data/raw/", "data/clean/"
subs = pd.read_csv(RAW + "subscribers.csv")
rech = pd.read_csv(RAW + "recharges.csv", dtype={"amount_inr": str})
plans = pd.read_csv(RAW + "plans.csv")

def audit(df, name):
    """Print shape, dtypes and missing counts/percentages."""
    print(f"\n== {name}: shape {df.shape}")
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(out.to_string())

audit(subs, "subscribers raw"); audit(rech, "recharges raw")
nonnum = pd.to_numeric(rech["amount_inr"], errors="coerce").isna() & rech["amount_inr"].notna()
orph_raw = ~rech["subscriber_id"].isin(subs["subscriber_id"])
print("\n== audit figures")
print("subs rows", len(subs), "| dup rows", subs.duplicated().sum(), "| distinct ids", subs.subscriber_id.nunique())
print("blank age", subs.age.isna().sum(), "| age outside 10-100", ((subs.age < 10) | (subs.age > 100)).sum(),
      "| blank payment_mode", subs.payment_mode.isna().sum(), "| raw city spellings", subs.city.nunique(),
      "| raw auto_renew spellings", subs.auto_renew.nunique(), "| blank next_cycle", subs.next_cycle_recharge_inr.isna().sum())
print("rech rows", len(rech), "| dup rows", rech.duplicated().sum(), "| distinct recharge_id", rech.recharge_id.nunique(),
      "| non-numeric amount", nonnum.sum(), "| raw status spellings", rech.status.nunique(), "| orphan rows", orph_raw.sum())

# ---------------- clean subscribers
s = subs.drop_duplicates().copy()
n_dup_s = len(subs) - len(s)
city_map = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}
c = s.city.str.strip().str.lower()
s["city"] = c.map(lambda x: city_map.get(x, x.title()))
changed_city = (s.city != subs.loc[s.index, "city"]).sum()
ar_map = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
s["auto_renew"] = s.auto_renew.str.strip().str.lower().map(ar_map)
bad_age = (s.age < 10) | (s.age > 100)
n_bad_age = int(bad_age.sum())
s.loc[bad_age, "age"] = np.nan
s = s.reset_index(drop=True)
print("\n== clean subscribers:", len(s), "rows; dup removed", n_dup_s)
print(s.city.value_counts().to_dict()); print(s.auto_renew.value_counts().to_dict())
print("missing age", s.age.isna().sum(), "| missing payment_mode", s.payment_mode.isna().sum(),
      "| churned", int(s.churned.sum()), f"({s.churned.mean()*100:.2f}%)")

# ---------------- clean recharges
r = rech.drop_duplicates().copy(); n_dup_r = len(rech) - len(r)
orph = ~r.subscriber_id.isin(s.subscriber_id); n_orph = int(orph.sum())
r = r[~orph].copy()
r["status"] = r.status.str.strip().str.lower()
amt = pd.to_numeric(r.amount_inr, errors="coerce")
bad = amt.isna(); n_rebuilt = int(bad.sum())
monthly = r.subscriber_id.map(s.set_index("subscriber_id").monthly_recharge_inr)
amt[bad] = monthly[bad]
r["amount_inr"] = amt
r["recharge_date"] = pd.to_datetime(r.recharge_date)
r = r.reset_index(drop=True)
print("\n== clean recharges:", len(r), "rows; dup removed", n_dup_r, "| orphans removed", n_orph, "| amounts rebuilt", n_rebuilt)
print(r.status.value_counts().to_dict(), "| successful total", int(r.loc[r.status == "success", "amount_inr"].sum()))
print("amount dtype", r.amount_inr.dtype, "| date dtype", r.recharge_date.dtype)

s.to_csv(CLEAN + "subscribers.csv", index=False)
r.assign(recharge_date=r.recharge_date.dt.strftime("%Y-%m-%d")).to_csv(CLEAN + "recharges.csv", index=False)
plans.to_csv(CLEAN + "plans.csv", index=False)

# ---------------- store
con = sqlite3.connect("data/tataplay.db")
s.to_sql("subscribers", con, if_exists="replace", index=False)
r.assign(recharge_date=r.recharge_date.dt.strftime("%Y-%m-%d")).to_sql("recharges", con, if_exists="replace", index=False)
plans.to_sql("plans", con, if_exists="replace", index=False)

# ---------------- queries
sql = open("sql/queries.sql").read()
qs = [q for q in re.split(r"^-- Q\d:.*$", sql, flags=re.M) if q.strip()]
q1, q2, q3, q4 = [pd.read_sql_query(q.strip().rstrip(";"), con) for q in qs]
print("\n== Q1\n", q1.to_string(index=False))
chk = r[r.status == "success"].merge(s[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
g = chk.groupby("plan_name").agg(rev=("amount_inr", "sum"), avg=("amount_inr", "mean"), n=("subscriber_id", "nunique"))
print("pandas groupby check (Premium):", g.loc["Premium"].round(2).to_dict())
print("\n== Q2:", len(q2), "subscribers; tenure 0:", int((q2.tenure_months == 0).sum()))
print("\n== Q3 rank-1 counts per city:\n", q3[q3.rnk == 1].groupby("city").size().to_dict())
print("row_number=1 per city:", q3[q3.row_num == 1].groupby("city").size().to_dict())
print(q3[q3.city == "Kolkata"].head(4).to_string(index=False))
print("\n== Q4\n", q4.to_string(index=False))
con.close()
