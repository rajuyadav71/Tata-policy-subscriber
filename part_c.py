"""Part C: segments, spend model, revenue at risk. Run: python part_c.py  (needs outputs/test_scores.csv from Part B)"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso

subs = pd.read_csv("data/clean/subscribers.csv")
C3 = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
sc = StandardScaler().fit(subs[C3]); Z = sc.transform(subs[C3])

print("K | inertia | silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    print(f"{k} | {km.inertia_:.1f} | {silhouette_score(Z, km.labels_):.3f}")

K = 4
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = km.labels_
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
                                       hours=("hours_watched_per_week", "mean"), recharge=("monthly_recharge_inr", "mean"),
                                       churn=("churned", "mean")).round(2)
prem, risk = prof.recharge.idxmax(), prof.churn.idxmax()
names = {prem: "Premium Loyalists", risk: "At-Risk Newcomers"}
rest = prof.drop(index=[prem, risk]).sort_values("hours", ascending=False).index.tolist()
names[rest[0]], names[rest[1]] = "Engaged Mainstream", "Budget Light Viewers"
prof["segment_name"] = prof.index.map(names); print(prof.to_string())
subs["segment_name"] = subs.segment_id.map(names)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

new = pd.DataFrame([[4, 15, 520]], columns=C3); z = sc.transform(new)[0]
d = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
print("hand distances", d.round(3), "| nearest", int(d.argmin()), names[int(d.argmin())], "| predict", int(km.predict(sc.transform(new))[0]),
      "| agree", int(d.argmin()) == int(km.predict(sc.transform(new))[0]))

H = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
cm = subs[H].corr().round(3); print(cm.to_string())
print("pairs |r|>0.9:", [(a, b, cm.loc[a, b]) for i, a in enumerate(H) for b in H[i+1:] if abs(cm.loc[a, b]) > 0.9])

F7 = ["monthly_recharge_inr", "tenure_months"] + H[:3] + ["channels_watched", "support_calls_90d"]
F7 = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"]
st = subs[subs.churned == 0]
X_tr, X_te, y_tr, y_te = train_test_split(st[F7], st.next_cycle_recharge_inr, test_size=0.2, random_state=42)
print("spend split", len(X_tr), len(X_te))
alphas = {"alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}
models = {"Linear": Pipeline([("s", StandardScaler()), ("m", LinearRegression())]).fit(X_tr, y_tr)}
cvr2 = {"Linear": GridSearchCV(models["Linear"], {}, cv=5, scoring="r2").fit(X_tr, y_tr).best_score_}
for n, m in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    g = GridSearchCV(Pipeline([("s", StandardScaler()), ("m", m)]), {"m__alpha": alphas["alpha"]}, cv=5, scoring="r2").fit(X_tr, y_tr)
    models[n] = g.best_estimator_; cvr2[n] = g.best_score_; print(n, "best alpha", g.best_params_["m__alpha"])
for n, m in models.items():
    p = m.predict(X_te)
    print(f"{n}: CV R2 {cvr2[n]:.4f} test R2 {r2_score(y_te,p):.4f} MAE {mean_absolute_error(y_te,p):.1f} RMSE {np.sqrt(mean_squared_error(y_te,p)):.1f}")
coef = pd.Series(models["Lasso"].named_steps["m"].coef_, index=F7)
print("Lasso coefs\n", coef.round(3).to_string(), "\nexact zeros:", list(coef[coef == 0].index))

def hw_coef(model, k):
    s = X_tr.sample(frac=0.8, random_state=k)
    return Pipeline([("s", StandardScaler()), ("m", model)]).fit(s, y_tr.loc[s.index]).named_steps["m"].coef_[F7.index("hours_watched_per_week")]
lin = [hw_coef(LinearRegression(), k) for k in range(5)]; rid = [hw_coef(Ridge(alpha=30), k) for k in range(5)]
print(f"stability std (ddof=0): linear {np.std(lin):.2f} ridge {np.std(rid):.2f} | ddof=1: {np.std(lin,ddof=1):.2f} {np.std(rid,ddof=1):.2f}")

ts = pd.read_csv("outputs/test_scores.csv").merge(subs[["subscriber_id"] + F7 + ["segment_name"]], on="subscriber_id")
ts["predicted_next_recharge_inr"] = models["Ridge"].predict(ts[F7]).round(2)
ts["revenue_at_risk_inr"] = (ts.churn_probability * ts.predicted_next_recharge_inr).round(2)
top = ts.sort_values("revenue_at_risk_inr", ascending=False).head(15)[
    ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print("top15 sum revenue at risk", round(top.revenue_at_risk_inr.sum(), 2), "| churned", int(top.churned.sum()), "of 15 | rows", len(ts))
