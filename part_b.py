"""Part B: churn prediction. Run: python part_b.py"""
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from features import *

subs = pd.read_csv("data/clean/subscribers.csv"); rech = pd.read_csv("data/clean/recharges.csv")
df = build_features(subs, rech)
print("recency_days missing:", df.recency_days.isna().sum(), "| churn", df.churned.sum(), f"{df.churned.mean():.4f}")
X, y = df[FEATURES], df.churned
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print("split", len(X_tr), len(X_va), len(X_te), "churners", y_tr.sum(), y_va.sum(), y_te.sum())

def prep(num=NUM, cat=CAT):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
def pipe(model): return Pipeline([("prep", prep()), ("model", model)])
def rf(**k): return RandomForestClassifier(random_state=42, **k)

# ---- leakage experiment
full = df.loc[X.index]
Xl = pd.concat([X, df[[LEAK_CAT, LEAK_NUM]]], axis=1)
Xl_tr, Xl_va = Xl.loc[X_tr.index], Xl.loc[X_va.index]
leaky = Pipeline([("prep", prep(NUM + [LEAK_NUM], CAT + [LEAK_CAT])), ("model", rf(n_estimators=100))]).fit(Xl_tr, y_tr)
clean = pipe(rf(n_estimators=100)).fit(X_tr, y_tr)
for n, m, Xv in [("WITH leakage", leaky, Xl_va), ("WITHOUT leakage", clean, X_va)]:
    p = m.predict(Xv); print(f"leak experiment {n}: acc {accuracy_score(y_va,p):.3f} F1 {f1_score(y_va,p):.3f}")

# ---- preprocessing stats
ct = prep().fit(X_tr)
Z = ct.transform(X_tr)
print("output columns", Z.shape[1], "| NaN left:", int(np.isnan(Z.toarray() if hasattr(Z,'toarray') else Z).sum()))
print("learned median age", ct.named_transformers_["num"]["imp"].statistics_[NUM.index("age")])
print("scaler mean tenure", round(ct.named_transformers_["num"]["sc"].mean_[0], 2), "| full-data mean", round(df.tenure_months.mean(), 2))

# ---- baseline and simple models
def rep(p, yy): return dict(acc=accuracy_score(yy,p), prec=precision_score(yy,p,zero_division=0), rec=recall_score(yy,p), f1=f1_score(yy,p,zero_division=0))
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
print("baseline", {k: round(v,3) for k,v in rep(base.predict(X_va), y_va).items()})
lr = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
print("logreg", {k: round(v,3) for k,v in rep(lr.predict(X_va), y_va).items()})
for n, m in [("tree", pipe(DecisionTreeClassifier(random_state=42))), ("forest", pipe(rf(n_estimators=100)))]:
    m.fit(X_tr, y_tr); print(n, "train acc", round(accuracy_score(y_tr, m.predict(X_tr)),3), "val F1", round(f1_score(y_va, m.predict(X_va)),3))
print("depth | train acc | val F1")
for d in range(1, 11):
    m = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_tr, y_tr)
    print(f"{d:>5} | {accuracy_score(y_tr,m.predict(X_tr)):.3f} | {f1_score(y_va,m.predict(X_va)):.3f}")

# ---- grid search
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
g_lr = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"model__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv).fit(X_tr, y_tr)
g_rf = GridSearchCV(pipe(rf()), {"model__n_estimators": [50,100,150], "model__max_depth": [3,4,5,6,8], "model__max_features": [3,4,5]},
                    scoring="f1", cv=cv).fit(X_tr, y_tr)
for n, g in [("logreg", g_lr), ("forest", g_rf)]:
    i = g.best_index_; combos = len(g.cv_results_["params"])
    print(n, "combos", combos, "fits", combos*5, g.best_params_, "CV F1", round(g.best_score_,3), "std", round(g.cv_results_["std_test_score"][i],3))
print("LR CV F1 by C:", dict(zip([0.01,0.1,1,10,100], g_lr.cv_results_["mean_test_score"].round(3))))

# ---- threshold by cost on validation
ths = [round(t, 2) for t in np.arange(0.10, 0.9001, 0.05)]
def cost(yy, p): tn, fp, fn, tp = confusion_matrix(yy, p).ravel(); return 1200*fn + 300*fp
chosen = {}
for n, g in [("logreg", g_lr), ("forest", g_rf)]:
    pv = g.best_estimator_.predict_proba(X_va)[:, 1]
    costs = {t: cost(y_va, (pv >= t).astype(int)) for t in ths}
    t = min(costs, key=lambda k: (costs[k], k)); chosen[n] = (t, costs[t])
    print(n, "best threshold", t, "val cost", costs[t])
sel = min(chosen, key=lambda k: chosen[k][1]); print("selected by validation cost:", sel)

# ---- test set, used once
print("no action", 1200*y_te.sum(), "| offer everybody", 300*(len(y_te)-y_te.sum()))
for n, g in [("logreg", g_lr), ("forest", g_rf)]:
    t = chosen[n][0]; p = (g.best_estimator_.predict_proba(X_te)[:,1] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
    print(n, f"thr {t} TN/FP/FN/TP {tn}/{fp}/{fn}/{tp} prec {precision_score(y_te,p):.3f} rec {recall_score(y_te,p):.3f} F1 {f1_score(y_te,p):.3f} cost {1200*fn+300*fp}")

# ---- explain, persist, score
best_rf = g_rf.best_estimator_; names = best_rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(best_rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
print("top 5 RF importances\n", imp.head(5).round(3).to_string())
coef = pd.Series(g_lr.best_estimator_.named_steps["model"].coef_[0], index=g_lr.best_estimator_.named_steps["prep"].get_feature_names_out())
print("LR coefs:", coef[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]].round(2).to_dict())
final = {"logreg": g_lr, "forest": g_rf}[sel].best_estimator_; thr = chosen[sel][0]
import os; os.makedirs("outputs", exist_ok=True)
joblib.dump(final, "outputs/churn_model.joblib"); re = joblib.load("outputs/churn_model.joblib")
print("reload identical:", bool((re.predict_proba(X_te) == final.predict_proba(X_te)).all()))
sc = pd.DataFrame({"subscriber_id": df.loc[X_te.index, "subscriber_id"].values, "churn_probability": final.predict_proba(X_te)[:,1], "churned": y_te.values})
sc.to_csv("outputs/test_scores.csv", index=False); print("test_scores rows", len(sc), "| selected", sel, "threshold", thr)
