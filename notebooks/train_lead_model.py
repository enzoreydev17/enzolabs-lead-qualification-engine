"""
Lead Conversion Model  —  EnzoLabs.AI Project 1
Dataset: https://www.kaggle.com/datasets/ashydv/leads-dataset  (X Education, 9240 x 37)

    kaggle datasets download -d ashydv/leads-dataset -p data --unzip

Produces: models/lead_model.pkl  ->  served by src/app.py at /predict/lead
"""
import json, warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report, brier_score_loss)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
Path("models").mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# 1. LOAD
# ----------------------------------------------------------------------------
df = pd.read_csv("data/Leads.csv")
print(f"loaded {df.shape[0]} rows x {df.shape[1]} cols")

# ----------------------------------------------------------------------------
# 2. THE 'Select' TRAP
#    Several dropdowns record the literal string "Select" when the user never
#    chose anything. That is a missing value wearing a costume. If you leave it,
#    OneHotEncoder creates a "Select" category and the model learns from a
#    non-answer.
# ----------------------------------------------------------------------------
df = df.replace("Select", np.nan)

# ----------------------------------------------------------------------------
# 3. TARGET LEAKAGE  —  the part that matters most
#    'Tags', 'Lead Quality', 'Lead Profile' and the Asymmetrique_* scores are
#    filled in by a salesperson AFTER they have already worked the lead. They
#    are not available at the moment an inbound form is submitted.
#    Train on them and you get a beautiful AUC and a useless production model.
# ----------------------------------------------------------------------------
LEAKY = [
    "Tags", "Lead Quality", "Lead Profile",
    "Asymmetrique Activity Index", "Asymmetrique Profile Index",
    "Asymmetrique Activity Score", "Asymmetrique Profile Score",
    "Last Notable Activity",          # updated post-contact
    "Last Activity",                  # same
]
IDS = ["Prospect ID", "Lead Number"]

leaky_present = [c for c in LEAKY if c in df.columns]
print(f"dropping {len(leaky_present)} leakage columns: {leaky_present}")

y = df["Converted"].astype(int)
X = df.drop(columns=["Converted"] + leaky_present +
                    [c for c in IDS if c in df.columns])

# drop columns that are >70% missing or single-valued (no signal)
drop_sparse = [c for c in X.columns
               if X[c].isna().mean() > 0.70 or X[c].nunique(dropna=True) <= 1]
X = X.drop(columns=drop_sparse)
print(f"dropping {len(drop_sparse)} sparse/constant columns: {drop_sparse}")

# ----------------------------------------------------------------------------
# 4. FEATURES  —  engagement intensity beats raw counts
# ----------------------------------------------------------------------------
if {"Total Time Spent on Website", "TotalVisits"}.issubset(X.columns):
    X["time_per_visit"] = (X["Total Time Spent on Website"] /
                           X["TotalVisits"].replace(0, np.nan))
    X["is_high_intent"] = (X["Total Time Spent on Website"] > 800).astype(int)

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
print(f"{len(num_cols)} numeric / {len(cat_cols)} categorical features")

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc",  StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant",
                                            fill_value="__missing__")),
                      ("oh",  OneHotEncoder(handle_unknown="ignore",
                                            min_frequency=20,
                                            sparse_output=False))]), cat_cols),
])

# ----------------------------------------------------------------------------
# 5. MODEL
#    Logistic regression on purpose: the coefficients are the explanation, and
#    "why was this lead scored 82?" is a question a sales manager will ask.
#    Calibrated so the output is a real probability, not a ranking score --
#    because it gets blended with the LLM's BANT score downstream.
# ----------------------------------------------------------------------------
base = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=2000, C=0.5,
                               class_weight="balanced",
                               random_state=RANDOM_STATE)),
])

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

model = CalibratedClassifierCV(base, method="isotonic", cv=5)
model.fit(X_tr, y_tr)

p = model.predict_proba(X_te)[:, 1]

roc   = roc_auc_score(y_te, p)
pr    = average_precision_score(y_te, p)
brier = brier_score_loss(y_te, p)

print("\n================ TEST METRICS ================")
print(f"ROC-AUC       : {roc:.4f}")
print(f"PR-AUC        : {pr:.4f}")
print(f"Brier score   : {brier:.4f}   (lower = better calibrated)")
print(f"Base rate     : {y_te.mean():.4f}")
print(classification_report(y_te, (p >= 0.5).astype(int), digits=3))

cv = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True,
                     random_state=RANDOM_STATE), scoring="roc_auc")
print(f"5-fold CV ROC-AUC: {cv.mean():.4f} +/- {cv.std():.4f}")

# ----------------------------------------------------------------------------
# 6. THRESHOLDS ON BUSINESS TERMS
#    Hot / Warm / Cold cut-points chosen by how many leads a rep can actually
#    call, not by an arbitrary 0.5.
# ----------------------------------------------------------------------------
hot_cut  = float(np.quantile(p, 0.85))   # top 15% -> Hot
warm_cut = float(np.quantile(p, 0.50))   # next 35% -> Warm

hot_mask = p >= hot_cut
print(f"\nHot cut {hot_cut:.3f}: {hot_mask.sum()} leads, "
      f"precision {y_te[hot_mask].mean():.1%}, "
      f"captures {y_te[hot_mask].sum()/y_te.sum():.1%} of all conversions")

# ----------------------------------------------------------------------------
# 7. EXPLAINABILITY  —  ship the coefficients, not just the score
# ----------------------------------------------------------------------------
base.fit(X_tr, y_tr)
feat_names = base.named_steps["pre"].get_feature_names_out()
coefs = base.named_steps["clf"].coef_[0]
imp = (pd.DataFrame({"feature": feat_names, "coef": coefs})
         .assign(abs_coef=lambda d: d["coef"].abs())
         .sort_values("abs_coef", ascending=False))
print("\nTop 15 drivers:")
print(imp.head(15).to_string(index=False))
imp.to_csv("models/lead_model_coefficients.csv", index=False)

# ----------------------------------------------------------------------------
# 8. SAVE  —  bundle thresholds + schema with the model so the API can never
#    drift out of sync with training.
# ----------------------------------------------------------------------------
bundle = {
    "model": model,
    "explainer_pipeline": base,
    "feature_names": list(X.columns),
    "numeric_features": num_cols,
    "categorical_features": cat_cols,
    "thresholds": {"hot": hot_cut, "warm": warm_cut},
    "metrics": {"roc_auc": float(roc), "pr_auc": float(pr),
                "brier": float(brier), "cv_roc_auc": float(cv.mean())},
    "version": "1.0.0",
    "trained_on": "kaggle:ashydv/leads-dataset",
}
joblib.dump(bundle, "models/lead_model.pkl")

with open("models/model_card.json", "w") as f:
    json.dump({k: v for k, v in bundle.items()
               if k not in ("model", "explainer_pipeline")}, f, indent=2)

print("\nsaved -> models/lead_model.pkl")
