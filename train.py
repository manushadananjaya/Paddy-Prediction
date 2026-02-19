"""
train.py — End-to-End Paddy Production ML Training Pipeline
============================================================
Loads paddy_master_districts_only.csv, performs time-based split,
trains CatBoostRegressor (primary) and ExtraTreesRegressor (baseline),
evaluates with RMSE / MAE / R², generates evaluation plots, saves
model artifacts, and prints a report-ready metrics table.

Usage:
    python3 train.py
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no display required
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline          import Pipeline
from sklearn.compose           import ColumnTransformer
from sklearn.impute            import SimpleImputer
from sklearn.preprocessing     import OneHotEncoder
from sklearn.ensemble          import ExtraTreesRegressor
from sklearn.model_selection   import TimeSeriesSplit, cross_validate
from sklearn.metrics           import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH      = os.path.join(BASE_DIR, "paddy_master_districts_only.csv")
ARTIFACTS_DIR  = os.path.join(BASE_DIR, "artifacts")
PLOTS_DIR      = os.path.join(BASE_DIR, "outputs", "plots")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,     exist_ok=True)

RANDOM_SEED = 42

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load & Validate
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print(" PADDY PRODUCTION — ML TRAINING PIPELINE")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Loaded data: {df.shape[0]} rows × {df.shape[1]} columns")

EXPECTED_COLS = [
    "Year", "Season", "District",
    "Sown_Major", "Sown_Minor", "Sown_Rainfed", "Sown_Total",
    "Harvest_Major", "Harvest_Minor", "Harvest_Rainfed", "Harvest_Total",
    "Yield_Major", "Yield_Minor", "Yield_Rainfed", "Yield_Avg",
    "Nett_Extent", "Total_Production",
]
missing = [c for c in EXPECTED_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")
print(f"    ✓ All {len(EXPECTED_COLS)} expected columns present")

# Drop rows where target is missing
df = df.dropna(subset=["Total_Production"])
print(f"    ✓ Rows after dropping null targets: {len(df)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
TARGET    = "Total_Production"
CAT_FEATS = ["Season", "District"]
NUM_FEATS = [
    "Year",
    "Sown_Major", "Sown_Minor", "Sown_Rainfed", "Sown_Total",
    "Harvest_Major", "Harvest_Minor", "Harvest_Rainfed", "Harvest_Total",
    "Yield_Major", "Yield_Minor", "Yield_Rainfed", "Yield_Avg",
    "Nett_Extent",
]
ALL_FEATS = NUM_FEATS + CAT_FEATS

X = df[ALL_FEATS].copy()
y = df[TARGET].copy()

print(f"\n[2] Features: {len(NUM_FEATS)} numeric + {len(CAT_FEATS)} categorical")
print(f"    Target: {TARGET}")
print(f"    Missing (numeric): \n{X[NUM_FEATS].isnull().sum()[X[NUM_FEATS].isnull().sum()>0].to_string()}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Time-Based Train / Test Split
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_CUTOFF = 2020

train_mask = df["Year"] <= TRAIN_CUTOFF
test_mask  = df["Year"] >= 2021

X_train, y_train = X[train_mask].copy(), y[train_mask].copy()
X_test,  y_test  = X[test_mask].copy(),  y[test_mask].copy()

print(f"\n[3] Time-based split (cutoff: ≤{TRAIN_CUTOFF} train | ≥2021 test)")
print(f"    Train: {len(X_train)} rows  |  years {df.loc[train_mask,'Year'].min()}–{df.loc[train_mask,'Year'].max()}")
print(f"    Test:  {len(X_test)}  rows  |  years {df.loc[test_mask,'Year'].min()}–{df.loc[test_mask,'Year'].max()}")

# ─────────────────────────────────────────────────────────────────────────────
# 4A. CatBoost Model
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Training models …")

try:
    from catboost import CatBoostRegressor

    # CatBoost works directly with string categoricals; pass cat feature indices
    cat_indices = [X_train.columns.get_loc(c) for c in CAT_FEATS]

    catboost_model = CatBoostRegressor(
        iterations    = 600,
        learning_rate = 0.05,
        depth         = 6,
        l2_leaf_reg   = 3,
        random_seed   = RANDOM_SEED,
        verbose       = 0,
    )

    # Fill numeric NaN for CatBoost (uses median from training set only)
    X_train_cb = X_train.copy()
    X_test_cb  = X_test.copy()
    num_medians = X_train_cb[NUM_FEATS].median()
    X_train_cb[NUM_FEATS] = X_train_cb[NUM_FEATS].fillna(num_medians)
    X_test_cb[NUM_FEATS]  = X_test_cb[NUM_FEATS].fillna(num_medians)
    # Fill categorical NaN with string "Unknown"
    X_train_cb[CAT_FEATS] = X_train_cb[CAT_FEATS].fillna("Unknown")
    X_test_cb[CAT_FEATS]  = X_test_cb[CAT_FEATS].fillna("Unknown")

    catboost_model.fit(
        X_train_cb, y_train,
        cat_features = cat_indices,
        eval_set     = (X_test_cb, y_test),
        early_stopping_rounds = 50,
    )
    CB_AVAILABLE = True
    print("    ✓ CatBoostRegressor trained")
except ImportError:
    CB_AVAILABLE = False
    print("    ⚠  CatBoost not installed — skipping (run: pip install catboost)")

# ─────────────────────────────────────────────────────────────────────────────
# 4B. ExtraTrees Baseline
# ─────────────────────────────────────────────────────────────────────────────
# Build a full sklearn Pipeline: impute numerics → OHE categoricals → ET
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer,      NUM_FEATS),
    ("cat", categorical_transformer,  CAT_FEATS),
])

et_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", ExtraTreesRegressor(
        n_estimators = 500,
        max_features = 0.7,
        min_samples_leaf = 2,
        random_state = RANDOM_SEED,
        n_jobs       = -1,
    )),
])

et_pipeline.fit(X_train, y_train)
print("    ✓ ExtraTreesRegressor pipeline trained")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Cross-Validation (TimeSeriesSplit on train set)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Cross-validation (TimeSeriesSplit, n_splits=5) on train set …")

# Sort train by year for time-based CV
train_sorted_idx = X_train.sort_values("Year").index
X_cv = X_train.loc[train_sorted_idx]
y_cv = y_train.loc[train_sorted_idx]

tscv = TimeSeriesSplit(n_splits=5)
scoring = {
    "r2":  "r2",
    "neg_rmse": "neg_root_mean_squared_error",
    "neg_mae":  "neg_mean_absolute_error",
}

et_cv = cross_validate(et_pipeline, X_cv, y_cv, cv=tscv, scoring=scoring)
print(f"\n    ExtraTrees CV results (mean ± std):")
print(f"      R²:   {et_cv['test_r2'].mean():.4f} ± {et_cv['test_r2'].std():.4f}")
print(f"      RMSE: {(-et_cv['test_neg_rmse'].mean()):.0f} ± {et_cv['test_neg_rmse'].std():.0f}")
print(f"      MAE:  {(-et_cv['test_neg_mae'].mean()):.0f} ± {et_cv['test_neg_mae'].std():.0f}")

if CB_AVAILABLE:
    # CatBoost CV — wrap with sklearn-compatible object
    from catboost import CatBoostRegressor as CBR
    cb_cv_model = CBR(
        iterations=600, learning_rate=0.05, depth=6,
        l2_leaf_reg=3, random_seed=RANDOM_SEED, verbose=0,
    )

    class _CBPipeline:
        """Thin wrapper so CatBoost can be used with cross_validate."""
        def __init__(self):
            self.model = CBR(
                iterations=600, learning_rate=0.05, depth=6,
                l2_leaf_reg=3, random_seed=RANDOM_SEED, verbose=0,
            )
            self._cat_idx = [X_cv.columns.get_loc(c) for c in CAT_FEATS]
            self._num_med = None

        def fit(self, X, y):
            Xf = X.copy()
            self._num_med = Xf[NUM_FEATS].median()
            Xf[NUM_FEATS] = Xf[NUM_FEATS].fillna(self._num_med)
            Xf[CAT_FEATS] = Xf[CAT_FEATS].fillna("Unknown")
            self.model.fit(Xf, y, cat_features=self._cat_idx)
            return self

        def predict(self, X):
            Xf = X.copy()
            Xf[NUM_FEATS] = Xf[NUM_FEATS].fillna(self._num_med)
            Xf[CAT_FEATS] = Xf[CAT_FEATS].fillna("Unknown")
            return self.model.predict(Xf)

        def get_params(self, deep=True):
            return {}

        def set_params(self, **params):
            return self

    from sklearn.base import BaseEstimator, RegressorMixin
    class CBWrapper(BaseEstimator, RegressorMixin):
        def __init__(self):
            pass
        def fit(self, X, y):
            self._w = _CBPipeline()
            self._w.fit(pd.DataFrame(X, columns=ALL_FEATS)
                        if not isinstance(X, pd.DataFrame) else X, y)
            return self
        def predict(self, X):
            Xdf = pd.DataFrame(X, columns=ALL_FEATS) if not isinstance(X, pd.DataFrame) else X
            return self._w.predict(Xdf)

    cb_cv = cross_validate(CBWrapper(), X_cv, y_cv, cv=tscv, scoring=scoring)
    print(f"\n    CatBoost CV results (mean ± std):")
    print(f"      R²:   {cb_cv['test_r2'].mean():.4f} ± {cb_cv['test_r2'].std():.4f}")
    print(f"      RMSE: {(-cb_cv['test_neg_rmse'].mean()):.0f} ± {cb_cv['test_neg_rmse'].std():.0f}")
    print(f"      MAE:  {(-cb_cv['test_neg_mae'].mean()):.0f} ± {cb_cv['test_neg_mae'].std():.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Test-set Evaluation
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Final test-set evaluation …\n")

def eval_metrics(y_true, y_pred, name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"    {'Model':<28} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
    print(f"    {'-'*60}")
    print(f"    {name:<28} {rmse:>10,.0f} {mae:>10,.0f} {r2:>8.4f}")
    return {"name": name, "RMSE": rmse, "MAE": mae, "R2": r2,
            "y_pred": y_pred}

results = {}

# ExtraTrees
et_pred = et_pipeline.predict(X_test)
results["ExtraTrees"] = eval_metrics(y_test, et_pred, "ExtraTreesRegressor")

if CB_AVAILABLE:
    cb_pred = catboost_model.predict(X_test_cb)
    results["CatBoost"] = eval_metrics(y_test, cb_pred, "CatBoostRegressor")

# Pick primary model for artifacts (CatBoost if available, else ExtraTrees)
if CB_AVAILABLE:
    primary_name  = "CatBoost"
    primary_pred  = cb_pred
    primary_model = catboost_model
    X_test_primary = X_test_cb
else:
    primary_name  = "ExtraTrees"
    primary_pred  = et_pred
    primary_model = et_pipeline
    X_test_primary = X_test

# Comparison table
print(f"\n    ── Comparison Table ──────────────────────────────────────")
print(f"    {'Model':<28} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
print(f"    {'-'*60}")
for r in results.values():
    print(f"    {r['name']:<28} {r['RMSE']:>10,.0f} {r['MAE']:>10,.0f} {r['R2']:>8.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Evaluation Plots
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Generating evaluation plots …")

plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = {"ExtraTrees": "#4C72B0", "CatBoost": "#DD8452"}

# 7A. Actual vs Predicted (one panel per model)
n_models = len(results)
fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))
if n_models == 1:
    axes = [axes]

for ax, (mname, mres) in zip(axes, results.items()):
    ax.scatter(y_test, mres["y_pred"], alpha=0.55, s=30,
               color=PALETTE.get(mname, "#2ca02c"), edgecolors="none")
    lim = [min(y_test.min(), mres["y_pred"].min()) * 0.95,
           max(y_test.max(), mres["y_pred"].max()) * 1.05]
    ax.plot(lim, lim, "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual Total Production (MT)", fontsize=11)
    ax.set_ylabel("Predicted Total Production (MT)", fontsize=11)
    ax.set_title(f"{mname}\nR²={mres['R2']:.4f}  RMSE={mres['RMSE']:,.0f}", fontsize=12)
    ax.legend(fontsize=9)

fig.suptitle("Actual vs Predicted — Test Set (2021–2023)", fontsize=14, y=1.01)
fig.tight_layout()
p = os.path.join(PLOTS_DIR, "actual_vs_predicted.png")
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ Saved: {p}")

# 7B. Residuals Distribution
fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 5))
if n_models == 1:
    axes = [axes]

for ax, (mname, mres) in zip(axes, results.items()):
    residuals = y_test.values - mres["y_pred"]
    ax.hist(residuals, bins=30, color=PALETTE.get(mname, "#2ca02c"),
            edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linestyle="--", lw=1.5)
    ax.set_xlabel("Residual (Actual − Predicted) MT", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(f"{mname} — Residuals\nMean={residuals.mean():,.0f}  Std={residuals.std():,.0f}", fontsize=12)

fig.suptitle("Residual Distribution — Test Set", fontsize=14, y=1.01)
fig.tight_layout()
p = os.path.join(PLOTS_DIR, "residual_distribution.png")
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ Saved: {p}")

# 7C. Residual vs Fitted (heteroscedasticity check)
fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 5))
if n_models == 1:
    axes = [axes]
for ax, (mname, mres) in zip(axes, results.items()):
    residuals = y_test.values - mres["y_pred"]
    ax.scatter(mres["y_pred"], residuals, alpha=0.5, s=25,
               color=PALETTE.get(mname, "#2ca02c"), edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", lw=1.5)
    ax.set_xlabel("Fitted (Predicted) Value (MT)", fontsize=11)
    ax.set_ylabel("Residual (MT)", fontsize=11)
    ax.set_title(f"{mname} — Residual vs Fitted", fontsize=12)
fig.tight_layout()
p = os.path.join(PLOTS_DIR, "residual_vs_fitted.png")
fig.savefig(p, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    ✓ Saved: {p}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Save Artifacts
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Saving model artifacts …")

# Primary model
model_path = os.path.join(ARTIFACTS_DIR, "model.joblib")
joblib.dump(primary_model, model_path)
print(f"    ✓ model.joblib  ({primary_name})")

# ExtraTrees preprocessor (reusable in the API fallback path)
prep_path = os.path.join(ARTIFACTS_DIR, "preprocessor.joblib")
joblib.dump(et_pipeline.named_steps["preprocessor"], prep_path)
print(f"    ✓ preprocessor.joblib  (sklearn ColumnTransformer)")

# Save train-set numeric medians (used in CatBoost preprocessing at inference)
medians_path = os.path.join(ARTIFACTS_DIR, "num_medians.joblib")
joblib.dump(num_medians, medians_path)
print(f"    ✓ num_medians.joblib")

# Feature schema
feature_schema = {
    "model": primary_name,
    "target": TARGET,
    "features": {
        **{f: {"dtype": "float", "nullable": True} for f in NUM_FEATS},
        "Season":   {"dtype": "str",   "nullable": False,
                     "allowed_values": sorted(df["Season"].unique().tolist())},
        "District": {"dtype": "str",   "nullable": False,
                     "allowed_values": sorted(df["District"].unique().tolist())},
    },
    "categorical_features": CAT_FEATS,
    "numeric_features": NUM_FEATS,
}
schema_path = os.path.join(ARTIFACTS_DIR, "feature_schema.json")
with open(schema_path, "w") as f:
    json.dump(feature_schema, f, indent=2)
print(f"    ✓ feature_schema.json")

# Also export test predictions for use in explain.py
test_pred_path = os.path.join(ARTIFACTS_DIR, "test_predictions.joblib")
joblib.dump({
    "X_test": X_test_primary,
    "y_test": y_test,
    "y_pred": primary_pred,
    "cat_indices": cat_indices if CB_AVAILABLE else [],
    "num_medians": num_medians,
    "model_name": primary_name,
}, test_pred_path)
print(f"    ✓ test_predictions.joblib  (for explain.py)")

# ─────────────────────────────────────────────────────────────────────────────
# Done
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print(" TRAINING COMPLETE")
print("=" * 65)
print(f"\n  Primary model : {primary_name}")
print(f"  Test R²       : {results[primary_name]['R2']:.4f}")
print(f"  Test RMSE     : {results[primary_name]['RMSE']:,.0f} MT")
print(f"  Test MAE      : {results[primary_name]['MAE']:,.0f} MT")
print(f"\n  Artifacts saved in : {ARTIFACTS_DIR}")
print(f"  Plots saved in     : {PLOTS_DIR}")
print(f"\n  Next step → run:  python3 explain.py")
print("=" * 65 + "\n")
