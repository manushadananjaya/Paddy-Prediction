"""
explain.py — SHAP + PDP Explainability for Paddy Production Model
==================================================================
Loads the saved primary model and test predictions from artifacts/,
generates global and local SHAP explanations, and PDP plots for the
top 3 features. All plots are saved to outputs/plots/.

Requires: pip install shap matplotlib

Usage:
    python3 explain.py
    (run AFTER train.py)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
PLOTS_DIR     = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load artifacts
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print(" PADDY PRODUCTION — XAI / EXPLAINABILITY PIPELINE")
print("=" * 65)

model = joblib.load(os.path.join(ARTIFACTS_DIR, "model.joblib"))
test_data = joblib.load(os.path.join(ARTIFACTS_DIR, "test_predictions.joblib"))

X_test     = test_data["X_test"]       # DataFrame with original column names
y_test     = test_data["y_test"]
y_pred     = test_data["y_pred"]
model_name = test_data["model_name"]
num_medians = test_data.get("num_medians", None)

print(f"\n[1] Loaded model: {model_name}")
print(f"    Test samples: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature name resolution
# ─────────────────────────────────────────────────────────────────────────────
# For CatBoost: X_test is the raw DataFrame (with string categoricals).
# For ExtraTrees wrapped in Pipeline: SHAP needs the transformed output.
# We handle both.

NUM_FEATS_BASE = [
    "Year",
    "Sown_Major", "Sown_Minor", "Sown_Rainfed", "Sown_Total",
    "Harvest_Major", "Harvest_Minor", "Harvest_Rainfed", "Harvest_Total",
    "Yield_Major", "Yield_Minor", "Yield_Rainfed", "Yield_Avg",
    "Nett_Extent",
]
CAT_FEATS_BASE = ["Season", "District"]
ALL_FEATS_BASE = NUM_FEATS_BASE + CAT_FEATS_BASE

if model_name == "CatBoost":
    shap_X = X_test.copy()
    feature_names = list(X_test.columns)
else:
    # ExtraTrees via sklearn Pipeline: transform X to get feature names
    from sklearn.pipeline import Pipeline as SKPipeline
    preprocessor = model.named_steps["preprocessor"]
    shap_X = preprocessor.transform(X_test)
    # Build feature names from ColumnTransformer
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        cat_names = list(ohe.get_feature_names_out(CAT_FEATS_BASE))
    except Exception:
        cat_names = [f"cat_{i}" for i in range(shap_X.shape[1] - len(NUM_FEATS_BASE))]
    feature_names = NUM_FEATS_BASE + cat_names
    shap_X = pd.DataFrame(shap_X, columns=feature_names)

print(f"    SHAP input features: {len(feature_names)}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. SHAP TreeExplainer
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Computing SHAP values (TreeExplainer) …")

if model_name == "CatBoost":
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(shap_X)
    shap_exp    = explainer(shap_X)          # Explanation object for waterfall
else:
    explainer   = shap.TreeExplainer(model.named_steps["model"])
    shap_values = explainer.shap_values(shap_X)
    shap_exp    = explainer(shap_X)

print(f"    ✓ SHAP values computed: shape {np.array(shap_values).shape}")

# ─────────────────────────────────────────────────────────────────────────────
# 4A. Global SHAP Summary — Bar (mean |SHAP|)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Plotting global SHAP summary (bar) …")
fig, ax = plt.subplots(figsize=(9, 6))
shap.summary_plot(
    shap_values, shap_X,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
    max_display=15,
)
plt.title(f"Global Feature Importance — {model_name} (SHAP mean |value|)", fontsize=13)
plt.tight_layout()
p = os.path.join(PLOTS_DIR, "shap_summary_bar.png")
plt.savefig(p, dpi=150, bbox_inches="tight")
plt.close()
print(f"    ✓ Saved: {p}")

# ─────────────────────────────────────────────────────────────────────────────
# 4B. Global SHAP Summary — Beeswarm
# ─────────────────────────────────────────────────────────────────────────────
print("[4] Plotting global SHAP beeswarm …")
fig, ax = plt.subplots(figsize=(9, 7))
shap.summary_plot(
    shap_values, shap_X,
    feature_names=feature_names,
    show=False,
    max_display=15,
)
plt.title(f"SHAP Feature Impact — {model_name}", fontsize=13)
plt.tight_layout()
p = os.path.join(PLOTS_DIR, "shap_summary_beeswarm.png")
plt.savefig(p, dpi=150, bbox_inches="tight")
plt.close()
print(f"    ✓ Saved: {p}")

# ─────────────────────────────────────────────────────────────────────────────
# 4C. Local SHAP — Waterfall for a single "interesting" sample
#     Pick the test-set sample with highest Actual production
# ─────────────────────────────────────────────────────────────────────────────
print("[5] Plotting local SHAP waterfall (highest-production sample) …")
sample_idx = int(np.argmax(y_test.values))

fig, ax = plt.subplots(figsize=(10, 6))
shap.waterfall_plot(shap_exp[sample_idx], max_display=14, show=False)
plt.title(
    f"Local Explanation — Sample idx {sample_idx}\n"
    f"District: {X_test.iloc[sample_idx].get('District', '?')}  "
    f"Year: {X_test.iloc[sample_idx].get('Year', '?')}  "
    f"Season: {X_test.iloc[sample_idx].get('Season', '?')}\n"
    f"Actual: {y_test.iloc[sample_idx]:,.0f} MT  |  "
    f"Predicted: {y_pred[sample_idx]:,.0f} MT",
    fontsize=11,
)
plt.tight_layout()
p = os.path.join(PLOTS_DIR, "shap_waterfall_sample.png")
plt.savefig(p, dpi=150, bbox_inches="tight")
plt.close()
print(f"    ✓ Saved: {p}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. PDP — Top 3 features by mean |SHAP|
# ─────────────────────────────────────────────────────────────────────────────
print("[6] Plotting Partial Dependence Plots (top-3 SHAP features) …")

mean_abs_shap = np.abs(np.array(shap_values)).mean(axis=0)
top3_idx   = np.argsort(mean_abs_shap)[::-1][:3]
top3_names = [feature_names[i] for i in top3_idx]
print(f"    Top-3 features: {top3_names}")

# PDP works on numeric features only — filter out OHE dummies
numeric_top3 = [f for f in top3_names if f in NUM_FEATS_BASE]
if not numeric_top3:
    numeric_top3 = top3_names[:2]   # fallback

if model_name == "ExtraTrees":
    # sklearn PartialDependenceDisplay works on the raw pipeline
    from sklearn.inspection import PartialDependenceDisplay
    # Use raw X_test before transformation
    raw_X_test_path = os.path.join(ARTIFACTS_DIR, "test_predictions.joblib")
    raw_data = joblib.load(raw_X_test_path)
    X_raw = raw_data["X_test"]

    # Numeric feature indices in ALL_FEATS_BASE
    feat_indices = [ALL_FEATS_BASE.index(f) for f in numeric_top3 if f in ALL_FEATS_BASE]
    if feat_indices:
        fig, ax = plt.subplots(1, len(feat_indices), figsize=(6 * len(feat_indices), 5))
        if len(feat_indices) == 1:
            ax = [ax]
        disp = PartialDependenceDisplay.from_estimator(
            model, X_raw, features=feat_indices,
            feature_names=ALL_FEATS_BASE,
            ax=ax, grid_resolution=30,
        )
        fig.suptitle(f"Partial Dependence Plots — Top {len(feat_indices)} Numeric Features", fontsize=13)
        fig.tight_layout()
        p = os.path.join(PLOTS_DIR, "pdp_top_features.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"    ✓ Saved: {p}")
else:
    # CatBoost: manual PDP using the model's predict method
    pdp_feats = [f for f in numeric_top3 if f in X_test.columns]
    fig, axes = plt.subplots(1, len(pdp_feats), figsize=(6 * len(pdp_feats), 5))
    if len(pdp_feats) == 1:
        axes = [axes]

    for ax, feat in zip(axes, pdp_feats):
        grid = np.linspace(X_test[feat].quantile(0.05), X_test[feat].quantile(0.95), 50)
        pdp_vals = []
        for val in grid:
            X_mod = X_test.copy()
            X_mod[feat] = val
            pdp_vals.append(model.predict(X_mod).mean())
        ax.plot(grid, pdp_vals, color="#2ca02c", lw=2)
        ax.set_xlabel(feat, fontsize=11)
        ax.set_ylabel("Average Predicted Production (MT)", fontsize=10)
        ax.set_title(f"PDP: {feat}", fontsize=12)

    fig.suptitle("Partial Dependence Plots — Top Features (CatBoost)", fontsize=13)
    fig.tight_layout()
    p = os.path.join(PLOTS_DIR, "pdp_top_features.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Saved: {p}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Print SHAP feature ranking (report-ready)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Global feature importance ranking (SHAP mean |value|):")
print(f"\n    {'Rank':<6} {'Feature':<30} {'Mean |SHAP| (MT)':>18}")
print(f"    {'-'*56}")
ranked = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
for rank, (fname, val) in enumerate(ranked[:15], 1):
    print(f"    {rank:<6} {fname:<30} {val:>18,.0f}")

print("\n" + "=" * 65)
print(" EXPLAINABILITY COMPLETE")
print("=" * 65)
print(f"\n  All XAI plots saved in: {PLOTS_DIR}")
print(f"\n  Next step → run:  uvicorn api.main:app --reload --port 8000")
print("=" * 65 + "\n")
