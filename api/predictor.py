"""
predictor.py — Model loading and inference logic (singleton pattern)
"""

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import joblib

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

NUM_FEATS = [
    "Year",
    "Sown_Major", "Sown_Minor", "Sown_Rainfed", "Sown_Total",
    "Harvest_Major", "Harvest_Minor", "Harvest_Rainfed", "Harvest_Total",
    "Yield_Major", "Yield_Minor", "Yield_Rainfed", "Yield_Avg",
    "Nett_Extent",
]
CAT_FEATS = ["Season", "District"]
ALL_FEATS = NUM_FEATS + CAT_FEATS


class PaddyPredictor:
    """
    Singleton that loads model artifacts once and provides predict /
    explain methods used by the FastAPI routes.
    """

    _instance: "PaddyPredictor | None" = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        if self._loaded:
            return
        model_path   = os.path.join(ARTIFACTS_DIR, "model.joblib")
        schema_path  = os.path.join(ARTIFACTS_DIR, "feature_schema.json")
        medians_path = os.path.join(ARTIFACTS_DIR, "num_medians.joblib")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Please run  python3 train.py  first."
            )

        self.model       = joblib.load(model_path)
        self.num_medians = joblib.load(medians_path) if os.path.exists(medians_path) else None

        with open(schema_path) as f:
            schema = json.load(f)
        self.model_name = schema.get("model", "Unknown")

        self._loaded = True

    def _to_dataframe(self, data: dict) -> pd.DataFrame:
        """Convert a dict of feature values to a properly typed DataFrame."""
        row = {f: data.get(f, np.nan) for f in NUM_FEATS}
        row["Season"]   = data.get("Season", "Unknown")
        row["District"] = data.get("District", "Unknown")
        df = pd.DataFrame([row], columns=ALL_FEATS)

        # Impute numeric NaN with training medians
        if self.num_medians is not None:
            for col in NUM_FEATS:
                if pd.isna(df.at[0, col]) and col in self.num_medians.index:
                    df.at[0, col] = self.num_medians[col]
        return df

    def predict(self, data: dict) -> float:
        self.load()
        df = self._to_dataframe(data)
        pred = self.model.predict(df)
        return float(pred[0])

    def explain(self, data: dict, top_n: int = 5) -> dict:
        """Return SHAP-based top-N feature contributions for one prediction."""
        self.load()
        import shap

        df   = self._to_dataframe(data)
        pred = float(self.model.predict(df)[0])

        try:
            explainer   = shap.TreeExplainer(self.model)
            shap_exp    = explainer(df)
            shap_vals   = shap_exp.values[0]
            base_val    = float(shap_exp.base_values[0])
            feat_names  = list(df.columns)
        except Exception as e:
            # Fallback: return empty explanations
            return {
                "predicted": pred,
                "base_value": 0.0,
                "top_features": [],
                "error": str(e),
            }

        contributions = sorted(
            zip(feat_names, shap_vals),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        top_features = [
            {
                "feature":    fname,
                "shap_value": round(float(sv), 2),
                "direction":  "increases" if sv > 0 else "decreases",
            }
            for fname, sv in contributions[:top_n]
        ]

        return {
            "predicted":    pred,
            "base_value":   base_val,
            "top_features": top_features,
        }


# Module-level singleton
predictor = PaddyPredictor()
